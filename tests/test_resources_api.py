import httpx

from datamint.api.base_api import ApiConfig
from datamint.api.endpoints.resources_api import ResourcesApi


def test_resources_api_bulk_publish_and_get_not_annotated(
    api_config: ApiConfig,
    api_ids,
    sample_resource: dict,
    make_client,
    decoded_path,
    json_body,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = decoded_path(request)
        if request.method == "POST" and path == "/resources/bulk-publish":
            return httpx.Response(200, json={"published": 2})
        if request.method == "GET" and path == "/resources/not-annotated":
            return httpx.Response(
                200,
                json={"data": [{"resources": [sample_resource]}], "totalCount": 1},
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with make_client(handler) as client:
        resources_api = ResourcesApi(api_config, client=client)

        resources_api.bulk_publish([api_ids.resource_id, api_ids.resource_id_2])
        resources = resources_api.get_not_annotated(limit=1, status="inbox")

    assert json_body(requests[0]) == {
        "resource_ids": [api_ids.resource_id, api_ids.resource_id_2],
    }
    assert requests[1].url.params["status"] == "inbox"
    assert requests[1].url.params["offset"] == "0"
    assert requests[1].url.params["limit"] == "1"
    assert len(resources) == 1
    assert resources[0].id == sample_resource["id"]


def test_resources_api_filter_dicom_reports_skips_non_dicoms(
    api_config: ApiConfig,
    make_client,
    monkeypatch,
    tmp_path,
) -> None:
    jpg_path = tmp_path / "image.jpg"
    jpg_path.write_bytes(b"fake-jpg")

    def fail_if_called(_file_path):
        raise AssertionError("is_dicom_report should not be called on non-DICOM files")

    monkeypatch.setattr("datamint.api.endpoints.resources_api.is_dicom_report", fail_if_called)

    with make_client(lambda _: httpx.Response(200)) as client:
        resources_api = ResourcesApi(api_config, client=client)
        filtered, metadata = resources_api._filter_dicom_reports([str(jpg_path)], None)

    assert filtered == [str(jpg_path)]
    assert metadata is None


def test_resources_api_upload_resources_preserves_order_and_keepalive(
    api_config: ApiConfig,
    make_client,
    monkeypatch,
    tmp_path,
) -> None:
    import aiohttp

    files = []
    for i in range(3):
        p = tmp_path / f"img_{i}.jpg"
        p.write_bytes(b"\xff\xd8\xff\xe0" + bytes([i]))
        files.append(str(p))

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload
            self.status = 200
            self.ok = True

        async def json(self):
            return self._payload

        def release(self) -> None:
            return None

    async def fake_request(self, method: str, url: str, **kwargs):
        form = kwargs["data"]
        filename = next(
            opts["filename"] for opts, _, _ in form._fields if opts.get("name") == "resource"
        )
        if "img_1" in filename:
            raise RuntimeError("upload failed")
        return _FakeResp({"id": f"id-{filename}"})

    monkeypatch.setattr(aiohttp.ClientSession, "request", fake_request)

    with make_client(lambda _: httpx.Response(200)) as client:
        resources_api = ResourcesApi(api_config, client=client)
        try:
            results = resources_api.upload_resources(
                files,
                assemble_dicoms=False,
                discard_dicom_reports=False,
                on_error="skip",
            )
            assert resources_api._aiohttp_connector is not None
            assert resources_api._aiohttp_connector._force_close is False
        finally:
            resources_api.close()

    assert results[0] == "id-img_0.jpg"
    assert isinstance(results[1], RuntimeError)
    assert results[2] == "id-img_2.jpg"


def test_resources_api_post_upload_skips_empty_and_surfaces_add_error(
    api_config: ApiConfig,
    make_client,
) -> None:
    import pytest

    from datamint.exceptions import DatamintException, ServerError

    with make_client(lambda _: httpx.Response(200)) as client:
        resources_api = ResourcesApi(api_config, client=client)

        add_calls: list[tuple] = []

        def fake_add_resources(rids, project):
            add_calls.append((rids, project))
            raise ServerError("project attach failed", status_code=500)

        resources_api.projects_api.add_resources = fake_add_resources  # type: ignore[method-assign]

        # When every upload failed, add_resources should not be called at all
        resources_api._post_upload_add_to_project(
            [RuntimeError("fail-1"), RuntimeError("fail-2")],
            "MyProj",
            on_error="skip",
        )
        assert add_calls == []

        # When add_resources fails, error must surface even under on_error='skip'
        with pytest.raises(DatamintException, match="MyProj"):
            resources_api._post_upload_add_to_project(
                ["rid-1", RuntimeError("fail-2")],
                "MyProj",
                on_error="skip",
            )
        assert len(add_calls) == 1
        assert add_calls[0][0] == ["rid-1"]


def test_resources_api_dicom_upload_no_anonymize_skips_reserialization_and_preserves_bytes(
    api_config: ApiConfig,
    make_client,
    monkeypatch,
    tmp_path,
) -> None:
    import io

    import aiohttp
    import pydicom
    from pydicom.data import get_testdata_files

    src_ds = pydicom.dcmread(get_testdata_files("MR_small.dcm")[0])
    src_ds.ImageLaterality = "L"
    dcm_path = tmp_path / "left_scan.dcm"
    src_ds.save_as(dcm_path)
    expected_bytes = dcm_path.read_bytes()

    bio = io.BytesIO(expected_bytes)
    bio.name = str(tmp_path / "left_bio.dcm")

    def fail_if_reserialized(*_args, **_kwargs):
        raise AssertionError("to_bytesio must not be called when anonymize=False")

    monkeypatch.setattr("datamint.api.endpoints.resources_api.to_bytesio", fail_if_reserialized)

    captured: list[tuple[str, bytes, str]] = []

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload
            self.status = 200
            self.ok = True

        async def json(self):
            return self._payload

        def release(self) -> None:
            return None

    async def fake_request(self, method: str, url: str, **kwargs):
        form = kwargs["data"]
        filename = ""
        raw_bytes = b""
        tags_val = ""
        for opts, _, value in form._fields:
            if opts.get("name") == "resource":
                filename = opts["filename"]
                raw_bytes = value.read()
            elif opts.get("name") == "tags":
                tags_val = value
        captured.append((filename, raw_bytes, tags_val))
        return _FakeResp({"id": f"id-{filename}"})

    monkeypatch.setattr(aiohttp.ClientSession, "request", fake_request)

    with make_client(lambda _: httpx.Response(200)) as client:
        resources_api = ResourcesApi(api_config, client=client)
        try:
            results = resources_api.upload_resources(
                [str(dcm_path), bio],
                anonymize=False,
                assemble_dicoms=False,
                discard_dicom_reports=False,
                tags=["mri"],
            )
        finally:
            resources_api.close()

    assert results == ["id-left_scan.dcm", "id-left_bio.dcm"]
    assert not bio.closed
    by_name = {fname: (data, tags) for fname, data, tags in captured}
    for fname in ("left_scan.dcm", "left_bio.dcm"):
        assert by_name[fname][0] == expected_bytes
        assert by_name[fname][1] == "mri,left"


def test_resources_api_upload_retries_formdata_on_disconnect_and_503(
    api_config: ApiConfig,
    make_client,
    monkeypatch,
    tmp_path,
) -> None:
    import aiohttp

    img_path = tmp_path / "retry_img.jpg"
    expected_bytes = b"\xff\xd8\xff\xe0" + b"payload-bytes" * 16
    img_path.write_bytes(expected_bytes)

    attempts: list[bytes] = []

    class _FakeResp:
        def __init__(self, status: int, payload: dict, headers: dict | None = None) -> None:
            self.status = status
            self.ok = 200 <= status < 400
            self._payload = payload
            self.headers = headers or {}

        async def json(self):
            return self._payload

        def release(self) -> None:
            return None

    async def fake_request(self, method: str, url: str, **kwargs):
        form = kwargs["data"]
        file_obj = next(val for opts, _, val in form._fields if opts.get("name") == "resource")
        data_read = file_obj.read()
        attempts.append(data_read)
        if len(attempts) == 1:
            raise aiohttp.ServerDisconnectedError("stale keep-alive")
        if len(attempts) == 2:
            return _FakeResp(503, {"error": "unavailable"}, headers={"Retry-After": "0"})
        return _FakeResp(200, {"id": "rid-ok"})

    monkeypatch.setattr(aiohttp.ClientSession, "request", fake_request)

    with make_client(lambda _: httpx.Response(200)) as client:
        resources_api = ResourcesApi(api_config, client=client)
        try:
            rid = resources_api.upload_resource(
                str(img_path),
                discard_dicom_reports=False,
            )
        finally:
            resources_api.close()

    assert rid == "rid-ok"
    assert len(attempts) == 3
    assert all(chunk == expected_bytes for chunk in attempts)


def test_resources_api_bulk_upload_per_item_tags_lazy_factory_callback_and_project(
    api_config: ApiConfig,
    api_ids,
    make_client,
    decoded_path,
    json_body,
    monkeypatch,
    tmp_path,
) -> None:
    import io
    import json

    import aiohttp

    from datamint import ResourceUploadItem

    project_payload = {
        "id": api_ids.project_id,
        "name": "BulkProj",
        "description": "Bulk upload test project",
        "created_at": "2025-01-01T00:00:00Z",
        "created_by": "tester@example.com",
        "dataset_id": api_ids.dataset_id,
        "worklist_id": "ab63f112-acf1-415d-9b54-c0f0a512553d",
        "resource_count": 0,
        "archived": False,
    }

    img_a = tmp_path / "a.jpg"
    img_a.write_bytes(b"\xff\xd8\xff\xe0AAA")
    img_b = tmp_path / "b.jpg"
    img_b.write_bytes(b"\xff\xd8\xff\xe0BBB")

    created_bios: list[io.BytesIO] = []

    def make_lazy_bio() -> io.BytesIO:
        buf = io.BytesIO(b"\xff\xd8\xff\xe0CCC")
        buf.name = str(tmp_path / "c.jpg")
        created_bios.append(buf)
        return buf

    def item_gen():
        yield ResourceUploadItem(file=str(img_a), tags=["P001", "SAG"], metadata={"idx": 0}, channel="ch-a")
        yield ResourceUploadItem(file=str(img_b), tags=["P001", "COR"], metadata={"idx": 1})
        yield ResourceUploadItem(file=make_lazy_bio, tags=["P002", "shared"], metadata={"idx": 2})

    httpx_calls: list[tuple[str, str]] = []
    added_payloads: list[dict] = []

    def httpx_handler(request: httpx.Request) -> httpx.Response:
        path = decoded_path(request)
        httpx_calls.append((request.method, path))
        if request.method == "GET" and path == f"/projects/{api_ids.project_id}":
            return httpx.Response(200, json=project_payload)
        if request.method == "POST" and path == f"/projects/{api_ids.project_id}/resources":
            added_payloads.append(json_body(request))
            return httpx.Response(200, json={})
        raise AssertionError(f"Unexpected httpx request: {request.method} {path}")

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload
            self.status = 200
            self.ok = True

        async def json(self):
            return self._payload

        def release(self) -> None:
            return None

    sent_forms: dict[str, dict[str, str]] = {}

    async def fake_request(self, method: str, url: str, **kwargs):
        form = kwargs["data"]
        fields: dict[str, str] = {}
        fname = ""
        for opts, _, val in form._fields:
            name = opts.get("name")
            if name == "resource":
                fname = opts["filename"]
                val.read()
            elif name is not None:
                fields[name] = val
        if fname == "b.jpg":
            raise RuntimeError("simulated upload error")
        sent_forms[fname] = fields
        return _FakeResp({"id": f"rid-{fname}"})

    monkeypatch.setattr(aiohttp.ClientSession, "request", fake_request)

    completed: list[tuple[int, str | Exception]] = []

    with make_client(httpx_handler) as client:
        resources_api = ResourcesApi(api_config, client=client)
        try:
            results = resources_api.bulk_upload(
                item_gen(),
                channel="default-ch",
                tags=["shared"],
                publish_to=api_ids.project_id,
                on_error="skip",
                max_concurrency=4,
                on_item_complete=lambda idx, res: completed.append((idx, res)),
            )
        finally:
            resources_api.close()

    assert results[0] == "rid-a.jpg"
    assert isinstance(results[1], RuntimeError)
    assert results[2] == "rid-c.jpg"

    assert len(completed) == 3
    assert {idx for idx, _ in completed} == {0, 1, 2}

    assert sent_forms["a.jpg"]["tags"] == "shared,P001,SAG"
    assert sent_forms["a.jpg"]["channel"] == "ch-a"
    assert sent_forms["a.jpg"]["bypass_inbox"] == "true"
    assert json.loads(sent_forms["a.jpg"]["metadata"]) == {"idx": 0}

    assert sent_forms["c.jpg"]["tags"] == "shared,P002"
    assert sent_forms["c.jpg"]["channel"] == "default-ch"
    assert len(created_bios) == 1
    assert created_bios[0].closed

    # UUID-first project lookup skipped GET /projects list and linked only successful IDs
    assert ("GET", "/projects") not in httpx_calls
    assert added_payloads == [{"resource_ids_to_add": ["rid-a.jpg", "rid-c.jpg"], "all_files_selected": False}]


def test_resources_api_upload_resources_preserves_lazy_sequence(
    api_config: ApiConfig,
    make_client,
    monkeypatch,
    tmp_path,
) -> None:
    from collections.abc import Sequence

    import aiohttp

    paths = []
    for i in range(3):
        p = tmp_path / f"lazy_{i}.jpg"
        p.write_bytes(b"\xff\xd8\xff\xe0" + bytes([i]))
        paths.append(str(p))

    accessed: list[int] = []

    class _LazyFiles(Sequence):
        def __len__(self) -> int:
            return len(paths)

        def __getitem__(self, idx: int) -> str:
            accessed.append(idx)
            return paths[idx]

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload
            self.status = 200
            self.ok = True

        async def json(self):
            return self._payload

        def release(self) -> None:
            return None

    async def fake_request(self, method: str, url: str, **kwargs):
        form = kwargs["data"]
        filename = next(opts["filename"] for opts, _, _ in form._fields if opts.get("name") == "resource")
        return _FakeResp({"id": f"id-{filename}"})

    monkeypatch.setattr(aiohttp.ClientSession, "request", fake_request)

    lazy_seq = _LazyFiles()
    with make_client(lambda _: httpx.Response(200)) as client:
        resources_api = ResourcesApi(api_config, client=client)
        try:
            # Verify __process_files_parameter does not eagerly iterate lazy sequences
            processed = resources_api._ResourcesApi__process_files_parameter(lazy_seq)
            assert processed is lazy_seq
            assert accessed == []

            results = resources_api.upload_resources(
                lazy_seq,
                assemble_dicoms=False,
                discard_dicom_reports=False,
            )
        finally:
            resources_api.close()

    assert results == ["id-lazy_0.jpg", "id-lazy_1.jpg", "id-lazy_2.jpg"]
    assert sorted(accessed) == [0, 1, 2]


def test_resources_api_publish_resources_concurrent_skips_non_inbox(
    api_config: ApiConfig,
    api_ids,
    make_client,
    monkeypatch,
) -> None:
    import aiohttp

    called_urls: list[str] = []

    class _FakeResp:
        def __init__(self, status: int, body: dict) -> None:
            self.status = status
            self.ok = 200 <= status < 400
            self._body = body

        async def read(self) -> bytes:
            return b"{}"

        async def json(self):
            return self._body

        def raise_for_status(self) -> None:
            if not self.ok:
                raise aiohttp.ClientResponseError(
                    request_info=None,  # type: ignore[arg-type]
                    history=(),
                    status=self.status,
                    message="Bad Request",
                )

        def release(self) -> None:
            return None

    async def fake_request(self, method: str, url: str, **kwargs):
        assert method == "POST"
        called_urls.append(url)
        if api_ids.resource_id_2 in url:
            return _FakeResp(400, {"message": "Resource must be in inbox status to be approved"})
        return _FakeResp(200, {"status": "published"})

    monkeypatch.setattr(aiohttp.ClientSession, "request", fake_request)

    with make_client(lambda _: httpx.Response(500)) as client:
        resources_api = ResourcesApi(api_config, client=client)
        try:
            resources_api.publish_resources([api_ids.resource_id, api_ids.resource_id_2])
        finally:
            resources_api.close()

    assert len(called_urls) == 2
    assert any(api_ids.resource_id in u and u.endswith("/publish") for u in called_urls)
    assert any(api_ids.resource_id_2 in u and u.endswith("/publish") for u in called_urls)
