import httpx
import pytest

from datamint.api.base_api import ApiConfig
from datamint.api.endpoints.deploy_model_api import DeployModelApi
from datamint.entities.deployjob import DeployJob


def test_deploy_model_api_stream_status(
    api_config: ApiConfig,
    api_ids,
    make_client,
    decoded_path,
) -> None:
    requests: list[httpx.Request] = []
    sse_body = b'data: {"status": "running"}\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = decoded_path(request)
        expected = f"/datamint/api/v1/deploy-model/status/{api_ids.resource_id}/stream"
        if request.method == "GET" and path == expected:
            return httpx.Response(200, content=sse_body)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with make_client(handler) as client:
        deploy_api = DeployModelApi(api_config, client=client)

        events = list(deploy_api.stream_status(job=api_ids.resource_id))

    assert events == [{"status": "running"}]
    assert len(requests) == 1


def test_deploy_wait_updates_job_in_place_without_callback_and_validates_sse(
    api_config: ApiConfig,
    api_ids,
    make_client,
    decoded_path,
) -> None:
    sse_body = (
        b'data: {"status": "running", "progress_percentage": 50, "recent_logs": ["step 1", "step 2"]}\n\n'
        b'data: {"status": "completed", "progress_percentage": 100}\n\n'
    )
    final_payload = {
        "job_id": api_ids.resource_id,
        "status": "completed",
        "model_name": "my-model",
        "progress_percentage": 100,
        "build_logs": "full build log",
        "recent_logs": ["step 1", "step 2", "done"],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = decoded_path(request)
        base = f"/datamint/api/v1/deploy-model/status/{api_ids.resource_id}"
        if request.method == "GET" and path == f"{base}/stream":
            return httpx.Response(200, content=sse_body)
        if request.method == "GET" and path == base:
            return httpx.Response(200, json=final_payload)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    job = DeployJob(id=api_ids.resource_id, status="queued", model_name="my-model")

    with make_client(handler) as client:
        deploy_api = DeployModelApi(api_config, client=client)
        deploy_api.wait(job)

    assert job.status == "completed"
    assert job.progress_percentage == 100
    assert job.build_logs == "full build log"
    assert job.recent_logs == "step 1\nstep 2\ndone"
    assert "my-model" in job._repr_html_()


def test_deploy_wait_propagates_callback_errors_without_polling(
    api_config: ApiConfig,
    api_ids,
    make_client,
    decoded_path,
) -> None:
    sse_body = b'data: {"status": "running", "recent_logs": ["line 1"]}\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        path = decoded_path(request)
        if request.method == "GET" and path == f"/datamint/api/v1/deploy-model/status/{api_ids.resource_id}/stream":
            return httpx.Response(200, content=sse_body)
        raise AssertionError(f"Unexpected polling request: {request.method} {request.url}")

    job = DeployJob(id=api_ids.resource_id, status="queued", model_name="my-model")

    def failing_callback(updated: DeployJob) -> None:
        assert updated.recent_logs == "line 1"
        assert "line 1" in updated._repr_html_()
        raise ValueError("callback boom")

    with make_client(handler) as client:
        deploy_api = DeployModelApi(api_config, client=client)
        with pytest.raises(ValueError, match="callback boom"):
            deploy_api.wait(job, on_status=failing_callback)


def test_deploy_stream_logs_resets_sse_event_name_after_start(
    api_config: ApiConfig,
    api_ids,
    make_client,
    decoded_path,
) -> None:
    sse_body = (
        b'event: start\n'
        b'data: {"job_id": "123"}\n\n'
        b'data: {"line": "Step 1/5"}\n\n'
        b'data: {"line": "Step 2/5"}\n\n'
        b'event: end\n'
        b'data: {}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        path = decoded_path(request)
        if request.method == "GET" and path == f"/datamint/api/v1/deploy-model/logs/{api_ids.resource_id}/stream":
            return httpx.Response(200, content=sse_body)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with make_client(handler) as client:
        deploy_api = DeployModelApi(api_config, client=client)
        lines = list(deploy_api.stream_logs(api_ids.resource_id))

    assert lines == ["Step 1/5", "Step 2/5"]


def test_deploy_streams_disable_idle_read_timeout(
    api_config: ApiConfig,
    api_ids,
    make_client,
    decoded_path,
) -> None:
    seen_timeouts: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_timeouts.append(dict(request.extensions.get("timeout", {})))
        path = decoded_path(request)
        if path == f"/datamint/api/v1/deploy-model/status/{api_ids.resource_id}/stream":
            return httpx.Response(200, content=b'data: {"status": "completed"}\n\n')
        if path == f"/datamint/api/v1/deploy-model/logs/{api_ids.resource_id}/stream":
            return httpx.Response(200, content=b'event: end\ndata: {}\n\n')
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with make_client(handler) as client:
        deploy_api = DeployModelApi(api_config, client=client)
        list(deploy_api.stream_status(api_ids.resource_id))
        list(deploy_api.stream_logs(api_ids.resource_id))

    assert seen_timeouts[0]["read"] is None
    assert seen_timeouts[1]["read"] is None


def test_deploy_wait_timeout_raises_without_polling_on_read_timeout(
    api_config: ApiConfig,
    api_ids,
    make_client,
    decoded_path,
    monkeypatch,
) -> None:
    from datamint.exceptions import JobTimeoutError

    now = [100.0]
    monkeypatch.setattr("datamint.api.endpoints.deploy_model_api.time.monotonic", lambda: now[0])

    def handler(request: httpx.Request) -> httpx.Response:
        path = decoded_path(request)
        if path == f"/datamint/api/v1/deploy-model/status/{api_ids.resource_id}/stream":
            now[0] = 110.0
            raise httpx.ReadTimeout("timed out", request=request)
        raise AssertionError(f"Unexpected polling request: {request.method} {request.url}")

    job = DeployJob(id=api_ids.resource_id, status="queued", model_name="my-model")

    with make_client(handler) as client:
        deploy_api = DeployModelApi(api_config, client=client)
        with pytest.raises(JobTimeoutError):
            deploy_api.wait(job, timeout=5.0)


def test_deploy_wait_enforces_deadline_across_keepalive_comments(
    api_config: ApiConfig,
    api_ids,
    make_client,
    decoded_path,
    monkeypatch,
) -> None:
    from datamint.exceptions import JobTimeoutError

    now = [100.0]
    monkeypatch.setattr("datamint.api.endpoints.deploy_model_api.time.monotonic", lambda: now[0])

    class KeepaliveStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b": keepalive\n"
            now[0] = 106.0
            yield b": keepalive\n"

    def handler(request: httpx.Request) -> httpx.Response:
        path = decoded_path(request)
        if path == f"/datamint/api/v1/deploy-model/status/{api_ids.resource_id}/stream":
            return httpx.Response(200, stream=KeepaliveStream())
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    job = DeployJob(id=api_ids.resource_id, status="queued", model_name="my-model")

    with make_client(handler) as client:
        deploy_api = DeployModelApi(api_config, client=client)
        with pytest.raises(JobTimeoutError):
            deploy_api.wait(job, timeout=5.0)


def test_deploy_wait_closes_active_log_response_on_early_exit(
    api_config: ApiConfig,
    api_ids,
    make_client,
    decoded_path,
) -> None:
    import threading

    log_stream_started = threading.Event()
    log_stream_closed = threading.Event()
    release_log_stream = threading.Event()

    class BlockingLogStream(httpx.SyncByteStream):
        def __iter__(self):
            log_stream_started.set()
            release_log_stream.wait(timeout=5.0)
            yield b'data: {"line": "late"}\n\n'

        def close(self):
            log_stream_closed.set()
            release_log_stream.set()

    def handler(request: httpx.Request) -> httpx.Response:
        path = decoded_path(request)
        base = f"/datamint/api/v1/deploy-model"
        if path == f"{base}/logs/{api_ids.resource_id}/stream":
            return httpx.Response(200, stream=BlockingLogStream())
        if path == f"{base}/status/{api_ids.resource_id}/stream":
            assert log_stream_started.wait(timeout=2.0)
            return httpx.Response(200, content=b'data: {"status": "completed"}\n\n')
        if path == f"{base}/status/{api_ids.resource_id}":
            return httpx.Response(
                200,
                json={"job_id": api_ids.resource_id, "status": "completed", "model_name": "my-model"},
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    job = DeployJob(id=api_ids.resource_id, status="queued", model_name="my-model")

    with make_client(handler) as client:
        deploy_api = DeployModelApi(api_config, client=client)
        deploy_api.wait(job, on_log=lambda line: None)

    assert log_stream_closed.is_set()
