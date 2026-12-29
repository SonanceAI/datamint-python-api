import httpx
import pytest

from datamint.api.base_api import ApiConfig
from datamint.api.endpoints.inference_api import InferenceApi
from datamint.exceptions import ItemNotFoundError, ModelNotDeployedError


def test_predict_image_raises_model_not_deployed_error(
    api_config: ApiConfig,
    make_client,
    decoded_path,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = decoded_path(request)
        if request.method == "POST" and path == "/datamint/api/v1/model-inference/predict-image":
            return httpx.Response(
                404,
                json={"detail": "No deployed image found for model 'my_model:champion'. Please deploy the model first."},
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with make_client(handler) as client:
        inference_api = InferenceApi(api_config, client=client)

        with pytest.raises(ModelNotDeployedError) as excinfo:
            inference_api.predict_image("my_model", resource_id="11111111-1111-1111-1111-111111111111")

    err = excinfo.value
    assert err.model_name == "my_model"
    assert err.model_version is None
    assert err.model_alias is None
    assert "not deployed" in str(err)
    assert "api.deploy.start('my_model')" in str(err)


def test_predict_image_unrelated_404_is_not_translated(
    api_config: ApiConfig,
    make_client,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "Model 'my_model' not found"})

    with make_client(handler) as client:
        inference_api = InferenceApi(api_config, client=client)

        with pytest.raises(ItemNotFoundError):
            inference_api.predict_image("my_model", resource_id="11111111-1111-1111-1111-111111111111")


def test_inference_api_get_status_and_stream_status(
    api_config: ApiConfig,
    api_ids,
    make_client,
    decoded_path,
) -> None:
    requests: list[httpx.Request] = []
    sse_body = b'data: {"status": "completed"}\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = decoded_path(request)
        base = f"/datamint/api/v1/model-inference/status/{api_ids.resource_id}"
        if request.method == "GET" and path == base:
            return httpx.Response(
                200,
                json={"job_id": api_ids.resource_id, "status": "completed", "model_name": "my-model"},
            )
        if request.method == "GET" and path == f"{base}/stream":
            return httpx.Response(200, content=sse_body)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with make_client(handler) as client:
        inference_api = InferenceApi(api_config, client=client)

        job = inference_api.get_status(job=api_ids.resource_id)
        events = list(inference_api.stream_status(job=api_ids.resource_id))

    assert job.id == api_ids.resource_id
    assert events == [{"status": "completed"}]


def test_inference_wait_updates_job_in_place_and_fetches_final_predictions(
    api_config: ApiConfig,
    api_ids,
    make_client,
    decoded_path,
) -> None:
    from datamint.entities.inferencejob import InferenceJob

    sse_body = (
        b'data: {"status": "running", "recent_logs": ["loading", "predicting"]}\n\n'
        b'data: {"status": "completed", "progress_percentage": 100}\n\n'
    )
    final_payload = {
        "job_id": api_ids.resource_id,
        "status": "completed",
        "model_name": "my-model",
        "progress_percentage": 100,
        "recent_logs": ["loading", "predicting", "done"],
        "result_data": {"predictions": [[]]},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = decoded_path(request)
        base = f"/datamint/api/v1/model-inference/status/{api_ids.resource_id}"
        if request.method == "GET" and path == f"{base}/stream":
            return httpx.Response(200, content=sse_body)
        if request.method == "GET" and path == base:
            return httpx.Response(200, json=final_payload)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    job = InferenceJob(id=api_ids.resource_id, status="pending", model_name="my-model")

    with make_client(handler) as client:
        inference_api = InferenceApi(api_config, client=client)
        inference_api.wait(job)

    assert job.status == "completed"
    assert job.recent_logs == "loading\npredicting\ndone"
    assert job.predictions == [[]]
    assert "my-model" in job._repr_html_()


def test_predict_image_sends_model_uri_for_cross_customer_reference(
    api_config: ApiConfig,
    api_ids,
    make_client,
    decoded_path,
) -> None:
    import json
    from unittest.mock import patch

    sent_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = decoded_path(request)
        if request.method == "POST" and path == "/datamint/api/v1/model-inference/predict-image":
            sent_payloads.append(json.loads(request.content))
            return httpx.Response(202, json={"job_id": api_ids.resource_id})
        if request.method == "GET" and path == f"/datamint/api/v1/model-inference/status/{api_ids.resource_id}":
            return httpx.Response(
                200,
                json={"job_id": api_ids.resource_id, "status": "queued", "model_name": "chest-xray"},
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with (
        make_client(handler) as client,
        patch("datamint.mlflow.tracking.fluent.get_active_project_id", return_value=api_ids.project_id),
    ):
        inference_api = InferenceApi(api_config, client=client)
        inference_api.predict_image("hospital-a/chest-xray", resource_id=api_ids.resource_id)

    assert len(sent_payloads) == 1
    payload = sent_payloads[0]
    assert payload["model_uri"] == "hospital-a/chest-xray"
    assert "model_name" not in payload
    assert "project_id" not in payload


def test_inference_stream_disables_idle_read_timeout_and_wait_enforces_deadline(
    api_config: ApiConfig,
    api_ids,
    make_client,
    decoded_path,
    monkeypatch,
) -> None:
    from datamint.entities.inferencejob import InferenceJob
    from datamint.exceptions import JobTimeoutError

    seen_timeouts: list[dict] = []
    now = [100.0]
    monkeypatch.setattr("datamint.api.endpoints.inference_api.time.monotonic", lambda: now[0])

    def handler(request: httpx.Request) -> httpx.Response:
        seen_timeouts.append(dict(request.extensions.get("timeout", {})))
        path = decoded_path(request)
        if path == f"/datamint/api/v1/model-inference/status/{api_ids.resource_id}/stream":
            if len(seen_timeouts) == 1:
                return httpx.Response(200, content=b'data: {"status": "completed"}\n\n')
            now[0] = 110.0
            raise httpx.ReadTimeout("timed out", request=request)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    job = InferenceJob(id=api_ids.resource_id, status="pending", model_name="my-model")
    with make_client(handler) as client:
        inference_api = InferenceApi(api_config, client=client)
        list(inference_api.stream_status(api_ids.resource_id))
        with pytest.raises(JobTimeoutError):
            inference_api.wait(job, timeout=5.0)

    assert seen_timeouts[0]["read"] is None
    assert seen_timeouts[1]["read"] == pytest.approx(5.0)


def test_inference_methods_accept_resource_objects_and_reject_conflicts(
    api_config: ApiConfig,
    api_ids,
    sample_resource: dict,
    make_client,
    decoded_path,
    json_body,
) -> None:
    from datamint.entities.resource import Resource

    res = Resource(**sample_resource)
    sent: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = decoded_path(request)
        if request.method == "POST" and path.startswith("/datamint/api/v1/model-inference"):
            sent.append((path, json_body(request)))
            return httpx.Response(202, json={"job_id": api_ids.resource_id})
        if request.method == "GET" and path == f"/datamint/api/v1/model-inference/status/{api_ids.resource_id}":
            return httpx.Response(
                200,
                json={"job_id": api_ids.resource_id, "status": "queued", "model_name": "my-model"},
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with make_client(handler) as client:
        inference_api = InferenceApi(api_config, client=client)

        inference_api.submit("my-model", resource=res)
        inference_api.submit("my-model", resources=[res, api_ids.resource_id_2])
        inference_api.predict_image("my-model", resource=res)
        inference_api.predict_frame("my-model", 0, resource=res)
        inference_api.predict_slice("my-model", 1, "axial", resource=res)
        inference_api.predict_volume("my-model", resource=res)
        inference_api.predict_image("my-model", resource_id=api_ids.resource_id)

        with pytest.raises(ValueError, match="not both"):
            inference_api.predict_image("my-model", resource=res, resource_id=api_ids.resource_id)
        with pytest.raises(ValueError, match="not both"):
            inference_api.submit("my-model", resources=[res], resource_ids=[api_ids.resource_id])

    base = "/datamint/api/v1/model-inference"
    assert [(p, b.get("resource_id"), b.get("resource_ids")) for p, b in sent] == [
        (base, api_ids.resource_id, None),
        (base, None, [api_ids.resource_id, api_ids.resource_id_2]),
        (f"{base}/predict-image", api_ids.resource_id, None),
        (f"{base}/predict-frame", api_ids.resource_id, None),
        (f"{base}/predict-slice", api_ids.resource_id, None),
        (f"{base}/predict-volume", api_ids.resource_id, None),
        (f"{base}/predict-image", api_ids.resource_id, None),
    ]
