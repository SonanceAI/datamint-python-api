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
