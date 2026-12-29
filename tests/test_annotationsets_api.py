import httpx

from datamint.api.base_api import ApiConfig
from datamint.api.endpoints.annotationsets_api import AnnotationWorklistApi


def test_annotationsets_api_create_update_and_update_segmentation_group(
    api_config: ApiConfig,
    api_ids,
    make_client,
    decoded_path,
    json_body,
) -> None:
    requests: list[httpx.Request] = []
    definitions = [{"identifier": "tumor", "color": [255, 0, 0], "index": 1}]

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = decoded_path(request)
        if request.method == "POST" and path == "/annotationsets":
            return httpx.Response(200, json={"id": api_ids.annotation_set_id})
        if request.method == "PATCH" and path == f"/annotationsets/{api_ids.annotation_set_id}":
            return httpx.Response(200, json={"updated": True})
        if request.method == "PUT" and path == f"/annotationsets/{api_ids.annotation_set_id}/segmentation-group":
            return httpx.Response(200, json={"updated": True})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with make_client(handler) as client:
        annotationsets_api = AnnotationWorklistApi(api_config, client=client)

        annotation_set_id = annotationsets_api.create(
            name="Lung Worklist",
            resource_ids=[api_ids.resource_id],
            description="Simple worklist",
            annotators=[api_ids.email],
            return_entity=False,
        )
        annotationsets_api.update_segmentation_group(
            api_ids.annotation_set_id,
            definitions,
            renames=["old_tumor:new_tumor"],
        )

    assert annotation_set_id == api_ids.annotation_set_id


def test_annotationsets_api_accepts_resource_objects_and_validates_aliases(
    api_config: ApiConfig,
    api_ids,
    sample_resource: dict,
    make_client,
    decoded_path,
    json_body,
) -> None:
    import pytest

    from datamint.entities.resource import Resource

    res = Resource(**sample_resource)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = decoded_path(request)
        if request.method == "POST" and path == "/annotationsets":
            return httpx.Response(200, json={"id": api_ids.annotation_set_id})
        if request.method == "POST" and path == f"/annotationsets/{api_ids.annotation_set_id}/resources":
            return httpx.Response(200, json={"updated": True})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with make_client(handler) as client:
        annotationsets_api = AnnotationWorklistApi(api_config, client=client)

        annotationsets_api.create(
            name="Res Worklist",
            resources=[res, api_ids.resource_id_2],
            return_entity=False,
        )
        annotationsets_api.update_resources(
            api_ids.annotation_set_id,
            resources_to_add=[res],
            resources_to_delete=[api_ids.resource_id_2],
        )

        with pytest.raises(TypeError, match="resources"):
            annotationsets_api.create(name="Missing", return_entity=False)
        with pytest.raises(ValueError, match="not both"):
            annotationsets_api.create(
                name="Both",
                resource_ids=[api_ids.resource_id],
                resources=[res],
                return_entity=False,
            )
        with pytest.raises(ValueError, match="not both"):
            annotationsets_api.update_resources(
                api_ids.annotation_set_id,
                resource_ids_to_add=[api_ids.resource_id],
                resources_to_add=[res],
            )
        with pytest.raises(ValueError, match="not both"):
            annotationsets_api.update_resources(
                api_ids.annotation_set_id,
                resource_ids_to_delete=[api_ids.resource_id],
                resources_to_delete=[res],
            )

    assert json_body(requests[0])["resource_ids"] == [api_ids.resource_id, api_ids.resource_id_2]
    assert json_body(requests[1]) == {
        "resource_ids_to_add": [api_ids.resource_id],
        "resource_ids_to_delete": [api_ids.resource_id_2],
    }