import logging
import os
from collections.abc import Sequence
from datetime import date
from typing import TYPE_CHECKING, Any, Literal, overload

from typing_extensions import override

from datamint.entities.annotation_worklist import AnnotationWorklist
from datamint.utils.date_utils import to_iso_date_str

from ..entity_base_api import CreatableEntityApi, UpdatableEntityApi

if TYPE_CHECKING:
    from datamint.entities import Project
    from datamint.entities.resource import Resource

_LOGGER = logging.getLogger(__name__)


class AnnotationWorklistApi(CreatableEntityApi[AnnotationWorklist],
                            UpdatableEntityApi[AnnotationWorklist]):

    def __init__(self, config: Any, client: Any = None) -> None:
        super().__init__(config, AnnotationWorklist, 'annotationsets', client)

    @overload
    def create(self,
               name: str,
               resource_ids: list[str] | None = None,
               description: str | None = None,
               annotations: list[dict] | None = None,
               annotators: list[dict] | None = None,
               frame_labels: list[str] | None = None,
               image_labels: list[str] | None = None,
               segmentation_data: dict | None = None,
               viewable_ai_annotations: list[str] | None = None,
               editable_ai_annotations: list[str] | None = None,
               project: 'str | Project | None' = None,
               return_url: str | None = None,
               viewable_ai_segmentations: list[str] | None = None,
               editable_ai_segmentations: list[str] | None = None,
               *,
               resources: 'Sequence[str | Resource] | None' = None,
               return_entity: Literal[True] = True,
               exists_ok: bool = False
               ) -> AnnotationWorklist: ...

    @overload
    def create(self,
               name: str,
               resource_ids: list[str] | None = None,
               description: str | None = None,
               annotations: list[dict] | None = None,
               annotators: list[dict] | None = None,
               frame_labels: list[str] | None = None,
               image_labels: list[str] | None = None,
               segmentation_data: dict | None = None,
               viewable_ai_annotations: list[str] | None = None,
               editable_ai_annotations: list[str] | None = None,
               project: 'str | Project | None' = None,
               return_url: str | None = None,
               viewable_ai_segmentations: list[str] | None = None,
               editable_ai_segmentations: list[str] | None = None,
               *,
               resources: 'Sequence[str | Resource] | None' = None,
               return_entity: Literal[False],
               exists_ok: bool = False
               ) -> str: ...

    @override
    def create(self,
               name: str,
               resource_ids: list[str] | None = None,
               description: str | None = None,
               annotations: list[dict] | None = None,
               annotators: list[dict] | None = None,
               frame_labels: list[str] | None = None,
               image_labels: list[str] | None = None,
               segmentation_data: dict | None = None,
               viewable_ai_annotations: list[str] | None = None,
               editable_ai_annotations: list[str] | None = None,
               project: 'str | Project | None' = None,
               return_url: str | None = None,
               viewable_ai_segmentations: list[str] | None = None,
               editable_ai_segmentations: list[str] | None = None,
               *,
               resources: 'Sequence[str | Resource] | None' = None,
               return_entity: bool = True,
               exists_ok: bool = False,
               ) -> str | AnnotationWorklist:
        """Create a new annotation worklist.

        Args:
            name: Name of the annotation worklist.
            resource_ids: Legacy alias for ``resources`` (list of resource ID strings).
            resources: Sequence of resource IDs or ``Resource`` instances to include.
            description: Optional description.
            annotations: Optional list of annotation spec dicts. Each dict should have:
                - ``type`` (required): annotation type enum.
                - ``identifier`` (optional): non-empty string.
                - ``required`` (required): boolean.
                - ``scope`` (required): scope enum.
                - ``values`` (optional): string array.
            annotators: Optional list of annotator dicts. Each dict should have:
                - ``email`` (required): valid email.
                - ``expertise_level`` (optional): one of ``learner``, ``trained``, ``expert``.
                - ``requires_review`` (optional): True or False
            frame_labels: Optional list of frame label names.
            image_labels: Optional list of image label names.
            segmentation_data: Optional segmentation group definition dict with keys:
                - ``segmentationValueType`` (required): one of ``single_label``, ``multi_label``, ``float``.
                - ``definitions`` (required): array of definition dicts.
            viewable_ai_annotations: Optional list of AI annotation identifiers to display.
            editable_ai_annotations: Optional list of AI annotation identifiers to allow editing.
            project: Optional project ID or Project instance to associate with this worklist.
            return_url: Optional URL to redirect after annotation.
            viewable_ai_segmentations: Optional identifiers of AI segmentations annotators see read-only.
            editable_ai_segmentations: Optional identifiers of AI segmentations annotators may start from and edit.
                They must also be in `viewable_ai_segmentations`, since the worklist only returns
                AI segmentations that are viewable.

        Returns:
            The ID of the created annotation set.
        """
        resolved_resource_ids = self._resolve_entity_ids_arg(
            resources,
            resource_ids,
            entities_name='resources',
            ids_name='resource_ids',
            required=True,
            method_name='create',
        )
        payload: dict = {'name': name, 'resource_ids': resolved_resource_ids}
        if description is not None:
            payload['description'] = description
        if annotations is not None:
            payload['annotations'] = annotations
        if annotators is not None:
            payload['annotators'] = annotators
        if frame_labels is not None:
            payload['frame_labels'] = frame_labels
        if image_labels is not None:
            payload['image_labels'] = image_labels
        if segmentation_data is not None:
            payload['segmentation_data'] = segmentation_data
        if viewable_ai_annotations is not None:
            payload['viewable_ai_annotations'] = viewable_ai_annotations
        if editable_ai_annotations is not None:
            payload['editable_ai_annotations'] = editable_ai_annotations
        if project is not None:
            payload['project_id'] = self._entid(project)
        if return_url is not None:
            payload['return_url'] = return_url
        if viewable_ai_segmentations is not None:
            payload['viewable_ai_segmentations'] = viewable_ai_segmentations
        if editable_ai_segmentations is not None:
            payload['editable_ai_segmentations'] = editable_ai_segmentations
        return self._create(payload, return_entity=return_entity, exists_ok=exists_ok)

    def add_ai_segmentations(self,
                             worklist: 'str | AnnotationWorklist',
                             identifiers: list[str],
                             editable: bool = True) -> None:
        """Show AI segmentations to the annotators of a worklist, keeping the ones already set.

        Args:
            worklist: The annotation worklist ID or AnnotationWorklist instance.
            identifiers: Identifiers of the AI segmentations.
            editable: If ``True``, annotators may start from them and edit; otherwise they are read-only.
                Editable ones are added to the viewable ones too, since the worklist only returns
                AI segmentations that are viewable.
        """
        details = self._make_entity_request('GET', worklist).json()
        keys = [('viewable_ai_segs', 'viewable_ai_segmentations')]
        if editable:
            keys.append(('editable_ai_segs', 'editable_ai_segmentations'))
        payload = {}
        for current_key, payload_key in keys:
            current = details.get(current_key) or []
            merged = current + [i for i in identifiers if i not in current]
            if merged != current:
                payload[payload_key] = merged
        if payload:
            self._make_entity_request('PATCH', worklist, json=payload)

    @staticmethod
    def segment_schema(identifiers: Sequence[str],
                       annotations: list[dict] | None = None,
                       segmentation_group: dict | None = None,
                       segmentation_value_type: str = 'single_label',
                       ) -> dict:
        """Build the `annotations` and `segmentation_data` fields of a worklist with the given segments.

        Args:
            identifiers: Identifiers of the segments.
            annotations: Annotation specs already set, kept as they are.
            segmentation_group: Segment definitions already set, as returned by the server
                (``{identifier: {'color': [r, g, b, a], 'index': int}}``), kept as they are.
            segmentation_value_type: ``'single_label'`` (default) or ``'multi_label'``.

        Returns:
            The payload with both fields, or an empty dict if all segments are already set.
        """
        annotations = list(annotations or [])
        segmentation_group = segmentation_group or {}
        identifiers = list(dict.fromkeys(identifiers))
        spec_ids = {a.get('identifier') for a in annotations if a.get('type') == 'segmentation'}
        new_specs = [i for i in identifiers if i not in spec_ids]
        new_defs = [i for i in identifiers if i not in segmentation_group]
        if not new_specs and not new_defs:
            return {}

        annotations += [{'type': 'segmentation', 'identifier': i, 'scope': 'frame', 'required': False}
                        for i in new_specs]
        definitions = sorted(({'identifier': k, 'color': list(v['color'][:3]), 'index': v['index']}
                              for k, v in segmentation_group.items()),
                             key=lambda d: d['index'])
        if new_defs:
            from datamint.utils.visualization import generate_color_palette
            next_index = max((d['index'] for d in definitions), default=0) + 1
            colors = generate_color_palette(next_index - 1 + len(new_defs))[next_index - 1:]
            definitions += [{'identifier': i, 'color': list(c), 'index': next_index + n}
                            for n, (i, c) in enumerate(zip(new_defs, colors))]
        return {'annotations': annotations,
                'segmentation_data': {'segmentationValueType': segmentation_value_type,
                                      'definitions': definitions}}

    def add_segments(self,
                     worklist: 'str | AnnotationWorklist',
                     identifiers: Sequence[str]) -> None:
        """Add segments to the annotation schema of a worklist, keeping the ones already set.

        Args:
            worklist: The annotation worklist ID or AnnotationWorklist instance.
            identifiers: Identifiers of the segments.
        """
        details = self._make_entity_request('GET', worklist).json()
        payload = self.segment_schema(identifiers,
                                      annotations=details.get('annotations'),
                                      segmentation_group=details.get('segmentation_group'),
                                      segmentation_value_type=details.get('segmentation_type') or 'single_label')
        if payload:
            self._make_entity_request('PATCH', worklist, json=payload)

    def update_segmentation_group(self,
                                  worklist_id: 'str | AnnotationWorklist | None' = None,
                                  definitions: list[dict] | None = None,
                                  segmentation_value_type: str = 'single_label',
                                  renames: list[str] | None = None) -> None:
        """Replace the segmentation-group definitions for an annotation worklist.

        Args:
            worklist_id: The annotation worklist ID or AnnotationWorklist instance.
            definitions: List of definition dicts with keys ``identifier``,
                ``color``, and ``index``.
            segmentation_value_type: ``'single_label'`` (default) or
                ``'multi_label'``.
            renames: Optional rename pairs (old→new identifier strings).
        """
        if worklist_id is None:
            raise TypeError("update_segmentation_group() missing required argument: 'worklist_id'")
        if definitions is None:
            raise TypeError("update_segmentation_group() missing required argument: 'definitions'")

        payload: dict = {
            'segmentationData': {
                'segmentationValueType': segmentation_value_type,
                'definitions': definitions,
            }
        }
        if renames is not None:
            payload['renames'] = renames
        self._make_entity_request('PUT', worklist_id,
                                  'segmentation-group',
                                  json=payload)

    def get_segmentation_group(self,
                               worklist_id: str | None = None) -> dict:
        """Get the segmentation group for a given worklist ID.

        Args:
            worklist_id: The annotation worklist ID.
        """
        if worklist_id is None:
            raise TypeError("get_segmentation_group() missing required argument: 'worklist_id'")

        return self._make_entity_request('GET',
                                         worklist_id,
                                         'segmentation-group').json()

    def get_list(self, limit: int | None = None, **kwargs) -> list[AnnotationWorklist]:
        """Not supported: there is no server endpoint to list worklists across all projects.

        Use :meth:`get_by_project` instead.
        """
        raise NotImplementedError(
            "AnnotationWorklistApi.get_list()/get_all() is not supported. Use "
            "get_by_project(project) to list the worklists for a specific project."
        )

    def get_by_project(self, project: 'str | Project') -> list[AnnotationWorklist]:
        """Get the worklist IDs associated with a project.

        Args:
            project: The project ID or Project instance.

        Returns:
            List of worklist IDs.
        """
        proj_id = CreatableEntityApi._entid(project)
        response = self._make_request('GET',
                                      endpoint=f'projects/{proj_id}/worklists')
        ret = []
        remap_keys = {'worklist_id': 'id', 'worklist_name': 'name'}
        for item in response.json():
            for old_key, new_key in remap_keys.items():
                if old_key in item:
                    if new_key in item:
                        _LOGGER.warning(f"Key conflict when remapping '{old_key}' to '{new_key}' in response item: "
                                        " both keys are present. Keeping original keys.")
                    else:
                        item[new_key] = item.pop(old_key)
            ret.append(self._init_entity_obj(**item))
        return ret

    def delete_segmentation_group(
        self,
        worklist_id: str | None = None,
        identifier: str | None = None,
    ) -> None:
        """Delete a specific segmentation group from a worklist.

        Args:
            worklist_id: The annotation worklist ID.
            identifier: The segmentation group identifier to delete.
        """
        if worklist_id is None:
            raise TypeError("delete_segmentation_group() missing required argument: 'worklist_id'")
        if identifier is None:
            raise TypeError("delete_segmentation_group() missing required argument: 'identifier'")

        self._make_entity_request('DELETE', worklist_id,
                                  f'segmentation-group/{identifier}')

    def get_annotator_status(
        self,
        worklist_id: str | None = None,
        annotator_email: str | None = None,
    ) -> dict:
        """Get a specific annotator's progress status within a worklist.

        Args:
            worklist_id: The annotation worklist ID.
            annotator_email: The annotator's email address.

        Returns:
            Dict with annotator status information.
        """
        if worklist_id is None:
            raise TypeError("get_annotator_status() missing required argument: 'worklist_id'")
        if annotator_email is None:
            raise TypeError("get_annotator_status() missing required argument: 'annotator_email'")

        return self._make_entity_request('GET', worklist_id,
                                         f'users/{annotator_email}').json()

    def get_segmentations(
        self,
        worklist_id: str | None = None,
        resource: 'str | Resource | None' = None,
        all: bool = True,
        annotator_email: str | None = None,
    ) -> list[dict]:
        """Get all segmentations for a resource within a worklist.

        Args:
            worklist_id: The annotation worklist ID.
            resource: The resource unique id or a Resource instance.
            all: Whether to get all segmentations.
            annotator_email: Optional annotator email filter.

        Returns:
            List of segmentation objects.
        """
        if worklist_id is None:
            raise TypeError("get_segmentations() missing required argument: 'worklist_id'")
        if resource is None:
            raise TypeError("get_segmentations() missing required argument: 'resource'")
        resource_id_str = self._entid(resource)

        params: dict[str, bool | str] = {'all': all}
        if annotator_email is not None:
            params['annotator'] = annotator_email
        return self._make_entity_request('GET', worklist_id,
                                         f'resources/{resource_id_str}/segmentations',
                                         params=params).json()

    def get_annotations(
        self,
        worklist_id: str | None = None,
        resource: 'str | Resource | None' = None,
        all: bool = True,
        annotator_email: str | None = None,
    ) -> list[dict]:
        """Get all annotations (non-segmentation types) for a resource within a worklist.

        Args:
            worklist_id: The annotation worklist ID.
            resource: The resource unique id or a Resource instance.
            all: Whether to get all annotations.
            annotator_email: Optional annotator email filter.

        Returns:
            List of annotation objects.
        """
        if worklist_id is None:
            raise TypeError("get_annotations() missing required argument: 'worklist_id'")
        if resource is None:
            raise TypeError("get_annotations() missing required argument: 'resource'")
        resource_id_str = self._entid(resource)

        params: dict[str, bool | str] = {'all': all}
        if annotator_email is not None:
            params['annotator'] = annotator_email
        return self._make_entity_request('GET', worklist_id,
                                         f'resources/{resource_id_str}/annotations',
                                         params=params).json()

    def get_ai_segmentations(
        self,
        worklist_id: str | None = None,
        resource: 'str | Resource | None' = None,
    ) -> list[dict]:
        """Get AI-generated segmentations for a resource within a worklist.

        Args:
            worklist_id: The annotation worklist ID.
            resource: The resource unique id or a Resource instance.

        Returns:
            List of AI segmentation objects.
        """
        if worklist_id is None:
            raise TypeError("get_ai_segmentations() missing required argument: 'worklist_id'")
        if resource is None:
            raise TypeError("get_ai_segmentations() missing required argument: 'resource'")
        resource_id_str = self._entid(resource)

        return self._make_entity_request('GET', worklist_id,
                                         f'resources/{resource_id_str}/ai_segmentations').json()

    def upload_annotations(
        self,
        worklist_id: str | None = None,
        resource: 'str | Resource | None' = None,
        payload: str | None = None,
        images: list[Any] | None = None,
    ) -> dict:
        """Upload one or more resource segmentations.

        The endpoint expects multipart form data with:
        - ``payload``: required JSON string containing a JSON array of segmentation items.
        - ``images``: optional file field (up to 100 files).

        Each payload item shape:
        - ``id``: UUID, optional.
        - ``identifier``: string, expected.
        - ``frame_index``: number, expected.
        - ``width``: number, expected.
        - ``height``: number, expected.
        - ``set_name``: string or null, optional.
        - ``geometry``: any value, optional.

        Args:
            worklist_id: The annotation worklist ID.
            resource: The resource unique id or a Resource instance.
            payload: A JSON string containing an array of segmentation items.
            images: Optional list of file-like objects or file paths to upload.

        Returns:
            Response dict with created annotation info.
        """
        if worklist_id is None:
            raise TypeError("upload_annotations() missing required argument: 'worklist_id'")
        if resource is None:
            raise TypeError("upload_annotations() missing required argument: 'resource'")
        if payload is None:
            raise TypeError("upload_annotations() missing required argument: 'payload'")
        resource_id_str = self._entid(resource)

        if images is not None:
            # httpx accepts a list of repeated multipart tuples; a dict can only
            # hold one value per field name and would drop all but the last image.
            files: list[tuple[str, tuple[str, Any]]] = []
            opened_files: list = []
            try:
                for i, img in enumerate(images):
                    if hasattr(img, 'read'):
                        raw_name = getattr(img, 'name', f'image_{i}')
                        try:
                            filename = os.path.basename(os.fspath(raw_name))
                        except TypeError:
                            filename = str(raw_name)
                        files.append(('images', (filename, img)))
                    else:
                        f = open(img, 'rb')
                        opened_files.append(f)
                        files.append(('images', (os.path.basename(os.fspath(img)), f)))
                return self._make_entity_request('POST', worklist_id,
                                                 f'resources/{resource_id_str}/segmentations',
                                                 files=files, data={'payload': payload}).json()
            finally:
                for f in opened_files:
                    f.close()
        else:
            return self._make_entity_request('POST', worklist_id,
                                             f'resources/{resource_id_str}/segmentations',
                                             data={'payload': payload}).json()

    def update_annotation_status(
        self,
        worklist_id: str | None = None,
        resource: 'str | Resource | None' = None,
        status: Literal['opened', 'annotated', 'closed', 'approved', 'revision_request'] = 'closed',
        annotator_email: str | None = None,
        message: str | None = None,
        path: str | None = None,
    ) -> list[dict]:
        """Update the annotation status for a resource within a worklist.

        Args:
            worklist_id: The annotation worklist ID.
            resource: The resource unique id or a Resource instance.
            status: New status (opened, annotated, closed, approved, revision_request).
            annotator_email: Optional annotator email.
            message: Optional message.
            path: Optional path.

        Returns:
            List of objects with updated status information.
        """
        if worklist_id is None:
            raise TypeError("update_annotation_status() missing required argument: 'worklist_id'")
        if resource is None:
            raise TypeError("update_annotation_status() missing required argument: 'resource'")
        resource_id_str = self._entid(resource)

        payload = {'status': status}
        if annotator_email is not None:
            payload['annotator'] = annotator_email
        if message is not None:
            payload['message'] = message
        if path is not None:
            payload['path'] = path
        return self._make_entity_request('POST', worklist_id,
                                         f'resources/{resource_id_str}/status',
                                         json=payload).json()

    def set_annotator(
        self,
        worklist_id: str | None = None,
        user_id: str | None = None,
        status: Literal['active', 'frozen'] | None = None,
        expertise_level: Literal['learner', 'trained', 'expert'] | None = None,
        return_url: str | None = None,
    ) -> dict:
        """Set or update an annotator's status and expertise level in a worklist.

        Args:
            worklist_id: The annotation worklist ID.
            user_id: The user's UUID.
            status: Annotator status (active or frozen).
            expertise_level: Expertise level (learner, trained, or expert).
            return_url: Optional return URL.

        Returns:
            Response dict with created annotator info.
        """
        if worklist_id is None:
            raise TypeError("set_annotator() missing required argument: 'worklist_id'")
        if user_id is None:
            raise TypeError("set_annotator() missing required argument: 'user_id'")
        if status is None:
            raise TypeError("set_annotator() missing required argument: 'status'")
        if expertise_level is None:
            raise TypeError("set_annotator() missing required argument: 'expertise_level'")

        payload = {
            'status': status,
            'expertise_level': expertise_level,
        }
        if return_url is not None:
            payload['return_url'] = return_url
        return self._make_entity_request('POST', worklist_id,
                                         f'annotators/{user_id}',
                                         json=payload).json()

    def remove_annotator(
        self,
        worklist_id: str | None = None,
        user_id: str | None = None,
    ) -> None:
        """Remove an annotator from a worklist.

        Args:
            worklist_id: The annotation worklist ID.
            user_id: The user's UUID.
        """
        if worklist_id is None:
            raise TypeError("remove_annotator() missing required argument: 'worklist_id'")
        if user_id is None:
            raise TypeError("remove_annotator() missing required argument: 'user_id'")

        self._make_request('DELETE',
                           f'/annotationsets/{worklist_id}/annotators/{user_id}')

    def update_resources(
        self,
        worklist_id: str | None = None,
        resource_ids_to_add: list[str] | None = None,
        resource_ids_to_delete: list[str] | None = None,
        *,
        resources_to_add: 'Sequence[str | Resource] | None' = None,
        resources_to_delete: 'Sequence[str | Resource] | None' = None,
    ) -> dict:
        """Add or remove resources from a worklist.

        Args:
            worklist_id: The annotation worklist ID.
            resource_ids_to_add: Legacy alias for ``resources_to_add`` (list of resource ID strings).
            resource_ids_to_delete: Legacy alias for ``resources_to_delete`` (list of resource ID strings).
            resources_to_add: Optional sequence of resource IDs or ``Resource`` instances to add.
            resources_to_delete: Optional sequence of resource IDs or ``Resource`` instances to delete.

        Returns:
            Response dict with updated worklist info.
        """
        if worklist_id is None:
            raise TypeError("update_resources() missing required argument: 'worklist_id'")

        resolved_to_add = self._resolve_entity_ids_arg(
            resources_to_add,
            resource_ids_to_add,
            entities_name='resources_to_add',
            ids_name='resource_ids_to_add',
        )
        resolved_to_delete = self._resolve_entity_ids_arg(
            resources_to_delete,
            resource_ids_to_delete,
            entities_name='resources_to_delete',
            ids_name='resource_ids_to_delete',
        )

        payload: dict = {}
        if resolved_to_add is not None:
            payload['resource_ids_to_add'] = resolved_to_add
        if resolved_to_delete is not None:
            payload['resource_ids_to_delete'] = resolved_to_delete
        return self._make_entity_request('POST', worklist_id, 'resources',
                                         json=payload).json()

    def get_annotation_statuses(
        self,
        worklist_id: str | None = None,
        status: str | None = None,
        user_id: str | None = None,
        resource: 'str | Resource | None' = None,
    ) -> list[dict]:
        """Get annotation statuses for a worklist.

        Args:
            worklist_id: The annotation worklist ID.
            status: Optional status filter. Allowed values: ``opened``, ``annotated``,
                ``closed``, ``approved``, ``revision_request``.
            user_id: Optional user ID filter.
            resource: Optional resource unique id, or Resource instance, filter.

        Returns:
            List of annotation status dicts.
        """
        if worklist_id is None:
            raise TypeError("get_annotation_statuses() missing required argument: 'worklist_id'")

        params: dict[str, str | list[str]] = {}
        if status is not None:
            params['status'] = status
        if user_id is not None:
            params['user_id'] = user_id
        if resource is not None:
            params['resource_id'] = self._entid(resource)
        return self._make_entity_request('GET', worklist_id,
                                         'annotation-statuses',
                                         params=params or None).json()

    def reset_annotator_status(
        self,
        worklist_id: str | None = None,
        resource: 'str | Resource | None' = None,
        annotator_email: str | None = None,
    ) -> None:
        """Reset one annotator's resource status and delete related annotations.

        Args:
            worklist_id: The annotation worklist ID.
            resource: The resource unique id or a Resource instance.
            annotator_email: The annotator's email address.
        """
        if worklist_id is None:
            raise TypeError("reset_annotator_status() missing required argument: 'worklist_id'")
        if resource is None:
            raise TypeError("reset_annotator_status() missing required argument: 'resource'")
        if annotator_email is None:
            raise TypeError("reset_annotator_status() missing required argument: 'annotator_email'")
        resource_id_str = self._entid(resource)

        self._make_entity_request('DELETE', worklist_id,
                                   f'resources/{resource_id_str}/annotator/{annotator_email}/status-reset')

    def get_annotators_statistics(
        self,
        worklist_id: str | None = None,
        annotator_email: str | None = None,
    ) -> list[dict]:
        """Get annotator statistics for a worklist.

        Args:
            worklist_id: The annotation worklist ID.
            annotator_email: Optional annotator email filter.

        Returns:
            List of per-annotator stat dicts.
        """
        if worklist_id is None:
            raise TypeError("get_annotators_statistics() missing required argument: 'worklist_id'")

        params: dict[str, str] | None = None
        if annotator_email is not None:
            params = {'email': annotator_email}
        return self._make_entity_request('GET', worklist_id,
                                         'annotators-statistic',
                                         params=params).json()

    def get_annotations_statistics(
        self,
        worklist_id: str | None = None,
    ) -> list[dict]:
        """Get annotation statistics for a worklist.

        Args:
            worklist_id: The annotation worklist ID.

        Returns:
            List of annotation stat objects.
        """
        if worklist_id is None:
            raise TypeError("get_annotations_statistics() missing required argument: 'worklist_id'")

        return self._make_entity_request('GET', worklist_id,
                                         'annotations-statistic').json()

    def download_annotations(
        self,
        worklist_id: str | None = None,
        from_date: date | str | None = None,
        to_date: date | str | None = None,
        annotators: list[str] | None = None,
        annotations: list[str] | None = None,
        format: str = 'csv',
    ) -> bytes:
        """Download annotations as a streamed file.

        Args:
            worklist_id: The annotation worklist ID.
            from_date: Optional start date filter (``date`` or ISO date string).
            to_date: Optional end date filter (``date`` or ISO date string).
            annotators: Optional list of annotator emails. Accepts either a repeated/array
                input or a comma-separated string.
            annotations: Optional list of annotation identifiers. Accepts either a repeated/array
                input or a comma-separated string.
            format: Export format. Allowed values: ``csv`` (default), ``excel``.

        Returns:
            The raw bytes of the downloaded file.
        """
        if worklist_id is None:
            raise TypeError("download_annotations() missing required argument: 'worklist_id'")

        params: dict[str, str | list[str]] = {'format': format}
        if from_date is not None:
            params['from'] = to_iso_date_str(from_date)
        if to_date is not None:
            params['to'] = to_iso_date_str(to_date)
        if annotators is not None:
            params['annotators[]'] = annotators
        if annotations is not None:
            params['annotations[]'] = annotations
        response = self._make_entity_request('GET', worklist_id,
                                             'download-annotations',
                                             params=params or None)
        return response.content

    def upload_segmentation_group(
        self,
        worklist_id: str | None = None,
        file: Any = None,
        replace_existing: bool = True,
    ) -> dict:
        """Upload a segmentation group definition file to an annotation set.

        Args:
            worklist_id: The annotation worklist ID.
            file: The file to upload. Must have one of these extensions:
                ``.yaml``, ``.yml``, ``.csv``, ``.json``. Maximum size: 10 MB.
            replace_existing: Whether to replace existing segmentation data.

        Returns:
            Response dict with created segmentation group info.
        """
        if worklist_id is None:
            raise TypeError("upload_segmentation_group() missing required argument: 'worklist_id'")
        if file is None:
            raise TypeError("upload_segmentation_group() missing required argument: 'file'")

        # Use multipart form data for file upload
        if hasattr(file, 'read'):
            file_data = file.read()
            raw_name = getattr(file, 'name', None)
        elif isinstance(file, (str, os.PathLike)):
            with open(file, 'rb') as fh:
                file_data = fh.read()
            raw_name = file
        else:
            file_data = file
            raw_name = getattr(file, 'name', None)

        if isinstance(raw_name, (str, os.PathLike)):
            filename = os.path.basename(os.fspath(raw_name)) or 'segmentation.yaml'
        else:
            filename = 'segmentation.yaml'

        files = {'file': (filename, file_data)}
        data = {'replace_existing': str(replace_existing).lower()}
        return self._make_entity_request('POST', worklist_id,
                                         'segmentation-group/upload',
                                         files=files, data=data).json()
