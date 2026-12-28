import asyncio
import json
import logging
import os
from collections.abc import Generator, Sequence
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Literal, overload

import aiohttp
import httpx
import numpy as np
import pydicom
from medimgkit import ViewPlane
from medimgkit.format_detection import guess_type
from medimgkit.nifti_utils import DEFAULT_NIFTI_MIME
from nibabel.loadsave import load as nib_load
from nibabel.nifti1 import Nifti1Image
from PIL import Image
from tqdm.auto import tqdm

from datamint.api.dto import CreateAnnotationDto
from datamint.api.dto.annotation_dto import _normalize_model_uuid, _remove_none
from datamint.entities import Resource
from datamint.entities.annotations import (
    Annotation,
    AnnotationType,
    BoxAnnotation,
    CategoryAnnotation,
    CoordinateSystem,
    LineAnnotation,
    NumericAnnotation,
    PointAnnotation,
    RegionAnnotation,
    annotation_from_dict,
)
from datamint.exceptions import ItemNotFoundError, ServerError
from datamint.utils.date_utils import to_iso_date_str
from datamint.utils.nifti_utils import metadata_to_nifti_obj

from ..entity_base_api import ApiConfig, CreatableEntityApi, DeletableEntityApi

if TYPE_CHECKING:
    from datamint.entities import Project

    from .models_api import ModelsApi
    from .resources_api import ResourcesApi


_LOGGER = logging.getLogger(__name__)
_USER_LOGGER = logging.getLogger('user_logger')
MAX_NUMBER_DISTINCT_COLORS = 2048

# Annotation types the server can store as frame ranges.
_FRAME_RANGE_TYPES = {t.value for t in (AnnotationType.LABEL, AnnotationType.CATEGORY, AnnotationType.TEXT,
                                        AnnotationType.INTEGER, AnnotationType.FLOAT)}


def _sanitize_model_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Omit ``model_id`` and ``model_name`` when ``model_uuid`` is provided."""
    if payload.get('model_uuid') is not None:
        return {k: v for k, v in payload.items() if k not in ('model_id', 'model_name')}
    return payload


def _collapse_frame_predictions(annotations: Sequence[Annotation]) -> list[Annotation]:
    """Merge frame-scope classifications that differ only by frame into frame ranges.

    Consecutive frames of the same prediction become one ``frame_ranges`` entry, so a video
    classified frame by frame is stored as one row per run instead of one row per frame.
    
    Other annotations and isolated frames are returned unchanged.
    """
    
    result: list[Annotation] = []
    groups: dict[str, dict[int, Annotation]] = {}
    
    for ann in annotations:
        if (ann.annotation_type in _FRAME_RANGE_TYPES and ann.scope == 'frame'
                and ann.frame_index is not None and not ann.frame_ranges):

            key = json.dumps({**ann._to_create_dto().to_dict(), 'frame_index': None}, sort_keys=True, default=str)
            groups.setdefault(key, {})[ann.frame_index] = ann
        else:
            result.append(ann)

    for by_frame in groups.values():
        frames = sorted(by_frame)
        run_start = frames[0]
        for prev, frame in zip(frames, frames[1:] + [None]):
            if frame == prev + 1:
                continue
            first = by_frame[run_start]
            if prev == run_start:
                result.append(first)
            else:
                result.append(first.model_copy(update={'frame_index': None,
                                                       'frame_ranges': [(run_start, prev + 1)]}))
            run_start = frame
    return result


class AnnotationsApi(CreatableEntityApi[Annotation], DeletableEntityApi[Annotation]):
    def __init__(
        self,
        config: ApiConfig,
        client: httpx.Client | None = None,
        models_api: 'ModelsApi | None' = None,
        resources_api: 'ResourcesApi | None' = None,
    ) -> None:
        from .models_api import ModelsApi
        from .resources_api import ResourcesApi

        super().__init__(config, Annotation, 'annotations', client)
        self._models_api = ModelsApi(config, client=client) if models_api is None else models_api
        self._resources_api = (
            ResourcesApi(config, client=client, annotations_api=self)
            if resources_api is None
            else resources_api
        )

    def _init_entity_obj(self, **kwargs) -> Annotation:
        annotation = annotation_from_dict(kwargs)
        annotation._api = self
        return annotation

    @overload
    def get_list(self,
                 resource: str | Resource | Sequence[str | Resource] | None = None,
                 annotation_type: AnnotationType | str | None = None,
                 annotator_email: str | None = None,
                 from_date: date | str | None = None,
                 to_date: date | str | None = None,
                 dataset_id: str | None = None,
                 worklist_id: str | None = None,
                 status: Literal['new', 'published'] | None = None,
                 source: Literal['manual', 'imported', 'model_pipeline', 'model_deploy'] | None = None,
                 deleted: Literal['exclude', 'include', 'only'] | None = None,
                 load_ai_segmentations: bool | None = None,
                 limit: int | None = None,
                 group_by_resource: Literal[False] = False
                 ) -> Sequence[Annotation]: ...

    @overload
    def get_list(self,
                 resource: str | Resource | Sequence[str | Resource] | None = None,
                 annotation_type: AnnotationType | str | None = None,
                 annotator_email: str | None = None,
                 from_date: date | str | None = None,
                 to_date: date | str | None = None,
                 dataset_id: str | None = None,
                 worklist_id: str | None = None,
                 status: Literal['new', 'published'] | None = None,
                 source: Literal['manual', 'imported', 'model_pipeline', 'model_deploy'] | None = None,
                 deleted: Literal['exclude', 'include', 'only'] | None = None,
                 load_ai_segmentations: bool | None = None,
                 limit: int | None = None,
                 *,
                 group_by_resource: Literal[True]
                 ) -> Sequence[Sequence[Annotation]]: ...

    def get_list(  # type: ignore[override]
        self,
        resource: str | Resource | Sequence[str | Resource] | None = None,
        annotation_type: AnnotationType | str | None = None,
        annotator_email: str | None = None,
        from_date: date | str | None = None,
        to_date: date | str | None = None,
        dataset_id: str | None = None,
        worklist_id: str | None = None,
        status: Literal['new', 'published'] | None = None,
        source: Literal['manual', 'imported', 'model_pipeline', 'model_deploy'] | None = None,
        deleted: Literal['exclude', 'include', 'only'] | None = None,
        load_ai_segmentations: bool | None = None,
        limit: int | None = None,
        group_by_resource: bool = False,
        **kwargs: Any,
    ) -> Sequence[Annotation] | Sequence[Sequence[Annotation]]:
        """
        Retrieve a list of annotations with optional filtering.

        Args:
            resource: The resource unique id(s) or Resource instance(s). Can be a single resource,
                a list of resources, or None to retrieve annotations from all resources.
            annotation_type: Filter by annotation type (e.g., 'segmentation', 'category').
            annotator_email: Filter by annotator email address.
            from_date: Filter annotations created on or after this date (``date`` or ISO date string).
            to_date: Filter annotations created on or before this date (``date`` or ISO date string).
            dataset_id: Filter by dataset unique id.
            worklist_id: Filter by annotation worklist unique id.
            status: Filter by annotation status ('new' or 'published').
            source: Filter by annotation source ('manual', 'imported', 'model_pipeline' or 'model_deploy').
            deleted: 'exclude' (server default) returns live annotations, 'only' returns deleted ones,
                'include' returns both. Deleted annotations are read-only and also include older
                versions replaced by later edits.
            load_ai_segmentations: Whether to load AI-generated segmentations.
            limit: Maximum number of annotations to return.
            group_by_resource: If True, return results grouped by resource.
                For instance, the first index of the returned list will contain all annotations for the first resource.

        Returns:
            Sequence[Annotation] | Sequence[Sequence[Annotation]]: List of annotations, or list of lists if grouped by resource.

        Example:
            .. code-block:: python

                resource = api.resources.get_list(project_name='Liver Review')[0]

                # Get all annotations for a single resource
                annotations = api.annotations.get_list(resource=resource)

                # Get annotations with filters
                published_segmentations = api.annotations.get_list(
                    resource=resource,
                    annotation_type='segmentation',
                    status='published'
                )

                # Inspect predictions written back by a deployed model
                predictions = api.annotations.get_list(resource=resource, source='model_deploy')

                # Get annotations for multiple resources
                resources = api.resources.get_list(project_name='Liver Review')[:3]
                annotations_by_resource = api.annotations.get_list(
                    resource=resources,
                    group_by_resource=True,
                )
        """
        def group_annotations_by_resource(annotations: Sequence[Annotation],
                                          resource_ids: Sequence[str]
                                          ) -> Sequence[Sequence[Annotation]]:
            resource_annotations_map : dict[str, list[Annotation]] = {rid: [] for rid in resource_ids}
            for ann in annotations:
                if ann.resource_id is None:
                    continue
                resource_annotations_map.setdefault(ann.resource_id, []).append(ann)
            return [resource_annotations_map[rid] for rid in resource_ids]

        # Build search payload according to POST /annotations/search schema
        payload = {
            'annotation_type': annotation_type,
            'annotatorEmail': annotator_email,
            'from': to_iso_date_str(from_date),
            'to': to_iso_date_str(to_date),
            'dataset_id': dataset_id,
            'annotation_worklist_id': worklist_id,
            'status': status,
            'source': source,
            'deleted': deleted,
            'load_ai_segmentations': load_ai_segmentations,
        }

        if isinstance(resource, (str, Resource)):
            resource_id = self._entid(resource)
            payload['resource_id'] = resource_id
            resource_ids = None
        elif resource is not None:
            if len(resource) == 0:
                _LOGGER.info("Empty resource list provided, returning empty annotations list.")
                return [] if not group_by_resource else [[]]
            resource_ids = [self._entid(res) for res in resource]
            payload['resource_ids'] = resource_ids
        else:
            resource_ids = None

        # Remove None values from payload
        payload = {k: v for k, v in payload.items() if v is not None}

        items_gen = self._make_request_with_pagination('POST',
                                                       f'{self.endpoint_base}/search',
                                                       return_field=self.endpoint_base,
                                                       limit=limit,
                                                       json=payload,
                                                       **kwargs)

        all_items = []
        for _, items in items_gen:
            all_items.extend(items)

        all_annotations = [self._init_entity_obj(**item) for item in all_items]

        if group_by_resource and resource_ids is not None:
            return group_annotations_by_resource(all_annotations, resource_ids)
        return all_annotations

    def get_deleted(self,
                    resource: str | Resource | Sequence[str | Resource] | None = None,
                    **kwargs: Any) -> Sequence[Annotation]:
        """Get deleted annotations. They are read-only and cannot be restored.

        Besides manual deletes, they include older versions replaced by later edits
        (re-uploaded segmentations, re-saved frame classifications).

        Args:
            resource: The resource unique id(s) or Resource instance(s), or None for all resources.
            **kwargs: Same filters as :py:meth:`get_list`.
        """
        return self.get_list(resource=resource, deleted='only', **kwargs)

    async def _upload_segmentations_async(self,
                                          resource: str | Resource,
                                          frame_index: int | Sequence[int] | None,
                                          file_path: str | np.ndarray,
                                          name: dict[int, str] | dict[tuple, str],
                                          imported_from: str | None = None,
                                          author_email: str | None = None,
                                          discard_empty_segmentations: bool = True,
                                          worklist_id: str | None = None,
                                          model_id: str | None = None,
                                          transpose_segmentation: bool = False,
                                          upload_volume: bool | str = 'auto',
                                          source: str | None = None,
                                          session: aiohttp.ClientSession | None = None,
                                          model_uuid: str | None = None,
                                          ) -> Sequence[str]:
        """
        Upload segmentations asynchronously.

        Args:
            resource: The resource unique id or Resource instance.
            frame_index: The frame index or None for multiple frames.
            file_path: Path to segmentation file or numpy array.
            name: The name of the segmentation or mapping of pixel values to names.
            imported_from: The imported from value.
            author_email: The author email.
            discard_empty_segmentations: Whether to discard empty segmentations.
            worklist_id: The annotation worklist unique id.
            model_id: The model unique id.
            transpose_segmentation: Whether to transpose the segmentation.
            upload_volume: Whether to upload the volume as a single file or split into frames.
            source: Annotation source tag (e.g. 'model_pipeline', 'model_deploy').
            model_uuid: Optional registered model UUID.

        Returns:
            List of annotation IDs created.
        """
        model_uuid = _normalize_model_uuid(model_uuid)
        if model_uuid is not None:
            model_id = None

        if upload_volume == 'auto':
            if isinstance(file_path, str) and (file_path.endswith(('.nii', '.nii.gz'))):
                upload_volume = True
            else:
                upload_volume = False

        resource_id = self._entid(resource)
        # Handle volume upload
        if upload_volume:
            if frame_index is not None:
                _LOGGER.warning("frame_index parameter ignored when upload_volume=True")

            return await self._upload_volume_segmentation_async(
                resource_id=resource_id,
                file_path=file_path,
                name=name,
                imported_from=imported_from,
                worklist_id=worklist_id,
                model_id=model_id,
                transpose_segmentation=transpose_segmentation,
                source=source,
                session=session,
                model_uuid=model_uuid,
            )

        # Handle frame-by-frame upload (existing logic)
        nframes, frames = AnnotationsApi._generate_segmentation_frames(
            file_path, transpose_segmentation=transpose_segmentation
        )
        if frame_index is None:
            frames_indices = list(range(nframes))
        elif isinstance(frame_index, int):
            frames_indices = [frame_index]
        elif isinstance(frame_index, Sequence):
            if len(frame_index) != nframes:
                raise ValueError("Length of frame_index does not match number of frames in segmentation.")
            frames_indices = list(frame_index)
        else:
            raise ValueError("frame_index must be a list of integers or None.")

        annotids = []
        for fidx, frame in zip(frames_indices, frames):
            frame_annotids = await self._upload_single_frame_segmentation_async(
                resource_id=resource_id,
                frame_index=fidx,
                frame=frame,
                name=name,
                imported_from=imported_from,
                author_email=author_email,
                discard_empty_segmentations=discard_empty_segmentations,
                worklist_id=worklist_id,
                model_id=model_id,
                source=source,
                session=session,
                model_uuid=model_uuid,
            )
            annotids.extend(frame_annotids)
        return annotids

    async def _upload_single_frame_segmentation_async(self,
                                                      resource_id: str,
                                                      frame_index: int | None,
                                                      frame: np.ndarray,
                                                      name: dict[int, str] | dict[tuple, str],
                                                      imported_from: str | None = None,
                                                      author_email: str | None = None,
                                                      discard_empty_segmentations: bool = True,
                                                      worklist_id: str | None = None,
                                                      model_id: str | None = None,
                                                      source: str | None = None,
                                                      session: aiohttp.ClientSession | None = None,
                                                      model_uuid: str | None = None,
                                                      ) -> list[str]:
        """
        Upload a single frame segmentation asynchronously.

        Args:
            resource_id: The resource unique id.
            frame_index: The frame index for the segmentation.
            frame: Segmentation frame as a uint8 array of shape (height, width, 3).
            name: The name of the segmentation, a dictionary mapping pixel values to names,
                  or a dictionary mapping RGB tuples to names.
            imported_from: The imported from value.
            author_email: The author email.
            discard_empty_segmentations: Whether to discard empty segmentations.
            worklist_id: The annotation worklist unique id.
            model_id: The model unique id.
            source: Annotation source tag (e.g. 'model_pipeline', 'model_deploy').
            model_uuid: Optional registered model UUID.

        Returns:
            List of annotation IDs created.
        """
        try:
            # Returns a list of (count, color) tuples
            unique_vals = Image.fromarray(frame).getcolors(maxcolors=MAX_NUMBER_DISTINCT_COLORS)
            # convert to list of RGB tuples
            if unique_vals is None:
                raise ValueError(f'Number of unique colors exceeds {MAX_NUMBER_DISTINCT_COLORS}.')
            rgb_unique_vals = [
                (int(color[0]), int(color[1]), int(color[2]))
                for _, color in unique_vals
                if isinstance(color, tuple) and len(color) >= 3
            ]
            # Remove black pixels
            black_pixel = (0, 0, 0)
            rgb_unique_vals = [rgb for rgb in rgb_unique_vals if rgb != black_pixel]

            rgb_name_map: dict[tuple[int, int, int] | int | str, str] = {}
            for key, value in name.items():
                if key == 'default':
                    rgb_name_map['default'] = value
                elif isinstance(key, int):
                    # Grayscale name maps use the scalar pixel value as key.
                    rgb_name_map[(key, key, key)] = value
                elif isinstance(key, tuple) and len(key) >= 3:
                    rgb_name_map[(int(key[0]), int(key[1]), int(key[2]))] = value

            if discard_empty_segmentations:
                if len(rgb_unique_vals) == 0:
                    msg = f"Discarding empty RGB segmentation for frame {frame_index}"
                    _LOGGER.debug(msg)
                    _USER_LOGGER.debug(msg)
                    return []
            segnames = AnnotationsApi._get_segmentation_names_rgb(rgb_unique_vals, names=rgb_name_map)
            segs_generator = AnnotationsApi._split_rgb_segmentations(frame, rgb_unique_vals)

            # Create annotations
            annotations: list[CreateAnnotationDto] = []
            for segname in segnames:
                ann = CreateAnnotationDto(
                    type='segmentation',
                    identifier=segname,
                    scope='frame',
                    frame_index=frame_index,
                    imported_from=imported_from,
                    import_author=author_email,
                    model_id=None if model_uuid is not None else model_id,
                    model_uuid=model_uuid,
                    annotation_worklist_id=worklist_id,
                    source=source,
                )
                annotations.append(ann)

            # Validate unique identifiers
            if len(annotations) != len({a.identifier for a in annotations}):
                raise ValueError(
                    "Multiple annotations with the same identifier, frame_index, scope and author is not supported yet."
                )

            annotids = await self._create_annotations_async(resource_id=resource_id,
                                                            annotations_dto=annotations,
                                                            session=session)

            # Upload segmentation files
            if len(annotids) != len(segnames):
                _LOGGER.warning(f"Number of uploaded annotations ({len(annotids)})" +
                                f" does not match the number of annotations ({len(segnames)})")

            for annotid, segname, fio_seg in zip(annotids, segnames, segs_generator):
                await self.upload_annotation_file_async(resource_id, annotid, fio_seg,
                                                        content_type='image/png',
                                                        filename=segname,
                                                        session=session)
            return annotids
        except ItemNotFoundError:
            raise ItemNotFoundError('resource', {'resource_id': resource_id})

    def _prepare_upload_file(self,
                             file: str | IO,
                             filename: str | None = None,
                             content_type: str | None = None
                             ) -> tuple[IO, str, bool, str | None]:
        if isinstance(file, str):
            if filename is None:
                filename = os.path.basename(file)
            f = open(file, 'rb')
            close_file = True
        else:
            f = file
            if filename is None:
                if hasattr(f, 'name') and isinstance(f.name, str):
                    filename = f.name
                else:
                    filename = 'unnamed_file'
            close_file = False

        if content_type is None:
            content_type, _ = guess_type(filename, use_magic=False)

        return f, filename, close_file, content_type

    async def upload_annotation_file_async(self,
                                           resource: str | Resource,
                                           annotation_id: str,
                                           file: str | IO,
                                           content_type: str | None = None,
                                           filename: str | None = None,
                                           session: aiohttp.ClientSession | None = None,
                                           ):
        """
        Upload a file for an existing annotation asynchronously.

        Args:
            resource: The resource unique id or Resource instance.
            annotation_id: The annotation unique id.
            file: Path to the file or a file-like object.
            content_type: The MIME type of the file.
            filename: Optional filename to use in the upload. If None and file is a path,
                      the basename of the path will be used.

        Raises:
            ServerError: If the upload fails.

        """
        f, filename, close_file, content_type = self._prepare_upload_file(file,
                                                                          filename,
                                                                          content_type=content_type)

        try:
            form = aiohttp.FormData()
            form.add_field('file', f, filename=filename, content_type=content_type)
            resource_id = self._entid(resource)
            endpoint = f'{self.endpoint_base}/{resource_id}/annotations/{annotation_id}/file'
            respdata = await self._make_request_async_json('POST',
                                                           endpoint=endpoint,
                                                           session=session,
                                                           data=form)
            if isinstance(respdata, dict) and 'error' in respdata:
                raise ServerError(respdata['error'])
        finally:
            if close_file:
                f.close()

    def upload_annotation_file(self,
                               resource: str | Resource,
                               annotation_id: str,
                               file: str | IO,
                               content_type: str | None = None,
                               filename: str | None = None
                               ):
        """
        Upload a file for an existing annotation.

        Args:
            resource: The resource unique id or Resource instance.
            annotation_id: The annotation unique id.
            file: Path to the file or a file-like object.
            content_type: The MIME type of the file.
            filename: Optional filename to use in the upload. If None and file is a path,
                      the basename of the path will be used.

        Raises:
            ServerError: If the upload fails.
        """
        f, filename, close_file, content_type = self._prepare_upload_file(file,
                                                                          filename,
                                                                          content_type=content_type)
        try:
            files = {
                'file': (filename, f, content_type)
            }
            resource_id = self._entid(resource)
            resp = self._make_request(method='POST',
                                      endpoint=f'{self.endpoint_base}/{resource_id}/annotations/{annotation_id}/file',
                                      files=files)
            respdata = resp.json()
            if isinstance(respdata, dict) and 'error' in respdata:
                raise ServerError(respdata['error'])
        finally:
            if close_file:
                f.close()

    @staticmethod
    def _build_create_payload(
        annotations_input: Sequence[CreateAnnotationDto | Annotation | dict[str, Any]],
    ) -> list[dict[str, Any]]:
        payload: list[dict[str, Any]] = []
        for annotation in annotations_input:
            if isinstance(annotation, CreateAnnotationDto):
                payload.append(_sanitize_model_payload(annotation.to_dict()))
            elif isinstance(annotation, Annotation):
                payload.extend(
                    _sanitize_model_payload(dto.to_dict()) for dto in annotation._to_create_dtos()
                )
            elif isinstance(annotation, dict):
                payload.append(_sanitize_model_payload(annotation))
            else:
                raise TypeError(f'Unsupported annotation input type: {type(annotation)}')
        return payload

    def create(
        self,
        resource: str | Resource,
        annotation_dto: CreateAnnotationDto | Annotation | dict[str, Any] | Sequence[CreateAnnotationDto | Annotation | dict[str, Any]],
    ) -> Any:
        """Create one or more annotations for a resource.

        Args:
            resource: The resource unique id or Resource instance.
            annotation_dto: A create DTO, typed annotation entity, raw payload dictionary,
                or a sequence of those values.

        Returns:
            The id of the created annotation if a single annotation was provided,
            or a list of ids if multiple annotations were created. An annotation with
            several ``frame_ranges`` creates one annotation per range.
        """
        is_single_annotation = isinstance(annotation_dto, (CreateAnnotationDto, Annotation, dict))
        annotations_input = [annotation_dto] if is_single_annotation else list(annotation_dto)
        annotations_payload = self._build_create_payload(annotations_input)

        resource_id = self._entid(resource)
        respdata = self._make_request('POST',
                                      f'{self.endpoint_base}/{resource_id}/annotations',
                                      json=annotations_payload).json()
        for r in respdata:
            if isinstance(r, dict) and 'error' in r:
                raise ServerError(r['error'])
        if is_single_annotation and len(respdata) == 1:
            return respdata[0]
        return respdata

    def bulk_create(
        self,
        annotations: Sequence[
            tuple[
                str | Resource,
                CreateAnnotationDto | Annotation | dict[str, Any] | Sequence[CreateAnnotationDto | Annotation | dict[str, Any]],
            ]
        ],
        *,
        progress_bar: bool = False,
        desc: str = 'Uploading annotations',
    ) -> list[str]:
        """Create annotations across multiple resources concurrently.

        Annotations targeting the same resource are grouped into a single request,
        and requests across different resources run concurrently over the shared
        async HTTP session.

        Args:
            annotations: Sequence of ``(resource, annotation_or_sequence)`` pairs,
                where each annotation item can be a :class:`CreateAnnotationDto`,
                an :class:`Annotation` entity, a raw payload dict, or a sequence
                thereof.
            progress_bar: Whether to display a progress bar over uploaded annotations.
            desc: Progress bar description when ``progress_bar=True``.

        Returns:
            List of created annotation IDs in input order.
        """
        grouped_payloads: dict[str, list[dict[str, Any]]] = {}
        order_refs: list[tuple[str, int, int]] = []
        for resource, ann_item in annotations:
            rid = self._entid(resource)
            items = [ann_item] if isinstance(ann_item, (CreateAnnotationDto, Annotation, dict)) else list(ann_item)
            payloads = self._build_create_payload(items)
            if not payloads:
                continue
            bucket = grouped_payloads.setdefault(rid, [])
            start = len(bucket)
            bucket.extend(payloads)
            order_refs.append((rid, start, start + len(payloads)))

        if not grouped_payloads:
            return []

        resource_entries = list(grouped_payloads.items())
        total_annotations = sum(len(payloads) for _, payloads in resource_entries)

        async def _upload_all(pbar: tqdm | None) -> list[list[str]]:
            session = self._get_aiohttp_session()

            async def _send_for_resource(_idx: int, entry: tuple[str, list[dict[str, Any]]]) -> list[str]:
                rid, payloads = entry
                created_ids = await self._create_annotations_async(rid, payloads, session=session)
                if pbar is not None:
                    pbar.update(len(payloads))
                return created_ids

            return await self._run_bounded(resource_entries, _send_for_resource)

        loop = asyncio.get_event_loop()
        pbar = tqdm(total=total_annotations, desc=desc, unit='ann') if progress_bar else None
        try:
            created_by_idx = loop.run_until_complete(_upload_all(pbar))
        finally:
            if pbar is not None:
                pbar.close()

        results_by_rid = {
            rid: ids for (rid, _), ids in zip(resource_entries, created_by_idx)
        }
        all_ids: list[str] = []
        for rid, start, end in order_refs:
            all_ids.extend(results_by_rid[rid][start:end])
        return all_ids

    def _check_model(self, ai_model_name: str | None) -> str | None:
        if ai_model_name is not None:
            modelinfo = self._models_api.get_by_name(ai_model_name)
            if modelinfo is None:
                try:
                    available_models = [model.name for model in self._models_api.get_all()]
                except Exception:
                    _LOGGER.warning("Could not fetch available AI models from the server.")
                    raise ItemNotFoundError('ai-model',
                                            params={'name': ai_model_name})
                raise ItemNotFoundError('ai-model',
                                        params={'name': ai_model_name, 'available_models': available_models})
            return ai_model_name
        else:
            return None

    def _resolve_model_identity(
        self,
        model_name: str | None,
        model_uuid: str | None,
    ) -> tuple[str | None, str | None]:
        """Resolve ``(model_id, model_uuid)``, omitting ``model_id`` and skipping ``_check_model`` when ``model_uuid`` is provided."""
        if model_uuid is not None:
            return None, _normalize_model_uuid(model_uuid)
        return self._check_model(model_name), None

    def upload_volume_segmentation(self,
                                   resource: str | Resource,
                                   file_path: str | Path | np.ndarray | Nifti1Image,
                                   name: dict[int, str] | None = None,
                                   imported_from: str | None = None,
                                   worklist_id: str | None = None,
                                   model_name: str | None = None,
                                   transpose_segmentation: bool = False,
                                   source: str | None = 'imported',
                                   model_uuid: str | None = None,
                                   ) -> list[str]:
        """
        Upload a 3D volume segmentation to a resource.

        Supports NIfTI files (.nii, .nii.gz) and 3D numpy arrays.

        Args:
            resource: The resource unique ID or Resource instance.
            file_path: Path to a NIfTI segmentation file (.nii or .nii.gz), or a 3D numpy array
                of shape (X, Y, Z) with integer label values.
            name: Mapping of integer label values to segmentation names.
                Example: {1: 'liver', 2: 'tumor'}
            imported_from: The imported from value.
            worklist_id: The annotation worklist unique id.
            model_name: The AI model name.
            transpose_segmentation: Whether to transpose the segmentation before uploading.
            source: Annotation source tag. Defaults to 'imported' since this is a direct API
                entry point; :meth:`upload_predictions` overrides it with 'model_pipeline'/'model_deploy'.
            model_uuid: Optional registered model UUID. When supplied, local UUID validation
                is performed and the client-side MLflow model lookup is skipped.

        Returns:
            List of annotation unique ids created.

        Raises:
            ItemNotFoundError: If the item does not exist.
            FileNotFoundError: If the file path does not exist.
            ValueError: If the file format is unsupported or ``model_uuid`` is not a valid UUID.

        Example:
            .. code-block:: python

                resource = api.resources.get_list(filename='volume.nii.gz')[0]

                # From NIfTI file
                api.annotations.upload_volume_segmentation(
                    resource,
                    'path/to/segmentation.nii.gz',
                    {1: 'liver', 2: 'tumor'}
                )

                # From numpy array
                vol = np.zeros((256, 256, 64), dtype=np.uint8)
                api.annotations.upload_volume_segmentation(resource, vol, {1: 'liver'})
        """
        import nest_asyncio

        if isinstance(file_path, Path):
            file_path = str(file_path)

        if isinstance(file_path, str) and not os.path.exists(file_path):
            raise FileNotFoundError(f"File {file_path} not found.")

        model_id, normalized_model_uuid = self._resolve_model_identity(model_name, model_uuid)

        nest_asyncio.apply()
        loop = asyncio.get_event_loop()
        resource_id = self._entid(resource)
        task = self._upload_volume_segmentation_async(
            resource_id=resource_id,
            file_path=file_path,
            name=name,
            imported_from=imported_from,
            worklist_id=worklist_id,
            model_id=model_id,
            transpose_segmentation=transpose_segmentation,
            source=source,
            model_uuid=normalized_model_uuid,
        )
        return list(loop.run_until_complete(task))

    def upload_segmentations(self,
                             resource: str | Resource,
                             file_path: str | Path | np.ndarray | Image.Image,
                             name: str | dict[int, str] | dict[tuple, str] | None = None,
                             frame_index: int | list[int] | None = None,
                             imported_from: str | None = None,
                             author_email: str | None = None,
                             discard_empty_segmentations: bool = True,
                             worklist_id: str | None = None,
                             transpose_segmentation: bool = False,
                             model_name: str | None = None,
                             source: str | None = 'imported',
                             model_uuid: str | None = None,
                             ) -> list[str]:
        """
        Upload frame-by-frame segmentations to a resource.

        For volume (3D) segmentations, use :py:meth:`upload_volume_segmentation` instead.

        Args:
            resource: The resource unique ID or Resource instance.
            file_path: The path to the segmentation file or a numpy array.
                Supported numpy array shapes:
                - (height, width) or (height, width, #frames) for grayscale segmentations
                - (3, height, width, #frames) for RGB segmentations
            name: The name of the segmentation.
                Can be:
                - str: Single name for all segmentations
                - dict[int, str]: Mapping pixel values to names for grayscale segmentations
                - dict[tuple[int, int, int], str]: Mapping RGB tuples to names for RGB segmentations
                Use 'default' as a key for unnamed classes.
                Example: {(255, 0, 0): 'Red_Region', (0, 255, 0): 'Green_Region'}
            frame_index: The frame index of the segmentation.
                If a list, it must have the same length as the number of frames in the segmentation.
                If None, segmentations are assumed to be in sequential order starting from 0.
            imported_from: The imported from value.
            author_email: The author email.
            discard_empty_segmentations: Whether to discard empty segmentations or not.
            worklist_id: The annotation worklist unique id.
            transpose_segmentation: Whether to transpose the segmentation or not.
            model_name: Optional AI model name to associate with the segmentation.
            source: Annotation source tag. Defaults to 'imported' since this is a direct API
                entry point; :meth:`upload_predictions` overrides it with 'model_pipeline'/'model_deploy'.
            model_uuid: Optional registered model UUID. When supplied, local UUID validation
                is performed and the client-side MLflow model lookup is skipped.

        Returns:
            List of segmentation unique ids.

        Raises:
            ItemNotFoundError: If the item does not exist or the segmentation is invalid.
            FileNotFoundError: If the file path does not exist.
            ValueError: If a NIfTI file is provided (use ``upload_volume_segmentation`` instead)
                or ``model_uuid`` is not a valid UUID.

        Example:
            .. code-block:: python

                resource = api.resources.get_list(filename='frame.png')[0]

                # Grayscale segmentation
                api.annotations.upload_segmentations(
                    resource,
                    'path/to/segmentation.png',
                    'SegmentationName'
                )

                # RGB segmentation with numpy array
                seg_data = np.random.randint(0, 3, size=(3, 2140, 1760, 1), dtype=np.uint8)
                rgb_names = {(1, 0, 0): 'Red_Region', (0, 1, 0): 'Green_Region', (0, 0, 1): 'Blue_Region'}
                api.annotations.upload_segmentations(resource, seg_data, rgb_names)
        """
        import nest_asyncio

        if isinstance(file_path, Path):
            file_path = str(file_path)
        elif isinstance(file_path, Image.Image):
            file_path = self._pil_image_to_segmentation_array(file_path)

        if isinstance(file_path, str) and not os.path.exists(file_path):
            raise FileNotFoundError(f"File {file_path} not found.")

        if isinstance(file_path, str) and (file_path.endswith(('.nii', '.nii.gz'))):
            raise ValueError(
                "NIfTI files are volume segmentations. Use `upload_volume_segmentation` instead."
            )

        model_id, normalized_model_uuid = self._resolve_model_identity(model_name, model_uuid)

        standardized_name = self.standardize_segmentation_names(name)
        _LOGGER.debug(f"Standardized segmentation names: {standardized_name}")

        if isinstance(frame_index, list):
            if len(set(frame_index)) != len(frame_index):
                raise ValueError("frame_index list contains duplicate values.")

        if isinstance(frame_index, Sequence) and len(frame_index) == 1:
            frame_index = frame_index[0]

        nest_asyncio.apply()
        loop = asyncio.get_event_loop()
        task = self._upload_segmentations_async(
            resource=resource,
            frame_index=frame_index,
            file_path=file_path,
            name=standardized_name,
            imported_from=imported_from,
            author_email=author_email,
            discard_empty_segmentations=discard_empty_segmentations,
            worklist_id=worklist_id,
            model_id=model_id,
            transpose_segmentation=transpose_segmentation,
            upload_volume=False,
            source=source,
            model_uuid=normalized_model_uuid,
        )
        return list(loop.run_until_complete(task))

    @staticmethod
    def standardize_segmentation_names(name: str | dict | None
                                       ) -> dict:
        """
        Standardize segmentation names to a consistent format.

        Args:
            name: The name input in various formats.

        Returns:
            Standardized name dictionary.
        """
        if name is None:
            return {'default': 'default'}  # Return a dict with integer key for compatibility
        elif isinstance(name, str):
            return {'default': name}  # Use integer key for single string names
        elif isinstance(name, dict):
            # Return the dict as-is since it's already in the correct format
            return name
        else:
            raise ValueError("Invalid name format. Must be str, dict[int, str], dict[tuple, str], or None.")

    async def _create_annotations_async(self,
                                        resource_id: str,
                                        annotations_dto: Sequence[CreateAnnotationDto | Annotation | dict[str, Any]],
                                        session: aiohttp.ClientSession | None = None) -> list[str]:
        annotations = self._build_create_payload(annotations_dto)
        respdata = await self._make_request_async_json('POST',
                                                       f'{self.endpoint_base}/{resource_id}/annotations',
                                                       session=session,
                                                       json=annotations)
        for r in respdata:
            if isinstance(r, dict) and 'error' in r:
                raise ServerError(r['error'])
        return respdata

    @staticmethod
    def _get_segmentation_names_rgb(uniq_rgb_vals: Sequence[tuple[int, int, int]],
                                    names: dict[tuple[int, int, int] | int | str, str]
                                    ) -> list[str]:
        """
        Generate segmentation names for RGB combinations.

        Args:
            uniq_rgb_vals: List of unique RGB combinations as (R,G,B) tuples
            names: Name mapping for RGB combinations

        Returns:
            List of segmentation names
        """
        result = []
        for rgb_tuple in uniq_rgb_vals:
            seg_name = names.get(rgb_tuple)
            if seg_name is None and rgb_tuple[0] == rgb_tuple[1] == rgb_tuple[2]:
                seg_name = names.get(rgb_tuple[0])
            if seg_name is None:
                seg_name = names.get('default', f'seg_{"_".join(map(str, rgb_tuple))}')
            if seg_name is None:
                if rgb_tuple[0] == rgb_tuple[1] and rgb_tuple[1] == rgb_tuple[2]:
                    msg = f"Provide a name for {rgb_tuple} or {rgb_tuple[0]} or use 'default' key."
                else:
                    msg = f"Provide a name for {rgb_tuple} or use 'default' key."
                raise ValueError(f"RGB combination {rgb_tuple} not found in names dictionary. " +
                                 msg)
            # If using default prefix, append RGB values
            # if rgb_tuple not in names and 'default' in names:
            #     seg_name = f"{seg_name}_{'_'.join(map(str, rgb_tuple))}"
            result.append(seg_name)
        return result

    @staticmethod
    def _split_rgb_segmentations(img: np.ndarray,
                                 uniq_rgb_vals: Sequence[tuple[int, int, int]]
                                 ) -> Generator[BytesIO, None, None]:
        """
        Split RGB segmentations into individual binary masks.

        Args:
            img: RGB image array of shape (height, width, channels)
            uniq_rgb_vals: List of unique RGB combinations as (R,G,B) tuples

        Yields:
            BytesIO objects containing individual segmentation masks
        """
        for rgb_tuple in uniq_rgb_vals:
            # Create binary mask for this RGB combination
            rgb_array = np.array(rgb_tuple[:3])  # Ensure only R,G,B values
            mask = np.all(img[:, :, :3] == rgb_array, axis=2)

            # Convert to uint8 and create PNG
            mask_img = (mask * 255).astype(np.uint8)

            f_out = BytesIO()
            Image.fromarray(mask_img).convert('L').save(f_out, format='PNG')
            f_out.seek(0)
            yield f_out

    async def _post_volume_segmentation_form_async(
        self,
        resource_id: str,
        file_obj: IO[bytes] | BytesIO,
        filename: str,
        name: dict[int, str] | dict[tuple, str],
        *,
        imported_from: str | None = None,
        worklist_id: str | None = None,
        model_id: str | None = None,
        model_uuid: str | None = None,
        source: str | None = None,
        session: aiohttp.ClientSession | None = None,
    ) -> Sequence[str]:
        form = aiohttp.FormData()
        form.add_field('file', file_obj, filename=filename, content_type=DEFAULT_NIFTI_MIME)
        effective_model_id = None if model_uuid is not None else model_id
        if effective_model_id is not None:
            form.add_field('model_id', effective_model_id)
        if model_uuid is not None:
            form.add_field('model_uuid', model_uuid)
        if worklist_id is not None:
            form.add_field('annotation_worklist_id', worklist_id)
        if source is not None:
            form.add_field('source', source)
        if imported_from is not None:
            form.add_field('imported_from', imported_from)
        form.add_field('segmentation_map', json.dumps(name), content_type='application/json')

        try:
            respdata = await self._make_request_async_json(
                'POST',
                f'{self.endpoint_base}/{resource_id}/segmentations/file',
                session=session,
                data=form,
            )
        except ItemNotFoundError as e:
            e.set_params(
                'resource or model',
                _remove_none({'resource_id': resource_id, 'model_id': effective_model_id, 'model_uuid': model_uuid}),
            )
            raise

        if 'error' in respdata:
            raise ServerError(respdata['error'])
        return respdata

    async def _upload_volume_segmentation_async(self,
                                                resource_id: str,
                                                file_path: str | np.ndarray | Nifti1Image,
                                                name: str | dict[int, str] | dict[tuple, str] | None,
                                                imported_from: str | None = None,
                                                worklist_id: str | None = None,
                                                model_id: str | None = None,
                                                transpose_segmentation: bool = False,
                                                source: str | None = None,
                                                session: aiohttp.ClientSession | None = None,
                                                model_uuid: str | None = None,
                                                ) -> Sequence[str]:
        """
        Upload a volume segmentation as a single file asynchronously.

        Args:
            resource_id: The resource unique id.
            file_path: Path to segmentation file or numpy array.
            name: The name of the segmentation (string only for volumes).
            imported_from: The imported from value.
            worklist_id: The annotation worklist unique id.
            model_id: The model unique id.
            transpose_segmentation: Whether to transpose the segmentation.
            source: Annotation source tag (e.g. 'model_pipeline', 'model_deploy').
            model_uuid: Optional registered model UUID.

        Returns:
            List of annotation IDs created.

        Raises:
            ValueError: If name is not a string or file format is unsupported for volume upload.
        """
        model_uuid = _normalize_model_uuid(model_uuid)
        if model_uuid is not None:
            model_id = None

        if isinstance(name, str):
            raise NotImplementedError("`name=string` is not supported yet for volume segmentation.")
        if isinstance(name, dict):
            if any(isinstance(k, tuple) for k in name):
                raise NotImplementedError(
                    "For volume segmentations, `name` must be a dictionary with integer keys only.")
            if 'default' in name:
                _LOGGER.warning("Ignoring 'default' key in name dictionary for volume segmentation. Not supported yet.")
        if name is None:
            name = {}

        # Prepare file for upload
        if isinstance(file_path, str):
            if file_path.endswith(('.nii', '.nii.gz')):
                # Upload NIfTI file directly
                _LOGGER.debug('uploading segmentation as a volume')
                with open(file_path, 'rb') as f:
                    return await self._post_volume_segmentation_form_async(
                        resource_id,
                        f,
                        os.path.basename(file_path),
                        name,
                        imported_from=imported_from,
                        worklist_id=worklist_id,
                        model_id=model_id,
                        model_uuid=model_uuid,
                        source=source,
                        session=session,
                    )
            else:
                raise ValueError(f"Volume upload not supported for file format: {file_path}")
        elif isinstance(file_path, (np.ndarray, Nifti1Image)):
            # Convert numpy array / NIfTI image to NIfTI bytes in-memory and upload
            img = (
                Nifti1Image(file_path, affine=np.eye(4))
                if isinstance(file_path, np.ndarray)
                else file_path
            )
            bio = BytesIO()
            file_map = Nifti1Image.make_file_map({'image': bio, 'header': bio})
            img.to_file_map(file_map)
            bio.seek(0)

            return await self._post_volume_segmentation_form_async(
                resource_id,
                bio,
                'segmentation.nii',
                name,
                imported_from=imported_from,
                worklist_id=worklist_id,
                model_id=model_id,
                model_uuid=model_uuid,
                source=source,
                session=session,
            )
        else:
            raise ValueError(f"Unsupported file_path type for volume upload: {type(file_path)}")

    @staticmethod
    def _pil_image_to_segmentation_array(image: Image.Image) -> np.ndarray:
        """Convert a PIL image to the array layout expected by segmentation uploads.

        Color images are returned channel-first as ``(C, height, width, 1)`` so
        they are treated as a single color frame. Grayscale images keep their
        ``(height, width)`` layout and are normalized later.
        """
        array = np.array(image)
        if array.ndim == 3 and array.shape[-1] in (3, 4):
            return np.moveaxis(array, -1, 0)[..., np.newaxis]
        return array

    @staticmethod
    def _generate_segmentation_frames(file_path: str | np.ndarray | Image.Image | Nifti1Image,
                                      transpose_segmentation: bool = False
                                      ) -> tuple[int, Generator[np.ndarray, None, None]]:
        if isinstance(file_path, Image.Image):
            file_path = AnnotationsApi._pil_image_to_segmentation_array(file_path)
        elif isinstance(file_path, Nifti1Image):
            file_path = file_path.get_fdata()
        if not isinstance(file_path, (str, np.ndarray)):
            raise ValueError(f"Unsupported file type: {type(file_path)}")

        if isinstance(file_path, np.ndarray):
            normalized_imgs = AnnotationsApi._normalize_segmentation_array(file_path)
            # normalized_imgs shape: (3, height, width, #frames)

            # Apply transpose if requested
            if transpose_segmentation:
                # (channels, height, width, frames) -> (channels, width, height, frames)
                normalized_imgs = normalized_imgs.transpose(0, 2, 1, 3)

            nframes = normalized_imgs.shape[3]
            frames = AnnotationsApi._numpy_to_rgb_frames(normalized_imgs)

        elif file_path.endswith(('.nii', '.nii.gz')):
            loaded_image: Any = nib_load(file_path)
            segs_imgs = loaded_image.get_fdata()
            if segs_imgs.ndim != 3 and segs_imgs.ndim != 2:
                raise ValueError(f"Invalid segmentation shape: {segs_imgs.shape}")

            # Normalize and apply transpose
            normalized_imgs = AnnotationsApi._normalize_segmentation_array(segs_imgs)
            if not transpose_segmentation:
                # Apply default NIfTI transpose
                # (channels, width, height, frames) -> (channels, height, width, frames)
                normalized_imgs = normalized_imgs.transpose(0, 2, 1, 3)

            nframes = normalized_imgs.shape[3]
            frames = AnnotationsApi._numpy_to_rgb_frames(normalized_imgs)

        elif file_path.endswith('.png'):
            with Image.open(file_path) as img:
                img_array = np.array(img)
                if img_array.ndim == 3 and img_array.shape[-1] in (3, 4):
                    # Color PNG: channel-last -> (#channels, H, W, 1) single frame.
                    normalized_imgs = np.moveaxis(img_array, -1, 0)[..., np.newaxis]
                else:
                    normalized_imgs = AnnotationsApi._normalize_segmentation_array(img_array)

                if transpose_segmentation:
                    normalized_imgs = normalized_imgs.transpose(0, 2, 1, 3)

                frames = AnnotationsApi._numpy_to_rgb_frames(normalized_imgs)
                nframes = normalized_imgs.shape[3]
        else:
            raise ValueError(f"Unsupported file format of '{file_path}'")

        return nframes, frames

    @staticmethod
    def _normalize_segmentation_array(seg_imgs: np.ndarray) -> np.ndarray:
        """
        Normalize segmentation array to a consistent format.

        Args:
            seg_imgs: Input segmentation array in various formats: (height, width, #frames), (height, width), (3, height, width, #frames).

        Returns:
            np.ndarray: Shape (#channels, height, width, #frames)
        """
        if seg_imgs.ndim == 4:
            return seg_imgs  # .transpose(1, 2, 0, 3)

        # Handle grayscale segmentations
        if seg_imgs.ndim == 2:
            # Add frame dimension: (height, width) -> (height, width, 1)
            seg_imgs = seg_imgs[..., None]
        if seg_imgs.ndim == 3:
            # (height, width, #frames)
            seg_imgs = seg_imgs[np.newaxis, ...]  # Add channel dimension: (1, height, width, #frames)

        return seg_imgs

    @staticmethod
    def _numpy_to_rgb_frames(seg_imgs: np.ndarray) -> Generator[np.ndarray, None, None]:
        """
        Convert normalized segmentation images to RGB frames.

        Args:
            seg_imgs: Normalized segmentation array in shape (channels, height, width, frames).

        Yields:
            np.ndarray: uint8 array of shape (height, width, 3)
        """
        # PIL RGB format is: (height, width, channels)
        if seg_imgs.shape[0] not in [1, 3, 4]:
            raise ValueError(f"Unsupported number of channels: {seg_imgs.shape[0]}. Expected 1 or 3")
        nframes = seg_imgs.shape[3]
        for i in range(nframes):
            img = seg_imgs[:, :, :, i].astype(np.uint8)
            if img.shape[0] == 1:
                img = np.repeat(img, 3, axis=0)
            yield np.ascontiguousarray(img[:3].transpose(1, 2, 0))

    def create_image_classification(self,
                                    resource: str | Resource,
                                    identifier: str,
                                    value: str,
                                    worklist_id: str | None = None,
                                    author_email: str | None = None,
                                    imported_from: str | None = None,
                                    model_id: str | None = None,
                                    source: str | None = 'imported',
                                    model_uuid: str | None = None,
                                    ) -> str:
        """
        Create an image-level classification annotation.

        Same as :meth:`add_category_annotation` without frames.

        Args:
            resource: The resource unique id or Resource instance.
            identifier: The annotation identifier/label.
            value: The classification value.
            worklist_id: The annotation worklist unique id.
            author_email: The email to consider as the author of the annotation.
                If None, use the customer of the api key.
            imported_from: The imported from source value.
            model_id: The model unique id.
            source: Annotation source tag. Defaults to 'imported' since this is a direct API
                entry point; :meth:`upload_predictions` overrides it with 'model_pipeline'/'model_deploy'.
            model_uuid: Optional registered model UUID.

        Returns:
            The id of the created annotation.
        """
        annotation = CategoryAnnotation(
            name=identifier,
            value=value,
            worklist_id=worklist_id,
            author_email=author_email,
            imported_from=imported_from,
            model_id=model_id,
            source=source,
            model_uuid=model_uuid,
        )

        created = self.create(resource, annotation)
        if not isinstance(created, str):
            raise TypeError('Expected a single annotation id for image classification creation.')
        return created

    def create_numeric_annotation(self,
                                  resource: str | Resource,
                                  identifier: str,
                                  value: float,
                                  units: str | None = None,
                                  worklist_id: str | None = None,
                                  author_email: str | None = None,
                                  imported_from: str | None = None,
                                  model_id: str | None = None,
                                  source: str | None = 'imported',
                                  frame_index: int | None = None,
                                  frame_range: tuple[int, int] | None = None,
                                  model_uuid: str | None = None,
                                  ) -> str:
        """
        Create a numeric value annotation (e.g. a measurement or count), for the whole image or for frames.

        Args:
            resource: The resource unique id or Resource instance.
            identifier: The annotation identifier/label.
            value: The numeric value. ``int`` maps to :attr:`AnnotationType.INTEGER`,
                ``float`` maps to :attr:`AnnotationType.FLOAT`.
            units: Optional unit label for the value (e.g. 'years', 'mm').
            worklist_id: The annotation worklist unique id.
            author_email: The email to consider as the author of the annotation.
                If None, use the customer of the api key.
            imported_from: The imported from source value.
            model_id: The model unique id.
            source: Annotation source tag. Defaults to 'imported' since this is a direct API
                entry point; :meth:`upload_predictions` overrides it with 'model_pipeline'/'model_deploy'.
            frame_index: A single frame (0-based). Makes the annotation frame-scoped.
            frame_range: Half-open ``(start, end)`` frame range, 0-based, ``end`` not included.
                Makes the annotation frame-scoped. Mutually exclusive with `frame_index`.
            model_uuid: Optional registered model UUID.

        Returns:
            The id of the created annotation.

        Example:
            .. code-block:: python

                api.annotations.create_numeric_annotation(resource, 'heart_rate', 72, units='bpm',
                                                          frame_range=(0, 30))
        """
        scope, _ = self._resolve_frame_scope(frame_index, frame_range)
        annotation = NumericAnnotation(
            name=identifier,
            value=value,
            units=units,
            worklist_id=worklist_id,
            author_email=author_email,
            imported_from=imported_from,
            model_id=model_id,
            source=source,
            model_uuid=model_uuid,
            scope=scope,
            frame_index=frame_index,
            frame_ranges=[frame_range] if frame_range is not None else None,
        )

        created = self.create(resource, annotation)
        if not isinstance(created, str):
            raise TypeError('Expected a single annotation id for numeric annotation creation.')
        return created

    @staticmethod
    def _resolve_frame_scope(frame_index: int | None,
                             frame_range: tuple[int, int] | None,
                             ) -> tuple[str, tuple[int, int] | None]:
        """Return the scope and the inclusive frame range expected by the server."""
        if frame_index is not None and frame_range is not None:
            raise ValueError('Pass either frame_index or frame_range, not both.')
        if frame_range is None:
            return ('image' if frame_index is None else 'frame'), None
        start, end = frame_range
        if start < 0 or end <= start:
            raise ValueError(f'Invalid frame_range {frame_range}. Expected half-open (start, end) with 0 <= start < end.')
        return 'frame', (start, end - 1)

    def _add_value_annotation(self,
                              annotation_type: AnnotationType,
                              resource: str | Resource,
                              identifier: str,
                              value: str | None,
                              frame_index: int | None,
                              frame_range: tuple[int, int] | None,
                              worklist_id: str | None,
                              author_email: str | None,
                              imported_from: str | None,
                              model_id: str | None,
                              source: str | None,
                              model_uuid: str | None = None) -> str:
        scope, inclusive_range = self._resolve_frame_scope(frame_index, frame_range)
        dto = CreateAnnotationDto(
            type=annotation_type,
            identifier=identifier,
            scope=scope,
            value=value,
            frame_index=frame_index,
            frame_range=inclusive_range,
            annotation_worklist_id=worklist_id,
            import_author=author_email,
            imported_from=imported_from,
            model_id=model_id,
            model_uuid=model_uuid,
            source=source,
        )
        created = self.create(resource, dto)
        if not isinstance(created, str):
            raise TypeError(f'Expected a single annotation id for {annotation_type.value} annotation creation.')
        return created

    def add_text_annotation(self,
                            resource: str | Resource,
                            identifier: str,
                            value: str,
                            frame_index: int | None = None,
                            frame_range: tuple[int, int] | None = None,
                            worklist_id: str | None = None,
                            author_email: str | None = None,
                            imported_from: str | None = None,
                            model_id: str | None = None,
                            source: str | None = 'imported',
                            model_uuid: str | None = None) -> str:
        """
        Add a free-text annotation to a resource, for the whole image or for frames.

        Args:
            resource: The resource unique id or Resource instance.
            identifier: The annotation identifier.
            value: Any free text.
            frame_index: A single frame (0-based). Makes the annotation frame-scoped.
            frame_range: Half-open ``(start, end)`` frame range, 0-based, ``end`` not included.
                Makes the annotation frame-scoped. Mutually exclusive with `frame_index`.
            worklist_id: The annotation worklist unique id.
            author_email: The email to consider as the author of the annotation.
                If None, use the customer of the api key.
            imported_from: The imported from source value.
            model_id: The model unique id.
            source: Annotation source tag.
            model_uuid: Optional registered model UUID.

        Returns:
            The id of the created annotation.

        Example:
            .. code-block:: python

                api.annotations.add_text_annotation(resource, 'findings', 'small fracture line')
                api.annotations.add_text_annotation(resource, 'findings', 'motion blur', frame_range=(10, 20))
        """
        return self._add_value_annotation(AnnotationType.TEXT, resource, identifier, value,
                                          frame_index, frame_range, worklist_id, author_email,
                                          imported_from, model_id, source, model_uuid=model_uuid)

    def add_category_annotation(self,
                                resource: str | Resource,
                                identifier: str,
                                value: str,
                                frame_index: int | None = None,
                                frame_range: tuple[int, int] | None = None,
                                worklist_id: str | None = None,
                                author_email: str | None = None,
                                imported_from: str | None = None,
                                model_id: str | None = None,
                                source: str | None = 'imported',
                                model_uuid: str | None = None) -> str:
        """
        Add a category annotation to a resource, for the whole image or for frames.

        Args:
            resource: The resource unique id or Resource instance.
            identifier: The annotation identifier.
            value: One of the category values set up in the project (e.g. 'Displaced').
            frame_index: A single frame (0-based). Makes the annotation frame-scoped.
            frame_range: Half-open ``(start, end)`` frame range, 0-based, ``end`` not included.
                Makes the annotation frame-scoped. Mutually exclusive with `frame_index`.
            worklist_id: The annotation worklist unique id.
            author_email: The email to consider as the author of the annotation.
                If None, use the customer of the api key.
            imported_from: The imported from source value.
            model_id: The model unique id.
            source: Annotation source tag.
            model_uuid: Optional registered model UUID.

        Returns:
            The id of the created annotation.
        """
        return self._add_value_annotation(AnnotationType.CATEGORY, resource, identifier, value,
                                          frame_index, frame_range, worklist_id, author_email,
                                          imported_from, model_id, source, model_uuid=model_uuid)

    def add_label_annotation(self,
                             resource: str | Resource,
                             identifier: str,
                             frame_index: int | None = None,
                             frame_range: tuple[int, int] | None = None,
                             worklist_id: str | None = None,
                             author_email: str | None = None,
                             imported_from: str | None = None,
                             model_id: str | None = None,
                             source: str | None = 'imported',
                             model_uuid: str | None = None) -> str:
        """
        Add a label annotation to a resource, for the whole image or for frames.
        A label marks that something is present and carries no value.

        Args:
            resource: The resource unique id or Resource instance.
            identifier: The label name (e.g. 'Fracture').
            frame_index: A single frame (0-based). Makes the annotation frame-scoped.
            frame_range: Half-open ``(start, end)`` frame range, 0-based, ``end`` not included.
                Makes the annotation frame-scoped. Mutually exclusive with `frame_index`.
            worklist_id: The annotation worklist unique id.
            author_email: The email to consider as the author of the annotation.
                If None, use the customer of the api key.
            imported_from: The imported from source value.
            model_id: The model unique id.
            source: Annotation source tag.
            model_uuid: Optional registered model UUID.

        Returns:
            The id of the created annotation.
        """
        return self._add_value_annotation(AnnotationType.LABEL, resource, identifier, None,
                                          frame_index, frame_range, worklist_id, author_email,
                                          imported_from, model_id, source, model_uuid=model_uuid)

    def set_frame_ranges(self,
                         resource: str | Resource,
                         identifier: str,
                         type: AnnotationType | str,
                         values: dict[str | float | None, Sequence[tuple[int, int]]],
                         worklist_id: str | None = None,
                         model_id: str | None = None,
                         source: str | None = None) -> dict[str, Any]:
        """
        Replace all frame ranges of one track (resource + identifier + type + author + worklist).

        Anything not in `values` is removed, so passing an empty dict clears the track.

        Args:
            resource: The resource unique id or Resource instance.
            identifier: The annotation identifier.
            type: One of 'text', 'category', 'integer', 'float' or 'label'.
            values: Maps each value to its half-open ``(start, end)`` frame ranges, 0-based.
                Use ``None`` as the key for a label, which carries no value.
            worklist_id: The annotation worklist unique id. Omit for project-level tracks.
            model_id: Registered model name. Only allowed for API keys.
            source: Annotation source tag. Defaults from the auth context when omitted.

        Returns:
            The server response, with the ``created`` and ``deleted`` rows.

        Example:
            .. code-block:: python

                api.annotations.set_frame_ranges(resource, 'position', 'category',
                                                 {'Displaced': [(0, 10), (20, 31)],
                                                  'Normal': [(10, 20)]})
        """
        type = type if isinstance(type, AnnotationType) else AnnotationType(type)
        payload_values = []
        for value, ranges in values.items():
            item: dict[str, Any] = {'frame_ranges': [{'start': start, 'end': end} for start, end in ranges]}
            if value is not None:
                item['value'] = value
            payload_values.append(item)

        payload = _remove_none({
            'identifier': identifier,
            'type': type.value,
            'annotation_worklist_id': worklist_id,
            'values': payload_values,
            'source': source,
            'model_id': model_id,
        })
        resource_id = self._entid(resource)
        resp = self._make_request('PUT',
                                  f'{self.endpoint_base}/{resource_id}/frame-ranges',
                                  json=payload)
        return resp.json()

    def get_frame_ranges(self,
                         resource: str | Resource,
                         worklist_id: str | None = None,
                         created_by: str | None = None) -> list[dict[str, Any]]:
        """
        Get the frame-scoped classifications (text, category, integer, float, label) of a resource,
        one record per identifier + value + author.

        Args:
            resource: The resource unique id or Resource instance.
            worklist_id: Restrict to a worklist. Omit for project-level tracks.
            created_by: Restrict to a single author (email).

        Returns:
            The server records, with ``frame_ranges`` as a list of half-open ``(start, end)`` tuples.
        """
        params = _remove_none({'annotation_worklist_id': worklist_id, 'created_by': created_by})
        resource_id = self._entid(resource)
        records = self._make_request('GET',
                                     f'{self.endpoint_base}/{resource_id}/frame-ranges',
                                     params=params).json()
        for rec in records:
            rec['frame_ranges'] = [(r['start'], r['end']) for r in rec.get('frame_ranges') or []]
        return records

    def upload_predictions(
        self,
        resource: str | Resource,
        predictions: list[Annotation],
        model_name: str | None = None,
        source: str | None = None,
        *,
        model_uuid: str | None = None,
    ) -> list[str]:
        """Upload model prediction annotations for a resource.

        Args:
            resource: The resource unique id or Resource instance.
            predictions: List of Annotation objects from model.predict().
            model_name: The registered model name. Stored as ``created_by_model`` on
                each annotation so predictions can be distinguished from human labels.
            source: Annotation source tag (e.g. 'model_pipeline', 'model_deploy').
            model_uuid: Optional registered model UUID. Forwarded to segmentation uploads
                (skipping client-side MLflow model lookup) and attached to created annotations.

        Non-segmentation predictions are sent in one request. Frame-scope classifications
        that repeat over consecutive frames are merged into one frame-range annotation.

        Returns:
            List of created annotation ids.
        """
        from datamint.entities.annotations import ImageSegmentation, VolumeSegmentation

        model_uuid = _normalize_model_uuid(model_uuid)
        if model_uuid is not None:
            model_name = None

        annotation_ids = []
        others: list[Annotation] = []  # non-segmentation predictions, sent in one request
        for ann in predictions:
            if isinstance(ann, VolumeSegmentation):
                mask = ann.segmentation_data
                if mask is None:
                    _LOGGER.warning(
                        "Skipping volume segmentation with no mask data for resource %s", self._entid(resource)
                    )
                    continue
                ids = self.upload_volume_segmentation(
                    resource=resource,
                    file_path=mask,
                    name=ann.class_map,
                    model_name=model_name,
                    source=source,
                    model_uuid=model_uuid,
                )
                annotation_ids.extend(ids)

            elif isinstance(ann, ImageSegmentation):
                mask = ann.segmentation_data
                if mask is None:
                    _LOGGER.warning(
                        "Skipping segmentation with no mask data for resource %s", self._entid(resource)
                    )
                    continue
                ids = self.upload_segmentations(
                    resource=resource,
                    file_path=mask,
                    name=ann.identifier,
                    frame_index=ann.frame_index,
                    model_name=model_name,
                    source=source,
                    model_uuid=model_uuid,
                )
                annotation_ids.extend(ids)

            else:
                if model_uuid is not None:
                    ann.model_uuid = model_uuid
                    ann.model_id = None
                else:
                    ann.model_id = model_name  # server maps model_id → created_by_model
                ann.source = source
                others.append(ann)

        if others:
            annotation_ids.extend(self.create(resource, _collapse_frame_predictions(others)))

        return annotation_ids

    def _resolve_metadata_for_annotation(
        self,
        resource: str | Resource,
        coords_system: CoordinateSystem,
        metadata: pydicom.Dataset | Nifti1Image | Any,
    ) -> pydicom.Dataset | Nifti1Image | Any:
        """Resolve imaging metadata for geometry coordinate conversion.

        For simple 2D image resources (PNG, JPEG, etc.), metadata is not needed
        and ``None`` is returned directly. For DICOM and NIfTI resources, the
        metadata is fetched from the server or converted as necessary.

        Args:
            resource: The resource unique id or Resource instance.
            coords_system: The coordinate system ('pixel' or 'patient').
            metadata: Pre-existing metadata, or ``None`` to fetch/convert.

        Returns:
            A ``pydicom.Dataset`` or ``Nifti1Image`` suitable for coordinate
            conversion, or ``None`` when not required.
        """
        # Metadata already provided
        if metadata is not None:
            return metadata

        # Simple 2D image resources (PNG, JPEG, etc.) don't have imaging
        # metadata for coordinate conversion – skip it.
        if isinstance(resource, Resource):
            if resource.is_image():
                return None
        else:
            # Need to resolve the Resource first
            resource = self._resources_api.get_by_id(self._entid(resource))
            if resource.is_image():
                return None

        # DICOM: fetch raw dataset
        if resource.is_dicom():
            return resource.fetch_file_data(use_cache='loadonly', auto_convert=True)

        # NIfTI: convert stored dict to NIfTI object
        if resource.is_nifti():
            dict_metadata = resource.metadata
            return metadata_to_nifti_obj(dict_metadata)

        # Other types cannot support patient-coordinate conversion
        raise NotImplementedError(
            'pixel to patient coordinate conversion is only supported for '
            'DICOM and NIfTI resources. Please provide the metadata or send '
            'coordinates in patient coordinates.'
        )

    def add_line_annotation(self,
                            point1: tuple[int, int] | tuple[float, float, float],
                            point2: tuple[int, int] | tuple[float, float, float],
                            resource: str | Resource,
                            identifier: str,
                            frame_index: int | None = None,
                            slice_plane: ViewPlane | None = None,
                            metadata: pydicom.Dataset | Nifti1Image | None = None,
                            coords_system: CoordinateSystem = 'pixel',
                            worklist_id: str | None = None,
                            imported_from: str | None = None,
                            author_email: str | None = None,
                            model_id: str | None = None,
                            source: str | None = 'imported',
                            model_uuid: str | None = None) -> str:
        """
        Add a line annotation to a resource.

        Args:
            point1: The first point of the line. Can be a 2d or 3d point.
                If `coords_system` is 'pixel', it must be a 2d point and it represents the pixel coordinates of the image.
                If `coords_system` is 'patient', it must be a 3d point and it represents the patient coordinates of the image, relative
                to the DICOM metadata.
            If `coords_system` is 'patient', it must be a 3d point.
            point2: The second point of the line. See `point1` for more details.
            resource: The resource unique id or Resource instance.
            identifier: The annotation identifier, also as known as the annotation's label.
            frame_index: The frame index of the annotation.
            coords_system: The coordinate system of the points. Can be 'pixel', or 'patient'.
                If 'pixel', the points are in pixel coordinates. If 'patient', the points are in patient coordinates (see DICOM patient coordinates).
            project: The project unique id or name.
            worklist_id: The annotation worklist unique id. Optional.
            imported_from: The imported from source value.
            author_email: The email to consider as the author of the annotation. If None, use the customer of the api key.
            model_id: The model unique id. Optional.
            source: Annotation source tag. Defaults to 'imported' since this is a direct API
                entry point; :meth:`upload_predictions` overrides it with 'model_pipeline'/'model_deploy'.
            model_uuid: Optional registered model UUID.

        Example:
            .. code-block:: python

                resource = api.resources.get_list(project_name='Example Project')[0]
                api.annotations.add_line_annotation(
                    [0, 0],
                    (10, 30),
                    resource_id=resource.id,
                    identifier='Line1',
                    frame_index=2,
                    project='Example Project',
                )
        """

        resolved_metadata = self._resolve_metadata_for_annotation(
            resource,
            coords_system,
            metadata,
        )

        annotation = LineAnnotation.from_points(
            point1,
            point2,
            identifier=identifier,
            frame_index=frame_index,
            slice_plane=slice_plane,
            metadata=resolved_metadata,
            coords_system=coords_system,
            annotation_worklist_id=worklist_id,
            imported_from=imported_from,
            import_author=author_email,
            model_id=model_id,
            source=source,
            model_uuid=model_uuid,
        )

        resource_id = self._entid(resource)
        created = self.create(resource_id, annotation)
        if not isinstance(created, str):
            raise TypeError('Expected a single annotation id for line annotation creation.')
        return created

    def add_box_annotation(self,
                           point1: tuple[int, int] | tuple[float, float, float],
                           point2: tuple[int, int] | tuple[float, float, float],
                           resource: str | Resource,
                           identifier: str,
                           frame_index: int | None = None,
                           slice_plane: ViewPlane | None = None,
                           metadata: pydicom.Dataset | Nifti1Image | None = None,
                           coords_system: CoordinateSystem = 'pixel',
                           worklist_id: str | None = None,
                           imported_from: str | None = None,
                           author_email: str | None = None,
                           model_id: str | None = None,
                           source: str | None = 'imported',
                           model_uuid: str | None = None) -> str:
        """
        Add a box annotation to a resource.

        Args:
            point1: The first point of the box (top-left corner). Can be a 2d or 3d point.
                If `coords_system` is 'pixel', it must be a 2d point and it represents the pixel coordinates of the image.
                If `coords_system` is 'patient', it must be a 3d point and it represents the patient coordinates of the image, relative
                to the DICOM metadata.
            point2: The second point of the box (bottom-right corner). See `point1` for more details.
            resource: The resource unique id or Resource instance.
            identifier: The annotation identifier, also known as the annotation's label.
            frame_index: The frame index of the annotation.
            slice_plane: The view plane for the slice (e.g., ViewPlane.AXIAL, ViewPlane.SAGITTAL, ViewPlane.AXIAL).
            metadata: The DICOM or NIfTI metadata of the resource. If provided and `coords_system` is 'patient',
                the coordinates will be converted automatically using the metadata.
            coords_system: The coordinate system of the points. Can be 'pixel', or 'patient'.
                If 'pixel', the points are in pixel coordinates. If 'patient', the points are in patient coordinates (see DICOM patient coordinates).
            worklist_id: The annotation worklist unique id. Optional.
            imported_from: The imported from source value.
            author_email: The email to consider as the author of the annotation. If None, use the customer of the api key.
            model_id: The model unique id. Optional.
            source: Annotation source tag. Defaults to 'imported' since this is a direct API
                entry point; :meth:`upload_predictions` overrides it with 'model_pipeline'/'model_deploy'.
            model_uuid: Optional registered model UUID.

        Example:
            .. code-block:: python

                resource = api.resources.get_list(project_name='Example Project')[0]

                # Pixel coordinates
                api.annotations.add_box_annotation(
                    (0, 0),
                    (100, 200),
                    resource=resource,
                    identifier='Box1',
                    frame_index=2,
                )

                # Patient coordinates (requires DICOM/NIfTI metadata)
                api.annotations.add_box_annotation(
                    (10.5, 20.3, 30.1),
                    (50.2, 60.4, 70.5),
                    resource=resource,
                    identifier='Box2',
                    coords_system='patient',
                )
        """

        resolved_metadata = self._resolve_metadata_for_annotation(
            resource,
            coords_system,
            metadata,
        )

        resource_id = self._entid(resource)

        annotation = BoxAnnotation.from_points(
            point1,
            point2,
            identifier=identifier,
            frame_index=frame_index,
            slice_plane=slice_plane,
            metadata=resolved_metadata,
            coords_system=coords_system,
            annotation_worklist_id=worklist_id,
            imported_from=imported_from,
            import_author=author_email,
            model_id=model_id,
            source=source,
            model_uuid=model_uuid,
        )

        created = self.create(resource_id, annotation)
        if not isinstance(created, str):
            raise TypeError('Expected a single annotation id for box annotation creation.')
        return created

    def add_point_annotation(self,
                             point: tuple[int, int] | tuple[float, float, float],
                             resource: str | Resource,
                             identifier: str,
                             frame_index: int | None = None,
                             slice_plane: ViewPlane | None = None,
                             metadata: pydicom.Dataset | Nifti1Image | None = None,
                             coords_system: CoordinateSystem = 'pixel',
                             worklist_id: str | None = None,
                             imported_from: str | None = None,
                             author_email: str | None = None,
                             model_id: str | None = None,
                             source: str | None = 'imported',
                             value: dict[str, Any] | None = None,
                             model_uuid: str | None = None) -> str:
        """
        Add a point annotation to a resource.

        Args:
            point: The point coordinates. Can be a 2d or 3d point.
                If `coords_system` is 'pixel', it must be a 2d point and it represents the pixel coordinates of the image.
                If `coords_system` is 'patient', it must be a 3d point and it represents the patient coordinates of the image, relative
                to the DICOM metadata.
            resource: The resource unique id or Resource instance.
            identifier: The annotation identifier, also known as the annotation's label.
            frame_index: The frame index of the annotation.
            slice_plane: The view plane for the slice (e.g., ViewPlane.AXIAL, ViewPlane.SAGITTAL, ViewPlane.AXIAL).
            metadata: The DICOM or NIfTI metadata of the resource. If provided and `coords_system` is 'patient',
                the coordinates will be converted automatically using the metadata.
            coords_system: The coordinate system of the point. Can be 'pixel', or 'patient'.
                If 'pixel', the point is in pixel coordinates. If 'patient', the point is in patient coordinates (see DICOM patient coordinates).
            worklist_id: The annotation worklist unique id. Optional.
            imported_from: The imported from source value.
            author_email: The email to consider as the author of the annotation. If None, use the customer of the api key.
            model_id: The model unique id. Optional.
            source: Annotation source tag. Defaults to 'imported' since this is a direct API
                entry point; :meth:`upload_predictions` overrides it with 'model_pipeline'/'model_deploy'.
            value: Optional free-form payload stored as the annotation ``value`` (JSON-serialized).
            model_uuid: Optional registered model UUID.

        Example:
            .. code-block:: python

                resource = api.resources.get_list(project_name='Example Project')[0]
                api.annotations.add_point_annotation(
                    (500, 375),
                    resource=resource,
                    identifier='wheel_point',
                    frame_index=2,
                )
        """

        resolved_metadata = self._resolve_metadata_for_annotation(
            resource,
            coords_system,
            metadata,
        )

        resource_id = self._entid(resource)

        annotation = PointAnnotation.from_point(
            point,
            identifier=identifier,
            frame_index=frame_index,
            slice_plane=slice_plane,
            metadata=resolved_metadata,
            coords_system=coords_system,
            annotation_worklist_id=worklist_id,
            imported_from=imported_from,
            import_author=author_email,
            model_id=model_id,
            source=source,
            payload=value,
            model_uuid=model_uuid,
        )

        created = self.create(resource_id, annotation)
        if not isinstance(created, str):
            raise TypeError('Expected a single annotation id for point annotation creation.')
        return created

    def add_polyline_annotation(self,
                                points: Sequence[tuple[int, int] | tuple[float, float, float]],
                                resource: str | Resource,
                                identifier: str,
                                closed: bool = False,
                                frame_index: int | None = None,
                                slice_plane: ViewPlane | None = None,
                                metadata: pydicom.Dataset | Nifti1Image | None = None,
                                coords_system: CoordinateSystem = 'pixel',
                                worklist_id: str | None = None,
                                imported_from: str | None = None,
                                author_email: str | None = None,
                                model_id: str | None = None,
                                source: str | None = 'imported',
                                value: dict[str, Any] | None = None,
                                model_uuid: str | None = None) -> str:
        """
        Add a polyline (or closed contour) annotation to a resource.

        Args:
            points: The vertices of the polyline, in order. Each can be a 2d or 3d point.
                If `coords_system` is 'pixel', they must be 2d points representing pixel coordinates of the image.
                If `coords_system` is 'patient', they must be 3d points representing patient coordinates of the image, relative
                to the DICOM metadata.
            resource: The resource unique id or Resource instance.
            identifier: The annotation identifier, also known as the annotation's label.
            closed: Whether the shape loops back to its first vertex, forming a closed contour instead of an open polyline.
            frame_index: The frame index of the annotation.
            slice_plane: The view plane for the slice (e.g., ViewPlane.AXIAL, ViewPlane.SAGITTAL, ViewPlane.AXIAL).
            metadata: The DICOM or NIfTI metadata of the resource. If provided and `coords_system` is 'patient',
                the coordinates will be converted automatically using the metadata.
            coords_system: The coordinate system of the points. Can be 'pixel', or 'patient'.
                If 'pixel', the points are in pixel coordinates. If 'patient', the points are in patient coordinates (see DICOM patient coordinates).
            worklist_id: The annotation worklist unique id. Optional.
            imported_from: The imported from source value.
            author_email: The email to consider as the author of the annotation. If None, use the customer of the api key.
            model_id: The model unique id. Optional.
            source: Annotation source tag. Defaults to 'imported' since this is a direct API
                entry point; :meth:`upload_predictions` overrides it with 'model_pipeline'/'model_deploy'.
            value: Optional free-form payload JSON-serialized into the annotation ``value``.
            model_uuid: Optional registered model UUID.

        Example:
            .. code-block:: python

                resource = api.resources.get_list(project_name='Example Project')[0]
                api.annotations.add_polyline_annotation(
                    [(0, 0), (10, 30), (25, 5)],
                    resource=resource,
                    identifier='vessel_wall',
                    closed=True,
                )
        """

        resolved_metadata = self._resolve_metadata_for_annotation(
            resource,
            coords_system,
            metadata,
        )

        resource_id = self._entid(resource)

        annotation = RegionAnnotation.from_points(
            points,
            identifier=identifier,
            closed=closed,
            frame_index=frame_index,
            slice_plane=slice_plane,
            metadata=resolved_metadata,
            coords_system=coords_system,
            annotation_worklist_id=worklist_id,
            imported_from=imported_from,
            import_author=author_email,
            model_id=model_id,
            source=source,
            payload=value,
            model_uuid=model_uuid,
        )

        created = self.create(resource_id, annotation)
        if not isinstance(created, str):
            raise TypeError('Expected a single annotation id for polyline annotation creation.')
        return created

    def download_file(self,
                      annotation: str | Annotation,
                      fpath_out: str | os.PathLike | None = None) -> bytes:
        """
        Download the segmentation file for a given resource and annotation.

        Args:
            annotation: The annotation unique id or an annotation object.
            fpath_out: (Optional) The file path to save the downloaded segmentation file.

        Returns:
            bytes: The content of the downloaded segmentation file in bytes format.
        """
        if isinstance(annotation, Annotation):
            annotation_id = annotation.id
            resource_id = annotation.resource_id
        else:
            annotation_id = annotation
            resource_id = self.get_by_id(annotation_id).resource_id

        resp = self._make_request('GET', f'/annotations/{resource_id}/annotations/{annotation_id}/file')
        if fpath_out:
            with open(fpath_out, 'wb') as f:
                f.write(resp.content)
        return resp.content

    async def _async_download_segmentation_file(self,
                                                annotation: str | Annotation,
                                                save_path: str | Path,
                                                session: aiohttp.ClientSession | None = None,
                                                progress_bar: tqdm | None = None):
        """
        Asynchronously download a segmentation file.

        Args:
            annotation (str | dict): The annotation unique id or an annotation object.
            save_path (str | Path): The path to save the file.
            session (aiohttp.ClientSession): The aiohttp session to use for the request.
            progress_bar (tqdm | None): Optional progress bar to update after download completion.

        Returns:
            dict: A dictionary with 'success' (bool) and optional 'error' (str) keys.
        """
        if isinstance(annotation, Annotation):
            annotation_id = annotation.id
            resource_id = annotation.resource_id
        else:
            annotation_id = annotation
            try:
                resource_id = self.get_by_id(annotation_id).resource_id
            except Exception as e:
                error_msg = f"Failed to get resource_id for annotation {annotation_id}: {e!s}"
                _LOGGER.error(error_msg)
                if progress_bar:
                    progress_bar.update(1)
                return {'success': False, 'annotation_id': annotation_id, 'error': error_msg}

        try:
            async with self._make_request_async('GET',
                                                f'/annotations/{resource_id}/annotations/{annotation_id}/file',
                                                session=session) as resp:
                data_bytes = await resp.read()
                with open(save_path, 'wb') as f:
                    f.write(data_bytes)
            if progress_bar:
                progress_bar.update(1)
            return {'success': True, 'annotation_id': annotation_id}
        except Exception as e:
            error_msg = f"Failed to download annotation {annotation_id}: {e!s}"
            _LOGGER.error(error_msg)
            if progress_bar:
                progress_bar.update(1)
            return {'success': False, 'annotation_id': annotation_id, 'error': error_msg}

    def download_multiple_files(self,
                                annotations: Sequence[str | Annotation],
                                save_paths: Sequence[str | Path] | str
                                ) -> list[dict[str, Any]]:
        """
        Download multiple segmentation files and save them to the specified paths.

        Args:
            annotations: A list of annotation unique ids or annotation objects.
            save_paths: A list of paths to save the files or a directory path.

        Returns:
            List of dictionaries with 'success', 'annotation_id', and optional 'error' keys.

        Note:
            If any downloads fail, they will be logged but the process will continue.
            A summary of failed downloads will be logged at the end.
        """
        import nest_asyncio
        nest_asyncio.apply()

        async def _download_all_async():
            session = self._get_aiohttp_session()
            tasks = [
                self._async_download_segmentation_file(
                    annotation, save_path=path, session=session, progress_bar=progress_bar)
                for annotation, path in zip(annotations, save_paths, strict=True)
            ]
            return await asyncio.gather(*tasks)

        if isinstance(save_paths, (str, Path)):
            save_paths = [os.path.join(os.fspath(save_paths), self._entid(ann))
                          for ann in annotations]
        elif len(save_paths) != len(annotations):
            raise ValueError(
                f"Length of save_paths ({len(save_paths)}) must match "
                f"length of annotations ({len(annotations)})."
            )

        with tqdm(total=len(annotations), desc="Downloading segmentations", unit="file") as progress_bar:
            loop = asyncio.get_event_loop()
            results = loop.run_until_complete(_download_all_async())

        # Log summary of failures
        failures = [r for r in results if not r['success']]
        if failures:
            _LOGGER.warning(f"Failed to download {len(failures)} out of {len(annotations)} annotations")
            _USER_LOGGER.warning(f"Failed to download {len(failures)} out of {len(annotations)} annotations")
            for failure in failures:
                _LOGGER.debug(f"  - {failure['annotation_id']}: {failure['error']}")
        else:
            _USER_LOGGER.info(f"Successfully downloaded all {len(annotations)} annotations")

        return results

    def bulk_download_file(self,
                           annotations: Sequence[str | Annotation],
                           save_paths: Sequence[str | Path] | str
                           ) -> list[dict[str, Any]]:
        """Alias for :py:meth:`download_multiple_files`"""
        return self.download_multiple_files(annotations, save_paths)

    def patch(self,
              annotation: str | Annotation,
              identifier: str | None = None,
              project: 'str | Project | None' = None) -> None:
        """
        Partially update an annotation's metadata.

        Args:
            annotation: The annotation unique id or Annotation instance.
            identifier: Optional new identifier/label for the annotation.
            project: Optional project ID or Project instance to associate with the annotation.

        Raises:
            ServerError: If the update fails.
        """
        annotation_id = self._entid(annotation)

        payload = {'identifier': identifier,
                  'project_id': self._entid(project) if project is not None else None}
        # remove None values
        payload = {k: v for k, v in payload.items() if v is not None}
        if len(payload) == 0:
            _LOGGER.info("No fields to update for annotation patch.")
            return

        resp = self._make_request('PATCH',
                                  f'{self.endpoint_base}/{annotation_id}',
                                  json=payload)

        respdata = resp.json()
        if isinstance(respdata, dict) and 'error' in respdata:
            raise ServerError(respdata['error'])

    def approve(self, annotation: str | Annotation) -> None:
        """Approve an annotation.

        Args:
            annotation: The annotation unique id or Annotation instance.
        """
        annotation_id = self._entid(annotation)
        self._make_request('PATCH', f'{self.endpoint_base}/{annotation_id}/approve')

    def delete_batch(self, annotation_ids: list[str | Annotation]) -> None:
        """Delete multiple annotations in a single request.

        Args:
            annotation_ids: List of annotation unique ids or Annotation instances.
        """
        ids = [self._entid(a) for a in annotation_ids]
        self._make_request('POST', f'{self.endpoint_base}/delete-batch', json={'ids': ids})

    def _get_resource(self, ann: Annotation) -> Resource:
        if ann.resource_id is None:
            raise ValueError('Annotation does not have an associated resource_id.')
        return self._resources_api.get_by_id(ann.resource_id)
