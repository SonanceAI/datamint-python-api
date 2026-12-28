import asyncio
import io
import json
import logging
import os
import re
import threading
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import IO, Any, Literal, TypeAlias, overload

import aiohttp
import httpx
import pydicom
from medimgkit import dicom_utils, standardize_mimetype
from medimgkit.dicom_utils import anonymize_dicom, is_dicom, is_dicom_report, to_bytesio
from medimgkit.format_detection import DEFAULT_MIME_TYPE, guess_extension, guess_typez
from medimgkit.io_utils import is_io_object
from medimgkit.nifti_utils import DEFAULT_NIFTI_MIME, NIFTI_MIMES
from PIL import Image
from pydicom import config as pydicom_config
from tqdm.auto import tqdm

from datamint.configs import DEFAULT_UPLOAD_WORKLIST_NAME
from datamint.entities import Channel, Project, Resource
from datamint.entities.annotation_worklist import AnnotationWorklist
from datamint.entities.annotations import AnnotationType
from datamint.entities.annotations.annotation import Annotation
from datamint.exceptions import DatamintException, ItemNotFoundError, ServerError, ValidationError
from datamint.types import ImagingData
from datamint.utils.date_utils import to_iso_date_str
from datamint.utils.collection_utils import ChainedSequence

from ..base_api import _CONNECTOR_LIMIT, ApiConfig, BaseApi
from ..entity_base_api import CreatableEntityApi, DeletableEntityApi

_LOGGER = logging.getLogger(__name__)
_USER_LOGGER = logging.getLogger('user_logger')

ResourceStatus: TypeAlias = Literal['inbox', 'published']
"""TypeAlias: The resource status accepted by the ``status`` filter. Possible values: 'inbox', 'published'. """

ResourceFields: TypeAlias = Literal['modality', 'created_by', 'published_by', 'published_on', 'filename', 'created_at']
"""TypeAlias: The available fields to order resources. Possible values: 'modality', 'created_by', 'published_by', 'published_on', 'filename', 'created_at' (default).
"""


_LARGE_FILE_THRESHOLD = 300 * 1024 * 1024  # 300 MB
_UPLOAD_BATCH_SIZE = 20
_HEAVY_UPLOAD_LIMIT = 4
_HEAVY_UPLOAD_THRESHOLD = 50 * 1024 * 1024  # 50 MB
# only one preparation runs at a time
_DICOM_PREP_LOCK = threading.Lock()
_LATERALITY_TAGS = ['ImageLaterality', 'FrameLaterality', 'Laterality']


@dataclass
class ResourceUploadItem:
    """Per-resource specification for :meth:`ResourcesApi.bulk_upload` and :meth:`ResourcesApi.bulk_upload_async`.

    Attributes:
        file: File path, file-like object, ``pydicom.Dataset``, or a zero-argument
            callable that lazily produces any of those inside the upload worker thread.
            When a callable returns an IO object (e.g. ``BytesIO``), it is closed
            automatically as soon as the upload finishes to keep memory bounded.
        tags: Optional tags for this resource (merged with any method-level ``tags``).
        metadata: Optional JSON metadata dict or path to a JSON metadata file.
        mimetype: Optional MIME type override (falls back to method-level ``mimetype`` or auto-detection).
        modality: Optional modality override (falls back to method-level ``modality``).
        channel: Optional upload channel override (falls back to method-level ``channel``).
        anonymize: Optional DICOM anonymization override (falls back to method-level ``anonymize``).
        anonymize_retain_codes: Optional DICOM retain codes override.
        mung_filename: Optional filename munging override.
        publish: Optional publish flag override (forced ``True`` when ``publish_to`` is set).
        segmentation_files: Optional segmentation files dict or sequence of file paths for this resource.
    """
    file: str | Path | IO | pydicom.Dataset | Callable[[], str | Path | IO | pydicom.Dataset]
    tags: Sequence[str] | None = None
    metadata: str | dict | None = None
    mimetype: str | None = None
    modality: str | None = None
    channel: str | None = None
    anonymize: bool | None = None
    anonymize_retain_codes: Sequence[tuple] | None = None
    mung_filename: Sequence[int] | Literal['all'] | None = None
    publish: bool | None = None
    segmentation_files: dict | Sequence[str] | None = None


def _infinite_gen(x):
    while True:
        yield x


_UUID_PATTERN = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', re.I)


def _looks_like_uuid(value: str) -> bool:
    return bool(_UUID_PATTERN.match(value))


def _segment_identifiers(segmentation_files: Sequence[dict | None] | None) -> list[str]:
    """Segment names given with the segmentation files, in order of appearance.

    The `names` of a segmentation file is a str, a {value: name} dict, or a list of them (one per file).
    """
    identifiers = []
    for segfiles in segmentation_files or []:
        if segfiles is None:
            continue
        names = segfiles.get('names')
        for entry in [names] if isinstance(names, (dict, str)) else (names or []):
            if isinstance(entry, dict):
                values = [v for k, v in entry.items() if k != 'default']
            else:
                values = [entry] if isinstance(entry, str) else []
            identifiers.extend(v for v in values if v not in identifiers)
    return identifiers


def _get_file_path(all_files_path: Sequence[str | IO], index: int) -> str | IO:
    with _DICOM_PREP_LOCK, pydicom_config.disable_value_validation():
        return all_files_path[index]


class _UploadSlot:
    """Holds one slot of a semaphore. """
    def __init__(self, semaphore: asyncio.Semaphore):
        self._semaphore = semaphore
        self._held = False

    async def __aenter__(self) -> '_UploadSlot':
        await self._semaphore.acquire()
        self._held = True
        return self

    async def __aexit__(self, *exc_info) -> None:
        self.release()

    def release(self) -> None:
        if self._held:
            self._held = False
            self._semaphore.release()


class _ProgressFileIO(io.IOBase):
    """File wrapper that updates a progress bar on read."""
    def __init__(self, f: IO, pbar: tqdm):
        self._f = f
        self._pbar = pbar
    def read(self, size=-1):
        chunk = self._f.read(size)
        if chunk:
            self._pbar.update(len(chunk))
        return chunk
    def __getattr__(self, attr):
        return getattr(self._f, attr)


def _open_io(file_path: str | Path | IO, mode: str = 'rb') -> IO:
    if isinstance(file_path, (str, Path)):
        return open(file_path, 'rb')
    return file_path


class ResourcesApi(CreatableEntityApi[Resource], DeletableEntityApi[Resource]):
    """API handler for resource-related endpoints."""

    _ENDPOINT_BASE = 'resources'

    def __init__(self,
                 config: ApiConfig,
                 client: httpx.Client | None = None,
                 annotations_api=None,
                 projects_api=None
                 ) -> None:
        """Initialize the resources API handler.

        Args:
            config: API configuration containing base URL, API key, etc.
            client: Optional HTTP client instance. If None, a new one will be created.
        """
        from .annotations_api import AnnotationsApi
        from .projects_api import ProjectsApi
        super().__init__(config, Resource, ResourcesApi._ENDPOINT_BASE, client)
        self.annotations_api = AnnotationsApi(
            config, client, resources_api=self) if annotations_api is None else annotations_api
        self.projects_api = projects_api or ProjectsApi(config, client, resources_api=self)
        # bounds how many large in-memory payloads (e.g. assembled DICOM volumes) are alive at once
        self._heavy_upload_slots = asyncio.Semaphore(_HEAVY_UPLOAD_LIMIT)

    def get_list(self,
                 status: ResourceStatus | None = None,
                 from_date: date | str | None = None,
                 to_date: date | str | None = None,
                 tags: Sequence[str] | None = None,
                 modality: str | None = None,
                 mimetype: str | None = None,
                 source_filepath: str | Path | None = None,
                 #  return_ids_only: bool = False,
                 order_field: ResourceFields | None = None,
                 order_ascending: bool | None = None,
                 channel: str | None = None,
                 project_name: Project | str | list[str] | None = None,
                 filename: str | None = None,
                 limit: int | None = None,
                 deleted: Literal['exclude', 'include', 'only'] | None = None
                 ) -> Sequence[Resource]:
        """Get resources with optional filtering.

        Args:
            status: The resource status. Possible values: 'inbox', 'published' or None. If None, it will return all resources.
            from_date : The start date (inclusive).
            to_date: The end date (exclusive).
            tags: The tags to filter the resources.
            modality: The modality of the resources.
            mimetype: The mimetype of the resources.
            source_filepath: Filter resources by source file path.
            order_field: The field to order the resources. See :data:`~ResourceFields`.
            order_ascending: Whether to order the resources in ascending order.
            project_name: The project name or a list of project names to filter resources by project.
                If multiple projects are provided, resources will be filtered to include only those belonging to ALL of the specified projects.
            deleted: 'exclude' (server default) returns live resources, 'only' returns deleted ones,
                'include' returns both. Deleted resources are only visible to admins and librarians.
        """

        # Prepare the payload
        payload = {
            "from": to_iso_date_str(from_date),
            "to": to_iso_date_str(to_date),
            "status": status if status is not None else "",
            "modality": modality,
            "mimetype": mimetype,
            # "ids": return_ids_only,
            "order_field": order_field,
            "order_by_asc": order_ascending,
            "channel_name": channel,
            "filename": filename,
            "deleted": deleted,
        }
        # remove nones from payload
        payload = {k: v for k, v in payload.items() if v is not None}
        if project_name is not None:
            if isinstance(project_name, str):
                project_name = [project_name]
            elif isinstance(project_name, Project):
                project_name = [project_name.name]
            payload["project"] = json.dumps({'items': project_name,
                                             'filterType': 'intersection'})  # union or intersection

        if tags is not None:
            if isinstance(tags, str):
                tags = [tags]
            tags_filter = {
                "items": tags,
                "filterType": "union"
            }
            payload['tags'] = json.dumps(tags_filter)

        requested_source_filepath = None
        if source_filepath is not None:
            requested_source_filepath = os.path.abspath(os.path.expanduser(str(source_filepath)))

        resources = super().get_list(limit=None if requested_source_filepath is not None else limit,
                                     params=payload)

        if requested_source_filepath is not None:
            resources = [
                resource for resource in resources
                if resource.source_filepath is not None
                and os.path.abspath(os.path.expanduser(resource.source_filepath)) == requested_source_filepath
            ]

        if limit is not None and requested_source_filepath is not None:
            resources = resources[:limit]

        return resources

    def get_annotations(self, resource: str | Resource,
                        annotation_type: AnnotationType | str | None = None) -> Sequence[Annotation]:
        """Get annotations for a specific resource.

        Args:
            resource: The resource ID or Resource instance to fetch annotations for.

        Returns:
            A sequence of Annotation objects associated with the specified resource.
        """
        return self.annotations_api.get_list(resource=resource,
                                             load_ai_segmentations=True,
                                             annotation_type=annotation_type)

    @staticmethod
    def __process_files_parameter(
        file_path: str | Path | Sequence[str | Path | IO | pydicom.Dataset],
        *,
        serialize_datasets: bool = False,
    ) -> Sequence[str | Path | IO | pydicom.Dataset]:
        """
        Process the file_path parameter to ensure it is a sequence of file paths, IO objects,
        or pydicom Datasets without eagerly materializing lazy sequences.
        """
        if isinstance(file_path, (str, Path)) and os.path.isdir(file_path):
            dir_path = os.fspath(file_path)
            return [
                os.path.join(dir_path, f)
                for f in os.listdir(dir_path)
                if os.path.isfile(os.path.join(dir_path, f))
            ]

        # Preserve lazy sequences (e.g. AssembledDICOMsResult, ChainedSequence)
        if not isinstance(file_path, (list, tuple)):
            return file_path

        if not serialize_datasets:
            return file_path

        processed_files: list[str | Path | IO | pydicom.Dataset] = []
        for item in file_path:
            if isinstance(item, pydicom.Dataset):
                fname = getattr(item, 'filename', None) or 'dicom.dcm'
                processed_files.append(to_bytesio(item, fname))
            else:
                processed_files.append(item)
        return processed_files

    def _assemble_dicoms(self, files_path: Sequence[str | IO],
                         progress_bar: bool = False
                         ) -> tuple[Sequence[str | IO], bool, Sequence[int]]:
        """
        Assembles DICOM files into a single file.

        Args:
            files_path: The paths to the DICOM files to assemble.

        Returns:
            A tuple containing:
                - The paths to the assembled DICOM files.
                - A boolean indicating if the assembly was necessary.
                - same length as the output assembled DICOMs, mapping assembled DICOM to original DICOMs.
        """
        dicoms_files_path = []
        other_files_path = []
        dicom_original_idxs = []
        others_original_idxs = []
        for i, f in enumerate(files_path):
            if is_dicom(f):
                dicoms_files_path.append(f)
                dicom_original_idxs.append(i)
            else:
                other_files_path.append(f)
                others_original_idxs.append(i)

        orig_len = len(dicoms_files_path)
        if orig_len == 0:
            _LOGGER.debug("No DICOM files found to assemble.")
            return files_path, False, []
        dicoms_files_path = dicom_utils.assemble_dicoms(dicoms_files_path,
                                                        return_as_IO=True,
                                                        progress_bar=progress_bar)

        new_len = len(dicoms_files_path)
        if new_len != orig_len:
            _LOGGER.info(f"Assembled {new_len} dicom files out of {orig_len} files.")
            mapping_idx = [None] * len(files_path)

            files_path = ChainedSequence(dicoms_files_path, other_files_path)

            assembled = True
            for orig_idx, value in zip(dicom_original_idxs, dicoms_files_path.inverse_mapping_idx):
                mapping_idx[orig_idx] = value
            for i, orig_idx in enumerate(others_original_idxs):
                mapping_idx[orig_idx] = new_len + i
        else:
            assembled = False
            mapping_idx = list(range(len(files_path)))

        return files_path, assembled, mapping_idx

    @staticmethod
    def _read_dicom_laterality(file_path: str | Path | IO) -> str | None:
        """Read only the laterality header tags from a DICOM without loading pixel data."""
        with _DICOM_PREP_LOCK:
            if is_io_object(file_path):
                start_pos = file_path.tell()
                try:
                    ds = pydicom.dcmread(
                        file_path,
                        stop_before_pixels=True,
                        specific_tags=_LATERALITY_TAGS,
                    )
                finally:
                    file_path.seek(start_pos)
            else:
                ds = pydicom.dcmread(
                    file_path,
                    stop_before_pixels=True,
                    specific_tags=_LATERALITY_TAGS,
                )
            return dicom_utils.get_dicom_laterality(ds)

    @staticmethod
    def _prepare_dicom_dataset(
        ds: pydicom.Dataset,
        filename: str,
        anonymize: bool,
        anonymize_retain_codes: Sequence[tuple],
    ) -> tuple[io.BytesIO, str | None]:
        """Optionally anonymize and serialize an already-loaded ``pydicom.Dataset`` once."""
        with _DICOM_PREP_LOCK:
            if anonymize:
                _LOGGER.info(f"Anonymizing {filename}")
                ds = anonymize_dicom(ds, retain_codes=anonymize_retain_codes)
            lat = dicom_utils.get_dicom_laterality(ds)
            return to_bytesio(ds, filename), lat

    @staticmethod
    def _prepare_dicom(file_path: str | Path | IO,
                       filename: str,
                       anonymize: bool,
                       anonymize_retain_codes: Sequence[tuple]) -> tuple[io.BytesIO, str | None]:
        """Read, optionally anonymize and serialize a DICOM. CPU-heavy, meant to run off the event loop."""
        with _DICOM_PREP_LOCK:
            ds = pydicom.dcmread(file_path)
            if anonymize:
                _LOGGER.info(f"Anonymizing {file_path}")
                ds = anonymize_dicom(ds, retain_codes=anonymize_retain_codes)
            lat = dicom_utils.get_dicom_laterality(ds)
            # make the dicom `ds` object a file-like object in order to avoid unnecessary disk writes
            return to_bytesio(ds, filename), lat

    async def _upload_single_resource_async(self,
                                            file_path: str | Path | IO | pydicom.Dataset,
                                            mimetype: str | None = None,
                                            anonymize: bool = False,
                                            anonymize_retain_codes: Sequence[tuple] = [],
                                            tags: list[str] | None = None,
                                            mung_filename: Sequence[int] | Literal['all'] | None = None,
                                            channel: str | None = None,
                                            session=None,
                                            modality: str | None = None,
                                            publish: bool = False,
                                            metadata_file: str | dict | None = None,
                                            upload_slot: _UploadSlot | None = None,
                                            *,
                                            use_semaphore: bool = True,
                                            close_io_on_finish: bool = True,
                                            ) -> str:
        input_io = file_path if (close_io_on_finish and is_io_object(file_path)) else None
        f: IO | None = None
        owns_file = False
        upload_pbar: tqdm | None = None
        try:
            if tags is None:
                tags = []
            is_dataset = isinstance(file_path, pydicom.Dataset)
            if is_dataset:
                raw_name = getattr(file_path, 'filename', None) or 'dicom.dcm'
                source_filepath = os.path.abspath(os.path.expanduser(str(raw_name)))
                filename = os.path.basename(source_filepath)
            elif is_io_object(file_path):
                raw_name = getattr(file_path, 'name', None) or 'file'
                source_filepath = os.path.abspath(os.path.expanduser(str(raw_name)))
                filename = os.path.basename(source_filepath)
            else:
                expanded_path = os.path.expanduser(os.fspath(file_path))
                source_filepath = os.path.abspath(expanded_path)
                filename = os.path.basename(source_filepath)
                if not os.path.exists(expanded_path):
                    raise FileNotFoundError(f"File not found: {file_path}")
                file_path = expanded_path

            if session is not None and not isinstance(session, aiohttp.ClientSession):
                raise ValueError("session must be an aiohttp.ClientSession object.")

            if mung_filename is not None:
                file_parts = Path(source_filepath).parts
                if file_parts[0] == os.path.sep:
                    file_parts = file_parts[1:]
                if mung_filename == 'all':
                    new_filename = '_'.join(file_parts)
                else:
                    folder_parts = file_parts[:-1]
                    new_filename = '_'.join([folder_parts[i-1] for i in mung_filename if i <= len(folder_parts)])
                    new_filename += '_' + file_parts[-1]
                filename = new_filename

            if not mimetype or mimetype == DEFAULT_MIME_TYPE:
                if is_dataset:
                    mimetype = 'application/dicom'
                else:
                    probe_target = str(file_path) if isinstance(file_path, Path) else file_path
                    mimetype_list, ext = guess_typez(probe_target, use_magic=False)
                    for mime in mimetype_list:
                        if mime in NIFTI_MIMES:
                            mimetype = DEFAULT_NIFTI_MIME
                            break
                    else:
                        if ext == '.nii.gz' or filename.lower().endswith('nii.gz'):
                            mimetype = DEFAULT_NIFTI_MIME
                        else:
                            mimetype = mimetype_list[-1] if mimetype_list and mimetype_list[-1] else DEFAULT_MIME_TYPE
            if (not mimetype) or mimetype == DEFAULT_MIME_TYPE:
                msg = f"Could not determine mimetype for file {source_filepath}."
                _LOGGER.warning(msg)
                _USER_LOGGER.warning(msg)

            mimetype = standardize_mimetype(mimetype)

            is_non_dicom_mime = mimetype.startswith(('image/', 'video/')) or mimetype == DEFAULT_NIFTI_MIME
            if is_dataset:
                tags = list(tags)
                f, lat = await asyncio.to_thread(
                    self._prepare_dicom_dataset,
                    file_path,
                    filename,
                    anonymize,
                    anonymize_retain_codes,
                )
                owns_file = True
                if lat == 'L':
                    tags.append("left")
                elif lat == 'R':
                    tags.append("right")
            elif not is_non_dicom_mime and is_dicom(file_path):
                if mimetype == DEFAULT_MIME_TYPE:
                    mimetype = 'application/dicom'
                tags = list(tags)
                can_stream_directly = (not anonymize) and (
                    not is_io_object(file_path) or bool(getattr(file_path, 'seekable', lambda: False)())
                )
                if can_stream_directly:
                    lat = await asyncio.to_thread(self._read_dicom_laterality, file_path)
                    f = _open_io(file_path)
                    owns_file = isinstance(file_path, (str, Path))
                else:
                    f, lat = await asyncio.to_thread(
                        self._prepare_dicom,
                        file_path,
                        filename,
                        anonymize,
                        anonymize_retain_codes,
                    )
                    owns_file = True
                if lat == 'L':
                    tags.append("left")
                elif lat == 'R':
                    tags.append("right")
            else:
                f = _open_io(file_path)
                owns_file = isinstance(file_path, (str, Path))

            # Determine file size for potential large-file upload progress bar
            try:
                file_size = os.fstat(f.fileno()).st_size
            except (AttributeError, OSError):
                try:
                    pos = f.tell()
                    f.seek(0, 2)
                    file_size = f.tell()
                    f.seek(pos)
                except (AttributeError, OSError):
                    file_size = 0

            is_heavy = isinstance(f, io.BytesIO) and file_size >= _HEAVY_UPLOAD_THRESHOLD
            if upload_slot is not None and not is_heavy:
                # only hold a slot for heavy uploads, to avoid blocking other uploads unnecessarily
                upload_slot.release()

            if file_size > _LARGE_FILE_THRESHOLD:
                upload_pbar = tqdm(
                    total=file_size,
                    unit='B',
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=f"Uploading {filename}",
                    leave=False,
                )

            metadata_content = None
            metadata_dict = None
            if metadata_file is not None:
                if isinstance(metadata_file, dict):
                    # Metadata is already a dictionary
                    metadata_dict = metadata_file
                    metadata_content = json.dumps(metadata_dict)
                    _LOGGER.debug("Using provided metadata dictionary")
                else:
                    # Metadata is a file path
                    try:
                        with open(metadata_file, 'r') as metadata_f:
                            metadata_content = metadata_f.read()
                            metadata_dict = json.loads(metadata_content)
                    except Exception as e:
                        _LOGGER.warning(f"Failed to read metadata file {metadata_file}: {e}")

                # Extract modality from metadata if available
                if metadata_dict is not None:
                    metadata_dict_lower = {k.lower(): v for k, v in metadata_dict.items() if isinstance(k, str)}
                    try:
                        if modality is None:
                            if 'modality' in metadata_dict_lower:
                                modality = metadata_dict_lower['modality']
                    except Exception as e:
                        _LOGGER.debug(f"Failed to extract modality from metadata: {e}")

            try:
                start_pos: int | None = f.tell() if f.seekable() else None
            except (AttributeError, OSError):
                start_pos = None

            def _make_form() -> aiohttp.FormData:
                if start_pos is not None:
                    f.seek(start_pos)
                if upload_pbar is not None:
                    upload_pbar.reset(total=file_size)
                form = aiohttp.FormData()
                form.add_field('source', 'api')
                file_payload = _ProgressFileIO(f, upload_pbar) if upload_pbar is not None else f
                form.add_field('resource', file_payload, filename=filename, content_type=mimetype)
                form.add_field('source_filepath', source_filepath)  # full path to the file
                if mimetype is not None:
                    form.add_field('mimetype', mimetype)
                if channel is not None:
                    form.add_field('channel', channel)
                if modality is not None:
                    form.add_field('modality', modality)
                form.add_field('bypass_inbox', 'true' if publish else 'false')
                if tags is not None and len(tags) > 0:
                    # comma separated list of tags
                    form.add_field('tags', ','.join([tag.strip() for tag in tags]))

                # Add JSON metadata if provided
                if metadata_content is not None:
                    try:
                        _LOGGER.debug("Adding metadata to form data")
                        form.add_field('metadata', metadata_content, content_type='application/json')
                    except Exception as e:
                        _LOGGER.warning(f"Failed to add metadata to form: {e}")
                return form

            # Scale total/read timeout proportionally for large files (min 1800 s, ≥2 s/MB)
            _upload_secs = max(1800, file_size // (512 * 1024)) if file_size else 1800
            timeout = aiohttp.ClientTimeout(total=_upload_secs, connect=60, sock_read=_upload_secs)
            request_kwargs: dict[str, Any] = {
                'session': session,
                'timeout': timeout,
                'use_semaphore': use_semaphore,
            }
            if start_pos is not None:
                request_kwargs['data_factory'] = _make_form
            else:
                request_kwargs['data'] = _make_form()
            resp_data = await self._make_request_async_json('POST',
                                                            endpoint=self.endpoint_base,
                                                            **request_kwargs)
            if 'error' in resp_data:
                raise ServerError(resp_data['error'])
            _LOGGER.debug("Response on uploading %s: %s", filename, resp_data)
            return resp_data['id']
        except Exception as e:
            if 'filename' in locals():
                _LOGGER.error(f"Error uploading {filename}: {e}")
            else:
                _LOGGER.error(f"Error uploading {file_path}: {e}")
            _LOGGER.debug("Exception details", exc_info=True)
            raise
        finally:
            if upload_pbar is not None:
                upload_pbar.close()
            try:
                if owns_file and f is not None and f is not input_io:
                    f.close()
            finally:
                if input_io is not None:
                    input_io.close()

    async def _upload_resources_async(self,
                                      files_path: Sequence[str | IO],
                                      mimetype: str | None = None,
                                      anonymize: bool = False,
                                      anonymize_retain_codes: Sequence[tuple] = [],
                                      on_error: Literal['raise', 'skip'] = 'raise',
                                      tags=None,
                                      mung_filename: Sequence[int] | Literal['all'] | None = None,
                                      channel: str | None = None,
                                      modality: str | None = None,
                                      publish: bool = False,
                                      segmentation_files: Sequence[dict] | None = None,
                                      transpose_segmentation: bool = False,
                                      model_name: str | None = None,
                                      metadata_files: Sequence[str | dict | None] | None = None,
                                      progress_bar: tqdm | None = None,
                                      session: aiohttp.ClientSession | None = None,
                                      ) -> list[str]:
        """Upload multiple resources asynchronously.

        Args:
            session: Optional aiohttp session. If None, uses a shared session managed by
                this API instance. Callers should NOT close a session they pass in until
                all async operations complete, as nested calls may reuse it.

        Note:
            Session ownership: When session=None (default), a long-lived shared session
            is automatically used and managed. When explicitly passed, the caller retains
            ownership and must ensure it remains open for the duration of this call.
        """
        if on_error not in ['raise', 'skip']:
            raise ValueError("on_error must be either 'raise' or 'skip'")

        if segmentation_files is None:
            segmentation_files = _infinite_gen(None)

        if metadata_files is None:
            metadata_files = _infinite_gen(None)

        # Use shared session by default for stability across multiple sequential calls.
        # This prevents connection churn and intermittent SSL shutdown timeouts.
        session = session or self._get_aiohttp_session()

        is_plain_seq = isinstance(files_path, (list, tuple))
        failed_count = 0

        async def __upload_single_resource(index: int, item: tuple[dict | None, str | dict | None]):
            nonlocal failed_count
            segfiles, metadata_file = item
            name: str | None = None
            succeeded = False
            try:
                if is_plain_seq:
                    file_path = files_path[index]
                    upload_slot = None
                else:
                    upload_slot = _UploadSlot(self._heavy_upload_slots)
                    await upload_slot.__aenter__()
                    try:
                        file_path = await asyncio.to_thread(_get_file_path, files_path, index)
                    except BaseException:
                        upload_slot.release()
                        raise
                handed_off = False
                try:
                    if isinstance(file_path, pydicom.Dataset):
                        name = getattr(file_path, 'filename', None) or 'dicom.dcm'
                    elif is_io_object(file_path):
                        name = getattr(file_path, 'name', None) or 'file'
                    else:
                        name = str(file_path)
                    name = os.path.basename(name)
                    handed_off = True
                    rid = await self._upload_single_resource_async(
                        file_path=file_path,
                        mimetype=mimetype,
                        anonymize=anonymize,
                        anonymize_retain_codes=anonymize_retain_codes,
                        tags=tags,
                        session=session,
                        mung_filename=mung_filename,
                        channel=channel,
                        modality=modality,
                        publish=publish,
                        metadata_file=metadata_file,
                        upload_slot=upload_slot,
                        use_semaphore=False,
                        close_io_on_finish=not is_plain_seq,
                    )
                finally:
                    if not is_plain_seq and not handed_off and is_io_object(file_path):
                        file_path.close()
                    if upload_slot is not None:
                        upload_slot.release()
                succeeded = True
            except Exception:
                failed_count += 1
                raise
            finally:
                if progress_bar:
                    progress_bar.update(1)
                    postfix: dict[str, object] = {}
                    if name is not None:
                        postfix['file'] = name
                    if failed_count > 0:
                        postfix['failed'] = failed_count
                    if postfix:
                        progress_bar.set_postfix(**postfix)
                elif succeeded and name is not None:
                    _USER_LOGGER.info(f'"{name}" uploaded')

            if segfiles is not None:
                await self._upload_resource_segmentations_async(rid, segfiles, desc=str(file_path),
                                                                transpose_segmentation=transpose_segmentation,
                                                                model_name=model_name,
                                                                session=session)
            return rid

        _LOGGER.debug("Starting uploads...")
        items = [(segfiles, metadata_file)
                 for _, segfiles, metadata_file in zip(range(len(files_path)), segmentation_files, metadata_files)]
        try:
            return await self._run_bounded(
                items,
                __upload_single_resource,
                concurrency=_UPLOAD_BATCH_SIZE,
                on_error=on_error,
            )
        except ValueError:
            msg = "Error preparing upload tasks. Try `assemble_dicoms=False` (or `--no-assemble-dicoms` in the CLI)."
            _LOGGER.error(msg)
            _USER_LOGGER.error(msg)
            raise

    async def _upload_resource_segmentations_async(self,
                                                   resource_id: str,
                                                   segfiles: dict,
                                                   desc: str,
                                                   transpose_segmentation: bool = False,
                                                   model_name: str | None = None,
                                                   worklist_id: str | None = None,
                                                   session: aiohttp.ClientSession | None = None,
                                                   ) -> None:
        fpaths = segfiles['files']
        names = segfiles.get('names', _infinite_gen(None))
        if isinstance(names, (dict, str)):
            names = _infinite_gen(names)
        frame_indices = segfiles.get('frame_index', _infinite_gen(None))
        seg_entries = [
            (f, name, frame_index)
            for f, name, frame_index in zip(fpaths, names, frame_indices)
            if f is not None
        ]
        if not seg_entries:
            return

        async def _upload_one(_idx: int, entry: tuple[Any, Any, Any]) -> None:
            f, name, frame_index = entry
            await self.annotations_api._upload_segmentations_async(
                resource_id,
                file_path=f,
                name=self.annotations_api.standardize_segmentation_names(name),
                frame_index=frame_index,
                transpose_segmentation=transpose_segmentation,
                model_id=model_name,
                worklist_id=worklist_id,
                source='imported',
                session=session,
            )

        await self._run_bounded(seg_entries, _upload_one, concurrency=_UPLOAD_BATCH_SIZE)

    async def _upload_segmentations_of_resources_async(self,
                                                       resource_ids: Sequence[str | Exception],
                                                       segmentation_files: Sequence[dict | None],
                                                       file_names: Sequence[str],
                                                       on_error: Literal['raise', 'skip'],
                                                       worklist_id: str,
                                                       transpose_segmentation: bool = False,
                                                       model_name: str | None = None,
                                                       concurrency: int = _UPLOAD_BATCH_SIZE,
                                                       session: aiohttp.ClientSession | None = None,
                                                       ) -> list[str | Exception]:
        """Upload the segmentations of already uploaded resources, linked to a worklist.

        Failed uploads and resources without segmentation are skipped.
        A failed segmentation upload replaces the resource id in the result, as in the single-phase upload.
        """
        session = session or self._get_aiohttp_session()

        async def __upload(_idx: int, item: tuple[str | Exception, dict | None, str]):
            rid, segfiles, name = item
            if isinstance(rid, Exception) or segfiles is None:
                return rid
            await self._upload_resource_segmentations_async(rid, segfiles, desc=name,
                                                            transpose_segmentation=transpose_segmentation,
                                                            model_name=model_name,
                                                            worklist_id=worklist_id,
                                                            session=session)
            return rid

        items = list(zip(resource_ids, segmentation_files, file_names))
        return await self._run_bounded(
            items,
            __upload,
            concurrency=concurrency,
            on_error=on_error,
        )

    def _find_upload_worklist(self,
                              project: Project,
                              worklist: 'AnnotationWorklist | str | None',
                              ) -> tuple[str | None, str]:
        """Find the worklist of `project` that the uploaded annotations are linked to.

        Returns:
            The worklist id and name. The id is ``None`` when no worklist of the project has that name,
            so it is created after the upload.

        Raises:
            ItemNotFoundError: If `worklist` is an instance or an id not found in the project.
        """
        worklist_api = self.projects_api.annotationworklist_api
        key = worklist.id if isinstance(worklist, AnnotationWorklist) else (worklist or DEFAULT_UPLOAD_WORKLIST_NAME)
        matches = [w for w in worklist_api.get_by_project(project) if key in (w.id, w.name)]
        if len(matches) > 1:
            _USER_LOGGER.warning(f'Project "{project.name}" has {len(matches)} worklists named '
                                 f'"{key}". Using the first one ({matches[0].id}).')
        if matches:
            return matches[0].id, matches[0].name
        if _looks_like_uuid(key):
            raise ItemNotFoundError('AnnotationWorklist', {'id': key, 'project': project.name})
        return None, key

    def _prepare_upload_worklist(self,
                                 project: Project,
                                 worklist_id: str | None,
                                 worklist_name: str,
                                 resource_ids: Sequence[str | Exception],
                                 segmentation_files: Sequence[dict | None] | None,
                                 model_name: str | None,
                                 ai_segmentations: Literal['editable', 'viewable'],
                                 ) -> str:
        """Create the worklist found by `_find_upload_worklist` if needed, and add the uploaded resources to it.

        Returns:
            The worklist id.
        """
        worklist_api = self.projects_api.annotationworklist_api
        succ_ids = [rid for rid in resource_ids if not isinstance(rid, Exception)]
        identifiers = _segment_identifiers(segmentation_files)
        editable = ai_segmentations == 'editable'
        if not identifiers and any(s is not None for s in segmentation_files or []):
            _USER_LOGGER.warning("No segmentation names given: the uploaded segmentations (human or AI) may not be "
                                 "shown to the annotators of the worklist. Use --segmentation_names.")

        if worklist_id is None:
            ai_ids = identifiers if model_name is not None and identifiers else None
            schema = worklist_api.segment_schema(identifiers) if identifiers else {}
            worklist_id = worklist_api.create(
                worklist_name,
                resource_ids=succ_ids,
                project=project,
                annotations=schema.get('annotations'),
                segmentation_data=schema.get('segmentation_data'),
                viewable_ai_segmentations=ai_ids,
                editable_ai_segmentations=ai_ids if editable else None,
                return_entity=False,
            )
            _USER_LOGGER.info(f'Created worklist "{worklist_name}" in project "{project.name}"')
        else:
            worklist_api.update_resources(worklist_id, resource_ids_to_add=succ_ids)
            if identifiers:
                worklist_api.add_segments(worklist_id, identifiers)
            if model_name is not None and identifiers:
                worklist_api.add_ai_segmentations(worklist_id, identifiers, editable=editable)
            _USER_LOGGER.info(f'Using worklist "{worklist_name}" of project "{project.name}"')
        return worklist_id

    def _validate_upload_params(
        self,
        on_error: Literal['raise', 'skip'],
        files_path: str | Path | Sequence[str | Path | IO | pydicom.Dataset],
    ) -> None:
        if on_error not in ['raise', 'skip']:
            raise ValueError("on_error must be either 'raise' or 'skip'")
        if (
            is_io_object(files_path)
            or isinstance(files_path, (io.IOBase, pydicom.Dataset))
            or (isinstance(files_path, (str, Path)) and not os.path.isdir(files_path))
        ):
            raise ValueError(
                "upload_resources() only accepts multiple resources. For single resource upload, use upload_resource() instead.")

    def _resolve_project(self, publish_to: Project | str | None) -> Project | None:
        if publish_to is None:
            return None
        if isinstance(publish_to, Project):
            return publish_to
        proj = None
        if _looks_like_uuid(publish_to):
            try:
                proj = self.projects_api.get_by_id(publish_to)
            except Exception:
                proj = None
        if proj is None:
            proj = self.projects_api.get_by_name(publish_to)
        if proj is None and not _looks_like_uuid(publish_to):
            try:
                proj = self.projects_api.get_by_id(publish_to)
            except Exception:
                pass
        if proj is None:
            raise ItemNotFoundError('Project', {'name_or_id': publish_to})
        return proj

    def _filter_dicom_reports(
        self,
        files_path: Sequence[str | Path | IO | pydicom.Dataset],
        metadata: Sequence[str | dict | None] | None,
    ) -> tuple[list[str | Path | IO | pydicom.Dataset], Sequence[str | dict | None] | None]:
        old_size = len(files_path)
        filtered_files = []
        filtered_metadata = []
        for i, f in enumerate(files_path):
            is_dcm = isinstance(f, pydicom.Dataset) or is_dicom(f)
            if not (is_dcm and is_dicom_report(f)):
                filtered_files.append(f)
                if metadata is not None:
                    filtered_metadata.append(metadata[i])
        if metadata is not None:
            metadata = filtered_metadata
        if old_size != len(filtered_files):
            _LOGGER.info("Discarded %d DICOM report files from upload.", old_size - len(filtered_files))
        return filtered_files, metadata

    def _normalize_metadata(
        self,
        metadata: Sequence[str | dict | None] | str | dict | None,
        files_path: Sequence[str | IO],
    ) -> Sequence[str | dict | None] | None:
        if isinstance(metadata, (str, dict)):
            _LOGGER.debug("Converting metadatas to a list")
            metadata = [metadata]
        if metadata is not None and len(metadata) != len(files_path):
            raise ValueError("The number of metadata files must match the number of resources.")
        return metadata

    def _normalize_segmentation_files(
        self,
        segmentation_files: Sequence[Sequence[str] | dict] | None,
        files_path: Sequence[str | IO],
        assembled: bool,
    ) -> list[dict | None] | None:
        if segmentation_files is None:
            return None
        if assembled:
            raise NotImplementedError("Segmentation files cannot be uploaded when assembling dicoms yet.")
        if isinstance(segmentation_files, dict):
            segmentation_files = [segmentation_files]
        if len(segmentation_files) != len(files_path):
            raise ValueError("The number of segmentation files must match the number of resources.")
        segmentation_files_norm: list[dict | None] = [
            segfiles if (isinstance(segfiles, dict) or segfiles is None)
            else {'files': [segfiles] if isinstance(segfiles, str) else list(segfiles)}
            for segfiles in segmentation_files
        ]
        for segfiles in segmentation_files_norm:
            if segfiles is None:
                continue
            if 'files' not in segfiles:
                raise ValueError("segmentation_files must contain a 'files' key with a list of file paths.")
            if 'names' in segfiles:
                if isinstance(segfiles['names'], (list, tuple)) and len(segfiles['names']) != len(segfiles['files']):
                    raise ValueError(
                        "segmentation_files['names'] must have the same length as segmentation_files['files'].")
        return segmentation_files_norm

    def _run_async_upload(
        self,
        files_path: Sequence[str | IO],
        n_files: int,
        show_progress_bar: bool,
        **async_kwargs,
    ) -> Sequence[str | Exception]:
        loop = self._get_event_loop()
        pbar = None
        try:
            if show_progress_bar:
                pbar = tqdm(total=n_files, desc="Uploading resources", unit="file")
            task = self._upload_resources_async(files_path=files_path, progress_bar=pbar, **async_kwargs)
            return loop.run_until_complete(task)
        finally:
            if pbar:
                pbar.close()

    def _post_upload_add_to_project(
        self,
        resource_ids: Sequence[str | Exception],
        project: Project | str,
        on_error: Literal['raise', 'skip'],
    ) -> None:
        resource_ids_succ = [rid for rid in resource_ids if not isinstance(rid, Exception)]
        if not resource_ids_succ:
            return
        _USER_LOGGER.info('Adding resources to project')
        try:
            self.projects_api.add_resources(resource_ids_succ, project)
        except Exception as e:
            _LOGGER.error(f"Error adding resources to project: {e}")
            proj_name = project.name if isinstance(project, Project) else project
            raise DatamintException(
                f"{len(resource_ids_succ)} resource(s) were uploaded, but adding them to "
                f"project '{proj_name}' failed: {e}"
            ) from e

    def upload_resources(self,
                         files_path: Sequence[str | IO | pydicom.Dataset],
                         mimetype: str | None = None,
                         anonymize: bool = False,
                         anonymize_retain_codes: Sequence[tuple] = [],
                         on_error: Literal['raise', 'skip'] = 'raise',
                         tags: Sequence[str] | None = None,
                         mung_filename: Sequence[int] | Literal['all'] | None = None,
                         channel: str | None = None,
                         publish: bool = False,
                         publish_to: Project | str | None = None,
                         segmentation_files: Sequence[Sequence[str] | dict] | None = None,
                         transpose_segmentation: bool = False,
                         model_name: str | None = None,
                         modality: str | None = None,
                         assemble_dicoms: bool = True,
                         metadata: Sequence[str | dict | None] | None = None,
                         discard_dicom_reports: bool = True,
                         progress_bar: bool = False,
                         worklist: AnnotationWorklist | str | None = None,
                         ai_segmentations: Literal['editable', 'viewable'] = 'editable',
                         ) -> Sequence[str | Exception]:
        """
        Upload multiple resources.

        Note: For uploading a single resource, use `upload_resource()` instead.

        Args:
            files_path: A sequence of paths to resource files, IO objects, or pydicom.Dataset objects.
                Supports mixed types within the sequence.
            mimetype (str): The mimetype of the resources. If None, it will be guessed.
            anonymize (bool): Whether to anonymize the dicoms or not.
            anonymize_retain_codes (Sequence[tuple]): The tags to retain when anonymizing the dicoms.
            on_error (Literal['raise', 'skip']): Whether to raise an exception when an error occurs or to skip the error.
            tags (Optional[Sequence[str]]): The tags to add to the resources.
            mung_filename (Sequence[int] | Literal['all']): The parts of the filepath to keep when renaming the resource file.
                ''all'' keeps all parts.
            channel (Optional[str]): The channel to upload the resources to. An arbitrary name to group the resources.
            publish (bool): Whether to directly publish the resources or not. They will have the 'published' status.
            publish_to (Optional[Project | str]): The project to publish the resources to. Can be a Project object, project name, or project ID.
                They will have the 'published' status and will be added to the project.
                If this is set, `publish` parameter is ignored.
            segmentation_files (Optional[list[Union[list[str], dict]]]): The segmentation files to upload.
                If each element is a dict, it should have two keys: 'files' and 'names'.
                    - files: A list of paths to the segmentation files. Example: ['seg1.nii.gz', 'seg2.nii.gz'].
                    - names: Can be a list (same size of `files`) of labels for the segmentation files. Example: ['Brain', 'Lung']. 
            transpose_segmentation (bool): Whether to transpose the segmentation files or not.
            model_name (Optional[str]): The name of the AI model to associate with uploaded segmentations.
                Must match an existing deployed model name on the server.
            modality (Optional[str]): The modality of the resources.
            assemble_dicoms (bool): Whether to assemble the dicom files or not based on the SeriesInstanceUID and InstanceNumber attributes.
            metadata (Optional[list[str | dict | None]]): JSON metadata to include with each resource.
                Must have the same length as `files_path`.
                Can be file paths (str) or already loaded dictionaries (dict).
            worklist (Optional[AnnotationWorklist | str]): The worklist of `publish_to` to link the segmentations to,
                as an instance, id or name. A name not found in the project creates a new worklist.
                Annotations count toward a project only through one of its worklists, so when `publish_to` and
                `segmentation_files` are given, the worklist named ``'Imported annotations'`` is used
                (created if needed) when this is ``None``. The uploaded resources are added to the worklist.
            ai_segmentations (Literal['editable', 'viewable']): With `model_name`, how annotators see the
                AI segmentations in the worklist: as a starting point they can edit, or read-only.
                AI segmentations alone don't make a file count as annotated. This only affects the worklist:
                the project's file viewer shows AI segmentations either way.

        Raises:
            ValueError: If a single resource is provided instead of multiple resources,
                or `worklist` is given without `publish_to`.
            ItemNotFoundError: If `publish_to` is supplied, and the project does not exists,
                or `worklist` is an id not found in the project.

        Returns:
            list[str | Exception]: A list of resource IDs or errors.
        """

        self._validate_upload_params(on_error, files_path)
        if worklist is not None and publish_to is None:
            raise ValueError("`worklist` requires `publish_to`: a worklist belongs to a project.")

        proj = self._resolve_project(publish_to)
        publish = publish or (proj is not None)

        files_path = ResourcesApi.__process_files_parameter(files_path, serialize_datasets=assemble_dicoms)

        if discard_dicom_reports:
            files_path, metadata = self._filter_dicom_reports(files_path, metadata)

        metadata = self._normalize_metadata(metadata, files_path)

        if assemble_dicoms:
            _LOGGER.debug('Assembling DICOM files if necessary...')
            files_path, assembled, mapping_idx = self._assemble_dicoms(files_path, progress_bar=progress_bar)
        else:
            assembled = False
            mapping_idx = list(range(len(files_path)))

        n_files = len(files_path)
        if n_files <= 1:
            progress_bar = False

        _LOGGER.debug('Normalizing segmentation_files parameter...')
        normalized_seg_files = self._normalize_segmentation_files(segmentation_files, files_path, assembled)
        has_segmentations = normalized_seg_files is not None and any(s is not None for s in normalized_seg_files)
        # Segmentations are linked to the worklist at creation, and the worklist only takes published
        # resources already in the project, so they are uploaded after the resources in that case.
        use_worklist = proj is not None and (has_segmentations or worklist is not None)
        if use_worklist:
            worklist_id, worklist_name = self._find_upload_worklist(proj, worklist)

        _LOGGER.debug('Starting asynchronous upload of resources...')
        resource_ids = self._run_async_upload(
            files_path=files_path,
            n_files=n_files,
            show_progress_bar=progress_bar,
            mimetype=mimetype,
            anonymize=anonymize,
            anonymize_retain_codes=anonymize_retain_codes,
            on_error=on_error,
            tags=tags,
            mung_filename=mung_filename,
            channel=channel,
            publish=publish,
            segmentation_files=None if use_worklist else normalized_seg_files,
            transpose_segmentation=transpose_segmentation,
            model_name=model_name,
            modality=modality,
            metadata_files=metadata,
        )

        # _LOGGER.info("Resources uploaded: %s", resource_ids)

        if proj is not None:
            self._post_upload_add_to_project(resource_ids, proj, on_error)

        has_successful_uploads = any(not isinstance(rid, Exception) for rid in resource_ids)
        if use_worklist and has_successful_uploads:
            worklist_id = self._prepare_upload_worklist(proj, worklist_id, worklist_name, resource_ids,
                                                        normalized_seg_files,
                                                        model_name=model_name,
                                                        ai_segmentations=ai_segmentations)
            if has_segmentations:
                file_names = [getattr(f, 'name', 'file') if is_io_object(f) else f for f in files_path]
                resource_ids = self._get_event_loop().run_until_complete(
                    self._upload_segmentations_of_resources_async(resource_ids, normalized_seg_files,
                                                                  file_names=file_names,
                                                                  on_error=on_error,
                                                                  worklist_id=worklist_id,
                                                                  transpose_segmentation=transpose_segmentation,
                                                                  model_name=model_name))

        if mapping_idx:
            resource_ids = [resource_ids[idx] for idx in mapping_idx]

        return resource_ids

    @staticmethod
    def _normalize_item_segmentation_files(segfiles: dict | Sequence[str] | None) -> dict | None:
        if segfiles is None:
            return None
        if isinstance(segfiles, str):
            raise ValueError("segmentation_files must be a dict or a sequence of file paths, not a bare string.")
        norm = segfiles if isinstance(segfiles, dict) else {'files': list(segfiles)}
        if 'files' not in norm:
            raise ValueError("segmentation_files must contain a 'files' key with a list of file paths.")
        if 'names' in norm:
            if isinstance(norm['names'], (list, tuple)) and len(norm['names']) != len(norm['files']):
                raise ValueError(
                    "segmentation_files['names'] must have the same length as segmentation_files['files']."
                )
        return norm

    async def bulk_upload_async(
        self,
        items: Sequence[ResourceUploadItem] | Iterable[ResourceUploadItem],
        *,
        channel: str | None = None,
        tags: Sequence[str] | None = None,
        anonymize: bool = False,
        anonymize_retain_codes: Sequence[tuple] = (),
        mung_filename: Sequence[int] | Literal['all'] | None = None,
        publish: bool = False,
        publish_to: Project | str | None = None,
        modality: str | None = None,
        mimetype: str | None = None,
        transpose_segmentation: bool = False,
        model_name: str | None = None,
        worklist: AnnotationWorklist | str | None = None,
        ai_segmentations: Literal['editable', 'viewable'] = 'editable',
        on_error: Literal['raise', 'skip'] = 'raise',
        max_concurrency: int | None = None,
        on_item_complete: Callable[[int, str | Exception], None] | None = None,
        progress_bar: bool = False,
        session: aiohttp.ClientSession | None = None,
    ) -> list[str | Exception]:
        """Asynchronously upload heterogeneous resources in a single concurrent run.

        Unlike :meth:`upload_resources`, each :class:`ResourceUploadItem` can carry its
        own ``tags``, ``metadata``, ``channel``, ``modality``, ``mimetype``,
        ``anonymize`` setting, and a lazy ``file`` factory callable. ``items`` may be a
        generator/iterator so large datasets can stream with bounded memory and overlap
        local preparation with remote uploads.

        Args:
            items: Sequence or lazy iterable of :class:`ResourceUploadItem`.
            channel: Default upload channel when an item does not set ``item.channel``.
            tags: Optional shared tags prepended to each item's ``item.tags``.
            anonymize: Default DICOM anonymization flag when ``item.anonymize`` is ``None``.
            anonymize_retain_codes: Default DICOM retain codes when anonymizing.
            mung_filename: Default filename-munging rule when ``item.mung_filename`` is ``None``.
            publish: Default publish flag (forced ``True`` when ``publish_to`` is set).
            publish_to: Optional target :class:`Project`, project name, or project ID.
                Uploaded resources are added to the project in a single batch call.
            modality: Default modality when ``item.modality`` is ``None``.
            mimetype: Default MIME type when ``item.mimetype`` is ``None``.
            transpose_segmentation: Whether to transpose segmentation masks.
            model_name: Optional AI model name associated with uploaded segmentations.
            worklist: Optional worklist of ``publish_to`` for uploaded segmentations.
            ai_segmentations: Annotator visibility mode for AI segmentations in the worklist.
            on_error: ``'raise'`` (default) aborts on first error; ``'skip'`` records the
                exception at that item's index and continues.
            max_concurrency: Maximum concurrent in-flight uploads (defaults to ``20``).
            on_item_complete: Optional callback ``(index, resource_id_or_exc)`` invoked as
                soon as each item finishes uploading (useful for incremental checkpointing).
            progress_bar: Whether to show a tqdm progress bar.
            session: Optional caller-managed :class:`aiohttp.ClientSession`.

        Returns:
            List of uploaded resource IDs (or ``Exception`` instances when ``on_error='skip'``)
            in input order.
        """
        if on_error not in ('raise', 'skip'):
            raise ValueError("on_error must be either 'raise' or 'skip'")
        if isinstance(items, ResourceUploadItem):
            raise ValueError("bulk_upload_async() expects an iterable of ResourceUploadItem.")
        if worklist is not None and publish_to is None:
            raise ValueError("`worklist` requires `publish_to`: a worklist belongs to a project.")
        if max_concurrency is not None and max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1.")
        if isinstance(tags, str):
            raise TypeError("tags must be a sequence of strings, not a bare string.")

        proj = await asyncio.to_thread(self._resolve_project, publish_to) if publish_to is not None else None
        worklist_id: str | None = None
        worklist_name: str | None = None
        if proj is not None and worklist is not None:
            worklist_id, worklist_name = await asyncio.to_thread(self._find_upload_worklist, proj, worklist)

        concurrency = max_concurrency if max_concurrency is not None else _UPLOAD_BATCH_SIZE
        owns_session = False
        if session is None:
            if concurrency <= _CONNECTOR_LIMIT:
                active_session = self._get_aiohttp_session()
            else:
                connector = self._create_aiohttp_connector(force_close=False, limit=concurrency)
                active_session = aiohttp.ClientSession(
                    connector=connector,
                    timeout=aiohttp.ClientTimeout(total=self.config.timeout),
                )
                owns_session = True
        else:
            active_session = session

        total_items = len(items) if isinstance(items, Sequence) else None
        pbar = tqdm(total=total_items, desc="Uploading resources", unit="file") if progress_bar else None
        failed_count = 0
        deferred_segs: dict[int, tuple[dict, str]] = {}

        async def _upload_one(index: int, item: ResourceUploadItem) -> str:
            nonlocal failed_count
            if not isinstance(item, ResourceUploadItem):
                raise TypeError(f"Expected ResourceUploadItem at index {index}, got {type(item).__name__}.")
            if isinstance(item.tags, str):
                raise TypeError("ResourceUploadItem.tags must be a sequence of strings, not a bare string.")

            segfiles_norm = self._normalize_item_segmentation_files(item.segmentation_files)
            name: str | None = None
            succeeded = False
            is_lazy_factory = callable(item.file)
            use_heavy_slot = is_lazy_factory or isinstance(item.file, pydicom.Dataset)
            upload_slot = _UploadSlot(self._heavy_upload_slots) if use_heavy_slot else None

            file_obj: Any = None
            handed_off = False
            try:
                if upload_slot is not None:
                    await upload_slot.__aenter__()
                file_obj = await asyncio.to_thread(item.file) if is_lazy_factory else item.file

                if isinstance(file_obj, pydicom.Dataset):
                    raw_name = getattr(file_obj, 'filename', None) or 'dicom.dcm'
                elif is_io_object(file_obj):
                    raw_name = getattr(file_obj, 'name', None) or 'file'
                else:
                    raw_name = str(file_obj)
                name = os.path.basename(raw_name)

                if tags and item.tags:
                    merged_tags: list[str] | None = list(dict.fromkeys([*tags, *item.tags]))
                elif item.tags is not None:
                    merged_tags = list(item.tags)
                elif tags is not None:
                    merged_tags = list(tags)
                else:
                    merged_tags = None

                handed_off = True
                rid = await self._upload_single_resource_async(
                    file_path=file_obj,
                    mimetype=item.mimetype if item.mimetype is not None else mimetype,
                    anonymize=item.anonymize if item.anonymize is not None else anonymize,
                    anonymize_retain_codes=(
                        item.anonymize_retain_codes
                        if item.anonymize_retain_codes is not None
                        else anonymize_retain_codes
                    ),
                    tags=merged_tags,
                    mung_filename=item.mung_filename if item.mung_filename is not None else mung_filename,
                    channel=item.channel if item.channel is not None else channel,
                    session=active_session,
                    modality=item.modality if item.modality is not None else modality,
                    publish=True if proj is not None else (item.publish if item.publish is not None else publish),
                    metadata_file=item.metadata,
                    upload_slot=upload_slot,
                    use_semaphore=False,
                    close_io_on_finish=is_lazy_factory,
                )
                succeeded = True
            except Exception:
                failed_count += 1
                raise
            finally:
                if is_lazy_factory and not handed_off and file_obj is not None and is_io_object(file_obj):
                    file_obj.close()
                if upload_slot is not None:
                    upload_slot.release()
                if pbar is not None:
                    pbar.update(1)
                    postfix: dict[str, object] = {}
                    if name is not None:
                        postfix['file'] = name
                    if failed_count > 0:
                        postfix['failed'] = failed_count
                    if postfix:
                        pbar.set_postfix(**postfix)
                elif succeeded and name is not None:
                    _USER_LOGGER.info(f'"{name}" uploaded')

            if segfiles_norm is not None:
                if proj is not None:
                    deferred_segs[index] = (segfiles_norm, name or 'file')
                else:
                    await self._upload_resource_segmentations_async(
                        rid,
                        segfiles_norm,
                        desc=name or 'file',
                        transpose_segmentation=transpose_segmentation,
                        model_name=model_name,
                        session=active_session,
                    )
            return rid

        try:
            resource_ids = await self._run_bounded_iter(
                items,
                _upload_one,
                concurrency=concurrency,
                on_error=on_error,
                on_item_complete=on_item_complete,
            )

            if proj is not None:
                await asyncio.to_thread(self._post_upload_add_to_project, resource_ids, proj, on_error)

            has_successful_uploads = any(not isinstance(rid, Exception) for rid in resource_ids)
            if proj is not None and (deferred_segs or worklist is not None) and has_successful_uploads:
                if worklist_name is None:
                    worklist_id, worklist_name = await asyncio.to_thread(self._find_upload_worklist, proj, None)
                seg_list = [deferred_segs[i][0] if i in deferred_segs else None for i in range(len(resource_ids))]
                name_list = [deferred_segs[i][1] if i in deferred_segs else '' for i in range(len(resource_ids))]
                worklist_id = await asyncio.to_thread(
                    self._prepare_upload_worklist,
                    proj,
                    worklist_id,
                    worklist_name,
                    resource_ids,
                    seg_list,
                    model_name=model_name,
                    ai_segmentations=ai_segmentations,
                )
                if deferred_segs:
                    resource_ids = await self._upload_segmentations_of_resources_async(
                        resource_ids,
                        seg_list,
                        file_names=name_list,
                        on_error=on_error,
                        worklist_id=worklist_id,
                        transpose_segmentation=transpose_segmentation,
                        model_name=model_name,
                        concurrency=concurrency,
                        session=active_session,
                    )
            return resource_ids
        finally:
            if pbar is not None:
                pbar.close()
            if owns_session:
                await active_session.close()

    def bulk_upload(
        self,
        items: Sequence[ResourceUploadItem] | Iterable[ResourceUploadItem],
        *,
        channel: str | None = None,
        tags: Sequence[str] | None = None,
        anonymize: bool = False,
        anonymize_retain_codes: Sequence[tuple] = (),
        mung_filename: Sequence[int] | Literal['all'] | None = None,
        publish: bool = False,
        publish_to: Project | str | None = None,
        modality: str | None = None,
        mimetype: str | None = None,
        transpose_segmentation: bool = False,
        model_name: str | None = None,
        worklist: AnnotationWorklist | str | None = None,
        ai_segmentations: Literal['editable', 'viewable'] = 'editable',
        on_error: Literal['raise', 'skip'] = 'raise',
        max_concurrency: int | None = None,
        on_item_complete: Callable[[int, str | Exception], None] | None = None,
        progress_bar: bool = False,
    ) -> list[str | Exception]:
        """Upload heterogeneous resources concurrently in a single batch.

        Synchronous wrapper around :meth:`bulk_upload_async`. Supports per-resource
        ``tags``, ``metadata``, ``channel``, ``modality``, lazy ``file`` factories,
        generator inputs, configurable ``max_concurrency``, and an ``on_item_complete``
        callback for incremental checkpointing.

        Example:
            .. code-block:: python

                from datamint import ResourceUploadItem

                items = [
                    ResourceUploadItem(file='scan_a.dcm', tags=['P001', 'SAG'], metadata={'study': 'A'}),
                    ResourceUploadItem(file='scan_b.dcm', tags=['P001', 'COR'], metadata={'study': 'B'}),
                ]
                resource_ids = api.resources.bulk_upload(
                    items,
                    channel='my-dataset',
                    publish_to='My Project',
                    max_concurrency=16,
                    on_error='skip',
                    on_item_complete=lambda idx, res: print(idx, res),
                )
        """
        loop = self._get_event_loop()
        return loop.run_until_complete(
            self.bulk_upload_async(
                items,
                channel=channel,
                tags=tags,
                anonymize=anonymize,
                anonymize_retain_codes=anonymize_retain_codes,
                mung_filename=mung_filename,
                publish=publish,
                publish_to=publish_to,
                modality=modality,
                mimetype=mimetype,
                transpose_segmentation=transpose_segmentation,
                model_name=model_name,
                worklist=worklist,
                ai_segmentations=ai_segmentations,
                on_error=on_error,
                max_concurrency=max_concurrency,
                on_item_complete=on_item_complete,
                progress_bar=progress_bar,
            )
        )

    def upload_resource(self,
                        file_path: str | IO | pydicom.Dataset,
                        mimetype: str | None = None,
                        anonymize: bool = False,
                        anonymize_retain_codes: Sequence[tuple] = [],
                        tags: Sequence[str] | None = None,
                        mung_filename: Sequence[int] | Literal['all'] | None = None,
                        channel: str | None = None,
                        publish: bool = False,
                        publish_to: Project | str | None = None,
                        segmentation_files: dict | None = None,
                        transpose_segmentation: bool = False,
                        modality: str | None = None,
                        metadata: dict | str | None = None,
                        discard_dicom_reports: bool = True
                        ) -> str:
        """
        Upload a single resource.

        This is a convenience method that wraps upload_resources for single file uploads.
        It provides a cleaner interface when uploading just one file.

        Args:
            file_path: The path to the resource file or IO object.
            mimetype: The mimetype of the resource. If None, it will be guessed.
            anonymize: Whether to anonymize the DICOM or not.
            anonymize_retain_codes: The tags to retain when anonymizing the DICOM.
            tags: The tags to add to the resource.
            mung_filename: The parts of the filepath to keep when renaming the resource file.
                'all' keeps all parts.
            channel: The channel to upload the resource to. An arbitrary name to group the resources.
            publish: Whether to directly publish the resource or not. It will have the 'published' status.
            publish_to: The project name or id to publish the resource to.
                It will have the 'published' status and will be added to the project.
                If this is set, `publish` parameter is ignored.
            segmentation_files: The segmentation files to upload. Should be a dict with:
                - 'files': A list of paths to the segmentation files. Example: ['seg1.nii.gz', 'seg2.nii.gz'].
                - 'names': A dict mapping pixel values to class names. Example: {1: 'Brain', 2: 'Lung'}.
            transpose_segmentation: Whether to transpose the segmentation files or not.
            modality: The modality of the resource.
            metadata: JSON metadata to include with the resource.
                Can be a file path (str) or already loaded dictionary (dict).
            discard_dicom_reports: Whether to discard DICOM reports or not.

        Returns:
            str: The resource ID of the uploaded resource.

        Raises:
            ItemNotFoundError: If `publish_to` is supplied, and the project does not exist.
            ServerError: If the upload fails.

        Example:
            .. code-block:: python

                # Simple upload
                api.resources.upload_resource('path/to/file.dcm')

                # Continue with the uploaded file through a Resource entity
                resource = api.resources.get_list(filename='file.dcm')[0]

                # Upload with metadata and segmentation
                api.resources.upload_resource(
                    'path/to/file.dcm',
                    publish_to='Study Review',
                    tags=['tutorial', 'case1'],
                    channel='study_channel',
                    segmentation_files={
                        'files': ['path/to/segmentation.nii.gz'],
                        'names': {1: 'Brain', 2: 'Lung'}
                    },
                    metadata={'patient_age': 45, 'modality': 'CT'}
                )
        """
        # Convert segmentation_files to the format expected by upload_resources
        segmentation_files_list: list[list[str] | dict] | None = None
        if segmentation_files is not None:
            segmentation_files_list = [segmentation_files]

        # Call upload_resources with single file
        result = self.upload_resources(
            files_path=[file_path],
            mimetype=mimetype,
            anonymize=anonymize,
            anonymize_retain_codes=anonymize_retain_codes,
            tags=tags,
            mung_filename=mung_filename,
            channel=channel,
            publish=publish,
            publish_to=publish_to,
            segmentation_files=segmentation_files_list,
            transpose_segmentation=transpose_segmentation,
            modality=modality,
            metadata=[metadata],
            discard_dicom_reports=discard_dicom_reports,
            assemble_dicoms=False,  # No need to assemble for single file
            progress_bar=False  # Disable progress bar for single uploads
        )

        # upload_resources returns a list, so we extract the first element
        if isinstance(result, Sequence) and len(result) == 1:
            r = result[0]
            if isinstance(r, Exception):
                raise r
            return r
        else:
            # This should not happen with single file uploads, but handle it just in case
            raise ServerError(f"Unexpected return from upload_resources: {type(result)} | {result}")

    async def _async_download_file(self,
                                   resource: str | Resource,
                                   save_path: str | Path,
                                   session: aiohttp.ClientSession | None = None,
                                   progress_bar: tqdm | None = None,
                                   add_extension: bool = False) -> str:
        """
        Asynchronously download a file from the server.

        Args:
            resource: The resource unique id or Resource object.
            save_path: The path to save the file.
            session: The aiohttp session to use for the request.
            progress_bar: Optional progress bar to update after download completion.
            add_extension: Whether to add the appropriate file extension based on content type.

        Returns:
            str: The actual path where the file was saved (important when add_extension=True).
        """
        save_path = str(save_path)  # Ensure save_path is a string for file operations
        resource_id = self._entid(resource)

        # Disable total timeout for large file downloads, keep connect timeout
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=self.config.timeout)

        final_save_path = save_path
        target_path = f"{save_path}.tmp"
        cleanup_target = False

        try:
            async with self._make_request_async('GET',
                                                f'{self.endpoint_base}/{resource_id}/file',
                                                session=session,
                                                headers={'accept': 'application/octet-stream'},
                                                timeout=timeout) as resp:
                with open(target_path, 'wb') as f:
                    cleanup_target = True
                    async for chunk in resp.content.iter_chunked(1024 * 1024):  # 1MB chunks
                        f.write(chunk)

            if add_extension:
                # Determine mimetype from file content (read first 2KB)
                with open(target_path, 'rb') as f:
                    head_content = f.read(2048)

                mimetype, ext = BaseApi._determine_mimetype(content=head_content,
                                                            declared_mimetype=resource.mimetype if isinstance(resource, Resource) else None)

                # Generate final path with extension if needed
                if mimetype is not None and mimetype != DEFAULT_MIME_TYPE:
                    if ext is None:
                        ext = guess_extension(mimetype)
                    if ext is not None and not save_path.endswith(ext):
                        final_save_path = save_path + ext

            # Move file to final location (atomic overwrite on POSIX and Windows)
            os.replace(target_path, final_save_path)
            cleanup_target = False

            if progress_bar:
                progress_bar.update(1)

            return final_save_path

        except ItemNotFoundError as e:
            if cleanup_target:
                try:
                    os.unlink(target_path)
                except OSError:
                    pass
            e.set_params('resource', {'resource_id': resource_id})
            raise
        except BaseException:
            if cleanup_target:
                try:
                    os.unlink(target_path)
                except OSError:
                    pass
            raise

    @staticmethod
    def _index_directory_by_stem(directory: str) -> dict[str, str]:
        """Map filename stems (without a single extension or ``.nii.gz``) to the first matching file."""
        index: dict[str, str] = {}
        if not os.path.isdir(directory):
            return index
        for entry in sorted(os.listdir(directory)):
            if entry.endswith('.tmp'):
                continue
            candidate = os.path.join(directory, entry)
            if not os.path.isfile(candidate):
                continue
            stem, ext = os.path.splitext(entry)
            if not ext:
                continue
            if stem:
                index.setdefault(stem, candidate)
            if entry.lower().endswith('.nii.gz'):
                nifti_stem = entry[:-len('.nii.gz')]
                if nifti_stem:
                    index.setdefault(nifti_stem, candidate)
        return index

    @classmethod
    def _find_existing_download_path(
        cls,
        resource: str | Resource,
        save_path: str,
        add_extension: bool,
        dir_indexes: dict[str, dict[str, str]] | None = None,
    ) -> str | None:
        if os.path.exists(save_path):
            return save_path
        if not add_extension:
            return None

        if isinstance(resource, Resource) and resource.mimetype and resource.mimetype != DEFAULT_MIME_TYPE:
            ext = guess_extension(standardize_mimetype(resource.mimetype))
            if ext is not None and not save_path.endswith(ext):
                candidate = save_path + ext
                if os.path.exists(candidate):
                    return candidate

        parent = os.path.dirname(save_path) or '.'
        basename = os.path.basename(save_path)
        if dir_indexes is not None:
            if parent not in dir_indexes:
                dir_indexes[parent] = cls._index_directory_by_stem(parent)
            dir_index = dir_indexes[parent]
        else:
            dir_index = cls._index_directory_by_stem(parent)
        return dir_index.get(basename)

    def download_multiple_resources(self,
                                    resources: Sequence[str] | Sequence[Resource],
                                    save_path: Sequence[str] | str,
                                    add_extension: bool = False,
                                    overwrite: bool = True
                                    ) -> list[str]:
        """
        Download multiple resources and save them to the specified paths.
        This is faster than downloading them one by one.

        Args:
            resources: A list of resource unique ids.
            save_path : A list of paths to save the files or a directory path, of same length as resources.
                If a directory path is provided, files will be saved in that directory.
            add_extension: Whether to add the appropriate file extension to the save_path based on the content type.

        Returns:
            list[str]: A list of paths where the files were saved. Important if `add_extension=True`.
        """
        if isinstance(resources, str):
            raise ValueError("resources must be a list of resources")

        if isinstance(save_path, (str, Path)):
            save_paths = [os.path.join(os.fspath(save_path), self._entid(r)) for r in resources]
        else:
            save_paths = [os.fspath(p) for p in save_path]

        if len(save_paths) != len(resources):
            raise ValueError("The number of save paths must match the number of resources.")

        dir_indexes: dict[str, dict[str, str]] = {}
        final_save_paths: list[str | None] = [None] * len(resources)
        to_download: list[tuple[int, str | Resource, str]] = []
        for i, (r, path) in enumerate(zip(resources, save_paths)):
            if not overwrite:
                existing = self._find_existing_download_path(
                    r,
                    path,
                    add_extension=add_extension,
                    dir_indexes=dir_indexes,
                )
                if existing is not None:
                    final_save_paths[i] = existing
                    continue
            to_download.append((i, r, path))

        if to_download:
            async def _download_all_async():
                connector = self._create_aiohttp_connector(force_close=False)
                timeout = aiohttp.ClientTimeout(total=None, connect=60, sock_read=600)
                async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
                    tasks = [
                        self._async_download_file(
                            resource=r,
                            save_path=path,
                            session=session,
                            progress_bar=progress_bar,
                            add_extension=add_extension
                        )
                        for _, r, path in to_download
                    ]
                    return await asyncio.gather(*tasks)

            with tqdm(total=len(to_download), desc="Downloading resources", unit="file") as progress_bar:
                loop = asyncio.get_event_loop()
                downloaded_paths = loop.run_until_complete(_download_all_async())

            for (i, _, _), downloaded_path in zip(to_download, downloaded_paths):
                final_save_paths[i] = downloaded_path

        return [p for p in final_save_paths if p is not None]

    @overload
    def download_resource_file(self,
                               resource: str | Resource,
                               save_path: str | None = None,
                               auto_convert: Literal[True] = True,
                               add_extension: Literal[False] = False
                               ) -> ImagingData: ...

    @overload
    def download_resource_file(self,
                               resource: str | Resource,
                               save_path: str | None = None,
                               auto_convert: Literal[True] = True,
                               *,
                               add_extension: Literal[True]
                               ) -> tuple[ImagingData, str]: ...

    @overload
    def download_resource_file(self,
                               resource: str | Resource,
                               save_path: str | None = None,
                               *,
                               auto_convert: Literal[False],
                               add_extension: Literal[False] = False
                               ) -> bytes: ...

    @overload
    def download_resource_file(self,
                               resource: str | Resource,
                               save_path: str | None = None,
                               *,
                               auto_convert: Literal[False],
                               add_extension: Literal[True]
                               ) -> tuple[bytes, str]: ...

    def download_resource_file(self,
                               resource: str | Resource,
                               save_path: str | None = None,
                               auto_convert: bool = True,
                               add_extension: bool = False
                               ) -> ImagingData | tuple[ImagingData, str] | tuple[bytes, str] | bytes:
        """
        Download a resource file.

        Args:
            resource: The resource unique id or Resource instance.
            save_path: The path to save the file.
            auto_convert: Whether to convert the file to a known format or not.
            add_extension: Whether to add the appropriate file extension to the save_path based on the content type.

        Returns:
            The resource content in bytes (if `auto_convert=False`) or the resource object (if `auto_convert=True`).
            if `add_extension=True`, the function will return a tuple of (resource_data, save_path).

        Raises:
            ItemNotFoundError: If the resource does not exists.

        Example:
            .. code-block:: python

                resource = api.resources.get_list(filename='file.dcm')[0]

                resource_bytes = api.resources.download_resource_file(resource, auto_convert=False)
                dicom_obj = api.resources.download_resource_file(resource, auto_convert=True)
                api.resources.download_resource_file(resource, save_path='path/to/dicomfile.dcm')
        """
        if save_path is None and add_extension:
            raise ValueError("If add_extension is True, save_path must be provided.")

        try:
            response = self._make_entity_request('GET',
                                                 resource,
                                                 add_path='file',
                                                 headers={'accept': 'application/octet-stream'})
        except ItemNotFoundError as e:
            e.set_params('resource', {'resource_id': self._entid(resource)})
            raise

        # Get mimetype if needed for auto_convert or add_extension
        mimetype = None
        ext = None
        if auto_convert or add_extension:
            mimetype, ext = BaseApi._determine_mimetype(content=response.content,
                                                        declared_mimetype=resource.mimetype if isinstance(resource, Resource) else None)

        if save_path is not None:
            save_path = os.fspath(save_path)
            if add_extension and mimetype is not None:
                if ext is None:
                    ext = guess_extension(mimetype)
                if ext is not None and not save_path.endswith(ext):
                    save_path += ext
            with open(save_path, 'wb') as f:
                f.write(response.content)

        if auto_convert:
            if mimetype is None:
                _LOGGER.warning("Could not determine mimetype. Returning a bytes array.")
                resource_file = response.content
            else:
                try:
                    resource_file = BaseApi.convert_format(response.content,
                                                           mimetype,
                                                           save_path)
                except ValueError as e:
                    _LOGGER.warning(f"Could not convert file to a known format: {e}")
                    resource_file = response.content
        else:
            resource_file = response.content

        if save_path is not None and add_extension:
            return resource_file, save_path
        return resource_file

    def cache_resources(
        self,
        resources: Sequence[Resource],
        progress_bar: bool = True,
    ) -> None:
        """Cache multiple resources in parallel, skipping already cached ones.

        This method downloads and caches resource file data concurrently,
        significantly improving efficiency when working with large datasets.
        Only resources that are not already cached will be downloaded.

        Args:
            resources: Sequence of Resource instances to cache.
            progress_bar: Whether to show a progress bar. Default is True.

        Example:
            >>> resources = api.resources.get_list(limit=100)
            >>> api.resources.cache_resources(resources)
            Caching resources: 100%|██████████| 85/85 [00:12<00:00,  6.8files/s]
        """
        # Filter out already cached resources
        resources_to_cache = [res for res in resources if not res.is_cached()]

        if not resources_to_cache:
            _LOGGER.info("All resources are already cached.")
            return

        _LOGGER.info("Caching %d of %d resources...", len(resources_to_cache), len(resources))

        if progress_bar:
            pbar = tqdm(total=len(resources_to_cache), desc="Caching resources", unit="file")
        else:
            pbar = None

        try:
            for res in resources_to_cache:
                res._api = self  # Ensure the resource has a reference to the API
                res.fetch_file_data(auto_convert=False, use_cache=True)
                if pbar:
                    pbar.set_postfix(filename=res.filename)
                    pbar.update(1)

        finally:
            if pbar:
                pbar.close()
        _LOGGER.info("Successfully cached %d resources.", len(resources_to_cache))

    def download_resource_frame(self,
                                resource: str | Resource,
                                frame_index: int) -> Image.Image:
        """
        Download a frame of a resource.
        This is faster than downloading the whole resource and then extracting the frame.

        Args:
            resource: The resource unique id or Resource object.
            frame_index: The index of the frame to download.

        Returns:
            Image.Image: The frame as a PIL image.

        Raises:
            ItemNotFoundError: If the resource does not exists.
            ServerError: If the resource is not a video or dicom.
        """
        # check if the resource is an single frame image (png,jpeg,...) first.
        # If so, download the whole resource file and return the image.
        if not isinstance(resource, Resource):
            resource = self.get_by_id(resource)
        if resource.is_image():
            if frame_index != 0:
                raise ValidationError(f"Resource {resource.id} is not a multi-frame resource, "
                                      f"but frame_index is {frame_index}.")
            return self.download_resource_file(resource, auto_convert=True)

        try:
            response = self._make_entity_request('GET',
                                                 resource,
                                                 add_path=f'frames/{frame_index}',
                                                 headers={'accept': 'image/*'})
            if response.status_code == 200:
                return Image.open(io.BytesIO(response.content))
            else:
                raise ServerError(
                    f"Error downloading frame {frame_index} of resource {self._entid(resource)}: {response.text}",
                    status_code=response.status_code)
        except ItemNotFoundError as e:
            e.set_params('resource', {'resource_id': self._entid(resource)})
            raise

    def publish_resources(self,
                          resources: str | Resource | Sequence[str | Resource]) -> None:
        """
        Publish resources, changing their status to 'published'.

        Args:
            resources: The resources to publish. Can be a Resource object (instead of a list)

        Raises:
            ItemNotFoundError: If the resource does not exists or the project does not exists.
        """
        if isinstance(resources, (Resource, str)):
            resources = [resources]

        if len(resources) <= 1:
            for resource in resources:
                try:
                    self._make_entity_request('POST', resource, add_path='publish')
                except ItemNotFoundError as e:
                    e.set_params('resource', {'resource_id': self._entid(resource)})
                    raise
                except ValidationError as e:
                    if 'Resource must be in inbox status to be approved' in str(e):
                        _LOGGER.warning(f"Resource {resource} is not in inbox status. Skipping publishing")
                    else:
                        raise
                except httpx.HTTPError as e:
                    if BaseApi._has_status_code(e, 400) and 'Resource must be in inbox status to be approved' in e.response.text:
                        _LOGGER.warning(f"Resource {resource} is not in inbox status. Skipping publishing")
                    else:
                        raise
            return

        async def _publish_all() -> None:
            session = self._get_aiohttp_session()

            async def _publish_one(_idx: int, resource: str | Resource) -> None:
                try:
                    async with self._make_entity_request_async(
                        'POST',
                        resource,
                        add_path='publish',
                        session=session,
                        use_semaphore=False,
                    ) as resp:
                        await resp.read()
                except ItemNotFoundError as e:
                    e.set_params('resource', {'resource_id': self._entid(resource)})
                    raise
                except ValidationError as e:
                    if 'Resource must be in inbox status to be approved' in str(e):
                        _LOGGER.warning(f"Resource {resource} is not in inbox status. Skipping publishing")
                    else:
                        raise
                except aiohttp.ClientResponseError as e:
                    if BaseApi._has_status_code(e, 400) and 'Resource must be in inbox status to be approved' in str(e):
                        _LOGGER.warning(f"Resource {resource} is not in inbox status. Skipping publishing")
                    else:
                        raise

            await self._run_bounded(list(resources), _publish_one, concurrency=_UPLOAD_BATCH_SIZE)

        self._get_event_loop().run_until_complete(_publish_all())

    def set_tags(self,
                 resource: str | Resource | Sequence[str | Resource],
                 tags: Sequence[str],
                 ):
        """
        Set tags for a resource, IMPORTANT: This replaces all existing tags.
        Args:
            resource: The resource object or a list of resources.
            tags: The tags to set.
        """

        uniq_tags = set(tags)  # remove duplicates

        if isinstance(resource, (str, Resource)) or not isinstance(resource, Sequence):
            resource_id = self._entid(resource)
            response = self._make_entity_request('PUT',
                                                 resource_id,
                                                 add_path='tags',
                                                 json={'tags': list(uniq_tags)})
        else:
            resource_ids = [self._entid(res) for res in resource]
            response = self._make_request('PUT',
                                          f'{self.endpoint_base}/tags',
                                          json={'resource_ids': resource_ids,
                                                'tags': list(uniq_tags)})
        return response

    # def get_projects(self, resource: Resource) -> Sequence[Project]:
    #     """
    #     Get all projects this resource belongs to.

    #     Args:
    #         resource: The Resource instance.

    #     Returns:
    #         List of Project instances
    #     """
    #     resource._ensure_attr('projects')
    #     proj_ids = [p['id'] for p in resource.projects]
    #     return [proj for proj in self.projects_api.get_all() if proj.id in proj_ids]

    def add_tags(self,
                 resource: str | Resource | Sequence[str | Resource],
                 tags: Sequence[str],
                 ):
        """
        Add tags to a resource, IMPORTANT: This appends to existing tags.
        Args:
            resource: The resource unique id or Resource object.
            tags: The tags to add.
        """
        if isinstance(resource, str):
            resource = self.get_by_id(resource)
        elif isinstance(resource, Sequence):
            # Transform every str to Resource first.
            resources = [self.get_by_id(res) if isinstance(res, str) else res for res in resource]

            # group resource having the exact same tags to minimize requests
            tag_map: dict[tuple, list[Resource]] = defaultdict(list)
            for res in resources:
                old_tags = res.tags if res.tags is not None else []
                # key = tuple(sorted(old_tags))
                key = tuple(old_tags)  # keep order, assuming order matters for tags
                tag_map[key].append(res)

            # finally, set tags for each group
            for old_tags_tuple, res_group in tag_map.items():
                old_tags = list(old_tags_tuple)
                self.set_tags(res_group, old_tags + list(tags))
            return

        old_tags = resource.tags if resource.tags is not None else []
        self.set_tags(resource, old_tags + list(tags))

    def bulk_delete(self, entities: Sequence[str | Resource]) -> None:
        """Delete multiple entities. Faster than deleting them one by one.

        Args:
            entities: Sequence of unique identifiers for the entities to delete or the entity instances themselves.

        Raises:
            httpx.HTTPStatusError: If deletion fails or any entity not found
        """
        from math import ceil

        resources_ids = [self._entid(ent) for ent in entities]
        if len(resources_ids) == 0:
            return
        batch_size = 200
        for i in range(ceil(len(resources_ids)/batch_size)):
            batch_ids = resources_ids[i*batch_size:(i+1)*batch_size]
            self._make_request('DELETE',
                               f'{self.endpoint_base}',
                               params={'resource_ids': ','.join(batch_ids)})

    def get_deleted(self, **kwargs) -> Sequence[Resource]:
        """Get deleted resources. Admins and librarians only.

        Deleted resources are in no project, so ``project_name`` never matches them.
        The ``status`` filter still uses the status before deletion ('inbox' or 'published'),
        but the returned resources have ``status='deleted'``: the previous status is
        'published' when ``published_on`` is set, otherwise 'inbox'.

        Args:
            **kwargs: Same filters as :py:meth:`get_list`.
        """
        return self.get_list(deleted='only', **kwargs)

    def restore(self, resource: str | Resource) -> Resource:
        """Restore a deleted resource. Admins and librarians only.

        The resource comes back with its annotations and the status it had before deletion,
        but not its project and worklist membership: add it to a project again.

        Args:
            resource: The resource ID or Resource instance to restore.

        Returns:
            The restored resource.
        """
        response = self._make_entity_request('POST', resource, add_path='restore')
        return self._init_entity_obj(**response.json())

    def bulk_restore(self, resources: Sequence[str | Resource]) -> dict[str, list]:
        """Restore multiple deleted resources in a single request. Admins and librarians only.

        Resources that cannot be restored are skipped; the rest are restored anyway.

        Args:
            resources: Sequence of resource IDs or Resource instances to restore.

        Returns:
            A dict with ``'restored'`` (list of resource IDs) and ``'skipped'``
            (list of ``{'id', 'reason'}``, reason being 'not_found', 'not_deleted' or 'file_missing').
        """
        resource_ids = [self._entid(r) for r in resources]
        if not resource_ids:
            return {'restored': [], 'skipped': []}
        response = self._make_request('POST', f'{self.endpoint_base}/restore',
                                      json={'ids': resource_ids})
        return response.json()

    def bulk_publish(self, resources: Sequence[str | Resource]) -> None:
        """Publish multiple resources in a single request.

        Args:
            resources: Sequence of resource IDs or Resource instances to publish.
        """
        resource_ids = [self._entid(r) for r in resources]
        if not resource_ids:
            return
        self._make_request('POST', f'{self.endpoint_base}/bulk-publish',
                           json={'resource_ids': resource_ids})

    def get_not_annotated(self,
                          limit: int | None = None,
                          **kwargs) -> list[Resource]:
        """Get resources that have no annotations.

        Args:
            limit: Maximum number of resources to return.
            **kwargs: Additional query parameters forwarded to the endpoint.

        Returns:
            List of Resource instances with no annotations.
        """
        params = {k: v for k, v in kwargs.items() if v is not None}
        items_gen = self._make_request_with_pagination('GET',
                                                       f'/{self.endpoint_base}/not-annotated',
                                                       return_field=self.endpoint_base,
                                                       limit=limit,
                                                       params=params or None)
        all_items = []
        for _, items in items_gen:
            all_items.extend(items)
        return [self._init_entity_obj(**item) for item in all_items]

    def list_channels(self,
                      limit: int | None = None,
                      **kwargs) -> list[Channel]:
        """List upload channels.

        A channel is a grouping over resources (set via ``upload_channel``
        at upload time).

        Args:
            limit: Maximum number of channels to return.
            **kwargs: Additional query parameters forwarded to the endpoint
                (e.g. ``project_name``).

        Returns:
            List of Channel instances.
        """
        params = {k: v for k, v in kwargs.items() if v is not None}
        items_gen = self._make_request_with_pagination('GET',
                                                       f'/{self.endpoint_base}/channels',
                                                       return_field='channels',
                                                       limit=limit,
                                                       params=params or None)
        all_items = []
        for _, items in items_gen:
            all_items.extend(items)
        return [Channel(**item) for item in all_items]

    def rank_resources(self,
                       resources: Sequence[Resource],
                       score_fn: Callable[[Resource], float | None],
                       *,
                       descending: bool = True,
                       top_k: int | None = None,
                       ) -> list[tuple[Resource, float]]:
        """Rank resources using a custom scoring function.

        Args:
            resources: The resources to rank.
            score_fn: Called once per resource to produce its score. Return
                ``None`` to exclude a resource (e.g. one your scoring
                function can't handle).
            descending: If ``True`` (default), the highest-scoring resource
                comes first.
            top_k: If given, only the ``top_k`` highest-ranked resources are
                returned. Must be positive.

        Returns:
            ``(resource, score)`` pairs sorted by score, excluding resources
            whose ``score_fn`` returned ``None``.
        """
        if top_k is not None and top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        scored = [(res, score_fn(res)) for res in resources]
        scored = [(res, score) for res, score in scored if score is not None]
        scored.sort(key=lambda pair: pair[1], reverse=descending)

        if top_k is not None:
            scored = scored[:top_k]
        return scored
