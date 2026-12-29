from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import httpx
from tqdm.auto import tqdm

from datamint.entities.datasetinfo import DatasetInfo

from ..entity_base_api import ApiConfig, DeletableEntityApi

if TYPE_CHECKING:
    from datamint.entities import Project
    from datamint.entities.resource import Resource


class DatasetsInfoApi(DeletableEntityApi[DatasetInfo]):
    def __init__(self,
                 config: ApiConfig,
                 client: httpx.Client | None = None) -> None:
        """Initialize the datasets API handler.

        Args:
            config: API configuration containing base URL, API key, etc.
            client: Optional HTTP client instance. If None, a new one will be created.
        """
        super().__init__(config, DatasetInfo, 'datasets', client)

    def get_resources(self,
                      dataset: str | DatasetInfo,
                      version: str | None = None) -> list[dict]:
        """Get all resources belonging to a dataset.

        Args:
            dataset: The dataset ID or DatasetInfo instance.
            version: Optional dataset version string.

        Returns:
            List of resource data dicts.
        """
        dataset_id = self._entid(dataset)
        params: dict = {}
        if version is not None:
            params['version'] = version
        response = self._make_entity_request('GET', dataset_id, add_path='resources', params=params or None)
        return response.json()

    def update_resources(self,
                         dataset: str | DatasetInfo,
                         resource_ids_to_add: list[str] | None = None,
                         resource_ids_to_delete: list[str] | None = None,
                         project: 'str | Project | None' = None,
                         *,
                         resources_to_add: 'Sequence[str | Resource] | None' = None,
                         resources_to_delete: 'Sequence[str | Resource] | None' = None) -> None:
        """Add or remove resources from a dataset.

        Args:
            dataset: The dataset ID or DatasetInfo instance.
            resource_ids_to_add: Legacy alias for ``resources_to_add`` (list of resource ID strings).
            resource_ids_to_delete: Legacy alias for ``resources_to_delete`` (list of resource ID strings).
            project: Optional project ID or Project instance context.
            resources_to_add: Optional sequence of resource IDs or ``Resource`` instances to add.
            resources_to_delete: Optional sequence of resource IDs or ``Resource`` instances to remove.
        """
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
        payload: dict = {'all_files_selected': False}
        if resolved_to_add is not None:
            payload['resource_ids_to_add'] = resolved_to_add
        if resolved_to_delete is not None:
            payload['resource_ids_to_delete'] = resolved_to_delete
        if project is not None:
            payload['project_id'] = self._entid(project)
        dataset_id = self._entid(dataset)
        self._make_entity_request('POST', dataset_id, add_path='resources', json=payload)

    def download(self,
                 dataset: str | DatasetInfo,
                 output_path: str | Path,
                 format: Literal['jpg', 'png', 'tiff', 'dicom', 'npy', 'nifti'] = 'dicom',
                 progress_bar: bool = True) -> None:
        """Download all dataset resources in a given format.

        The server first issues a time-limited download token (``GET
        /datasets/{id}/download/{format}``), then the actual binary archive is
        streamed via that token (``GET /datasets/download/{token}``).

        Args:
            dataset: The dataset ID or DatasetInfo instance.
            output_path: Local path where the downloaded archive will be saved.
            format: Output format for the resources.
            progress_bar: Whether to display a download progress bar.
        """
        dataset_id = self._entid(dataset)
        token_resp = self._make_entity_request('GET', dataset_id, add_path=f'download/{format}')
        token = token_resp.json()
        output_path = Path(output_path)
        with self._stream_request('GET', f'/datasets/download/{token}') as resp:
            total_size = int(resp.headers.get('content-length', 0)) or None
            with tqdm(total=total_size, unit='B', unit_scale=True, disable=not progress_bar) as pbar:
                with open(output_path, 'wb') as f:
                    for chunk in resp.iter_bytes(8192):
                        pbar.update(len(chunk))
                        f.write(chunk)
