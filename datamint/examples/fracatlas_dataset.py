import csv

import requests

from datamint import Api, configs
from datamint.entities import Project
from datamint.entities.annotations import CategoryAnnotation

from . import _common, _download

_FIGSHARE_ARTICLE_URL = 'https://api.figshare.com/v2/articles/22363012'
_DATASET_NAME = 'FracAtlas Classification Example'
_DESCRIPTION = ('Fracture classification example dataset (FracAtlas), '
               'auto-populated by datamint.examples.fracatlas_dataset.')
_LABEL_IDENTIFIER = 'has_fracture'


def _get_download_url() -> str:
    resp = requests.get(_FIGSHARE_ARTICLE_URL)
    resp.raise_for_status()
    return resp.json()['files'][0]['download_url']


def create(project_name: str = _DATASET_NAME, api: Api | None = None) -> Project:
    """Download the FracAtlas fracture-classification dataset and upload it as a Datamint project.

    Source: https://doi.org/10.6084/m9.figshare.22363012.
    """
    api = api or Api()

    existing = _common.get_existing_project(project_name, _DATASET_NAME, api)
    if existing is not None:
        return existing

    if _download.is_cached('fracatlas'):
        data_dir = _download.cache_dir('fracatlas')
    else:
        print('This download may take a few minutes.')
        download_url = _get_download_url()
        data_dir = _download.download_and_extract(download_url, 'fracatlas')

    fractured_dir = next(data_dir.rglob('Fractured'), None)
    non_fractured_dir = next(data_dir.rglob('Non_fractured'), None)
    csv_path = next(data_dir.rglob('dataset.csv'), None)
    if fractured_dir is None or non_fractured_dir is None or csv_path is None:
        raise FileNotFoundError(f'No FracAtlas images found in {data_dir}. '
                                f'Delete {data_dir} to download the dataset again.')

    # dataset.csv is the source of the labels
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    fractured_paths = sorted(fractured_dir / r['image_id'] for r in rows if r['fractured'] == '1')
    non_fractured_paths = sorted(non_fractured_dir / r['image_id'] for r in rows if r['fractured'] == '0')

    proj = api.projects.create(name=project_name, description=_DESCRIPTION, exists_ok=True)

    non_fractured_ids = api.resources.upload_resources(
        [str(p) for p in non_fractured_paths],
        tags=['fracatlas', 'non-fractured'],
        publish_to=proj,
        assemble_dicoms=False,
        discard_dicom_reports=False,
        progress_bar=True,
    )
    fractured_ids = api.resources.upload_resources(
        [str(p) for p in fractured_paths],
        tags=['fracatlas', 'fractured'],
        publish_to=proj,
        assemble_dicoms=False,
        discard_dicom_reports=False,
        progress_bar=True,
    )
    # Annotations count toward a project only through one of its worklists,
    # and annotators only see the categories listed in its annotations.
    worklist_id = api.annotationworklists.create(configs.DEFAULT_UPLOAD_WORKLIST_NAME,
                                                 resource_ids=list(non_fractured_ids) + list(fractured_ids),
                                                 project=proj,
                                                 annotations=[{'type': 'category', 'identifier': _LABEL_IDENTIFIER,
                                                               'scope': 'image', 'required': False,
                                                               'values': ['no', 'yes']}],
                                                 return_entity=False)

    annotations_to_create = [
        (
            resource_id,
            CategoryAnnotation(
                name=_LABEL_IDENTIFIER,
                value=label_value,
                worklist_id=worklist_id,
                source='imported',
            ),
        )
        for resource_ids, label_value in ((non_fractured_ids, 'no'), (fractured_ids, 'yes'))
        for resource_id in resource_ids
    ]
    api.annotations.bulk_create(annotations_to_create, progress_bar=True)

    n_files = len(non_fractured_ids) + len(fractured_ids)
    _common.print_summary(_DATASET_NAME, n_files, n_files, data_dir, proj)
    return proj
