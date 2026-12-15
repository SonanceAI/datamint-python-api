import gzip
import shutil

from datamint import Api
from datamint.entities import Project

from . import _common, _download

_SYNAPSE_KAGGLE_HANDLE = 'shinjinidey/synapse-dataset'
_DATASET_NAME = 'Synapse Segmentation Example'
_DESCRIPTION = ('Synapse Multi-Organ CT 3D segmentation example dataset (BTCV abdomen, 30 volumes), '
               'auto-populated by datamint.examples.synapse_dataset.')

_SYNAPSE_CLASSES = {
    1: 'spleen',
    2: 'right_kidney',
    3: 'left_kidney',
    4: 'gallbladder',
    5: 'esophagus',
    6: 'liver',
    7: 'stomach',
    8: 'aorta',
    9: 'inferior_vena_cava',
    10: 'portal_and_splenic_vein',
    11: 'pancreas',
    12: 'right_adrenal_gland',
    13: 'left_adrenal_gland',
}


def _gzip_volumes(data_dir):
    """Compress the raw ``.nii`` files to ``.nii.gz`` to cut the upload size (labels shrink the most)."""
    nii_dir = data_dir / 'nifti'
    (nii_dir / 'images').mkdir(parents=True, exist_ok=True)
    (nii_dir / 'labels').mkdir(parents=True, exist_ok=True)

    image_paths = []
    label_paths = []

    for img_path in sorted((data_dir / 'img').glob('img*.nii')):
        case_id = img_path.stem.removeprefix('img')  # 'img0001.nii' -> '0001'
        lbl_path = data_dir / 'label' / f'label{case_id}.nii'
        if not lbl_path.exists():
            continue

        out_img = nii_dir / 'images' / f'case{case_id}.nii.gz'
        out_lbl = nii_dir / 'labels' / f'case{case_id}_label.nii.gz'
        for src, dst in ((img_path, out_img), (lbl_path, out_lbl)):
            if not dst.exists():
                with open(src, 'rb') as f_in, gzip.open(dst, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)

        image_paths.append(out_img)
        label_paths.append(out_lbl)

    return image_paths, label_paths


def create(project_name: str = _DATASET_NAME, api: Api | None = None) -> Project:
    """Download the Synapse Multi-Organ CT dataset and upload it as a Datamint project.

    30 abdominal CT volumes with 13 organs segmented, from the MICCAI 2015 Multi-Atlas
    Labeling Beyond the Cranial Vault (BTCV) challenge. 

    Source: https://www.kaggle.com/datasets/shinjinidey/synapse-dataset.
    """
    api = api or Api()

    existing = _common.get_existing_project(project_name, _DATASET_NAME, api)
    if existing is not None:
        return existing

    data_dir = _download.download_kaggle(_SYNAPSE_KAGGLE_HANDLE, 'synapse_btcv')
    image_paths, label_paths = _gzip_volumes(data_dir)
    if not image_paths:
        raise FileNotFoundError(f'No Synapse volumes found in {data_dir}. '
                                f'Delete {data_dir} to download the dataset again.')

    proj = api.projects.create(name=project_name, description=_DESCRIPTION, exists_ok=True)

    # Uploading the labels with the resources links them to the project's worklist.
    api.resources.upload_resources(
        [str(p) for p in image_paths],
        tags=['synapse', 'ct', 'abdomen'],
        publish_to=proj,
        segmentation_files=[{'files': [str(p)], 'names': _SYNAPSE_CLASSES} for p in label_paths],
        progress_bar=True,
    )

    _common.print_summary(_DATASET_NAME, len(image_paths), len(label_paths), data_dir, proj)
    return proj
