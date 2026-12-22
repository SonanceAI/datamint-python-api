import logging
import os
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np

from datamint.mlflow.flavors.model import BaseDatamintModel, ModelSettings
from datamint.mlflow.flavors.task_type import TaskType

_LOGGER = logging.getLogger(__name__)

class NNUNetInferenceModel(BaseDatamintModel):
    """MLflow deploy adapter that runs nnUNet inference on Datamint resources.

    Registered as an MLflow ``pyfunc`` model.  At serve time, ``load_context``
    initialises ``nnUNetPredictor`` from the bundle artifact; ``predict_volume``
    writes each resource to a temp NIfTI directory, calls
    ``predict_from_files``, and converts the output NIfTIs back to
    :class:`~datamint.entities.annotations.VolumeSegmentation` instances.

    The bundle must contain::

        nnunet_bundle/
          plans.json
          dataset.json
          fold_0/
            checkpoint_final.pth

    All three are required by
    ``nnUNetPredictor.initialize_from_trained_model_folder``.
    """

    task_type = TaskType.VOLUME_SEGMENTATION

    def __init__(
        self,
        class_map: dict[int, str],
        configuration: str = '3d_fullres',
        folds: tuple[int, ...] = (0,),
        checkpoint_name: str = 'checkpoint_final.pth',
        settings: ModelSettings | dict | None = None,
    ) -> None:
        if settings is None:
            settings = ModelSettings(need_gpu=True)
        super().__init__(settings=settings)
        self.class_map = class_map
        self.configuration = configuration
        self.folds = folds
        self.checkpoint_name = checkpoint_name
        self._predictor = None

    def load_context(self, context) -> None:
        """Initialise ``nnUNetPredictor`` from the MLflow bundle artifact.

        Called by MLflow at serve time before any ``predict`` call.  Reads
        ``context.artifacts['nnunet_bundle']`` for the bundle directory path
        and calls ``initialize_from_trained_model_folder`` with the stored
        ``folds`` and ``checkpoint_name``.

        NOTE: ``nnUNetPredictor`` is looked up through the module object (not
        via ``from ... import``) so that
        ``patch('nnunetv2.inference.predict_from_raw_data.nnUNetPredictor')``
        works correctly in tests.
        """
        t0 = time.perf_counter()
        artifact_keys = list(context.artifacts.keys()) if context and getattr(context, 'artifacts', None) else []
        model_config = getattr(context, 'model_config', None) if context else None

        super().load_context(context)
        ext_trainer_dir = str(Path(__file__).parent)
        os.environ.setdefault('nnUNet_extTrainer', ext_trainer_dir)
        if str(self.inference_device).startswith('cuda'):
            os.environ.setdefault('nnUNet_def_n_proc', os.environ.get('OMP_NUM_THREADS') or '1')
        _LOGGER.info(
            "[NNUNetInferenceModel.load_context] Device resolved=%r | nnUNet_extTrainer=%r | nnUNet_def_n_proc=%r",
            self.inference_device,
            os.environ.get('nnUNet_extTrainer'),
            os.environ.get('nnUNet_def_n_proc'),
        )

        import nnunetv2.inference.predict_from_raw_data as _pred_mod
        import torch

        cuda_available = torch.cuda.is_available()
        cuda_info = (
            f"count={torch.cuda.device_count()}, name={torch.cuda.get_device_name(0)}"
            if cuda_available
            else "unavailable"
        )

        bundle_path = context.artifacts['nnunet_bundle']
        bundle_dir = Path(bundle_path)
        if bundle_dir.exists():
            bundle_entries = [
                f"{p.relative_to(bundle_dir)} ({p.stat().st_size}B)" if p.is_file() else f"{p.relative_to(bundle_dir)}/"
                for p in sorted(bundle_dir.rglob('*'))
            ]
        else:
            _LOGGER.warning(
                "[NNUNetInferenceModel.load_context] Bundle path=%r does NOT exist on disk!",
                bundle_path,
            )

        device = torch.device(self.inference_device)
        predictor = _pred_mod.nnUNetPredictor(
            device=device,
            verbose=True,
            verbose_preprocessing=True,
            allow_tqdm=False,
        )

        predictor.initialize_from_trained_model_folder(
            model_training_output_dir=bundle_path,
            use_folds=self.folds,
            checkpoint_name=self.checkpoint_name,
        )
        self._predictor = predictor

    def _write_resource_as_nifti(self, resource, out_dir: Path, case_index: int = 1) -> Path:
        """Write one resource as a single-channel nnUNet input NIfTI.

        nnUNet expects files named ``case_{i:03d}_0000.nii.gz`` where the
        ``_0000`` suffix is the channel index (always 0 for single-modality).

        Args:
            resource: Datamint resource to write.
            out_dir: Directory to write the NIfTI into.
            case_index: 1-based sequential case number.

        Returns:
            Path to the written file.
        """
        t0 = time.perf_counter()
        resource_id = getattr(resource, 'id', None)
        filename = getattr(resource, 'filename', None)

        t_fetch = time.perf_counter()
        nifti = resource.fetch_file_data(use_cache=True, auto_convert=True)

        out_path = Path(out_dir) / f'case_{case_index:03d}_0000.nii.gz'
        # convert_format already called get_fdata() to force-load into a float64
        # cache before closing the backing file handle. Using get_fdata() here
        # returns that cache; np.asarray(nifti.dataobj) would bypass it and
        # try to re-read from the closed handle, causing ValueError.
        t_save = time.perf_counter()
        data = nifti.get_fdata()
        nifti = nib.Nifti1Image(data, nifti.affine, nifti.header)
        nib.save(nifti, str(out_path))
        file_size = out_path.stat().st_size if out_path.exists() else -1
        _LOGGER.info(
            "[NNUNetInferenceModel._write_resource_as_nifti] Saved input NIfTI to %s "
            "(%.2f MB) | save_time=%.2fs | total_time=%.2fs",
            out_path,
            file_size / (1024 * 1024) if file_size >= 0 else -1.0,
            time.perf_counter() - t_save,
            time.perf_counter() - t0,
        )
        return out_path

    def _nifti_to_annotation(self, pred_path: Path):
        """Load a prediction NIfTI and build a :class:`VolumeSegmentation`.

        Args:
            pred_path: Path to a ``.nii.gz`` prediction file written by
                ``nnUNetPredictor.predict_from_files``.

        Returns:
            A :class:`VolumeSegmentation` instance with ``class_map`` set to
            ``self.class_map``.
        """
        t0 = time.perf_counter()
        file_size = pred_path.stat().st_size if pred_path.exists() else -1
        from datamint.entities.annotations.volume_segmentation import VolumeSegmentation

        nifti = nib.load(str(pred_path))
        # nib.load is lazy and keeps reading from pred_path, which lives in a temp dir
        # removed right after prediction. Load the voxels now so the annotation owns them.
        voxels = np.asanyarray(nifti.dataobj)
        unique_labels = np.unique(voxels).tolist()
        nonzero_voxels = int(np.count_nonzero(voxels))

        nifti = nib.Nifti1Image(voxels, nifti.affine, nifti.header)
        ann = VolumeSegmentation.from_semantic_segmentation(nifti, self.class_map)
        _LOGGER.info(
            "[NNUNetInferenceModel._nifti_to_annotation] Built %s | class_map=%r | total_time=%.2fs",
            type(ann).__name__,
            self.class_map,
            time.perf_counter() - t0,
        )
        return ann

    def predict_volume(self, model_input, **kwargs):
        """Run nnUNet inference on a list of Datamint resources.

        Writes each resource as a NIfTI to a temporary input directory, calls
        ``nnUNetPredictor.predict_from_files``, then converts each output NIfTI
        to a :class:`VolumeSegmentation`.  The temp directory is always cleaned
        up, even if prediction raises an exception.

        Args:
            model_input: List of Datamint resource objects.

        Returns:
            ``list[list[VolumeSegmentation]]`` — one inner list per resource,
            containing the annotations produced for that resource.
        """

        if self._predictor is None:
            _LOGGER.error(
                "[NNUNetInferenceModel.predict_volume] Predictor is None! "
                "load_context() must be called before predict_volume()."
            )
            raise RuntimeError(
                "Predictor is not initialised. "
                "load_context() must be called before predict_volume()."
            )

        results = []
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / 'input'
            out_dir = Path(tmp) / 'output'
            in_dir.mkdir()
            out_dir.mkdir()
            _LOGGER.info(
                "[NNUNetInferenceModel.predict_volume] Created temp workspace | in_dir=%s | out_dir=%s",
                in_dir,
                out_dir,
            )

            input_file_lists: list[list[str]] = []
            for i, resource in enumerate(model_input, start=1):
                nifti_path = self._write_resource_as_nifti(resource, in_dir, case_index=i)
                input_file_lists.append([str(nifti_path)])

            in_files = sorted(f"{p.name} ({p.stat().st_size}B)" for p in in_dir.iterdir())
            _LOGGER.info(
                "[NNUNetInferenceModel.predict_volume] Starting nnUNet predict_from_files_sequential | "
                "input_files=%r",
                in_files,
            )

            # Pass explicit list[list[str]] rather than str(in_dir): when given a
            # directory string, nnUNetv2's _manage_input_and_output_lists calls
            # create_lists_from_splitted_dataset_folder(), which spawns a 12-worker
            # multiprocessing.Pool via fork and deadlocks in multi-threaded CUDA pods.
            self._predictor.predict_from_files_sequential(
                input_file_lists, str(out_dir),
                save_probabilities=False,
            )

            out_files = sorted(out_dir.glob('*.nii.gz'))
            all_out_entries = sorted(p.name for p in out_dir.iterdir())
            if len(out_files) != len(model_input):
                _LOGGER.warning(
                    "[NNUNetInferenceModel.predict_volume] Output count mismatch: "
                    "expected %d NIfTI file(s), found %d in %s",
                    len(model_input),
                    len(out_files),
                    out_dir,
                )

            for idx, pred_path in enumerate(out_files, start=1):
                ann = self._nifti_to_annotation(pred_path)
                results.append([ann])

        _LOGGER.info(
            "[NNUNetInferenceModel.predict_volume] Completed | results_count=%d",
            len(results),
        )
        return results

    def predict_default(self, model_input, **kwargs):
        """Alias for :meth:`predict_volume`."""
        return self.predict_volume(model_input, **kwargs)
