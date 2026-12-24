import contextlib
import functools
import json
import logging
from abc import ABC
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, ClassVar, TypeAlias

import torch
from medimgkit import ViewPlane
from mlflow.environment_variables import MLFLOW_DEFAULT_PREDICTION_DEVICE
from mlflow.pyfunc import PyFuncModel
from mlflow.pyfunc.model import PythonModel, PythonModelContext
from typing_extensions import override

from datamint.entities.annotations import (
    Annotation,
    CategoryAnnotation,
    ImageSegmentation,
)
from datamint.entities.annotations.annotation_spec import AnnotationSpec
from datamint.entities.resource import BaseResource, LocalResource
from datamint.entities.resources.volume_resource import VolumeResource
from datamint.entities.sliced_resource import SlicedVolumeResource
from datamint.entities.sliced_video_resource import SlicedVideoResource
from datamint.exceptions import OfflineInferenceError
from datamint.mlflow.flavors.model_loader import (
    LINKED_MODELS_DIR as DEFAULT_LINKED_MODELS_DIR,
)
from datamint.mlflow.flavors.model_loader import LinkedModelLoader, _safe_module_to
from datamint.mlflow.flavors.offline_guard import (
    find_caller_location,
    is_offline_guard_active,
    is_pod_offline_env,
    log_offline_violation,
    offline_inference_guard,
)
from datamint.mlflow.flavors.prediction_router import DeployedModelPrompts, PredictionRouter, bridge_mode
from datamint.mlflow.flavors.task_type import TaskType

logger = logging.getLogger(__name__)

# Type aliases
PredictionResult: TypeAlias = list[list[Annotation]]
PredictionImageResult: TypeAlias = Sequence[Sequence[ImageSegmentation | CategoryAnnotation]]


def _move_torch_modules_to_device(obj: Any, device: str, _seen: set[int] | None = None) -> None:
    """Recursively move every :class:`torch.nn.Module` reachable from *obj* to *device*.

    Traverses object ``__dict__``s as well as ``list``/``tuple``/``set``/``dict``
    containers so that modules held as attributes — directly or nested inside
    objects such as :class:`~datamint.mlflow.flavors.model_loader.LinkedModelLoader`
    — are all relocated.  Calling :meth:`torch.nn.Module.to` on a module already
    moves all of its parameters, buffers and submodules, so those are not
    traversed further.  The walk is idempotent and cycle-safe.
    """
    if _seen is None:
        _seen = set()
    obj_id = id(obj)
    if obj_id in _seen:
        return
    _seen.add(obj_id)

    if isinstance(obj, torch.nn.Module):
        _safe_module_to(obj, device)
        return

    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        for value in d.values():
            _move_torch_modules_to_device(value, device, _seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for value in obj:
            _move_torch_modules_to_device(value, device, _seen)
    elif isinstance(obj, dict):
        for value in obj.values():
            _move_torch_modules_to_device(value, device, _seen)


@dataclass
class ModelSettings:
    """
    Deployment and inference configuration for DatamintModel.

    These settings are serialized with the model and used by remote MLflow servers
    to properly configure the runtime environment.
    """
    # Hardware requirements
    need_gpu: bool = False
    """Whether GPU is required for inference"""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelSettings":
        """Create config from dictionary, raising error on unknown keys."""
        valid_fields = set(cls.__dataclass_fields__)
        invalid_fields = set(data.keys()) - valid_fields
        if invalid_fields:
            raise ValueError(f"Invalid fields for ModelSettings: {', '.join(sorted(invalid_fields))}")
        return cls(**data)


class BaseDatamintModel(PythonModel, ABC):
    """Core prediction gateway that any MLflow :class:`~mlflow.pyfunc.PythonModel` can build on.

    Owns:

    * :attr:`settings` — hardware / deployment configuration.
    * Device detection (``_detect_device`` / :attr:`inference_device`).
    * Prediction dispatch via :class:`~datamint.mlflow.flavors.prediction_router.PredictionRouter`.
    * Pickle-safe serialization.

    Use :class:`DatamintModel` when you need to load linked models at serve time.

    Subclasses only need to implement :meth:`predict_default` (and optionally
    other ``predict_*`` hooks registered with ``@prediction_mode``).
    """

    task_type: ClassVar[TaskType | None] = None
    """Semantic task category for this model class. Subclasses should override
    at the class body level (e.g. ``task_type = TaskType.IMAGE_SEGMENTATION``)."""

    annotation_specs: ClassVar[list[AnnotationSpec] | None] = None
    """Annotation specs this model produces. Subclasses can override at the class body level.
    When ``None``, specs may be provided via ``log_model``/``save_model`` instead."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        own_load_context = cls.__dict__.get("load_context")
        if own_load_context is not None and not getattr(own_load_context, "_offline_guarded", False):
            @functools.wraps(own_load_context)
            def _guarded_load_context(self: "BaseDatamintModel", context: PythonModelContext) -> None:
                if is_pod_offline_env() or is_offline_guard_active():
                    with offline_inference_guard(phase="load_context"):
                        own_load_context(self, context)
                else:
                    own_load_context(self, context)

            _guarded_load_context._offline_guarded = True  # type: ignore[attr-defined]
            cls.load_context = _guarded_load_context  # type: ignore[method-assign]

    def __init__(
        self,
        settings: ModelSettings | dict[str, Any] | None = None,
    ) -> None:
        self.settings = settings
        self._inference_device: str | None = None

    def _create_router(self) -> PredictionRouter:
        return PredictionRouter(self, BaseDatamintModel)

    @cached_property
    def _router(self) -> PredictionRouter:
        """The PredictionRouter instance responsible for dispatching predict calls."""
        return self._create_router()

    def _invalidate_router(self) -> None:
        vars(self).pop("_router", None)

    @property
    def settings(self) -> ModelSettings:
        if not hasattr(self, "_settings"):
            self._settings = ModelSettings()
        return self._settings

    @settings.setter
    def settings(self, value: ModelSettings | dict[str, Any] | None) -> None:
        if isinstance(value, dict):
            self._settings = ModelSettings.from_dict(value)
        elif isinstance(value, ModelSettings):
            self._settings = value
        elif value is None:
            self._settings = ModelSettings()
        else:
            raise TypeError(
                "settings must be a ModelSettings instance, a dict[str, Any], or None."
            )

    # ------------------------------------------------------------------
    # Device management
    # ------------------------------------------------------------------

    @property
    def inference_device(self) -> str:
        """The device that will be used for inference.

        Returns ``_inference_device`` if already set, then falls back to the
        ``MLFLOW_DEFAULT_PREDICTION_DEVICE`` environment variable, then ``'cpu'``.
        """
        if self._inference_device is not None:
            return self._inference_device
        return self._detect_device(None)

    def _detect_device(self, context: PythonModelContext | None) -> str:
        """Detect and store the inference device from context / env / hardware.

        Sets :attr:`_inference_device` and returns the detected device string.
        Priority: ``context.model_config['device']`` > env var > CUDA > CPU.
        """
        device = None
        if context and context.model_config:
            device = context.model_config.get("device", None)
            logger.info("Model config device: %s", device)
        if device is None:
            env_device = MLFLOW_DEFAULT_PREDICTION_DEVICE.get()
            if env_device:
                device = env_device
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"

        if device and str(device).startswith('cuda') and not torch.cuda.is_available():
            logger.warning(
                "Requested device '%s' but CUDA is not available. Falling back to CPU.", device
            )
            device = 'cpu'

        logger.info("Set inference device: %s", device)
        self._inference_device = device
        return device

    # ------------------------------------------------------------------
    # MLflow lifecycle
    # ------------------------------------------------------------------

    def _move_to_device(self, device: str) -> None:
        """Move all reachable torch modules to *device* in-place."""
        _move_torch_modules_to_device(self, device)

    def to_cpu_for_save(self) -> None:
        """Move all reachable torch modules to CPU before pickling.

        This is a safety net for :func:`datamint.mlflow.flavors.datamint_flavor.save_model` —
        it ensures that any ``torch.nn.Module`` held as an attribute (e.g. inside
        :class:`~datamint.mlflow.flavors.model_loader.LinkedModelLoader`) is relocated to CPU
        so the resulting pickle is device-agnostic and loads on CPU-only containers.

        Safe to call multiple times; idempotent.
        """
        _move_torch_modules_to_device(self, "cpu")

    def load_context(self, context: PythonModelContext) -> None:
        """Detect the inference device and move any attached torch modules to it.

        Override in subclasses to perform additional loading (e.g. linked
        models) — but always call ``super().load_context(context)`` first
        so that :attr:`inference_device` is set before any model loading.
        """
        cm = (
            offline_inference_guard(phase="load_context")
            if (is_pod_offline_env() or is_offline_guard_active())
            else contextlib.nullcontext()
        )
        with cm:
            if context is not None:
                logger.info("Loading model context %s and detecting device...",
                            f'{context.artifacts=} | {context.model_config=}')
            self._detect_device(context)
            self._move_to_device(self.inference_device)

            # Force a fresh discovery against the code that's actually running now
            self._invalidate_router()

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def __getstate__(self) -> dict[str, Any]:
        state = vars(self).copy()
        state.pop("_router", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        vars(self).update(state)

    # ------------------------------------------------------------------
    # Prediction dispatch
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_offline_inputs(model_input: Sequence[Any]) -> None:
        for idx, item in enumerate(model_input):
            if isinstance(item, LocalResource):
                continue
            if isinstance(item, (SlicedVolumeResource, SlicedVideoResource)) and isinstance(
                getattr(item, "_parent", None), LocalResource
            ):
                continue
            raise OfflineInferenceError(
                violation_type="Invalid Offline Input",
                attempted=f"model_input[{idx}] is {type(item).__name__}",
                hint=(
                    "Inference pods only receive LocalResource inputs (or SlicedVolumeResource / "
                    "SlicedVideoResource wrapping a LocalResource). Convert Resource inputs to "
                    "LocalResource before calling predict() in offline mode."
                ),
                caller=find_caller_location(),
            )

    def predict(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        model_input: list[BaseResource],
        params: dict[str, Any] | None = None,
    ) -> PredictionResult:
        """Main prediction entry point.

        Routes to the appropriate handlesr based on ``params['mode']``.
        **Do not override** — implement :meth:`predict_default` (or other
        ``predict_*`` hooks) instead.

        Pass ``params={'log_predictions': True, 'model_name': ...}`` to also upload
        the resulting annotations to the Datamint server, tagged ``source='model_deploy'``.
        This is meant for local inference against a model loaded via
        :func:`datamint.mlflow.flavors.load_model` (testing a registered model outside
        of ``Trainer.fit()``), as opposed to predictions made automatically during
        training, which are tagged ``source='model_pipeline'`` instead.

        If ``params['prompts']`` is a dict, it is converted to a
        :class:`~datamint.mlflow.flavors.prediction_router.DeployedModelPrompts` instance before dispatch,
        so ``predict_*`` handlers receive a typed object rather than a raw dict. 
        """
        logger.info(
            "[%s] Starting prediction on %d resources | device=%s",
            self.__class__.__name__, len(model_input), self.inference_device,
        )
        offline = is_offline_guard_active() or is_pod_offline_env()
        cm = (
            offline_inference_guard(phase="predict", log_violations=False)
            if offline
            else contextlib.nullcontext()
        )
        try:
            with cm:
                params = dict(params or {})
                log_predictions = params.pop('log_predictions', False)
                model_name = params.pop('model_name', None)

                if offline:
                    if log_predictions:
                        raise OfflineInferenceError(
                            violation_type="Datamint API Blocked",
                            attempted="predict(params={'log_predictions': True})",
                            hint=(
                                "Uploading predictions from inside an inference pod is not allowed; "
                                "the platform collects and stores returned annotations automatically."
                            ),
                            caller=find_caller_location(),
                        )
                    self._validate_offline_inputs(model_input)

                raw_prompts = params.pop('prompts', None)
                if raw_prompts is not None:
                    # Sent JSON-encoded
                    if isinstance(raw_prompts, str):
                        raw_prompts = json.loads(raw_prompts)
                    params['prompts'] = (
                        raw_prompts
                        if isinstance(raw_prompts, DeployedModelPrompts)
                        else DeployedModelPrompts.from_dict(raw_prompts)
                    )

                result = self._router.dispatch(model_input, params)
                logger.info(
                    "[%s] Prediction completed | results_count=%d",
                    self.__class__.__name__, len(result),
                )

                if log_predictions:
                    logger.info("[%s] Logging predictions to server", self.__class__.__name__)
                    self._log_predictions(model_input, result, model_name=model_name)

                return result
        except OfflineInferenceError as e:
            log_offline_violation(e, logger=logger)
            raise
        except Exception as e:
            logger.error(
                "[%s] Failed to predict on %d resources: %s",
                self.__class__.__name__, len(model_input), e,
            )
            logger.exception(e)
            raise

    def _log_predictions(
        self,
        resources: list[BaseResource],
        predictions: PredictionResult,
        model_name: str | None,
    ) -> None:
        """Upload predictions as annotations tagged ``source='model_deploy'``. """
        for resource, preds in zip(resources, predictions):
            if not preds:
                continue
            try:
                annotations_api = resource._api._api_instance.annotations
                annotations_api.upload_predictions(resource, preds, model_name=model_name, source='model_deploy')
            except Exception as e:
                logger.warning(
                    "Failed to log predictions for resource %s: %s", getattr(resource, 'id', resource), e
                )

    def get_supported_modes(self) -> list[str]:
        """Return the list of prediction modes supported by this model."""
        return self._router.supported_modes()

    def predict_default(
        self,
        model_input: list[BaseResource],
        **kwargs: Any,
    ) -> PredictionResult:
        """Default prediction on entire resources.

        Override this in your subclass.
        """
        raise NotImplementedError(
            "predict_default() must be implemented in your DatamintModel subclass."
        )

    # ------------------------------------------------------------------
    # Prediction dispatch overrides
    # ------------------------------------------------------------------

    def predict_image(self, model_input: list[BaseResource], **kwargs: Any) -> PredictionImageResult:
        raise NotImplementedError("predict_image is not implemented")

    @bridge_mode
    def predict_slice(
        self,
        model_input: list[BaseResource],
        slice_index: int,
        axis: ViewPlane,
        **kwargs: Any,
    ) -> PredictionImageResult:
        """Process a single volume slice through :meth:`predict_image`."""
        if "image" in self.get_supported_modes():
            image_inputs = []
            for r in model_input:
                if isinstance(r, SlicedVolumeResource):
                    image_inputs.append(r)
                elif isinstance(r, VolumeResource) or (hasattr(r, 'is_volume') and r.is_volume()):
                    image_inputs.append(SlicedVolumeResource(r, slice_index=slice_index, slice_axis=axis))
                else:
                    raise ValueError(f"Unsupported resource type for slice prediction: {type(r)}")
            results = self.predict_image(image_inputs, **kwargs)

            # Stamp the originating frame on each annotation
            for sliced, resource_anns in zip(image_inputs, results):
                if sliced.slice_axis_idx_std != 0:
                    raise NotImplementedError(
                        f"Slicing along {sliced.slice_axis!r} doesn't follow the frame axis of {sliced.filename!r}; "
                        "predictions can't be mapped to frame_index."
                    )
                for ann in resource_anns:
                    ann.scope = 'frame'
                    ann.frame_index = sliced.slice_index
                    
                    #NOTE: This is a bit of a hack to preserve the slice axis in the annotation, however, this field is not uploaded to the server.
                    ann.slice_axis = sliced.slice_axis

            return results
        raise NotImplementedError("predict_slice is not implemented")

    @bridge_mode
    def predict_volume(self, model_input: list[BaseResource], **kwargs: Any) -> PredictionResult:
        """Process each volume by iterating axial slices through :meth:`predict_slice`."""
        if "slice" in self.get_supported_modes():
            axis: ViewPlane = 'axial'
            results = []
            
            logger.info(
                "[%s] Starting volume prediction for %d resource(s)",
                self.__class__.__name__, len(model_input),
            )
            
            for resource_idx, resource in enumerate(model_input):
                # Get resource identifier for logging
                resource_id = getattr(resource, 'id', getattr(resource, 'filename', f'resource_{resource_idx}'))
                logger.info(
                    "[%s] Processing volume %d/%d: %s",
                    self.__class__.__name__, resource_idx + 1, len(model_input), resource_id,
                )
                
                slices = SlicedVolumeResource.slice_over(resource, slice_axis=axis)
                slice_count = len(slices)
                
                logger.info(
                    "[%s] Volume %s has %d slices to process",
                    self.__class__.__name__, resource_id, slice_count,
                )
                
                resource_anns: list = []
                next_progress_threshold = 10  # Start at 10%
                
                for slice_idx, sliced in enumerate(slices):
                    # Calculate and log progress at 10% intervals
                    progress_percent = int((slice_idx + 1) * 100 / slice_count) if slice_count > 0 else 100
                    
                    if progress_percent >= next_progress_threshold:
                        logger.info(
                            "[%s] Volume %s progress: %d%% (%d/%d slices)",
                            self.__class__.__name__, resource_id, progress_percent, slice_idx + 1, slice_count,
                        )
                        next_progress_threshold += 10
                    
                    preds = self.predict_slice([sliced], slice_index=sliced.slice_index, axis=axis, **kwargs)
                    resource_anns.extend(preds[0])
                
                logger.info(
                    "[%s] Completed volume %s: %d annotations generated",
                    self.__class__.__name__, resource_id, len(resource_anns),
                )
                
                results.append(resource_anns)
            
            total_annotations = sum(len(res) for res in results)
            logger.info(
                "[%s] Volume prediction completed: %d resource(s), %d total annotations",
                self.__class__.__name__, len(model_input), total_annotations,
            )
            
            return results
        raise NotImplementedError("predict_volume is not implemented")

    @bridge_mode
    def predict_frame(self, model_input: list[BaseResource], frame_index: int, **kwargs: Any) -> PredictionImageResult:
        """Process a single video frame through :meth:`predict_image`."""
        if "image" in self.get_supported_modes():
            frame_inputs = [
                r if isinstance(r, SlicedVideoResource) else SlicedVideoResource(r, frame_index=frame_index)
                for r in model_input
            ]
            results = self.predict_image(frame_inputs, **kwargs)

            # Stamp the originating frame on each annotation
            for frame, resource_anns in zip(frame_inputs, results):
                for ann in resource_anns:
                    ann.scope = 'frame'
                    ann.frame_index = frame.frame_index
            return results
        raise NotImplementedError("predict_frame is not implemented")

    @bridge_mode
    def predict_all_frames(self, model_input: list[BaseResource], **kwargs: Any) -> PredictionResult:
        """Process all video frames independently through :meth:`predict_image`."""
        if "image" in self.get_supported_modes():
            results = []
            for resource in model_input:
                frames = SlicedVideoResource.slice_over(resource)
                resource_anns: list = []
                for frame in frames:
                    preds = self.predict_frame([frame], frame_index=frame.frame_index, **kwargs)
                    resource_anns.extend(preds[0])
                results.append(resource_anns)
            return results
        raise NotImplementedError("predict_all_frames is not implemented")


class DatamintModel(BaseDatamintModel):
    """Abstract adapter for wrapping ML models to produce Datamint annotations.

    Extends :class:`BaseDatamintModel` with support for loading external
    ("linked") MLflow models at serve time via :class:`LinkedModelLoader`.
    Subclasses only need to override ``predict_default`` (and optionally
    other ``predict_*`` hooks).

    Quick Start::

        class MyModel(DatamintModel):
            def __init__(self):
                super().__init__(
                    mlflow_models_uri={'model': 'models:/MyModel/latest'},
                    settings=ModelSettings(need_gpu=True),
                )

            def predict_default(self, model_input, **kwargs):
                device = self.inference_device
                model = self.get_mlflow_models()['model'].get_raw_model().to(device)
                return predictions

    You can also pass pre-instantiated ``torch.nn.Module`` objects directly::

        class MyModel(DatamintModel):
            def __init__(self):
                net = MyTorchNet()
                super().__init__(torch_model=net)

            def predict_default(self, model_input, **kwargs):
                net = self.get_mlflow_torch_models()['net']
                return net(preprocess(model_input))
    """

    LINKED_MODELS_DIR: ClassVar[str] = DEFAULT_LINKED_MODELS_DIR
    _PYTORCH_ARTIFACT_NAME = "pytorch_model"

    def __init__(
        self,
        settings: ModelSettings | dict[str, Any] | None = None,
        mlflow_torch_models_uri: dict[str, str] | None = None,
        mlflow_models_uri: dict[str, str] | None = None,
        torch_model: torch.nn.Module | None = None,
    ) -> None:
        super().__init__(settings=settings)
        self._loader = LinkedModelLoader(
            mlflow_models_uri=mlflow_models_uri,
            mlflow_torch_models_uri=mlflow_torch_models_uri,
            torch_model=torch_model,
        )

    @override
    def _create_router(self) -> PredictionRouter:
        router = super()._create_router()
        torch_model = self._loader.torch_model_instance
        if torch_model is not None:
            router.update_registry(torch_model, BaseDatamintModel)
        return router

    # ------------------------------------------------------------------
    # Lifecycle — overrides base to also load linked models
    # ------------------------------------------------------------------

    @override
    def load_context(self, context: PythonModelContext) -> None:
        """Detect device and load all linked MLflow models."""
        super().load_context(context)  # sets inference_device
        self._loader.load_all(self.inference_device)

        if context.artifacts and self._PYTORCH_ARTIFACT_NAME in context.artifacts:
            model_path = context.artifacts[self._PYTORCH_ARTIFACT_NAME]
            self._loader.load_torch_artifact(model_path, self.inference_device)
        self._invalidate_router()

    # ------------------------------------------------------------------
    # Linked-model access
    # ------------------------------------------------------------------

    def get_mlflow_models(self) -> dict[str, PyFuncModel]:
        """Access loaded MLflow pyfunc models."""
        return self._loader.mlflow_models

    def get_mlflow_torch_models(self) -> dict[str, Any]:
        """Access loaded MLflow PyTorch models."""
        return self._loader.torch_models

    def get_pytorch_model(self) -> torch.nn.Module | None:
        torch_model = self._loader.torch_model_instance
        if torch_model is not None:
            return torch_model
        torch_models = self.get_mlflow_torch_models()
        if len(torch_models) == 1:
            return next(iter(torch_models.values()))
        return torch_models.get("default", None)

    # ------------------------------------------------------------------
    # Backward-compat aliases
    # ------------------------------------------------------------------

    @property
    def mlflow_models_uri(self) -> dict[str, str]:
        return self._loader.mlflow_models_uri

    @mlflow_models_uri.setter
    def mlflow_models_uri(self, value: dict[str, str]) -> None:
        self._loader.set_mlflow_models_uri(value)

    @property
    def mlflow_torch_models_uri(self) -> dict[str, str]:
        return self._loader.mlflow_torch_models_uri

    @mlflow_torch_models_uri.setter
    def mlflow_torch_models_uri(self, value: dict[str, str]) -> None:
        self._loader.set_mlflow_torch_models_uri(value)

    def _get_linked_models_uri(self) -> dict[str, str]:
        return self._loader.get_all_uris()

    def _clear_linked_models_cache(self) -> None:
        self._loader.clear_cache()

    def _set_ptmodel(self, value: torch.nn.Module | None) -> None:
        self._loader.set_torch_model_instance(value)
        self._invalidate_router()

    def _clear_ptmodel(self) -> None:
        self._set_ptmodel(None)

    # ------------------------------------------------------------------
    # Serialization — also clears loader cache on restore
    # ------------------------------------------------------------------

    @override
    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self._loader.clear_cache()


class _DatamintModelWrapper(BaseDatamintModel):
    def __init__(self, another_model: Any) -> None:
        super().__init__(settings=another_model.settings)
        self.another_model = another_model

    @property
    def task_type(self) -> TaskType | None:  # type: ignore[override]
        return getattr(self.another_model, 'task_type', None)

    @property
    def annotation_specs(self) -> list[AnnotationSpec] | None:  # type: ignore[override]
        return getattr(self.another_model, 'annotation_specs', None)

    @override
    def _create_router(self) -> PredictionRouter:
        return PredictionRouter(self.another_model, BaseDatamintModel)

    @override
    def load_context(self, context: PythonModelContext) -> None:
        self.another_model.load_context(context)

    @override
    def predict(self, model_input: list[BaseResource], params: dict[str, Any] | None = None) -> PredictionResult:
        return self.another_model.predict(model_input, params)

    @override
    def get_supported_modes(self) -> list[str]:
        return self.another_model.get_supported_modes()

    @override
    def predict_default(self, model_input: list[BaseResource], **kwargs: Any) -> PredictionResult:
        return self.another_model.predict_default(model_input, **kwargs)


# MLflow's runtime signature inference inspects `predict.__annotations__['return']`
# and logs an info message because `Annotation.frame_ranges` uses `tuple[int, int]`,
# falling back to `AnyType`. Removing the runtime return annotation lets MLflow
# default the output schema to `AnyType` silently while preserving static typing
# (`-> PredictionResult`) for type checkers and IDEs.
BaseDatamintModel.predict.__annotations__.pop("return", None)
_DatamintModelWrapper.predict.__annotations__.pop("return", None)
