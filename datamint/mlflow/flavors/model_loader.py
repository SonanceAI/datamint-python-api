"""Helpers for linked MLflow model lifecycle management."""

import logging
import os
from collections.abc import Callable
from typing import Any

import torch
from mlflow.pyfunc import PyFuncModel
from mlflow.pyfunc import load_model as pyfunc_load_model
from mlflow.pytorch import load_model as pytorch_load_model
from mlflow.pytorch import pickle_module as mlflow_pytorch_pickle_module

_LOGGER = logging.getLogger(__name__)

LINKED_MODELS_DIR = "linked_models"
_CACHED_ATTRS = frozenset({"_mlflow_models", "_mlflow_torch_models", "_device"})
_LOADED_MODEL_CACHE_ATTRS = frozenset({"_mlflow_models", "_mlflow_torch_models"})


def _is_cuda_device_available(device: torch.device | str) -> bool:
    if isinstance(device, str):
        try:
            device = torch.device(device)
        except RuntimeError:
            return False
    if device.type != "cuda":
        return True
    if not torch.cuda.is_available():
        return False
    if device.index is not None and device.index >= torch.cuda.device_count():
        return False
    return True


def _reset_stale_cuda_devices(module: torch.nn.Module) -> None:
    """Reset unavailable CUDA device attributes on *module* and its submodules.

    When a module was pickled on a CUDA machine and deserialized on a CPU-only
    host (via ``_register_cpu_load_fallback`` or ``torch.load(..., map_location='cpu')``),
    tensor storages are mapped to CPU, but plain Python ``torch.device('cuda:...')``
    attributes (such as ``torchmetrics.Metric._device`` and Lightning's
    ``_DeviceDtypeModuleMixin._device``) are unpickled untouched.

    Calling ``module.to('cpu')`` subsequently triggers ``torchmetrics.Metric._apply``,
    which runs ``fn(torch.zeros(1, device=self.device))`` and crashes when that
    CUDA device is unavailable.
    """
    cpu = torch.device("cpu")
    for sub in module.modules():
        sub_dict = sub.__dict__
        for attr in ("_device", "device"):
            val = sub_dict.get(attr)
            if isinstance(val, torch.device) and val.type == "cuda" and not _is_cuda_device_available(val):
                sub_dict[attr] = cpu
            elif isinstance(val, str) and val.startswith("cuda") and not _is_cuda_device_available(val):
                sub_dict[attr] = "cpu"


def _safe_module_to(module: torch.nn.Module, device: str) -> None:
    """Move *module* to *device*, resetting stale CUDA device metadata first."""
    _reset_stale_cuda_devices(module)
    module.to(device)


class LinkedModelLoader:
    """Owns URI resolution, lazy model loading, and cache lifecycle.

    Extracted from DatamintModel so prediction routing and model lifecycle are independent.
    Device detection is handled by :class:`~datamint.mlflow.flavors.model.BaseDatamintModel`.
    """

    def __init__(
        self,
        mlflow_models_uri: dict[str, str] | None = None,
        mlflow_torch_models_uri: dict[str, str] | None = None,
        torch_model: torch.nn.Module | None = None,
    ) -> None:
        self.mlflow_models_uri: dict[str, str] = (mlflow_models_uri or {}).copy()
        self.mlflow_torch_models_uri: dict[str, str] = (mlflow_torch_models_uri or {}).copy()
        self._torch_model_instance: torch.nn.Module | None = torch_model

    # --- Loading ----------------------------------------------------------

    def load_all(self, device: str) -> None:
        self._device = device
        self._mlflow_models = self._load_pyfunc_models(device)
        self._mlflow_torch_models = self._load_torch_models(device)
        self._prepare_local_torch_model(device)

    def _prepare_local_torch_model(self, device: str) -> None:
        torch_model = self._torch_model_instance
        if torch_model is None:
            return
        _safe_module_to(torch_model, device)
        torch_model.eval()

    def load_torch_artifact(self, model_path: str, device: str) -> torch.nn.Module:
        loaded_model = torch.load(
            model_path,
            weights_only=False,
            map_location=device,
            pickle_module=mlflow_pytorch_pickle_module,
        )
        if not isinstance(loaded_model, torch.nn.Module):
            raise TypeError(
                f"Expected a torch.nn.Module in '{model_path}', got {type(loaded_model)!r}."
            )
        self.set_torch_model_instance(loaded_model)
        self._prepare_local_torch_model(device)
        return loaded_model

    def _resolve_uri(self, uri: str) -> str:
        if os.path.exists(uri):
            return os.path.abspath(uri)
        if uri.startswith("models:/"):
            local = uri.replace("models:/", f"{LINKED_MODELS_DIR}/", 1)
            if os.path.exists(local):
                _LOGGER.info("Model found locally at '%s'", local)
                return os.path.abspath(local)
        from datamint.exceptions import OfflineInferenceError
        from datamint.mlflow.flavors.offline_guard import (
            find_caller_location,
            is_offline_guard_active,
        )

        if is_offline_guard_active():
            raise OfflineInferenceError(
                violation_type="Unbundled Linked Model",
                attempted=f"load linked model '{uri}'",
                hint=(
                    f"Linked model '{uri}' was not found locally (checked '{uri}' and "
                    f"'{LINKED_MODELS_DIR}/'). Declare linked models in mlflow_models_uri / "
                    "mlflow_torch_models_uri so they are bundled into the container image."
                ),
                caller=find_caller_location(),
            )
        return uri

    def _load_generic(
        self, uris: dict[str, str], loader: Callable, **kwargs: Any
    ) -> dict[str, Any]:
        loaded: dict[str, Any] = {}
        for name, uri in uris.items():
            resolved = self._resolve_uri(uri)
            loaded[name] = loader(resolved, **kwargs)
            _LOGGER.info("Loaded model '%s' from %s", name, resolved)
        return loaded

    def _load_pyfunc_models(self, device: str) -> dict[str, PyFuncModel]:
        return self._load_generic(
            self.mlflow_models_uri,
            pyfunc_load_model,
            model_config={"device": device},
        )

    def _load_torch_models(self, device: str) -> dict[str, Any]:
        models = self._load_generic(
            self.mlflow_torch_models_uri,
            pytorch_load_model,
            device=device,
            map_location=device,
        )
        for m in models.values():
            if hasattr(m, "eval"):
                m.eval()
        return models

    # --- Access (lazy) ----------------------------------------------------

    @property
    def mlflow_models(self) -> dict[str, PyFuncModel]:
        if not hasattr(self, "_mlflow_models"):
            _LOGGER.warning("Loading MLflow models on first access")
            self._mlflow_models = self._load_pyfunc_models(getattr(self, "_device", "cpu"))
        return self._mlflow_models

    @property
    def torch_models(self) -> dict[str, Any]:
        if not hasattr(self, "_mlflow_torch_models"):
            _LOGGER.warning("Loading MLflow PyTorch models on first access")
            self._mlflow_torch_models = self._load_torch_models(getattr(self, "_device", "cpu"))
        ret = self._mlflow_torch_models.copy()
        if self._torch_model_instance is not None:
            ret["default"] = self._torch_model_instance
        return ret

    @property
    def torch_model_instance(self) -> torch.nn.Module | None:
        return self._torch_model_instance

    def set_torch_model_instance(self, value: torch.nn.Module | None) -> None:
        self._torch_model_instance = value

    # --- Linked model URIs ------------------------------------------------

    def get_all_uris(self) -> dict[str, str]:
        return {**self.mlflow_models_uri, **self.mlflow_torch_models_uri}

    def set_mlflow_models_uri(self, value: dict[str, str] | None) -> None:
        self.mlflow_models_uri = (value or {}).copy()
        self.clear_loaded_models_cache()

    def set_mlflow_torch_models_uri(self, value: dict[str, str] | None) -> None:
        self.mlflow_torch_models_uri = (value or {}).copy()
        self.clear_loaded_models_cache()

    # --- Serialization ----------------------------------------------------

    def clear_loaded_models_cache(self) -> None:
        for attr in _LOADED_MODEL_CACHE_ATTRS:
            if hasattr(self, attr):
                delattr(self, attr)

    def clear_cache(self) -> None:
        for attr in _CACHED_ATTRS:
            if hasattr(self, attr):
                delattr(self, attr)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        for attr in _CACHED_ATTRS:
            state.pop(attr, None)
        return state

    def __setstate__(self, state: dict) -> None:
        vars(self).update(state)
