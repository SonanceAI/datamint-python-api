import logging
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlflow
import torch
from mlflow import pyfunc
from mlflow.models import Model, ModelInputExample, ModelSignature
from mlflow.models.model import MLMODEL_FILE_NAME
from mlflow.pytorch import pickle_module as mlflow_pytorch_pickle_module
from mlflow.types.utils import _infer_param_schema
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import datamint
import datamint.mlflow.flavors
from datamint.entities.annotations.annotation_spec import AnnotationSpec

from .model import (
    BaseDatamintModel,
    DatamintModel,
    _DatamintModelWrapper,
)
from .model_loader import _safe_module_to
from .task_type import TaskType

# ---------------------------------------------------------------------------
# Load-side CPU fallback for models pickled with CUDA tensors.
#
# When a model was trained on a GPU machine and saved via cloudpickle, the
# embedded tensor storages carry ``cuda:<device>`` locations.  On a CPU-only
# host, torch's unpickler raises ``RuntimeError: Attempting to deserialize
# object on a CUDA device but torch.cuda.is_available() is False`` *before*
# :meth:`BaseDatamintModel.load_context` ever runs.
#
# We register a deserializer via the public ``torch.serialization.register_package``
# API (priority 15, ahead of torch's built-in cuda handler at priority 20).
# torch always materializes storages on CPU first and only moves them to their
# tagged device afterwards, so returning the storage unchanged for CUDA-tagged
# entries simply skips that move. This makes every previously-saved model
# loadable on CPU hosts without requiring a re-save.
# ---------------------------------------------------------------------------


def _register_cpu_load_fallback() -> None:
    import torch.serialization as _torch_serialization

    def _tagger(storage):  # never tag at save time; keep torch's default behavior
        return None

    def _deserialize(storage, location: str):
        if not torch.cuda.is_available() and isinstance(location, str) and location.startswith("cuda"):
            logger.warning(
                "Model storage tagged '%s' kept on CPU because CUDA is unavailable.", location
            )
            return storage  # already on CPU; skip the .to(cuda) step
        return None  # defer to torch's built-in handlers

    _torch_serialization.register_package(15, _tagger, _deserialize)


if not torch.cuda.is_available():
    _register_cpu_load_fallback()


logger = logging.getLogger(__name__)

FLAVOR_NAME = 'datamint'


def _default_datamint_params(extra_params: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        'mode': 'default',
        'model_name': 'undefined_model_name',
        'log_predictions': False,
        **(extra_params or {}),
    }


def _attach_default_params_to_signature(
    mlflow_model: Model,
    path: str | Path,
    extra_params: dict[str, Any] | None = None,
) -> None:
    """Attach default Datamint params to the saved model's signature when absent.

    MLflow infers ``inputs`` and ``outputs`` from ``predict`` type hints and
    warns (and overrides) if a caller-provided ``signature`` differs from the
    inferred one. Setting ``params`` after ``mlflow.pyfunc.save_model`` keeps
    both the in-memory ``mlflow_model`` and the persisted ``MLmodel`` file in
    sync without synthesizing a fake ``input_example``.
    """
    if mlflow_model.signature is not None and mlflow_model.signature.params is None:
        mlflow_model.signature.params = _infer_param_schema(_default_datamint_params(extra_params))
        mlflow_model.save(str(Path(path) / MLMODEL_FILE_NAME))


def _process_input_example(
    input_example: ModelInputExample | None,
    extra_params: dict[str, Any] | None = None,
) -> tuple[ModelInputExample, dict[str, Any]] | None:
    if input_example is None:
        return None
    datamint_params = _default_datamint_params(extra_params)
    if not isinstance(input_example, tuple):
        return (input_example, datamint_params)
    data_example, params_example = input_example
    merged_params = {**(params_example or {}), **datamint_params}
    return (data_example, merged_params)


# Path where MLflow copies the model in the deploy container
_DEPLOY_MODEL_PATH = '/opt/ml/model'


def _datamint_requirement(bundle_wheel: bool = False) -> tuple[str, Path | None]:
    """Return (requirement_string, local_wheel_path_or_None).

    By default the model simply requires ``datamint==<version>`` and the deploy
    container installs it from the configured package index.  Only when
    *bundle_wheel* is ``True`` **and** datamint is installed in editable mode is
    a wheel built locally and bundled into the model directory, so the deploy
    container can install the exact local checkout instead of a published
    release.

    Args:
        bundle_wheel: Build and bundle a local datamint wheel. Callers must opt
            in explicitly; the default keeps the model environment reproducible
            and avoids a slow build on every save.

    Returns:
        The requirement string and the wheel path to bundle (``None`` when no
        wheel is bundled).
    """
    import importlib.metadata as _imeta
    import json as _json

    if not bundle_wheel:
        return f'datamint=={datamint.__version__}', None

    dist = _imeta.Distribution.from_name('datamint')
    direct_url_text = dist.read_text('direct_url.json')

    if direct_url_text is None:
        return f'datamint=={datamint.__version__}', None

    info = _json.loads(direct_url_text)
    if not info.get('dir_info', {}).get('editable', False):
        logger.debug("datamint wheel bundling requested but datamint is not installed "
                     "in editable mode; using datamint==%s instead.", datamint.__version__)
        return f'datamint=={datamint.__version__}', None

    from urllib.parse import urlparse
    source_dir = Path(urlparse(info['url']).path)
    return _build_datamint_wheel(source_dir)


def _build_datamint_wheel(source_dir: Path) -> tuple[str, Path | None]:
    """Build a wheel from *source_dir* and return (requirement_str, wheel_path).

    The wheel is written to a mkdtemp directory; the caller is responsible for
    cleanup (done in save_model via try/finally).

    Venvs inside the package dir (e.g. datamint/env/) contain symlinks that
    resolve to system paths outside the project root, causing poetry-core to
    crash with a ValueError.  Building from a clean copy avoids this.

    On build failure, falls back to the normal ``datamint==<version>`` requirement
    and returns ``None`` for the wheel path so the deploy container installs from
    PyPI / configured index instead of bundling a local wheel.
    """
    import shutil
    import subprocess
    import sys
    import tempfile as _tmp

    _IGNORE = shutil.ignore_patterns(
        'env', '.venv', 'venv',
        '*.egg-info', '__pycache__', '.git', 'dist', 'build', '.tox',
    )

    logger.info("Building datamint wheel from %s for deploy container...", source_dir)
    tmpdir = Path(_tmp.mkdtemp(prefix='datamint_wheel_'))
    build_src = tmpdir / 'src'
    wheel_dir = tmpdir / 'wheel'
    wheel_dir.mkdir(parents=True)

    def _run(command: list[str]) -> tuple[bool, str]:
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=False)
        except FileNotFoundError as e:  # tool not installed
            return False, str(e)
        if result.returncode != 0:
            return False, (result.stderr or result.stdout or '').strip()
        return True, ''

    try:
        shutil.copytree(source_dir, build_src, ignore=_IGNORE, symlinks=False)
        # `pip` is not always available in the active interpreter (uv-created
        # venvs ship without it), so fall back to `uv build` when present.
        attempts = [
            ([sys.executable, '-m', 'pip', 'wheel', str(build_src), '--no-deps', '-w', str(wheel_dir)],
             'pip'),
            (['uv', 'build', '--wheel', '--no-build-logs', '-o', str(wheel_dir), str(build_src)],
             'uv'),
        ]
        errors: list[str] = []
        for command, tool in attempts:
            ok, error = _run(command)
            if ok:
                logger.debug("Built datamint wheel with %s", tool)
                break
            errors.append(f'{tool}: {error}')
        else:
            raise RuntimeError('; '.join(errors))
    except Exception as e:
        shutil.rmtree(tmpdir, ignore_errors=True)
        logger.warning(
            "Failed to build datamint wheel from %s: %s. "
            "Falling back to normal datamint requirement for deploy container.",
            source_dir, e,
        )
        return f'datamint=={datamint.__version__}', None

    wheels = list(wheel_dir.glob('datamint*.whl'))
    if not wheels:
        shutil.rmtree(tmpdir, ignore_errors=True)
        logger.warning(
            "pip wheel produced no datamint wheel in %s. "
            "Falling back to normal datamint requirement.",
            wheel_dir,
        )
        return f'datamint=={datamint.__version__}', None

    wheel_path = wheels[0]
    requirement = f'datamint @ file://{_DEPLOY_MODEL_PATH}/artifacts/{wheel_path.name}'
    logger.info("datamint wheel built at %s; will be bundled with model", wheel_path)
    return requirement, wheel_path


def _resolve_requirements(
    pip_requirements,
    extra_pip_requirements,
    bundle_datamint_wheel: bool = False,
) -> tuple[object, object, dict[str, str]]:
    """Return (pip_requirements, extra_pip_requirements, extra_artifacts).

    *extra_artifacts* maps artifact key -> local file path for any wheel files
    that must be copied into the model directory so pip can install them without
    an MLflow client inside the Docker build.  A datamint wheel is only included
    when *bundle_datamint_wheel* is ``True``.
    """
    import medimgkit

    def _get_req_name(req):
        if req.endswith('.whl'):
            return req.split('/')[-1].split('-')[0].lower().replace('_', '-')
        try:
            return Requirement(req).name.lower()
        except Exception:
            return req.split("==")[0].strip().lower()

    datamint_req, datamint_wheel_path = _datamint_requirement(bundle_datamint_wheel)

    datamint_requirements = [
        datamint_req,
        f'medimgkit=={medimgkit.__version__}',
    ]

    user_requirements = []
    if isinstance(pip_requirements, Sequence) and not isinstance(pip_requirements, str):
        user_requirements.extend(pip_requirements)
    if isinstance(extra_pip_requirements, Sequence) and not isinstance(extra_pip_requirements, str):
        user_requirements.extend(extra_pip_requirements)

    user_req_names = {_get_req_name(req) for req in user_requirements}
    missing_requirements = [req for req in datamint_requirements if _get_req_name(req) not in user_req_names]

    if missing_requirements:
        if extra_pip_requirements is None:
            extra_pip_requirements = missing_requirements
        elif isinstance(extra_pip_requirements, Sequence) and not isinstance(extra_pip_requirements, str):
            extra_pip_requirements = list(extra_pip_requirements) + missing_requirements
        elif isinstance(pip_requirements, Sequence) and not isinstance(pip_requirements, str):
            pip_requirements = list(pip_requirements) + missing_requirements

    extra_artifacts: dict[str, str] = {}
    if datamint_wheel_path is not None:
        extra_artifacts['datamint_wheel'] = str(datamint_wheel_path)

    return pip_requirements, extra_pip_requirements, extra_artifacts


# installed in notebook environments (e.g. Colab), so MLflow may infer them, but they're never needed for
# inference and some can't be installed in the deploy image (google-colab only supports Python < 3.11)
_NOTEBOOK_ONLY_PACKAGES = {'google-colab', 'ipykernel', 'ipython'}


def _is_notebook_only(req: str) -> bool:
    try:
        return canonicalize_name(Requirement(req).name) in _NOTEBOOK_ONLY_PACKAGES
    except Exception:
        return False


def _drop_notebook_requirements(path) -> None:
    """Remove notebook-only packages from the requirements MLflow wrote to the model directory """
    import yaml

    path = Path(path)
    req_file = path / 'requirements.txt'
    if req_file.exists():
        lines = req_file.read_text().splitlines()
        req_file.write_text(''.join(f'{line}\n' for line in lines if not _is_notebook_only(line)))

    conda_file = path / 'conda.yaml'
    if conda_file.exists():
        env = yaml.safe_load(conda_file.read_text())
        for dep in env.get('dependencies', []):
            if isinstance(dep, dict) and 'pip' in dep:
                dep['pip'] = [r for r in dep['pip'] if not _is_notebook_only(r)]
        conda_file.write_text(yaml.safe_dump(env, default_flow_style=False, sort_keys=False))


def _snapshot_torch_devices(obj: Any):
    """Record the current device of every parameter and buffer reachable from *obj*.

    Also records the ``_device`` metadata attribute Lightning modules keep in
    sync with their tensors (overwritten by ``.to()``/``.cpu()``), so restoring
    tensors alone does not leave ``module.device`` reporting the wrong device.
    """
    params: list[tuple[torch.Tensor, torch.device]] = []
    buffers: list[tuple[torch.nn.Module, str, torch.device]] = []
    module_devices: list[tuple[torch.nn.Module, torch.device]] = []
    seen_objects: set[int] = set()
    seen_modules: set[int] = set()

    def walk(value: Any) -> None:
        value_id = id(value)
        if value_id in seen_objects:
            return
        seen_objects.add(value_id)

        if isinstance(value, torch.nn.Module):
            if value_id in seen_modules:
                return
            seen_modules.add(value_id)
            for param in value.parameters(recurse=False):
                params.append((param, param.device))
            for name, buffer in value._buffers.items():
                if isinstance(buffer, torch.Tensor):
                    buffers.append((value, name, buffer.device))
            device_attr = value.__dict__.get('_device')
            if isinstance(device_attr, torch.device):
                module_devices.append((value, device_attr))
            for child in value.children():
                walk(child)
            return

        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple, set, frozenset)):
            for item in value:
                walk(item)
        else:
            state = getattr(value, '__dict__', None)
            if isinstance(state, dict):
                for item in state.values():
                    walk(item)

    walk(obj)
    return params, buffers, module_devices


def _restore_torch_devices(snapshot) -> None:
    params, buffers, module_devices = snapshot
    with torch.no_grad():
        for param, device in params:
            if param.data.device != device:
                param.data = param.data.to(device)
    for module, name, device in buffers:
        buffer = module._buffers.get(name)
        if isinstance(buffer, torch.Tensor) and buffer.device != device:
            module._buffers[name] = buffer.to(device)
    for module, device in module_devices:
        if module.__dict__.get('_device') != device:
            module._device = device


def _snapshot_model_for_save(model: BaseDatamintModel):
    model_state = dict(vars(model))
    loader = model_state.get('_loader')
    loader_state = dict(vars(loader)) if loader is not None and hasattr(loader, '__dict__') else None
    return model_state, loader, loader_state


def _restore_model_after_save(model: BaseDatamintModel, snapshot) -> None:
    model_state, loader, loader_state = snapshot
    if loader is not None and loader_state is not None:
        vars(loader).clear()
        vars(loader).update(loader_state)
    vars(model).clear()
    vars(model).update(model_state)


def save_model(datamint_model: BaseDatamintModel,
               path,
               task_type: TaskType | str | None = None,
               supported_modes: Sequence[str] | None = None,
               annotation_specs: Sequence[AnnotationSpec] | None = None,
               data_path=None,
               code_paths=None,
               infer_code_paths=False,
               conda_env=None,
               mlflow_model: Model | None = None,
               artifacts=None,
               signature: ModelSignature | None = None,
               input_example: ModelInputExample | None = None,
               extra_params: dict[str, Any] | None = None,
               pip_requirements=None,
               extra_pip_requirements=None,
               metadata=None,
               model_config=None,
               streamable=None,
               bundle_datamint_wheel: bool = False,
               **kwargs):
    """Save *datamint_model* as an MLflow pyfunc model at *path*.

    Args:
        bundle_datamint_wheel: Build a wheel from the local datamint checkout
            (when installed in editable mode) and bundle it into the model so
            the deploy container installs that exact code. Off by default, which
            makes the model depend on the published ``datamint==<version>``.
        **kwargs: Forwarded to :func:`mlflow.pyfunc.save_model`.

    Note:
        *datamint_model* is restored to its pre-save state (device placement,
        linked-model caches) even when saving fails. The *mlflow_model* and
        *model_config* arguments, however, are mutated in place with the flavor
        metadata and are **not** rolled back on failure.
    """
    logger.debug(f"Saving DatamintModel to path: {path} "
                 f" class name: {datamint_model.__class__.__name__} "
                 f' has_input_example: {input_example is not None} ')

    if not isinstance(datamint_model, DatamintModel):
        datamint_model = _DatamintModelWrapper(datamint_model)

    if mlflow_model is None:
        mlflow_model = Model()

    model_config = model_config or {}

    pip_requirements, extra_pip_requirements, extra_artifacts = _resolve_requirements(
        pip_requirements, extra_pip_requirements, bundle_datamint_wheel
    )
    # Merge any bundled wheels (e.g. editable-install datamint) into the model
    # artifacts dict so MLflow copies them into the model directory.
    artifacts = {**(artifacts or {}), **extra_artifacts}
    # Temp dirs holding built wheels; cleaned up after pyfunc.save_model copies them.
    _wheel_tmpdirs = {Path(p).parent.parent for p in extra_artifacts.values()}

    import shutil as _shutil

    model_snapshot = None
    device_snapshot = None

    try:
        model_snapshot = _snapshot_model_for_save(datamint_model)
        device_snapshot = _snapshot_torch_devices(datamint_model)

        if hasattr(datamint_model, '_clear_linked_models_cache'):
            datamint_model._clear_linked_models_cache()

        try:
            input_example = _process_input_example(input_example, extra_params)
        except Exception as e:
            logger.error(f"Failed to process input example. {e}")
            raise

        linked_models = datamint_model._get_linked_models_uri() if hasattr(datamint_model, '_get_linked_models_uri') else {}
        resolved_task_type = task_type or getattr(datamint_model, 'task_type', None)
        task_type_value = resolved_task_type.value if isinstance(resolved_task_type, TaskType) else resolved_task_type
        resolved_specs = annotation_specs or getattr(datamint_model, 'annotation_specs', None)
        flavor_params = {
            "datamint_version": datamint.__version__,
            "supported_modes": supported_modes or datamint_model.get_supported_modes(),
            "model_settings": asdict(datamint_model.settings),
            "linked_models": linked_models,
            "task_type": task_type_value,
            "annotation_specs": [s.model_dump(mode='json', warnings='none', exclude_none=True) for s in resolved_specs] if resolved_specs else None,
        }
        mlflow_model.add_flavor(FLAVOR_NAME, **flavor_params)
        model_config.update(flavor_params)

        pyfunc_kwargs = dict(
            path=path,
            python_model=datamint_model,
            data_path=data_path,
            conda_env=conda_env,
            mlflow_model=mlflow_model,
            artifacts=artifacts,
            code_paths=code_paths,
            infer_code_paths=infer_code_paths,
            signature=signature,
            input_example=input_example,
            pip_requirements=pip_requirements,
            extra_pip_requirements=extra_pip_requirements,
            metadata=metadata,
            model_config=model_config,
            streamable=streamable,
            **kwargs
        )

        pt_model = datamint_model.get_pytorch_model() if hasattr(datamint_model, 'get_pytorch_model') else None
        if pt_model is not None:
            if hasattr(datamint_model, '_clear_linked_models_cache'):
                datamint_model._clear_linked_models_cache()
            datamint_model._clear_ptmodel()
            _safe_module_to(pt_model, "cpu")
            datamint_model.to_cpu_for_save()
            with tempfile.NamedTemporaryFile() as tmp_file:
                logger.debug(f"Saving PyTorch model to temporary file {tmp_file.name}")
                torch.save(pt_model, tmp_file.name, pickle_module=mlflow_pytorch_pickle_module)
                pyfunc_kwargs['artifacts'] = {
                    **artifacts,
                    DatamintModel._PYTORCH_ARTIFACT_NAME: tmp_file.name,
                }
                logger.debug(
                    "Saving PyFunc model with PyTorch artifact for model %s...",
                    datamint_model.__class__.__name__,
                )
                result = mlflow.pyfunc.save_model(**pyfunc_kwargs)
            _attach_default_params_to_signature(mlflow_model, path, extra_params)
            _drop_notebook_requirements(path)
            return result

        # DatamintLightningModule is an nn.Module itself, so its CUDA weights are
        # embedded directly in the cloudpickle. Move to CPU before serialization
        # so the pickle is device-agnostic and loads on CPU-only containers.
        from torch import nn
        _underlying = datamint_model.another_model if isinstance(datamint_model, _DatamintModelWrapper) else datamint_model
        if isinstance(_underlying, nn.Module):
            _underlying.cpu()

        # Also ensure any torch modules held as attributes (e.g. inside LinkedModelLoader)
        # are moved to CPU so the pickle is device-agnostic and loads on CPU-only containers.
        datamint_model.to_cpu_for_save()

        logger.debug(f'Saving PyFunc model for model {datamint_model.__class__.__name__}...')
        result = mlflow.pyfunc.save_model(**pyfunc_kwargs)
        _attach_default_params_to_signature(mlflow_model, path, extra_params)
        _drop_notebook_requirements(path)
        return result
    finally:
        # Restore in defensive blocks: a failure here (e.g. CUDA OOM) must not
        # replace the original save error that triggered the cleanup.
        if device_snapshot is not None:
            try:
                _restore_torch_devices(device_snapshot)
            except Exception:
                logger.exception("Failed to restore device state after save; tensors may be left on CPU.")
        if model_snapshot is not None:
            try:
                _restore_model_after_save(datamint_model, model_snapshot)
            except Exception:
                logger.exception("Failed to restore model state after save.")
        for d in _wheel_tmpdirs:
            _shutil.rmtree(d, ignore_errors=True)


def log_model(
    datamint_model: BaseDatamintModel,
    task_type: TaskType | str | None = None,
    supported_modes: Sequence[str] | None = None,
    annotation_specs: Sequence[AnnotationSpec] | None = None,
    name: str = "datamint_model",
    data_path=None,
    code_paths=None,
    infer_code_paths=False,
    artifacts=None,
    model_name: str | None = None,
    signature: ModelSignature | None = None,
    input_example: ModelInputExample | None = None,
    extra_params: dict[str, Any] | None = None,
    pip_requirements=None,
    extra_pip_requirements=None,
    metadata=None,
    model_config=None,
    bundle_datamint_wheel: bool = False,
    **kwargs
):
    """Log *datamint_model* to the active MLflow run.

    Args:
        bundle_datamint_wheel: Build and bundle a local datamint wheel into the
            model. See :func:`save_model`. Off by default.
        **kwargs: Forwarded to :meth:`mlflow.models.model.Model.log`.
    """
    return Model.log(
        artifact_path=None,
        datamint_model=datamint_model,
        task_type=task_type,
        supported_modes=supported_modes,
        annotation_specs=annotation_specs,
        name=name,
        flavor=datamint.mlflow.flavors.datamint_flavor,
        data_path=data_path,
        code_paths=code_paths,
        artifacts=artifacts,
        registered_model_name=model_name,
        signature=signature,
        input_example=input_example,
        extra_params=extra_params,
        pip_requirements=pip_requirements,
        extra_pip_requirements=extra_pip_requirements,
        metadata=metadata,
        model_config=model_config,
        infer_code_paths=infer_code_paths,
        bundle_datamint_wheel=bundle_datamint_wheel,
        **kwargs
    )


def load_model(model_uri: str, device: str | None = None) -> DatamintModel:
    model_config = {'device': device} if device is not None else None

    from mlflow.tracking.artifact_utils import _download_artifact_from_uri
    local_path = _download_artifact_from_uri(artifact_uri=model_uri)

    return _load_pyfunc(local_path, model_config=model_config).unwrap_python_model()


def _load_pyfunc(path: str, model_config=None) -> pyfunc.PyFuncModel:
    logger.debug(f"Loading PyFunc model from path: {path} with model_config: {model_config}")
    pf_model = mlflow.pyfunc.load_model(model_uri=path, model_config=model_config)
    dt_model = pf_model.unwrap_python_model()
    if isinstance(dt_model, _DatamintModelWrapper):
        logger.debug("Unwrapping DatamintModel from wrapper")
        dt_model = dt_model.another_model
        pf_model._model_impl.python_model = dt_model

    # Restore task_type and annotation_specs from flavor metadata if not already set on the model.
    # Wrapped models are not guaranteed to be BaseDatamintModel instances, so
    # attribute access must not raise AttributeError here.
    try:
        current_task_type = getattr(dt_model, 'task_type', None)
        current_specs = getattr(dt_model, 'annotation_specs', None)
        if not current_task_type or not current_specs:
            mlflow_model_meta = Model.load(path)
            flavor_data = mlflow_model_meta.flavors.get(FLAVOR_NAME, {})
            if not current_task_type:
                task_type_str = flavor_data.get('task_type')
                if task_type_str:
                    try:
                        dt_model.task_type = TaskType(task_type_str)
                    except ValueError:
                        logger.warning(f"Unknown task_type in flavor metadata: {task_type_str}")
            if not current_specs:
                raw_specs = flavor_data.get('annotation_specs')
                if raw_specs:
                    dt_model.annotation_specs = [AnnotationSpec.create(**s) for s in raw_specs]
    except Exception as e:
        logger.debug(f"Could not restore metadata from flavor: {e}")

    return pf_model
