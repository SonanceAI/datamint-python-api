"""Base trainer abstraction for Datamint training workflows.

Defines the :class:`BaseTrainer` template that orchestrates the full
pipeline: dataset → datamodule → model → Lightning Trainer → MLflow → deploy.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import lightning as L
import mlflow
from lightning.pytorch.trainer.states import TrainerStatus
from torch import nn

import datamint.configs
from datamint._repr_utils import render_html_card, render_text_block
from datamint.dataset.base import DatamintBaseDataset
from datamint.lightning.datamodule import DatamintDataModule
from datamint.lightning.trainers.lightning_modules.base import DatamintLightningModule
from datamint.mlflow import set_project
from datamint.mlflow.flavors.model import BaseDatamintModel

if TYPE_CHECKING:
    from albumentations import BaseCompose

    from datamint.entities import Project

_LOGGER = logging.getLogger(__name__)


class BaseTrainer(ABC):
    """Abstract base trainer encapsulating an end-to-end training workflow.

    Subclasses provide task-specific defaults for model architecture,
    transforms, loss, and metrics by overriding the ``_build_*`` /
    ``_default_*`` hooks.  Users typically only need to specify a
    ``project`` (or ``dataset``) and optionally override a few settings.

    Args:
        dataset: A pre-built :class:`~datamint.dataset.base.DatamintBaseDataset`.  Mutually
            exclusive with *project*.
        project: Project name or :class:`~datamint.entities.project.Project` object used to
            auto-build a dataset when *dataset* is ``None``.
        model: A user-provided :class:`~lightning.LightningModule`.
            When ``None`` the trainer builds a default one via
            :meth:`_build_model`.
        loss_fn: Custom loss function forwarded to the default model.
            Ignored when *model* is provided (the user's module owns
            its own loss).
        batch_size: Training batch size.
        num_workers: DataLoader workers.
        train_transform: Albumentations transform for training.  When
            ``None`` the trainer uses :meth:`_train_transform`.
        eval_transform: Albumentations transform for val/test.  When
            ``None`` the trainer uses :meth:`_eval_transform`.
        split_as_of_timestamp: Historical timestamp used to resolve
            project-scoped dataset splits during training. When omitted,
            the resolved project split datasets capture the current UTC
            timestamp and training lineage logs it via MLflow.
        max_epochs: Maximum number of training epochs.
        early_stopping_patience: Epochs without improvement before
            stopping.  Set to ``None`` to disable early stopping.
        mlflow_experiment_name: MLflow experiment name.  Auto-generated
            from the project name when ``None``.
        run_name: Name for the MLflow run. Falls back to MLflow's own
            randomly-generated name when ``None``. 
        model_name: Name for the model in the registry.
            Auto-generated when ``None``.
        auto_deploy_adapter: When ``True``, auto-generate a
            :class:`~datamint.mlflow.flavors.model.DatamintModel`
            adapter after training.
        bundle_datamint_wheel: When ``True``, build a wheel from the local
            datamint checkout (editable installs only) and bundle it into the
            logged model so the deploy container installs that exact code.
            Off by default, which makes the model depend on the published
            ``datamint==<version>``.
        trainer_kwargs: Extra keyword arguments forwarded to
            :class:`lightning.Trainer`.
        resume_from: Resume a previously paused run. Either the MLflow
            ``run_id`` of the paused run or a full path to
            a checkpoint file.
    """

    def __init__(
        self,
        dataset: DatamintBaseDataset | None = None,
        project: str | Project | None = None,
        *,
        dataset_kwargs: dict[str, Any] | None = None,
        model: L.LightningModule | type[L.LightningModule] | None = None,
        loss_fn: nn.Module | None = None,
        batch_size: int = 16,
        num_workers: int = 4,
        train_transform: BaseCompose | None = None,
        eval_transform: BaseCompose | None = None,
        split_as_of_timestamp: str | None = None,
        max_epochs: int = 1,
        early_stopping_patience: int | None = 10,
        mlflow_experiment_name: str | None = None,
        run_name: str | None = None,
        model_name: str | None = None,
        auto_deploy_adapter: bool = True,
        bundle_datamint_wheel: bool = False,
        trainer_kwargs: dict[str, Any] | None = None,
        resume_from: str | None = None,
        **kwargs: Any,
    ) -> None:
        if dataset is None and project is None:
            raise ValueError("Either 'dataset' or 'project' must be provided.")
        if dataset is not None and project is not None:
            raise ValueError("'dataset' and 'project' are mutually exclusive.")

        self._user_dataset = dataset
        self._user_project = project
        self._dataset_kwargs = dataset_kwargs or {}
        self._user_model = model
        self._loss_fn = loss_fn
        self.batch_size = batch_size
        self.num_workers = num_workers
        self._user_train_transform = train_transform
        self._user_eval_transform = eval_transform
        self.split_as_of_timestamp = split_as_of_timestamp
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.mlflow_experiment_name = mlflow_experiment_name
        self.run_name = run_name
        self.model_name = model_name
        self.auto_deploy_adapter = auto_deploy_adapter
        self.bundle_datamint_wheel = bundle_datamint_wheel
        self.trainer_kwargs = trainer_kwargs or {}
        self.trainer_kwargs.update(kwargs)
        self.resume_from = resume_from

        # Populated during fit()
        self._lightning_trainer: L.Trainer | None = None

    @cached_property
    def dataset(self) -> DatamintBaseDataset:
        return self._resolve_dataset()

    @property
    def _project_name(self) -> str:
        if self._user_project is None:
            project_name = self.dataset.project.name if self.dataset.project else 'datamint'
        elif isinstance(self._user_project, str):
            project_name = self._user_project
        else:
            project_name = self._user_project.name

        return project_name

    @property
    def experiment_name(self) -> str:
        return self.mlflow_experiment_name or 'Training'

    def _model_description(self) -> str:
        """Short human-readable model description for :meth:`__repr__`. Override per architecture."""
        if self._user_model is not None:
            model = self._user_model
            cls = model if isinstance(model, type) else model.__class__
            return f"Custom ({cls.__name__})"
        return self.__class__.__name__.removesuffix("Trainer")

    def _extra_repr_fields(self) -> list[tuple[str, str]]:
        """Architecture-specific ``(label, value)`` lines inserted between Batch size and Early stopping patience."""
        return []

    def _repr_fields(self) -> list[tuple[str, str]]:
        """Fields shown by :meth:`__repr__`/:meth:`_repr_html_`. Cheap and side-effect free: never resolves the dataset or builds the model."""
        return [
            ("Project", self._project_name),
            ("Model", self._model_description()),
            ("Max epochs", str(self.max_epochs)),
            ("Batch size", str(self.batch_size)),
            *self._extra_repr_fields(),
            ("Early stopping patience", str(self.early_stopping_patience) if self.early_stopping_patience else "disabled"),
            ("MLflow experiment", self.experiment_name),
            ("Auto-deploy adapter", "enabled" if self.auto_deploy_adapter else "disabled"),
        ]

    def __repr__(self) -> str:
        return render_text_block(self.__class__.__name__, self._repr_fields())

    def _repr_html_(self) -> str:
        """HTML representation for Jupyter Notebooks."""
        return render_html_card(kind="Trainer", name=self.__class__.__name__, fields=self._repr_fields())

    def _with_project(self):
        set_project(self._project_name)

    def _reset_cached_pipeline_state(self) -> None:
        """Clear cached dataset, datamodule, and model state before rebuilding the pipeline."""
        for attr in ('dataset', 'datamodule', 'model'):
            vars(self).pop(attr, None)

    def _prepare_pipeline(self) -> None:
        """Resolve the dataset, datamodule, and model used by the Lightning trainer."""
        _ = self.dataset
        _ = self.datamodule
        _ = self.model

    def _checkpoint_dir(self, run_id: str) -> Path:
        """Local directory holding the resumable ``last.ckpt`` for *run_id*."""
        if datamint.configs.DATAMINT_DATA_DIR is None:
            raise RuntimeError("Could not determine a local data directory (home directory not found); "
                              "pause/resume checkpointing is unavailable.")
        return Path(datamint.configs.DATAMINT_DATA_DIR) / 'checkpoints' / run_id

    def _resolve_resume_checkpoint(self) -> tuple[str, str] | None:
        """Resolve ``resume_from`` into ``(run_id, checkpoint_path)``, or ``None`` if unset. """
        if self.resume_from is None:
            return None

        candidate = Path(self.resume_from)
        if candidate.is_file():
            return candidate.parent.name, str(candidate)

        run_id = self.resume_from
        ckpt_path = self._checkpoint_dir(run_id) / 'last.ckpt'
        
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"No checkpoint found for run '{run_id}' at {ckpt_path}. "
                "Pass a full checkpoint path via 'resume_from' if it lives elsewhere."
            )
        return run_id, str(ckpt_path)

    def _create_lightning_trainer(
        self,
        run_id: str | None = None,
        override_params: dict[str, Any] | None = None,
        *,
        register_model: bool = True,
    ) -> L.Trainer:
        
        """Build the configured Lightning trainer instance for this wrapper."""
        # Resolve the (cached) dataset splits once before building callbacks
        # and the logger, which need the actual validation/test splits.
        self.datamodule.setup()
        callbacks = (self._build_default_callbacks(register_model=register_model, run_id=run_id)
                     + list(self._build_callbacks()))
        logger = self._build_logger(run_id=run_id)

        trainer_params: dict[str, Any] = {
            "max_epochs": self.max_epochs,
            "logger": logger,
            "callbacks": callbacks,
            "accelerator": 'auto',
        }
        trainer_params.update(self.trainer_kwargs)
        if override_params is not None:
            trainer_params.update(override_params)

        return L.Trainer(**trainer_params)

    def _start_mlflow_run(self, resume_run_id: str | None = None):
        """Start an MLflow run for this trainer workflow.

        When *resume_run_id* is given, reattaches to that existing run.
        """
        
        self._with_project()
        if resume_run_id is not None:
            return mlflow.start_run(run_id=resume_run_id)
        try:
            exp = mlflow.set_experiment(self.experiment_name)
        except mlflow.exceptions.MlflowException as e:
            # Check error code first (robust), then fall back to message text (compatibility).
            error_code = getattr(e, "error_code", None)
            is_resource_already_exists = (
                error_code == "RESOURCE_ALREADY_EXISTS"
                or error_code == "RESOURCE_DOES_NOT_EXIST"  # some MLflow versions use this for experiment conflicts
                or "already exists" in str(e).lower()
            )
            if is_resource_already_exists:
                raise ValueError(
                    f"MLflow experiment '{self.experiment_name}' already exists and is scoped to a different project. "
                    "Choose a unique experiment name via the `mlflow_experiment_name` parameter."
                ) from e
            raise
        return mlflow.start_run(experiment_id=exp.experiment_id, run_name=self.run_name)

    # ── Public API ──────────────────────────────────────────────
    def fit(self) -> dict[str, Any]:
        """Run the full training pipeline.

        If ``resume_from`` was passed to the constructor, resumes training
        from that checkpoint in the same MLflow run instead of starting a
        fresh one.

        If training is interrupted (e.g. Ctrl+C / SIGTERM) before
        completion, Lightning saves a resumable checkpoint automatically and
        this method returns early instead of raising. Resume later by
        passing the returned ``'run_id'`` as ``resume_from`` to a new
        trainer instance.

        Returns:
            On a completed run: dictionary with keys ``'trainer'``,
            ``'model'``, ``'test_results'``, and ``'adapter'`` (when
            *auto_deploy_adapter* is enabled).
            On a paused run: ``{'paused': True, 'run_id': ..., 'checkpoint_path': ...,
            'trainer': ..., 'model': ...}`` -- ``test()`` and the deploy adapter are
            not run.
        """
        self._reset_cached_pipeline_state()

        resume = self._resolve_resume_checkpoint()
        resume_run_id, ckpt_path = resume if resume is not None else (None, None)

        try:
            with self._start_mlflow_run(resume_run_id=resume_run_id) as run:
                self._prepare_pipeline()
                self._lightning_trainer = self._create_lightning_trainer(run_id=run.info.run_id)

                # 6. Train
                _LOGGER.info("Starting training...")
                self._lightning_trainer.fit(self.model, datamodule=self.datamodule, ckpt_path=ckpt_path)

                # 7. Test
                _LOGGER.info("Starting test...")
                ckpt_cb = self._lightning_trainer.checkpoint_callback
                best_ckpt = getattr(ckpt_cb, "best_model_path", "") or None
                if best_ckpt is not None:
                    test_results = self._lightning_trainer.test(
                        datamodule=self.datamodule,
                        ckpt_path=best_ckpt,
                    )
                else:
                    test_results = self._lightning_trainer.test(
                        self.model,
                        datamodule=self.datamodule,
                    )

                # 8. Build deploy adapter (only needed when the model is not already a DatamintModel)
                adapter = None
                if self.auto_deploy_adapter and not isinstance(self.model, BaseDatamintModel):
                    _LOGGER.debug("Building deploy adapter...")
                    adapter = self._build_deploy_adapter()

                # 9. Upload test predictions as annotations
                predict_model = self.model if isinstance(self.model, BaseDatamintModel) else adapter
                self._upload_test_predictions(predict_model)

                # 10. Sync any MLflow log entries buffered locally during a connection drop
                self._sync_offline_logs(run.info.run_id)
        except SystemExit:
            if self._lightning_trainer is None or self._lightning_trainer.state.status != TrainerStatus.INTERRUPTED:
                raise
            run_id = run.info.run_id
            checkpoint_path = str(self._checkpoint_dir(run_id) / 'last.ckpt')
            _LOGGER.info("Training paused (run_id=%s). Resume by passing resume_from=%r.", run_id, run_id)
            return {
                'paused': True,
                'run_id': run_id,
                'checkpoint_path': checkpoint_path,
                'trainer': self._lightning_trainer,
                'model': self.model,
            }

        return {
            'trainer': self._lightning_trainer,
            'model': self.model,
            'test_results': test_results,
            'adapter': adapter,
        }

    def test(self, register_model: bool = True) -> list[Mapping[str, float]]:
        """Run evaluation on the test split in a fresh run.

        Args:
            register_model: When ``True``, run a zero-epoch fit first so the
                checkpoint callback saves the current model to MLflow and registers it
                after test metrics are logged.
        """
        with self._start_mlflow_run() as run:
            self._prepare_pipeline()
            self._lightning_trainer = self._create_lightning_trainer(
                run_id=run.info.run_id,
                override_params={'max_epochs': 0} if register_model else None,
                register_model=register_model,
            )
            if register_model:
                self._lightning_trainer.fit(self.model, datamodule=self.datamodule)

            _LOGGER.info("Starting test...")

            return self._lightning_trainer.test(self.model, datamodule=self.datamodule)

    def _upload_test_predictions(self, predict_model: BaseDatamintModel | None = None) -> None:
        """Run inference on the test split and upload predictions as annotations."""
        if predict_model is None:
            _LOGGER.debug("No deployable model available; skipping test prediction upload.")
            return

        if not isinstance(predict_model, BaseDatamintModel):
            _LOGGER.debug("Model does not implement DatamintModel protocol; skipping test prediction upload.")
            return

        test_dataset = self.datamodule.get_dataset_split('test')
        if test_dataset is None or len(test_dataset) == 0:
            _LOGGER.debug("No test split available; skipping test prediction upload.")
            return

        model_name = self.model_name or self._project_name

        # Lightning moves the model back to CPU after test(); re-sync to inference device.
        predict_model.to(predict_model.inference_device)
        predict_model.eval()

        annotations_api = self.dataset._api.annotations
        resources = test_dataset.resources
        _LOGGER.info("Uploading test predictions for %d resources...", len(resources))

        for resource in resources:
            try:
                preds_per_resource = predict_model.predict([resource])
                preds = preds_per_resource[0] if preds_per_resource else []
                if preds:
                    annotations_api.upload_predictions(resource, preds, model_name=model_name, source='model_pipeline')
            except Exception as e:
                _LOGGER.warning(
                    "Failed to upload predictions for resource %s: %s", resource.id, e
                )

        _LOGGER.info("Finished uploading test predictions.")

    def _sync_offline_logs(self, run_id: str) -> None:
        """Send any MLflow log entries buffered locally for `run_id` (from a
        connection drop during training) to the remote server."""
        from mlflow.tracking.client import MlflowClient

        from datamint.mlflow.tracking.datamint_store import DatamintStore
        from datamint.mlflow.tracking.offline_buffer import OfflineLogBuffer

        if OfflineLogBuffer(run_id).is_empty():
            return

        store = MlflowClient()._tracking_client.store
        if not isinstance(store, DatamintStore):
            _LOGGER.debug("Active tracking store is not DatamintStore; skipping offline log sync.")
            return

        try:
            n = store.sync_offline_logs(run_id)
            _LOGGER.info("Synced %d locally buffered log entr%s for run '%s'.",
                         n, 'y' if n == 1 else 'ies', run_id)
        except Exception as e:
            _LOGGER.warning(
                "Could not sync locally buffered log entries for run '%s' (%s). ",
                run_id, e
            )

    # ── Template hooks (subclasses override these) ──────────────

    @abstractmethod
    def _build_dataset(
        self,
        project: str | Project,
        **kwargs: Any
    ) -> DatamintBaseDataset:
        """Build the appropriate dataset for this task."""
        ...

    @cached_property
    def model(self) -> L.LightningModule:
        if self._user_model is not None:
            if isinstance(self._user_model, L.LightningModule):
                model = self._user_model
            elif isinstance(self._user_model, type):
                loss = self._loss_fn or self._loss()
                metrics = self._metrics()
                model = self._user_model(loss_fn=loss, metrics_factories=metrics)
            else:
                raise ValueError("Invalid type for 'model'. Expected LightningModule instance or class.")
        else:
            loss = self._loss_fn or self._loss()
            metrics = self._metrics()
            model = self._build_model(loss, metrics)

        try:
            eval_tf = self._user_eval_transform or self._eval_transform()
            model.transform = eval_tf
        except NotImplementedError:
            pass

        return model

    def _build_model(
        self,
        loss_fn: nn.Module,
        metrics: dict[str, Callable],
    ) -> DatamintLightningModule:
        """Build the default LightningModule for this task."""
        raise NotImplementedError("Subclasses must implement _build_model() when no user model is provided.")

    @abstractmethod
    def _train_transform(self) -> BaseCompose:
        """Return the training augmentation pipeline."""
        ...

    @abstractmethod
    def _eval_transform(self) -> BaseCompose:
        """Return the eval/test transform pipeline."""
        ...

    @abstractmethod
    def _loss(self) -> nn.Module:
        """Return the loss function for this task."""
        ...

    @abstractmethod
    def _metrics(self) -> dict[str, Callable]:
        """Return metrics as ``{name: factory_callable}``."""
        ...

    @abstractmethod
    def _monitor_metric(self) -> tuple[str, str]:
        """Return ``(metric_name, mode)`` for checkpointing / early stopping."""
        ...

    def _build_deploy_adapter(self) -> Any:
        """Build a DatamintModel deployment adapter.  Override in subclasses."""
        return None

    def _build_annotation_specs(self) -> list | None:
        """Return annotation specs describing what this model predicts.

        Override in task-specific subclasses to return the appropriate
        list of :class:`~datamint.entities.annotations.annotation_spec.AnnotationSpec`
        objects derived from the dataset.  Returns ``None`` by default,
        which means no annotation specs will be saved with the model.
        """
        return None

    # ── Concrete helpers ────────────────────────────────────────

    def _resolve_dataset(self) -> DatamintBaseDataset:
        if self._user_dataset is not None:
            return self._user_dataset
        assert self._user_project is not None  # guaranteed by __int__ validation
        return self._build_dataset(self._user_project, **self._dataset_kwargs)

    @cached_property
    def datamodule(self) -> DatamintDataModule:
        # Build transforms
        train_tf = self._user_train_transform or self._train_transform()
        eval_tf = self._user_eval_transform or self._eval_transform()

        datamodule = self._build_datamodule(self.dataset, train_tf, eval_tf)
        return datamodule

    def _build_datamodule(
        self,
        dataset: DatamintBaseDataset,
        train_transform: BaseCompose,
        eval_transform: BaseCompose,
    ) -> DatamintDataModule:
        return DatamintDataModule(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            split_as_of_timestamp=self.split_as_of_timestamp,
            train_transform=train_transform,
            eval_transform=eval_transform,
            pin_memory=False,
        )

    def _build_default_callbacks(self, *, register_model: bool = True, run_id: str | None = None) -> list:
        from mlflow.pyfunc.model import PythonModel

        from datamint.mlflow.lightning.callbacks import (
            MLFlowDatamintModelCheckpoint,
            MLFlowPyTorchModelCheckpoint,
        )

        has_val = self.datamodule.has_val_split
        if has_val:
            metric_name, mode = self._monitor_metric()
        else:
            _LOGGER.debug("No validation split available; checkpointing will not monitor a val metric.")
            metric_name, mode = None, 'min'
        model_name = (self.model_name or self._project_name) if register_model else None

        if isinstance(self.model, PythonModel):
            checkpoint_cls = MLFlowDatamintModelCheckpoint
        else:
            checkpoint_cls = MLFlowPyTorchModelCheckpoint

        _LOGGER.debug("Using %s for model checkpointing with monitor='%s' mode='%s'",
                      checkpoint_cls.__name__, metric_name, mode)

        checkpoint_kwargs: dict[str, Any] = {
            "monitor": metric_name,
            "mode": mode,
            "save_top_k": 1,
            "model_name": model_name,
            "register_model_on": 'test',
            "log_model_metrics": True,
            "bundle_datamint_wheel": self.bundle_datamint_wheel,
        }
        if checkpoint_cls is MLFlowDatamintModelCheckpoint:
            checkpoint_kwargs['annotation_specs'] = self._build_annotation_specs()

        callbacks: list = [checkpoint_cls(**checkpoint_kwargs)]

        if run_id is not None:
            callbacks.append(self._build_resume_checkpoint_callback(run_id))

        callbacks.append(_LogDatasetSplitsCallback(self))

        return callbacks

    def _build_resume_checkpoint_callback(self, run_id: str):
        """Plain Lightning checkpoint that maintains a resumable ``last.ckpt``. """
        from lightning.pytorch.callbacks import ModelCheckpoint

        return ModelCheckpoint(
            dirpath=str(self._checkpoint_dir(run_id)),
            filename='last',
            save_last=True,
            save_top_k=0,
            save_on_exception=True,
        )

    def _build_callbacks(self) -> list:
        from lightning.pytorch.callbacks import EarlyStopping

        if not self.datamodule.has_val_split:
            _LOGGER.debug("No validation split available; skipping EarlyStopping.")
            return []

        metric_name, mode = self._monitor_metric()

        callbacks = []
        if self.early_stopping_patience is not None:
            callbacks.append(EarlyStopping(
                monitor=metric_name,
                mode=mode,
                patience=self.early_stopping_patience,
            ))

        return callbacks

    def _build_logger(self, run_id: str | None = None):
        from lightning.pytorch.loggers import MLFlowLogger

        self._with_project()

        mlflow_logger = MLFlowLogger(
            experiment_name=self.experiment_name,
            run_id=run_id,
            tracking_uri=mlflow.get_tracking_uri(),
        )
        # Injecting dataset for _BaseMLFlowModelCheckpoint:_log_test_metrics_to_model
        dataset = self.datamodule.get_mlflow_dataset_split('test')
        if dataset is None:
            dataset = self.datamodule.get_mlflow_dataset()
        mlflow_logger._mlflow_dataset = dataset
        return mlflow_logger


class _LogDatasetSplitsCallback(L.Callback):
    """Lightning callback to retrieve resolved dataset splits from the datamodule after setup()."""

    LIGHTNING_STAGE_TO_DATAMINT_SPLIT: ClassVar[dict[str, str]] = {
        'fit': 'train',
        'validate': 'val',
        'test': 'test',
    }

    def __init__(self, dttrainer: BaseTrainer) -> None:
        super().__init__()
        self.dttrainer = dttrainer

    def setup(self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str) -> None:

        split = self.LIGHTNING_STAGE_TO_DATAMINT_SPLIT.get(stage)
        if split is None:
            return

        mlflow_dataset = self.dttrainer.datamodule.get_mlflow_dataset_split(split)
        if mlflow_dataset is None:
            return
        try:
            _LOGGER.info("Logging dataset split '%s' to MLflow for model context...", split)
            mlflow.log_input(mlflow_dataset, context=split)
            _LOGGER.debug("Successfully logged dataset split '%s' to MLflow.", split)
        except Exception as e:
            _LOGGER.warning(f"Failed to log dataset input: {e}")
