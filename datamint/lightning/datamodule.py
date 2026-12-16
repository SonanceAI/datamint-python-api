"""
DatamintDataModule — LightningDataModule wrapper for Datamint datasets.

Wraps any :class:`~datamint.dataset.base.DatamintBaseDataset` subclass and
provides ``train_dataloader``, ``val_dataloader``, ``test_dataloader``, and
``predict_dataloader`` for use with a Lightning :class:`~lightning.pytorch.trainer.trainer.Trainer`.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

import lightning as L
from torch.utils.data import DataLoader

from datamint.dataset.base import DatamintBaseDataset

if TYPE_CHECKING:
    from datamint.mlflow.data import DatamintMLflowDataset

_LOGGER = logging.getLogger(__name__)


def _serialize_transform(transform: Callable) -> dict | str:
    """Serialize a transform to a dict (albumentations) or repr string."""
    if hasattr(transform, 'to_dict'):
        try:
            return transform.to_dict()
        except Exception:
            pass
    return repr(transform)


class DatamintDataModule(L.LightningDataModule):
    """A :class:`~lightning.pytorch.core.LightningDataModule` that wraps a
    :class:`~datamint.dataset.base.DatamintBaseDataset`.

    The dataset must already be fully constructed (project loaded, filters
    applied).  Splitting is delegated to :meth:`~datamint.dataset.base.DatamintBaseDataset.split`.
    Stage-specific transforms are applied to each split after splitting.

    Args:
        dataset: A fully initialised Datamint dataset (without transforms;
            those are applied per-split via *train_transform* / *eval_transform*).
        batch_size: Default batch size for every stage.
        train_batch_size: Override batch size for training.
        val_batch_size: Override batch size for validation.
        test_batch_size: Override batch size for testing.
        num_workers: Number of DataLoader workers.
        pin_memory: Whether to pin memory in DataLoaders.
        shuffle_train: Shuffle the training dataloader.
        drop_last_train: Drop last incomplete training batch.
        split: Split ratios forwarded to :meth:`DatamintBaseDataset.split`
            (e.g. ``{'train': 0.7, 'val': 0.15, 'test': 0.15}``).
            When *None* the full dataset is used for every stage.
        split_seed: Random seed for reproducible local splits.
        split_as_of_timestamp: Historical timestamp forwarded to
            :meth:`DatamintBaseDataset.split` when reusing project-scoped
            split assignments.
        use_project_splits: If *True*, read split assignments from the
            project splits API instead of local random splitting.
        train_transform: Albumentations transform applied **only** to the
            training split (e.g. augmentations).  Calls
            :meth:`~datamint.dataset.base.DatamintBaseDataset.set_transform`
            on the train split after :meth:`setup` resolves the splits.
        eval_transform: Albumentations transform applied to the validation
            and test splits (typically resize/normalise only, no augmentation).

    Example::

        import albumentations as A

        train_tfm = A.Compose([A.RandomHorizontalFlip(), A.Normalize()])
        eval_tfm  = A.Compose([A.Normalize()])

        dataset = ImageDataset(project='my_project', ...)
        dm = DatamintDataModule(
            dataset,
            batch_size=8,
            split={'train': 0.8, 'val': 0.1, 'test': 0.1},
            split_seed=42,
            train_transform=train_tfm,
            eval_transform=eval_tfm,
        )

        # prepare_data() / setup() fetch data and make attributes available:
        trainer = L.Trainer(...)
        trainer.fit(model, datamodule=dm)
        trainer.test(datamodule=dm)
    """

    def __init__(
        self,
        dataset: DatamintBaseDataset,
        batch_size: int = 32,
        train_batch_size: int | None = None,
        val_batch_size: int | None = None,
        test_batch_size: int | None = None,
        num_workers: int = 0,
        pin_memory: bool = True,
        shuffle_train: bool = True,
        drop_last_train: bool = False,
        split: dict[str, float] | bool | None = True,
        split_seed: int | None = None,
        split_as_of_timestamp: str | None = None,
        use_project_splits: bool | None = None,
        train_transform: Callable | None = None,
        eval_transform: Callable | None = None,
        collate_fn: Callable | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["dataset", "train_transform", "eval_transform", "collate_fn"])
        if train_transform is not None:
            self.hparams["train_transform"] = _serialize_transform(train_transform)
        if eval_transform is not None:
            self.hparams["eval_transform"] = _serialize_transform(eval_transform)

        self.dataset = dataset
        self._batch_size = batch_size
        self._train_batch_size = train_batch_size or batch_size
        self._val_batch_size = val_batch_size or batch_size
        self._test_batch_size = test_batch_size or batch_size
        self._num_workers = num_workers
        self._pin_memory = pin_memory
        self._shuffle_train = shuffle_train
        self._drop_last_train = drop_last_train
        if isinstance(split, bool):
            self._split = split
            self._split_cfg = None
        else:
            self._split = split is not None
            self._split_cfg = split
        self._split_seed = split_seed
        self._split_as_of_timestamp = split_as_of_timestamp
        self._use_project_splits = use_project_splits
        self._train_transform = train_transform
        self._eval_transform = eval_transform
        self.collate_fn = collate_fn

        # Populated by setup()
        self._train_dataset: DatamintBaseDataset | None = None
        self._val_dataset: DatamintBaseDataset | None = None
        self._test_dataset: DatamintBaseDataset | None = None

        # Cache the split result so setup() is idempotent and repeated
        # ``has_val_split`` checks do not re-run random splits.
        self._splits_resolved = False
        self._resolved_split_parts: dict[str, DatamintBaseDataset | None] | None = None

    # ------------------------------------------------------------------
    # LightningDataModule lifecycle
    # ------------------------------------------------------------------

    def prepare_data(self) -> None:
        self.dataset._prepare()
        self.dataset.prefetch(include_annotations=self.dataset.return_segmentations)

    def _resolve_dataset_splits(self) -> dict[str, DatamintBaseDataset | None]:
        """Fetch dataset splits from the dataset according to the split config.

        This is called by setup() if splitting is required.  The resolved splits
        are cached in instance attributes for use by the dataloader methods.
        """
        if self._resolved_split_parts is not None:
            return self._resolved_split_parts

        if not self._split and self._split_cfg is None and self._split_as_of_timestamp is None:
            # No splitting requested. Keep train pointing at the full dataset,
            # but do not alias it as test: that would both clobber the training
            # transform with the eval transform and leak training data as test.
            parts: dict[str, DatamintBaseDataset | None] = {
                "train": self.dataset, "val": None, "test": None,
            }
        else:
            parts = self.dataset.split(
                seed=self._split_seed,
                use_project_splits=self._use_project_splits,
                as_of_timestamp=self._split_as_of_timestamp,
                **(self._split_cfg or {}),
            )
        self._resolved_split_parts = parts
        return parts

    def setup(self, stage: str | None = None) -> None:
        if self._splits_resolved:
            # A stage-less setup() may have run earlier (e.g. eagerly from a
            # trainer before building callbacks/logger). Still enforce the
            # train-split requirement when Lightning asks for the 'fit' stage,
            # otherwise the explicit error below would never fire.
            if stage == "fit" and self._train_dataset is None:
                raise ValueError(
                    "No 'train' split found. Make sure the split config contains a 'train' key."
                )
            return

        parts = self._resolve_dataset_splits()
        self._train_dataset = parts.get("train")
        self._val_dataset = parts.get("val")
        self._test_dataset = parts.get("test")

        if stage == "fit" and self._train_dataset is None:
            raise ValueError(
                "No 'train' split found. Make sure the split config contains a 'train' key."
            )

        # Apply stage-specific transforms after splits are resolved.
        if self._train_transform is not None and self._train_dataset is not None:
            self._train_dataset.set_transform(self._train_transform)
        if self._eval_transform is not None:
            for ds in (self._val_dataset, self._test_dataset):
                if ds is not None and ds is not self._train_dataset:
                    ds.set_transform(self._eval_transform)

        self._update_resolved_split_hparams()
        self._splits_resolved = True

    def _update_resolved_split_hparams(self) -> None:
        """Persist resolved split metadata for training lineage and reuse."""
        for dataset in (self._train_dataset, self._val_dataset, self._test_dataset):
            if dataset is None:
                continue
            if getattr(dataset, 'split_source', None) is not None:
                self.hparams['split_source'] = dataset.split_source
            if getattr(dataset, 'split_as_of_timestamp', None) is not None:
                self.hparams['split_as_of_timestamp'] = dataset.split_as_of_timestamp
                break

    # ------------------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------------------

    def train_dataloader(self) -> DataLoader:
        if self._train_dataset is None:
            raise RuntimeError("No training dataset available. Call setup('fit') first.")
        return DataLoader(
            self._train_dataset,
            batch_size=self._train_batch_size,
            shuffle=self._shuffle_train,
            drop_last=self._drop_last_train,
            num_workers=self._num_workers,
            pin_memory=self._pin_memory,
            persistent_workers=self._num_workers > 0,
            collate_fn=self.collate_fn if self.collate_fn is not None else self.dataset.get_collate_fn(),
        )

    def val_dataloader(self):
        if self._val_dataset is None:
            return []
        return DataLoader(
            self._val_dataset,
            batch_size=self._val_batch_size,
            shuffle=False,
            num_workers=self._num_workers,
            pin_memory=self._pin_memory,
            persistent_workers=self._num_workers > 0,
            collate_fn=self.collate_fn if self.collate_fn is not None else self.dataset.get_collate_fn(),
        )

    def test_dataloader(self) -> DataLoader:
        from copy import copy
        if self._test_dataset is None:
            ds = copy(self.dataset)
            ds.set_transform(self._eval_transform)
        else:
            ds = self._test_dataset

        return DataLoader(
            ds,
            batch_size=self._test_batch_size,
            shuffle=False,
            num_workers=self._num_workers,
            pin_memory=self._pin_memory,
            persistent_workers=self._num_workers > 0,
            collate_fn=self.collate_fn if self.collate_fn is not None else self.dataset.get_collate_fn(),
        )

    def get_mlflow_dataset_split(self, split: str) -> DatamintMLflowDataset | None:
        """Return a :class:`~datamint.mlflow.data.DatamintMLflowDataset` for the given split.

        Delegates to the corresponding split dataset's
        :meth:`~datamint.dataset.base.DatamintBaseDataset.build_mlflow_dataset`.
        Falls back to the full dataset when the requested split is not available.

        Args:
            split: One of ``'train'``, ``'val'``, or ``'test'``.
        """
        ds = self.get_dataset_split(split)
        if ds is None:
            return None
        mlds = ds.build_mlflow_dataset()
        if getattr(mlds.source, "_split", "") != split:
            _LOGGER.warning(
                f"Requested MLflow dataset for split '{split}', but the dataset's "
                f"split is '{getattr(mlds.source, '_split', '')}'. This may cause confusion in MLflow."
            )
        return mlds

    def get_mlflow_dataset(self):
        """Return an MLflow dataset for the full dataset (without split context)."""
        return self.dataset.build_mlflow_dataset()

    @property
    def has_val_split(self) -> bool:
        """Return ``True`` if a validation split is expected to be available.

        After :meth:`setup` has run, reflects the actual resolved state.
        Before that, infers from the split configuration.
        """
        if self._splits_resolved:
            return self._val_dataset is not None
        # Before setup(): infer from split configuration without executing
        # dataset.split(), which can perform API calls / randomized splitting.
        if not self._split and self._split_cfg is None and self._split_as_of_timestamp is None:
            return False
        if self._split_cfg is not None:
            val_ratio = self._split_cfg.get('val')
            return val_ratio is not None and val_ratio > 0

        # Project-scoped splits (no explicit ratios) are resolved in setup();
        # assume a validation split is expected until then.
        return True

    def get_dataset_split(self, split: str) -> DatamintBaseDataset | None:
        """Return the Datamint dataset for the given split. Falls back to the full dataset when the requested split is not available."""
        split_ds_map = {
            'train': self._train_dataset,
            'val': self._val_dataset,
            'test': self._test_dataset,
        }
        ds = split_ds_map.get(split)
        if ds is not None or self._splits_resolved:
            return ds
        return self._resolve_dataset_splits().get(split)

    # def predict_dataloader(self) -> DataLoader:
    #     return DataLoader(
    #         self.dataset,
    #         batch_size=self._test_batch_size,
    #         shuffle=False,
    #         num_workers=self._num_workers,
    #         pin_memory=self._pin_memory,
    #         collate_fn=self.dataset.get_collate_fn(),
    #     )
