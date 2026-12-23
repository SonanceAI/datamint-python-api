"""3-D semantic segmentation trainer (slice-based)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from datamint.dataset import VolumeDataset

from .segmentation_trainer import SegmentationTrainer
from .transforms import (
    build_channel_transform,
    build_normalize_transform,
    validate_in_channels,
)

if TYPE_CHECKING:
    from albumentations import BaseCompose

    from datamint.entities import Project

class SemanticSegmentation3DTrainer(SegmentationTrainer):
    """Trainer for 3-D semantic segmentation via per-slice 2-D training.

    Builds a :class:`~datamint.dataset.VolumeDataset`, slices it along
    the chosen axis, and trains a 2-D segmentation model on individual
    slices.

    Args:
        slice_axis: Slicing axis — ``'axial'``, ``'sagittal'``,
            ``'coronal'``, or an integer axis index.
        encoder_name: SMP encoder backbone.
        in_channels: Number of input channels.
        image_size: Optional target image size ``(H, W)`` or a single int
            for square images. When omitted, training keeps the original
            slice size.

    Example::

        trainer = SemanticSegmentation3DTrainer(
            project='CT_Liver',
            slice_axis='axial',
        )
        results = trainer.fit()
    """

    def __init__(
        self,
        *,
        slice_axis: str | int = 'axial',
        encoder_name: str = 'resnet34',
        in_channels: int = 3,
        image_size: int | tuple[int, int] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.slice_axis = slice_axis
        self.encoder_name = encoder_name
        self.in_channels = validate_in_channels(in_channels)
        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        else:
            self.image_size = image_size

    def _model_description(self) -> str:
        if self._user_model is not None:
            return super()._model_description()
        return f"{self.encoder_name} encoder"

    def _extra_repr_fields(self) -> list[tuple[str, str]]:
        image_size = f"{self.image_size[0]}×{self.image_size[1]}" if self.image_size else "auto (original slice size)"
        return [
            *super()._extra_repr_fields(),
            ("Slice axis", str(self.slice_axis)),
            ("Image size", image_size),
        ]

    # ── Template hooks ──────────────────────────────────────────

    def _build_model(self, loss_fn, metrics):
        from datamint.lightning.trainers.lightning_modules import UNetPPModule
        return UNetPPModule(
            encoder_name=self.encoder_name,
            in_channels=self.in_channels,
            num_classes=len(self.dataset.seglabel_list),
            loss_fn=loss_fn,
            metrics_factories=metrics,
            class_names=list(self.dataset.seglabel_list),
            image_size=self.image_size,
        )

    def _build_dataset(self, project: str | Project, **kwargs: Any):
        default_params = {
            'return_as_semantic_segmentation': True,
            'semantic_seg_merge_strategy': 'union',
            'allow_external_annotations': True,
            'include_unannotated': False,
        }
        dataset_params = {**default_params, **kwargs}

        vol_ds = VolumeDataset(
            project=project,
            **dataset_params
        )
        return vol_ds.slice(axis=self.slice_axis)


    def _build_resize_transform(self):
        import albumentations as A

        if self.image_size is None:
            return A.NoOp()
        return A.Resize(*self.image_size)

    def _train_transform(self) -> BaseCompose:
        import albumentations as A
        from albumentations.pytorch import ToTensorV2

        return A.Compose([
            self._build_resize_transform(),
            build_channel_transform(self.in_channels),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            build_normalize_transform(self.in_channels),
            ToTensorV2(),
        ])

    def _eval_transform(self) -> BaseCompose:
        import albumentations as A
        from albumentations.pytorch import ToTensorV2

        return A.Compose([
            self._build_resize_transform(),
            build_channel_transform(self.in_channels),
            build_normalize_transform(self.in_channels),
            ToTensorV2(),
        ])
