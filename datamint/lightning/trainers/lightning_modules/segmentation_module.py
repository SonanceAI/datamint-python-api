"""LightningModule wrapper for segmentation tasks."""
from __future__ import annotations

import inspect
import warnings
from abc import abstractmethod
from collections.abc import Callable
from typing import Any

import albumentations as A
import torch
from albumentations.pytorch import ToTensorV2
from torch import Tensor, nn
from torchmetrics import MetricCollection

from datamint.mlflow.flavors.model import ModelSettings
from datamint.mlflow.flavors.task_type import TaskType

from .base import DatamintLightningModule


class SegmentationModule(DatamintLightningModule):
    task_type = TaskType.IMAGE_SEGMENTATION
    """Base segmentation module for semantic segmentation tasks.

    Subclasses must implement :meth:`_build_model` to return the model.

    Args:
        in_channels: Number of input channels.
        num_classes: Number of segmentation classes **excluding** background.
        loss_fn: Loss module.
        metrics_factories: ``{name: callable}`` where each callable returns a
            fresh :class:`torchmetrics.Metric`.  One instance is created per
            stage (train / val / test).
        class_names: Human-readable label for each class.
        image_size: ``(height, width)`` used during inference.
        lr: Learning rate for AdamW.
    """

    def __init__(
        self,
        loss_fn: nn.Module | None = None,
        metrics_factories: dict[str, Callable[[], Any]] | None = None,
        class_names: list[str] | None = None,
        image_size: tuple[int, int] | None = None,
        transform: A.BasicTransform | A.BaseCompose | None = None,
        lr: float = 1e-4,
        settings: ModelSettings | dict[str, Any] | None = None,
    ) -> None:
        if metrics_factories is None:
            metrics_factories = {}
        super().__init__(settings=settings, transform=transform)
        self.save_hyperparameters(ignore=['loss_fn', 'metrics_factories', 'transform', 'settings'])
        self.class_names = class_names
        self.image_size = image_size

        self.criterion = loss_fn

        # Create per-stage metrics
        _metrics = MetricCollection({name: factory() for name, factory in metrics_factories.items()})
        self.train_metrics = _metrics.clone(prefix='train/')
        self.val_metrics = _metrics.clone(prefix='val/')
        self.test_metrics = _metrics.clone(prefix='test/')

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor:
        ...

    def _common_step(self, batch: dict, stage: str) -> Tensor:
        images = batch['image']  # shape (B, C, H, W)
        masks = batch['masks'][:, 1:]  # exclude background channel
        # masks.shape is (B, C, H, W) where C is num_classes (excluding background)

        logits = self(images)

        # Agreement weights ('label_weighting') only weight the training loss
        weights = batch.get('agreement_weight') if stage == 'train' else None

        if self.criterion:
            if weights is not None:
                loss_per_sample = self._per_sample_loss(logits, masks)
                loss = (loss_per_sample * weights.to(loss_per_sample)).mean()
                if self._log_sample_metrics:
                    self._accumulate_sample_data(batch, logits, loss_per_sample, stage)
            elif self._log_sample_metrics:
                loss_unreduced = self._compute_unreduced_loss(logits, masks)
                loss = loss_unreduced.mean()
                self._accumulate_sample_data(batch, logits, loss_unreduced, stage)
            else:
                loss = self.criterion(logits, masks)
        else:
            loss = None

        preds = (logits > 0).long()

        # Threshold soft targets ('consensus_soft' merge) to the majority vote
        getattr(self, f'{stage}_metrics').update(preds, (masks >= 0.5).long())

        if loss is not None:
            self.log(
                f'{stage}/loss', loss,
                on_step=(stage == 'train'), on_epoch=True,
                prog_bar=True, batch_size=len(images),
            )
        return loss

    def _per_sample_loss(self, logits: Tensor, masks: Tensor) -> Tensor:
        """Per-sample loss (shape ``(B,)``), calling the criterion once per sample. """
        return torch.stack([self.criterion(logits[i:i + 1], masks[i:i + 1]) for i in range(logits.shape[0])])

    def _compute_unreduced_loss(self, logits: Tensor, masks: Tensor) -> Tensor:
        """Compute per-sample loss (shape ``(B,)``).

        Attempts to call ``self.criterion`` with ``reduction='none'``.
        Falls back to ``binary_cross_entropy_with_logits`` if the criterion
        does not support that parameter.
        """
        b = logits.shape[0]

        if not hasattr(self, '_criterion_supports_reduction_none'):
            self._criterion_supports_reduction_none = 'reduction' in inspect.signature(
                self.criterion.forward).parameters
            if not self._criterion_supports_reduction_none:
                warnings.warn(
                    f"{type(self.criterion).__name__} does not accept reduction='none'; "
                    "falling back to binary_cross_entropy_with_logits for per-sample loss.",
                    UserWarning,
                    stacklevel=2,
                )

        if self._criterion_supports_reduction_none:
            loss = self.criterion(logits, masks.float(), reduction='none')
            # Flatten spatial dims if needed so result is (B,).
            if loss.dim() > 1:
                loss = loss.reshape(b, -1).mean(dim=1)
            return loss

        # Fallback: BCE with logits averaged over spatial dims per sample.
        logits_flat = logits.reshape(b, -1)
        masks_flat = masks.reshape(b, -1).float()
        return torch.nn.functional.binary_cross_entropy_with_logits(
            logits_flat, masks_flat, reduction='none',
        ).mean(dim=1)

    def _compute_sample_confidence(self, logits: Tensor) -> dict[str, Tensor]:
        """Sigmoid-based aggregate and per-class confidence."""
        probs = torch.sigmoid(logits)  # (B, C, H, W)
        result: dict[str, Tensor] = {
            'confidence': probs.mean(dim=[1, 2, 3]),  # (B,)
        }
        if self.class_names is None:
            class_names = [f'class_{i}' for i in range(probs.shape[1])]
        else:
            class_names = self.class_names
        for i, name in enumerate(class_names):
            result[f'confidence/{name}'] = probs[:, i].mean(dim=[1, 2])
        return result

    def _compute_sample_metrics(self, logits: Tensor, batch: dict) -> dict[str, Tensor]:
        """Per-sample IoU and Dice."""
        masks = (batch['masks'][:, 1:] >= 0.5).float()
        preds = (logits > 0).float()
        intersection = (preds * masks).sum(dim=[1, 2, 3])
        union = ((preds + masks) > 0).float().sum(dim=[1, 2, 3])
        pred_sum = preds.sum(dim=[1, 2, 3])
        mask_sum = masks.sum(dim=[1, 2, 3])
        eps = 1e-6
        iou = (intersection + eps) / (union + eps)
        dice = (2 * intersection + eps) / (pred_sum + mask_sum + eps)
        return {'iou': iou, 'dice': dice}

    def _on_epoch_end(self, stage: str) -> None:
        metric_col = getattr(self, f'{stage}_metrics')
        self.log_dict(metric_col.compute(), prog_bar=True)
        metric_col.reset()

    def training_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self._common_step(batch, 'train')

    def validation_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self._common_step(batch, 'val')

    def test_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self._common_step(batch, 'test')

    def on_train_epoch_end(self) -> None:
        self._on_epoch_end('train')

    def on_validation_epoch_end(self) -> None:
        self._on_epoch_end('val')

    def on_test_epoch_end(self) -> None:
        self._on_epoch_end('test')
        super().on_test_epoch_end()

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams['lr'],
            weight_decay=1e-4,
        )

    def predict_image(self, model_input, compute_uncertainty: bool = False, **kwargs: Any):
        """Run segmentation inference, returning :class:`~datamint.entities.annotations.ImageSegmentation` per resource.

        Args:
            compute_uncertainty: If ``True``, also compute a predictive-entropy
                uncertainty score per class (see :mod:`datamint.utils.uncertainty`,
                restricted to the pixels predicted as that class) and attach
                it as ``uncertainty`` on each returned annotation. 
        """
        import cv2
        import numpy as np

        from datamint.entities.annotations import ImageSegmentation
        from datamint.lightning.trainers.transforms import EnsureRGB
        from datamint.utils.uncertainty import segmentation_uncertainty

        transform = self.transform
        if transform is None:
            transforms: list[A.BasicTransform] = []
            if self.image_size is not None:
                transforms.append(A.Resize(*self.image_size))
            transforms.extend([
                EnsureRGB(),
                A.Normalize(),
                ToTensorV2(),
            ])
            transform = A.Compose(transforms)

        device = self.device
        self.eval()
        all_preds: list[list] = []
        with torch.inference_mode():
            for res in model_input:
                image = np.array(res.fetch_file_data(auto_convert=True, use_cache=True))
                oh, ow = image.shape[:2]
                tensor = transform(image=image)['image'].to(device)
                logits = self(tensor.unsqueeze(0))
                # Per-sample confidence
                probs = torch.sigmoid(logits)
                # sample_confidence = float(probs.mean())
                pred = (logits[0] > 0).cpu().numpy().astype(np.uint8)
                anns: list = []
                if self.class_names is None:
                    class_names = [f'class_{i}' for i in range(pred.shape[0])]
                else:
                    class_names = self.class_names
                for i, name in enumerate(class_names):
                    class_conf = float(probs[0, i].mean())
                    mask = cv2.resize(
                        pred[i], (ow, oh),
                        interpolation=cv2.INTER_NEAREST,
                    ) * 255
                    if mask.any():
                        extra = {}
                        if compute_uncertainty:
                            extra['uncertainty'] = segmentation_uncertainty(
                                probs[0, i], torch.from_numpy(pred[i]).to(probs.device)
                            )
                        anns.append(ImageSegmentation(
                            name=name, mask=mask,
                            confiability=class_conf,
                            **extra,
                        ))
                all_preds.append(anns)
        return all_preds
