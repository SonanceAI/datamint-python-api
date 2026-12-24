"""LightningModule wrapper for image classification tasks."""
from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from typing import Any

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch import Tensor, nn
from torchmetrics import MetricCollection

from datamint.entities.annotations import CategoryAnnotation
from datamint.mlflow.flavors.model import ModelSettings
from datamint.mlflow.flavors.task_type import TaskType

from .base import DatamintLightningModule


class ClassificationModule(DatamintLightningModule):
    task_type = TaskType.IMAGE_CLASSIFICATION
    """Generic image classification module backed by ``timm``.

    Args:
        model_name: ``timm`` model name (e.g. ``'resnet34'``, ``'efficientnet_b0'``).
        num_classes: Number of output classes.
        loss_fn: Loss module.
        metrics_factories: ``{name: callable}`` – see :class:`SegmentationModule`.
        lr: Learning rate for AdamW.
        pretrained: Use pretrained weights.
        image_size: Optional inference resize target ``(H, W)``. When omitted,
            predictions keep the original image size.
    """

    def __init__(
        self,
        model_name: str,
        num_classes: int,
        loss_fn: nn.Module,
        metrics_factories: dict[str, Callable[[], Any]],
        class_names: list[tuple[str, str]],
        image_size: tuple[int, int] | None,
        lr: float = 1e-4,
        pretrained: bool = True,
        transform: A.BasicTransform | A.BaseCompose | None = None,
        settings: ModelSettings | dict[str, Any] | None = None,
    ) -> None:
        super().__init__(settings=settings, transform=transform)
        self.save_hyperparameters(ignore=['loss_fn', 'metrics_factories', 'settings'])
        self.class_names = class_names
        self.image_size = image_size

        import timm

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
        )
        self.criterion = loss_fn

        _metrics = MetricCollection({name: factory() for name, factory in metrics_factories.items()})
        self.train_metrics = _metrics.clone(prefix='train/')
        self.val_metrics = _metrics.clone(prefix='val/')
        self.test_metrics = _metrics.clone(prefix='test/')

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)

    def _compute_unreduced_loss(self, logits: Tensor, labels: Tensor) -> Tensor:
        """Compute per-sample loss without reduction."""
        if not hasattr(self, '_criterion_supports_reduction_none'):
            self._criterion_supports_reduction_none = 'reduction' in inspect.signature(self.criterion.forward).parameters
            if not self._criterion_supports_reduction_none:
                warnings.warn(
                    f"Loss function {self.criterion.__class__.__name__} does not support 'reduction' argument; "
                    "per-sample logging will be inaccurate.",
                )

        if self._criterion_supports_reduction_none:
            return self.criterion(logits, labels, reduction='none')
        else:
            return self.criterion(logits, labels).unsqueeze(0).expand(logits.shape[0])

    def _per_sample_loss(self, logits: Tensor, labels: Tensor) -> Tensor:
        """Per-sample loss (shape ``(B,)``), calling the criterion once per sample. """
        return torch.stack([self.criterion(logits[i:i + 1], labels[i:i + 1]) for i in range(logits.shape[0])])

    def _common_step(self, batch: dict, stage: str) -> Tensor:
        images = batch['image']
        labels = batch['image_categories']
        logits = self(images)

        # Agreement weights ('label_weighting') only weight the training loss.
        weights = batch.get('agreement_weight') if stage == 'train' else None

        if weights is not None:
            loss_per_sample = self._per_sample_loss(logits, labels)
            loss = (loss_per_sample * weights.to(loss_per_sample)).mean()
            if self._log_sample_metrics:
                self._accumulate_sample_data(batch, logits, loss_per_sample, stage)
        elif self._log_sample_metrics:
            loss_unreduced = self._compute_unreduced_loss(logits, labels) # (B,)
            loss = loss_unreduced.mean()
            self._accumulate_sample_data(batch, logits, loss_unreduced, stage)
        else:
            loss = self.criterion(logits, labels)

        preds = logits.argmax(dim=1)
        getattr(self, f'{stage}_metrics').update(preds, labels)

        self.log(
            f'{stage}/loss', loss,
            on_step=(stage == 'train'), on_epoch=True,
            prog_bar=True, batch_size=len(images),
        )
        return loss

    def _compute_sample_confidence(self, logits: Tensor) -> dict[str, Tensor]:
        """Softmax-based confidence: max probability and per-class probabilities."""
        probs = torch.softmax(logits, dim=1)  # (B, C)
        result: dict[str, Tensor] = {
            'confidence': probs.max(dim=1).values,  # (B,)
        }
        for i, (ident, val) in enumerate(self.class_names):
            result[f'confidence/{ident}/{val}'] = probs[:, i]
        return result

    def _compute_sample_metrics(self, logits: Tensor, batch: dict) -> dict[str, Tensor]:
        """Per-sample accuracy (1.0 if correct, 0.0 otherwise)."""
        labels = batch['image_categories']
        correct = (logits.argmax(dim=1) == labels).float()
        return {'accuracy': correct}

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

    def predict_default(
        self,
        model_input,
        compute_uncertainty: bool = False,
        **kwargs: Any,
    ):
        """Run classification inference, returning :class:`~datamint.entities.annotations.CategoryAnnotation` per resource.

        Args:
            compute_uncertainty: If ``True``, also compute a predictive-entropy
                uncertainty score (see :mod:`datamint.utils.uncertainty`) and attach
                it as ``uncertainty`` on each returned annotation.
        """
        from datamint.lightning.trainers.transforms import EnsureRGB
        from datamint.utils.uncertainty import categorical_entropy

        transform = self.transform
        if transform is None:
            transforms: list[A.BasicTransform] = []
            if self.image_size is not None:
                transforms.append(A.Resize(*self.image_size))
            transforms.extend([
                EnsureRGB(p=1.0),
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
                tensor = transform(image=image)['image'].to(device)
                logits = self(tensor.unsqueeze(0))
                # Per-sample confidence
                probs = torch.softmax(logits, dim=1)
                confidence = float(probs.max(dim=1).values.item())
                pred_idx = int(logits.argmax(dim=1).item())
                identifier, value = self.class_names[pred_idx]
                extra = {}
                if compute_uncertainty:
                    extra['uncertainty'] = categorical_entropy(probs)[0].item()
                all_preds.append([CategoryAnnotation(
                    name=identifier, value=value,
                    confiability=confidence,
                    **extra,
                )])
        return all_preds
