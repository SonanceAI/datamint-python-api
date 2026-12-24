"""EfficientNetV2 image classification trainer."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from typing_extensions import override

from ..classification_trainer import ImageClassificationTrainer

if TYPE_CHECKING:
    from albumentations import BaseCompose


class EfficientNetV2Trainer(ImageClassificationTrainer):
    """Trainer pre-configured for EfficientNetV2.

    Default model: **EfficientNetV2-S** pretrained on ImageNet at 384×384.
    
    Args:
        architecture: ``timm`` model name. Defaults to ``'tf_efficientnetv2_s'``.
            Other choices with pretrained weights: ``'tf_efficientnetv2_m'``, ``'tf_efficientnetv2_l'``,
            ``'tf_efficientnetv2_xl'``, ``'tf_efficientnetv2_b0'`` to ``'tf_efficientnetv2_b3'``,
            ``'efficientnetv2_rw_t'``, ``'efficientnetv2_rw_s'``, ``'efficientnetv2_rw_m'``.
            ``'efficientnetv2_s'``/``'_m'``/``'_l'``/``'_xl'`` have no pretrained weights in ``timm``,
            so they only work with ``pretrained=False``.
        image_size: Target image size ``(H, W)`` or a single int for square
            images. Defaults to ``384``, the resolution the EfficientNetV2-S
            pretrained weights were evaluated at.

    Example::

        trainer = EfficientNetV2Trainer(project='ChestXray')
        results = trainer.fit()
    """

    def __init__(
        self,
        *,
        architecture: str = 'tf_efficientnetv2_s',
        image_size: int | tuple[int, int] = 384,
        **kwargs: Any,
    ) -> None:
        super().__init__(architecture=architecture, image_size=image_size, **kwargs)

    @override
    def _train_transform(self) -> BaseCompose:
        import albumentations as A
        from albumentations.pytorch import ToTensorV2

        from datamint.lightning.trainers.transforms import EnsureRGB

        return A.Compose([
            self._build_resize_transform(),
            EnsureRGB(),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.Normalize(),
            ToTensorV2(),
        ])
