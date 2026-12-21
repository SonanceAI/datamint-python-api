#!/usr/bin/env python3
"""
MLflow model serving entrypoint script.
"""

import logging
import os

from mlflow.models import container as C

_LOGGER = logging.getLogger(__name__)


def _configure_gpu_device():
    """Configure GPU device based on environment variables.

    Sets ``CUDA_VISIBLE_DEVICES`` if a GPU is requested via
    ``MLFLOW_DEFAULT_PREDICTION_DEVICE`` but not already configured.
    Also attempts to detect CUDA availability at startup.
    """
    device = os.environ.get('MLFLOW_DEFAULT_PREDICTION_DEVICE')
    if not device:
        _LOGGER.info(
            "MLFLOW_DEFAULT_PREDICTION_DEVICE not set; leaving CUDA_VISIBLE_DEVICES as-is (%s)",
            os.environ.get('CUDA_VISIBLE_DEVICES', 'not set'),
        )
        return
    if device.startswith('cuda'):
        if 'CUDA_VISIBLE_DEVICES' in os.environ:
            _LOGGER.info(
                "CUDA_VISIBLE_DEVICES already set to: %s",
                os.environ['CUDA_VISIBLE_DEVICES'],
            )
        else:
            # Only set CUDA_VISIBLE_DEVICES when torch reports a concrete
            # device count. An empty value (0 GPUs) would hide every GPU,
            # and a hardcoded '0' would restrict non-torch frameworks to a
            # single GPU. Leaving it unset exposes all GPUs to the runtime.
            try:
                import torch
                num_gpus = torch.cuda.device_count()
            except ImportError:
                num_gpus = None
            if num_gpus:
                gpu_indices = ','.join(str(i) for i in range(num_gpus))
                os.environ['CUDA_VISIBLE_DEVICES'] = gpu_indices
                _LOGGER.info(
                    "Set CUDA_VISIBLE_DEVICES=%s (%d GPU(s) available)",
                    gpu_indices, num_gpus,
                )
            elif num_gpus == 0:
                _LOGGER.warning(
                    "MLFLOW_DEFAULT_PREDICTION_DEVICE=cuda but torch reports 0 GPUs. "
                    "Leaving CUDA_VISIBLE_DEVICES unset; model will likely fall back to CPU."
                )
            else:
                _LOGGER.warning(
                    "PyTorch not installed; leaving CUDA_VISIBLE_DEVICES unset "
                    "(all GPUs visible to the runtime)"
                )

        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                num_gpus = torch.cuda.device_count()
                _LOGGER.info(
                    "CUDA available: %s (torch.cuda.device_count=%d)",
                    gpu_name, num_gpus,
                )
            else:
                _LOGGER.warning(
                    "MLFLOW_DEFAULT_PREDICTION_DEVICE=cuda but torch.cuda.is_available()=False. "
                    "CUDA_VISIBLE_DEVICES=%s. Model will likely fall back to CPU.",
                    os.environ.get('CUDA_VISIBLE_DEVICES', 'not set'),
                )
        except ImportError:
            _LOGGER.info("PyTorch not installed; skipping CUDA availability check")
    else:
        # Explicitly hide all GPUs in CPU-only mode (unsetting exposes all GPUs)
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        _LOGGER.info("Running on device: %s", device)


def _configure_offline_env():
    """Ensure inference pods run with offline fail-fast environment variables set."""
    defaults = {
        'DATAMINT_INFERENCE_OFFLINE': '1',
        'HF_HUB_OFFLINE': '1',
        'TRANSFORMERS_OFFLINE': '1',
        'HF_DATASETS_OFFLINE': '1',
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)


def main():
    _configure_offline_env()
    _configure_gpu_device()
    C._serve('local')


if __name__ == '__main__':
    import rich.logging

    logging.getLogger().setLevel(logging.INFO)
    logging.getLogger().addHandler(rich.logging.RichHandler())

    main()
