# Monkey patch mlflow.tracking._tracking_service.utils.get_tracking_uri
import logging
import os
from functools import wraps
from typing import TYPE_CHECKING

import mlflow.tracking._tracking_service.utils as mlflow_utils

from .env_utils import ensure_mlflow_configured, setup_mlflow_environment

_LOGGER = logging.getLogger(__name__)

os.environ.setdefault('MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR', 'false')
os.environ.setdefault('MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT', 'true')

# Store reference to original function
_original_get_tracking_uri = mlflow_utils.get_tracking_uri
_SETUP_CALLED_SUCCESSFULLY = False
_SETUP_IN_PROGRESS = False


@wraps(_original_get_tracking_uri)
def _patched_get_tracking_uri(*args, **kwargs):
    """Patched version of get_tracking_uri that ensures MLflow environment is set up first.

    This wrapper ensures that setup_mlflow_environment is called before any tracking
    URI operations, guaranteeing proper MLflow configuration.

    Args:
        *args: Arguments passed to the original get_tracking_uri function.
        **kwargs: Keyword arguments passed to the original get_tracking_uri function.

    Returns:
        The result of the original get_tracking_uri function.
    """
    global _SETUP_CALLED_SUCCESSFULLY, _SETUP_IN_PROGRESS
    if _SETUP_CALLED_SUCCESSFULLY or _SETUP_IN_PROGRESS:
        return _original_get_tracking_uri(*args, **kwargs)
    if mlflow_utils.is_tracking_uri_set():
        _LOGGER.warning("MLflow tracking URI is already set before patching get_tracking_uri.")
    _SETUP_IN_PROGRESS = True
    try:
        _SETUP_CALLED_SUCCESSFULLY = setup_mlflow_environment(set_mlflow=True)
    except Exception as e:
        _SETUP_CALLED_SUCCESSFULLY = False
        _LOGGER.error("Failed to set up MLflow environment: %s", e)
    finally:
        _SETUP_IN_PROGRESS = False
    ret = _original_get_tracking_uri(*args, **kwargs)
    return ret


_ALREADY_CONFIGURED_LOGGING = False


def _configure_mlflow_loggers():
    global _ALREADY_CONFIGURED_LOGGING
    if _ALREADY_CONFIGURED_LOGGING:
        return

    import logging.config
    import os

    from mlflow.environment_variables import MLFLOW_LOGGING_LEVEL
    from mlflow.utils.logging_utils import SuppressLogFilter

    if 'MLFLOW_SCORING_SERVER_REQUEST_TIMEOUT' not in os.environ:
        # probably not running in mlflow server, so no need to configure our mlflow loggers
        return

    _ALREADY_CONFIGURED_LOGGING = True
    mlflow_log_level = (MLFLOW_LOGGING_LEVEL.get() or "INFO").upper()

    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "handlers": {
                "datamint_mlflow_handler": {
                    "class": "rich.logging.RichHandler",
                    "filters": ["suppress_in_thread"],
                },
            },
            "loggers": {
                'datamint': {
                    "handlers": ["datamint_mlflow_handler"],
                    "level": mlflow_log_level,
                    "propagate": False,
                },
            },
            "filters": {
                "suppress_in_thread": {
                    "()": SuppressLogFilter,
                }
            },
        }
    )
    _LOGGER.info("Configured MLflow loggers with RichHandler and level %s", mlflow_log_level)


if TYPE_CHECKING:
    from .flavors.model import BaseDatamintModel, DatamintModel
    from .tracking.fluent import set_project
else:
    if mlflow_utils.is_tracking_uri_set():
        _LOGGER.warning("MLflow tracking URI is already set before patching get_tracking_uri.")
    _SETUP_CALLED_SUCCESSFULLY = setup_mlflow_environment(set_mlflow=False)
    # Replace the original function with our patched version
    mlflow_utils.get_tracking_uri = _patched_get_tracking_uri
    try:
        _configure_mlflow_loggers()
    except Exception as e:
        _LOGGER.error("Failed to configure MLflow loggers: %s", e)
    import lazy_loader as lazy

    __getattr__, __dir__, __all__ = lazy.attach(
        __name__,
        submodules=['flavors.model', 'flavors.datamint_flavor'],
        submod_attrs={
            "flavors.model": ["BaseDatamintModel", "DatamintModel"],
            "flavors.datamint_flavor": ["log_model", "load_model"],
            "tracking.fluent": ["set_project"],
        },
    )


__all__ = ['BaseDatamintModel', 'DatamintModel', 'ensure_mlflow_configured', 'set_project', 'setup_mlflow_environment']
