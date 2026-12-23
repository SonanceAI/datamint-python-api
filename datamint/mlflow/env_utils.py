"""
Utility functions for automatically configuring MLflow environment variables
based on Datamint configuration.
"""

import logging
import os

from datamint import configs
from datamint.utils.urls import derive_mlflow_url

_LOGGER = logging.getLogger(__name__)


def get_datamint_api_url() -> str | None:
    """Get the Datamint API URL from configuration or environment variables."""
    api_url = configs.get_value(configs.APIURL_KEY, include_envvars=True)  # configs checks env vars first
    return api_url


def get_datamint_api_key() -> str | None:
    """Get the Datamint API key from configuration or environment variables."""
    # First check environment variable
    api_key = os.getenv('DATAMINT_API_KEY')
    if api_key:
        return api_key

    # Then check configuration
    api_key = configs.get_value(configs.APIKEY_KEY)
    if api_key:
        return api_key

    return None


def _get_mlflowdatamint_uri() -> str | None:
    """Derive the MLflow tracking URI from the configured Datamint API URL.

    Delegates host/port/scheme resolution to
    [`derive_mlflow_url`](datamint/utils/urls.py:18):

    - Production (``api.<domain>``) -> ``https://mlflow.<domain>:443``
    - Localhost/dev -> ``http://<host>:5000``

    Returns:
        The MLflow tracking URI, or ``None`` if it cannot be derived.
    """
    api_url = get_datamint_api_url()
    if not api_url:
        return None
    _LOGGER.debug(f"Retrieved Datamint API URL: {api_url}")

    mlflow_uri = derive_mlflow_url(api_url)
    if mlflow_uri is None:
        _LOGGER.warning("Could not derive MLflow URI from Datamint API URL: %s", api_url)
        return None

    return mlflow_uri


def _get_current_tracking_uri() -> str | None:
    """Return the currently configured MLflow tracking URI without invoking the patch.

    ``setup_mlflow_environment`` can be called from the monkey-patched
    ``mlflow.tracking._tracking_service.utils.get_tracking_uri`` wrapper, so it
    must not call that wrapper again (which would recurse).  Read MLflow's
    stored URI directly instead.
    """
    import mlflow.tracking._tracking_service.utils as _mlflow_tracking_utils

    if not _mlflow_tracking_utils.is_tracking_uri_set():
        return None
    tracking_uri = getattr(_mlflow_tracking_utils, '_tracking_uri', None)
    if tracking_uri is not None:
        return str(tracking_uri)
    env_uri = os.getenv('MLFLOW_TRACKING_URI')
    return env_uri or None


def setup_mlflow_environment(overwrite: bool = False,
                             set_mlflow: bool = True) -> bool:
    """
    Set up MLflow environment variables based on Datamint configuration.

    Args:
        overwrite (bool): If True, overwrite existing MLflow environment variables.
        set_mlflow (bool): If True, set the MLflow tracking URI using mlflow.set_tracking_uri().

    Returns:
        bool: True if success, False otherwise.

    Note:
        ``lightning.pytorch.loggers.MLFlowLogger`` resolves its default
        ``tracking_uri`` from the ``MLFLOW_TRACKING_URI`` environment variable
        at *import time*. Code that constructs an ``MLFlowLogger`` after calling
        this function should pass ``tracking_uri=mlflow.get_tracking_uri()``
        explicitly; otherwise the logger may fall back to a local ``./mlruns``
        directory instead of the Datamint tracking server.
    """
    api_key = get_datamint_api_key()
    mlflow_uri = _get_mlflowdatamint_uri()
    _LOGGER.debug(f"Setting up MLflow environment variables from Datamint configuration: URI='{mlflow_uri}', API_KEY={'***' if api_key is not None else None}")
    if not mlflow_uri or not api_key:
        _LOGGER.warning("Datamint configuration incomplete, cannot auto-configure MLflow")
        return False

    # Capture an explicitly configured tracking URI before setting env vars so
    # ``overwrite=False`` does not clobber it.
    explicit_tracking_uri: str | None = None
    if not overwrite:
        explicit_tracking_uri = _get_current_tracking_uri()

    if overwrite or not os.getenv('MLFLOW_TRACKING_TOKEN'):
        os.environ['MLFLOW_TRACKING_TOKEN'] = api_key
    if overwrite:
        os.environ['MLFLOW_TRACKING_URI'] = mlflow_uri
    elif not os.getenv('MLFLOW_TRACKING_URI'):
        os.environ['MLFLOW_TRACKING_URI'] = explicit_tracking_uri or mlflow_uri

    # MLflow's own request layer retries transient failures internally (default:
    # 120s timeout per attempt, 7 retries, exponential backoff)
    if overwrite or not os.getenv('MLFLOW_HTTP_REQUEST_TIMEOUT'):
        os.environ['MLFLOW_HTTP_REQUEST_TIMEOUT'] = '10'
    if overwrite or not os.getenv('MLFLOW_HTTP_REQUEST_MAX_RETRIES'):
        os.environ['MLFLOW_HTTP_REQUEST_MAX_RETRIES'] = '1'
    if overwrite or not os.getenv('MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR'):
        os.environ['MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR'] = '1'

    _LOGGER.debug(f'Final MLflow environment variables: MLFLOW_TRACKING_URI={os.getenv("MLFLOW_TRACKING_URI")}, MLFLOW_TRACKING_TOKEN={"***" if os.getenv("MLFLOW_TRACKING_TOKEN") is not None else None}')

    effective_uri = mlflow_uri if overwrite else (explicit_tracking_uri or os.getenv('MLFLOW_TRACKING_URI') or mlflow_uri)
    if set_mlflow and (overwrite or explicit_tracking_uri is None):
        import mlflow
        _LOGGER.debug(f"Setting MLflow tracking URI to: {effective_uri}")
        mlflow.set_tracking_uri(effective_uri)

    return True


def ensure_mlflow_configured() -> None:
    """
    Ensure MLflow environment is properly configured.
    Raises ValueError if configuration is incomplete.
    """
    if not setup_mlflow_environment():
        if not os.getenv('MLFLOW_TRACKING_URI'):
            raise ValueError(
                "MLflow environment not configured. Please either:\n"
                "1. Run 'datamint config --default-url <url>',  or\n"
                "2. Set DATAMINT_API_URL environment variable, or\n"
                "3. Manually set MLFLOW_TRACKING_URI environment variable"
            )
        if not os.getenv('MLFLOW_TRACKING_TOKEN'):
            raise ValueError(
                "MLflow environment not configured. Please either:\n"
                "1. Run 'datamint config', or\n"
                "2. Set DATAMINT_API_KEY environment variable, or\n"
                "3. Manually set MLFLOW_TRACKING_TOKEN environment variable"
            )
