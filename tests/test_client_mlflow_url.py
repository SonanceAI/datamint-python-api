"""Integration tests for the MLflow URL wiring in :class:`datamint.api.client.Api`.

These tests exercise ``Api.__init__`` directly with ``check_connection=False`` so
no network access is required; they assert that ``Api.mlflow_config`` receives the
URL derived by :func:`datamint.utils.urls.derive_mlflow_url` (with ``port`` left as
``None``) and that the API-URL fallback is used when derivation is impossible.
"""

import logging

import pytest

from datamint.api.client import Api

_API_KEY = "test-api-key"



def test_mlflow_config_derived_for_localhost_url(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Non-production (localhost) keeps the API host on the MLflow dev port and logs at DEBUG."""
    with caplog.at_level(logging.DEBUG, logger="datamint.api.client"):
        api = Api(server_url="http://localhost:3001", api_key=_API_KEY, check_connection=False)
    try:
        assert api.mlflow_config.server_url == "http://localhost:5000"
        assert api.mlflow_config.port is None
    finally:
        api.close()

    derived_records = [
        r for r in caplog.records if "Derived MLflow server URL" in r.getMessage()
    ]
    assert len(derived_records) == 1
    assert derived_records[0].levelno == logging.DEBUG


def test_mlflow_config_falls_back_and_warns_without_hostname(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A scheme-less/invalid URL cannot be derived from, so the API URL is reused."""
    with caplog.at_level(logging.WARNING, logger="datamint.api.client"):
        api = Api(server_url="not-a-url", api_key=_API_KEY, check_connection=False)
    try:
        assert api.mlflow_config.server_url == "not-a-url"
        assert api.mlflow_config.port is None
    finally:
        api.close()

    assert any(
        "Could not derive MLflow server URL" in record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    )