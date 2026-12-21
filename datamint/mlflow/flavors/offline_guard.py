"""Fail-fast offline inference guard and structured Rich panel logging.

Inference pods run with no network access and only receive ``LocalResource``
inputs. This module provides:

- :func:`offline_inference_guard` — a thread-safe, re-entrant context manager
  that blocks outbound non-loopback network connections (at the ``socket``
  level) and enables Datamint SDK / MLflow offline checks.
- :func:`log_offline_violation` — renders a clean, actionable Rich panel
  (auto-disabling ANSI colors in non-TTY pod logs) for any
  :class:`~datamint.exceptions.OfflineInferenceError`.
- Environment helpers for ``DATAMINT_INFERENCE_OFFLINE``.
"""

from __future__ import annotations

import contextlib
import contextvars
import inspect
import ipaddress
import logging
import os
import socket
import sys
import threading
from collections.abc import Generator
from io import StringIO
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from datamint.exceptions import OfflineInferenceError

_LOGGER = logging.getLogger(__name__)

OFFLINE_ENV_VAR = "DATAMINT_INFERENCE_OFFLINE"
POD_OFFLINE_ENV_DEFAULTS: dict[str, str] = {
    OFFLINE_ENV_VAR: "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
}

_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})

_GUARD_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar(
    "datamint_offline_guard_depth",
    default=0,
)
_GUARD_PHASE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "datamint_offline_guard_phase",
    default=None,
)

_PATCH_LOCK = threading.RLock()
_PATCH_REFCOUNT = 0
_ORIG_CONNECT: Any = None
_ORIG_CONNECT_EX: Any = None
_ORIG_CREATE_CONNECTION: Any = None
_ORIG_GETADDRINFO: Any = None

# Path fragments skipped when locating the model/user frame that triggered a violation.
_INTERNAL_FRAME_MARKERS: tuple[str, ...] = (
    "/datamint/mlflow/flavors/offline_guard.py",
    "/datamint/mlflow/flavors/model.py",
    "/datamint/mlflow/flavors/model_loader.py",
    "/datamint/mlflow/flavors/prediction_router.py",
    "/datamint/mlflow/flavors/validation.py",
    "/datamint/entities/resource.py",
    "/datamint/api/",
    "/socket.py",
    "/contextlib.py",
    "/urllib/",
    "/http/",
    "/ssl.py",
    "/httpx/",
    "/httpcore/",
    "/requests/",
    "/urllib3/",
    "/aiohttp/",
    "/huggingface_hub/",
    "/mlflow/",
)


def is_pod_offline_env() -> bool:
    """Return True if ``DATAMINT_INFERENCE_OFFLINE`` is enabled in the environment."""
    value = os.environ.get(OFFLINE_ENV_VAR, "")
    return value.strip().lower() in _TRUTHY_ENV_VALUES


def is_offline_guard_active() -> bool:
    """Return True if the current execution context is inside :func:`offline_inference_guard`."""
    return _GUARD_DEPTH.get() > 0


def current_offline_phase() -> str | None:
    """Return the active guard phase (e.g. ``'predict'``, ``'load_context'``, ``'validate'``)."""
    return _GUARD_PHASE.get()


def configure_pod_offline_env() -> None:
    """Ensure standard offline environment variables are set for inference pods."""
    for key, value in POD_OFFLINE_ENV_DEFAULTS.items():
        os.environ.setdefault(key, value)


def find_caller_location() -> str | None:
    """Return ``file:line in func()`` for the first non-internal stack frame."""
    stack = inspect.stack()
    try:
        for frame_info in stack[1:]:
            filename = frame_info.filename.replace("\\", "/")
            if filename.startswith("<") and filename.endswith(">"):
                continue
            if any(marker in filename for marker in _INTERNAL_FRAME_MARKERS):
                continue
            display_path = _shorten_path(filename)
            return f"{display_path}:{frame_info.lineno} in {frame_info.function}()"
    finally:
        del stack
    return None


def _shorten_path(filepath: str) -> str:
    try:
        rel = Path(filepath).resolve().relative_to(Path.cwd().resolve())
        return str(rel)
    except Exception:
        parts = Path(filepath).parts
        return "/".join(parts[-2:]) if len(parts) >= 2 else filepath


def _is_allowed_host(host: str | None) -> bool:
    if host is None:
        return True
    cleaned = host.strip().lower()
    if cleaned in ("", "localhost", "127.0.0.1", "::1", "0.0.0.0", "::"):
        return True
    # Strip IPv6 zone index (e.g. fe80::1%eth0)
    ip_candidate = cleaned.split("%", 1)[0]
    try:
        ip_obj = ipaddress.ip_address(ip_candidate)
        return ip_obj.is_loopback or ip_obj.is_unspecified
    except ValueError:
        return False


def _is_allowed_address(address: Any, family: int | None = None) -> bool:
    if family is not None and family not in (socket.AF_INET, socket.AF_INET6):
        return True
    if isinstance(address, (tuple, list)) and len(address) >= 1:
        host = address[0]
        if isinstance(host, bytes):
            host = host.decode("utf-8", errors="ignore")
        return _is_allowed_host(str(host) if host is not None else None)
    # Non-tuple addresses (e.g. AF_UNIX string/bytes paths) are local IPC.
    return True


def _network_hint_for_host(host: str) -> str:
    lower = host.lower()
    if "huggingface.co" in lower or "hf.co" in lower:
        return (
            "Bundle HuggingFace weights/configs inside the MLflow model artifacts "
            "and load with local_files_only=True instead of downloading at inference time."
        )
    if any(domain in lower for domain in ("pytorch.org", "github.com", "githubusercontent.com")):
        return (
            "Save pretrained weights inside the MLflow model (avoid pretrained=True or "
            "torch.hub downloads at serve time)."
        )
    return (
        "Inference pods have no network access. Bundle all required weights, configs, "
        "and files inside the MLflow model before deploying."
    )


def _format_target(host: Any, port: Any = None) -> str:
    if port is not None and port != "":
        return f"{host}:{port}"
    return str(host)


def _raise_network_error(operation: str, host: Any, port: Any = None) -> None:
    host_str = host.decode("utf-8", errors="ignore") if isinstance(host, bytes) else str(host)
    target = _format_target(host_str, port)
    raise OfflineInferenceError(
        violation_type="Outbound Network Blocked",
        attempted=f"{operation} -> {target}",
        hint=_network_hint_for_host(host_str),
        caller=find_caller_location(),
    )


def _guarded_connect(self: socket.socket, address: Any) -> Any:
    if is_offline_guard_active() and not _is_allowed_address(address, self.family):
        host = address[0] if isinstance(address, (tuple, list)) and len(address) >= 1 else address
        port = address[1] if isinstance(address, (tuple, list)) and len(address) >= 2 else None
        _raise_network_error("TCP/UDP connect", host, port)
    return _ORIG_CONNECT(self, address)


def _guarded_connect_ex(self: socket.socket, address: Any) -> Any:
    if is_offline_guard_active() and not _is_allowed_address(address, self.family):
        host = address[0] if isinstance(address, (tuple, list)) and len(address) >= 1 else address
        port = address[1] if isinstance(address, (tuple, list)) and len(address) >= 2 else None
        _raise_network_error("TCP/UDP connect_ex", host, port)
    return _ORIG_CONNECT_EX(self, address)


def _guarded_create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
    if is_offline_guard_active() and not _is_allowed_address(address, socket.AF_INET):
        host = address[0] if isinstance(address, (tuple, list)) and len(address) >= 1 else address
        port = address[1] if isinstance(address, (tuple, list)) and len(address) >= 2 else None
        _raise_network_error("socket.create_connection", host, port)
    return _ORIG_CREATE_CONNECTION(address, *args, **kwargs)


def _guarded_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
    if is_offline_guard_active():
        host_str = host.decode("utf-8", errors="ignore") if isinstance(host, bytes) else host
        if host_str is not None and not _is_allowed_host(str(host_str)):
            _raise_network_error("DNS lookup (getaddrinfo)", host_str, port)
    return _ORIG_GETADDRINFO(host, port, *args, **kwargs)


def _acquire_socket_patch() -> None:
    global _PATCH_REFCOUNT, _ORIG_CONNECT, _ORIG_CONNECT_EX, _ORIG_CREATE_CONNECTION, _ORIG_GETADDRINFO
    with _PATCH_LOCK:
        if _PATCH_REFCOUNT == 0:
            _ORIG_CONNECT = socket.socket.connect
            _ORIG_CONNECT_EX = socket.socket.connect_ex
            _ORIG_CREATE_CONNECTION = socket.create_connection
            _ORIG_GETADDRINFO = socket.getaddrinfo
            socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
            socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]
            socket.create_connection = _guarded_create_connection  # type: ignore[assignment]
            socket.getaddrinfo = _guarded_getaddrinfo  # type: ignore[assignment]
        _PATCH_REFCOUNT += 1


def _release_socket_patch() -> None:
    global _PATCH_REFCOUNT
    with _PATCH_LOCK:
        if _PATCH_REFCOUNT <= 0:
            return
        _PATCH_REFCOUNT -= 1
        if _PATCH_REFCOUNT == 0:
            socket.socket.connect = _ORIG_CONNECT  # type: ignore[method-assign]
            socket.socket.connect_ex = _ORIG_CONNECT_EX  # type: ignore[method-assign]
            socket.create_connection = _ORIG_CREATE_CONNECTION  # type: ignore[assignment]
            socket.getaddrinfo = _ORIG_GETADDRINFO  # type: ignore[assignment]


def format_offline_violation(err: OfflineInferenceError, *, force_color: bool | None = None) -> str:
    """Format an :class:`OfflineInferenceError` as a structured Rich panel string."""
    is_tty = force_color if force_color is not None else bool(getattr(sys.stderr, "isatty", lambda: False)())

    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold yellow" if is_tty else "", no_wrap=True)
    table.add_column(overflow="fold")

    table.add_row("Violation", err.violation_type)
    table.add_row("Attempted", err.attempted)
    if err.caller:
        table.add_row("Location", err.caller)
    table.add_row("How to fix", err.hint)

    phase = current_offline_phase()
    title = (
        f"Offline Inference Guard ({phase}) — Fail Fast"
        if phase
        else "Offline Inference Guard — Fail Fast"
    )
    panel = Panel(
        table,
        title=title,
        title_align="left",
        border_style="red" if is_tty else "",
        expand=False,
    )

    buf = StringIO()
    console = Console(
        file=buf,
        force_terminal=is_tty,
        no_color=not is_tty,
        width=100,
        legacy_windows=False,
    )
    console.print(panel)
    return buf.getvalue().rstrip()


def log_offline_violation(
    err: OfflineInferenceError,
    *,
    logger: logging.Logger | None = None,
) -> str:
    """Emit the pretty Rich panel for *err* once via *logger* and return the rendered text."""
    if getattr(err, "_logged", False):
        return ""
    rendered = format_offline_violation(err)
    (logger or _LOGGER).error("\n%s", rendered)
    err._logged = True
    return rendered


@contextlib.contextmanager
def offline_inference_guard(
    *,
    phase: str | None = None,
    log_violations: bool = True,
) -> Generator[None, None, None]:
    """Enforce pod-like offline inference constraints inside a ``with`` block.

    Blocks outbound non-loopback network connections (while keeping loopback
    and Unix sockets open for MLflow serving), blocks Datamint API calls,
    rejects unbundled linked model URIs, and emits a structured Rich panel on
    any :class:`~datamint.exceptions.OfflineInferenceError`.

    Thread-safe and re-entrant.
    """
    _acquire_socket_patch()
    depth_token = _GUARD_DEPTH.set(_GUARD_DEPTH.get() + 1)
    phase_token = _GUARD_PHASE.set(phase if phase is not None else _GUARD_PHASE.get())
    try:
        yield
    except OfflineInferenceError as err:
        if log_violations:
            log_offline_violation(err)
        raise
    finally:
        _GUARD_PHASE.reset(phase_token)
        _GUARD_DEPTH.reset(depth_token)
        _release_socket_patch()
