import json
import logging
from typing import Literal, overload

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE

_LOGGER = logging.getLogger(__name__)


@overload
def resolve_project_id(project_id: str | None, *, required: Literal[True] = True) -> str: ...


@overload
def resolve_project_id(project_id: str | None, *, required: Literal[False]) -> str | None: ...


def resolve_project_id(project_id: str | None, *, required: bool = True) -> str | None:
    """Resolve the project ID from the provided value or active context.

    An explicit ``project_id`` always wins. Otherwise, the MLflow request
    workspace (``proj-<uuid>``) is preferred over the ambient active project,
    because scoped operations such as ``ModelsApi(project=...)`` set a
    ``WorkspaceContext`` without changing the process-wide active project.

    Args:
        project_id: Explicit project ID, or ``None`` to fall back to the active
            workspace or project context.
        required: If ``True`` (default), raise :class:`MlflowException` when no
            project scope can be resolved. If ``False``, return ``None`` instead.

    Raises:
        MlflowException: If ``required`` is ``True`` and no project scope can be resolved.
    """
    from mlflow.utils.workspace_context import get_request_workspace

    from datamint.mlflow.tracking.fluent import (
        PROJECT_WORKSPACE_PREFIX,
        get_active_project_id,
    )

    if project_id is None:
        workspace = get_request_workspace()
        if workspace and workspace.startswith(PROJECT_WORKSPACE_PREFIX):
            project_id = workspace.removeprefix(PROJECT_WORKSPACE_PREFIX)
        else:
            project_id = get_active_project_id()
        if not project_id:
            if not required:
                return None
            msg = ("No project_id provided and no active project found. "
                   "Please set the active project using `datamint.select_project()` "
                   "(or `datamint.mlflow.set_project()`) and "
                   "ensure it is called before `mlflow.set_experiment()` and `mlflow.start_run()`.")
            _LOGGER.error(msg)
            # print all exception stack trace
            raise MlflowException(
                message=msg,
                error_code=INVALID_PARAMETER_VALUE,
            )
    return project_id


def is_datamint_store_uri(store_uri: str, force_valid: bool = False) -> bool:
    """Return whether *store_uri* points at a Datamint MLflow backend.

    A plugin registered for the ``http``/``https`` schemes must not hijack an
    arbitrary upstream MLflow server. Detection is explicit: the dedicated
    ``datamint://`` scheme, Datamint production hosts, the MLflow URI derived
    from the configured Datamint API URL, or an explicit *force_valid*.
    """
    if force_valid:
        return True
    if store_uri.startswith('datamint://') or 'datamint.io' in store_uri:
        return True

    try:
        from datamint.mlflow.env_utils import _get_mlflowdatamint_uri

        configured_uri = _get_mlflowdatamint_uri()
    except Exception:
        configured_uri = None

    if configured_uri:
        return store_uri.rstrip('/') == configured_uri.rstrip('/')
    return False


def _inject_project_id_into_body(req_body: str, project_id: str) -> str:
    """Inject the project_id into a protobuf JSON request body, overwriting any existing value."""
    body = json.loads(req_body)
    body["project_id"] = project_id
    return json.dumps(body)


def add_active_project_id_if_absent(req_body: str) -> str:
    """Scope a serialized protobuf request body to the active Datamint project.

    Project scoping is expressed as an extra field on the request body. MLflow's
    protobuf messages do not declare this field, so it has to be spliced into the
    JSON produced by ``message_to_json``.

    A ``project_id`` already present in the body wins, so callers that resolve the
    project themselves (e.g. ``create_experiment(project_id=...)``) are not
    overridden. The active project is only looked up when the body is unscoped.

    Args:
        req_body: Serialized protobuf request body.

    Returns:
        The serialized request body, with ``project_id`` set when absent.

    Raises:
        MlflowException: If the body is unscoped and no project is active.
    """
    body = json.loads(req_body)
    if body.get("project_id") is not None:
        return req_body
    body["project_id"] = resolve_project_id(None)
    return json.dumps(body)
