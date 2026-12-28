"""API handler for model deployment endpoints."""
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable, Generator
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import httpx

from datamint.configs import DEFAULT_DEPLOY_MODEL_ALIAS
from datamint.entities.buildlog import BuildLogs
from datamint.entities.deployjob import DeployJob
from datamint.exceptions import (
    DefaultProjectNotSetError,
    ItemNotFoundError,
    JobTimeoutError,
    ResourceNotFoundError,
    ValidationError,
)

from ..entity_base_api import ApiConfig, EntityBaseApi

if TYPE_CHECKING:
    from datamint.entities.project import Project

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES = frozenset({'completed', 'failed', 'cancelled', 'error'})

#: SSE event name carrying a single new build-log line
_LOG_EVENT = 'log'
#: SSE event name signalling that the log stream was closed by the server
#: (job completed/failed/cancelled, job not found or timeout).
_STREAM_END_EVENT = 'end'

def _sync_job_from(target: DeployJob, source: DeployJob) -> None:
    """Copy validated fields from *source* onto *target* in-place."""
    for field_name in type(target).model_fields:
        setattr(target, field_name, getattr(source, field_name))


def _apply_event_to_job(job: DeployJob, event: dict[str, Any]) -> None:
    """Apply a partial SSE event dict to *job* in-place, running Pydantic validators."""
    normalized = dict(event)
    if 'job_id' in normalized and 'id' not in normalized:
        normalized['id'] = normalized.pop('job_id')

    fields = type(job).model_fields
    relevant = {k: v for k, v in normalized.items() if k in fields}
    if not relevant:
        return

    merged = {**job.model_dump(), **relevant}
    try:
        validated = type(job).model_validate(merged)
    except Exception:
        base = job.model_dump()
        for key, value in relevant.items():
            try:
                candidate = type(job).model_validate({**base, key: value})
                coerced = getattr(candidate, key)
                setattr(job, key, coerced)
                base[key] = coerced
            except Exception:
                pass
        return

    for key in relevant:
        setattr(job, key, getattr(validated, key))


class DeployModelApi(EntityBaseApi[DeployJob]):
    """API handler for model deployment endpoints.

    The deployment server scopes most of these endpoints to a project: it
    requires ``project_id`` (a canonical UUID) or ``project_name`` in the JSON
    body of ``start`` and in the query string of the image-inspection
    endpoints. This handler resolves that scope automatically, in this order:

    1. an explicit ``project=`` argument,
    2. the session's active project (set via :func:`datamint.select_project`,
       :func:`datamint.mlflow.set_project`, ``DATAMINT_PROJECT_ID``, or
       ``DATAMINT_PROJECT_NAME``),
    3. the session's default project hint (from :func:`datamint.select_project`
       when MLflow setup was skipped).

    Methods that take no ``project`` argument (:meth:`__init__` aside) accept
    one so callers can override the ambient scope per call.
    """

    def __init__(self,
                 config: ApiConfig,
                 client: httpx.Client | None = None) -> None:
        super().__init__(config, DeployJob, 'datamint/api/v1/deploy-model', client)

    @staticmethod
    def _canonical_uuid(value: str) -> str | None:
        """Return *value* as a canonical UUID string, or ``None`` if it is not one.

        The server rejects non-canonical IDs because two spellings of the same
        UUID would address two distinct MLflow workspaces.
        """
        try:
            return str(uuid.UUID(str(value)))
        except (ValueError, AttributeError, TypeError):
            return None

    def _project_scope(self, project: 'Project | str | None' = None) -> dict[str, str]:
        """Build the project-scoping keys for a request body or query string.

        Args:
            project: Explicit project (name, ID or ``Project``) overriding the
                ambient scope.

        Returns:
            ``{'project_id': <uuid>}``, ``{'project_name': <name>}``, or ``{}``
            when no project can be determined locally.
        """
        if project is not None:
            if isinstance(project, str):
                canonical = self._canonical_uuid(project)
                return {'project_id': canonical} if canonical else {'project_name': project}
            return {'project_id': self._canonical_uuid(project.id) or project.id}

        # Imported lazily: both modules import `datamint.Api`, which imports this one.
        from datamint.mlflow.tracking.fluent import get_active_project_id, get_active_project_name

        active_id = get_active_project_id()
        if active_id is not None:
            canonical = self._canonical_uuid(active_id)
            if canonical is not None:
                return {'project_id': canonical}

        active_name = get_active_project_name()
        if active_name is not None:
            return {'project_name': active_name}

        from datamint.default_project import get_default_project_hint

        hint = get_default_project_hint()
        if hint is not None:
            canonical = self._canonical_uuid(hint)
            return {'project_id': canonical} if canonical else {'project_name': hint}

        return {}

    @staticmethod
    def _raise_if_project_scope_missing(error: Exception) -> None:
        """Re-raise *error* as :class:`DefaultProjectNotSetError` when the server
        rejected the request for lacking a project scope.

        The server's 400 is accurate but silent about how to fix it, so it is
        rewritten into the actionable error the rest of the SDK uses for
        "you never told me which project".
        """
        if 'project-scoped' not in str(error).lower():
            return
        raise DefaultProjectNotSetError() from error

    def _scoped_request(self, method: str, endpoint: str, *, project: 'Project | str | None',
                        in_query: bool, **kwargs) -> httpx.Response:
        """Issue a project-scoped request, translating a missing-scope 400.

        Args:
            method: HTTP method.
            endpoint: Endpoint path.
            project: Explicit project overriding the ambient scope.
            in_query: Send the scope in the query string instead of the JSON body.
            **kwargs: Forwarded to :meth:`_make_request`.
        """
        scope = self._project_scope(project)
        if in_query:
            params = dict(kwargs.pop('params', None) or {})
            for key, value in scope.items():
                params.setdefault(key, value)
            kwargs['params'] = params
        else:
            payload = dict(kwargs.pop('json', None) or {})
            for key, value in scope.items():
                payload.setdefault(key, value)
            kwargs['json'] = payload
        try:
            return self._make_request(method, endpoint, **kwargs)
        except ValidationError as e:
            self._raise_if_project_scope_missing(e)
            raise

    def get_by_id(self, entity_id: str) -> DeployJob:
        """Get deployment job status by ID."""
        try:
            response = self._make_request('GET', f'/{self.endpoint_base}/status/{entity_id}')
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise ItemNotFoundError('DeployJob', {'id': entity_id}) from e
            raise
        except ResourceNotFoundError as e:
            e.set_params('DeployJob', {'id': entity_id})
            raise
        except ValidationError as e:
            if e.__cause__ is not None and self.get_status_code(e.__cause__) == 404:
                raise ItemNotFoundError('DeployJob', {'id': entity_id}) from e
            raise
        data = response.json()
        if 'job_id' in data:
            data['id'] = data.pop('job_id')
        self._validate_uuid(data['id'])
        return self._init_entity_obj(**data)

    def _iter_status_events(
        self,
        job_id_str: str,
        *,
        read_timeout: float | None = None,
        deadline: float | None = None,
        timeout_seconds: float | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        timeout = self._build_stream_timeout(read_timeout)
        with self._stream_request(
            'GET',
            f'/{self.endpoint_base}/status/{job_id_str}/stream',
            timeout=timeout,
        ) as resp:
            for line in resp.iter_lines():
                if deadline is not None and time.monotonic() >= deadline:
                    raise JobTimeoutError(
                        f"Deployment job {job_id_str} did not finish within {timeout_seconds}s"
                    )
                if line.startswith('data:'):
                    payload = line[len('data:'):].strip()
                    if payload:
                        yield json.loads(payload)

    def stream_status(self,
                      job: str | DeployJob | None = None,
                      *,
                      read_timeout: float | None = None) -> Generator[dict[str, Any], None, None]:
        """Stream status updates for a deployment job via Server-Sent Events.

        Yields dictionaries parsed from SSE ``data:`` lines until the
        stream is closed by the server.

        Args:
            job: The job ID string or ``DeployJob`` instance.
            read_timeout: Idle read timeout in seconds. Defaults to ``None``
                (no idle read timeout).

        Yields:
            Parsed JSON dictionaries for each SSE event.
        """
        if job is None:
            raise TypeError("stream_status() missing required argument: 'job'")
        job_id_str = self._entid(job)

        yield from self._iter_status_events(job_id_str, read_timeout=read_timeout)

    def wait(
        self,
        job: str | DeployJob,
        *,
        on_status: Callable[[DeployJob], None] | None = None,
        on_log: Callable[[str], None] | None = None,
        poll_interval: float = 2.0,
        timeout: float | None = 1800,
    ) -> None:
        """Block until a deployment job reaches a terminal state.

        First attempts to follow the SSE stream. If the stream is
        unavailable or drops early the method falls back to polling
        ``get_by_id`` at *poll_interval* seconds.

        Args:
            job: Job ID string or ``DeployJob`` entity. In-place updates to the provided ``DeployJob`` are made on every status change.
            on_status: Optional callback invoked with an updated
                ``DeployJob`` each time a status update is received.
            on_log: Optional callback invoked with each new build-log
                line as it streams in. The callback is invoked from a
                background thread, so it must be thread-safe.
            poll_interval: Seconds between polls when falling back to
                polling mode. Default ``2.0``.
            timeout: Maximum seconds to wait. ``None`` means wait
                indefinitely. Raises ``TimeoutError`` on expiry.

        Raises:
            TimeoutError: If *timeout* is set and the job has not
                finished within that duration.
        """
        job_id = self._entid(job)
        deadline = (time.monotonic() + timeout) if timeout is not None else None

        def _remaining_timeout() -> float | None:
            if deadline is None:
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise JobTimeoutError(f"Deployment job {job_id} did not finish within {timeout}s")
            return remaining

        def _check_timeout() -> None:
            _remaining_timeout()

        _check_timeout()

        def _sync_and_notify_snapshot(snapshot: DeployJob) -> None:
            if isinstance(job, DeployJob):
                _sync_job_from(job, snapshot)
                if on_status is not None:
                    on_status(job)
            elif on_status is not None:
                on_status(snapshot)

        def _notify_event(event: dict) -> None:
            if isinstance(job, DeployJob):
                _apply_event_to_job(job, event)
                if on_status is not None:
                    on_status(job)
            elif on_status is not None:
                on_status(self.get_by_id(job_id))

        # --- Background build-log streaming (best effort) ---
        stop_logs = threading.Event()
        resp_lock = threading.Lock()
        active_log_resp: list[httpx.Response | None] = [None]
        log_thread: threading.Thread | None = None
        if on_log is not None:
            def _register_log_resp(resp: httpx.Response | None) -> bool:
                with resp_lock:
                    active_log_resp[0] = resp
                    return not stop_logs.is_set()

            def _consume_logs() -> None:
                try:
                    for event in self._iter_log_events(
                        job_id,
                        read_timeout=None,
                        on_response=_register_log_resp,
                    ):
                        if stop_logs.is_set():
                            break
                        if event.get('event') != _LOG_EVENT:
                            continue
                        line = event.get('line', event.get('log'))
                        if line is not None:
                            on_log(str(line))
                except Exception as e:
                    logger.debug(f"Build-log stream ended or failed: {e}")

            log_thread = threading.Thread(target=_consume_logs,
                                          daemon=True,
                                          name=f'deploy-build-logs-{job_id}')
            log_thread.start()

        try:
            # --- Try SSE stream first ---
            sse_stream = self._iter_status_events(
                job_id,
                read_timeout=_remaining_timeout(),
                deadline=deadline,
                timeout_seconds=timeout,
            )
            try:
                while True:
                    try:
                        event = next(sse_stream)
                    except StopIteration:
                        break
                    except JobTimeoutError:
                        raise
                    except Exception as e:
                        _check_timeout()
                        logger.warning(f"SSE stream ended or failed ({e}); falling back to polling")
                        break

                    _check_timeout()
                    status_lower = (event.get('status') or '').lower()
                    if status_lower in _TERMINAL_STATUSES:
                        final_job = self.get_by_id(job_id)
                        _sync_and_notify_snapshot(final_job)
                        return
                    _notify_event(event)
            finally:
                sse_stream.close()

            # --- Polling fallback ---
            while True:
                _check_timeout()
                current_job = self.get_by_id(job_id)
                _sync_and_notify_snapshot(current_job)
                if (current_job.status or '').lower() in _TERMINAL_STATUSES:
                    return
                remaining = _remaining_timeout()
                time.sleep(poll_interval if remaining is None else min(poll_interval, remaining))
        finally:
            stop_logs.set()
            with resp_lock:
                resp_to_close = active_log_resp[0]
            if resp_to_close is not None:
                try:
                    resp_to_close.close()
                except Exception:
                    pass
            if log_thread is not None:
                # The server closes the log stream when the job reaches a
                # terminal state, so the thread normally ends on its own.
                log_thread.join(timeout=5.0)

    def start(self,
              model_name: str,
              model_version: int | None = None,
              model_alias: str | None = None,
              image_name: str | None = None,
              with_gpu: bool = False,
              convert_to_onnx: bool = False,
              input_shape: list[int] | None = None,
              project: 'Project | str | None' = None) -> DeployJob:
        """Start a new deployment job.

        The server requires the model's project, so the request is scoped to
        ``project`` when given, otherwise to the session's active project (see
        :func:`datamint.mlflow.set_project`).

        Args:
            model_name: Name of the registered model to deploy.
            model_version: Specific model version number.
            model_alias: Model alias (e.g. ``'latest'``). Mutually exclusive
                with ``model_version``.
            image_name: Override the image name the model is built into.
            with_gpu: Whether the deployment needs a GPU.
            convert_to_onnx: Whether to convert the model to ONNX when building.
            input_shape: Static input shape for the ONNX conversion.
            project: Project (name, ID, or :class:`~datamint.entities.project.Project`)
                the model is registered under. Defaults to the active project.

        Returns:
            The created :class:`~datamint.entities.deployjob.DeployJob`.

        Raises:
            DefaultProjectNotSetError: If no project scope can be resolved.
        """
        payload = {
            "model_name": model_name,
            "model_version": model_version,
            "model_alias": model_alias,
            "image_name": image_name,
            "with_gpu": with_gpu,
            "convert_to_onnx": convert_to_onnx,
            "input_shape": input_shape
        }
        # Remove None values
        payload = {k: v for k, v in payload.items() if v is not None}

        response = self._scoped_request('POST', f'/{self.endpoint_base}/start',
                                        project=project, in_query=False, json=payload)
        data = response.json()
        return self.get_by_id(data['job_id'])

    def cancel(self, job: str | DeployJob) -> bool:
        """Cancel a deployment job."""
        job_id = self._entid(job)
        response = self._make_request('POST', f'/{self.endpoint_base}/cancel/{job_id}')
        return response.json().get('success', False)

    def list_active_jobs(self) -> dict:
        """List active deployment jobs count."""
        response = self._make_request('GET', f'/{self.endpoint_base}/jobs')
        return response.json()

    def list_images(self,
                    model_name: str | None = None,
                    project: 'Project | str | None' = None) -> list[dict]:
        """List deployed model images.

        Args:
            model_name: Restrict the listing to this model.
            project: Project scope. Defaults to the active project.

        Raises:
            DefaultProjectNotSetError: If no project scope can be resolved.
        """
        params = {}
        if model_name:
            params['model_name'] = model_name
        response = self._scoped_request('GET', f'/{self.endpoint_base}/images',
                                        project=project, in_query=True, params=params)
        return response.json()

    def remove_image(self,
                     model_name: str,
                     tag: str | None = None,
                     project: 'Project | str | None' = None) -> dict:
        """Remove a deployed model image.

        Args:
            model_name: Name of the model whose image should be removed.
            tag: Specific image tag to remove. Removes all tags when omitted.
            project: Project scope. Defaults to the active project.

        Raises:
            DefaultProjectNotSetError: If no project scope can be resolved.
        """
        params = {}
        if tag:
            params['tag'] = tag
        encoded_name = quote(model_name, safe='')
        response = self._scoped_request('DELETE', f'/{self.endpoint_base}/image/{encoded_name}',
                                        project=project, in_query=True, params=params)
        return response.json()

    def image_exists(self,
                     model_name: str,
                     tag: str = DEFAULT_DEPLOY_MODEL_ALIAS,
                     project: 'Project | str | None' = None) -> bool:
        """Check if a model image exists.

        Args:
            model_name: Name of the registered model.
            tag: Image tag to look for.
            project: Project scope. Defaults to the active project.

        Raises:
            DefaultProjectNotSetError: If no project scope can be resolved.
        """
        params = {'tag': tag}
        encoded_name = quote(model_name, safe='')
        response = self._scoped_request('GET', f'/{self.endpoint_base}/image/{encoded_name}/exists',
                                        project=project, in_query=True, params=params)
        return response.json().get('exists', False)

    # ------------------------------------------------------------------
    # Build logs
    # ------------------------------------------------------------------

    def _logs_path(self, job_id: str, add_path: str = '') -> str:
        """Build the request path for a build job's log endpoints."""
        path = f'/{self.endpoint_base}/logs/{job_id}'
        if add_path:
            path += f'/{add_path.strip("/")}'
        return path

    def _raise_if_not_found(self, e: Exception, job_id: str) -> None:
        """Re-raise as :class:`ItemNotFoundError` if *e* stems from a 404 response.

        ``BaseApi._make_request`` converts 404s into ``ValidationError`` or a
        bare ``ItemNotFoundError('unknown', {})`` depending on the response
        body, so this helper normalizes both cases. Errors that do not stem
        from a 404 are left untouched (the caller re-raises them as-is).
        """
        if isinstance(e, ItemNotFoundError):
            raise ItemNotFoundError('deploy-model', {'job_id': job_id}) from e
        if isinstance(e, ValidationError):
            cause = e.__cause__
            if isinstance(cause, httpx.HTTPStatusError) and cause.response.status_code == 404:
                raise ItemNotFoundError('deploy-model', {'job_id': job_id}) from e

    def get_logs(self,
                 job: str | DeployJob,
                 *,
                 tail: int = 2000,
                 since: str | None = None) -> BuildLogs:
        """Fetch the build logs of a Docker build (deployment) job.

        Logs are read from the server's real-time in-memory buffer while the
        job is running, otherwise from the persisted DB snapshot (see
        :attr:`BuildLogs.log_source`). Only the job owner (per customer) can
        read them.

        Args:
            job: Job ID string or ``DeployJob`` entity.
            tail: Maximum number of log lines to return (server-enforced max 5000).
            since: Only return lines logged at/after this ISO-8601 timestamp.

        Returns:
            A :class:`BuildLogs` entity with the job metadata and log lines.

        Raises:
            ValueError: If the job ID is not a valid UUID.
            ItemNotFoundError: If the job does not exist.
            httpx.HTTPStatusError: If the server returns another error status.
        """
        job_id = self._entid(job)
        self._validate_uuid(job_id)
        params: dict[str, Any] = {'tail': tail}
        if since is not None:
            params['since'] = since
        try:
            response = self._make_request('GET', self._logs_path(job_id), params=params)
        except (ItemNotFoundError, ValidationError) as e:
            self._raise_if_not_found(e, job_id)
            raise
        build_logs = BuildLogs(**response.json())
        build_logs._api = self
        return build_logs

    @staticmethod
    def _parse_log_event(payload: str, sse_event_name: str | None) -> dict[str, Any]:
        """Parse an SSE ``data:`` payload into a normalized event dict.

        Standard SSE framing carries the event name on ``event:`` lines; the
        DataMint server also embeds it inside the JSON payload, so both are
        honored (the payload value takes precedence).
        """
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            # Bare-text payload: treat the whole line as a log line
            event = {'line': payload}
        if not isinstance(event, dict):
            # Non-object JSON payload: treat it as a log line
            event = {'line': str(event)}
        if 'event' not in event:
            event['event'] = sse_event_name or _LOG_EVENT
        return event

    def _iter_log_events(
        self,
        job_id: str,
        *,
        interval: float = 2.0,
        read_timeout: float | None = None,
        on_response: Callable[[httpx.Response | None], bool] | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        self._validate_uuid(job_id)
        params: dict[str, Any] = {'interval': interval}
        timeout = self._build_stream_timeout(read_timeout)
        try:
            with self._stream_request(
                'GET',
                self._logs_path(job_id, 'stream'),
                params=params,
                timeout=timeout,
            ) as resp:
                if on_response is not None and not on_response(resp):
                    return
                try:
                    sse_event_name: str | None = None
                    for line in resp.iter_lines():
                        if line == '':
                            sse_event_name = None
                            continue
                        if line.startswith('event:'):
                            sse_event_name = line[len('event:'):].strip()
                            continue
                        if not line.startswith('data:'):
                            continue
                        payload = line[len('data:'):].strip()
                        current_event_name = sse_event_name
                        sse_event_name = None
                        if not payload:
                            continue
                        event = self._parse_log_event(payload, current_event_name)
                        if event.get('event') == _STREAM_END_EVENT:
                            return
                        yield event
                finally:
                    if on_response is not None:
                        on_response(None)
        except (ItemNotFoundError, ValidationError) as e:
            cause = e.__cause__
            if isinstance(e, ItemNotFoundError) or (
                isinstance(cause, httpx.HTTPStatusError)
                and cause.response.status_code == 404
            ):
                raise ItemNotFoundError('deploy-model', {'job_id': job_id}) from e
            raise

    def stream_log_events(self,
                          job: str | DeployJob,
                          *,
                          interval: float = 2.0,
                          read_timeout: float | None = None) -> Generator[dict[str, Any], None, None]:
        """Stream build-log SSE events for a Docker build job.

        This is the low-level variant of :meth:`stream_logs`: it yields the
        raw parsed event dictionaries so consumers can react to the
        ``start`` metadata event (job metadata) as well.

        The generator ends when the server closes the stream with the
        ``end`` event (job completed/failed/cancelled, job not found or
        max stream duration reached).

        Args:
            job: Job ID string or ``DeployJob`` entity.
            interval: Seconds between server-side log polls for archived
                (DB-only) jobs (0.5 to 10.0).
            read_timeout: Idle read timeout in seconds. Defaults to ``None``
                (no idle read timeout).

        Yields:
            Event dictionaries with at least an ``'event'`` key
            (``'start'``, ``'log'`` or ``'end'``). For ``'log'`` events the
            line is available under ``'line'`` (or ``'log'``).

        Raises:
            ValueError: If the job ID is not a valid UUID.
            ItemNotFoundError: If the job does not exist.
            httpx.HTTPStatusError: If the server returns another error status.
        """
        job_id = self._entid(job)
        yield from self._iter_log_events(job_id, interval=interval, read_timeout=read_timeout)

    def stream_logs(self,
                    job: str | DeployJob,
                    *,
                    interval: float = 2.0,
                    read_timeout: float | None = None) -> Generator[str, None, None]:
        """Stream new build-log lines of a Docker build job via SSE.

        Convenience wrapper over :meth:`stream_log_events` that yields only
        the ``log`` events as plain strings. The generator ends when the
        server closes the stream with the ``end`` event (job completed/
        failed/cancelled, job not found or max stream duration reached).

        Args:
            job: Job ID string or ``DeployJob`` entity.
            interval: Seconds between server-side log polls for archived
                (DB-only) jobs (0.5 to 10.0).
            read_timeout: Idle read timeout in seconds. Defaults to ``None``
                (no idle read timeout).

        Yields:
            Each new build-log line as a string.

        Raises:
            ValueError: If the job ID is not a valid UUID.
            ItemNotFoundError: If the job does not exist.
            httpx.HTTPStatusError: If the server returns another error status.
        """
        for event in self.stream_log_events(job, interval=interval, read_timeout=read_timeout):
            if event.get('event') != _LOG_EVENT:
                continue
            line = event.get('line', event.get('log'))
            if line is not None:
                yield str(line)

