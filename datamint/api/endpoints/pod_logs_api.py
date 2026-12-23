"""API handler for serving-pod log endpoints (MLflow DataMint server)."""
import json
import logging
from collections.abc import Generator
from typing import Any
from urllib.parse import quote

import httpx

from datamint.entities.pod import ModelPodLogs, PodSummary
from datamint.exceptions import ItemNotFoundError, ValidationError

from ..entity_base_api import ApiConfig, EntityBaseApi

logger = logging.getLogger(__name__)

#: SSE event name signalling that the stream was closed by the server
#: (pod removed or max stream duration reached).
_STREAM_END_EVENT = 'end'


class PodLogsApi(EntityBaseApi[ModelPodLogs]):
    """API handler for serving-pod log endpoints.

    Provides access to recent logs of the Podman pod serving a deployed
    model, listing of the pods serving a model, and live log streaming
    via Server-Sent Events (SSE).

    Note:
        Logs are only available while the pod exists (stopped pods
        included); removed pods lose their logs.
    """

    def __init__(self,
                 config: ApiConfig,
                 client: httpx.Client | None = None) -> None:
        super().__init__(config, ModelPodLogs, 'datamint/api/v1/pod-logs', client)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _pod_path(self, model_name: str, add_path: str = '') -> str:
        """Build the request path for a model's pod endpoints.

        Unlike other entity endpoints, pods are keyed by model name
        (not a UUID), so plain ``_make_request`` is used instead of the
        UUID-validating entity request helpers.
        """
        path = f'/{self.endpoint_base}/{quote(model_name, safe="")}'
        if add_path:
            path += f'/{add_path.strip("/")}'
        return path

    def _raise_if_not_found(self, e: Exception, model_name: str, tag: str | None) -> None:
        """Re-raise as :class:`ItemNotFoundError` if *e* stems from a 404 response.

        ``BaseApi._make_request`` converts 404s into ``ValidationError`` or a
        bare ``ItemNotFoundError('unknown', {})`` depending on the response
        body, so this helper normalizes both cases. Errors that do not stem
        from a 404 are left untouched (the caller re-raises them as-is).
        """
        err_params: dict[str, Any] = {'model_name': model_name}
        if tag is not None:
            err_params['tag'] = tag
        if isinstance(e, ItemNotFoundError):
            raise ItemNotFoundError('pod-logs', err_params) from e
        if isinstance(e, ValidationError):
            cause = e.__cause__
            if isinstance(cause, httpx.HTTPStatusError) and cause.response.status_code == 404:
                raise ItemNotFoundError('pod-logs', err_params) from e

    # ------------------------------------------------------------------
    # Endpoints
    # ------------------------------------------------------------------

    def get_logs(self,
                 model_name: str,
                 *,
                 tag: str | None = None,
                 tail: int = 200,
                 since: str | None = None) -> ModelPodLogs:
        """Fetch recent logs from the pod serving *model_name*.

        Args:
            model_name: Name of the registered (deployed) model.
            tag: Optional image tag of the model pod (e.g. ``'champion'``).
                When omitted, the server defaults to the highest deployed version.
            tail: Maximum number of log lines to return (server-enforced max 5000).
            since: Only return logs after this ISO-8601 timestamp.

        Returns:
            A :class:`ModelPodLogs` with the pod metadata and log lines.

        Raises:
            ItemNotFoundError: If no pod exists for the given model/tag.
        """
        params: dict[str, Any] = {'tail': tail}
        if tag is not None:
            params['tag'] = tag
        if since is not None:
            params['since'] = since
        try:
            response = self._make_request('GET', self._pod_path(model_name), params=params)
        except (ItemNotFoundError, ValidationError) as e:
            self._raise_if_not_found(e, model_name, tag)
            raise
        return self._init_entity_obj(**response.json())

    def list_pods(self,
                  model_name: str,
                  *,
                  tag: str | None = None) -> list[PodSummary]:
        """List the running and stopped pods serving *model_name*.

        Useful to disambiguate between multiple pods (e.g. champion and
        challenger deployments) before fetching or streaming logs.

        Args:
            model_name: Name of the registered (deployed) model.
            tag: Optional image tag of the model pods. When omitted, the server
                defaults to the highest deployed version.

        Returns:
            A list of :class:`PodSummary` describing each pod.
        """
        params = {'tag': tag} if tag is not None else None
        try:
            response = self._make_request(
                'GET', self._pod_path(model_name, 'pods'), params=params)
        except (ItemNotFoundError, ValidationError) as e:
            self._raise_if_not_found(e, model_name, tag)
            raise
        return [PodSummary(**pod_data) for pod_data in response.json()]

    def stream_logs(self,
                    model_name: str,
                    *,
                    tag: str | None = None,
                    interval: float = 2.0,
                    read_timeout: float | None = None) -> Generator[str, None, None]:
        """Stream new log lines from the serving pod via Server-Sent Events.

        The generator ends when the server closes the stream with the
        ``end`` event (pod removed or max stream duration reached).

        Args:
            model_name: Name of the registered (deployed) model.
            tag: Optional image tag of the model pod. When omitted, the server
                defaults to the highest deployed version.
            interval: Seconds between server-side log polls (0.5 to 10.0).
            read_timeout: Idle read timeout in seconds. Defaults to ``None``
                (no idle read timeout).

        Yields:
            Each new log line as a string.

        Raises:
            ItemNotFoundError: If no pod exists for the given model/tag.
            httpx.HTTPStatusError: If the server returns another error status.
        """
        params: dict[str, Any] = {'interval': interval}
        if tag is not None:
            params['tag'] = tag
        timeout = self._build_stream_timeout(read_timeout)
        try:
            with self._stream_request(
                'GET',
                self._pod_path(model_name, 'stream'),
                params=params,
                timeout=timeout,
            ) as resp:
                # Standard SSE framing carries the event name on ``event:`` lines;
                # the DataMint server also embeds it inside the JSON payload, so
                # both are honored (the payload value takes precedence).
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
                    if current_event_name == _STREAM_END_EVENT:
                        return
                    if not payload:
                        continue
                    try:
                        event = json.loads(payload)
                    except json.JSONDecodeError:
                        # Bare-text payload: treat the whole line as a log line
                        yield payload
                        continue
                    if not isinstance(event, dict):
                        # Non-object JSON payload: treat it as a log line
                        yield str(event)
                        continue
                    event_name = event.get('event', current_event_name)
                    if event_name == _STREAM_END_EVENT:
                        return
                    log_line = event.get('line', event.get('log'))
                    if log_line is not None:
                        yield str(log_line)
        except (ItemNotFoundError, ValidationError) as e:
            self._raise_if_not_found(e, model_name, tag)
            raise
