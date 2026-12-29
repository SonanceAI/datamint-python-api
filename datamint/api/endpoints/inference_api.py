"""API handler for model inference endpoints (MLflow DataMint server)."""
import json
import logging
import time
from collections.abc import Callable, Generator, Sequence
from typing import TYPE_CHECKING, Any, Literal

import httpx

from ..dto import InferencePrompts, SaveResultsOptions
from ..entity_base_api import ApiConfig, EntityBaseApi
from datamint.entities.inferencejob import InferenceJob
from datamint.exceptions import (
    ItemNotFoundError,
    JobTimeoutError,
    ModelNotDeployedError,
    ValidationError,
)
from datamint.mlflow.flavors.model_parser import parse_model_reference

if TYPE_CHECKING:
    from datamint.entities.resource import Resource

    from .projects_api import ProjectsApi

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES = frozenset({'completed', 'failed', 'cancelled', 'error'})


def _sync_job_from(target: InferenceJob, source: InferenceJob) -> None:
    """Copy validated fields from *source* onto *target* in-place."""
    for field_name in type(target).model_fields:
        setattr(target, field_name, getattr(source, field_name))


def _apply_event_to_job(job: InferenceJob, event: dict[str, Any]) -> None:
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


class InferenceApi(EntityBaseApi[InferenceJob]):
    """API handler for model inference endpoints.

    Provides methods to submit inference jobs, poll their status,
    cancel running jobs, and use specialised prediction endpoints
    (image, frame, slice, volume).
    """

    _max_page_size = 500  # server enforces `le=500` on the list route's `limit` query param

    def __init__(self,
                 config: ApiConfig,
                 client: httpx.Client | None = None,
                 projects_api: 'ProjectsApi | None' = None) -> None:
        super().__init__(config, InferenceJob, 'datamint/api/v1/model-inference', client)
        from .projects_api import ProjectsApi
        self.projects_api = projects_api or ProjectsApi(config, client=client)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _parse_job_response(self, data: dict) -> InferenceJob:
        """Normalise a job-status response into an ``InferenceJob`` entity."""
        if 'job_id' in data:
            data['id'] = data.pop('job_id')
        return self._init_entity_obj(**data)

    def _init_entity_obj(self, **kwargs) -> InferenceJob:
        """Rename the server's 'job_id' to 'id' before constructing the entity."""
        if 'job_id' in kwargs and 'id' not in kwargs:
            kwargs['id'] = kwargs.pop('job_id')
        return super()._init_entity_obj(**kwargs)

    def _build_common_payload(
        self,
        model_name: str,
        model_version: int | None = None,
        model_alias: str | None = None,
        resource: 'str | Resource | None' = None,
        resource_id: str | None = None,
        file_path: str | None = None,
        save_results: bool = False,
        save_results_options: dict[str, Any] | SaveResultsOptions | None = None,
        prompts: dict[str, Any] | InferencePrompts | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the payload keys shared by every inference request."""
        resolved_resource_id = self._resolve_entity_id_arg(
            resource, resource_id, entity_name='resource', id_name='resource_id'
        )
        model_ref = parse_model_reference(model_name)
        payload: dict[str, Any] = {}
        if model_ref.customer_name:
            payload["model_uri"] = f"{model_ref.customer_name}/{model_ref.model_name}"
        else:
            payload["model_name"] = model_ref.model_name
            if model_ref.project_name:
                project = self.projects_api.get_by_name(model_ref.project_name, include_archived=True)
                if project is None:
                    raise ItemNotFoundError("project", {"name": model_ref.project_name})
                payload["project_id"] = project.id

        if model_version is not None:
            payload["model_version"] = model_version
        if model_alias is not None:
            payload["model_alias"] = model_alias
        if resolved_resource_id is not None:
            payload["resource_id"] = resolved_resource_id
        if file_path is not None:
            payload["file_path"] = file_path
        if save_results:
            payload["save_results"] = save_results
        if save_results_options is not None:
            options = (
                save_results_options
                if isinstance(save_results_options, SaveResultsOptions)
                else SaveResultsOptions(**save_results_options)
            )
            options_dict = options.to_dict()
            if options_dict:
                payload["save_results_options"] = options_dict
        if prompts is not None:
            prompts_obj = (
                prompts
                if isinstance(prompts, InferencePrompts)
                else InferencePrompts(**prompts)
            )
            payload["prompts"] = prompts_obj.to_dict()
        if params:
            payload["params"] = params
        return payload

    def _submit_prediction(
        self,
        add_path: str,
        payload: dict[str, Any],
        *,
        model_name: str,
        model_version: int | None,
        model_alias: str | None,
    ) -> InferenceJob:
        """POST a prediction/submission request and get the resulting job status. """
        # Lazily imported to avoid a circular dependency (fluent.py imports `datamint.Api`).
        from datamint.mlflow.store_utils import resolve_project_id

        if 'project_id' not in payload and 'model_uri' not in payload:
            resolved_project_id = resolve_project_id(None, required=False)
            if resolved_project_id is not None:
                payload['project_id'] = resolved_project_id

        try:
            response = self._make_request('POST', f'/{self.endpoint_base}{add_path}', json=payload)
        except (ValidationError, ItemNotFoundError) as e:
            if 'no deployed image found' in str(e).lower():
                raise ModelNotDeployedError(
                    model_name, model_version=model_version, model_alias=model_alias
                ) from e
            raise
        data = response.json()
        return self.get_status(data['job_id'])

    # ------------------------------------------------------------------
    # Generic inference
    # ------------------------------------------------------------------

    def submit(
        self,
        model_name: str,
        *,
        model_version: int | None = None,
        model_alias: str | None = None,
        resource: 'str | Resource | None' = None,
        resources: 'Sequence[str | Resource] | None' = None,
        resource_id: str | None = None,
        resource_ids: list[str] | None = None,
        file_path: str | None = None,
        file_paths: list[str] | None = None,
        save_results: bool = False,
        save_results_options: dict[str, Any] | SaveResultsOptions | None = None,
        prompts: dict[str, Any] | InferencePrompts | None = None,
        params: dict[str, Any] | None = None,
    ) -> InferenceJob:
        """Submit an inference job for background processing.

        Args:
            model_name: Name of the registered model.
            model_version: Specific model version number.
            model_alias: Model alias (e.g. ``'champion'``).
            resource: Single resource ID or ``Resource`` instance from DataMint API.
            resources: Sequence of resource IDs or ``Resource`` instances.
            resource_id: Legacy alias for ``resource`` (resource ID string).
            resource_ids: Legacy alias for ``resources`` (list of resource ID strings).
            file_path: Local file path.
            file_paths: List of local file paths.
            save_results: Whether to save results to the API.
            save_results_options: Optional configuration for how results are saved.
                Pass a dict or ``SaveResultsOptions`` instance with keys:
                ``worklist_id``, ``annotation_source``, ``imported_from``, ``author_email``.
            prompts: Prompts for promptable segmentation models (e.g. SAM3-based).
                Pass a dict or ``InferencePrompts`` instance with keys: ``text``,
                ``points`` (list of ``{'label', 'x', 'y'}``), ``boxes`` (list of
                ``{'x_min', 'y_min', 'x_max', 'y_max'}``). A model that doesn't support
                prompts simply ignores them.
            params: Additional parameters forwarded to the model.

        Returns:
            The created ``InferenceJob`` (with initial status).
        """
        resolved_resource_ids = self._resolve_entity_ids_arg(
            resources, resource_ids, entities_name='resources', ids_name='resource_ids'
        )
        payload = self._build_common_payload(
            model_name,
            model_version=model_version,
            model_alias=model_alias,
            resource=resource,
            resource_id=resource_id,
            file_path=file_path,
            save_results=save_results,
            save_results_options=save_results_options,
            prompts=prompts,
            params=params,
        )
        if resolved_resource_ids is not None:
            payload["resource_ids"] = resolved_resource_ids
        if file_paths is not None:
            payload["file_paths"] = file_paths

        return self._submit_prediction(
            '', payload, model_name=model_name, model_version=model_version, model_alias=model_alias
        )

    # ------------------------------------------------------------------
    # Status / cancel
    # ------------------------------------------------------------------

    def get_status(self,
                  job: str | InferenceJob | None = None) -> InferenceJob:
        """Get the current status of an inference job.

        Args:
            job: The job ID string or ``InferenceJob`` instance.

        Returns:
            An ``InferenceJob`` populated with the latest status.
        """
        if job is None:
            raise TypeError("get_status() missing required argument: 'job'")
        job_id_str = self._entid(job)

        response = self._make_request('GET', f'/{self.endpoint_base}/status/{job_id_str}')
        return self._parse_job_response(response.json())

    def get_by_id(self, entity_id: str) -> InferenceJob:
        """Alias for ``get_status`` to satisfy ``EntityBaseApi`` interface."""
        return self.get_status(entity_id)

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
                        f"Inference job {job_id_str} did not finish within {timeout_seconds}s"
                    )
                if line.startswith('data:'):
                    payload = line[len('data:'):].strip()
                    if payload:
                        yield json.loads(payload)

    def stream_status(self,
                      job: str | InferenceJob | None = None,
                      *,
                      read_timeout: float | None = None) -> Generator[dict[str, Any], None, None]:
        """Stream status updates for an inference job via Server-Sent Events.

        Yields dictionaries parsed from SSE ``data:`` lines until the
        stream is closed by the server.

        Args:
            job: The job ID string or ``InferenceJob`` instance.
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
        job: str | InferenceJob,
        *,
        on_status: Callable[[InferenceJob], None] | None = None,
        poll_interval: float = 2.0,
        timeout: float | None = 1800,
    ) -> None:
        """Block until an inference job reaches a terminal state.

        First attempts to follow the SSE stream. If the stream is
        unavailable or drops early the method falls back to polling
        ``get_status`` at *poll_interval* seconds.

        Args:
            job: Job ID string or ``InferenceJob`` entity. In-place updates to the provided ``InferenceJob`` are made on every status change.
            on_status: Optional callback invoked with an updated
                ``InferenceJob`` each time a status update is received.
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
                raise JobTimeoutError(f"Inference job {job_id} did not finish within {timeout}s")
            return remaining

        def _check_timeout() -> None:
            _remaining_timeout()

        _check_timeout()

        def _sync_and_notify_snapshot(snapshot: InferenceJob) -> None:
            if isinstance(job, InferenceJob):
                _sync_job_from(job, snapshot)
                if on_status is not None:
                    on_status(job)
            elif on_status is not None:
                on_status(snapshot)

        def _notify_event(event: dict) -> None:
            if isinstance(job, InferenceJob):
                _apply_event_to_job(job, event)
                if on_status is not None:
                    on_status(job)
            elif on_status is not None:
                on_status(self.get_status(job_id))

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
                    final_job = self.get_status(job_id)
                    _sync_and_notify_snapshot(final_job)
                    return
                _notify_event(event)
        finally:
            sse_stream.close()

        # --- Polling fallback ---
        while True:
            _check_timeout()
            current_job = self.get_status(job_id)
            _sync_and_notify_snapshot(current_job)
            if (current_job.status or '').lower() in _TERMINAL_STATUSES:
                return
            remaining = _remaining_timeout()
            time.sleep(poll_interval if remaining is None else min(poll_interval, remaining))

    def cancel(self, job: str | InferenceJob) -> bool:
        """Cancel a running inference job.

        Args:
            job: Job ID string or ``InferenceJob`` entity.

        Returns:
            ``True`` if the cancellation was acknowledged.
        """
        job_id = self._entid(job)
        response = self._make_request('POST', f'/{self.endpoint_base}/cancel/{job_id}')
        return response.json().get('success', False)

    # ------------------------------------------------------------------
    # Specialised prediction endpoints
    # ------------------------------------------------------------------

    def predict_image(
        self,
        model_name: str,
        *,
        model_version: int | None = None,
        model_alias: str | None = None,
        resource: 'str | Resource | None' = None,
        resource_id: str | None = None,
        file_path: str | None = None,
        save_results: bool = False,
        save_results_options: dict[str, Any] | SaveResultsOptions | None = None,
        prompts: dict[str, Any] | InferencePrompts | None = None,
        params: dict[str, Any] | None = None,
    ) -> InferenceJob:
        """Submit an image prediction job.

        Args:
            model_name: Name of the registered model.
            model_version: Specific model version number.
            model_alias: Model alias (e.g. ``'champion'``).
            resource: Resource ID or ``Resource`` instance from DataMint API.
            resource_id: Legacy alias for ``resource`` (resource ID string).
            file_path: Local file path.
            save_results: Whether to save results.
            save_results_options: Optional configuration for how results are saved.
                Pass a dict or ``SaveResultsOptions`` instance.
            prompts: Prompts for promptable segmentation models (e.g. SAM3-based).
                Pass a dict or ``InferencePrompts`` instance.
            params: Additional parameters.

        Returns:
            The created ``InferenceJob``.
        """
        payload = self._build_common_payload(
            model_name,
            model_version=model_version,
            model_alias=model_alias,
            resource=resource,
            resource_id=resource_id,
            file_path=file_path,
            save_results=save_results,
            save_results_options=save_results_options,
            prompts=prompts,
            params=params,
        )
        return self._submit_prediction(
            '/predict-image', payload, model_name=model_name, model_version=model_version, model_alias=model_alias
        )

    def predict_frame(
        self,
        model_name: str,
        frame_index: int,
        *,
        model_version: int | None = None,
        model_alias: str | None = None,
        resource: 'str | Resource | None' = None,
        resource_id: str | None = None,
        file_path: str | None = None,
        save_results: bool = False,
        save_results_options: dict[str, Any] | SaveResultsOptions | None = None,
        prompts: dict[str, Any] | InferencePrompts | None = None,
        params: dict[str, Any] | None = None,
    ) -> InferenceJob:
        """Submit a frame-specific prediction job (for video resources).

        Args:
            model_name: Name of the registered model.
            frame_index: Frame index to process.
            model_version: Specific model version number.
            model_alias: Model alias.
            resource: Resource ID or ``Resource`` instance from DataMint API.
            resource_id: Legacy alias for ``resource`` (resource ID string).
            file_path: Local file path.
            save_results: Whether to save results.
            save_results_options: Optional configuration for how results are saved.
                Pass a dict or ``SaveResultsOptions`` instance.
            prompts: Prompts for promptable segmentation models (e.g. SAM3-based).
                Pass a dict or ``InferencePrompts`` instance.
            params: Additional parameters.

        Returns:
            The created ``InferenceJob``.
        """
        payload = self._build_common_payload(
            model_name,
            model_version=model_version,
            model_alias=model_alias,
            resource=resource,
            resource_id=resource_id,
            file_path=file_path,
            save_results=save_results,
            save_results_options=save_results_options,
            prompts=prompts,
            params=params,
        )
        payload["frame_index"] = frame_index
        return self._submit_prediction(
            '/predict-frame', payload, model_name=model_name, model_version=model_version, model_alias=model_alias
        )

    def predict_slice(
        self,
        model_name: str,
        slice_index: int,
        axis: Literal['axial', 'sagittal', 'coronal'],
        *,
        model_version: int | None = None,
        model_alias: str | None = None,
        resource: 'str | Resource | None' = None,
        resource_id: str | None = None,
        file_path: str | None = None,
        save_results: bool = False,
        save_results_options: dict[str, Any] | SaveResultsOptions | None = None,
        prompts: dict[str, Any] | InferencePrompts | None = None,
        params: dict[str, Any] | None = None,
    ) -> InferenceJob:
        """Submit a slice-specific prediction job for 3D volumes.

        Args:
            model_name: Name of the registered model.
            slice_index: Slice index to process.
            axis: Anatomical axis (``'axial'``, ``'sagittal'``, or ``'coronal'``).
            model_version: Specific model version number.
            model_alias: Model alias.
            resource: Resource ID or ``Resource`` instance from DataMint API.
            resource_id: Legacy alias for ``resource`` (resource ID string).
            file_path: Local file path.
            save_results: Whether to save results.
            save_results_options: Optional configuration for how results are saved.
                Pass a dict or ``SaveResultsOptions`` instance.
            prompts: Prompts for promptable segmentation models (e.g. SAM3-based).
                Pass a dict or ``InferencePrompts`` instance.
            params: Additional parameters.

        Returns:
            The created ``InferenceJob``.
        """
        payload = self._build_common_payload(
            model_name,
            model_version=model_version,
            model_alias=model_alias,
            resource=resource,
            resource_id=resource_id,
            file_path=file_path,
            save_results=save_results,
            save_results_options=save_results_options,
            prompts=prompts,
            params=params,
        )
        payload["slice_index"] = slice_index
        payload["axis"] = axis
        return self._submit_prediction(
            '/predict-slice', payload, model_name=model_name, model_version=model_version, model_alias=model_alias
        )

    def predict_volume(
        self,
        model_name: str,
        *,
        model_version: int | None = None,
        model_alias: str | None = None,
        resource: 'str | Resource | None' = None,
        resource_id: str | None = None,
        file_path: str | None = None,
        save_results: bool = False,
        save_results_options: dict[str, Any] | SaveResultsOptions | None = None,
        prompts: dict[str, Any] | InferencePrompts | None = None,
        params: dict[str, Any] | None = None,
    ) -> InferenceJob:
        """Submit a volume prediction job.

        Args:
            model_name: Name of the registered model.
            model_version: Specific model version number.
            model_alias: Model alias.
            resource: Resource ID or ``Resource`` instance from DataMint API.
            resource_id: Legacy alias for ``resource`` (resource ID string).
            file_path: Local file path.
            save_results: Whether to save results.
            save_results_options: Optional configuration for how results are saved.
                Pass a dict or ``SaveResultsOptions`` instance.
            prompts: Prompts for promptable segmentation models (e.g. SAM3-based).
                Pass a dict or ``InferencePrompts`` instance.
            params: Additional parameters.

        Returns:
            The created ``InferenceJob``.
        """
        payload = self._build_common_payload(
            model_name,
            model_version=model_version,
            model_alias=model_alias,
            resource=resource,
            resource_id=resource_id,
            file_path=file_path,
            save_results=save_results,
            save_results_options=save_results_options,
            prompts=prompts,
            params=params,
        )
        return self._submit_prediction(
            '/predict-volume', payload, model_name=model_name, model_version=model_version, model_alias=model_alias
        )

    predict = submit  # Alias for generic prediction endpoint
