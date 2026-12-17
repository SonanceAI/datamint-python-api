import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from pydantic import field_validator

from datamint.entities.base_entity import BaseEntity

if TYPE_CHECKING:
    from collections.abc import Generator

    from datamint.entities.buildlog import BuildLogs

_LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Jinja2 HTML template for DeployJob Jupyter repr
# ---------------------------------------------------------------------------
_DEPLOY_JOB_HTML_TEMPLATE = """\
{%- set status_styles = {
    'completed': ('#166534', 'rgba(34, 197, 94, 0.16)', 'rgba(34, 197, 94, 0.32)'),
    'failed':    ('#b91c1c', 'rgba(239, 68, 68, 0.16)',  'rgba(239, 68, 68, 0.28)'),
    'error':     ('#b91c1c', 'rgba(239, 68, 68, 0.16)',  'rgba(239, 68, 68, 0.28)'),
    'cancelled': ('#475569', 'rgba(148, 163, 184, 0.18)', 'rgba(148, 163, 184, 0.28)'),
    'running':   ('#1e40af', 'rgba(59, 130, 246, 0.14)', 'rgba(59, 130, 246, 0.26)'),
    'queued':    ('#854d0e', 'rgba(234, 179, 8, 0.14)',  'rgba(234, 179, 8, 0.26)'),
} %}
{%- set accent_color, badge_bg, badge_border = status_styles.get(
    status_lower, ('#1d4ed8', 'rgba(59, 130, 246, 0.14)', 'rgba(59, 130, 246, 0.26)')
) %}
<div style="max-width: 760px; margin: 10px 0; overflow: hidden; border-radius: 20px;
           border: 1px solid var(--vscode-panel-border, #d0d7de);
           background: var(--vscode-editor-background, #ffffff);
           color: var(--vscode-foreground, #1f2328);
           box-shadow: 0 14px 38px rgba(15, 23, 42, 0.12);">

  {# ---- Header ---- #}
  <div style="padding: 20px 22px; border-bottom: 1px solid var(--vscode-panel-border, #d0d7de);
             background: linear-gradient(135deg, {{ badge_bg }}, rgba(255,255,255,0));">
    <div style="display: flex; align-items: flex-start; justify-content: space-between; gap: 16px; flex-wrap: wrap;">
      <div>
        <div style="font-size: 12px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
                   color: var(--vscode-descriptionForeground, #57606a);">Deployment Job</div>
        <div style="margin-top: 8px; font-size: 24px; font-weight: 800; line-height: 1.2; color: inherit;">{{ model_name }}</div>
      </div>
      <div style="display: inline-flex; align-items: center; padding: 8px 12px; border-radius: 999px;
                 border: 1px solid {{ badge_border }}; background: {{ badge_bg }}; color: {{ accent_color }};
                 font-size: 12px; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase;">{{ status }}</div>
    </div>
    {%- if model_version is not none %}
    <div style="margin-top: 14px;">
      <span style="display: inline-block; padding: 3px 8px; border-radius: 999px;
                  background: var(--vscode-textCodeBlock-background, #f6f8fa);
                  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace;
                  font-size: 13px;">version {{ model_version }}</span>
      {%- if model_alias %}
      <span style="display: inline-block; padding: 3px 8px; border-radius: 999px;
                  background: var(--vscode-textCodeBlock-background, #f6f8fa);
                  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace;
                  font-size: 13px; margin-left: 8px;">alias: {{ model_alias }}</span>
      {%- endif %}
    </div>
    {%- endif %}
  </div>

  <div style="padding: 18px 22px 22px;">

    {# ---- Progress bar ---- #}
    {%- if show_progress %}
    <div style="padding: 16px; margin-bottom: 16px; border: 1px solid var(--vscode-panel-border, #d0d7de);
               border-radius: 14px; background: var(--vscode-textCodeBlock-background, rgba(127,127,127,0.08));">
      <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px;">
        <div style="font-size: 13px; font-weight: 700; color: var(--vscode-descriptionForeground, #57606a);">Progress</div>
        <div style="font-size: 15px; font-weight: 800; color: {{ accent_color }};">{{ progress_value }}%</div>
      </div>
      <div style="height: 10px; overflow: hidden; border-radius: 999px;
                 background: var(--vscode-editor-inactiveSelectionBackground, rgba(148,163,184,0.24));">
        <div style="width: {{ progress_value }}%; {% if progress_value > 0 %}min-width: 10px; {% endif %}height: 100%;
                   border-radius: 999px; background: linear-gradient(90deg, {{ accent_color }}, #38bdf8);"></div>
      </div>
      {%- if current_step %}
      <div style="margin-top: 10px; font-size: 13px; color: var(--vscode-descriptionForeground, #57606a);">{{ current_step }}</div>
      {%- endif %}
    </div>
    {%- endif %}

    {# ---- Metric cards ---- #}
    {%- set ns = namespace(has_metrics=false) %}
    {%- for label, value in metrics %}{% if value %}{% set ns.has_metrics = true %}{% endif %}{% endfor %}
    {%- if ns.has_metrics %}
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px;">
      {%- for label, value in metrics %}
      {%- if value %}
      <div style="padding: 14px 16px; border: 1px solid var(--vscode-panel-border, #d0d7de); border-radius: 14px;
                 background: var(--vscode-textCodeBlock-background, rgba(127,127,127,0.08));">
        <div style="font-size: 12px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase;
                   color: var(--vscode-descriptionForeground, #57606a);">{{ label }}</div>
        <div style="margin-top: 8px; font-size: 14px; line-height: 1.5;">
          <span style="display: inline-block; padding: 3px 8px; border-radius: 999px;
                      background: var(--vscode-textCodeBlock-background, #f6f8fa);
                      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace;
                      font-size: 13px;">{{ value[:96] }}{% if value | length > 96 %}&hellip;{% endif %}</span>
        </div>
      </div>
      {%- endif %}
      {%- endfor %}
    </div>
    {%- endif %}

    {# ---- Error ---- #}
    {%- if error_message %}
    <div style="margin-top: 16px; padding: 14px 16px; border-radius: 14px;
               border: 1px solid {{ badge_border }}; background: {{ badge_bg }};">
      <div style="font-size: 12px; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase;
                 color: {{ accent_color }};">Error</div>
      <div style="margin-top: 8px; font-size: 14px; line-height: 1.5;">{{ error_message }}</div>
    </div>
    {%- endif %}

    {# ---- Recent logs ---- #}
    {%- if recent_logs %}
    <div style="margin-top: 16px; padding: 14px 16px; border: 1px solid var(--vscode-panel-border, #d0d7de);
               border-radius: 14px; background: var(--vscode-textCodeBlock-background, rgba(127,127,127,0.08));">
      <div style="font-size: 12px; font-weight: 800; letter-spacing: 0.06em; text-transform: uppercase;
                 color: var(--vscode-descriptionForeground, #57606a);">Recent logs</div>
      <pre style="margin: 8px 0 0 0; font-size: 12px; line-height: 1.5;
                  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace;
                  white-space: pre-wrap; word-break: break-word; max-height: 240px; overflow-y: auto;">{{ recent_logs }}</pre>
    </div>
    {%- endif %}

  </div>
</div>
"""

_deploy_job_template = None


def _get_deploy_job_template():
    """Lazily compile and cache the Jinja2 DeployJob template."""
    global _deploy_job_template
    if _deploy_job_template is None:
        from jinja2 import Environment
        _deploy_job_template = Environment(autoescape=True).from_string(_DEPLOY_JOB_HTML_TEMPLATE)
    return _deploy_job_template


class DeployJob(BaseEntity):
    id: str
    status: str
    model_name: str
    build_logs: str = ""
    model_version: int | None = None
    model_alias: str | None = None
    image_name: str | None = None
    image_tag: str | None = None
    error_message: str | None = None
    progress_percentage: int = 0
    current_step: str | None = None
    with_gpu: bool = False
    recent_logs: str | None = None
    started_at: str | None = None
    completed_at: str | None = None

    @field_validator("build_logs", mode="before")
    @classmethod
    def _convert_build_logs(cls, value: str | None) -> str:
        return value if value is not None else ""

    @field_validator("recent_logs", mode="before")
    @classmethod
    def _coerce_recent_logs(cls, value: str | list[str] | None) -> str | None:
        if isinstance(value, list):
            return "\n".join(str(line) for line in value) or None
        return value

    def _repr_html_(self) -> str:
        """Rich HTML representation for Jupyter Notebooks."""
        progress_value = max(0, min(self.progress_percentage, 100))
        tail_logs = "\n".join(self.recent_logs.splitlines()[-20:]) if self.recent_logs else None
        return _get_deploy_job_template().render(
            status_lower=self.status.lower(),
            status=self.status,
            model_name=self.model_name,
            model_version=self.model_version,
            model_alias=self.model_alias,
            progress_value=progress_value,
            show_progress=not self.is_finished or progress_value > 0 or self.current_step,
            current_step=self.current_step,
            metrics=[
                ('Model', self.model_name),
                ('Version', str(self.model_version) if self.model_version is not None else None),
                ('Alias', self.model_alias),
                ('Image', self.image_name),
                ('Tag', self.image_tag),
                ('GPU', 'Yes' if self.with_gpu else 'No'),
                ('Created', self.started_at),
                ('Completed', self.completed_at),
            ],
            error_message=self.error_message,
            recent_logs=tail_logs,
        )

    @property
    def is_finished(self) -> bool:
        """Whether the job has reached a terminal state."""
        return self.status.lower() in {'completed', 'failed', 'cancelled', 'error'}

    def wait(
        self,
        *,
        on_status: Callable[['DeployJob'], None] | None = None,
        on_log: Callable[[str], None] | None = None,
        poll_interval: float = 2.0,
        timeout: float | None = None,
    ) -> 'DeployJob':
        """Block until this job reaches a terminal state.

        Uses the SSE stream when available, falling back to polling.
        In-place updates to this object are made on every status change.

        Args:
            on_status: Optional callback invoked with an updated
                ``DeployJob`` on every status change.
            on_log: Optional callback invoked with each new build-log
                line as it streams in. The callback is invoked from a
                background thread, so it must be thread-safe.
            poll_interval: Seconds between polls in polling-fallback mode.
            timeout: Maximum seconds to wait.  Raises ``TimeoutError``
                on expiry.

        """
        from datamint.api.endpoints.deploy_model_api import DeployModelApi

        api: DeployModelApi = self._api  # type: ignore[assignment]

        def _sync_self(updated: 'DeployJob') -> None:
            """Copy fields from *updated* into *self*."""
            for field_name, field_value in updated.model_dump().items():
                if field_value != 'MISSING_FIELD':
                    setattr(self, field_name, field_value)
            if on_status is not None:
                on_status(self)

        api.wait(self, on_status=_sync_self, on_log=on_log,
                 poll_interval=poll_interval, timeout=timeout)
        return self

    def get_logs(self,
                 *,
                 tail: int = 2000,
                 since: str | None = None) -> 'BuildLogs':
        """Fetch a snapshot of this job's Docker build logs.

        Args:
            tail: Maximum number of log lines to return (server-enforced max 5000).
            since: Only return lines logged at/after this ISO-8601 timestamp.

        Returns:
            A :class:`BuildLogs` entity with the job metadata and log lines.
        """
        from datamint.api.endpoints.deploy_model_api import DeployModelApi

        api: DeployModelApi = self._api  # type: ignore[assignment]
        return api.get_logs(self, tail=tail, since=since)

    def stream_logs(self,
                    *,
                    interval: float = 2.0) -> 'Generator[str, None, None]':
        """Stream this job's new build-log lines via Server-Sent Events.

        The generator ends when the server closes the stream with the
        ``end`` event (job completed/failed/cancelled, job not found or
        max stream duration reached).

        Args:
            interval: Seconds between server-side log polls for archived
                (DB-only) jobs (0.5 to 10.0).

        Yields:
            Each new build-log line as a string.
        """
        from datamint.api.endpoints.deploy_model_api import DeployModelApi

        api: DeployModelApi = self._api  # type: ignore[assignment]
        return api.stream_logs(self, interval=interval)