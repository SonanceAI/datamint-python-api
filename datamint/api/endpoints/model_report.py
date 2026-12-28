"""Human-readable plain-text and Jupyter HTML reporting for registered models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Any


def format_timestamp_ms(ts_ms: int | None) -> str | None:
    """Format an epoch-millisecond timestamp as a readable UTC string."""
    if ts_ms is None or ts_ms <= 0:
        return None
    try:
        dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except (OSError, OverflowError, ValueError):
        return str(ts_ms)


def clean_stage(stage: str | None) -> str | None:
    """Return a meaningful stage string, or ``None`` for empty / MLflow's ``'None'``."""
    if stage is None:
        return None
    stripped = stage.strip()
    if not stripped or stripped.lower() == "none":
        return None
    return stripped


def format_metric_value(value: float) -> str:
    """Format a scalar metric value cleanly with adaptive precision."""
    if math.isnan(value) or math.isinf(value):
        return str(value)
    if value == 0:
        return "0.0000"
    abs_val = abs(value)
    if abs_val < 1e-4 or abs_val >= 1e6:
        return f"{value:.4e}"
    return f"{value:.4f}"


def group_metrics(metrics: dict[str, float]) -> list[tuple[str | None, list[tuple[str, float]]]]:
    """Group slash-delimited metric keys by prefix, preserving deterministic sort order.

    For example, ``'test/sample/dice'`` is placed under group ``'test / sample'``
    with leaf name ``'dice'``. Keys without ``'/'`` are placed in the ungrouped
    (``None``) bucket first.
    """
    grouped: dict[str | None, list[tuple[str, float]]] = {}
    for key, val in metrics.items():
        if "/" in key:
            prefix, leaf = key.rsplit("/", 1)
            group_label: str | None = " / ".join(part for part in prefix.split("/") if part)
        else:
            group_label = None
            leaf = key
        grouped.setdefault(group_label, []).append((leaf, val))

    result: list[tuple[str | None, list[tuple[str, float]]]] = []
    if None in grouped:
        result.append((None, sorted(grouped[None], key=lambda item: item[0])))
    for group_label in sorted(k for k in grouped if k is not None):
        result.append((group_label, sorted(grouped[group_label], key=lambda item: item[0])))
    return result


def partition_hyperparameters(
    params: dict[str, str],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Split sorted hyperparameters into populated vs empty/``'None'`` entries."""
    populated: list[tuple[str, str]] = []
    empty: list[tuple[str, str]] = []
    for key in sorted(params):
        raw_val = params[key]
        val_str = "" if raw_val is None else str(raw_val)
        if val_str.strip() in ("", "None"):
            empty.append((key, val_str or "None"))
        else:
            populated.append((key, val_str))
    return populated, empty


_REPORT_HTML_TEMPLATE = """\
<div style="max-width: 780px; margin: 10px 0; overflow: hidden; border-radius: 16px;
           border: 1px solid var(--vscode-panel-border, #d0d7de);
           background: var(--vscode-editor-background, #ffffff);
           color: var(--vscode-foreground, #1f2328);
           font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
           box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);">

  {# ---- Header ---- #}
  <div style="padding: 18px 22px;
             border-bottom: 1px solid var(--vscode-panel-border, #d0d7de);
             background: linear-gradient(135deg, rgba(59, 130, 246, 0.14), rgba(16, 185, 129, 0.08));">
    <div style="font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
               color: var(--vscode-descriptionForeground, #57606a);">Model Report</div>
    <div style="display: flex; align-items: center; justify-content: space-between;
               gap: 10px; flex-wrap: wrap; margin-top: 6px;">
      <div style="display: flex; align-items: center; gap: 10px; flex-wrap: wrap;">
        <h4 style="margin: 0; font-size: 21px; font-weight: 700; color: inherit;">{{ name }}</h4>
        <span style="display: inline-block; padding: 2px 10px; border-radius: 999px;
                    font-size: 12px; font-weight: 700;
                    background: rgba(59, 130, 246, 0.18); color: inherit;">v{{ version }}</span>
        {%- for alias in aliases %}
        <span style="display: inline-block; padding: 2px 9px; border-radius: 999px;
                    font-size: 11px; font-weight: 600;
                    background: rgba(139, 92, 246, 0.16); color: inherit;">@{{ alias }}</span>
        {%- endfor %}
      </div>
      {%- if is_deployed is not none %}
      <span style="display: inline-block; padding: 3px 10px; border-radius: 999px;
                  font-size: 11px; font-weight: 700; letter-spacing: 0.03em;
                  {%- if is_deployed %}
                  background: rgba(16, 185, 129, 0.18); color: #059669;
                  {%- else %}
                  background: var(--vscode-textCodeBlock-background, #f6f8fa);
                  color: var(--vscode-descriptionForeground, #57606a);
                  {%- endif %}">{{ "Deployed" if is_deployed else "Not deployed" }}</span>
      {%- endif %}
    </div>
  </div>

  {# ---- Overview ---- #}
  {%- if overview_fields %}
  <div style="padding: 14px 22px; border-bottom: 1px solid var(--vscode-panel-border, #d0d7de);">
    <div style="font-size: 11px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
               color: var(--vscode-descriptionForeground, #57606a); margin-bottom: 10px;">Overview</div>
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px 18px;">
      {%- for label, value in overview_fields %}
      <div>
        <div style="font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;
                   color: var(--vscode-descriptionForeground, #57606a);">{{ label }}</div>
        <div style="margin-top: 2px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                   font-size: 13px; word-break: break-all;">{{ value }}</div>
      </div>
      {%- endfor %}
    </div>
  </div>
  {%- endif %}

  {# ---- Metrics ---- #}
  <div style="padding: 14px 22px; border-bottom: 1px solid var(--vscode-panel-border, #d0d7de);">
    <div style="font-size: 11px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
               color: var(--vscode-descriptionForeground, #57606a); margin-bottom: 10px;">
      Metrics{% if metric_count %} ({{ metric_count }}){% endif %}
    </div>
    {%- if metric_groups %}
      {%- for group_label, items in metric_groups %}
      <div style="{% if not loop.first %}margin-top: 12px;{% endif %}">
        {%- if group_label %}
        <div style="font-size: 12px; font-weight: 700; margin-bottom: 4px;
                   color: var(--vscode-descriptionForeground, #57606a);">{{ group_label }}</div>
        {%- endif %}
        <table style="width: 100%; border-collapse: collapse; font-size: 13px;">
          {%- for metric_name, formatted_val in items %}
          <tr style="border-bottom: 1px solid var(--vscode-panel-border, #eaeef2);">
            <td style="padding: 5px 12px 5px {% if group_label %}12px{% else %}0{% endif %};
                      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;">{{ metric_name }}</td>
            <td style="padding: 5px 0; text-align: right; font-weight: 600;
                      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                      white-space: nowrap;">{{ formatted_val }}</td>
          </tr>
          {%- endfor %}
        </table>
      </div>
      {%- endfor %}
    {%- else %}
    <div style="font-size: 13px; color: var(--vscode-descriptionForeground, #57606a);">No metrics logged.</div>
    {%- endif %}
  </div>

  {# ---- Hyperparameters ---- #}
  <div style="padding: 14px 22px 18px;">
    <div style="font-size: 11px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
               color: var(--vscode-descriptionForeground, #57606a); margin-bottom: 10px;">
      Hyperparameters{% if total_param_count %} ({{ shown_params | length }}{% if hidden_params %} of {{ total_param_count }}{% endif %}){% endif %}
    </div>
    {%- if shown_params %}
    <table style="width: 100%; border-collapse: collapse; font-size: 13px;">
      {%- for key, val in shown_params %}
      <tr style="border-bottom: 1px solid var(--vscode-panel-border, #eaeef2);">
        <td style="padding: 5px 12px 5px 0; width: 40%;
                  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                  color: var(--vscode-descriptionForeground, #57606a);">{{ key }}</td>
        <td style="padding: 5px 0;
                  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                  word-break: break-word;">{{ val }}</td>
      </tr>
      {%- endfor %}
    </table>
    {%- elif not hidden_params %}
    <div style="font-size: 13px; color: var(--vscode-descriptionForeground, #57606a);">No hyperparameters logged.</div>
    {%- endif %}

    {%- if hidden_params %}
    <details style="margin-top: 10px;">
      <summary style="cursor: pointer; font-size: 12px;
                     color: var(--vscode-descriptionForeground, #57606a);">
        {{ hidden_params | length }} unset parameter{{ "s" if hidden_params | length != 1 else "" }}
      </summary>
      <table style="width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 6px; opacity: 0.8;">
        {%- for key, val in hidden_params %}
        <tr style="border-bottom: 1px solid var(--vscode-panel-border, #eaeef2);">
          <td style="padding: 4px 12px 4px 0; width: 40%;
                    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;">{{ key }}</td>
          <td style="padding: 4px 0;
                    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;">{{ val }}</td>
        </tr>
        {%- endfor %}
      </table>
    </details>
    {%- endif %}
  </div>

</div>
"""

_report_template = None


def _get_report_template():
    global _report_template
    if _report_template is None:
        from jinja2 import Environment
        _report_template = Environment(autoescape=True).from_string(_REPORT_HTML_TEMPLATE)
    return _report_template


@dataclass(frozen=True)
class ModelVersionReport:
    """Structured summary of a :class:`~datamint.api.endpoints.model_types.ModelVersion`.

    Renders as an aligned plain-text report with ``print(report)`` and as a
    styled HTML card in Jupyter notebooks.
    """

    name: str
    version: str
    run_id: str | None = None
    creation_timestamp: int | None = None
    aliases: tuple[str, ...] = ()
    current_stage: str | None = None
    task_type: str | None = None
    supported_modes: tuple[str, ...] = ()
    is_deployed: bool | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    hyperparameters: dict[str, str] = field(default_factory=dict)
    include_empty_params: bool = False

    def _overview_fields(self, *, include_aliases: bool = True, include_deployed: bool = True) -> list[tuple[str, str]]:
        fields: list[tuple[str, str]] = []
        if self.run_id:
            fields.append(("Run ID", self.run_id))
        created = format_timestamp_ms(self.creation_timestamp)
        if created:
            fields.append(("Created", created))
        if include_aliases and self.aliases:
            fields.append(("Aliases", ", ".join(self.aliases)))
        stage = clean_stage(self.current_stage)
        if stage:
            fields.append(("Stage", stage))
        if self.task_type:
            fields.append(("Task", self.task_type))
        if self.supported_modes:
            fields.append(("Modes", ", ".join(self.supported_modes)))
        if include_deployed and self.is_deployed is not None:
            fields.append(("Deployed", "Yes" if self.is_deployed else "No"))
        return fields

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of this report."""
        return {
            "name": self.name,
            "version": self.version,
            "run_id": self.run_id,
            "creation_timestamp": self.creation_timestamp,
            "created_at": format_timestamp_ms(self.creation_timestamp),
            "aliases": list(self.aliases),
            "current_stage": clean_stage(self.current_stage),
            "task_type": self.task_type,
            "supported_modes": list(self.supported_modes),
            "is_deployed": self.is_deployed,
            "metrics": dict(self.metrics),
            "hyperparameters": dict(self.hyperparameters),
        }

    def __repr__(self) -> str:
        return (
            f"ModelVersionReport(name={self.name!r}, version={self.version!r}, "
            f"metrics={len(self.metrics)}, hyperparameters={len(self.hyperparameters)})"
        )

    def __str__(self) -> str:
        header = f"Model Report: {self.name} (v{self.version})"
        width = max(60, len(header))
        lines: list[str] = [header, "─" * width]

        overview = self._overview_fields()
        if overview:
            lines.append("Overview")
            key_w = max(len(label) for label, _ in overview) + 2
            for label, val in overview:
                lines.append(f"  {label:<{key_w}} {val}")

        # Metrics
        lines.append("")
        lines.append("Metrics")
        if self.metrics:
            groups = group_metrics(self.metrics)
            formatted_groups = [
                (grp, [(leaf, format_metric_value(val)) for leaf, val in items])
                for grp, items in groups
            ]
            max_val_w = max(len(v) for _, items in formatted_groups for _, v in items)
            max_label_w = max(
                (len(leaf) + (4 if grp else 2))
                for grp, items in formatted_groups
                for leaf, _ in items
            )
            row_w = max(width, max_label_w + max_val_w + 4)
            for grp, items in formatted_groups:
                if grp is not None:
                    lines.append(f"  {grp}")
                    indent = "    "
                else:
                    indent = "  "
                for leaf, val_str in items:
                    pad = max(2, row_w - len(indent) - len(leaf) - len(val_str))
                    lines.append(f"{indent}{leaf}{' ' * pad}{val_str}")
        else:
            lines.append("  (no metrics logged)")

        # Hyperparameters
        lines.append("")
        lines.append("Hyperparameters")
        populated, empty = partition_hyperparameters(self.hyperparameters)
        shown = sorted(populated + empty, key=lambda item: item[0]) if self.include_empty_params else populated
        hidden = [] if self.include_empty_params else empty

        if shown:
            key_w = max(len(k) for k, _ in shown) + 2
            for k, v in shown:
                lines.append(f"  {k:<{key_w}} {v}")
        elif not hidden:
            lines.append("  (no hyperparameters logged)")

        if hidden:
            noun = "parameter" if len(hidden) == 1 else "parameters"
            lines.append(f"  ({len(hidden)} unset {noun} omitted)")

        return "\n".join(lines)

    def _repr_html_(self) -> str:
        groups = [
            (grp, [(leaf, format_metric_value(val)) for leaf, val in items])
            for grp, items in group_metrics(self.metrics)
        ]
        populated, empty = partition_hyperparameters(self.hyperparameters)
        shown = sorted(populated + empty, key=lambda item: item[0]) if self.include_empty_params else populated
        hidden = [] if self.include_empty_params else empty

        return _get_report_template().render(
            name=self.name,
            version=self.version,
            aliases=self.aliases,
            is_deployed=self.is_deployed,
            overview_fields=self._overview_fields(include_aliases=False, include_deployed=False),
            metric_groups=groups,
            metric_count=len(self.metrics),
            shown_params=shown,
            hidden_params=hidden,
            total_param_count=len(self.hyperparameters),
        )
