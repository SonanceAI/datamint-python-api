"""Thin wrapper objects over MLflow's model registry entities."""
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mlflow.models
from mlflow.entities.model_registry import ModelVersion as MlflowModelVersion
from mlflow.entities.model_registry import RegisteredModel as MlflowRegisteredModel
from mlflow.utils.workspace_context import WorkspaceContext

from datamint._repr_utils import render_html_card, render_text_block
from datamint.api.endpoints.model_report import (
    ModelVersionReport,
    clean_stage,
    format_timestamp_ms,
)
from datamint.configs import DEFAULT_DEPLOY_MODEL_ALIAS
from datamint.entities.annotations.annotation_spec import AnnotationSpec
from datamint.mlflow.flavors.datamint_flavor import FLAVOR_NAME
from datamint.mlflow.models.tags import DATAMINT_LOGGED_MODEL_ID_TAG

if TYPE_CHECKING:
    from datamint.entities.project import Project
    from datamint.mlflow.flavors.model import DatamintModel

    from .models_api import ModelsApi


@dataclass
class ModelVersion:
    """A single version of a registered model."""

    _raw: MlflowModelVersion
    _api: 'ModelsApi'
    _project_id: str | None = None

    def _resolve_project_id(self) -> str | None:
        if self._project_id is None:
            self._project_id = (
                self._api._extract_workspace_project_id(self._raw)
                or self._api._resolve_model_project_id(self.name)
            )
        return self._project_id

    def _workspace_context(self):
        project_id = self._resolve_project_id()
        if project_id is None:
            return nullcontext()
        return WorkspaceContext(f"proj-{project_id}")

    def _get_display_fields(self) -> list[tuple[str, str]]:
        """Collect non-empty fields for display purposes."""
        fields = [
            ("Name", self.name),
            ("Version", str(self.version)),
        ]
        if self.run_id is not None:
            fields.append(("Run ID", self.run_id))
        stage = clean_stage(self.current_stage)
        if stage is not None:
            fields.append(("Stage", stage))
        if self.aliases:
            fields.append(("Aliases", ", ".join(self.aliases)))
        created = format_timestamp_ms(self.creation_timestamp)
        if created is not None:
            fields.append(("Created", created))
        return fields

    def __str__(self) -> str:
        """Plain-text representation for ``print(...)``."""
        return render_text_block("ModelVersion", self._get_display_fields())

    def __repr__(self) -> str:
        """Compact repr used by lists and the REPL."""
        return f"ModelVersion(name={self.name!r}, version={self.version!r})"

    def _repr_html_(self) -> str:
        """HTML card representation for Jupyter notebooks."""
        return render_html_card(
            kind="Model Version",
            name=f"{self.name} v{self.version}",
            fields=self._get_display_fields(),
        )

    @property
    def name(self) -> str:
        return self._raw.name

    @property
    def version(self) -> str:
        return self._raw.version

    @property
    def run_id(self) -> str | None:
        return self._raw.run_id

    @property
    def creation_timestamp(self) -> int:
        return self._raw.creation_timestamp

    @property
    def source(self) -> str | None:
        return self._raw.source

    @property
    def current_stage(self) -> str | None:
        return self._raw.current_stage

    @property
    def aliases(self) -> list[str]:
        return self._raw.aliases

    @property
    def tags(self) -> dict[str, str]:
        return self._raw.tags

    def _flavor_data(self) -> dict:
        if self.source is None:
            return {}
        with self._workspace_context():
            model_info = mlflow.models.get_model_info(self.source)
        return model_info.flavors.get(FLAVOR_NAME, {})

    def get_supported_modes(self) -> list[str]:
        """Prediction modes this model version supports (from the ``datamint`` flavor)."""
        return self._flavor_data().get('supported_modes', [])

    def get_task_type(self) -> str | None:
        """Task type this model version was trained for, or ``None`` if not recorded."""
        return self._flavor_data().get('task_type')

    def get_annotation_specs(self) -> list[AnnotationSpec] | None:
        """Annotation specs this model version produces, or ``None`` if not recorded."""
        raw_specs = self._flavor_data().get('annotation_specs')
        if not raw_specs:
            return None
        return [AnnotationSpec.create(**s) for s in raw_specs]

    def get_hyperparameters(self) -> dict[str, str]:
        """Training hyperparameters logged on this version's run.

        Returns ``{}`` when this version has no ``run_id`` (e.g. externally
        registered with no run behind it), or when the run was created
        without calling ``mlflow.log_params``/Lightning's
        ``save_hyperparameters``. Values come back as strings, mirroring
        MLflow's own run params, and the set of keys is not guaranteed to be
        stable across versions of the same model.
        """
        if self.run_id is None:
            return {}
        with self._workspace_context():
            return dict(mlflow.get_run(self.run_id).data.params)

    def get_metrics(self) -> dict[str, float]:
        """Training/test metrics logged for this version.

        Returns ``{}`` when this version has no ``DATAMINT_LOGGED_MODEL_ID_TAG``
        (e.g. an externally-registered model with no Datamint-trained run behind it).
        """
        logged_model_id = self.tags.get(DATAMINT_LOGGED_MODEL_ID_TAG)
        if logged_model_id is None:
            return {}
        with self._workspace_context():
            logged_model = mlflow.get_logged_model(logged_model_id)
        return {m.key: m.value for m in logged_model.metrics}

    def is_deployed(self) -> bool:
        project_id = self._resolve_project_id()
        kwargs = {'project': project_id} if project_id is not None else {}
        images = self._api._deploy_api.list_images(model_name=self.name, **kwargs)
        candidate_tags = {
            f'v{self.version}',
            str(self.version),
            *(alias for alias in self.aliases if alias != DEFAULT_DEPLOY_MODEL_ALIAS),
        }
        return any(img.get('tag') in candidate_tags for img in images)

    def load_model(self, device: str | None = None) -> 'DatamintModel':
        """Load this model version via the ``datamint`` MLflow flavor."""
        from datamint.mlflow.flavors import load_model
        with self._workspace_context():
            return load_model(f"models:/{self.name}/{self.version}", device=device)

    def report(self, *, include_empty_params: bool = False) -> ModelVersionReport:
        """Build a formatted report containing metadata, metrics, and hyperparameters.

        Use ``print(version.report())`` in scripts/terminals or evaluate
        ``version.report()`` in a Jupyter cell for a styled HTML card.

        Args:
            include_empty_params: When ``False`` (default), hyperparameters whose
                value is ``'None'`` or empty are omitted from the main table
                (and collapsed in the HTML view).
        """
        try:
            flavor = self._flavor_data()
        except Exception:
            flavor = {}
        try:
            deployed: bool | None = self.is_deployed()
        except Exception:
            deployed = None

        return ModelVersionReport(
            name=self.name,
            version=str(self.version),
            run_id=self.run_id,
            creation_timestamp=self.creation_timestamp,
            aliases=tuple(self.aliases),
            current_stage=self.current_stage,
            task_type=flavor.get("task_type"),
            supported_modes=tuple(flavor.get("supported_modes") or ()),
            is_deployed=deployed,
            metrics=self.get_metrics(),
            hyperparameters=self.get_hyperparameters(),
            include_empty_params=include_empty_params,
        )


@dataclass
class Model:
    """A registered model: a named family of :class:`ModelVersion`."""

    _raw: MlflowRegisteredModel
    _api: 'ModelsApi'
    _project_id: str | None = None

    def _get_display_fields(self) -> list[tuple[str, str]]:
        """Collect non-empty fields for display purposes."""
        fields = [
            ("Name", self.name),
        ]
        if self.description is not None and self.description:
            fields.append(("Description", self.description))
        created = format_timestamp_ms(self.creation_timestamp)
        if created is not None:
            fields.append(("Created", created))
        updated = format_timestamp_ms(self.last_updated_timestamp)
        if updated is not None:
            fields.append(("Updated", updated))
        return fields

    def __str__(self) -> str:
        """Plain-text representation for ``print(...)``."""
        return render_text_block("Model", self._get_display_fields())

    def __repr__(self) -> str:
        """Compact repr used by lists and the REPL."""
        return f"Model(name={self.name!r})"

    def _repr_html_(self) -> str:
        """HTML card representation for Jupyter notebooks."""
        return render_html_card(kind="Model", name=self.name, fields=self._get_display_fields())

    @property
    def name(self) -> str:
        return self._raw.name

    @property
    def description(self) -> str | None:
        return self._raw.description

    @property
    def creation_timestamp(self) -> int:
        return self._raw.creation_timestamp

    @property
    def last_updated_timestamp(self) -> int:
        return self._raw.last_updated_timestamp

    @property
    def tags(self) -> dict[str, str]:
        return self._raw.tags

    def _resolve_project_id(self) -> str | None:
        if self._project_id is None:
            self._project_id = (
                self._api._extract_workspace_project_id(self._raw)
                or self._api._resolve_model_project_id(self.name)
            )
        return self._project_id

    def _workspace_context(self):
        project_id = self._resolve_project_id()
        if project_id is None:
            return nullcontext()
        return WorkspaceContext(f"proj-{project_id}")

    def get_versions(self) -> list[ModelVersion]:
        with self._workspace_context():
            raw_versions = self._api._mlflow_client.search_model_versions(f"name='{self.name}'")
        return [ModelVersion(_raw=v, _api=self._api, _project_id=self._project_id) for v in raw_versions]

    def get_latest_version(self, alias: str | None = None) -> ModelVersion | None:
        """Most recently created version, or the version at *alias* if given."""
        if alias is not None:
            with self._workspace_context():
                raw = self._api._mlflow_client.get_model_version_by_alias(self.name, alias)
            return ModelVersion(_raw=raw, _api=self._api, _project_id=self._project_id) if raw else None
        versions = self.get_versions()
        if not versions:
            return None
        return max(versions, key=lambda v: int(v.version))

    def get_supported_modes(self, version: ModelVersion | None = None) -> list[str]:
        version = version or self.get_latest_version()
        return version.get_supported_modes() if version else []

    def get_metrics(self, version: ModelVersion | None = None) -> dict[str, float]:
        version = version or self.get_latest_version()
        return version.get_metrics() if version else {}

    def get_hyperparameters(self, version: ModelVersion | None = None) -> dict[str, str]:
        version = version or self.get_latest_version()
        return version.get_hyperparameters() if version else {}

    def report(
        self,
        version: ModelVersion | None = None,
        *,
        include_empty_params: bool = False,
    ) -> ModelVersionReport:
        """Build a formatted report for *version* (or the latest version if omitted)."""
        target = version or self.get_latest_version()
        if target is None:
            raise ValueError(f"Model {self.name!r} has no versions.")
        return target.report(include_empty_params=include_empty_params)

    def is_deployed(self, tag: str = DEFAULT_DEPLOY_MODEL_ALIAS) -> bool:
        project_id = self._resolve_project_id()
        kwargs = {'project': project_id} if project_id is not None else {}
        return self._api._deploy_api.image_exists(self.name, tag=tag, **kwargs)

    def get_projects(self) -> list['Project']:
        """Projects this model is associated with."""
        return self._api.get_projects(self.name)
