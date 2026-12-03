import logging
from pathlib import Path

from datamint import Api
from datamint.entities import Project

_LOGGER = logging.getLogger(__name__)


def get_existing_project(project_name: str,
                         dataset_name: str,
                         api: Api) -> Project | None:
    """Return the project if it already exists (not modified), else None.

    Callers create the project only after the data is ready,
    so a failed download doesn't leave an empty project behind.
    """
    existing = api.projects.get_by_name(project_name)
    if existing is not None:
        _LOGGER.warning(f"Project '{project_name}' already exists. Skipping data population.")
        print_skip_summary(dataset_name, existing)
    return existing


def print_skip_summary(dataset_name: str, proj: Project) -> None:
    print(dataset_name)
    print(f"  project '{proj.name}' already exists, skipping data population.")
    print(f'  {proj.url}')


def print_summary(dataset_name: str,
                  n_files: int,
                  n_annotated: int,
                  cache_path: Path,
                  proj: Project) -> None:
    pct = (n_annotated / n_files * 100) if n_files else 0.0
    print(dataset_name)
    print(f'  {n_files} files uploaded, {n_annotated} annotated ({pct:.0f}%)')
    print(f'  cached at {cache_path}')
    print(f'  project: {proj.name} ({proj.url})')
