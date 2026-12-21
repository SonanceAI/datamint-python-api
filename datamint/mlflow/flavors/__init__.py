"""
Datamint MLflow custom flavor for wrapping PyTorch models with preprocessing.
"""

from datamint.exceptions import LocalResourceAccessError, OfflineInferenceError

from .datamint_flavor import (
    _load_pyfunc,
    load_model,
    log_model,
    save_model,
)
from .offline_guard import (
    is_offline_guard_active,
    log_offline_violation,
    offline_inference_guard,
)
from .prediction_router import DeployedModelPrompts
from .task_type import TaskType
from .validation import (
    ModelValidationError,
    ValidationIssue,
    ValidationReport,
    validate_model,
)

__all__ = [
    "DeployedModelPrompts",
    "LocalResourceAccessError",
    "ModelValidationError",
    "OfflineInferenceError",
    "TaskType",
    "ValidationIssue",
    "ValidationReport",
    "_load_pyfunc",
    "is_offline_guard_active",
    "load_model",
    "log_model",
    "log_offline_violation",
    "offline_inference_guard",
    "save_model",
    "validate_model",
]
