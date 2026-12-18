"""Data Transfer Objects for NeuralForgeAI MCP Server."""

from typing import Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SAMPLER_ALIASES: Dict[str, str] = {
    "tpe": "TPESampler",
    "tpesampler": "TPESampler",
    "cmaes": "CmaEsSampler",
    "cma-es": "CmaEsSampler",
    "cmaessampler": "CmaEsSampler",
    "random": "RandomSampler",
    "randomsampler": "RandomSampler",
}

TASK_ALIASES: Dict[str, str] = {
    "detect": "detect",
    "detection": "detect",
    "segment": "segment",
    "segmentation": "segment",
    "classify": "classify",
    "classification": "classify",
    "obb": "obb",
    "pose": "pose",
}


def normalize_sampler(sampler: str) -> str:
    """Normalize Optuna sampler aliases into canonical manager class names.

    Args:
        sampler: Raw sampler identifier (e.g. ``'tpe'``, ``'cmaes'``, ``'random'``).

    Returns:
        str: Canonical Optuna sampler class name accepted by ``wyoloservice2_manager``.

    Raises:
        ValueError: If ``sampler`` is not a supported Optuna sampler.
    """
    cleaned = (sampler or "").strip().lower()
    if cleaned not in SAMPLER_ALIASES:
        raise ValueError(
            f"Unsupported sampler '{sampler}'. Allowed values: {sorted(set(SAMPLER_ALIASES.values()))}"
        )
    return SAMPLER_ALIASES[cleaned]


class TrainingConfig(BaseModel):
    """Configuration container for NeuralForge training studies.

    Attributes:
        name: Name of the study following ``<project_name>_<dataset_name>``.
        dataset: Absolute path to the ``dataset.yaml`` file or classification directory.
        task: Task type (``'detect'``, ``'segment'``, ``'classify'``, ``'obb'``, ``'pose'``).
        epochs: Number of training epochs per trial.
        time: Optional maximum training duration per trial in hours.
        models: List of YOLO model checkpoints to evaluate.
        imgsz: List of image resolutions to search.
        n_trials: Number of Optuna trials (defaults to ``1`` when single model & single ``imgsz``).
        enable_xai: Enable post-train Explainability (Eigen-CAM / Grad-CAM / Deletion AUC).
        enable_adversarial: Enable post-train adversarial robustness testing.
        enable_latex: Enable PyLaTeX scientific table generation.
        sampler: Canonical Optuna sampler (``'TPESampler'``, ``'CmaEsSampler'``, ``'RandomSampler'``).
        metadata_content: Short description of dataset content.
        metadata_documentation: Detailed documentation about dataset classes.
        target_worker: Optional target worker name or IP for private queue routing.
        start_at: Optional scheduled execution time string.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = Field(..., description="Name of the study. MUST follow <project_name>_<dataset_name>.")
    dataset: str = Field(..., description="Absolute path to dataset.yaml or classification directory")
    task: str = Field(..., description="Task type: 'detect', 'segment', 'classify', 'obb', or 'pose'")
    epochs: int = Field(100, ge=1, description="Number of epochs")
    time: Optional[float] = Field(default=None, description="Optional max training time per trial in hours.")
    models: List[str] = Field(default_factory=lambda: ["yolo26n.pt"], description="List of models to try")
    imgsz: List[int] = Field(default_factory=lambda: [640], description="List of image sizes (imgsz) to try")
    n_trials: Optional[int] = Field(default=None, ge=1, description="Number of Optuna trials (auto-sized if omitted)")
    enable_xai: bool = Field(default=True, description="Enable post-train Explainability")
    enable_adversarial: bool = Field(default=True, description="Enable post-train adversarial robustness testing")
    enable_latex: bool = Field(default=True, description="Enable PyLaTeX export")
    sampler: str = Field(default="TPESampler", description="Optuna sampler: 'TPESampler', 'CmaEsSampler', or 'RandomSampler'")
    metadata_content: str = Field(default="YOLO training dataset", description="Dataset description")
    metadata_documentation: str = Field(default="Auto-generated training study", description="Dataset documentation")
    target_worker: Optional[str] = Field(default=None, description="Optional target worker name or IP")
    start_at: Optional[str] = Field(default=None, description="Optional scheduled execution time")

    @field_validator("sampler", mode="before")
    @classmethod
    def _validate_sampler(cls, value: str) -> str:
        """Normalize sampler shorthand strings before model construction."""
        return normalize_sampler(str(value))

    @field_validator("task", mode="before")
    @classmethod
    def _validate_task(cls, value: str) -> str:
        """Normalize common task aliases to canonical Ultralytics task names."""
        cleaned = str(value or "").strip().lower()
        return TASK_ALIASES.get(cleaned, cleaned)

    @model_validator(mode="after")
    def _resolve_default_trials(self) -> "TrainingConfig":
        """Compute sensible ``n_trials`` default without redundant single-config trials."""
        if self.n_trials is None:
            grid_size = max(1, len(self.models)) * max(1, len(self.imgsz))
            self.n_trials = 1 if grid_size <= 1 else min(grid_size, 10)
        return self
