"""DTO package export for wyolo_mcp package."""

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from dto.training_config_dto import TrainingConfig, normalize_sampler

__all__ = ["TrainingConfig", "normalize_sampler"]
