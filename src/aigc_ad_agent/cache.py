from __future__ import annotations

import os
from pathlib import Path


def model_cache_dir() -> Path:
    """Resolve the Hugging Face hub cache, preferring this project when unset."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    project_root = Path(__file__).resolve().parents[2]
    return project_root / ".venv" / "hf-cache" / "hub"
