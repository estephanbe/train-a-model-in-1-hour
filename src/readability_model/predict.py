"""Load a trained checkpoint and score passages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_model(run_dir: str | Path) -> tuple[Any, dict[str, Any]]:
    """Load the model and its run config from a ``readability-train`` output directory.

    The heavy encoder stack is imported only when needed, so baseline checkpoints load
    without torch installed.

    Returns:
        ``(model, config)`` where ``config["thresholds"]`` holds the per-label thresholds.
    """
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "run_config.json").read_text())
    if config["kind"] == "baseline":
        from readability_model.models.baseline import TfidfLogReg

        return TfidfLogReg.load(run_dir), config
    from readability_model.models.encoder import EncoderClassifier

    return EncoderClassifier.load(run_dir), config


def predict_proba(texts: list[str], run_dir: str | Path) -> np.ndarray:
    """Three scores between 0 and 1 per passage, columns in the order of ``LABELS``."""
    model, _ = load_model(run_dir)
    return model.predict_proba(texts)
