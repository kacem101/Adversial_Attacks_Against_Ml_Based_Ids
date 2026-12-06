"""Four-step semantic domain-constraint projection for network flow perturbations.

Owner: Member 4 (Domain-Constraint & Realism Lead).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

import config


def load_feature_schema(schema_path: Path = config.FEATURE_SCHEMA_PATH) -> dict[str, Any]:
    """Load and return the frozen feature schema JSON specification."""
    with schema_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def project_adversarial_examples(
    X_adv_scaled: np.ndarray,
    X_orig_scaled: np.ndarray,
    scaler: Any,
    schema: dict[str, Any],
) -> np.ndarray:
    """Project scaled adversarial samples onto valid CICFlowMeter domain constraints.

    Expected 4-step pipeline:
    1. Inverse-transform scaled samples back to raw physical units.
    2. Restore immutable features, clip bounds, and round mutable-integer counts.
    3. Recompute derived-rate features deterministically (e.g., Flow Bytes/s).
    4. Re-apply the frozen StandardScaler transformation.
    """
    raise NotImplementedError("Member 4: implement 4-step domain constraint projection.")
