"""Black-box surrogate transfer, query-limited ZOO, and IDSGAN attacks.

Owner: Member 3 (Black-Box & IDSGAN Lead).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def train_shadow_surrogate(
    X_shadow: np.ndarray,
    y_shadow: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Any:
    """Train a local PyTorch MLP surrogate strictly on the disjoint shadow split."""
    raise NotImplementedError("Member 3: implement shadow surrogate model training.")


def run_zoo_attack(
    estimator: Any,
    X_mal_1k: np.ndarray,
    y_mal_1k: np.ndarray,
    max_iter: int = 50,
) -> np.ndarray:
    """Run query-limited ART ZooAttack on the fixed 1,000-sample malicious subset."""
    raise NotImplementedError("Member 3: implement ZOO black-box attack.")


def train_idsgan(
    X_train_main: np.ndarray,
    y_train_main: np.ndarray,
    surrogate: Any,
    schema: dict[str, Any],
) -> Any:
    """Train a WGAN-based IDSGAN generator over mutable flow features."""
    raise NotImplementedError("Member 3: implement IDSGAN training and generation.")
