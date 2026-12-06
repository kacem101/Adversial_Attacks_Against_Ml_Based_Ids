"""White-box and adaptive gradient evasion attacks via ART.

Owner: Member 2 (White-Box & Adaptive Attack Lead).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def run_whitebox_attack(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    method: str,
    epsilon: float,
    projector: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    adaptive: bool = False,
) -> np.ndarray:
    """Generate unconstrained, projected, or adaptive white-box adversarial flows.

    Supported methods target ART implementations of FGSM, BIM, PGD, and DeepFool.
    """
    raise NotImplementedError("Member 2: implement white-box and adaptive attack runner.")
