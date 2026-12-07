"""White-box and adaptive gradient evasion attacks via ART.

Owner: Member 2 (White-Box & Adaptive Attack Lead).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from art.attacks.evasion import (
    BasicIterativeMethod,
    DeepFool,
    FastGradientMethod,
    ProjectedGradientDescent,
)


def run_whitebox_attack(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    method: str,
    epsilon: float,
    projector: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    adaptive: bool = False,
    mutable_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Generate unconstrained, projected, or adaptive white-box adversarial flows.

    mutable_mask: optional 0/1 array of shape (n_features,). 1 = feature may be
    perturbed, 0 = frozen (e.g. immutable fields). Not supported by DeepFool.
    """
    X_in = np.asarray(X, dtype=np.float32)
    y_in = np.asarray(y)
    method_key = method.strip().lower()

    if method_key == "fgsm":
        attack = FastGradientMethod(estimator=estimator, eps=epsilon,)
    elif method_key == "bim":
        attack = BasicIterativeMethod(
            estimator=estimator,
            eps=epsilon,
            eps_step=max(epsilon / 5.0, 1e-4),
            max_iter=10,
           
        )
    elif method_key == "pgd":
        attack = ProjectedGradientDescent(
            estimator=estimator,
            eps=epsilon,
            eps_step=max(epsilon / 10.0, 1e-4),
            max_iter=20,
            num_random_init=1,      # true PGD: random start inside the eps-ball
           
        )
    elif method_key == "deepfool":
        attack = DeepFool(
            classifier=estimator,
            max_iter=50,
            nb_grads=2,             # binary task: only 2 classes
            verbose=False,
        )
    else:
        raise ValueError(
            f"Unsupported white-box method '{method}'. "
            "Choose from: 'fgsm', 'bim', 'pgd', 'deepfool'."
        )

    # `adaptive` is documentation only: the caller passes a defended estimator.
    _ = adaptive

    if mutable_mask is not None and method_key != "deepfool":
        X_adv = attack.generate(x=X_in, y=y_in, mask=np.asarray(mutable_mask, dtype=np.float32))
    else:
        X_adv = attack.generate(x=X_in, y=y_in)

    if projector is not None:
        X_adv = projector(X_in, X_adv)

    return np.asarray(X_adv, dtype=np.float32)


def true_positive_mask(estimator: Any, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Boolean mask of samples that are truly malicious AND currently detected.

    This is the M_TP set used by the ASR definition. Attack only these rows.
    """
    pred = np.argmax(estimator.predict(np.asarray(X, dtype=np.float32)), axis=1)
    return (np.asarray(y) == 1) & (pred == 1)


def attack_success_rate(estimator: Any, X_adv: np.ndarray) -> float:
    """Fraction of (already-TP) adversarial flows now classified as Benign (0)."""
    pred = np.argmax(estimator.predict(np.asarray(X_adv, dtype=np.float32)), axis=1)
    return float(np.mean(pred == 0))


if __name__ == "__main__":
    import torch
    import torch.nn as nn
    from art.estimators.classification import PyTorchClassifier

    rng = np.random.default_rng(42)
    X_dummy = rng.normal(size=(32, 20)).astype(np.float32)
    y_dummy = rng.integers(0, 2, size=(32,), dtype=np.int64)

    dummy_net = nn.Sequential(nn.Linear(20, 16), nn.ReLU(), nn.Linear(16, 2))
    art_est = PyTorchClassifier(
        model=dummy_net,
        loss=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam(dummy_net.parameters(), lr=1e-3),
        input_shape=(20,),
        nb_classes=2,
    )

    for m in ("fgsm", "bim", "pgd", "deepfool"):
        adv = run_whitebox_attack(art_est, X_dummy, y_dummy, method=m, epsilon=0.10)
        assert adv.shape == X_dummy.shape, f"Shape mismatch for {m}"
        assert np.isfinite(adv).all(), f"NaN/Inf in {m} output"
        print(f"[SMOKE TEST OK] {m}: shape={adv.shape}, "
              f"max_diff={np.max(np.abs(adv - X_dummy)):.4f}")

    # Test the mask: freeze the first 5 features, they must not change.
    mask = np.ones(20, dtype=np.float32)
    mask[:5] = 0
    adv = run_whitebox_attack(art_est, X_dummy, y_dummy, "pgd", 0.10, mutable_mask=mask)
    assert np.allclose(adv[:, :5], X_dummy[:, :5]), "Frozen features changed!"
    print("[SMOKE TEST OK] mask: frozen features unchanged")