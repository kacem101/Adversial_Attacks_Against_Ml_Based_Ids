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

from evaluation.master_benchmark import compute_tp_asr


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

    Supported methods: 'fgsm', 'bim', 'pgd', 'deepfool'.
    - `epsilon`: L-inf perturbation budget (must be >= 0). Ignored for 'deepfool'.
    - `projector`: optional callable `projector(X_adv, X_orig) -> X_proj`
      (e.g., wrapping `constraints.domain_constraints.project_adversarial_examples`).
    - `mutable_mask`: optional 1D binary {0, 1} array of shape (n_features,).
      1 = feature may be perturbed, 0 = frozen. Not supported for 'deepfool'.
    - `adaptive`: marks whether `estimator` is a Day-5 defended target.
      Note: PGD uses `num_random_init=1` (seed numpy/torch beforehand for reproducibility).
    """
    if epsilon < 0:
        raise ValueError(f"epsilon must be >= 0, got {epsilon}.")

    X_in = np.asarray(X, dtype=np.float32)
    y_in = np.asarray(y)
    method_key = method.strip().lower()

    if method_key not in {"fgsm", "bim", "pgd", "deepfool"}:
        raise ValueError(
            f"Unsupported white-box method '{method}'. "
            "Choose from: 'fgsm', 'bim', 'pgd', 'deepfool'."
        )

    mask_arr: np.ndarray | None = None
    if mutable_mask is not None:
        if method_key == "deepfool":
            raise ValueError(
                "mutable_mask is not supported for 'deepfool'; pass a projector instead."
            )
        mask_arr = np.asarray(mutable_mask, dtype=np.float32)
        if mask_arr.shape != (X_in.shape[1],):
            raise ValueError(
                f"mutable_mask must have shape ({X_in.shape[1]},), got {mask_arr.shape}."
            )
        if not np.all(np.isin(mask_arr, [0.0, 1.0])):
            raise ValueError("mutable_mask must contain only {0, 1} values.")

    if epsilon == 0 and method_key != "deepfool":
        return X_in.copy()

    if method_key == "fgsm":
        attack = FastGradientMethod(estimator=estimator, eps=epsilon)
    elif method_key == "bim":
        attack = BasicIterativeMethod(
            estimator=estimator,
            eps=epsilon,
            eps_step=min(epsilon, max(epsilon / 5.0, 1e-4)),
            max_iter=10,
        )
    elif method_key == "pgd":
        attack = ProjectedGradientDescent(
            estimator=estimator,
            eps=epsilon,
            eps_step=min(epsilon, max(epsilon / 10.0, 1e-4)),
            max_iter=20,
            num_random_init=1,
            verbose=False,
        )
    else:
        attack = DeepFool(
            classifier=estimator,
            max_iter=50,
            nb_grads=2,
            verbose=False,
        )

    _ = adaptive

    if mask_arr is not None:
        X_adv = attack.generate(x=X_in, y=y_in, mask=mask_arr)
    else:
        X_adv = attack.generate(x=X_in, y=y_in)

    if projector is not None:
        X_adv = projector(np.asarray(X_adv, dtype=np.float32), X_in)

    return np.asarray(X_adv, dtype=np.float32)


def true_positive_mask(estimator: Any, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Boolean mask of samples that are truly malicious AND currently detected (M_TP).

    Assumes 1D binary `y` ({0, 1}) and 2-column classifier output of shape (N, 2).
    """
    pred = np.argmax(estimator.predict(np.asarray(X, dtype=np.float32)), axis=1)
    return (np.asarray(y) == 1) & (pred == 1)


def attack_success_rate(
    estimator: Any,
    X_clean: np.ndarray,
    y_true: np.ndarray,
    X_adv: np.ndarray,
) -> float:
    """Compute TP-only Attack Success Rate by delegating to `compute_tp_asr`."""
    y_pred_clean = np.argmax(estimator.predict(np.asarray(X_clean, dtype=np.float32)), axis=1)
    y_pred_adv = np.argmax(estimator.predict(np.asarray(X_adv, dtype=np.float32)), axis=1)
    return compute_tp_asr(np.asarray(y_true), y_pred_clean, y_pred_adv)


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
        print(
            f"[SMOKE TEST OK] {m}: shape={adv.shape}, "
            f"max_diff={np.max(np.abs(adv - X_dummy)):.4f}"
        )

    # Test mutable_mask across all supported gradient methods.
    mask = np.ones(20, dtype=np.float32)
    mask[:5] = 0
    for m in ("fgsm", "bim", "pgd"):
        adv = run_whitebox_attack(art_est, X_dummy, y_dummy, m, 0.10, mutable_mask=mask)
        assert np.allclose(adv[:, :5], X_dummy[:, :5]), f"Frozen features changed in {m}!"
    print("[SMOKE TEST OK] mutable_mask: frozen features unchanged for fgsm/bim/pgd")

    # Test projector argument order: (X_adv, X_orig).
    def dummy_projector(x_adv: np.ndarray, x_orig: np.ndarray) -> np.ndarray:
        out = x_adv.copy()
        out[:, :3] = x_orig[:, :3]
        return out

    adv_proj = run_whitebox_attack(
        art_est, X_dummy, y_dummy, "pgd", 0.10, projector=dummy_projector
    )
    assert np.allclose(adv_proj[:, :3], X_dummy[:, :3]), "Projector argument order broken!"
    print("[SMOKE TEST OK] projector: (X_adv, X_orig) order verified")

    # Test TP mask and TP-only ASR helper.
    tp = true_positive_mask(art_est, X_dummy, y_dummy)
    asr = attack_success_rate(art_est, X_dummy, y_dummy, adv_proj)
    assert tp.shape == y_dummy.shape and 0.0 <= asr <= 1.0
    print(f"[SMOKE TEST OK] TP count={int(tp.sum())}, TP-only ASR={asr:.4f}")