"""White-box and adaptive gradient evasion attacks via ART.

Owner: Member 2 (White-Box & Adaptive Attack Lead).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
from art.attacks.evasion import (
    BasicIterativeMethod,
    DeepFool,
    FastGradientMethod,
    ProjectedGradientDescent,
)

import config
from constraints.domain_constraints import load_feature_schema, project_adversarial_examples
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


def build_mutable_mask_from_schema(schema_path: Path = config.FEATURE_SCHEMA_PATH) -> np.ndarray:
    """Build 1D {0, 1} mutable feature mask from frozen feature_schema.json."""
    schema = load_feature_schema(schema_path)
    immutable = set(schema["categories"]["immutable"])
    return np.array(
        [0.0 if name in immutable else 1.0 for name in schema["ordered_features"]],
        dtype=np.float32,
    )


def make_domain_projector(
    scaler_path: Path = config.CHECKPOINTS_DIR / "scaler.joblib",
    schema_path: Path = config.FEATURE_SCHEMA_PATH,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Bind frozen scaler and schema into a projector(X_adv, X_orig) callable."""
    scaler = joblib.load(scaler_path)
    schema = load_feature_schema(schema_path)

    def projector(X_adv: np.ndarray, X_orig: np.ndarray) -> np.ndarray:
        return project_adversarial_examples(X_adv, X_orig, scaler, schema)

    return projector


def generate_whitebox_suite(
    estimator: Any,
    model_name: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_mal: np.ndarray,
    y_mal: np.ndarray,
    projector: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    epsilons: list[float] = config.EPSILONS,
    out_dir: Path = config.GENERATED_ADV_DIR,
    adaptive: bool = False,
) -> dict[str, float]:
    """Attack only detected attacks (TP), save .npy files, and return {name: ASR}.

    Constrained runs execute only when a real `projector` is provided.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    mask = build_mutable_mask_from_schema()
    results: dict[str, float] = {}

    sets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for set_name, X, y in (("test", X_test, y_test), ("mal1k", X_mal, y_mal)):
        idx = np.flatnonzero(true_positive_mask(estimator, X, y))
        if len(idx) == 0:
            raise ValueError(f"No true positives in {set_name}: check model and labels.")
        np.save(out_dir / f"{model_name}_{set_name}_tp_idx.npy", idx)
        sets[set_name] = (np.asarray(X, dtype=np.float32)[idx], np.asarray(y)[idx])

    runs: list[tuple[str, float | None, str]] = [
        (m, eps, "test") for m in ("fgsm", "pgd") for eps in epsilons
    ]
    runs.append(("deepfool", None, "mal1k"))
    modes = ["unconstrained"] + (["constrained"] if projector is not None else [])

    for method, eps, set_name in runs:
        X, y = sets[set_name]
        for mode in modes:
            constrained = mode == "constrained"
            X_adv = run_whitebox_attack(
                estimator,
                X,
                y,
                method,
                0.0 if eps is None else eps,
                projector=projector if constrained else None,
                adaptive=adaptive,
                mutable_mask=mask if constrained and method != "deepfool" else None,
            )
            tag = method if eps is None else f"{method}_eps{eps:.2f}"
            name = f"{model_name}_{tag}_{mode}"
            np.save(out_dir / f"{name}.npy", X_adv)
            results[name] = attack_success_rate(estimator, X, y, X_adv)
            print(f"{name}: ASR={results[name]:.4f} (n={len(X)})")

    return results


if __name__ == "__main__":
    import tempfile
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

    mask = np.ones(20, dtype=np.float32)
    mask[:5] = 0
    for m in ("fgsm", "bim", "pgd"):
        adv = run_whitebox_attack(art_est, X_dummy, y_dummy, m, 0.10, mutable_mask=mask)
        assert np.allclose(adv[:, :5], X_dummy[:, :5]), f"Frozen features changed in {m}!"
    print("[SMOKE TEST OK] mutable_mask: frozen features unchanged for fgsm/bim/pgd")

    def dummy_projector(x_adv: np.ndarray, x_orig: np.ndarray) -> np.ndarray:
        out = x_adv.copy()
        out[:, :3] = x_orig[:, :3]
        return out

    adv_proj = run_whitebox_attack(
        art_est, X_dummy, y_dummy, "pgd", 0.10, projector=dummy_projector
    )
    assert np.allclose(adv_proj[:, :3], X_dummy[:, :3]), "Projector argument order broken!"
    print("[SMOKE TEST OK] projector: (X_adv, X_orig) order verified")

    real_mask = build_mutable_mask_from_schema()
    n_features = len(real_mask)
    n_immutable = int(np.sum(real_mask == 0.0))
    print(f"[SMOKE TEST OK] schema mask: total={n_features}, immutable={n_immutable}")

    x_sample_path = config.FROZEN_SPLITS_DIR / "X_sample.npy"
    y_sample_path = config.FROZEN_SPLITS_DIR / "y_sample.npy"
    if x_sample_path.exists() and y_sample_path.exists():
        X_all = np.load(x_sample_path).astype(np.float32)
        y_all = np.load(y_sample_path)
        benign_idx = np.flatnonzero(y_all == 0)[:64]
        attack_idx = np.flatnonzero(y_all == 1)[:64]
        sel = np.concatenate([benign_idx, attack_idx])
        X_s, y_s = X_all[sel], y_all[sel]

        net68 = nn.Sequential(nn.Linear(n_features, 16), nn.ReLU(), nn.Linear(16, 2))
        est68 = PyTorchClassifier(
            model=net68,
            loss=nn.CrossEntropyLoss(),
            optimizer=torch.optim.Adam(net68.parameters(), lr=1e-2),
            input_shape=(n_features,),
            nb_classes=2,
        )
        est68.fit(X_s, y_s, batch_size=32, nb_epochs=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            res = generate_whitebox_suite(
                est68,
                "dummy68",
                X_s,
                y_s,
                X_all[attack_idx[:32]],
                y_all[attack_idx[:32]],
                projector=dummy_projector,
                epsilons=[0.05],
                out_dir=Path(tmpdir),
            )
            assert len(res) > 0
            print(f"[SMOKE TEST OK] generate_whitebox_suite ran {len(res)} configs on X_sample!")