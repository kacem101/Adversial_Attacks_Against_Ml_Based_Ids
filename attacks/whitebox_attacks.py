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


def run_day3_baselines(
    models_to_run: tuple[str, ...] = ("ann", "cnn"),
    run_unconstrained: bool = True,
    run_constrained: bool = True,
) -> dict[str, dict[str, float]]:
    """Run Day-3 white-box attacks against frozen ann_baseline and cnn_baseline."""
    import json
    from models.wrappers import load_baseline_models, wrap_with_art

    meta_path = config.CHECKPOINTS_DIR / "baseline_metadata.json"
    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    n_features = int(meta["n_features"])
    clip_vals = tuple(meta["clip_values"])

    X_test = np.load(config.FROZEN_SPLITS_DIR / "X_test.npy").astype(np.float32)
    y_test = np.load(config.FROZEN_SPLITS_DIR / "y_test.npy")
    X_mal = np.load(config.FROZEN_SPLITS_DIR / "X_test_mal_1k.npy").astype(np.float32)
    y_mal = np.load(config.FROZEN_SPLITS_DIR / "y_test_mal_1k.npy")

    projector = None
    if run_constrained:
        try:
            cand = make_domain_projector()
            _ = cand(X_mal[:2], X_mal[:2])
            projector = cand
        except NotImplementedError:
            print(
                "[DAY 3 NOTICE] domain_constraints.py is not merged yet (PR #3). "
                "Running unconstrained attacks only for now."
            )

    raw_models = load_baseline_models()
    all_results: dict[str, dict[str, float]] = {}

    for key in models_to_run:
        model = raw_models[key]
        est_clipped = wrap_with_art(model, input_shape=(n_features,), clip_values=clip_vals)
        est_deepfool = wrap_with_art(model, input_shape=(n_features,), clip_values=None)
        model_name = f"{key}_baseline"

        mask = build_mutable_mask_from_schema()
        out_dir = config.GENERATED_ADV_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        model_results: dict[str, float] = {}

        idx_test = np.flatnonzero(true_positive_mask(est_clipped, X_test, y_test))
        idx_mal = np.flatnonzero(true_positive_mask(est_deepfool, X_mal, y_mal))
        np.save(out_dir / f"{model_name}_test_tp_idx.npy", idx_test)
        np.save(out_dir / f"{model_name}_mal1k_tp_idx.npy", idx_mal)

        X_tp, y_tp = X_test[idx_test], y_test[idx_test]
        X_m_tp, y_m_tp = X_mal[idx_mal], y_mal[idx_mal]

        modes = []
        if run_unconstrained:
            modes.append("unconstrained")
        if projector is not None:
            modes.append("constrained")

        for method in ("fgsm", "pgd"):
            for eps in config.EPSILONS:
                for mode in modes:
                    constrained = mode == "constrained"
                    X_adv = run_whitebox_attack(
                        est_clipped,
                        X_tp,
                        y_tp,
                        method,
                        eps,
                        projector=projector if constrained else None,
                        mutable_mask=mask if constrained else None,
                    )
                    name = f"{model_name}_{method}_eps{eps:.2f}_{mode}"
                    np.save(out_dir / f"{name}.npy", X_adv)
                    model_results[name] = attack_success_rate(est_clipped, X_tp, y_tp, X_adv)
                    print(f"{name}: ASR={model_results[name]:.4f} (n={len(X_tp)})")

        for mode in modes:
            constrained = mode == "constrained"
            X_adv = run_whitebox_attack(
                est_deepfool,
                X_m_tp,
                y_m_tp,
                "deepfool",
                0.0,
                projector=projector if constrained else None,
            )
            name = f"{model_name}_deepfool_{mode}"
            np.save(out_dir / f"{name}.npy", X_adv)
            model_results[name] = attack_success_rate(est_deepfool, X_m_tp, y_m_tp, X_adv)
            print(f"{name}: ASR={model_results[name]:.4f} (n={len(X_m_tp)})")

        all_results[model_name] = model_results

    return all_results


def run_inloop_projected_pgd(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float,
    projector: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    mutable_mask: np.ndarray | None = None,
    max_iter: int = 20,
    clip_to_eps: bool = True,
) -> np.ndarray:
    """Run PGD with per-step domain projection (and optional L-inf clamping).

    Mitigates the Day-3 derived-rate cascade where post-hoc projection of short
    flows can overshoot the nominal scaled epsilon budget.
    """
    if epsilon < 0:
        raise ValueError(f"epsilon must be >= 0, got {epsilon}.")
    X_orig = np.asarray(X, dtype=np.float32)
    if epsilon == 0:
        return X_orig.copy()

    y_in = np.asarray(y)
    eps_step = min(epsilon, max(epsilon / 10.0, 1e-4))
    step_attack = ProjectedGradientDescent(
        estimator=estimator,
        eps=eps_step,
        eps_step=eps_step,
        max_iter=1,
        num_random_init=0,
        verbose=False,
    )
    mask_arr = None if mutable_mask is None else np.asarray(mutable_mask, dtype=np.float32)
    X_cur = X_orig.copy()

    for _ in range(max_iter):
        if mask_arr is not None:
            X_next = step_attack.generate(x=X_cur, y=y_in, mask=mask_arr)
        else:
            X_next = step_attack.generate(x=X_cur, y=y_in)
        X_next = np.clip(X_next, X_orig - epsilon, X_orig + epsilon).astype(np.float32)
        if projector is not None:
            X_next = projector(X_next, X_orig)
            if clip_to_eps:
                X_next = np.clip(X_next, X_orig - epsilon, X_orig + epsilon).astype(np.float32)
        X_cur = np.asarray(X_next, dtype=np.float32)

    if projector is not None:
        X_cur = projector(X_cur, X_orig)
    return np.asarray(X_cur, dtype=np.float32)


def _load_restricted_torch_module(path: Path, n_features: int) -> Any:
    """Load a restricted torch dict checkpoint into a differentiable masked nn.Module."""
    import torch
    import torch.nn as nn
    from models.wrappers import build_ann_classifier, build_cnn_classifier

    class _MaskedTorchClassifier(nn.Module):
        def __init__(self, base: nn.Module, dropped_indices: list[int], width: int) -> None:
            super().__init__()
            self.base = base
            keep = torch.ones(width, dtype=torch.float32)
            for idx in dropped_indices:
                i = int(idx)
                if i < 0 or i >= width:
                    raise ValueError(
                        f"Restricted checkpoint {path.name} has out-of-range dropped index {i} for width {width}."
                    )
                keep[i] = 0.0
            self.register_buffer("keep_mask", keep)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x * self.keep_mask)

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(
            f"Restricted torch checkpoint {path.name} must be a dict containing "
            "'state_dict', 'dropped_indices', and 'model_type'."
        )
    model_type = str(payload.get("model_type", "")).lower()
    if model_type not in {"ann", "cnn"}:
        raise ValueError(
            f"Restricted torch checkpoint {path.name} has invalid model_type={model_type!r}."
        )
    width = int(payload.get("n_features", n_features))
    if width != n_features:
        raise ValueError(
            f"Restricted torch checkpoint {path.name} expects n_features={width}, got {n_features}."
        )
    dropped = [int(i) for i in payload.get("dropped_indices", [])]
    builder = build_ann_classifier if model_type == "ann" else build_cnn_classifier
    base = builder(input_dim=width, num_classes=2)
    base.load_state_dict(payload["state_dict"])
    base.eval()
    wrapped = _MaskedTorchClassifier(base, dropped, width)
    wrapped.eval()
    return wrapped


def run_day5_adaptive(
    epsilons: list[float] = config.EPSILONS,
    include_inloop: bool = True,
) -> dict[str, dict[str, float]]:
    """Run Day-5 adaptive constrained PGD against frozen defended checkpoints."""
    import json
    import torch
    from models.wrappers import (
        DifferentiableSubEnsemble,
        build_ann_classifier,
        build_cnn_classifier,
        load_torch_model,
        wrap_with_art,
    )

    meta_path = config.CHECKPOINTS_DIR / "baseline_metadata.json"
    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    n_features = int(meta["n_features"])
    clip_vals = tuple(meta["clip_values"])

    X_test = np.load(config.FROZEN_SPLITS_DIR / "X_test.npy").astype(np.float32)
    y_test = np.load(config.FROZEN_SPLITS_DIR / "y_test.npy")

    projector = make_domain_projector()
    mask = build_mutable_mask_from_schema()
    hardened_dir = config.HARDENED_MODELS_DIR
    out_dir = config.GENERATED_ADV_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    class _MaskedTorchModule(torch.nn.Module):
        def __init__(self, base: torch.nn.Module, dropped_indices: list[int], n_feat: int) -> None:
            super().__init__()
            self.base = base
            mask_vec = torch.ones(n_feat, dtype=torch.float32)
            if dropped_indices:
                mask_vec[dropped_indices] = 0.0
            self.register_buffer("feature_mask", mask_vec)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x * self.feature_mask)

    def _load_defended_torch(path: Path, builder: Any) -> Any:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "state_dict" in payload:
            base = builder(input_dim=int(payload.get("n_features", n_features)), num_classes=2)
            base.load_state_dict(payload["state_dict"])
            base.eval()
            dropped = [int(i) for i in payload.get("dropped_indices", [])]
            if dropped:
                wrapped = _MaskedTorchModule(base, dropped, n_features)
                wrapped.eval()
                return wrapped
            return base
        return load_torch_model(path, builder, input_dim=n_features)

    targets: dict[str, Any] = {}
    ckpt_specs = [
        ("ann_adv", hardened_dir / "ann_adv.pt", build_ann_classifier),
        ("cnn_adv", hardened_dir / "cnn_adv.pt", build_cnn_classifier),
        ("ann_restricted", hardened_dir / "ann_restricted.pt", build_ann_classifier),
        ("cnn_restricted", hardened_dir / "cnn_restricted.pt", build_cnn_classifier),
    ]
    loaded_torch: dict[str, Any] = {}
    for name, path, builder in ckpt_specs:
        if path.exists():
            m = _load_defended_torch(path, builder)
            loaded_torch[name] = m
            targets[name] = wrap_with_art(m, input_shape=(n_features,), clip_values=clip_vals)
        else:
            print(f"[DAY 5 SKIP] Missing defended checkpoint: {path}")

    if "ann_adv" in loaded_torch and "cnn_adv" in loaded_torch:
        surrogate = DifferentiableSubEnsemble(loaded_torch["ann_adv"], loaded_torch["cnn_adv"])
        surrogate.eval()
        targets["ensemble_hardened"] = wrap_with_art(
            surrogate, input_shape=(n_features,), clip_values=clip_vals
        )

    if not targets:
        print("[DAY 5 NOTICE] No defended checkpoints found in defenses/hardened_models/ yet.")
        return {}

    all_results: dict[str, dict[str, float]] = {}
    for model_name, est in targets.items():
        idx_test = np.flatnonzero(true_positive_mask(est, X_test, y_test))
        if len(idx_test) == 0:
            raise ValueError(f"No true positives for {model_name} on X_test.")
        np.save(out_dir / f"{model_name}_test_tp_idx.npy", idx_test)
        X_tp, y_tp = X_test[idx_test], y_test[idx_test]

        model_results: dict[str, float] = {}
        for eps in epsilons:
            X_adv = run_whitebox_attack(
                est,
                X_tp,
                y_tp,
                "pgd",
                eps,
                projector=projector,
                adaptive=True,
                mutable_mask=mask,
            )
            name = f"{model_name}_pgd_eps{eps:.2f}_adaptive"
            np.save(out_dir / f"{name}.npy", X_adv)
            model_results[name] = attack_success_rate(est, X_tp, y_tp, X_adv)
            print(f"{name}: ASR={model_results[name]:.4f} (n={len(X_tp)})")

            if include_inloop:
                X_inloop = run_inloop_projected_pgd(
                    est,
                    X_tp,
                    y_tp,
                    eps,
                    projector=projector,
                    mutable_mask=mask,
                )
                inloop_name = f"{model_name}_pgd_eps{eps:.2f}_adaptive_inloop"
                np.save(out_dir / f"{inloop_name}.npy", X_inloop)
                model_results[inloop_name] = attack_success_rate(est, X_tp, y_tp, X_inloop)
                print(f"{inloop_name}: ASR={model_results[inloop_name]:.4f} (n={len(X_tp)})")

        all_results[model_name] = model_results

    return all_results


if __name__ == "__main__":
    import sys

    if "--run-day3" in sys.argv:
        run_day3_baselines()
        raise SystemExit(0)

    if "--run-day5" in sys.argv:
        run_day5_adaptive()
        raise SystemExit(0)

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

    adv_inloop = run_inloop_projected_pgd(
        art_est, X_dummy, y_dummy, 0.10, projector=dummy_projector, mutable_mask=mask, max_iter=5
    )
    assert np.allclose(adv_inloop[:, :5], X_dummy[:, :5]), "In-loop mask broken!"
    print("[SMOKE TEST OK] run_inloop_projected_pgd verified")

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