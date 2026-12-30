"""Merge-gate integrity checks for shapes, NaN/Inf safety, schema, and scaler bounds.

Executed on every pull request into `main` via `pytest tests/test_shapes.py -v`.
Can also run directly with `python tests/test_shapes.py` when pytest is unavailable.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from evaluation.master_benchmark import compute_tp_asr

try:
    import pytest
except ImportError:  # pragma: no cover - allows standalone execution without pytest
    pytest = None


class _LocalSkip(Exception):
    """Fallback skip exception when running without pytest."""


def _skip(reason: str) -> None:
    if pytest is not None:
        pytest.skip(reason)
    raise _LocalSkip(reason)


def assert_valid_feature_matrix(
    X: np.ndarray,
    expected_features: int | None = None,
    max_abs_bound: float = 1e4,
    name: str = "X",
) -> None:
    """Validate 2D shape, finite values, and standardized magnitude bounds."""
    assert isinstance(X, np.ndarray), f"{name} must be a numpy ndarray."
    assert X.ndim == 2, f"{name} must be 2D, got shape {X.shape}."
    assert X.shape[0] > 0 and X.shape[1] > 0, f"{name} must be non-empty, got {X.shape}."
    if expected_features is not None:
        assert X.shape[1] == expected_features, (
            f"{name} expected {expected_features} features, got {X.shape[1]}."
        )
    assert np.isfinite(X).all(), f"{name} contains NaN or Inf values."
    max_abs = float(np.max(np.abs(X)))
    assert max_abs <= max_abs_bound, (
        f"{name} max |value|={max_abs:.2f} exceeds bound {max_abs_bound}."
    )


def assert_valid_labels(y: np.ndarray, expected_rows: int, name: str = "y") -> None:
    """Validate 1D binary {0, 1} label vector alignment."""
    assert isinstance(y, np.ndarray), f"{name} must be a numpy ndarray."
    assert y.ndim == 1, f"{name} must be 1D, got shape {y.shape}."
    assert y.shape[0] == expected_rows, (
        f"{name} length {y.shape[0]} != expected rows {expected_rows}."
    )
    assert np.isfinite(y).all(), f"{name} contains NaN or Inf values."
    unique_vals = set(np.unique(y).tolist())
    assert unique_vals.issubset({0, 1}), f"{name} has invalid label values: {unique_vals}."


def test_directory_structure_exists() -> None:
    """Verify all shared directories and entry files from Section 4.3 exist."""
    required_dirs = [
        config.DATA_DIR,
        config.RAW_DATA_DIR,
        config.FROZEN_SPLITS_DIR,
        config.MODELS_DIR,
        config.CHECKPOINTS_DIR,
        config.CONSTRAINTS_DIR,
        config.ATTACKS_DIR,
        config.GENERATED_ADV_DIR,
        config.DEFENSES_DIR,
        config.HARDENED_MODELS_DIR,
        config.EVALUATION_DIR,
        config.RESULTS_DIR,
    ]
    for directory in required_dirs:
        assert directory.is_dir(), f"Missing required directory: {directory}"

    required_files = [
        config.PROJECT_ROOT / ".gitattributes",
        config.PROJECT_ROOT / ".gitignore",
        config.PROJECT_ROOT / "requirements.txt",
        config.PROJECT_ROOT / "config.py",
        config.FEATURE_SCHEMA_PATH,
        config.DATA_DIR / "data_pipeline.py",
        config.MODELS_DIR / "wrappers.py",
        config.CONSTRAINTS_DIR / "domain_constraints.py",
        config.CONSTRAINTS_DIR / "realism_auditor.py",
        config.ATTACKS_DIR / "whitebox_attacks.py",
        config.ATTACKS_DIR / "blackbox_attacks.py",
        config.DEFENSES_DIR / "defenses.py",
        config.EVALUATION_DIR / "master_benchmark.py",
    ]
    for file_path in required_files:
        assert file_path.is_file(), f"Missing required file: {file_path}"


def test_config_invariants() -> None:
    """Verify split proportions, epsilon budgets, and class label constants."""
    ratio_sum = sum(config.SPLIT_RATIOS.values())
    assert abs(ratio_sum - 1.0) < 1e-9, f"Split ratios must sum to 1.0, got {ratio_sum}."
    train_pool = config.SPLIT_RATIOS["train_main"] + config.SPLIT_RATIOS["train_shadow"]
    shadow_share = config.SPLIT_RATIOS["train_shadow"] / train_pool
    assert abs(shadow_share - 0.20) < 1e-9, (
        f"Shadow slice must be 20% of training pool, got {shadow_share:.4f}."
    )
    assert config.EPSILONS == sorted(config.EPSILONS) and all(e > 0 for e in config.EPSILONS)
    assert config.CLASS_NAMES == {0: "Benign", 1: "Attack"}
    assert config.SAMPLE_SIZE == 2000
    assert config.TEST_MAL_SUBSET_SIZE == 1000


def test_feature_schema_structure() -> None:
    """Validate constraints/feature_schema.json structure and disjoint category sets."""
    with config.FEATURE_SCHEMA_PATH.open("r", encoding="utf-8") as handle:
        schema: dict[str, Any] = json.load(handle)

    required_keys = {
        "schema_version",
        "frozen",
        "dataset",
        "dropped_columns",
        "ordered_features",
        "categories",
        "feature_bounds",
        "derived_formulas",
    }
    assert required_keys.issubset(schema.keys()), (
        f"Schema missing keys: {required_keys - set(schema.keys())}"
    )

    expected_cats = {"immutable", "mutable_integer", "mutable_continuous", "derived_rate"}
    categories = schema["categories"]
    assert set(categories.keys()) == expected_cats, (
        f"Category keys mismatch: {set(categories.keys())}"
    )

    seen: set[str] = set()
    for cat_name, cols in categories.items():
        assert isinstance(cols, list), f"Category {cat_name} must be a list."
        overlap = seen.intersection(cols)
        assert not overlap, f"Duplicate feature(s) across categories: {overlap}"
        seen.update(cols)

    ordered = schema["ordered_features"]
    assert isinstance(ordered, list)
    assert len(ordered) == len(set(ordered)), "ordered_features must not contain duplicates."

    if schema["frozen"]:
        assert len(ordered) > 0, "Frozen schema must define non-empty ordered_features."
        assert seen == set(ordered), (
            "Frozen schema categories must partition ordered_features completely."
        )


def test_array_validation_and_tp_asr_helpers() -> None:
    """Smoke-test array checks and TP-only ASR calculation on synthetic data."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    X_ok = rng.normal(0.0, 1.0, size=(32, 10)).astype(np.float32)
    y_ok = rng.integers(0, 2, size=32)
    assert_valid_feature_matrix(X_ok, expected_features=10, name="synthetic_ok")
    assert_valid_labels(y_ok, expected_rows=32, name="synthetic_y")

    X_nan = X_ok.copy()
    X_nan[0, 0] = np.nan
    try:
        assert_valid_feature_matrix(X_nan, expected_features=10, name="synthetic_nan")
        raise AssertionError("Expected NaN array to fail validation.")
    except AssertionError:
        pass

    # Verify TP-only ASR ignores benign rows and already-missed attacks (FN).
    y_true = np.array([0, 1, 1, 1])
    y_clean = np.array([0, 1, 1, 0])  # 2 true-positive attacks (indices 1 and 2)
    y_adv = np.array([1, 0, 1, 0])    # 1 of 2 TPs flipped to benign -> ASR = 0.5
    assert abs(compute_tp_asr(y_true, y_clean, y_adv) - 0.5) < 1e-9


def test_sample_split_integrity() -> None:
    """Validate Hour-6 X_sample.npy and y_sample.npy once frozen."""
    x_path = config.FROZEN_SPLITS_DIR / "X_sample.npy"
    y_path = config.FROZEN_SPLITS_DIR / "y_sample.npy"
    if not x_path.exists() or not y_path.exists():
        _skip("Awaiting Hour-6 X_sample.npy / y_sample.npy freeze.")

    X_sample = np.load(x_path)
    y_sample = np.load(y_path)

    with config.FEATURE_SCHEMA_PATH.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    expected_dim = len(schema["ordered_features"]) if schema.get("frozen") else None

    assert_valid_feature_matrix(X_sample, expected_features=expected_dim, name="X_sample")
    assert_valid_labels(y_sample, expected_rows=X_sample.shape[0], name="y_sample")


def test_frozen_splits_integrity() -> None:
    """Validate Day-2 frozen splits, feature alignment, and scaler statistics."""
    split_names = ["train_main", "train_shadow", "val", "test"]
    missing = [
        name
        for name in split_names
        if not (config.FROZEN_SPLITS_DIR / f"X_{name}.npy").exists()
        or not (config.FROZEN_SPLITS_DIR / f"y_{name}.npy").exists()
    ]
    if missing:
        _skip(f"Awaiting Day-2 frozen splits ({', '.join(missing)}).")

    with config.FEATURE_SCHEMA_PATH.open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    expected_dim = len(schema["ordered_features"]) if schema.get("frozen") else None

    loaded_dims: set[int] = set()
    for name in split_names:
        X = np.load(config.FROZEN_SPLITS_DIR / f"X_{name}.npy")
        y = np.load(config.FROZEN_SPLITS_DIR / f"y_{name}.npy")
        assert_valid_feature_matrix(X, expected_features=expected_dim, name=f"X_{name}")
        assert_valid_labels(y, expected_rows=X.shape[0], name=f"y_{name}")
        loaded_dims.add(X.shape[1])

        if name == "train_main":
            col_means = np.mean(X, axis=0)
            assert np.max(np.abs(col_means)) < 0.05, (
                "X_train_main should be centered near 0 by train-only StandardScaler."
            )

    assert len(loaded_dims) == 1, f"Inconsistent feature widths across splits: {loaded_dims}"

    mal_1k_path = config.FROZEN_SPLITS_DIR / "X_test_mal_1k.npy"
    if mal_1k_path.exists():
        X_mal_1k = np.load(mal_1k_path)
        assert X_mal_1k.shape[0] == config.TEST_MAL_SUBSET_SIZE, (
            f"X_test_mal_1k must have {config.TEST_MAL_SUBSET_SIZE} rows, got {X_mal_1k.shape[0]}."
        )
        assert_valid_feature_matrix(
            X_mal_1k, expected_features=next(iter(loaded_dims)), name="X_test_mal_1k"
        )


def test_defenses_mask_and_restricted_wrapper() -> None:
    """Validate Member 5 restricted-feature masking/wrapper on small stand-in data only."""
    from sklearn.dummy import DummyClassifier

    from defenses.defenses import RestrictedFeatureClassifier, apply_feature_mask

    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 6)).astype(np.float32)
    y = np.array([0, 1] * 10, dtype=np.int64)

    masked = apply_feature_mask(X, [1, 4])
    assert masked.shape == X.shape
    assert np.allclose(masked[:, [1, 4]], 0.0)
    assert np.allclose(masked[:, [0, 2, 3, 5]], X[:, [0, 2, 3, 5]])

    base = DummyClassifier(strategy="most_frequent")
    wrapper = RestrictedFeatureClassifier(model=base, dropped_indices=[1, 4], n_features=6)
    wrapper.fit(X, y)
    preds = wrapper.predict(X)
    probs = wrapper.predict_proba(X)
    assert preds.shape == (20,)
    assert probs.shape == (20, 2)
    assert set(np.unique(preds).tolist()).issubset({0, 1})
    # Wrapper must keep mask metadata and enforce expected width.
    assert wrapper.dropped_indices_ == [1, 4]
    try:
        wrapper.predict(X[:, :5])
        raise AssertionError("Expected wrong-width input to fail.")
    except ValueError:
        pass


def test_master_benchmark_metric_helpers() -> None:
    """Validate Member 5 benchmark metric helpers (no real artifacts written)."""
    from evaluation.master_benchmark import (
        _binary_metrics,
        _is_mal1k_attack,
        _per_family_metrics,
        _require_file,
    )

    y_true = np.array([0, 0, 1, 1, 1], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 0, 1], dtype=np.int64)
    scores = np.array([0.1, 0.8, 0.9, 0.2, 0.7], dtype=np.float64)
    m = _binary_metrics(y_true, y_pred, scores)
    assert m["tp"] == 2.0 and m["tn"] == 1.0 and m["fp"] == 1.0 and m["fn"] == 1.0
    assert abs(m["attack_recall"] - (2 / 3)) < 1e-9
    assert abs(m["fpr"] - 0.5) < 1e-9
    assert 0.0 <= m["macro_f1"] <= 1.0

    fam = np.array(["DoS", "DoS", "PortScan", "Benign", "PortScan"])
    fam_rows = _per_family_metrics(y_true, y_pred, fam)
    by_name = {row["family"]: row for row in fam_rows}
    # DoS: two benign rows, one false positive.
    assert by_name["DoS"]["attack_rows"] == 0
    assert by_name["DoS"]["benign_rows"] == 2
    assert by_name["DoS"]["benign_fp"] == 1
    # PortScan: two malicious rows, both detected.
    assert by_name["PortScan"]["attack_rows"] == 2
    assert by_name["PortScan"]["attack_detected_tp"] == 2
    assert by_name["PortScan"]["attack_missed_fn"] == 0
    # Benign family bucket: one malicious row missed.
    assert by_name["Benign"]["attack_rows"] == 1
    assert by_name["Benign"]["attack_missed_fn"] == 1

    missing = config.PROJECT_ROOT / "definitely_missing_artifact.npy"
    try:
        _require_file(missing, "Member X", "test artifact")
        raise AssertionError("Expected missing artifact to raise.")
    except FileNotFoundError as exc:
        msg = str(exc)
        assert "Member X" in msg
        assert "definitely_missing_artifact.npy" in msg

    # Regression: deepfool/zoo/mal1k sets belong to X_test_mal_1k (audit_attacks.py rule).
    assert _is_mal1k_attack("ann_baseline_deepfool_constrained") is True
    assert _is_mal1k_attack("cnn_baseline_zoo_eps0.10_constrained") is True
    assert _is_mal1k_attack("ann_baseline_pgd_eps0.10_constrained_mal1k") is True
    assert _is_mal1k_attack("ann_baseline_pgd_eps0.10_constrained") is False
    assert _is_mal1k_attack("ann_baseline_fgsm_eps0.05_unconstrained") is False


def test_restricted_torch_model_trains_with_mask() -> None:
    """Member 5 fix: restricted torch training runs on tiny stand-in data (masked, weighted)."""
    try:
        import torch  # noqa: F401
    except Exception:
        _skip("torch not installed; skipping restricted torch training smoke test.")
    try:
        from models.wrappers import build_ann_classifier  # noqa: F401
    except Exception:
        _skip("M1 wrappers/ART deps unavailable; skipping restricted torch training smoke test.")

    from defenses.defenses import train_restricted_feature_model

    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 8)).astype(np.float32)
    y = np.array([0] * 54 + [1] * 10, dtype=np.int64)  # imbalanced like IDS
    wrapper = train_restricted_feature_model("ann", X, y, dropped_indices=[1, 3])
    assert wrapper.dropped_indices_ == [1, 3]
    preds = wrapper.predict(X)
    assert preds.shape == (64,)
    assert set(np.unique(preds).tolist()).issubset({0, 1})
    # Ensure mask is actually applied (dropped cols zeroed in wrapper transform).
    masked = wrapper._mask(X)
    assert np.allclose(masked[:, [1, 3]], 0.0)


def test_projected_attack_proxy_applies_projector() -> None:
    """Member 5: adversarial training must route PGD outputs through M4 projector."""
    try:
        from art.attacks.attack import EvasionAttack
    except Exception:
        _skip("ART not installed; skipping projected-attack proxy test.")

    from defenses.defenses import _make_projected_attack

    class _DummyAttack(EvasionAttack):
        _estimator_requirements = ()

        def __init__(self):
            super().__init__(estimator=None)

        def generate(self, x, y=None, **kwargs):
            return np.asarray(x, dtype=np.float32) + 10.0

    calls = {}

    def projector(x_adv, x_orig):
        calls["called"] = True
        calls["x_adv_shape"] = np.asarray(x_adv).shape
        calls["x_orig_shape"] = np.asarray(x_orig).shape
        # deterministic projection marker: clip back to orig + 1
        return np.asarray(x_orig, dtype=np.float32) + 1.0

    attack = _make_projected_attack(_DummyAttack(), projector)
    x = np.zeros((5, 4), dtype=np.float32)
    y = np.array([1, 1, 0, 1, 0], dtype=np.int64)
    out = attack.generate(x=x, y=y)
    assert calls.get("called") is True
    assert calls["x_adv_shape"] == (5, 4)
    assert calls["x_orig_shape"] == (5, 4)
    assert np.allclose(out, x + 1.0)
    assert not np.allclose(out, x + 10.0)


def test_adversarial_training_uses_balanced_class_weights() -> None:
    """Member 5 fix: ART PyTorchClassifier adversarial training restores M1's balanced loss."""
    try:
        import torch  # noqa: F401
        from models.wrappers import build_ann_classifier, wrap_with_art  # noqa: F401
    except Exception:
        _skip("torch/ART/M1 wrappers unavailable; skipping balanced-loss test.")

    from defenses.defenses import _apply_balanced_class_weights

    rng = np.random.default_rng(0)
    X = rng.normal(size=(32, 8)).astype(np.float32)
    y = np.array([0] * 26 + [1] * 6, dtype=np.int64)
    est = wrap_with_art(build_ann_classifier(8, 2), (8,), (-10.0, 10.0))
    _apply_balanced_class_weights(est, y)
    weights = est.loss.weight.detach().cpu().numpy()
    assert weights.shape == (2,)
    assert weights[1] > weights[0] > 0.0
    assert np.isclose(weights[0], 32.0 / (2.0 * 26.0), atol=1e-5)
    assert np.isclose(weights[1], 32.0 / (2.0 * 6.0), atol=1e-5)


def test_master_benchmark_discovers_and_evaluates_m3_sidecars() -> None:
    """Regression: M5 benchmark skips M3 helper suffixes and separates IDSGAN X_val rows."""
    import tempfile
    from unittest import mock

    from evaluation import master_benchmark as mb

    class _AlwaysAttack:
        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            probs = np.zeros((len(X), 2), dtype=np.float64)
            probs[:, 1] = 0.9
            return probs

    class _FlipFirstRow:
        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            probs = np.zeros((len(X), 2), dtype=np.float64)
            probs[:, 1] = 0.9
            if len(X) > 0 and float(X[0, 0]) > 5.0:
                probs[0] = [0.9, 0.1]
            return probs

    with tempfile.TemporaryDirectory() as tmp:
        adv_dir = Path(tmp)
        X_orig = np.zeros((2, 4), dtype=np.float32)
        X_adv = X_orig.copy()
        X_adv[0, 0] = 10.0
        y = np.array([1, 1], dtype=np.int64)

        for stem in ("idsgan", "surrogate_transfer", "zoo_ann"):
            np.save(adv_dir / f"{stem}.npy", X_adv)
            np.save(adv_dir / f"{stem}_orig.npy", X_orig)
            np.save(adv_dir / f"{stem}_y.npy", y)
            np.save(adv_dir / f"{stem}_y_pred_clean.npy", y)
            np.save(adv_dir / f"{stem}_y_pred_adv.npy", np.array([0, 1], dtype=np.int64))

        with mock.patch.object(config, "GENERATED_ADV_DIR", adv_dir):
            discovered = [p.name for p in mb._discover_adversarial_sets()]
            assert discovered == ["idsgan.npy", "surrogate_transfer.npy", "zoo_ann.npy"]
            rows = mb._evaluate_adversarial_sets(
                {"ann_baseline": _FlipFirstRow(), "rf_baseline": _AlwaysAttack()},
                X_orig,
                y,
                np.array(["DDoS", "DDoS"]),
            )

        by_key = {(r["attack_file"], r["model"]): r for r in rows}
        assert by_key[("idsgan.npy", "ann_baseline")]["subset"] == "val_malicious"
        assert by_key[("idsgan.npy", "ann_baseline")]["scenario"] == "blackbox_val"
        assert abs(by_key[("idsgan.npy", "ann_baseline")]["asr_tp_only"] - 0.5) < 1e-9
        assert abs(by_key[("idsgan.npy", "ann_baseline")]["clean_attack_recall"] - 1.0) < 1e-9
        assert by_key[("idsgan.npy", "ann_baseline")]["n_clean_tp"] == 2
        assert abs(by_key[("idsgan.npy", "rf_baseline")]["asr_tp_only"] - 0.0) < 1e-9
        assert abs(by_key[("idsgan.npy", "rf_baseline")]["clean_attack_recall"] - 1.0) < 1e-9
        assert by_key[("surrogate_transfer.npy", "ann_baseline")]["scenario"] == "blackbox_transfer"
        assert ("zoo_ann.npy", "ann_baseline") in by_key
        assert ("zoo_ann.npy", "rf_baseline") not in by_key


def test_day5_restricted_loader_masks_dropped_features() -> None:
    """Regression: M2 Day-5 loader unwraps dict checkpoints and zeroes dropped feature grads."""
    import tempfile

    try:
        import torch
    except Exception:
        _skip("torch not installed; skipping Day-5 restricted loader test.")
    try:
        from attacks.whitebox_attacks import _load_restricted_torch_module
        from models.wrappers import build_ann_classifier
    except Exception:
        _skip("M1/M2 ART deps unavailable; skipping Day-5 restricted loader test.")

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "ann_restricted.pt"
        base = build_ann_classifier(input_dim=6, num_classes=2)
        torch.save(
            {
                "state_dict": base.state_dict(),
                "dropped_indices": [1, 4],
                "n_features": 6,
                "model_type": "ann",
            },
            ckpt,
        )
        masked = _load_restricted_torch_module(ckpt, n_features=6)
        x = torch.randn(4, 6, requires_grad=True)
        out = masked(x)
        loss = out.sum()
        loss.backward()
        assert torch.allclose(x.grad[:, [1, 4]], torch.zeros_like(x.grad[:, [1, 4]]))
        x2 = x.detach().clone()
        x2[:, [1, 4]] += 999.0
        assert torch.allclose(masked(x.detach()), masked(x2))


def _run_standalone() -> int:
    tests = [
        test_directory_structure_exists,
        test_config_invariants,
        test_feature_schema_structure,
        test_array_validation_and_tp_asr_helpers,
        test_sample_split_integrity,
        test_frozen_splits_integrity,
        test_defenses_mask_and_restricted_wrapper,
        test_master_benchmark_metric_helpers,
        test_restricted_torch_model_trains_with_mask,
        test_projected_attack_proxy_applies_projector,
        test_adversarial_training_uses_balanced_class_weights,
        test_master_benchmark_discovers_and_evaluates_m3_sidecars,
        test_day5_restricted_loader_masks_dropped_features,
    ]
    passed = 0
    skipped = 0
    for fn in tests:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
            passed += 1
        except _LocalSkip as exc:
            print(f"[SKIP] {fn.__name__}: {exc}")
            skipped += 1
    print(f"\nSummary: {passed} passed, {skipped} skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
