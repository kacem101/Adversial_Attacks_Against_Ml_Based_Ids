"""Unit tests for Member 3 train-only surrogate augmentation generation.

Uses synthetic matrices, the frozen 68-feature schema, and mocks.
Does not load CIC-IDS2017 frozen splits or write to repository directories.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from attacks.blackbox_attacks import save_shadow_surrogate_checkpoint
from attacks.train_augmentation import (
    ADV_FILENAME,
    LABEL_FILENAME,
    METADATA_FILENAME,
    generate_train_only_surrogate_augmentation,
    load_or_train_shadow_surrogate,
    select_malicious_train_samples,
)
from constraints.domain_constraints import (
    compute_expected_derived_features,
    get_category_indices,
    load_feature_schema,
)
from constraints.realism_auditor import audit_realism
from defenses.defenses import train_augmented_rf
from models.wrappers import TabularANN


def _make_schema_consistent_batch(
    n_rows: int = 24,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, StandardScaler, dict]:
    """Create realistic 68-feature scaled synthetic flows satisfying schema bounds."""
    schema = load_feature_schema()
    ordered = list(schema["ordered_features"])
    n_features = len(ordered)
    cat_idx = get_category_indices(ordered, schema)
    bounds = schema.get("feature_bounds", {})
    rng = np.random.default_rng(seed)

    raw = np.zeros((n_rows, n_features), dtype=np.float64)
    int_like = set(cat_idx["mutable_integer"]) | set(cat_idx["immutable"])
    for col_idx, name in enumerate(ordered):
        entry = bounds.get(name, {})
        lo = max(float(entry.get("min", 0.0)), 0.0)
        hi = float(entry.get("max", 100.0))
        if col_idx in int_like:
            lo_int = int(np.ceil(lo))
            hi_int = min(int(np.floor(hi)), lo_int + 500)
            if hi_int <= lo_int:
                raw[:, col_idx] = float(lo_int)
            else:
                raw[:, col_idx] = rng.integers(lo_int, hi_int + 1, size=n_rows).astype(np.float64)
        else:
            hi_float = min(hi, lo + 500.0)
            raw[:, col_idx] = rng.uniform(lo + 0.1 if hi_float > lo + 1.0 else lo, hi_float, size=n_rows)

    feat_to_idx = {name: i for i, name in enumerate(ordered)}
    if "Flow Duration" in feat_to_idx:
        raw[:, feat_to_idx["Flow Duration"]] = rng.integers(
            10_000, 1_000_000, size=n_rows
        ).astype(np.float64)
    if "Total Fwd Packets" in feat_to_idx:
        raw[:, feat_to_idx["Total Fwd Packets"]] = rng.integers(2, 20, size=n_rows).astype(
            np.float64
        )
    if "Total Backward Packets" in feat_to_idx:
        raw[:, feat_to_idx["Total Backward Packets"]] = rng.integers(1, 20, size=n_rows).astype(
            np.float64
        )

    derived_vals = compute_expected_derived_features(raw, ordered, schema)
    for name, vals in derived_vals.items():
        raw[:, feat_to_idx[name]] = vals

    scaler = StandardScaler().fit(raw)
    X_scaled = scaler.transform(raw).astype(np.float32)

    y = np.zeros(n_rows, dtype=np.int64)
    y[: n_rows // 2] = 1
    return X_scaled, y, scaler, schema


def _save_dummy_surrogate(path: Path, n_features: int = 68) -> Path:
    model = TabularANN(input_dim=n_features, num_classes=2)
    return save_shadow_surrogate_checkpoint(
        model,
        path,
        extra={
            "input_dim": n_features,
            "num_classes": 2,
            "hidden_dims": [128, 64],
            "dropout": 0.2,
            "seed": 42,
            "epochs": 1,
            "trained_on": "X_train_shadow only",
        },
    )


def test_only_train_main_loaded_and_val_test_never_accessed(tmp_path: Path) -> None:
    X, y, scaler, schema = _make_schema_consistent_batch(n_rows=20, seed=1)
    ckpt = _save_dummy_surrogate(tmp_path / "shadow_surrogate.pt", n_features=X.shape[1])
    out_dir = tmp_path / "train_aug"
    accessed_splits: list[str] = []

    def _fake_load_split_xy(name: str) -> tuple[np.ndarray, np.ndarray]:
        accessed_splits.append(name)
        if name != "train_main":
            raise AssertionError(f"Forbidden split accessed: {name}")
        return X, y

    with (
        patch("attacks.train_augmentation.load_split_xy", side_effect=_fake_load_split_xy),
        patch("attacks.train_augmentation.load_frozen_scaler", return_value=scaler),
        patch("attacks.train_augmentation.load_feature_schema", return_value=schema),
        patch("attacks.blackbox_attacks.load_feature_schema", return_value=schema),
        patch("attacks.blackbox_attacks.load_frozen_scaler", return_value=scaler),
    ):
        result = generate_train_only_surrogate_augmentation(
            max_samples=8,
            method="pgd",
            epsilon=0.10,
            attack_all_malicious=True,
            seed=42,
            surrogate_checkpoint=ckpt,
            out_dir=out_dir,
        )

    assert accessed_splits == ["train_main"]
    assert "val" not in accessed_splits
    assert "test" not in accessed_splits
    assert "test_mal_1k" not in accessed_splits
    assert result["X_adv_path"].name == ADV_FILENAME
    assert result["y_adv_path"].name == LABEL_FILENAME
    assert result["metadata_path"].name == METADATA_FILENAME


def test_outputs_constraints_immutability_metadata_and_m5_compatibility(tmp_path: Path) -> None:
    X, y, scaler, schema = _make_schema_consistent_batch(n_rows=24, seed=7)
    ckpt = _save_dummy_surrogate(tmp_path / "shadow_surrogate.pt", n_features=X.shape[1])
    out_dir = tmp_path / "train_aug"

    with (
        patch("attacks.train_augmentation.load_split_xy", return_value=(X, y)),
        patch("attacks.train_augmentation.load_frozen_scaler", return_value=scaler),
        patch("attacks.train_augmentation.load_feature_schema", return_value=schema),
        patch("attacks.blackbox_attacks.load_feature_schema", return_value=schema),
        patch("attacks.blackbox_attacks.load_frozen_scaler", return_value=scaler),
    ):
        result = generate_train_only_surrogate_augmentation(
            max_samples=10,
            method="pgd",
            epsilon=0.10,
            attack_all_malicious=True,
            seed=42,
            surrogate_checkpoint=ckpt,
            out_dir=out_dir,
        )

    X_adv = np.load(out_dir / ADV_FILENAME, allow_pickle=False)
    y_adv = np.load(out_dir / LABEL_FILENAME, allow_pickle=False)
    assert X_adv.ndim == 2 and X_adv.shape == (10, 68)
    assert X_adv.dtype == np.float32
    assert y_adv.ndim == 1 and y_adv.shape == (10,)
    assert y_adv.dtype == np.int64
    assert np.isfinite(X_adv).all()
    assert np.isfinite(y_adv).all()
    assert set(np.unique(y_adv).tolist()) == {1}

    X_mal_selected, _, _ = select_malicious_train_samples(
        X, y, expected_features=68, max_samples=10, seed=42
    )
    cat_idx = get_category_indices(list(schema["ordered_features"]), schema)
    imm_cols = cat_idx["immutable"]
    assert np.allclose(X_adv[:, imm_cols], X_mal_selected[:, imm_cols], atol=1e-6)

    audit = audit_realism(X_adv, X_mal_selected, scaler, schema)
    assert audit["overall_pass_rate"] == pytest.approx(1.0)
    assert audit["immutability"]["pass_rate"] == pytest.approx(1.0)

    meta = json.loads((out_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    required_keys = {
        "member",
        "generation_method",
        "source_dataset",
        "train_only",
        "validation_data_used",
        "test_data_used",
        "random_seed",
        "n_original_malicious_samples",
        "n_selected_malicious_samples",
        "n_generated_samples",
        "n_accepted_samples",
        "n_rejected_samples",
        "rejection_reasons",
        "feature_count",
        "label_distribution",
        "attack_success_rate",
        "domain_constraint_results",
        "realism_audit_summary",
        "model_checkpoint_used",
        "generation_parameters",
        "timestamp",
    }
    assert required_keys.issubset(meta.keys())
    assert meta["member"] == "M3"
    assert meta["source_dataset"] == "X_train_main"
    assert meta["train_only"] is True
    assert meta["validation_data_used"] is False
    assert meta["test_data_used"] is False
    assert meta["random_seed"] == 42
    assert meta["feature_count"] == 68
    assert meta["n_accepted_samples"] == 10
    assert meta["n_rejected_samples"] == 0
    assert meta["label_distribution"] == {"1": 10}
    assert result["metadata"]["realism_audit_summary"]["overall_pass_rate"] == pytest.approx(1.0)

    rf_aug = train_augmented_rf(X, y, X_adv, y_adv)
    preds = rf_aug.predict(X)
    assert preds.shape == (len(X),)


def test_invalid_rows_are_rejected_and_counted(tmp_path: Path) -> None:
    X, y, scaler, schema = _make_schema_consistent_batch(n_rows=12, seed=9)
    ckpt = _save_dummy_surrogate(tmp_path / "shadow_surrogate.pt", n_features=X.shape[1])
    out_dir = tmp_path / "train_aug"

    def _fake_wb(est, x_in, y_in, **kwargs):
        out = np.asarray(x_in, dtype=np.float32).copy()
        out[0, 0] = np.nan
        out[1, 3] = np.inf
        return out

    with (
        patch("attacks.train_augmentation.load_split_xy", return_value=(X, y)),
        patch("attacks.train_augmentation.load_frozen_scaler", return_value=scaler),
        patch("attacks.train_augmentation.load_feature_schema", return_value=schema),
        patch("attacks.blackbox_attacks.load_feature_schema", return_value=schema),
        patch("attacks.blackbox_attacks.load_frozen_scaler", return_value=scaler),
        patch("attacks.whitebox_attacks.run_whitebox_attack", side_effect=_fake_wb),
    ):
        result = generate_train_only_surrogate_augmentation(
            max_samples=6,
            attack_all_malicious=True,
            surrogate_checkpoint=ckpt,
            out_dir=out_dir,
        )

    X_adv = np.load(out_dir / ADV_FILENAME, allow_pickle=False)
    assert X_adv.shape == (4, 68)
    assert np.isfinite(X_adv).all()
    assert result["metadata"]["n_generated_samples"] == 6
    assert result["metadata"]["n_accepted_samples"] == 4
    assert result["metadata"]["n_rejected_samples"] == 2
    assert result["metadata"]["rejection_reasons"]["non_finite_adversarial_output"] == 2


def test_empty_malicious_subset_and_missing_checkpoint_raise(tmp_path: Path) -> None:
    X = np.zeros((6, 68), dtype=np.float32)
    y_benign = np.zeros(6, dtype=np.int64)
    with pytest.raises(ValueError, match="No malicious samples"):
        select_malicious_train_samples(X, y_benign, expected_features=68)

    with pytest.raises(FileNotFoundError, match="Shadow surrogate checkpoint not found"):
        load_or_train_shadow_surrogate(tmp_path / "does_not_exist.pt", train_if_missing=False)
