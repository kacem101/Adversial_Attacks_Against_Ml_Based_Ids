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


def validate_projection_inputs(
    X_adv_scaled: np.ndarray,
    X_orig_scaled: np.ndarray,
    scaler: Any,
    schema: dict[str, Any],
    *,
    allow_non_finite_adv: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Validate shapes, finiteness, and frozen schema alignment for scaled flow matrices."""
    if not schema.get("frozen"):
        raise ValueError("Feature schema must be frozen ('frozen': true) before projection/audit.")

    ordered = list(schema.get("ordered_features", []))
    if not ordered:
        raise ValueError("Frozen schema must define non-empty 'ordered_features'.")

    X_adv = np.asarray(X_adv_scaled, dtype=np.float64)
    X_orig = np.asarray(X_orig_scaled, dtype=np.float64)

    if X_adv.ndim != 2 or X_orig.ndim != 2:
        raise ValueError(
            f"Expected 2D arrays for X_adv_scaled and X_orig_scaled, got {X_adv.shape} and {X_orig.shape}."
        )
    if X_adv.shape != X_orig.shape:
        raise ValueError(
            f"Shape mismatch: X_adv_scaled {X_adv.shape} != X_orig_scaled {X_orig.shape}."
        )
    if X_adv.shape[0] == 0:
        raise ValueError("Input arrays must contain at least one row.")
    if X_adv.shape[1] != len(ordered):
        raise ValueError(
            f"Feature count mismatch: got {X_adv.shape[1]}, expected {len(ordered)} from schema."
        )

    expected_scaler_features = getattr(scaler, "n_features_in_", None)
    if expected_scaler_features is not None and int(expected_scaler_features) != len(ordered):
        raise ValueError(
            f"Scaler expects {expected_scaler_features} features, schema has {len(ordered)}."
        )

    if not np.isfinite(X_orig).all():
        raise ValueError("X_orig_scaled contains NaN or Inf values.")
    if not allow_non_finite_adv and not np.isfinite(X_adv).all():
        raise ValueError("X_adv_scaled contains NaN or Inf values.")

    return X_adv, X_orig, ordered


def get_feature_index(ordered_features: list[str]) -> dict[str, int]:
    """Return a feature-name to column-index lookup map."""
    return {name: idx for idx, name in enumerate(ordered_features)}


def get_category_indices(
    ordered_features: list[str],
    schema: dict[str, Any],
) -> dict[str, list[int]]:
    """Map each schema category to ordered column indices."""
    feat_idx = get_feature_index(ordered_features)
    categories = schema.get("categories", {})
    return {
        cat: [feat_idx[col] for col in categories.get(cat, []) if col in feat_idx]
        for cat in ("immutable", "mutable_integer", "mutable_continuous", "derived_rate")
    }


def _col_or_zeros(raw: np.ndarray, feat_idx: dict[str, int], name: str) -> np.ndarray:
    if name in feat_idx:
        return raw[:, feat_idx[name]]
    return np.zeros(raw.shape[0], dtype=np.float64)


def _int_count_col(raw: np.ndarray, feat_idx: dict[str, int], name: str) -> np.ndarray:
    """Return rounded non-negative integer copy for safe formula denominators/numerators."""
    return np.round(np.maximum(_col_or_zeros(raw, feat_idx, name), 0.0))


def compute_expected_derived_features(
    raw: np.ndarray,
    ordered_features: list[str],
    schema: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Compute deterministic CICFlowMeter derived-rate feature values in raw physical units.

    Note: `Flow Duration` is stored in microseconds; rates divide by `max(Flow Duration, 1.0) / 1e6`.
    Integer count/byte inputs are rounded and clamped non-negative strictly for formula evaluation
    so float32 StandardScaler round-trip noise (e.g., 0.999999 or 2.9e-7) cannot cause division by
    near-zero or floor-ratio flips.
    """
    feat_idx = get_feature_index(ordered_features)
    derived_names = [
        name for name in schema.get("categories", {}).get("derived_rate", []) if name in feat_idx
    ]
    if not derived_names:
        return {}

    flow_dur_us = _int_count_col(raw, feat_idx, "Flow Duration")
    dur_sec = np.maximum(flow_dur_us, 1.0) / 1e6

    tot_fwd_p = np.maximum(_int_count_col(raw, feat_idx, "Total Fwd Packets"), 1.0)
    tot_bwd_p = _int_count_col(raw, feat_idx, "Total Backward Packets")
    tot_fwd_b = _int_count_col(raw, feat_idx, "Total Length of Fwd Packets")
    tot_bwd_b = _int_count_col(raw, feat_idx, "Total Length of Bwd Packets")
    tot_p = np.maximum(tot_fwd_p + tot_bwd_p, 1.0)
    tot_b = tot_fwd_b + tot_bwd_b

    pkt_len_mean = np.maximum(_col_or_zeros(raw, feat_idx, "Packet Length Mean"), 0.0)
    pkt_len_std = np.maximum(_col_or_zeros(raw, feat_idx, "Packet Length Std"), 0.0)

    fwd_seg_mean = tot_fwd_b / tot_fwd_p
    bwd_seg_mean = np.where(tot_bwd_p > 0.0, tot_bwd_b / np.maximum(tot_bwd_p, 1.0), 0.0)

    formula_values: dict[str, np.ndarray] = {
        "Flow Bytes/s": tot_b / dur_sec,
        "Flow Packets/s": (tot_fwd_p + tot_bwd_p) / dur_sec,
        "Fwd Packets/s": tot_fwd_p / dur_sec,
        "Bwd Packets/s": tot_bwd_p / dur_sec,
        "Fwd Packet Length Mean": fwd_seg_mean,
        "Bwd Packet Length Mean": bwd_seg_mean,
        "Avg Fwd Segment Size": fwd_seg_mean,
        "Avg Bwd Segment Size": bwd_seg_mean,
        "Average Packet Size": pkt_len_mean * (tot_p + 1.0) / tot_p,
        "Packet Length Variance": pkt_len_std ** 2,
        "Down/Up Ratio": np.floor(tot_bwd_p / tot_fwd_p),
        "Subflow Fwd Packets": tot_fwd_p,
        "Subflow Fwd Bytes": tot_fwd_b,
        "Subflow Bwd Packets": tot_bwd_p,
        "Subflow Bwd Bytes": tot_bwd_b,
    }

    bounds = schema.get("feature_bounds", {})
    results: dict[str, np.ndarray] = {}
    for name in derived_names:
        if name not in formula_values:
            continue
        vals = formula_values[name]
        if name in bounds:
            vals = np.clip(vals, float(bounds[name]["min"]), float(bounds[name]["max"]))
        results[name] = vals
    return results


def get_float32_raw_tolerance(
    X_scaled: np.ndarray,
    scaler: Any,
    base_tol: float = 1e-3,
    ulp_multiplier: float = 2.0,
) -> np.ndarray:
    """Compute per-element raw-unit tolerance accounting for float32 StandardScaler round-trips."""
    scale = np.asarray(getattr(scaler, "scale_", np.ones(X_scaled.shape[1])), dtype=np.float64)
    eps_f32 = float(np.finfo(np.float32).eps)
    return np.maximum(base_tol, ulp_multiplier * eps_f32 * np.maximum(np.abs(X_scaled), 1.0) * scale)


def project_adversarial_examples(
    X_adv_scaled: np.ndarray,
    X_orig_scaled: np.ndarray,
    scaler: Any,
    schema: dict[str, Any],
) -> np.ndarray:
    """Project scaled adversarial samples onto valid CICFlowMeter domain constraints.

    4-step semantic projection pipeline:
    1. Inverse-transform scaled samples back to raw physical units (in float64).
    2. Restore immutable features from X_orig, clip mutable features to physical bounds,
       and round mutable-integer counts.
    3. Recompute derived-rate features deterministically (using microsecond Flow Duration / 1e6).
    4. Re-apply the frozen StandardScaler transformation (preserving exact original scaled
       values for immutable columns) and cast back to float32.
    """
    X_adv, X_orig, ordered = validate_projection_inputs(
        X_adv_scaled, X_orig_scaled, scaler, schema, allow_non_finite_adv=False
    )
    cat_idx = get_category_indices(ordered, schema)
    feat_idx = get_feature_index(ordered)
    bounds = schema.get("feature_bounds", {})

    # Step 1: Inverse-transform both matrices to raw physical units.
    raw_adv = np.asarray(scaler.inverse_transform(X_adv), dtype=np.float64)
    raw_orig = np.asarray(scaler.inverse_transform(X_orig), dtype=np.float64)
    raw_proj = raw_adv.copy()

    # Step 2a: Restore immutable features verbatim from the original flows.
    if cat_idx["immutable"]:
        raw_proj[:, cat_idx["immutable"]] = raw_orig[:, cat_idx["immutable"]]

    # Step 2b: Clip mutable features to valid physical bounds and round mutable integers.
    for col_idx in cat_idx["mutable_integer"]:
        name = ordered[col_idx]
        vals = raw_proj[:, col_idx]
        if name in bounds:
            vals = np.clip(vals, float(bounds[name]["min"]), float(bounds[name]["max"]))
        vals = np.round(vals)
        if name in bounds:
            vals = np.clip(vals, float(bounds[name]["min"]), float(bounds[name]["max"]))
        raw_proj[:, col_idx] = vals

    for col_idx in cat_idx["mutable_continuous"]:
        name = ordered[col_idx]
        if name in bounds:
            raw_proj[:, col_idx] = np.clip(
                raw_proj[:, col_idx],
                float(bounds[name]["min"]),
                float(bounds[name]["max"]),
            )

    # Step 3: Recompute all derived-rate features deterministically from Step 2 values.
    derived_updates = compute_expected_derived_features(raw_proj, ordered, schema)
    for name, vals in derived_updates.items():
        raw_proj[:, feat_idx[name]] = vals

    # Step 4: Re-apply frozen StandardScaler and preserve exact original scaled immutables.
    X_proj = np.asarray(scaler.transform(raw_proj), dtype=np.float64)
    if cat_idx["immutable"]:
        X_proj[:, cat_idx["immutable"]] = X_orig[:, cat_idx["immutable"]]

    if not np.isfinite(X_proj).all():
        raise ValueError("Projected adversarial matrix contains NaN or Inf values.")

    return X_proj.astype(np.float32)
