"""Protocol consistency auditing and scaled-to-raw epsilon translation.

Owner: Member 4 (Domain-Constraint & Realism Lead).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from constraints.domain_constraints import (
    compute_expected_derived_features,
    get_category_indices,
    get_feature_index,
    get_float32_raw_tolerance,
    validate_projection_inputs,
)


def _summarize_mask(
    bad_mask: np.ndarray,
    ordered_features: list[str],
    col_indices: list[int],
) -> dict[str, Any]:
    """Summarize row-level pass rate and per-feature violation counts for a subset of columns."""
    n_rows = int(bad_mask.shape[0])
    if not col_indices:
        return {
            "pass_rate": 1.0,
            "violating_rows": 0,
            "violating_cells": 0,
            "per_feature_violations": {},
        }

    sub = bad_mask[:, col_indices]
    row_bad = np.any(sub, axis=1)
    violating_rows = int(np.sum(row_bad))
    per_feature: dict[str, int] = {}
    for local_pos, col_idx in enumerate(col_indices):
        count = int(np.sum(sub[:, local_pos]))
        if count > 0:
            per_feature[ordered_features[col_idx]] = count

    return {
        "pass_rate": float(1.0 - (violating_rows / n_rows)),
        "violating_rows": violating_rows,
        "violating_cells": int(np.sum(sub)),
        "per_feature_violations": per_feature,
    }


def _build_category_lookup(schema: dict[str, Any]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for cat_name, cols in schema.get("categories", {}).items():
        for col in cols:
            lookup[col] = cat_name
    return lookup


def audit_realism(
    X_adv_scaled: np.ndarray,
    X_orig_scaled: np.ndarray,
    scaler: Any,
    schema: dict[str, Any],
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Measure non-negativity, sentinel preservation, integer integrality, immutability, and rate consistency.

    Uses float32-aware raw-unit tolerances so StandardScaler round-trip quantization on
    high-scale features (e.g., Flow Duration with scale ~3.5e7 us) does not cause false
    violations on clean or properly projected float32 samples. Pre-existing negative
    CICFlowMeter artifacts in X_orig are tracked separately under `baseline_orig_violating_rows`.
    """
    X_adv, X_orig, ordered = validate_projection_inputs(
        X_adv_scaled, X_orig_scaled, scaler, schema, allow_non_finite_adv=True
    )
    n_rows, n_features = X_adv.shape
    feat_idx = get_feature_index(ordered)
    cat_idx = get_category_indices(ordered, schema)
    bounds = schema.get("feature_bounds", {})

    finite_rows = np.isfinite(X_adv).all(axis=1)
    all_finite = bool(np.all(finite_rows))

    safe_adv = np.where(np.isfinite(X_adv), X_adv, 0.0)
    raw_adv = np.asarray(scaler.inverse_transform(safe_adv), dtype=np.float64)
    raw_orig = np.asarray(scaler.inverse_transform(X_orig), dtype=np.float64)

    # Scale-aware float32 quantization tolerance for raw-unit comparisons.
    raw_tol = get_float32_raw_tolerance(safe_adv, scaler, base_tol=tol)
    orig_tol = get_float32_raw_tolerance(X_orig, scaler, base_tol=tol)
    pair_tol = np.maximum(raw_tol, orig_tol)

    # 1. Immutability: exact preservation in raw (and scaled) units relative to X_orig.
    imm_cols = cat_idx["immutable"]
    imm_bad = np.zeros((n_rows, n_features), dtype=bool)
    max_imm_drift = 0.0
    if imm_cols:
        imm_diff = np.abs(raw_adv[:, imm_cols] - raw_orig[:, imm_cols])
        max_imm_drift = float(np.max(imm_diff))
        imm_bad[:, imm_cols] = imm_diff > pair_tol[:, imm_cols]
    immutability_summary = _summarize_mask(imm_bad, ordered, imm_cols)
    immutability_summary["max_abs_drift"] = max_imm_drift

    # 2. Sentinel preservation: rows holding protocol sentinel (e.g., -1) must retain it.
    sentinel_cols: list[int] = []
    sentinel_bad = np.zeros((n_rows, n_features), dtype=bool)
    for col_idx, name in enumerate(ordered):
        entry = bounds.get(name, {})
        if "sentinel" not in entry:
            continue
        sentinel_val = float(entry["sentinel"])
        sentinel_cols.append(col_idx)
        orig_is_sentinel = np.abs(raw_orig[:, col_idx] - sentinel_val) <= orig_tol[:, col_idx]
        adv_is_sentinel = np.abs(raw_adv[:, col_idx] - sentinel_val) <= raw_tol[:, col_idx]
        sentinel_bad[:, col_idx] = orig_is_sentinel & ~adv_is_sentinel
    sentinel_summary = _summarize_mask(sentinel_bad, ordered, sentinel_cols)

    # 3. Non-negativity (excluding declared negative sentinels such as -1).
    nonneg_cols: list[int] = []
    nonneg_bad = np.zeros((n_rows, n_features), dtype=bool)
    orig_nonneg_bad = np.zeros((n_rows, n_features), dtype=bool)
    for col_idx, name in enumerate(ordered):
        entry = bounds.get(name, {})
        phys_min = float(entry.get("min", 0.0))
        if phys_min >= 0.0:
            nonneg_cols.append(col_idx)
            nonneg_bad[:, col_idx] = raw_adv[:, col_idx] < -raw_tol[:, col_idx]
            orig_nonneg_bad[:, col_idx] = raw_orig[:, col_idx] < -orig_tol[:, col_idx]
        elif "sentinel" in entry:
            sentinel_val = float(entry["sentinel"])
            nonneg_cols.append(col_idx)
            is_valid_sent_adv = np.abs(raw_adv[:, col_idx] - sentinel_val) <= raw_tol[:, col_idx]
            is_valid_sent_orig = np.abs(raw_orig[:, col_idx] - sentinel_val) <= orig_tol[:, col_idx]
            nonneg_bad[:, col_idx] = (raw_adv[:, col_idx] < -raw_tol[:, col_idx]) & ~is_valid_sent_adv
            orig_nonneg_bad[:, col_idx] = (raw_orig[:, col_idx] < -orig_tol[:, col_idx]) & ~is_valid_sent_orig
    nonneg_summary = _summarize_mask(nonneg_bad, ordered, nonneg_cols)
    nonneg_summary["baseline_orig_violating_rows"] = (
        int(np.sum(np.any(orig_nonneg_bad[:, nonneg_cols], axis=1))) if nonneg_cols else 0
    )

    # 4. Physical bounds check ([min, max] from feature_bounds).
    bound_cols = [col_idx for col_idx, name in enumerate(ordered) if name in bounds]
    bound_bad = np.zeros((n_rows, n_features), dtype=bool)
    for col_idx in bound_cols:
        entry = bounds[ordered[col_idx]]
        lo = float(entry["min"])
        hi = float(entry["max"])
        col_tol = raw_tol[:, col_idx]
        bound_bad[:, col_idx] = (raw_adv[:, col_idx] < lo - col_tol) | (raw_adv[:, col_idx] > hi + col_tol)
    bounds_summary = _summarize_mask(bound_bad, ordered, bound_cols)

    # 5. Integer integrality for mutable_integer columns.
    int_cols = cat_idx["mutable_integer"]
    int_bad = np.zeros((n_rows, n_features), dtype=bool)
    if int_cols:
        frac_err = np.abs(raw_adv[:, int_cols] - np.round(raw_adv[:, int_cols]))
        # Use tight base tolerance for small-scale features and float32-scaled tolerance for large ones.
        int_bad[:, int_cols] = frac_err > raw_tol[:, int_cols]
    integer_summary = _summarize_mask(int_bad, ordered, int_cols)

    # 6. Derived-rate formula consistency.
    expected_derived = compute_expected_derived_features(raw_adv, ordered, schema)
    derived_cols = [feat_idx[name] for name in expected_derived]
    derived_bad = np.zeros((n_rows, n_features), dtype=bool)
    max_rel_errors: dict[str, float] = {}
    for name, expected in expected_derived.items():
        col_idx = feat_idx[name]
        observed = raw_adv[:, col_idx]
        abs_err = np.abs(observed - expected)
        # Account for both float32 round-trip precision in scaled space and relative formula tolerance.
        denom = np.maximum(np.maximum(np.abs(observed), np.abs(expected)), 1.0)
        rel_err = abs_err / denom
        max_rel_errors[name] = float(np.max(rel_err))
        allowed_abs = np.maximum(raw_tol[:, col_idx], tol * denom)
        derived_bad[:, col_idx] = abs_err > allowed_abs
    derived_summary = _summarize_mask(derived_bad, ordered, derived_cols)
    derived_summary["max_rel_errors"] = max_rel_errors

    # Overall row pass rate requires finite values and passing every consistency check.
    any_violation = (
        (~finite_rows)
        | np.any(imm_bad, axis=1)
        | np.any(sentinel_bad, axis=1)
        | np.any(nonneg_bad, axis=1)
        | np.any(bound_bad, axis=1)
        | np.any(int_bad, axis=1)
        | np.any(derived_bad, axis=1)
    )
    overall_pass_rate = float(1.0 - (np.sum(any_violation) / n_rows))

    return {
        "n_samples": n_rows,
        "n_features": n_features,
        "tol": float(tol),
        "all_finite": all_finite,
        "overall_pass_rate": overall_pass_rate,
        "non_negativity": nonneg_summary,
        "bounds": bounds_summary,
        "immutability": immutability_summary,
        "integer_consistency": integer_summary,
        "derived_rate_consistency": derived_summary,
        "sentinel_preservation": sentinel_summary,
    }


def compute_raw_unit_deltas(
    X_adv_scaled: np.ndarray,
    X_orig_scaled: np.ndarray,
    scaler: Any,
    schema: dict[str, Any],
) -> pd.DataFrame:
    """Translate scaled perturbations into median/p95/max raw-unit deltas (bytes, packets, ms, rates)."""
    X_adv, X_orig, ordered = validate_projection_inputs(
        X_adv_scaled, X_orig_scaled, scaler, schema, allow_non_finite_adv=False
    )

    raw_adv = np.asarray(scaler.inverse_transform(X_adv), dtype=np.float64)
    raw_orig = np.asarray(scaler.inverse_transform(X_orig), dtype=np.float64)
    raw_delta = raw_adv - raw_orig
    abs_delta = np.abs(raw_delta)
    scale = np.asarray(getattr(scaler, "scale_", np.ones(len(ordered))), dtype=np.float64)
    bounds = schema.get("feature_bounds", {})
    cat_lookup = _build_category_lookup(schema)

    rows: list[dict[str, Any]] = []
    for col_idx, name in enumerate(ordered):
        unit = str(bounds.get(name, {}).get("unit", "raw"))
        col_abs = abs_delta[:, col_idx]
        col_signed = raw_delta[:, col_idx]
        col_scale = float(scale[col_idx])

        row: dict[str, Any] = {
            "feature": name,
            "category": cat_lookup.get(name, "unknown"),
            "unit": unit,
            "median_abs_delta": float(np.median(col_abs)),
            "p95_abs_delta": float(np.quantile(col_abs, 0.95)),
            "max_abs_delta": float(np.max(col_abs)),
            "median_signed_delta": float(np.median(col_signed)),
            "median_abs_delta_ms": (
                float(np.median(col_abs) / 1000.0) if unit == "microseconds" else np.nan
            ),
            "scaler_std": col_scale,
            "implied_eps_0_05": 0.05 * col_scale,
            "implied_eps_0_10": 0.10 * col_scale,
            "implied_eps_0_20": 0.20 * col_scale,
        }
        rows.append(row)

    return pd.DataFrame(rows)
