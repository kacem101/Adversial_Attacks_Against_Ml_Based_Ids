"""Reusable Day-3/4/5 realism audit runner and Scaled-to-Raw Epsilon translator.

Owner: Member 4 (Domain-Constraint & Realism Lead).

Audits adversarial `.npy` files under `attacks/generated_adv/` against their aligned
clean TP base flows, exporting structured CSV/JSON tables and publication-ready PNG
plots under `evaluation/results/`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

import config
from constraints.domain_constraints import load_feature_schema
from constraints.realism_auditor import audit_realism, compute_raw_unit_deltas
from evaluation.master_benchmark import compute_tp_asr

_FILENAME_RE = re.compile(
    r"^(?P<model>.+?)_(?P<method>fgsm|bim|pgd|deepfool|zoo|surrogate|idsgan)"
    r"(?:_eps(?P<eps>[0-9.]+))?_(?P<mode>unconstrained|constrained|adaptive.*)$",
    re.IGNORECASE,
)

KEY_TRANSLATION_FEATURES: tuple[str, ...] = (
    "Flow Duration",
    "Flow IAT Max",
    "Flow IAT Mean",
    "Total Fwd Packets",
    "Total Length of Fwd Packets",
    "Fwd Packet Length Max",
    "Fwd Header Length",
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Active Mean",
    "Idle Mean",
)


_HELPER_SUFFIXES: tuple[str, ...] = (
    "_idx.npy",
    "_labels.npy",
    "_y.npy",
    "_orig.npy",
    "_y_pred_clean.npy",
    "_y_pred_adv.npy",
    "_y_pred.npy",
)

_NON_MODEL_TAGS: frozenset[str] = frozenset({"surrogate+transfer", "transfer"})

_SIDECAR_ZOO_RE = re.compile(r"^zoo_(?P<target>rf|ann|cnn|ensemble)$", re.IGNORECASE)


def parse_attack_filename(filename: str) -> dict[str, Any]:
    """Parse white-box `<model>_<method>[_eps<val>]_<mode>.npy` and M3 sidecar names."""
    stem = Path(filename).stem
    low = stem.lower()

    if low == "idsgan":
        return {
            "stem": stem,
            "model": "surrogate+transfer",
            "method": "idsgan",
            "epsilon": None,
            "mode": "blackbox_constrained",
            "subset": "val",
        }
    if low == "surrogate_transfer":
        return {
            "stem": stem,
            "model": "transfer",
            "method": "surrogate",
            "epsilon": None,
            "mode": "blackbox_constrained",
            "subset": "test",
        }
    zoo_match = _SIDECAR_ZOO_RE.match(stem)
    if zoo_match:
        target = zoo_match.group("target").lower()
        return {
            "stem": stem,
            "model": f"{target}_baseline",
            "method": "zoo",
            "epsilon": None,
            "mode": "blackbox_constrained",
            "subset": "mal1k",
        }

    match = _FILENAME_RE.match(stem)
    if not match:
        return {
            "stem": stem,
            "model": stem.split("_")[0] if "_" in stem else stem,
            "method": "unknown",
            "epsilon": None,
            "mode": "unknown",
            "subset": "mal1k" if any(k in low for k in ("deepfool", "zoo", "mal1k")) else "test",
        }

    method = match.group("method").lower()
    eps_raw = match.group("eps")
    subset = "mal1k" if (method in ("deepfool", "zoo") or "mal1k" in low) else "test"
    return {
        "stem": stem,
        "model": match.group("model"),
        "method": method,
        "epsilon": float(eps_raw) if eps_raw is not None else None,
        "mode": match.group("mode").lower(),
        "subset": subset,
    }


def discover_attack_files(adv_dir: Path = config.GENERATED_ADV_DIR) -> list[Path]:
    """Return sorted adversarial `.npy` files, excluding index/label/sidecar helper arrays."""
    if not adv_dir.is_dir():
        return []
    files: list[Path] = []
    for path in sorted(adv_dir.glob("*.npy")):
        low = path.name.lower()
        if "tp_idx" in low or low.endswith(_HELPER_SUFFIXES):
            continue
        files.append(path)
    return files


def resolve_clean_base(
    meta: dict[str, Any],
    adv_dir: Path,
    splits_dir: Path,
    cache: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Load and cache clean aligned `(X_orig, y_orig, family_orig)` for an attack file.

    Prefers explicit M3 sidecar arrays (`<stem>_orig.npy` + optional `<stem>_y.npy`)
    when present so split alignment (e.g. IDSGAN on `X_val`) is never guessed.
    """
    sidecar_orig = adv_dir / f"{meta['stem']}_orig.npy"
    if sidecar_orig.exists():
        X_orig = np.load(sidecar_orig, allow_pickle=False).astype(np.float32)
        sidecar_y = adv_dir / f"{meta['stem']}_y.npy"
        y_orig = np.load(sidecar_y, allow_pickle=False) if sidecar_y.exists() else None
        return X_orig, y_orig, None

    model = meta["model"]
    subset = meta["subset"]
    cache_key = f"{model}::{subset}"
    if cache_key in cache:
        return cache[cache_key]

    if subset == "mal1k":
        x_path = splits_dir / "X_test_mal_1k.npy"
        y_path = splits_dir / "y_test_mal_1k.npy"
        fam_path = splits_dir / "family_test_mal_1k.npy"
        idx_path = adv_dir / f"{model}_mal1k_tp_idx.npy"
    else:
        x_path = splits_dir / "X_test.npy"
        y_path = splits_dir / "y_test.npy"
        fam_path = splits_dir / "family_test.npy"
        idx_path = adv_dir / f"{model}_test_tp_idx.npy"

    if not x_path.exists():
        raise FileNotFoundError(f"Missing clean split array: {x_path}")
    if not idx_path.exists():
        raise FileNotFoundError(
            f"Missing TP index array '{idx_path.name}' required to align '{meta['stem']}.npy'."
        )

    base_x_key = f"RAW_X::{subset}"
    if base_x_key not in cache:
        cache[base_x_key] = np.load(x_path).astype(np.float32)
    base_y_key = f"RAW_Y::{subset}"
    if base_y_key not in cache:
        cache[base_y_key] = np.load(y_path) if y_path.exists() else None
    base_f_key = f"RAW_F::{subset}"
    if base_f_key not in cache:
        cache[base_f_key] = (
            np.load(fam_path, allow_pickle=True) if fam_path.exists() else None
        )

    tp_idx = np.load(idx_path)
    X_orig = cache[base_x_key][tp_idx]
    y_orig = cache[base_y_key][tp_idx] if cache[base_y_key] is not None else None
    fam_orig = cache[base_f_key][tp_idx] if cache[base_f_key] is not None else None
    cache[cache_key] = (X_orig, y_orig, fam_orig)
    return X_orig, y_orig, fam_orig


def _compute_optional_asr(
    model_name: str,
    X_orig: np.ndarray,
    y_orig: np.ndarray | None,
    X_adv: np.ndarray,
    model_cache: dict[str, Any],
    schema_path: Path = config.FEATURE_SCHEMA_PATH,
) -> float | None:
    """Compute TP-only ASR when the matching baseline/defended model checkpoint exists."""
    if y_orig is None or model_name in _NON_MODEL_TAGS:
        return None
    if model_name not in model_cache:
        model_cache[model_name] = _try_load_model(model_name, schema_path=schema_path)
    model = model_cache[model_name]
    if model is None:
        return None

    import torch

    def _predict(X: np.ndarray) -> np.ndarray:
        if isinstance(model, torch.nn.Module):
            preds: list[np.ndarray] = []
            model.eval()
            with torch.no_grad():
                for start in range(0, len(X), 8192):
                    xb = torch.from_numpy(np.asarray(X[start : start + 8192], dtype=np.float32))
                    preds.append(torch.argmax(model(xb), dim=1).cpu().numpy())
            return np.concatenate(preds, axis=0)
        if hasattr(model, "predict_proba"):
            return np.argmax(model.predict_proba(X), axis=1)
        return np.asarray(model.predict(X)).astype(np.int64).reshape(-1)

    y_clean = _predict(X_orig)
    y_adv = _predict(X_adv)
    return compute_tp_asr(np.asarray(y_orig), y_clean, y_adv)


def _try_load_model(
    model_name: str,
    schema_path: Path = config.FEATURE_SCHEMA_PATH,
) -> Any | None:
    try:
        from evaluation.master_benchmark import _load_restricted_torch_model
        from models.wrappers import (
            SoftVotingEnsemble,
            build_ann_classifier,
            build_cnn_classifier,
            load_baseline_models,
            load_torch_model,
        )

        schema = load_feature_schema(schema_path)
        n_features = len(schema["ordered_features"])
        if model_name == "ensemble_baseline":
            baselines = load_baseline_models(
                config.CHECKPOINTS_DIR, suffix="baseline", input_dim=n_features
            )
            return SoftVotingEnsemble(
                estimators=[
                    ("rf", baselines["rf"]),
                    ("ann", baselines["ann"]),
                    ("cnn", baselines["cnn"]),
                ],
                weights=[1.0, 1.0, 1.0],
            )
        if model_name == "ensemble_hardened":
            from defenses.defenses import build_hardened_ensemble

            rf_adv = joblib.load(config.HARDENED_MODELS_DIR / "rf_adv.joblib")
            ann_adv = load_torch_model(
                config.HARDENED_MODELS_DIR / "ann_adv.pt",
                build_ann_classifier,
                input_dim=n_features,
            )
            cnn_adv = load_torch_model(
                config.HARDENED_MODELS_DIR / "cnn_adv.pt",
                build_cnn_classifier,
                input_dim=n_features,
            )
            return build_hardened_ensemble(rf_adv, ann_adv, cnn_adv)
        for root in (config.CHECKPOINTS_DIR, config.HARDENED_MODELS_DIR):
            pt_path = root / f"{model_name}.pt"
            if pt_path.exists():
                if "restricted" in model_name:
                    return _load_restricted_torch_model(pt_path, n_features=n_features)
                builder = build_ann_classifier if "ann" in model_name else build_cnn_classifier
                return load_torch_model(pt_path, builder, input_dim=n_features)
            jb_path = root / f"{model_name}.joblib"
            if jb_path.exists():
                return joblib.load(jb_path)
    except Exception as exc:
        print(f"[audit_attacks] warning: could not load model '{model_name}' for ASR: {exc}")
        return None
    return None


def audit_attack_directory(
    adv_dir: Path = config.GENERATED_ADV_DIR,
    splits_dir: Path = config.FROZEN_SPLITS_DIR,
    scaler_path: Path = config.CHECKPOINTS_DIR / "scaler.joblib",
    schema_path: Path = config.FEATURE_SCHEMA_PATH,
    tol: float = 1e-3,
    compute_asr: bool = True,
    key_features: Sequence[str] = KEY_TRANSLATION_FEATURES,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Audit all adversarial `.npy` files and return `(summary_df, epsilon_df, full_report)`."""
    scaler = joblib.load(scaler_path)
    schema = load_feature_schema(schema_path)
    attack_files = discover_attack_files(adv_dir)
    if not attack_files:
        raise FileNotFoundError(f"No adversarial .npy files found in {adv_dir}")

    cache: dict[str, Any] = {}
    model_cache: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    detailed_reports: dict[str, Any] = {}
    clean_baselines_audited: set[str] = set()
    key_set = set(key_features)

    for adv_path in attack_files:
        meta = parse_attack_filename(adv_path.name)
        X_orig, y_orig, _ = resolve_clean_base(meta, adv_dir, splits_dir, cache)
        X_adv = np.load(adv_path, allow_pickle=False).astype(np.float32)

        if X_adv.shape != X_orig.shape:
            raise ValueError(
                f"Shape mismatch for {adv_path.name}: adv={X_adv.shape} vs orig={X_orig.shape}"
            )

        # Record clean baseline audit once per (model, subset).
        clean_key = f"{meta['model']}::{meta['subset']}"
        if clean_key not in clean_baselines_audited:
            clean_rep = audit_realism(X_orig, X_orig, scaler, schema, tol=tol)
            clean_baselines_audited.add(clean_key)
            summary_rows.append(
                {
                    "attack_file": f"CLEAN::{meta['model']}_{meta['subset']}",
                    "model": meta["model"],
                    "method": "clean",
                    "epsilon": np.nan,
                    "mode": "clean",
                    "subset": meta["subset"],
                    "n_samples": clean_rep["n_samples"],
                    "all_finite": clean_rep["all_finite"],
                    "asr_tp_only": 0.0,
                    "overall_pass_rate": clean_rep["overall_pass_rate"],
                    "non_neg_pass_rate": clean_rep["non_negativity"]["pass_rate"],
                    "non_neg_orig_violating_rows": clean_rep["non_negativity"][
                        "baseline_orig_violating_rows"
                    ],
                    "bounds_pass_rate": clean_rep["bounds"]["pass_rate"],
                    "immutability_pass_rate": clean_rep["immutability"]["pass_rate"],
                    "immutability_max_drift": clean_rep["immutability"]["max_abs_drift"],
                    "integer_pass_rate": clean_rep["integer_consistency"]["pass_rate"],
                    "derived_rate_pass_rate": clean_rep["derived_rate_consistency"]["pass_rate"],
                    "sentinel_pass_rate": clean_rep["sentinel_preservation"]["pass_rate"],
                    "median_linf_scaled": 0.0,
                    "p95_linf_scaled": 0.0,
                    "max_linf_scaled": 0.0,
                }
            )
            detailed_reports[f"CLEAN::{meta['model']}_{meta['subset']}"] = clean_rep

        report = audit_realism(X_adv, X_orig, scaler, schema, tol=tol)
        detailed_reports[adv_path.name] = report

        linf = np.max(np.abs(X_adv.astype(np.float64) - X_orig.astype(np.float64)), axis=1)
        asr = (
            _compute_optional_asr(
                meta["model"], X_orig, y_orig, X_adv, model_cache, schema_path=schema_path
            )
            if compute_asr
            else None
        )

        summary_rows.append(
            {
                "attack_file": adv_path.name,
                "model": meta["model"],
                "method": meta["method"],
                "epsilon": meta["epsilon"] if meta["epsilon"] is not None else np.nan,
                "mode": meta["mode"],
                "subset": meta["subset"],
                "n_samples": report["n_samples"],
                "all_finite": report["all_finite"],
                "asr_tp_only": asr if asr is not None else np.nan,
                "overall_pass_rate": report["overall_pass_rate"],
                "non_neg_pass_rate": report["non_negativity"]["pass_rate"],
                "non_neg_orig_violating_rows": report["non_negativity"][
                    "baseline_orig_violating_rows"
                ],
                "bounds_pass_rate": report["bounds"]["pass_rate"],
                "immutability_pass_rate": report["immutability"]["pass_rate"],
                "immutability_max_drift": report["immutability"]["max_abs_drift"],
                "integer_pass_rate": report["integer_consistency"]["pass_rate"],
                "derived_rate_pass_rate": report["derived_rate_consistency"]["pass_rate"],
                "sentinel_pass_rate": report["sentinel_preservation"]["pass_rate"],
                "median_linf_scaled": float(np.median(linf)),
                "p95_linf_scaled": float(np.quantile(linf, 0.95)),
                "max_linf_scaled": float(np.max(linf)),
            }
        )

        deltas_df = compute_raw_unit_deltas(X_adv, X_orig, scaler, schema)
        selected = deltas_df[deltas_df["feature"].isin(key_set)].copy()
        selected.insert(0, "attack_file", adv_path.name)
        selected.insert(1, "model", meta["model"])
        selected.insert(2, "method", meta["method"])
        selected.insert(3, "epsilon", meta["epsilon"] if meta["epsilon"] is not None else np.nan)
        selected.insert(4, "mode", meta["mode"])
        delta_rows.extend(selected.to_dict(orient="records"))

    summary_df = pd.DataFrame(summary_rows)
    epsilon_df = pd.DataFrame(delta_rows)
    full_report = {
        "adv_dir": str(adv_dir),
        "tol": float(tol),
        "n_attack_files": len(attack_files),
        "files": detailed_reports,
    }
    return summary_df, epsilon_df, full_report


def save_audit_plots(
    summary_df: pd.DataFrame,
    epsilon_df: pd.DataFrame,
    out_dir: Path = config.RESULTS_DIR,
) -> tuple[Path, Path]:
    """Export realism pass-rate and empirical raw-unit delta PNG figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    pass_plot = out_dir / "m4_realism_pass_rates.png"
    eps_plot = out_dir / "m4_epsilon_raw_deltas.png"

    # Plot 1: Overall realism pass rate — Unconstrained vs Constrained
    atk = summary_df[summary_df["mode"].isin(["unconstrained", "constrained"])].copy()
    if not atk.empty:
        atk["attack_label"] = atk.apply(
            lambda r: (
                f"{r['model'].replace('_baseline','')}\n{r['method'].upper()}"
                + (f"\nε={r['epsilon']:.2f}" if pd.notna(r["epsilon"]) else "")
            ),
            axis=1,
        )
        labels = list(dict.fromkeys(atk["attack_label"].tolist()))
        uncon_vals = [
            float(
                atk.loc[(atk["attack_label"] == lbl) & (atk["mode"] == "unconstrained"), "overall_pass_rate"].iloc[0]
            )
            * 100.0
            if not atk.loc[(atk["attack_label"] == lbl) & (atk["mode"] == "unconstrained")].empty
            else 0.0
            for lbl in labels
        ]
        con_vals = [
            float(
                atk.loc[(atk["attack_label"] == lbl) & (atk["mode"] == "constrained"), "overall_pass_rate"].iloc[0]
            )
            * 100.0
            if not atk.loc[(atk["attack_label"] == lbl) & (atk["mode"] == "constrained")].empty
            else 0.0
            for lbl in labels
        ]
        x = np.arange(len(labels))
        w = 0.36
        fig, ax = plt.subplots(figsize=(max(10.5, len(labels) * 0.85), 4.6), dpi=160)
        ax.bar(x - w / 2, uncon_vals, width=w, color="#DC2626", label="Unconstrained")
        ax.bar(x + w / 2, con_vals, width=w, color="#0D9488", label="M4-Constrained")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Overall Realism Pass Rate (%)")
        ax.set_title("Member 4 Realism Audit: Unconstrained vs. Constrained White-Box Attacks")
        ax.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", frameon=True, facecolor="#F8FAFC")
        fig.tight_layout()
        fig.savefig(pass_plot, dpi=160)
        plt.close(fig)

    # Plot 2: Empirical median raw-unit deltas for constrained PGD across ε
    pgd = epsilon_df[
        (epsilon_df["method"] == "pgd")
        & (epsilon_df["mode"] == "constrained")
        & epsilon_df["feature"].isin(
            [
                "Flow Duration",
                "Total Fwd Packets",
                "Total Length of Fwd Packets",
                "Fwd Packet Length Max",
                "Flow Bytes/s",
                "Flow Packets/s",
            ]
        )
    ].copy()
    if not pgd.empty:
        pgd["display_delta"] = np.where(
            pgd["unit"] == "microseconds",
            pgd["median_abs_delta"] / 1000.0,
            pgd["median_abs_delta"],
        )
        pgd["display_feature"] = pgd.apply(
            lambda r: f"{r['feature']} (ms)" if r["unit"] == "microseconds" else f"{r['feature']} ({r['unit']})",
            axis=1,
        )
        grouped = pgd.groupby(["display_feature", "epsilon"], as_index=False)["display_delta"].median()
        feats = sorted(grouped["display_feature"].unique().tolist())
        eps_vals = sorted(grouped["epsilon"].dropna().unique().tolist())
        y = np.arange(len(feats))
        h = 0.25
        colors = ["#0D9488", "#2563EB", "#D97706"]
        fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=160)
        for j, eps in enumerate(eps_vals):
            vals = []
            for feat in feats:
                sub = grouped[(grouped["display_feature"] == feat) & (grouped["epsilon"] == eps)]
                vals.append(float(sub["display_delta"].iloc[0]) if not sub.empty else 0.0)
            ax.barh(
                y + (1 - j) * h,
                np.maximum(vals, 1e-3),
                height=h,
                color=colors[j % len(colors)],
                label=f"ε = {eps:.2f}",
            )
        ax.set_xscale("log")
        ax.set_yticks(y)
        ax.set_yticklabels(feats, fontsize=8.5)
        ax.set_xlabel("Empirical Median |Δ| (raw units, log scale; Flow Duration in ms)")
        ax.set_title("Constrained PGD: Empirical Raw-Unit Perturbations Across Scaled ε Budgets")
        ax.grid(axis="x", color="#E2E8F0", linestyle="--", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", frameon=True, facecolor="#F8FAFC")
        fig.tight_layout()
        fig.savefig(eps_plot, dpi=160)
        plt.close(fig)

    # Plot 3: Day-5 Adaptive Post-Hoc vs In-Loop L-inf PGD-20 (ASR & p95 scaled L-inf overshoot)
    day5 = summary_df[summary_df["mode"].isin(["adaptive", "adaptive_inloop"])].copy()
    if not day5.empty:
        day5_plot = out_dir / "m4_day5_adaptive_inloop_audit.png"
        day5["label"] = day5.apply(
            lambda r: (
                f"{str(r['model']).replace('ensemble_hardened', 'ens_hard')}\n"
                + (f"ε={r['epsilon']:.2f}" if pd.notna(r["epsilon"]) else "")
            ),
            axis=1,
        )
        labels = list(dict.fromkeys(day5["label"].tolist()))
        x = np.arange(len(labels))
        w = 0.36
        def _vals(mode_name: str, col: str, scale: float = 1.0) -> list[float]:
            out: list[float] = []
            for lbl in labels:
                sub = day5[(day5["label"] == lbl) & (day5["mode"] == mode_name)]
                if not sub.empty and pd.notna(sub[col].iloc[0]):
                    out.append(float(sub[col].iloc[0]) * scale)
                else:
                    out.append(0.0)
            return out

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(13.0, len(labels) * 0.9), 4.9), dpi=160)
        ax1.bar(x - w / 2, _vals("adaptive", "asr_tp_only", 100.0), width=w, color="#D97706", label="Adaptive Post-Hoc")
        ax1.bar(x + w / 2, _vals("adaptive_inloop", "asr_tp_only", 100.0), width=w, color="#2563EB", label="Adaptive In-Loop L∞")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=6.5, rotation=30, ha="right")
        ax1.set_ylim(0, 29.5)
        ax1.set_ylabel("TP-Only ASR (%)")
        ax1.set_title("Day-5 Adaptive PGD-20: Post-Hoc vs. In-Loop ASR")
        ax1.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.7)
        ax1.set_axisbelow(True)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=True, facecolor="#F8FAFC", fontsize=8)

        post_p95 = np.maximum(_vals("adaptive", "p95_linf_scaled", 1.0), 1e-3)
        inloop_p95 = np.maximum(_vals("adaptive_inloop", "p95_linf_scaled", 1.0), 1e-3)
        ax2.bar(x - w / 2, post_p95, width=w, color="#D97706", label="Adaptive Post-Hoc")
        ax2.bar(x + w / 2, inloop_p95, width=w, color="#2563EB", label="Adaptive In-Loop L∞")
        ax2.set_yscale("log")
        ax2.set_ylim(2e-3, 350)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=6.5, rotation=30, ha="right")
        ax2.set_ylabel("Empirical p95 Scaled L∞ (σ, log scale)")
        ax2.set_title("Day-5 Adaptive PGD-20: Perturbation Overshoot (p95 L∞)")
        ax2.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.7)
        ax2.set_axisbelow(True)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=True, facecolor="#F8FAFC", fontsize=8)

        fig.tight_layout()
        fig.savefig(day5_plot, dpi=160)
        plt.close(fig)
        print(f"[audit_attacks] wrote {day5_plot}")

    return pass_plot, eps_plot


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to audit generated adversarial `.npy` sets and export results."""
    parser = argparse.ArgumentParser(description="Member 4 realism audit runner (Days 3–5).")
    parser.add_argument("--adv-dir", type=Path, default=config.GENERATED_ADV_DIR)
    parser.add_argument("--splits-dir", type=Path, default=config.FROZEN_SPLITS_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--no-asr", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)

    summary_df, epsilon_df, full_report = audit_attack_directory(
        adv_dir=args.adv_dir,
        splits_dir=args.splits_dir,
        tol=args.tol,
        compute_asr=not args.no_asr,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = args.out_dir / "m4_realism_audit_summary.csv"
    epsilon_csv = args.out_dir / "m4_epsilon_translation_table.csv"
    report_json = args.out_dir / "m4_realism_audit_report.json"

    summary_df.to_csv(summary_csv, index=False)
    epsilon_df.to_csv(epsilon_csv, index=False)
    report_json.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")

    print(f"[audit_attacks] wrote {summary_csv} ({len(summary_df)} rows)")
    print(f"[audit_attacks] wrote {epsilon_csv} ({len(epsilon_df)} rows)")
    print(f"[audit_attacks] wrote {report_json}")

    if not args.no_plots:
        pass_plot, eps_plot = save_audit_plots(summary_df, epsilon_df, out_dir=args.out_dir)
        print(f"[audit_attacks] wrote {pass_plot}")
        print(f"[audit_attacks] wrote {eps_plot}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
