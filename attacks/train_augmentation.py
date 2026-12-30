"""Member 3 train-only surrogate adversarial augmentation generator.

Generates constrained, leakage-free malicious adversarial samples strictly from
``X_train_main`` / ``y_train_main`` using the shadow surrogate trained on
``X_train_shadow`` and Member 4's 4-step semantic domain projection.

Outputs are exported to ``defenses/train_aug/`` (isolated from
``attacks/generated_adv/``) for Member 5's ``defenses.defenses.train_augmented_rf``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

import config
from attacks.blackbox_attacks import (
    ATTACK_LABEL,
    BENIGN_LABEL,
    _set_reproducibility,
    generate_surrogate_adversarial_examples,
    invalid_sample_mask,
    load_frozen_scaler,
    load_shadow_surrogate,
    load_split_xy,
    make_domain_projector,
    predict_labels,
    train_shadow_surrogate,
)
from constraints.domain_constraints import get_category_indices, load_feature_schema
from constraints.realism_auditor import audit_realism
from evaluation.master_benchmark import compute_tp_asr

DEFAULT_TRAIN_AUG_DIR = config.DEFENSES_DIR / "train_aug"
ADV_FILENAME = "m3_surrogate_train.npy"
LABEL_FILENAME = "m3_surrogate_train_y.npy"
METADATA_FILENAME = "m3_surrogate_metadata.json"


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy and Path objects into JSON-serializable primitives."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def _repo_rel_str(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(config.PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def load_or_train_shadow_surrogate(
    checkpoint_path: Path | None = None,
    *,
    train_if_missing: bool = False,
    seed: int = config.RANDOM_SEED,
    epochs: int = 12,
    batch_size: int = 512,
) -> tuple[torch.nn.Module, dict[str, Any], Path]:
    """Load the shadow surrogate checkpoint, optionally training on train_shadow only.

    Validation and test splits are never loaded or passed to training.
    """
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else config.SHADOW_SURROGATE_CKPT
    if ckpt.is_file():
        surrogate = load_shadow_surrogate(ckpt, map_location="cpu")
        meta_path = ckpt.with_suffix(".json")
        ckpt_meta: dict[str, Any] = {}
        if meta_path.is_file():
            ckpt_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        trained_on = str(ckpt_meta.get("trained_on", "")).lower()
        if any(forbidden in trained_on for forbidden in ("val", "test")):
            raise ValueError(
                f"Refusing surrogate checkpoint {ckpt}: metadata reports '{ckpt_meta.get('trained_on')}'."
            )
        return surrogate, ckpt_meta, ckpt

    if not train_if_missing:
        raise FileNotFoundError(
            f"Shadow surrogate checkpoint not found at {ckpt}. "
            "Train it on X_train_shadow via `python -m attacks.blackbox_attacks train-surrogate` "
            "or pass train_if_missing=True."
        )

    X_shadow, y_shadow = load_split_xy("train_shadow")
    surrogate = train_shadow_surrogate(
        X_shadow,
        y_shadow,
        None,
        None,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        checkpoint_path=ckpt,
    )
    meta_path = ckpt.with_suffix(".json")
    ckpt_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return surrogate, ckpt_meta, ckpt


def select_malicious_train_samples(
    X_train_main: np.ndarray,
    y_train_main: np.ndarray,
    *,
    expected_features: int,
    max_samples: int | None = 30_000,
    seed: int = config.RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Select deterministic finite malicious (label == 1) rows from X_train_main."""
    X_arr = np.asarray(X_train_main, dtype=np.float32)
    y_arr = np.asarray(y_train_main, dtype=np.int64).reshape(-1)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D X_train_main, got shape {X_arr.shape}.")
    if X_arr.shape[1] != expected_features:
        raise ValueError(
            f"Feature count mismatch in X_train_main: got {X_arr.shape[1]}, expected {expected_features}."
        )
    if len(X_arr) != len(y_arr):
        raise ValueError(f"X_train_main / y_train_main length mismatch: {len(X_arr)} vs {len(y_arr)}.")
    if max_samples is not None and max_samples < 1:
        raise ValueError(f"max_samples must be >= 1 or None, got {max_samples}.")

    mal_indices = np.flatnonzero(y_arr == ATTACK_LABEL)
    if mal_indices.size == 0:
        raise ValueError("No malicious samples (label == 1) found in train_main.")

    finite_mask = np.isfinite(X_arr[mal_indices]).all(axis=1)
    finite_mal_indices = mal_indices[finite_mask]
    if finite_mal_indices.size == 0:
        raise ValueError("All malicious samples in train_main contain NaN or Inf values.")

    if max_samples is not None and finite_mal_indices.size > max_samples:
        rng = np.random.default_rng(seed)
        selected_indices = np.sort(rng.choice(finite_mal_indices, size=max_samples, replace=False))
    else:
        selected_indices = finite_mal_indices

    counts = {
        "n_train_main_total": int(len(X_arr)),
        "n_original_malicious": int(mal_indices.size),
        "n_finite_malicious": int(finite_mal_indices.size),
        "n_selected_malicious": int(selected_indices.size),
        "n_nonfinite_clean_malicious_dropped": int(mal_indices.size - finite_mal_indices.size),
    }
    return (
        np.asarray(X_arr[selected_indices], dtype=np.float32),
        np.asarray(y_arr[selected_indices], dtype=np.int64),
        counts,
    )


def validate_generated_augmentation_set(
    X_adv: np.ndarray,
    X_clean: np.ndarray,
    y_adv: np.ndarray,
    *,
    scaler: Any,
    schema: dict[str, Any],
    surrogate: Any,
    min_realism_pass_rate: float = 1.0,
) -> dict[str, Any]:
    """Validate structure, finiteness, labels, constraints, realism, and surrogate evasion."""
    if X_adv.ndim != 2 or X_clean.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got X_adv={X_adv.shape}, X_clean={X_clean.shape}.")
    expected_dim = len(schema["ordered_features"])
    if X_adv.shape[1] != expected_dim or X_clean.shape != X_adv.shape:
        raise ValueError(
            f"Shape mismatch: X_adv={X_adv.shape}, X_clean={X_clean.shape}, expected_dim={expected_dim}."
        )
    if X_adv.shape[0] == 0:
        raise ValueError("No valid adversarial samples remain after filtering.")
    if X_adv.dtype != np.float32:
        raise TypeError(f"Expected X_adv dtype float32, got {X_adv.dtype}.")
    if y_adv.ndim != 1 or y_adv.shape[0] != X_adv.shape[0]:
        raise ValueError(f"Invalid y_adv shape {y_adv.shape} for {X_adv.shape[0]} rows.")
    if y_adv.dtype != np.int64:
        raise TypeError(f"Expected y_adv dtype int64, got {y_adv.dtype}.")
    if not np.isfinite(X_adv).all() or not np.isfinite(y_adv).all():
        raise ValueError("Generated dataset contains NaN or Inf values.")

    unique_labels, label_counts = np.unique(y_adv, return_counts=True)
    if set(unique_labels.tolist()) != {ATTACK_LABEL}:
        raise ValueError(
            f"All exported augmentation labels must be {ATTACK_LABEL}, got {unique_labels.tolist()}."
        )

    audit = audit_realism(X_adv, X_clean, scaler, schema)
    if not audit.get("all_finite", False):
        raise RuntimeError("Realism audit reported non-finite values in X_adv.")
    realism_rate = float(audit.get("overall_pass_rate", 0.0))
    if realism_rate < min_realism_pass_rate:
        violating = {
            k: audit.get(k, {}).get("violating_rows")
            for k in (
                "immutability",
                "bounds",
                "integer_consistency",
                "derived_rate_consistency",
                "non_negativity",
                "sentinel_preservation",
            )
            if isinstance(audit.get(k), dict) and audit[k].get("violating_rows", 0) > 0
        }
        raise RuntimeError(
            f"Realism audit pass rate {realism_rate:.4f} is below required "
            f"{min_realism_pass_rate:.4f} (violating_rows={violating})."
        )

    cat_idx = get_category_indices(list(schema["ordered_features"]), schema)
    imm_cols = cat_idx["immutable"]
    max_scaled_imm_drift = (
        float(np.max(np.abs(X_adv[:, imm_cols] - X_clean[:, imm_cols]))) if imm_cols else 0.0
    )

    surr_clean_pred = predict_labels(surrogate, X_clean)
    surr_adv_pred = predict_labels(surrogate, X_adv)
    n_valid = int(len(X_adv))
    n_surr_tp = int(np.sum((y_adv == ATTACK_LABEL) & (surr_clean_pred == ATTACK_LABEL)))
    n_evaded_all = int(np.sum((y_adv == ATTACK_LABEL) & (surr_adv_pred == BENIGN_LABEL)))
    n_evaded_on_tp = int(
        np.sum(
            (y_adv == ATTACK_LABEL)
            & (surr_clean_pred == ATTACK_LABEL)
            & (surr_adv_pred == BENIGN_LABEL)
        )
    )
    surrogate_evasion_asr = float(n_evaded_on_tp / n_valid)
    surrogate_tp_asr = float(compute_tp_asr(y_adv, surr_clean_pred, surr_adv_pred))

    return {
        "n_valid": n_valid,
        "feature_count": int(X_adv.shape[1]),
        "label_distribution": {str(int(k)): int(v) for k, v in zip(unique_labels, label_counts)},
        "max_scaled_immutable_drift": max_scaled_imm_drift,
        "max_linf_perturbation": float(np.max(np.abs(X_adv - X_clean))),
        "realism_audit": audit,
        "attack_success": {
            "evaluated_against": "shadow_surrogate (NOT target IDS)",
            "valid_generated_samples": n_valid,
            "surrogate_true_positive_samples": n_surr_tp,
            "successful_evasion_samples": n_evaded_on_tp,
            "benign_predictions_after_attack": n_evaded_all,
            "asr_over_valid_generated": surrogate_evasion_asr,
            "surrogate_tp_only_asr": surrogate_tp_asr,
        },
    }


def generate_train_only_surrogate_augmentation(
    *,
    max_samples: int | None = 30_000,
    method: str = "pgd",
    epsilon: float = 0.10,
    attack_all_malicious: bool = False,
    seed: int = config.RANDOM_SEED,
    surrogate_checkpoint: Path | None = None,
    train_surrogate_if_missing: bool = False,
    scaler_path: Path | None = None,
    schema_path: Path | None = None,
    out_dir: Path | None = None,
    min_realism_pass_rate: float = 1.0,
) -> dict[str, Any]:
    """Generate and export train-only constrained surrogate adversarial samples for Member 5."""
    if epsilon <= 0:
        raise ValueError(f"epsilon must be > 0 for adversarial sample generation, got {epsilon}.")

    _set_reproducibility(seed)
    schema_file = Path(schema_path) if schema_path is not None else config.FEATURE_SCHEMA_PATH
    schema = load_feature_schema(schema_file)
    if not schema.get("frozen"):
        raise ValueError(f"Feature schema at {schema_file} must be frozen before generation.")
    expected_features = len(schema["ordered_features"])

    scaler = load_frozen_scaler(scaler_path)
    projector = make_domain_projector(scaler=scaler, schema=schema)

    # Strict data-leakage guard: load ONLY train_main (never val/test/test_mal_1k).
    X_train_main, y_train_main = load_split_xy("train_main")
    X_mal, y_mal, split_counts = select_malicious_train_samples(
        X_train_main,
        y_train_main,
        expected_features=expected_features,
        max_samples=max_samples,
        seed=seed,
    )
    del X_train_main, y_train_main

    surrogate, ckpt_meta, ckpt_path = load_or_train_shadow_surrogate(
        surrogate_checkpoint,
        train_if_missing=train_surrogate_if_missing,
        seed=seed,
    )

    # Reset RNG right before ART PGD (num_random_init=1) for deterministic perturbations.
    _set_reproducibility(seed)
    bundle = generate_surrogate_adversarial_examples(
        surrogate,
        X_mal,
        y_mal,
        target_estimator=None,
        attack_all_malicious=attack_all_malicious,
        method=method,
        epsilon=epsilon,
        projector=projector,
        apply_constraints=True,
    )

    n_generated = int(bundle["n_tp"])
    if n_generated == 0:
        raise RuntimeError(
            "Surrogate attack generated 0 samples (surrogate M_TP was empty on selected malicious rows)."
        )

    inv_mask = invalid_sample_mask(bundle["X_adv"])
    valid_mask = ~inv_mask
    n_rejected_invalid = int(np.sum(inv_mask))
    n_accepted = int(np.sum(valid_mask))
    if n_accepted == 0:
        raise RuntimeError("All generated adversarial samples were non-finite (NaN/Inf) and rejected.")

    X_adv_valid = np.asarray(bundle["X_adv"][valid_mask], dtype=np.float32)
    X_clean_valid = np.asarray(bundle["X_clean"][valid_mask], dtype=np.float32)
    y_adv_valid = np.asarray(bundle["y"][valid_mask], dtype=np.int64)

    validation = validate_generated_augmentation_set(
        X_adv_valid,
        X_clean_valid,
        y_adv_valid,
        scaler=scaler,
        schema=schema,
        surrogate=surrogate,
        min_realism_pass_rate=min_realism_pass_rate,
    )

    target_dir = Path(out_dir) if out_dir is not None else DEFAULT_TRAIN_AUG_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    adv_path = target_dir / ADV_FILENAME
    y_path = target_dir / LABEL_FILENAME
    meta_path = target_dir / METADATA_FILENAME

    np.save(adv_path, X_adv_valid)
    np.save(y_path, y_adv_valid)

    audit = validation["realism_audit"]
    n_skipped_non_tp = int(split_counts["n_selected_malicious"] - n_generated)
    n_nonfinite_clean = int(split_counts["n_nonfinite_clean_malicious_dropped"])
    rejection_reasons: dict[str, int] = {}
    if n_nonfinite_clean > 0:
        rejection_reasons["non_finite_clean_train_main_rows"] = n_nonfinite_clean
    if n_rejected_invalid > 0:
        rejection_reasons["non_finite_adversarial_output"] = n_rejected_invalid
    if n_skipped_non_tp > 0:
        rejection_reasons["filtered_before_generation_not_surrogate_tp"] = n_skipped_non_tp

    domain_constraints_summary = {
        "constraints_applied": bool(bundle["constraints_applied"]),
        "immutability": audit.get("immutability"),
        "bounds": audit.get("bounds"),
        "integer_consistency": audit.get("integer_consistency"),
        "derived_rate_consistency": audit.get("derived_rate_consistency"),
        "non_negativity": audit.get("non_negativity"),
        "sentinel_preservation": audit.get("sentinel_preservation"),
        "max_scaled_immutable_drift": validation["max_scaled_immutable_drift"],
    }
    realism_summary = {
        "overall_pass_rate": float(audit["overall_pass_rate"]),
        "all_finite": bool(audit["all_finite"]),
        "n_samples": int(audit["n_samples"]),
        "n_features": int(audit["n_features"]),
        "tol": float(audit["tol"]),
    }

    metadata = {
        "member": "M3",
        "generation_method": f"shadow_surrogate_{method.strip().lower()}",
        "source_dataset": "X_train_main",
        "train_only": True,
        "validation_data_used": False,
        "test_data_used": False,
        "random_seed": int(seed),
        "n_original_malicious_samples": split_counts["n_original_malicious"],
        "n_selected_malicious_samples": split_counts["n_selected_malicious"],
        "n_generated_samples": n_generated,
        "n_accepted_samples": n_accepted,
        "n_rejected_samples": n_rejected_invalid,
        "n_skipped_non_tp_samples": n_skipped_non_tp,
        "rejection_reasons": rejection_reasons,
        "feature_count": validation["feature_count"],
        "label_distribution": validation["label_distribution"],
        "attack_success_rate": validation["attack_success"]["asr_over_valid_generated"],
        "attack_success_details": validation["attack_success"],
        "domain_constraint_results": domain_constraints_summary,
        "realism_audit_summary": realism_summary,
        "model_checkpoint_used": _repo_rel_str(ckpt_path),
        "surrogate_checkpoint_metadata": {
            "model_class": ckpt_meta.get("model_class"),
            "trained_on": ckpt_meta.get("trained_on"),
            "epochs": ckpt_meta.get("epochs"),
            "seed": ckpt_meta.get("seed"),
        },
        "generation_parameters": {
            "method": method.strip().lower(),
            "epsilon": float(epsilon),
            "max_samples": max_samples,
            "attack_all_malicious": bool(attack_all_malicious),
            "apply_constraints": True,
            "max_linf_perturbation": validation["max_linf_perturbation"],
        },
        "output_files": {
            "X_adv": _repo_rel_str(adv_path),
            "y_adv": _repo_rel_str(y_path),
            "metadata": _repo_rel_str(meta_path),
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(_to_json_safe(metadata), indent=2), encoding="utf-8")

    return {
        "X_adv_path": adv_path,
        "y_adv_path": y_path,
        "metadata_path": meta_path,
        "metadata": metadata,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate train-only Member 3 surrogate adversarial samples for Member 5."
    )
    parser.add_argument("--max-samples", type=int, default=30_000)
    parser.add_argument(
        "--no-subsample",
        action="store_true",
        help="Use all finite malicious train_main rows.",
    )
    parser.add_argument("--method", type=str, default="pgd", choices=["pgd", "fgsm", "bim"])
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument(
        "--attack-all-malicious",
        action="store_true",
        help="Attack all selected malicious rows instead of filtering to surrogate M_TP.",
    )
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--checkpoint", type=Path, default=config.SHADOW_SURROGATE_CKPT)
    parser.add_argument("--train-surrogate-if-missing", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_TRAIN_AUG_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    max_samples = None if args.no_subsample else args.max_samples
    result = generate_train_only_surrogate_augmentation(
        max_samples=max_samples,
        method=args.method,
        epsilon=args.epsilon,
        attack_all_malicious=args.attack_all_malicious,
        seed=args.seed,
        surrogate_checkpoint=args.checkpoint,
        train_surrogate_if_missing=args.train_surrogate_if_missing,
        out_dir=args.out_dir,
    )
    print(json.dumps(_to_json_safe(result["metadata"]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
