"""Master benchmarking suite enforcing TP-only ASR and per-attack-family reporting.

Owner: Member 5 (Inoculation, Restricted Defense & Benchmark Lead).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def compute_tp_asr(
    y_true: np.ndarray,
    y_pred_clean: np.ndarray,
    y_pred_adv: np.ndarray,
) -> float:
    """Compute Attack Success Rate strictly over true-positive malicious test samples."""
    tp_mask = (y_true == 1) & (y_pred_clean == 1)
    tp_count = int(np.sum(tp_mask))
    if tp_count == 0:
        return 0.0
    evaded = int(np.sum(y_pred_adv[tp_mask] == 0))
    return float(evaded / tp_count)


def _require_file(path: Path, owner: str, what: str) -> Path:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Missing {what}: {path}. Owner/blocker: {owner}. "
            "Do not invent placeholder data; wait for the real artifact."
        )
    return Path(path)


def _load_npy(path: Path, owner: str, what: str) -> np.ndarray:
    _require_file(path, owner, what)
    return np.load(path, allow_pickle=False)


def _load_json(path: Path, owner: str, what: str) -> dict[str, Any]:
    _require_file(path, owner, what)
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in str(text))


def _predict_labels_and_scores(model: Any, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_pred, attack_scores) where attack_scores are P(class=1)."""
    X_arr = np.asarray(X, dtype=np.float32)
    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2D for prediction, got shape {X_arr.shape}.")

    # Torch nn.Module (device-aware, batched; do not swallow torch errors).
    try:
        import torch

        is_torch = isinstance(model, torch.nn.Module)
    except Exception:
        is_torch = False

    if is_torch:
        import torch

        model.eval()
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
        probs = []
        with torch.no_grad():
            for start in range(0, len(X_arr), 8192):
                xb = torch.from_numpy(X_arr[start : start + 8192]).to(device)
                logits = model(xb)
                if logits.ndim == 1:
                    # Binary logit
                    p1 = torch.sigmoid(logits)
                    p2 = torch.stack([1.0 - p1, p1], dim=1)
                else:
                    p2 = torch.softmax(logits[:, :2], dim=1)
                probs.append(p2.detach().cpu().numpy())
        prob = np.concatenate(probs, axis=0)
        pred = np.argmax(prob, axis=1)
        return pred.astype(np.int64), prob[:, 1].astype(np.float64)

    if hasattr(model, "predict_proba"):
        prob = np.asarray(model.predict_proba(X_arr))
        if prob.ndim != 2 or prob.shape[1] < 2:
            raise ValueError(f"predict_proba must return (n,2+) probabilities, got {prob.shape}.")
        pred = np.argmax(prob[:, :2], axis=1)
        return pred.astype(np.int64), prob[:, 1].astype(np.float64)

    if hasattr(model, "predict"):
        pred = np.asarray(model.predict(X_arr)).astype(np.int64).reshape(-1)
        # No probabilities available; use hard labels as scores.
        return pred, pred.astype(np.float64)

    raise TypeError(
        f"Model type {type(model).__name__} has no supported prediction interface. "
        "Expected sklearn-like predict_proba/predict or torch.nn.Module."
    )


def _binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    attack_scores: np.ndarray,
) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(np.int64).reshape(-1)
    y_pred = np.asarray(y_pred).astype(np.int64).reshape(-1)
    scores = np.asarray(attack_scores).astype(np.float64).reshape(-1)
    if len(y_true) != len(y_pred) or len(y_true) != len(scores):
        raise ValueError("y_true, y_pred, and attack_scores must have the same length.")

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    total = max(len(y_true), 1)
    accuracy = (tp + tn) / total
    precision_attack = tp / max(tp + fp, 1)
    recall_attack = tp / max(tp + fn, 1)  # attack recall / detection rate
    precision_benign = tn / max(tn + fn, 1)
    recall_benign = tn / max(tn + fp, 1)
    f1_attack = (2 * precision_attack * recall_attack) / max(precision_attack + recall_attack, 1e-12)
    f1_benign = (2 * precision_benign * recall_benign) / max(precision_benign + recall_benign, 1e-12)
    macro_f1 = 0.5 * (f1_attack + f1_benign)
    fpr = fp / max(fp + tn, 1)

    roc_auc = float("nan")
    # ROC-AUC requires both classes present.
    if len(np.unique(y_true)) == 2:
        try:
            from sklearn.metrics import roc_auc_score

            roc_auc = float(roc_auc_score(y_true, scores))
        except Exception:
            roc_auc = float("nan")

    return {
        "n_samples": float(len(y_true)),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "attack_recall": float(recall_attack),
        "benign_recall": float(recall_benign),
        "fpr": float(fpr),
        "roc_auc": float(roc_auc),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def _per_family_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    family: np.ndarray,
) -> list[dict[str, Any]]:
    y_true = np.asarray(y_true).astype(np.int64).reshape(-1)
    y_pred = np.asarray(y_pred).astype(np.int64).reshape(-1)
    fam = np.asarray(family)
    if fam.shape[0] != len(y_true):
        raise ValueError("family labels must align with y_true.")

    rows: list[dict[str, Any]] = []
    for fam_name in sorted(np.unique(fam).tolist()):
        mask = fam == fam_name
        yt = y_true[mask]
        yp = y_pred[mask]
        # For attack families, detection rate is recall on malicious rows.
        malicious = yt == 1
        benign = yt == 0
        attack_total = int(np.sum(malicious))
        benign_total = int(np.sum(benign))
        detected = int(np.sum((yt == 1) & (yp == 1)))
        missed = int(np.sum((yt == 1) & (yp == 0)))
        benign_tn = int(np.sum((yt == 0) & (yp == 0)))
        benign_fp = int(np.sum((yt == 0) & (yp == 1)))
        rows.append(
            {
                "family": str(fam_name),
                "n_rows": int(np.sum(mask)),
                "attack_rows": attack_total,
                "benign_rows": benign_total,
                "attack_detected_tp": detected,
                "attack_missed_fn": missed,
                "attack_recall": float(detected / max(attack_total, 1)),
                "benign_tn": benign_tn,
                "benign_fp": benign_fp,
                "benign_fpr": float(benign_fp / max(benign_fp + benign_tn, 1)),
            }
        )
    return rows


def _load_restricted_torch_model(path: Path, n_features: int) -> Any:
    """Load a restricted torch checkpoint saved as a dict with mask metadata."""
    import torch

    from defenses.defenses import RestrictedFeatureClassifier
    from models.wrappers import build_ann_classifier, build_cnn_classifier

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        # Plain state_dict fallback (no mask metadata) - cannot guess mask.
        raise ValueError(
            f"Restricted torch checkpoint {path.name} is missing mask metadata. "
            "Expected dict with keys: state_dict, dropped_indices, model_type. "
            "Owner/blocker: Member 5 checkpoint format."
        )

    model_type = str(payload.get("model_type", "")).lower()
    if model_type not in {"ann", "cnn"}:
        raise ValueError(
            f"Restricted torch checkpoint {path.name} has invalid model_type={model_type!r}. "
            "Expected 'ann' or 'cnn'."
        )
    dropped_indices = payload.get("dropped_indices", [])
    builder = build_ann_classifier if model_type == "ann" else build_cnn_classifier
    base = builder(input_dim=int(payload.get("n_features", n_features)), num_classes=2)
    base.load_state_dict(payload["state_dict"])
    base.eval()
    return RestrictedFeatureClassifier(model=base, dropped_indices=dropped_indices, n_features=n_features)


def _load_model_bundle() -> dict[str, Any]:
    """Load available baseline/defended models. Missing optional models are reported, not invented."""
    models: dict[str, Any] = {}

    # Baselines (M1)
    try:
        from models.wrappers import SoftVotingEnsemble, load_baseline_models
    except Exception as exc:
        raise RuntimeError(
            "M1 dependency missing: cannot import models.wrappers.load_baseline_models/SoftVotingEnsemble "
            "(Member 1 owns models/wrappers.py)."
        ) from exc

    baseline_ckpts = [
        config.CHECKPOINTS_DIR / "rf_baseline.joblib",
        config.CHECKPOINTS_DIR / "ann_baseline.pt",
        config.CHECKPOINTS_DIR / "cnn_baseline.pt",
    ]
    missing = [str(p) for p in baseline_ckpts if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing baseline checkpoints (Member 1 owns models/checkpoints/*_baseline.*): "
            + ", ".join(missing)
        )
    baselines = load_baseline_models(config.CHECKPOINTS_DIR, suffix="baseline")
    models["rf_baseline"] = baselines["rf"]
    models["ann_baseline"] = baselines["ann"]
    models["cnn_baseline"] = baselines["cnn"]
    models["ensemble_baseline"] = SoftVotingEnsemble(
        estimators=[("rf", baselines["rf"]), ("ann", baselines["ann"]), ("cnn", baselines["cnn"])],
        weights=[1.0, 1.0, 1.0],
    )

    # Optional defended checkpoints (M5/M1 later). Load only if present.
    defended_specs = {
        "rf_adv": config.HARDENED_MODELS_DIR / "rf_adv.joblib",
        "ann_adv": config.HARDENED_MODELS_DIR / "ann_adv.pt",
        "cnn_adv": config.HARDENED_MODELS_DIR / "cnn_adv.pt",
        "rf_restricted": config.HARDENED_MODELS_DIR / "rf_restricted.joblib",
        "ann_restricted": config.HARDENED_MODELS_DIR / "ann_restricted.pt",
        "cnn_restricted": config.HARDENED_MODELS_DIR / "cnn_restricted.pt",
    }
    # Load individual defended models when available.
    for name, path in defended_specs.items():
        if not path.exists():
            continue
        if path.suffix == ".joblib":
            try:
                import joblib

                models[name] = joblib.load(path)
            except Exception as exc:
                raise RuntimeError(f"Failed to load defended model {path}: {exc}") from exc
        else:
            try:
                from models.wrappers import build_ann_classifier, build_cnn_classifier, load_torch_model

                builder = build_ann_classifier if "ann" in name else build_cnn_classifier
                with config.FEATURE_SCHEMA_PATH.open("r", encoding="utf-8") as handle:
                    n_features = len(json.load(handle)["ordered_features"])
                if "restricted" in name:
                    models[name] = _load_restricted_torch_model(path, n_features=n_features)
                else:
                    models[name] = load_torch_model(path, builder, input_dim=n_features)
            except Exception as exc:
                raise RuntimeError(f"Failed to load defended torch model {path}: {exc}") from exc

    # Optional hardened ensemble (M1 owns build_hardened_ensemble; we only load if files exist).
    if all(p.exists() for p in [defended_specs["rf_adv"], defended_specs["ann_adv"], defended_specs["cnn_adv"]]):
        try:
            from defenses.defenses import build_hardened_ensemble

            models["ensemble_hardened"] = build_hardened_ensemble(
                models["rf_adv"], models["ann_adv"], models["cnn_adv"]
            )
        except Exception:
            # Ensemble depends on M5 defended checkpoints + M1 builder; skip if not usable.
            pass

    return models


_HELPER_SUFFIXES: tuple[str, ...] = (
    "_idx.npy",
    "_labels.npy",
    "_y.npy",
    "_orig.npy",
    "_y_pred_clean.npy",
    "_y_pred_adv.npy",
    "_y_pred.npy",
)


def _discover_adversarial_sets() -> list[Path]:
    if not config.GENERATED_ADV_DIR.exists():
        return []
    files = []
    for path in sorted(config.GENERATED_ADV_DIR.glob("*.npy")):
        name = path.name.lower()
        if "tp_idx" in name or name.endswith(_HELPER_SUFFIXES):
            continue
        files.append(path)
    return files


def _evaluate_sidecar_adversarial_set(
    adv_path: Path,
    orig_path: Path,
    models: dict[str, Any],
    loaded_names: list[str],
) -> list[dict[str, Any]]:
    """Evaluate an M3 sidecar-paired adversarial array (`<stem>_orig.npy` + `<stem>_y.npy`).

    Keeps split origin explicit (e.g., IDSGAN generated on `X_val` stays tagged
    `subset=val_malicious`, `scenario=blackbox_val` so it never mixes with `X_test`).
    """
    stem = adv_path.stem
    low = stem.lower()
    X_adv = np.asarray(np.load(adv_path, allow_pickle=False), dtype=np.float32)
    X_orig = np.asarray(np.load(orig_path, allow_pickle=False), dtype=np.float32)
    if X_adv.ndim != 2 or X_orig.shape != X_adv.shape:
        raise ValueError(
            f"Sidecar shape mismatch for {adv_path.name}: adv={X_adv.shape} vs orig={X_orig.shape}."
        )

    y_path = adv_path.with_name(f"{stem}_y.npy")
    y_tp = np.asarray(
        np.load(_require_file(y_path, "Member 3", f"labels for {adv_path.name}"), allow_pickle=False),
        dtype=np.int64,
    ).reshape(-1)
    if len(y_tp) != len(X_adv):
        raise ValueError(
            f"Sidecar label length mismatch for {adv_path.name}: y={len(y_tp)} vs adv={len(X_adv)}."
        )

    meta_path = adv_path.with_name(f"{stem}.meta.json")
    meta: dict[str, Any] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    attack_name = str(meta.get("attack_name") or stem)

    if "idsgan" in low:
        subset_name = "val_malicious"
        source_model_name = "idsgan"
        scenario = "blackbox_val"
        targets = [(tname, "transfer") for tname in loaded_names]
    elif low.startswith("zoo_"):
        subset_name = "test_mal_1k"
        target_slug = low[len("zoo_") :]
        candidate = f"{target_slug}_baseline"
        source_model_name = stem
        scenario = "blackbox_zoo"
        targets = [(candidate, "native")] if candidate in models else []
    else:
        subset_name = "test_mal_1k" if _is_mal1k_attack(stem) else "test"
        source_model_name = "shadow_surrogate"
        scenario = "adaptive" if "adaptive" in low else "blackbox_transfer"
        targets = [(tname, "transfer") for tname in loaded_names]

    rows: list[dict[str, Any]] = []
    for target_model_name, evaluation_mode in targets:
        model = models[target_model_name]
        pred_clean_tp, _ = _predict_labels_and_scores(model, X_orig)
        pred_adv_tp, _ = _predict_labels_and_scores(model, X_adv)
        asr = compute_tp_asr(y_tp, pred_clean_tp, pred_adv_tp)
        mal_mask = y_tp == 1
        clean_attack_recall = (
            float(np.mean(pred_clean_tp[mal_mask] == 1)) if np.any(mal_mask) else 0.0
        )
        n_tp = int(np.sum(mal_mask & (pred_clean_tp == 1)))
        rows.append(
            {
                "model": target_model_name,
                "source_model": source_model_name,
                "evaluation_mode": evaluation_mode,
                "attack_file": adv_path.name,
                "attack_name": attack_name,
                "scenario": scenario,
                "subset": subset_name,
                "family": "ALL",
                "n_tp_family": n_tp,
                "clean_attack_recall": float(clean_attack_recall),
                "n_clean_tp": n_tp,
                "asr_tp_only": float(asr),
            }
        )
    return rows


def _is_mal1k_attack(stem: str) -> bool:
    """Return True when an adversarial set belongs to the fixed 1k malicious subset.

    Verified against constraints/audit_attacks.py: deepfool/zoo/mal1k sets use the
    X_test_mal_1k base and matching *_mal1k_tp_idx.npy files.
    """
    lower = stem.lower()
    return ("mal1k" in lower) or ("deepfool" in lower) or ("zoo" in lower)


def _evaluate_adversarial_sets(
    models: dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    family_test: np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluate available adversarial .npy sets.

    Native: attack file source model == target model (existing behavior).
    Transfer (non-adaptive): baseline attack sets (ann_baseline/cnn_baseline) evaluated on
    other target models (restricted/adv baselines) as transfer attacks. Uses the source
    model's TP index file for alignment; TP-only ASR is computed over the TARGET model's
    own correctly detected samples (compute_tp_asr).
    """
    rows: list[dict[str, Any]] = []
    adv_files = _discover_adversarial_sets()
    if not adv_files:
        return rows

    y_test = np.asarray(y_test).astype(np.int64).reshape(-1)
    family_test = np.asarray(family_test)

    # Known source model names for transfer mapping (baseline attack files).
    baseline_source_names = [n for n in ("ann_baseline", "cnn_baseline", "rf_baseline") if n]
    loaded_names = sorted(models.keys(), key=len, reverse=True)
    # Cache each target model's clean predictions on each base subset (test / test_mal_1k).
    # This avoids repeated full-split inference across attack files and gives paired clean recall.
    clean_pred_cache: dict[tuple[str, str], np.ndarray] = {}

    for adv_path in adv_files:
        stem = adv_path.stem
        orig_path = adv_path.with_name(f"{stem}_orig.npy")
        if orig_path.exists():
            rows.extend(_evaluate_sidecar_adversarial_set(adv_path, orig_path, models, loaded_names))
            continue

        # Identify source model from filename prefix.
        source_model_name = None
        for candidate in loaded_names:
            if stem.startswith(candidate + "_"):
                source_model_name = candidate
                break
        if source_model_name is None:
            # allow mapping to known baseline sources even if not loaded? no, need loaded for alignment context
            for candidate in baseline_source_names:
                if stem.startswith(candidate + "_"):
                    source_model_name = candidate
                    break
        if source_model_name is None:
            raise ValueError(
                f"Cannot map adversarial file '{adv_path.name}' to a known source model. "
                "Expected filename to start with a known model name (e.g., ann_baseline_...). "
                "Owner/blocker: Member 2/3 naming convention or benchmark loader mapping (Member 5)."
            )

        X_adv = np.load(adv_path, allow_pickle=False)
        X_adv = np.asarray(X_adv, dtype=np.float32)
        if X_adv.ndim != 2:
            raise ValueError(f"Adversarial file {adv_path.name} must be 2D, got {X_adv.shape}.")

        # Alignment rule (verified against constraints/audit_attacks.py):
        # mal1k/deepfool/zoo sets belong to X_test_mal_1k; others belong to X_test.
        # Use the matching *_tp_idx.npy files saved by M2/M3 for the SOURCE model.
        if _is_mal1k_attack(stem):
            X_base = _load_npy(config.FROZEN_SPLITS_DIR / "X_test_mal_1k.npy", "Member 1", "frozen malicious 1k subset")
            y_base = _load_npy(config.FROZEN_SPLITS_DIR / "y_test_mal_1k.npy", "Member 1", "frozen malicious 1k labels").astype(np.int64).reshape(-1)
            fam_path = config.FROZEN_SPLITS_DIR / "family_test_mal_1k.npy"
            family_base = np.load(fam_path, allow_pickle=True) if fam_path.exists() else None
            subset_name = "test_mal_1k"
            tp_idx_path = config.GENERATED_ADV_DIR / f"{source_model_name}_mal1k_tp_idx.npy"
        else:
            X_base = X_test
            y_base = y_test
            family_base = family_test
            subset_name = "test"
            tp_idx_path = config.GENERATED_ADV_DIR / f"{source_model_name}_test_tp_idx.npy"

        tp_idx = np.load(_require_file(tp_idx_path, "Member 2/3", f"TP index file for {adv_path.name}"), allow_pickle=False)
        tp_idx = np.asarray(tp_idx).astype(np.int64).reshape(-1)
        if tp_idx.size == 0:
            raise ValueError(f"TP index file {tp_idx_path.name} is empty; cannot evaluate {adv_path.name}.")
        if np.any(tp_idx < 0) or np.any(tp_idx >= len(X_base)):
            raise ValueError(
                f"TP index file {tp_idx_path.name} contains out-of-range indices for {subset_name} "
                f"(n_base={len(X_base)}). Owner/blocker: Member 2/3."
            )

        X_orig = np.asarray(X_base[tp_idx], dtype=np.float32)
        y_tp = y_base[tp_idx]
        fam_tp = family_base[tp_idx] if family_base is not None else np.array(["unknown"] * len(tp_idx))

        if len(X_adv) != len(tp_idx):
            raise ValueError(
                f"Cannot align adversarial set {adv_path.name} (n={len(X_adv)}) to TP subset "
                f"{tp_idx_path.name} (n_tp={len(tp_idx)}) for source {source_model_name} on {subset_name}. "
                "Owner/blocker: Member 2/3 must provide matching TP index metadata/naming; "
                "Member 5 benchmark refuses to guess alignment."
            )

        attack_name = stem[len(source_model_name) + 1 :]
        is_adaptive = "adaptive" in attack_name.lower()

        # Determine target models for this attack file.
        target_names: list[tuple[str, str]] = []  # (target_model_name, evaluation_mode)
        if source_model_name in models:
            target_names.append((source_model_name, "native"))
        # Transfer: evaluate baseline-source non-adaptive attacks on other loaded models (restricted/adv/ensemble etc.).
        if (not is_adaptive) and (source_model_name in {"ann_baseline", "cnn_baseline", "rf_baseline"}):
            for tname in loaded_names:
                if tname == source_model_name:
                    continue
                # keep transfer focused on M5 defended/restricted models + baselines/ensemble for comparison
                target_names.append((tname, "transfer"))

        # De-dup while preserving order
        seen_targets: set[tuple[str, str]] = set()
        uniq_targets: list[tuple[str, str]] = []
        for item in target_names:
            if item not in seen_targets:
                uniq_targets.append(item)
                seen_targets.add(item)

        for target_model_name, evaluation_mode in uniq_targets:
            model = models[target_model_name]
            cache_key = (target_model_name, subset_name)
            if cache_key not in clean_pred_cache:
                clean_pred_cache[cache_key], _ = _predict_labels_and_scores(model, X_base)
            pred_full_clean = clean_pred_cache[cache_key]
            mal_mask = y_base == 1
            clean_attack_recall = (
                float(np.mean(pred_full_clean[mal_mask] == 1)) if np.any(mal_mask) else 0.0
            )
            pred_clean_tp = pred_full_clean[tp_idx]
            n_clean_tp = int(np.sum(pred_clean_tp == 1))
            pred_adv_tp, _ = _predict_labels_and_scores(model, X_adv)
            asr = compute_tp_asr(y_tp, pred_clean_tp, pred_adv_tp)

            if is_adaptive:
                scenario = "adaptive"
            elif evaluation_mode == "transfer":
                scenario = "non_adaptive_transfer"
            else:
                scenario = "non_adaptive"

            # Per-family ASR on TP subset (target model's own TPs via compute_tp_asr),
            # always paired with the target model's clean attack recall.
            for fam_name in sorted(np.unique(fam_tp).tolist()):
                m = np.asarray(fam_tp) == fam_name
                fam_asr = compute_tp_asr(y_tp[m], pred_clean_tp[m], pred_adv_tp[m])
                if family_base is not None:
                    fam_recall_mask = mal_mask & (np.asarray(family_base) == fam_name)
                else:
                    fam_recall_mask = np.zeros(len(y_base), dtype=bool)
                    fam_recall_mask[tp_idx[np.asarray(fam_tp) == fam_name]] = True
                fam_recall = (
                    float(np.mean(pred_full_clean[fam_recall_mask] == 1))
                    if np.any(fam_recall_mask)
                    else 0.0
                )
                rows.append(
                    {
                        "model": target_model_name,
                        "source_model": source_model_name,
                        "evaluation_mode": evaluation_mode,
                        "attack_file": adv_path.name,
                        "attack_name": attack_name,
                        "scenario": scenario,
                        "subset": subset_name,
                        "family": str(fam_name),
                        "n_tp_family": int(np.sum(m)),
                        "clean_attack_recall": float(fam_recall),
                        "n_clean_tp": int(n_clean_tp),
                        "asr_tp_only": float(fam_asr),
                    }
                )

            rows.append(
                {
                    "model": target_model_name,
                    "source_model": source_model_name,
                    "evaluation_mode": evaluation_mode,
                    "attack_file": adv_path.name,
                    "attack_name": attack_name,
                    "scenario": scenario,
                    "subset": subset_name,
                    "family": "ALL",
                    "n_tp_family": int(len(tp_idx)),
                    "clean_attack_recall": float(clean_attack_recall),
                    "n_clean_tp": int(n_clean_tp),
                    "asr_tp_only": float(asr),
                }
            )

    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _plot_clean_metrics(clean_rows: list[dict[str, Any]], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError(
            "matplotlib is required for PNG export (see requirements.txt). "
            "Ask before installing dependencies if it is missing."
        ) from exc

    if not clean_rows:
        return
    labels = [r["model"] for r in clean_rows]
    macro_f1 = [float(r["macro_f1"]) for r in clean_rows]
    recall = [float(r["attack_recall"]) for r in clean_rows]
    fpr = [float(r["fpr"]) for r in clean_rows]

    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.5), 4.5))
    ax.bar(x - width, macro_f1, width, label="Macro-F1")
    ax.bar(x, recall, width, label="Attack Recall")
    ax.bar(x + width, fpr, width, label="FPR")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Clean Model Metrics (Test Split)")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_asr(asr_rows: list[dict[str, Any]], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError(
            "matplotlib is required for PNG export (see requirements.txt). "
            "Ask before installing dependencies if it is missing."
        ) from exc

    overall = [r for r in asr_rows if r.get("family") == "ALL"]
    if not overall:
        return
    labels = [
        f"{r['model']}<-{r.get('source_model','?')}::{r['attack_name']}"
        f"[{r.get('scenario','?')} | recall={float(r.get('clean_attack_recall', float('nan'))):.3f}]"
        for r in overall
    ]
    values = [float(r["asr_tp_only"]) for r in overall]
    fig, ax = plt.subplots(figsize=(max(12, len(labels) * 0.35), 5.5))
    ax.bar(np.arange(len(labels)), values)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("ASR (TP-only)")
    ax.set_title("Adversarial ASR by Target<-Source/Attack (paired with clean attack recall)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_epsilon_asr_curves(asr_rows: list[dict[str, Any]], out_path: Path) -> None:
    """Raw-unit epsilon-vs-ASR curves using M4's median |delta Flow Duration| (ms) table."""
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required for PNG export.") from exc

    table_path = config.RESULTS_DIR / "m4_epsilon_translation_table.csv"
    if not table_path.exists():
        return
    import csv

    with table_path.open("r", encoding="utf-8", newline="") as handle:
        raw_deltas: dict[str, float] = {}
        for row in csv.DictReader(handle):
            if row.get("feature") == "Flow Duration" and row.get("median_abs_delta_ms"):
                try:
                    raw_deltas[row["attack_file"]] = float(row["median_abs_delta_ms"])
                except ValueError:
                    pass
    native = [
        r
        for r in asr_rows
        if r.get("family") == "ALL"
        and r.get("scenario") == "non_adaptive"
        and ("fgsm" in r.get("attack_name", "") or "pgd" in r.get("attack_name", ""))
        and r.get("attack_file") in raw_deltas
    ]
    if not native:
        return

    grouped: dict[tuple[str, str, str], list[tuple[float, float, float]]] = {}
    for r in native:
        name = r["attack_name"]
        method = "fgsm" if "fgsm" in name else "pgd"
        mode = "constrained" if "constrained" in name else "unconstrained"
        key = (r["model"], method, mode)
        grouped.setdefault(key, []).append(
            (raw_deltas[r["attack_file"]], float(r["asr_tp_only"]), float(r.get("clean_attack_recall", float("nan"))))
        )

    fig, ax = plt.subplots(figsize=(9, 5))
    for (model, method, mode), points in sorted(grouped.items()):
        points.sort()
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        recall = points[0][2]
        ax.plot(
            xs,
            ys,
            marker="o",
            label=f"{model} {method} {mode} (recall={recall:.3f})",
            linewidth=1.5,
        )
    ax.set_xlabel("Median raw-unit |Δ Flow Duration| (ms, M4 epsilon translation table)")
    ax.set_ylabel("TP-only ASR")
    ax.set_ylim(0, 1.05)
    ax.set_title("Native Baseline: Raw-Unit Epsilon vs. ASR (paired with clean attack recall)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_scenario_bars(asr_rows: list[dict[str, Any]], out_path: Path) -> None:
    """Separate non-adaptive, transfer, and adaptive robustness bars with paired recall."""
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required for PNG export.") from exc

    overall = [r for r in asr_rows if r.get("family") == "ALL"]
    if not overall:
        return
    scenarios = ["non_adaptive", "non_adaptive_transfer", "adaptive"]
    grouped: dict[str, dict[str, tuple[float, float]]] = {}
    for r in overall:
        s = r.get("scenario", "")
        if s not in scenarios:
            continue
        m = r["model"]
        grouped.setdefault(m, {}).setdefault(s, (float(r["asr_tp_only"]), float(r.get("clean_attack_recall", float("nan")))))

    models = sorted(grouped.keys())
    labels = [f"{m} (recall={_clean_recall_of_model(overall, m):.3f})" for m in models]
    x = np.arange(len(models))
    width = 0.26
    fig, ax = plt.subplots(figsize=(max(10, len(models) * 1.1), 4.8))
    for i, scenario in enumerate(scenarios):
        vals = [grouped[m][scenario][0] if scenario in grouped[m] else np.nan for m in models]
        ax.bar(x + (i - 1) * width, vals, width, label=f"{scenario} (mean ASR)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean TP-only ASR")
    ax.set_title("Non-Adaptive vs. Transfer vs. Adaptive Robustness (paired clean attack recall)")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _clean_recall_of_model(overall: list[dict[str, Any]], model: str) -> float:
    vals = [float(r["clean_attack_recall"]) for r in overall if r["model"] == model and "clean_attack_recall" in r]
    return float(np.mean(vals)) if vals else float("nan")


def evaluate_model_suite(eval_only: bool = False) -> None:
    """Evaluate all available baseline/defended checkpoints across clean and adversarial suites.

    - eval_only=True: never trains; only loads frozen artifacts/checkpoints and evaluates.
    - Uses test split for evaluation only (never for training).
    - Missing required artifacts fail with clear owner/blocker messages.
    """
    _ = eval_only  # This function is evaluation-only by design; flag kept for explicit CLI contract.

    # Required frozen data (M1)
    X_test = _load_npy(config.FROZEN_SPLITS_DIR / "X_test.npy", "Member 1", "frozen test features")
    y_test = _load_npy(config.FROZEN_SPLITS_DIR / "y_test.npy", "Member 1", "frozen test labels").astype(np.int64).reshape(-1)
    family_path = config.FROZEN_SPLITS_DIR / "family_test.npy"
    if family_path.exists():
        family_test = np.load(family_path, allow_pickle=True)
    else:
        family_test = np.array(["unknown"] * len(y_test))

    models = _load_model_bundle()

    clean_rows: list[dict[str, Any]] = []
    family_rows: list[dict[str, Any]] = []
    for model_name, model in models.items():
        y_pred, scores = _predict_labels_and_scores(model, X_test)
        metrics = _binary_metrics(y_test, y_pred, scores)
        clean_rows.append({"model": model_name, **metrics})
        for row in _per_family_metrics(y_test, y_pred, family_test):
            family_rows.append({"model": model_name, **row})

    asr_rows = _evaluate_adversarial_sets(models, X_test, y_test, family_test)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    clean_csv = config.RESULTS_DIR / "master_clean_metrics.csv"
    family_csv = config.RESULTS_DIR / "master_family_metrics.csv"
    asr_csv = config.RESULTS_DIR / "master_asr_tp_only.csv"
    summary_json = config.RESULTS_DIR / "master_benchmark_summary.json"

    _write_csv(
        clean_csv,
        clean_rows,
        ["model", "n_samples", "accuracy", "macro_f1", "attack_recall", "benign_recall", "fpr", "roc_auc", "tp", "tn", "fp", "fn"],
    )
    _write_csv(
        family_csv,
        family_rows,
        ["model", "family", "n_rows", "attack_rows", "benign_rows", "attack_detected_tp", "attack_missed_fn", "attack_recall", "benign_tn", "benign_fp", "benign_fpr"],
    )
    asr_fields = ["model", "source_model", "evaluation_mode", "attack_file", "attack_name", "scenario", "subset", "family", "n_tp_family", "clean_attack_recall", "n_clean_tp", "asr_tp_only"]
    _write_csv(asr_csv, asr_rows, asr_fields)
    # Keep non-adaptive, non-adaptive transfer, and adaptive results separate for reporting.
    non_adaptive_rows = [r for r in asr_rows if r.get("scenario") == "non_adaptive"]
    transfer_rows = [r for r in asr_rows if r.get("scenario") == "non_adaptive_transfer"]
    adaptive_rows = [r for r in asr_rows if r.get("scenario") == "adaptive"]
    blackbox_rows = [r for r in asr_rows if str(r.get("scenario", "")).startswith("blackbox_")]
    _write_csv(config.RESULTS_DIR / "master_asr_non_adaptive.csv", non_adaptive_rows, asr_fields)
    _write_csv(config.RESULTS_DIR / "master_asr_transfer.csv", transfer_rows, asr_fields)
    _write_csv(config.RESULTS_DIR / "master_asr_adaptive.csv", adaptive_rows, asr_fields)
    _write_csv(config.RESULTS_DIR / "master_asr_blackbox.csv", blackbox_rows, asr_fields)
    # Keep IDSGAN (X_val go/no-go) unmistakably separate from X_test black-box rows.
    blackbox_val_rows = [r for r in blackbox_rows if r.get("subset") == "val_malicious"]
    blackbox_test_rows = [r for r in blackbox_rows if r.get("subset") != "val_malicious"]
    _write_csv(config.RESULTS_DIR / "master_asr_blackbox_val.csv", blackbox_val_rows, asr_fields)
    _write_csv(config.RESULTS_DIR / "master_asr_blackbox_test.csv", blackbox_test_rows, asr_fields)

    _plot_clean_metrics(clean_rows, config.RESULTS_DIR / "master_clean_metrics.png")
    _plot_asr(asr_rows, config.RESULTS_DIR / "master_asr_tp_only.png")
    _plot_epsilon_asr_curves(asr_rows, config.RESULTS_DIR / "master_epsilon_asr_curves.png")
    _plot_scenario_bars(asr_rows, config.RESULTS_DIR / "master_scenario_asr_bars.png")

    summary = {
        "eval_only": bool(eval_only),
        "models_evaluated": sorted(models.keys()),
        "clean_rows": len(clean_rows),
        "family_rows": len(family_rows),
        "asr_rows": len(asr_rows),
        "notes": [
            "ASR is TP-only (computed over malicious samples correctly detected before attack).",
            "Every ASR row reports clean_attack_recall (target clean detection recall on the aligned subset) next to asr_tp_only.",
            "Non-adaptive, non-adaptive transfer, and adaptive results are written to separate CSVs.",
            "No training is performed by this benchmark; it only evaluates frozen artifacts.",
            "If adversarial/defended artifacts are missing, results include available clean baselines only.",
        ],
        "artifacts": {
            "clean_csv": str(clean_csv),
            "family_csv": str(family_csv),
            "asr_csv": str(asr_csv),
            "asr_non_adaptive_csv": str(config.RESULTS_DIR / "master_asr_non_adaptive.csv"),
            "asr_transfer_csv": str(config.RESULTS_DIR / "master_asr_transfer.csv"),
            "asr_adaptive_csv": str(config.RESULTS_DIR / "master_asr_adaptive.csv"),
            "asr_blackbox_csv": str(config.RESULTS_DIR / "master_asr_blackbox.csv"),
            "asr_blackbox_val_csv": str(config.RESULTS_DIR / "master_asr_blackbox_val.csv"),
            "asr_blackbox_test_csv": str(config.RESULTS_DIR / "master_asr_blackbox_test.csv"),
            "clean_plot": str(config.RESULTS_DIR / "master_clean_metrics.png"),
            "asr_plot": str(config.RESULTS_DIR / "master_asr_tp_only.png"),
            "epsilon_asr_plot": str(config.RESULTS_DIR / "master_epsilon_asr_curves.png"),
            "scenario_bars_plot": str(config.RESULTS_DIR / "master_scenario_asr_bars.png"),
        },
    }
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print(f"[master_benchmark] evaluated models: {', '.join(summary['models_evaluated'])}")
    print(f"[master_benchmark] wrote {clean_csv}")
    print(f"[master_benchmark] wrote {family_csv}")
    print(f"[master_benchmark] wrote {asr_csv}")
    if not asr_rows:
        print(
            "[master_benchmark] no adversarial .npy sets found in attacks/generated_adv/ "
            "(Member 2/3 deliverables). Clean metrics were still exported."
        )


def main() -> None:
    """CLI entrypoint supporting Day 7 clean-clone verification (`--eval-only`)."""
    parser = argparse.ArgumentParser(description="Run master ML-IDS adversarial benchmark.")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluate frozen checkpoints and adversarial .npy sets without retraining.",
    )
    args = parser.parse_args()
    evaluate_model_suite(eval_only=args.eval_only)


if __name__ == "__main__":
    main()
