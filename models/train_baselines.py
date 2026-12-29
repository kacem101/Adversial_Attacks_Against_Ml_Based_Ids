"""Train and freeze Member 1 baseline models (RF, ANN, 1D-CNN) and soft-voting ensemble.

Training uses X_train_main/y_train_main only; val is used for checkpoint selection and
test is evaluated once after freezing. Run from the repository root:
    .venv\\Scripts\\python -m models.train_baselines
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

import config
from models.wrappers import (
    SoftVotingEnsemble,
    build_ann_classifier,
    build_cnn_classifier,
    build_rf_classifier,
    load_baseline_models,
    wrap_with_art,
)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    X = np.load(config.FROZEN_SPLITS_DIR / f"X_{name}.npy").astype(np.float32)
    y = np.load(config.FROZEN_SPLITS_DIR / f"y_{name}.npy").astype(np.int64)
    return X, y


def _clean_metrics(y_true: np.ndarray, probs: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "attack_recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "roc_auc": float(roc_auc_score(y_true, probs[:, 1])),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "accuracy": float((tp + tn) / len(y_true)),
    }


def _family_metrics(y_true: np.ndarray, y_pred: np.ndarray, family: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fam in np.unique(family):
        mask = family == fam
        yt = y_true[mask]
        yp = y_pred[mask]
        n_attack = int(np.sum(yt == 1))
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        out[str(fam)] = {
            "rows": int(mask.sum()),
            "attacks": n_attack,
            "recall": float(tp / n_attack) if n_attack else None,
            "fpr": float(fp / (len(yt) - n_attack)) if len(yt) > n_attack else None,
        }
    return out


FAMILY_BUCKETS: dict[str, tuple[str, ...]] = {
    "DoS/DDoS": ("DDoS", "DoS Hulk", "DoS GoldenEye", "DoS Slowhttptest", "DoS slowloris"),
    "PortScan": ("PortScan",),
    "Brute Force": ("FTP-Patator", "SSH-Patator", "Web Attack \ufffd Brute Force"),
    "Web/Botnet": ("Bot", "Web Attack \ufffd XSS", "Infiltration", "Heartbleed"),
}


def _bucket_metrics(y_true: np.ndarray, y_pred: np.ndarray, family: np.ndarray) -> dict[str, Any]:
    """Aggregate exact per-family recall/FPR into the four locked reporting buckets."""
    out: dict[str, Any] = {}
    for bucket, labels in FAMILY_BUCKETS.items():
        mask = np.isin(family, labels)
        yt = y_true[mask]
        yp = y_pred[mask]
        n_attack = int(np.sum(yt == 1))
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        out[bucket] = {
            "rows": int(mask.sum()),
            "attacks": n_attack,
            "recall": float(tp / n_attack) if n_attack else None,
            "fpr": float(fp / (len(yt) - n_attack)) if len(yt) > n_attack else None,
        }
    return out


def _train_torch(
    model: torch.nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    _set_seed(seed)
    device = torch.device("cpu")
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    # Balanced class weights to match the RF setup (17% attack prevalence).
    counts = np.bincount(y_train, minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )

    best_val_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(xb)
        train_loss = running / len(X_train)

        model.eval()
        with torch.no_grad():
            val_logits = []
            for start in range(0, len(X_val), 8192):
                val_logits.append(model(torch.from_numpy(X_val[start : start + 8192])).numpy())
            val_logits_np = np.concatenate(val_logits, axis=0)
        val_pred = np.argmax(val_logits_np, axis=1)
        val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_macro_f1": val_f1})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1

        print(f"  epoch {epoch + 1:02d}/{epochs}: loss={train_loss:.4f} val_macro_f1={val_f1:.4f}")

    assert best_state is not None
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "best_val_macro_f1": best_val_f1, "history": history}


def _torch_probs(model: torch.nn.Module, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            logits = model(torch.from_numpy(X[start : start + batch_size])).numpy().astype(np.float64)
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            exps = np.exp(shifted)
            chunks.append(exps / np.sum(exps, axis=1, keepdims=True))
    return np.concatenate(chunks, axis=0)


def recompute_metrics() -> dict[str, Any]:
    """Recompute clean val/test metrics from frozen checkpoints (no training)."""
    X_val, y_val = _load_split("val")
    X_test, y_test = _load_split("test")
    family_test = np.load(config.FROZEN_SPLITS_DIR / "family_test.npy", allow_pickle=True)
    models = load_baseline_models()
    rf, ann, cnn = models["rf"], models["ann"], models["cnn"]

    val_probs = {
        "rf_baseline": rf.predict_proba(X_val),
        "ann_baseline": _torch_probs(ann, X_val),
        "cnn_baseline": _torch_probs(cnn, X_val),
    }
    test_probs = {
        "rf_baseline": rf.predict_proba(X_test),
        "ann_baseline": _torch_probs(ann, X_test),
        "cnn_baseline": _torch_probs(cnn, X_test),
    }
    ensemble = SoftVotingEnsemble(
        estimators=[("rf", rf), ("ann", ann), ("cnn", cnn)],
        weights=[1.0, 1.0, 1.0],
    )
    val_probs["ensemble_baseline"] = ensemble.predict_proba(X_val)
    test_probs["ensemble_baseline"] = ensemble.predict_proba(X_test)

    results: dict[str, Any] = {"seed": config.RANDOM_SEED, "models": {}, "family_test": {}, "family_buckets": {}}
    for name, probs in test_probs.items():
        v_pred = np.argmax(val_probs[name], axis=1)
        t_pred = np.argmax(probs, axis=1)
        results["models"][name] = {
            "val": _clean_metrics(y_val, val_probs[name], v_pred),
            "test": _clean_metrics(y_test, probs, t_pred),
        }
        results["family_test"][name] = _family_metrics(y_test, t_pred, family_test)
        results["family_buckets"][name] = _bucket_metrics(y_test, t_pred, family_test)

    out_path = config.RESULTS_DIR / "baseline_clean_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main(reuse_rf: bool = False) -> None:
    t0 = time.time()
    _set_seed(config.RANDOM_SEED)
    ckpt_dir = config.CHECKPOINTS_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train = _load_split("train_main")
    X_val, y_val = _load_split("val")
    X_test, y_test = _load_split("test")
    family_test = np.load(config.FROZEN_SPLITS_DIR / "family_test.npy", allow_pickle=True)
    clip_values = (float(np.min(X_train)), float(np.max(X_train)))
    n_features = int(X_train.shape[1])
    print(f"Loaded splits: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}, clip={clip_values}")

    results: dict[str, Any] = {
        "seed": config.RANDOM_SEED,
        "feature_dim": n_features,
        "clip_values": list(clip_values),
        "checkpoint_selection": "val_macro_f1 (torch); fixed config for RF",
        "models": {},
    }
    test_probs: dict[str, np.ndarray] = {}

    # --- Random Forest ---
    print("Training rf_baseline ...")
    t_rf = time.time()
    import joblib

    rf_path = ckpt_dir / "rf_baseline.joblib"
    if reuse_rf and rf_path.exists():
        rf = joblib.load(rf_path)
        print("  reusing existing rf_baseline.joblib")
    else:
        rf = build_rf_classifier(seed=config.RANDOM_SEED)
        rf.fit(X_train, y_train)
    rf_probs_val = rf.predict_proba(X_val)
    rf_probs_test = rf.predict_proba(X_test)
    rf_val_pred = np.argmax(rf_probs_val, axis=1)
    rf_test_pred = np.argmax(rf_probs_test, axis=1)
    joblib.dump(rf, rf_path, compress=3)
    results["models"]["rf_baseline"] = {
        "val": _clean_metrics(y_val, rf_probs_val, rf_val_pred),
        "test": _clean_metrics(y_test, rf_probs_test, rf_test_pred),
        "train_seconds": round(time.time() - t_rf, 2),
    }
    test_probs["rf_baseline"] = rf_probs_test
    print(f"  rf_baseline done in {results['models']['rf_baseline']['train_seconds']}s")

    # --- ANN ---
    print("Training ann_baseline ...")
    t_ann = time.time()
    ann = build_ann_classifier(n_features, 2)
    ann_info = _train_torch(ann, X_train, y_train, X_val, y_val, epochs=12, batch_size=512, seed=config.RANDOM_SEED)
    torch.save(ann.state_dict(), ckpt_dir / "ann_baseline.pt")
    ann_probs_val = _torch_probs(ann, X_val)
    ann_probs_test = _torch_probs(ann, X_test)
    ann_val_pred = np.argmax(ann_probs_val, axis=1)
    ann_test_pred = np.argmax(ann_probs_test, axis=1)
    results["models"]["ann_baseline"] = {
        "val": _clean_metrics(y_val, ann_probs_val, ann_val_pred),
        "test": _clean_metrics(y_test, ann_probs_test, ann_test_pred),
        "train_seconds": round(time.time() - t_ann, 2),
        "training": ann_info,
    }
    test_probs["ann_baseline"] = ann_probs_test
    print(f"  ann_baseline done in {results['models']['ann_baseline']['train_seconds']}s")

    # --- 1D-CNN ---
    print("Training cnn_baseline ...")
    t_cnn = time.time()
    cnn = build_cnn_classifier(n_features, 2)
    cnn_info = _train_torch(cnn, X_train, y_train, X_val, y_val, epochs=12, batch_size=512, seed=config.RANDOM_SEED + 1)
    torch.save(cnn.state_dict(), ckpt_dir / "cnn_baseline.pt")
    cnn_probs_val = _torch_probs(cnn, X_val)
    cnn_probs_test = _torch_probs(cnn, X_test)
    cnn_val_pred = np.argmax(cnn_probs_val, axis=1)
    cnn_test_pred = np.argmax(cnn_probs_test, axis=1)
    results["models"]["cnn_baseline"] = {
        "val": _clean_metrics(y_val, cnn_probs_val, cnn_val_pred),
        "test": _clean_metrics(y_test, cnn_probs_test, cnn_test_pred),
        "train_seconds": round(time.time() - t_cnn, 2),
        "training": cnn_info,
    }
    test_probs["cnn_baseline"] = cnn_probs_test
    print(f"  cnn_baseline done in {results['models']['cnn_baseline']['train_seconds']}s")

    # --- Soft-voting baseline ensemble (equal weights) ---
    ensemble = SoftVotingEnsemble(
        estimators=[("rf", rf), ("ann", ann), ("cnn", cnn)],
        weights=[1.0, 1.0, 1.0],
    )
    ens_probs_val = ensemble.predict_proba(X_val)
    ens_probs_test = ensemble.predict_proba(X_test)
    ens_val_pred = np.argmax(ens_probs_val, axis=1)
    ens_test_pred = np.argmax(ens_probs_test, axis=1)
    results["models"]["ensemble_baseline"] = {
        "val": _clean_metrics(y_val, ens_probs_val, ens_val_pred),
        "test": _clean_metrics(y_test, ens_probs_test, ens_test_pred),
        "weights": ensemble.weights,
    }
    test_probs["ensemble_baseline"] = ens_probs_test

    # --- Per-family clean test breakdown ---
    results["family_test"] = {
        name: _family_metrics(y_test, np.argmax(probs, axis=1), family_test)
        for name, probs in test_probs.items()
    }
    results["family_buckets"] = {
        name: _bucket_metrics(y_test, np.argmax(probs, axis=1), family_test)
        for name, probs in test_probs.items()
    }

    # --- Verify ART wrapping on a small fixture ---
    with config.FEATURE_SCHEMA_PATH.open("r", encoding="utf-8") as handle:
        ordered_features = json.load(handle)["ordered_features"]
    for name, model in [("rf", rf), ("ann", ann), ("cnn", cnn)]:
        art_est = wrap_with_art(model, (n_features,), clip_values)
        out = art_est.predict(X_test[:4])
        assert out.shape == (4, 2), f"ART wrapper failed for {name}: {out.shape}"
    results["art_wrappers_verified"] = ["SklearnClassifier", "PyTorchClassifier"]

    metadata = {
        "random_seed": config.RANDOM_SEED,
        "n_features": n_features,
        "ordered_features": ordered_features,
        "clip_values": list(clip_values),
        "split_manifest": "data/frozen_splits/split_manifest.json",
        "preprocessing": ["imputer.joblib", "scaler.joblib"],
        "architectures": {
            "rf_baseline": "RandomForestClassifier(n_estimators=100, max_depth=24, min_samples_leaf=2, max_features='sqrt', class_weight='balanced_subsample')",
            "ann_baseline": "TabularANN: Linear(68,128)-ReLU-Dropout(0.2)-Linear(128,64)-ReLU-Dropout(0.2)-Linear(64,2)",
            "cnn_baseline": "TabularCNN: Conv1d(1,16,k=3)-ReLU-Conv1d(16,32,k=3)-ReLU-GAP-Linear(32,2)",
            "ensemble_baseline": "SoftVotingEnsemble(rf, ann, cnn; equal weights)",
        },
    }
    (ckpt_dir / "baseline_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (config.RESULTS_DIR / "baseline_clean_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Clean baseline test metrics ===")
    for name, m in results["models"].items():
        t = m["test"]
        print(
            f"{name:20s} Macro-F1={t['macro_f1']:.4f}  AttackRecall={t['attack_recall']:.4f}  "
            f"FPR={t['fpr']:.5f}  ROC-AUC={t['roc_auc']:.4f}"
        )
    print(f"\nSaved checkpoints and metrics in {round(time.time() - t0, 2)}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and freeze Member 1 baseline models.")
    parser.add_argument("--reuse-rf", action="store_true", help="Reuse existing rf_baseline.joblib if present.")
    parser.add_argument("--metrics-only", action="store_true", help="Recompute clean metrics from frozen checkpoints.")
    args = parser.parse_args()
    if args.metrics_only:
        results = recompute_metrics()
        for name, m in results["models"].items():
            t = m["test"]
            print(
                f"{name:20s} Macro-F1={t['macro_f1']:.4f}  AttackRecall={t['attack_recall']:.4f}  "
                f"FPR={t['fpr']:.5f}  ROC-AUC={t['roc_auc']:.4f}"
            )
    else:
        main(reuse_rf=args.reuse_rf)
