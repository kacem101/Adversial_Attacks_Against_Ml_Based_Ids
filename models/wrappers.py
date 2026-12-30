"""Baseline NIDS model architectures, ART wrappers, and soft-voting ensemble.

Owner: Member 1 (Data, Baselines & Ensemble Lead).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from art.estimators.classification import PyTorchClassifier, SklearnClassifier
from sklearn.ensemble import RandomForestClassifier

import config


class TabularANN(nn.Module):
    """Compact PyTorch MLP producing 2-class logits for scaled flow features."""

    def __init__(self, input_dim: int, num_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TabularCNN(nn.Module):
    """Compact 1D-CNN over the ordered feature vector (N, 1, D)."""

    def __init__(self, input_dim: int, num_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.classifier(self.features(x).flatten(1))


def build_rf_classifier(seed: int = config.RANDOM_SEED) -> Any:
    """Construct baseline scikit-learn RandomForestClassifier."""
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=24,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )


def build_ann_classifier(input_dim: int, num_classes: int = 2) -> Any:
    """Construct PyTorch tabular MLP/ANN intrusion classifier."""
    return TabularANN(input_dim=input_dim, num_classes=num_classes)


def build_cnn_classifier(input_dim: int, num_classes: int = 2) -> Any:
    """Construct PyTorch 1D-CNN intrusion classifier."""
    return TabularCNN(input_dim=input_dim, num_classes=num_classes)


def wrap_with_art(model: Any, input_shape: tuple[int, ...], clip_values: tuple[float, float]) -> Any:
    """Wrap a scikit-learn or PyTorch model in the matching ART classifier estimator."""
    if isinstance(model, nn.Module):
        return PyTorchClassifier(
            model=model,
            loss=nn.CrossEntropyLoss(),
            optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
            input_shape=input_shape,
            nb_classes=2,
            clip_values=clip_values,
        )
    if hasattr(model, "predict_proba") and hasattr(model, "fit"):
        return SklearnClassifier(model=model, clip_values=clip_values)
    raise TypeError(f"Unsupported model type for ART wrapping: {type(model)!r}")


def _to_probabilities(estimator: Any, X: np.ndarray) -> np.ndarray:
    """Return an (n, 2) probability matrix from either a raw or ART classifier."""
    X = np.asarray(X, dtype=np.float32)
    if len(X) == 0:
        return np.empty((0, 2), dtype=np.float64)
    if isinstance(estimator, nn.Module):
        estimator.eval()
        try:
            dev = next(estimator.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
        chunks = []
        with torch.no_grad():
            for start in range(0, len(X), 8192):
                xb = torch.from_numpy(X[start : start + 8192]).to(dev)
                chunks.append(estimator(xb).detach().cpu().numpy())
        raw = np.concatenate(chunks, axis=0)
    elif hasattr(estimator, "predict_proba"):
        raw = np.asarray(estimator.predict_proba(X))
    else:
        raw = np.asarray(estimator.predict(X))
    if raw.ndim == 1:
        labels = raw.astype(np.int64)
        probs = np.zeros((len(labels), 2), dtype=np.float64)
        probs[np.arange(len(labels)), labels] = 1.0
        return probs
    if raw.ndim != 2 or raw.shape[1] < 2:
        raise ValueError(f"Expected (n, 2) scores from estimator, got {raw.shape}.")

    raw = raw[:, :2].astype(np.float64)
    # ART PyTorchClassifier.predict returns logits; ART SklearnClassifier returns probabilities.
    is_art_torch = estimator.__class__.__name__ == "PyTorchClassifier"
    is_probability = (
        not is_art_torch
        and np.all(raw >= -1e-6)
        and np.all(raw <= 1.0 + 1e-6)
        and np.allclose(raw.sum(axis=1), 1.0, atol=1e-4)
    )
    if is_probability:
        return raw
    shifted = raw - np.max(raw, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


class SoftVotingEnsemble:
    """Unified soft-voting ensemble combining heterogeneous RF, ANN, and CNN classifiers."""

    def __init__(self, estimators: list[tuple[str, Any]], weights: list[float] | None = None) -> None:
        self.estimators = estimators
        if weights is None:
            self.weights = [1.0 / len(estimators)] * len(estimators) if estimators else []
        else:
            if len(weights) != len(estimators):
                raise ValueError("weights length must match estimators length.")
            total = float(sum(weights))
            if total <= 0:
                raise ValueError("weights must sum to a positive value.")
            self.weights = [float(w) / total for w in weights]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Compute weighted mean class probabilities across all ensemble estimators."""
        if not self.estimators:
            raise ValueError("Ensemble has no estimators.")
        weighted = np.zeros((len(X), 2), dtype=np.float64)
        for (_, estimator), weight in zip(self.estimators, self.weights):
            weighted += weight * _to_probabilities(estimator, X)
        return weighted

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary class labels from aggregated ensemble probabilities."""
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


class DifferentiableSubEnsemble(nn.Module):
    """Differentiable ANN+CNN mean-logit surrogate for adaptive white-box attacks."""

    def __init__(self, ann: nn.Module, cnn: nn.Module) -> None:
        super().__init__()
        self.ann = ann
        self.cnn = cnn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.ann(x) + self.cnn(x))


def load_torch_model(
    path: Path,
    builder: Any,
    input_dim: int,
    num_classes: int = 2,
) -> nn.Module:
    """Load a saved state_dict into a freshly constructed PyTorch classifier."""
    model = builder(input_dim=input_dim, num_classes=num_classes)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def load_baseline_models(
    ckpt_dir: Path = config.CHECKPOINTS_DIR,
    suffix: str = "baseline",
    input_dim: int | None = None,
) -> dict[str, Any]:
    """Load RF/ANN/CNN checkpoints named ``rf_{suffix}.joblib``, ``ann_{suffix}.pt``, ``cnn_{suffix}.pt``."""
    import json

    if input_dim is None:
        with config.FEATURE_SCHEMA_PATH.open("r", encoding="utf-8") as handle:
            input_dim = len(json.load(handle)["ordered_features"])
    return load_models_from_files(
        ckpt_dir / f"rf_{suffix}.joblib",
        ckpt_dir / f"ann_{suffix}.pt",
        ckpt_dir / f"cnn_{suffix}.pt",
        input_dim=input_dim,
    )


def load_models_from_files(
    rf_path: Path,
    ann_path: Path,
    cnn_path: Path,
    input_dim: int,
) -> dict[str, Any]:
    """Load a heterogeneous RF/ANN/CNN trio from explicit checkpoint paths."""
    return {
        "rf": joblib.load(rf_path),
        "ann": load_torch_model(ann_path, build_ann_classifier, input_dim=input_dim),
        "cnn": load_torch_model(cnn_path, build_cnn_classifier, input_dim=input_dim),
    }
