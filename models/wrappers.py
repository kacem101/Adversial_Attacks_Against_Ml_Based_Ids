"""Baseline NIDS model architectures, ART wrappers, and soft-voting ensemble.

Owner: Member 1 (Data, Baselines & Ensemble Lead).
"""

from __future__ import annotations

from typing import Any

import numpy as np

import config


def build_rf_classifier(seed: int = config.RANDOM_SEED) -> Any:
    """Construct baseline scikit-learn RandomForestClassifier."""
    raise NotImplementedError("Member 1: implement Random Forest baseline builder.")


def build_ann_classifier(input_dim: int, num_classes: int = 2) -> Any:
    """Construct PyTorch tabular MLP/ANN intrusion classifier."""
    raise NotImplementedError("Member 1: implement PyTorch ANN baseline architecture.")


def build_cnn_classifier(input_dim: int, num_classes: int = 2) -> Any:
    """Construct PyTorch 1D-CNN intrusion classifier."""
    raise NotImplementedError("Member 1: implement PyTorch 1D-CNN baseline architecture.")


def wrap_with_art(model: Any, input_shape: tuple[int, ...], clip_values: tuple[float, float]) -> Any:
    """Wrap a scikit-learn or PyTorch model in the matching ART classifier estimator."""
    raise NotImplementedError("Member 1: implement ART Sklearn/PyTorch wrapper.")


class SoftVotingEnsemble:
    """Unified soft-voting ensemble combining heterogeneous RF, ANN, and CNN classifiers."""

    def __init__(self, estimators: list[tuple[str, Any]], weights: list[float] | None = None) -> None:
        self.estimators = estimators
        self.weights = weights

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Compute weighted mean class probabilities across all ensemble estimators."""
        raise NotImplementedError("Member 1: implement soft-voting probability aggregation.")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary class labels from aggregated ensemble probabilities."""
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)
