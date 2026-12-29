"""Adversarial inoculation, offline RF augmentation, restricted features, and ensembles.

Owners: Member 5 (Inoculation & Restricted Defense) and Member 1 (Hardened Ensemble).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def train_adversarial_nn(
    estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    attack_cfg: dict[str, Any],
) -> Any:
    """Harden a PyTorch ANN or CNN estimator using ART AdversarialTrainer."""
    raise NotImplementedError("Member 5: implement ART AdversarialTrainer loop.")


def train_augmented_rf(
    X_clean: np.ndarray,
    y_clean: np.ndarray,
    X_adv: np.ndarray,
    y_adv: np.ndarray,
) -> Any:
    """Retrain Random Forest on clean plus constrained adversarial samples."""
    raise NotImplementedError("Member 5: implement offline adversarial augmentation for RF.")


def train_restricted_feature_model(
    model_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    dropped_indices: Sequence[int],
) -> Any:
    """Train a classifier masking out high-vulnerability mutable features."""
    raise NotImplementedError("Member 5: implement restricted-feature classifier wrapper.")


def build_hardened_ensemble(rf_model: Any, ann_model: Any, cnn_model: Any) -> Any:
    """Combine defended RF, ANN, and CNN checkpoints into a soft-voting ensemble."""
    from models.wrappers import SoftVotingEnsemble

    return SoftVotingEnsemble(
        estimators=[("rf", rf_model), ("ann", ann_model), ("cnn", cnn_model)],
        weights=[1.0, 1.0, 1.0],
    )
