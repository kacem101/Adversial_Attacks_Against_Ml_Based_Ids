"""Adversarial inoculation, offline RF augmentation, restricted features, and ensembles.

Owners: Member 5 (Inoculation & Restricted Defense) and Member 1 (Hardened Ensemble).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

import config


def _as_2d_float32(X: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {arr.shape}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or Inf.")
    return arr


def _as_1d_labels(y: np.ndarray, expected_rows: int, name: str = "y") -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}.")
    if arr.shape[0] != expected_rows:
        raise ValueError(f"{name} length {arr.shape[0]} != expected rows {expected_rows}.")
    if not np.isfinite(arr.astype(np.float64)).all():
        raise ValueError(f"{name} contains NaN or Inf.")
    labels = arr.astype(np.int64)
    bad = set(np.unique(labels).tolist()) - {0, 1}
    if bad:
        raise ValueError(f"{name} must contain only binary labels {{0,1}}, got {sorted(bad)}.")
    return labels


def _validate_training_split(X_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = _as_2d_float32(X_train, "X_train")
    y = _as_1d_labels(y_train, expected_rows=X.shape[0], name="y_train")
    return X, y


def _normalize_dropped_indices(dropped_indices: Sequence[int], n_features: int) -> list[int]:
    if isinstance(dropped_indices, (str, bytes)):
        raise ValueError("dropped_indices must be a sequence of feature indices, not a string.")
    normalized: list[int] = []
    seen: set[int] = set()
    for raw in dropped_indices:
        idx = int(raw)
        if idx < 0 or idx >= n_features:
            raise ValueError(
                f"dropped index {idx} is out of range for feature dimension {n_features}."
            )
        if idx not in seen:
            normalized.append(idx)
            seen.add(idx)
    return normalized


def apply_feature_mask(X: np.ndarray, dropped_indices: Sequence[int]) -> np.ndarray:
    """Return a copy of X with dropped feature columns set to 0 (shape preserved)."""
    arr = _as_2d_float32(X, "X")
    idx = _normalize_dropped_indices(dropped_indices, arr.shape[1])
    masked = arr.copy()
    if idx:
        masked[:, idx] = 0.0
    return masked


class RestrictedFeatureClassifier:
    """Small wrapper that masks dropped features before delegating to a base model.

    The mask preserves input dimensionality so ART/PyTorch/scikit-learn models that
    expect the original feature width still work. This is Member 5's restricted-feature
    defense wrapper (it does not modify Member 1's model builders).
    """

    def __init__(self, model: Any, dropped_indices: Sequence[int], n_features: int) -> None:
        self.model = model
        self.dropped_indices_ = _normalize_dropped_indices(dropped_indices, n_features)
        self.n_features_ = int(n_features)
        self.mask_ = np.ones(self.n_features_, dtype=np.float32)
        if self.dropped_indices_:
            self.mask_[self.dropped_indices_] = 0.0

    def _mask(self, X: np.ndarray) -> np.ndarray:
        arr = _as_2d_float32(X, "X")
        if arr.shape[1] != self.n_features_:
            raise ValueError(
                f"X has {arr.shape[1]} features but this restricted model expects {self.n_features_}."
            )
        out = arr.copy()
        if self.dropped_indices_:
            out[:, self.dropped_indices_] = 0.0
        return out

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> "RestrictedFeatureClassifier":
        X_masked = self._mask(X)
        y_arr = _as_1d_labels(y, expected_rows=X_masked.shape[0], name="y")
        if not hasattr(self.model, "fit"):
            raise TypeError(f"Wrapped model of type {type(self.model).__name__} has no fit().")
        self.model.fit(X_masked, y_arr, **kwargs)
        return self

    def _torch_device(self) -> Any:
        import torch

        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_masked = self._mask(X)
        # Torch nn.Module support (restricted ANN/CNN).
        try:
            import torch

            is_torch = isinstance(self.model, torch.nn.Module)
        except Exception:
            is_torch = False

        if is_torch:
            import torch

            self.model.eval()
            device = self._torch_device()
            chunks: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(X_masked), 8192):
                    batch = torch.from_numpy(X_masked[start : start + 8192].astype(np.float32)).to(device)
                    logits = self.model(batch)
                    if logits.ndim == 1:
                        p1 = torch.sigmoid(logits)
                        probs = torch.stack([1.0 - p1, p1], dim=1)
                    else:
                        probs = torch.softmax(logits[:, :2], dim=1)
                    chunks.append(probs.detach().cpu().numpy().astype(np.float64))
            return np.concatenate(chunks, axis=0)

        if not hasattr(self.model, "predict_proba"):
            raise TypeError(f"Wrapped model of type {type(self.model).__name__} has no predict_proba().")
        return np.asarray(self.model.predict_proba(X_masked))

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_masked = self._mask(X)
        try:
            import torch

            is_torch = isinstance(self.model, torch.nn.Module)
        except Exception:
            is_torch = False

        if is_torch:
            probs = self.predict_proba(X_masked)
            return np.argmax(probs, axis=1)

        if hasattr(self.model, "predict"):
            return np.asarray(self.model.predict(X_masked))
        probs = self.predict_proba(X_masked)
        return np.argmax(probs, axis=1)


def _make_projected_attack(base_attack: Any, projector: Any) -> Any:
    """Wrap an ART evasion attack so outputs are projected by M4's domain projector.

    Returns an EvasionAttack instance (required by ART AdversarialTrainer).
    """
    try:
        from art.attacks.attack import EvasionAttack
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Missing dependency for adversarial training: ART EvasionAttack import failed."
        ) from exc

    class _ProjectedAttackProxy(EvasionAttack):
        _estimator_requirements = getattr(base_attack, "_estimator_requirements", ())

        def __init__(self) -> None:
            super().__init__(estimator=getattr(base_attack, "estimator", None))
            self.base_attack = base_attack
            self.projector = projector
            self._targeted = bool(getattr(base_attack, "targeted", False))

        @property
        def targeted(self) -> bool:
            return self._targeted

        @targeted.setter
        def targeted(self, value: bool) -> None:
            self._targeted = bool(value)
            if hasattr(self.base_attack, "targeted"):
                self.base_attack.targeted = bool(value)

        def generate(self, x: np.ndarray, y: np.ndarray | None = None, **kwargs: Any) -> np.ndarray:
            x_adv = self.base_attack.generate(x=x, y=y, **kwargs)
            try:
                projected = self.projector(np.asarray(x_adv, dtype=np.float32), np.asarray(x, dtype=np.float32))
            except NotImplementedError as exc:
                raise RuntimeError(
                    "M4 dependency missing: constraints.domain_constraints.project_adversarial_examples "
                    "is not implemented yet (Member 4 owns constraints/domain_constraints.py). "
                    "Adversarial inoculation with M4-projected PGD is blocked until that projector exists."
                ) from exc
            return np.asarray(projected, dtype=np.float32)

    return _ProjectedAttackProxy()


def _resolve_projector(attack_cfg: dict[str, Any]) -> Any | None:
    cfg = attack_cfg or {}
    projector = cfg.get("projector")
    use_projection = bool(cfg.get("use_projection", projector is not None))
    if projector is None and use_projection:
        # Fail clearly instead of silently skipping the projection required by the plan.
        try:
            from constraints.domain_constraints import project_adversarial_examples  # type: ignore
        except Exception as exc:  # pragma: no cover - defensive
            raise RuntimeError(
                "M4 dependency missing: cannot import constraints.domain_constraints.project_adversarial_examples "
                "(Member 4 owns constraints/domain_constraints.py)."
            ) from exc
        # If caller asked for projection but did not pass a bound projector, we require one.
        # Binding needs scaler+schema; we cannot guess those here.
        raise RuntimeError(
            "M4-projected PGD requested but no bound `projector` callable was provided in attack_cfg. "
            "Provide attack_cfg['projector'] = callable(X_adv, X_orig)->X_proj (typically "
            "attacks.whitebox_attacks.make_domain_projector() from Member 2/M4 interface), or pass "
            "attack_cfg['projector']=None and attack_cfg['use_projection']=False only for an explicit "
            "non-projected baseline experiment."
        )
    if projector is not None and not callable(projector):
        raise TypeError("attack_cfg['projector'] must be callable: projector(X_adv, X_orig) -> X_projected.")
    return projector


def _build_pgd_attack(estimator: Any, X_train: np.ndarray, attack_cfg: dict[str, Any]) -> Any:
    try:
        from art.attacks.evasion import ProjectedGradientDescent
    except Exception as exc:
        raise RuntimeError(
            "Missing dependency for adversarial training: adversarial-robustness-toolbox (ART) "
            "ProjectedGradientDescent import failed. Ask before installing requirements."
        ) from exc

    eps = float(attack_cfg.get("eps", 0.1))
    eps_step = float(attack_cfg.get("eps_step", max(eps / 10.0, 1e-4)))
    max_iter = int(attack_cfg.get("max_iter", 20))
    num_random_init = int(attack_cfg.get("num_random_init", 1))
    batch_size = int(attack_cfg.get("batch_size", min(256, len(X_train))))
    targeted = bool(attack_cfg.get("targeted", False))

    if eps <= 0:
        raise ValueError(f"attack_cfg['eps'] must be > 0, got {eps}.")
    if eps_step <= 0 or max_iter <= 0:
        raise ValueError("attack_cfg['eps_step'] and attack_cfg['max_iter'] must be positive.")

    return ProjectedGradientDescent(
        estimator=estimator,
        norm=np.inf,
        eps=eps,
        eps_step=eps_step,
        max_iter=max_iter,
        targeted=targeted,
        num_random_init=num_random_init,
        batch_size=batch_size,
        verbose=False,
    )


def _apply_balanced_class_weights(estimator: Any, y: np.ndarray) -> None:
    """Use M1's balanced class-weighted loss inside an ART PyTorchClassifier.

    M1 baselines were trained with class weights `counts.sum() / (2 * counts)`;
    ART's default wrap_with_art uses unweighted CrossEntropyLoss, which on a ~17%
    attack-prevalence split biases adversarial training toward predicting benign
    and collapses attack recall. Fixing the loss inside M5's training restores the
    baseline decision threshold without editing M1's wrappers.py.
    """
    import torch
    import torch.nn as nn

    counts = np.bincount(np.asarray(y).astype(np.int64), minlength=2).astype(np.float64)
    weights = torch.tensor(
        counts.sum() / (2.0 * np.maximum(counts, 1.0)),
        dtype=torch.float32,
    )
    if hasattr(estimator, "device"):
        weights = weights.to(estimator.device)
    elif hasattr(estimator, "model"):
        try:
            weights = weights.to(next(estimator.model.parameters()).device)
        except StopIteration:
            pass
    weighted_loss = nn.CrossEntropyLoss(weight=weights)
    # ART's PyTorchClassifier exposes `loss` as a read-only property backed by `_loss`.
    if hasattr(estimator, "_loss"):
        estimator._loss = weighted_loss
    else:
        estimator.loss = weighted_loss


def _val_macro_f1(model: Any, X_val: np.ndarray, y_val: np.ndarray) -> tuple[float, float, float]:
    """Compute (val_macro_f1, val_attack_recall, val_fpr) for validation-only selection."""
    from sklearn.metrics import f1_score

    try:
        import torch

        is_torch = isinstance(model, torch.nn.Module)
    except Exception:
        is_torch = False

    if is_torch:
        import torch

        model.eval()
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X_val), 8192):
                xb = torch.from_numpy(np.asarray(X_val[start : start + 8192], dtype=np.float32))
                try:
                    xb = xb.to(next(model.parameters()).device)
                except StopIteration:
                    pass
                chunks.append(model(xb).detach().cpu().numpy())
        logits = np.concatenate(chunks, axis=0)
    elif hasattr(model, "predict_proba"):
        logits = np.asarray(model.predict_proba(X_val))
    else:
        logits = np.asarray(model.predict(X_val))
    pred = np.argmax(logits[:, :2], axis=1) if logits.ndim == 2 else logits.astype(np.int64)
    yt = np.asarray(y_val).astype(np.int64)
    tp = int(np.sum((yt == 1) & (pred == 1)))
    fn = int(np.sum((yt == 1) & (pred == 0)))
    fp = int(np.sum((yt == 0) & (pred == 1)))
    tn = int(np.sum((yt == 0) & (pred == 0)))
    recall = float(tp / max(tp + fn, 1))
    fpr = float(fp / max(fp + tn, 1))
    macro_f1 = float(f1_score(yt, pred, average="macro", zero_division=0))
    return macro_f1, recall, fpr


def train_adversarial_nn(
    estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    attack_cfg: dict[str, Any],
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> Any:
    """Harden a PyTorch ANN or CNN estimator using ART AdversarialTrainer.

    Member 5 implementation.
    - Never uses test data for training (caller must pass train_main only).
    - Uses M1's balanced class-weighted loss so adversarial inoculation does not
      collapse attack recall on the imbalanced IDS split.
    - Supports M4-projected PGD via attack_cfg['projector'] (callable: X_adv,X_orig->X_proj).
      If projection is requested but unavailable, fails with a clear M4-owner message.
    - If X_val/y_val are supplied, selects the best epoch by validation macro-F1
      (validation data only; never test data for tuning or selection).
    """
    if estimator is None:
        raise ValueError("estimator is required (expected an ART PyTorchClassifier).")
    X, y = _validate_training_split(X_train, y_train)
    cfg = dict(attack_cfg or {})

    try:
        from art.defences.trainer import AdversarialTrainer
    except Exception as exc:
        raise RuntimeError(
            "Missing dependency for adversarial training: ART AdversarialTrainer import failed. "
            "Ask before installing adversarial-robustness-toolbox/torch requirements."
        ) from exc

    _apply_balanced_class_weights(estimator, y)

    attack = _build_pgd_attack(estimator, X, cfg)
    projector = _resolve_projector(cfg)
    if projector is not None:
        attack = _make_projected_attack(attack, projector)

    ratio = float(cfg.get("ratio", 0.5))
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"attack_cfg['ratio'] must be in (0, 1], got {ratio}.")

    nb_epochs = int(cfg.get("nb_epochs", 5))
    batch_size = int(cfg.get("batch_size", min(256, len(X))))
    if nb_epochs <= 0 or batch_size <= 0:
        raise ValueError("attack_cfg['nb_epochs'] and attack_cfg['batch_size'] must be positive.")

    has_val = (X_val is not None) and (y_val is not None)
    if has_val:
        Xv, yv = _validate_training_split(X_val, y_val)
    trainer = AdversarialTrainer(classifier=estimator, attacks=attack, ratio=ratio)

    history: list[dict[str, float]] = []
    best_state: dict[str, Any] | None = None
    best_f1 = -1.0
    for epoch in range(nb_epochs):
        trainer.fit(X, y, nb_epochs=1, batch_size=batch_size)
        if has_val:
            f1, recall, fpr = _val_macro_f1(estimator.model, Xv, yv)
            history.append(
                {"epoch": epoch + 1, "val_macro_f1": f1, "val_attack_recall": recall, "val_fpr": fpr}
            )
            print(
                f"  adv epoch {epoch + 1:02d}/{nb_epochs}: val_macro_f1={f1:.4f} "
                f"val_recall={recall:.4f} val_fpr={fpr:.5f}",
                flush=True,
            )
            if f1 > best_f1:
                best_f1 = f1
                best_state = {
                    k: v.detach().cpu().clone() for k, v in estimator.model.state_dict().items()
                }
    if has_val and best_state is not None:
        estimator.model.load_state_dict(best_state)
        estimator.model.eval()
        estimator_training_info = {
            "selection": "val_macro_f1",
            "best_epoch": int(np.argmax([h["val_macro_f1"] for h in history])) + 1,
            "best_val_macro_f1": float(max(h["val_macro_f1"] for h in history)),
            "history": history,
        }
    else:
        estimator_training_info = {"selection": "final_epoch", "nb_epochs": nb_epochs}
    setattr(estimator, "member5_training_info_", estimator_training_info)
    return estimator


def train_augmented_rf(
    X_clean: np.ndarray,
    y_clean: np.ndarray,
    X_adv: np.ndarray,
    y_adv: np.ndarray,
) -> Any:
    """Retrain Random Forest on clean plus constrained adversarial samples.

    Member 5 implementation (offline augmentation; ART AdversarialTrainer does not
    support scikit-learn RF). Never pass test data as X_clean/X_adv.
    """
    Xc, yc = _validate_training_split(X_clean, y_clean)
    Xa = _as_2d_float32(X_adv, "X_adv")
    ya = _as_1d_labels(y_adv, expected_rows=Xa.shape[0], name="y_adv")
    if Xc.shape[1] != Xa.shape[1]:
        raise ValueError(
            f"X_clean and X_adv feature dimensions differ: {Xc.shape[1]} != {Xa.shape[1]}."
        )

    try:
        from models.wrappers import build_rf_classifier
    except Exception as exc:
        raise RuntimeError(
            "M1 dependency missing: cannot import models.wrappers.build_rf_classifier "
            "(Member 1 owns models/wrappers.py)."
        ) from exc

    X_aug = np.vstack([Xc, Xa]).astype(np.float32)
    y_aug = np.concatenate([yc, ya]).astype(np.int64)
    # Shuffle deterministically to avoid ordered clean-then-adv batches.
    rng = np.random.default_rng(config.RANDOM_SEED)
    perm = rng.permutation(len(y_aug))
    X_aug = X_aug[perm]
    y_aug = y_aug[perm]

    model = build_rf_classifier(seed=config.RANDOM_SEED)
    model.fit(X_aug, y_aug)
    return model


def train_restricted_feature_model(
    model_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    dropped_indices: Sequence[int],
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epochs: int = 12,
    batch_size: int = 512,
) -> Any:
    """Train a classifier masking out high-vulnerability mutable features.

    Member 5 implementation. Returns a RestrictedFeatureClassifier wrapping a
    freshly built baseline model (RF/ANN/CNN from Member 1 wrappers).
    Torch models follow M1's 12-epoch schedule (Adam lr=1e-3, weight_decay=1e-5,
    balanced class weights, batch_size=512) with best validation macro-F1 selection
    when X_val/y_val are supplied. Validation/test data are never used for training.
    """
    X, y = _validate_training_split(X_train, y_train)
    model_key = str(model_type).strip().lower()
    n_features = X.shape[1]
    idx = _normalize_dropped_indices(dropped_indices, n_features)
    has_val = (X_val is not None) and (y_val is not None)
    if has_val:
        Xv, yv = _validate_training_split(X_val, y_val)
        if Xv.shape[1] != n_features:
            raise ValueError(f"X_val has {Xv.shape[1]} features, expected {n_features}.")

    try:
        from models.wrappers import build_ann_classifier, build_cnn_classifier, build_rf_classifier
    except Exception as exc:
        raise RuntimeError(
            "M1 dependency missing: cannot import RF/ANN/CNN builders from models.wrappers "
            "(Member 1 owns models/wrappers.py)."
        ) from exc

    if model_key == "rf":
        base_model: Any = build_rf_classifier(seed=config.RANDOM_SEED)
    elif model_key == "ann":
        base_model = build_ann_classifier(input_dim=n_features, num_classes=2)
    elif model_key == "cnn":
        base_model = build_cnn_classifier(input_dim=n_features, num_classes=2)
    else:
        raise ValueError("model_type must be one of: 'rf', 'ann', 'cnn'.")

    wrapper = RestrictedFeatureClassifier(model=base_model, dropped_indices=idx, n_features=n_features)

    if model_key == "rf":
        wrapper.fit(X, y)
        return wrapper

    # Train torch models with a small local loop (keeps dependency surface in M5 file).
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except Exception as exc:
        raise RuntimeError(
            "Missing dependency for restricted torch model training: torch import failed. "
            "Ask before installing requirements."
        ) from exc

    X_masked = wrapper._mask(X)
    ds = TensorDataset(torch.from_numpy(X_masked), torch.from_numpy(y.astype(np.int64)))
    loader = DataLoader(ds, batch_size=min(int(batch_size), len(ds)), shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = base_model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    # Balanced class-weighted loss matching M1 (models/train_baselines.py).
    class_counts = np.bincount(y.astype(np.int64), minlength=2).astype(np.float64)
    class_weights = torch.tensor(
        class_counts.sum() / (2.0 * np.maximum(class_counts, 1.0)),
        dtype=torch.float32,
        device=device,
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    Xv_masked = wrapper._mask(Xv) if has_val else None
    best_val_f1 = -1.0
    best_state: dict[str, Any] | None = None
    best_epoch = -1
    history: list[dict[str, float]] = []
    for epoch in range(int(epochs)):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
        if has_val:
            f1, recall, fpr = _val_macro_f1(model, Xv_masked, yv)
            history.append(
                {"epoch": epoch + 1, "val_macro_f1": f1, "val_attack_recall": recall, "val_fpr": fpr}
            )
            print(
                f"  restricted {model_key} epoch {epoch + 1:02d}/{epochs}: val_macro_f1={f1:.4f} "
                f"val_recall={recall:.4f} val_fpr={fpr:.5f}",
                flush=True,
            )
            if f1 > best_val_f1:
                best_val_f1 = f1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch + 1
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    wrapper.model = model
    wrapper.training_info_ = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "selection": "val_macro_f1" if has_val else "final_epoch",
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1 if has_val else None,
        "history": history,
    }
    return wrapper


def build_hardened_ensemble(rf_model: Any, ann_model: Any, cnn_model: Any) -> Any:
    """Combine defended RF, ANN, and CNN checkpoints into a soft-voting ensemble."""
    from models.wrappers import SoftVotingEnsemble

    return SoftVotingEnsemble(
        estimators=[("rf", rf_model), ("ann", ann_model), ("cnn", cnn_model)],
        weights=[1.0, 1.0, 1.0],
    )
