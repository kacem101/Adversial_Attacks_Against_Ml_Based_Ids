"""Black-box surrogate transfer, query-limited ZOO, and IDSGAN attacks.

Owner: Member 3 (Black-Box & IDSGAN Lead).

Public functions are complete and ready to run later. This module does not
train, attack, or load frozen splits at import time.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config
from attacks.idsgan import (
    IDSGANCritic,
    IDSGANGenerator,
    assemble_generated_flows,
    detect_mode_collapse,
    gradient_penalty,
    project_numpy_batch,
    schema_feature_groups,
)
from constraints.domain_constraints import load_feature_schema
from constraints.realism_auditor import audit_realism
from evaluation.master_benchmark import compute_tp_asr
from models.wrappers import TabularANN, wrap_with_art

BENIGN_LABEL = 0
ATTACK_LABEL = 1


# ---------------------------------------------------------------------------
# Surrogate MLP
# ---------------------------------------------------------------------------


class ShadowSurrogateMLP(nn.Module):
    """Configurable tabular MLP for the shadow-trained black-box surrogate.

    Default ``hidden_dims=(128, 64)`` and ``dropout=0.2`` match Member 1's
    ``TabularANN`` (Linear-ReLU-Dropout stack producing 2-class logits).
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 2,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError(f"input_dim must be positive, got {input_dim}.")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one layer width.")
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.dropout = float(dropout)

        layers: list[nn.Module] = []
        in_dim = self.input_dim
        for width in self.hidden_dims:
            layers.extend([nn.Linear(in_dim, width), nn.ReLU(), nn.Dropout(self.dropout)])
            in_dim = width
        layers.append(nn.Linear(in_dim, self.num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_shadow_surrogate(
    input_dim: int,
    num_classes: int = 2,
    hidden_dims: tuple[int, ...] = (128, 64),
    dropout: float = 0.2,
) -> nn.Module:
    """Construct the shadow surrogate MLP (untrained)."""
    if tuple(hidden_dims) == (128, 64) and abs(dropout - 0.2) < 1e-12:
        return TabularANN(input_dim=input_dim, num_classes=num_classes)
    return ShadowSurrogateMLP(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dims=hidden_dims,
        dropout=dropout,
    )


def resolve_input_dim(X: np.ndarray | None = None, schema: dict[str, Any] | None = None) -> int:
    """Prefer the frozen schema width; otherwise use the feature matrix."""
    if schema is None:
        schema_path = config.FEATURE_SCHEMA_PATH
        if schema_path.is_file():
            schema = load_feature_schema(schema_path)
    if schema is not None and schema.get("ordered_features"):
        n_schema = len(schema["ordered_features"])
        if X is not None and int(np.asarray(X).shape[1]) != n_schema:
            raise ValueError(
                f"Feature width {np.asarray(X).shape[1]} does not match schema ({n_schema})."
            )
        return n_schema
    if X is None:
        raise ValueError("Cannot resolve input_dim without X or a feature schema.")
    return int(np.asarray(X).shape[1])


def _select_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _set_reproducibility(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _as_xy(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y)
    if y_arr.ndim > 1:
        if y_arr.ndim == 2 and (y_arr.shape[0] == 1 or y_arr.shape[1] == 1):
            y_arr = y_arr.reshape(-1)
        else:
            y_arr = np.squeeze(y_arr)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {X_arr.shape}.")
    if y_arr.ndim != 1:
        raise ValueError(f"Expected 1D label vector, got shape {y_arr.shape}.")
    if len(X_arr) != len(y_arr):
        raise ValueError(f"X/y length mismatch: {len(X_arr)} vs {len(y_arr)}.")
    if not np.issubdtype(y_arr.dtype, np.integer):
        y_arr = np.rint(y_arr).astype(np.int64)
    else:
        y_arr = y_arr.astype(np.int64)
    return X_arr, y_arr


def train_shadow_surrogate(
    X_shadow: np.ndarray,
    y_shadow: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    *,
    hidden_dims: tuple[int, ...] = (128, 64),
    dropout: float = 0.2,
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    seed: int = config.RANDOM_SEED,
    device: str | torch.device | None = None,
    checkpoint_path: Path | None = None,
    num_classes: int = 2,
) -> nn.Module:
    """Train a local PyTorch MLP surrogate strictly on the disjoint shadow split.

    ``X_val`` / ``y_val`` are accepted for API compatibility with the shared
    Member 3 stub and are **not** used for training, early stopping, or
    hyperparameter selection (no test/val leakage). Frozen splits are assumed
    already imputed and StandardScaled by Member 1.
    """
    del X_val, y_val
    X_tr, y_tr = _as_xy(X_shadow, y_shadow)
    if epochs < 1:
        raise ValueError("epochs must be >= 1.")
    input_dim = resolve_input_dim(X_tr)
    _set_reproducibility(seed)
    torch_device = _select_device(device)

    model = build_shadow_surrogate(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dims=hidden_dims,
        dropout=dropout,
    )
    model.to(torch_device)
    model.train()

    counts = np.bincount(y_tr, minlength=num_classes).astype(np.float32)
    weights = torch.tensor(
        counts.sum() / (float(num_classes) * np.maximum(counts, 1.0)),
        dtype=torch.float32,
        device=torch_device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )

    history: list[dict[str, float]] = []
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for xb, yb in loader:
            xb = xb.to(torch_device)
            yb = yb.to(torch_device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(xb)
        history.append({"epoch": epoch + 1, "train_loss": running / max(len(X_tr), 1)})

    model.eval()
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else config.SHADOW_SURROGATE_CKPT
    save_shadow_surrogate_checkpoint(
        model,
        ckpt,
        extra={
            "input_dim": input_dim,
            "num_classes": num_classes,
            "hidden_dims": list(hidden_dims),
            "dropout": dropout,
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "history": history,
            "trained_on": "X_train_shadow only",
        },
    )
    return model.cpu()


def save_shadow_surrogate_checkpoint(
    model: nn.Module,
    path: Path,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Persist surrogate weights and architecture metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_class": type(model).__name__,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    meta_path = path.with_suffix(".json")
    json_safe = {k: v for k, v in payload.items() if k != "state_dict"}
    meta_path.write_text(json.dumps(json_safe, indent=2, default=str), encoding="utf-8")
    return path


def load_shadow_surrogate(
    path: Path | None = None,
    *,
    input_dim: int | None = None,
    num_classes: int = 2,
    hidden_dims: tuple[int, ...] | None = None,
    dropout: float | None = None,
    map_location: str = "cpu",
) -> nn.Module:
    """Load a previously trained shadow surrogate checkpoint."""
    path = Path(path) if path is not None else config.SHADOW_SURROGATE_CKPT
    if not path.is_file():
        raise FileNotFoundError(
            f"Shadow surrogate checkpoint not found: {path}. Train with train_shadow_surrogate first."
        )
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload:
        state = payload["state_dict"]
        input_dim = int(payload.get("input_dim", input_dim or resolve_input_dim()))
        num_classes = int(payload.get("num_classes", num_classes))
        hidden_dims = tuple(payload.get("hidden_dims", hidden_dims or (128, 64)))
        dropout = float(payload.get("dropout", 0.2 if dropout is None else dropout))
        model_class = str(payload.get("model_class", "ShadowSurrogateMLP"))
    else:
        state = payload
        if input_dim is None:
            input_dim = resolve_input_dim()
        hidden_dims = hidden_dims or (128, 64)
        dropout = 0.2 if dropout is None else dropout
        model_class = "TabularANN"

    if model_class == "TabularANN" and tuple(hidden_dims) == (128, 64):
        model = TabularANN(input_dim=input_dim, num_classes=num_classes)
    else:
        model = ShadowSurrogateMLP(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dims=tuple(hidden_dims),
            dropout=float(dropout),
        )
    model.load_state_dict(state)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Estimator helpers
# ---------------------------------------------------------------------------


class _SklearnLike:
    """Minimal sklearn-style wrapper so ART can wrap SoftVotingEnsemble."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.classes_ = np.array([0, 1], dtype=np.int64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> _SklearnLike:
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.inner, "predict"):
            pred = np.asarray(self.inner.predict(np.asarray(X, dtype=np.float32)))
            if pred.ndim == 2:
                return np.argmax(pred, axis=1)
            return pred.astype(np.int64)
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.inner, "predict_proba"):
            return np.asarray(self.inner.predict_proba(np.asarray(X, dtype=np.float32)), dtype=np.float64)
        if isinstance(self.inner, nn.Module):
            return _module_predict_proba(self.inner, np.asarray(X, dtype=np.float32))
        raise TypeError(f"Estimator {type(self.inner)!r} has no predict_proba.")


class QueryCountingEstimator:
    """Delegate predict calls while counting queried rows (unit tests / non-ART use).

    Do not pass this object to ART ``ZooAttack``: ART requires a real estimator
    type. Use ``instrument_query_counter`` on the ART wrapper instead.
    """

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator
        self.n_queries = 0
        self.n_predict_calls = 0

    def predict(self, x: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
        arr = np.asarray(x)
        self.n_queries += int(arr.shape[0])
        self.n_predict_calls += 1
        return self.estimator.predict(arr, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.estimator, name)


def instrument_query_counter(estimator: Any) -> Any:
    """Patch ``predict`` in-place so ART still sees the original estimator class."""
    if getattr(estimator, "_query_stats", None) is not None:
        estimator._query_stats["n_queries"] = 0
        estimator._query_stats["n_predict_calls"] = 0
        return estimator
    original = estimator.predict
    stats = {"n_queries": 0, "n_predict_calls": 0}

    def predict(x: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
        arr = np.asarray(x)
        stats["n_queries"] += int(arr.shape[0]) if arr.ndim >= 1 else 1
        stats["n_predict_calls"] += 1
        return original(x, *args, **kwargs)

    estimator._original_predict = original
    estimator._query_stats = stats
    estimator.predict = predict  # type: ignore[method-assign]
    return estimator


def query_count(estimator: Any) -> int:
    """Return rows seen by ``predict`` after ``instrument_query_counter`` or a counting wrapper."""
    if isinstance(estimator, QueryCountingEstimator):
        return int(estimator.n_queries)
    stats = getattr(estimator, "_query_stats", None)
    if isinstance(stats, dict):
        return int(stats.get("n_queries", 0))
    return 0


def load_clip_values(
    default: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Read scaled-space clip bounds from Member 1 baseline metadata when present."""
    if default is None:
        default = config.DEFAULT_CLIP_VALUES
    meta_path = config.CHECKPOINTS_DIR / "baseline_metadata.json"
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        clips = meta.get("clip_values")
        if clips is not None and len(clips) == 2:
            return float(clips[0]), float(clips[1])
    return default


def _predict_proba_scores(model: Any, X: np.ndarray, nb_classes: int = 2) -> np.ndarray:
    """Return an (N, nb_classes) float32 score/probability array for ART BlackBoxClassifier."""
    X_arr = np.asarray(X, dtype=np.float32)
    if len(X_arr) == 0:
        return np.empty((0, nb_classes), dtype=np.float32)
    if isinstance(model, nn.Module):
        return _module_predict_proba(model, X_arr).astype(np.float32)
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(X_arr), dtype=np.float32)
        if probs.ndim == 2:
            return probs
    if hasattr(model, "predict"):
        pred = np.asarray(model.predict(X_arr))
        if pred.ndim == 2:
            return pred.astype(np.float32)
        labels = pred.astype(np.int64)
        one_hot = np.zeros((len(labels), nb_classes), dtype=np.float32)
        one_hot[np.arange(len(labels)), np.clip(labels, 0, nb_classes - 1)] = 1.0
        return one_hot
    raise TypeError(f"Estimator {type(model)!r} has no predict or predict_proba.")


def as_art_classifier(
    model: Any,
    *,
    input_shape: tuple[int, ...] | None = None,
    clip_values: tuple[float, float] | None = None,
    nb_classes: int = 2,
) -> Any:
    """Wrap RF / ANN / CNN / SoftVotingEnsemble in the matching ART estimator.

    Raises TypeError for unsupported interfaces instead of skipping.
    """
    from art.estimators import BaseEstimator

    type_name = type(model).__name__
    if type_name == "QueryCountingEstimator":
        return as_art_classifier(
            model.estimator,
            input_shape=input_shape,
            clip_values=clip_values,
            nb_classes=nb_classes,
        )
    if isinstance(model, BaseEstimator):
        return model
    if clip_values is None:
        clip_values = load_clip_values()
    if input_shape is None:
        input_shape = (resolve_input_dim(),)

    if isinstance(model, nn.Module):
        return wrap_with_art(model, input_shape=input_shape, clip_values=clip_values)

    if (
        hasattr(model, "predict_proba")
        and hasattr(model, "fit")
        and type(model).__module__.split(".")[0] == "sklearn"
    ):
        return wrap_with_art(model, input_shape=input_shape, clip_values=clip_values)

    if hasattr(model, "predict_proba") or hasattr(model, "predict"):
        from art.estimators.classification import BlackBoxClassifier

        return BlackBoxClassifier(
            predict_fn=lambda x: _predict_proba_scores(model, x, nb_classes=nb_classes),
            input_shape=input_shape,
            nb_classes=nb_classes,
            clip_values=clip_values,
        )

    raise TypeError(
        "Unsupported model interface for ART wrapping: "
        f"{type_name}. Need nn.Module, sklearn classifier, or predict/predict_proba."
    )


def _module_predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    if len(X) == 0:
        return np.empty((0, int(getattr(model, "num_classes", 2))), dtype=np.float64)
    model.eval()
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(np.asarray(X[start : start + batch_size], dtype=np.float32)).to(model_device)
            logits = model(xb).detach().cpu().numpy()
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            exps = np.exp(shifted)
            chunks.append(exps / np.sum(exps, axis=1, keepdims=True))
    return np.concatenate(chunks, axis=0).astype(np.float64)


def predict_labels(estimator: Any, X: np.ndarray) -> np.ndarray:
    """Return 1D {0,1} labels from a raw, ensemble, or ART classifier."""
    from art.estimators import BaseEstimator

    X = np.asarray(X, dtype=np.float32)
    if len(X) == 0:
        return np.empty((0,), dtype=np.int64)
    if isinstance(estimator, QueryCountingEstimator):
        return predict_labels(estimator.estimator, X)
    if isinstance(estimator, _SklearnLike):
        return predict_labels(estimator.inner, X)
    if isinstance(estimator, nn.Module):
        probs = _module_predict_proba(estimator, X)
        return np.argmax(probs, axis=1)
    if hasattr(estimator, "predict_proba") and not isinstance(estimator, BaseEstimator):
        raw = np.asarray(estimator.predict_proba(X))
        if raw.ndim == 2:
            return np.argmax(raw, axis=1)
    if hasattr(estimator, "predict"):
        raw = np.asarray(estimator.predict(X))
        if raw.ndim == 2:
            return np.argmax(raw, axis=1)
        return raw.astype(np.int64)
    raise TypeError(f"Cannot obtain labels from estimator type {type(estimator)!r}.")


def true_positive_malicious_mask(estimator: Any, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """M_TP = {x | y_true = Attack AND target_prediction = Attack}."""
    y_arr = np.asarray(y)
    pred = predict_labels(estimator, X)
    return (y_arr == ATTACK_LABEL) & (pred == ATTACK_LABEL)


def invalid_sample_mask(X_adv: np.ndarray) -> np.ndarray:
    arr = np.asarray(X_adv)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D adversarial matrix, got {arr.shape}.")
    return ~np.isfinite(arr).all(axis=1)


def load_frozen_scaler(path: Path | None = None) -> Any:
    """Load Member 1's train-main-fitted StandardScaler, or raise a clear error."""
    import joblib

    path = Path(path) if path is not None else config.CHECKPOINTS_DIR / "scaler.joblib"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing frozen scaler at {path}. Member 1 must export models/checkpoints/scaler.joblib."
        )
    return joblib.load(path)


def make_domain_projector(
    scaler: Any | None = None,
    schema: dict[str, Any] | None = None,
    scaler_path: Path | None = None,
    schema_path: Path | None = None,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Bind Member 4 projection: projector(X_adv, X_orig) -> X_proj."""
    from constraints.domain_constraints import project_adversarial_examples

    schema = schema if schema is not None else load_feature_schema(schema_path or config.FEATURE_SCHEMA_PATH)
    scaler_obj = scaler if scaler is not None else load_frozen_scaler(scaler_path)

    def projector(X_adv: np.ndarray, X_orig: np.ndarray) -> np.ndarray:
        return project_adversarial_examples(X_adv, X_orig, scaler_obj, schema)

    return projector


def build_mutable_mask(schema: dict[str, Any] | None = None, freeze_derived: bool = True) -> np.ndarray:
    """1D {0,1} mask: 1 = attacker-editable. Derived rates default frozen (projector fills them)."""
    schema = schema if schema is not None else load_feature_schema()
    groups = schema_feature_groups(schema)
    mask = np.zeros(len(groups["ordered"]), dtype=np.float32)
    mask[groups["generated"]] = 1.0
    if not freeze_derived:
        mask[groups["derived"]] = 1.0
    return mask


def _project_finite_rows(
    X_adv: np.ndarray,
    X_orig: np.ndarray,
    projector: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    """Apply Member 4 projection only on finite rows so invalid rows are quarantined cleanly."""
    X_adv_arr = np.asarray(X_adv, dtype=np.float32)
    X_orig_arr = np.asarray(X_orig, dtype=np.float32)
    if X_adv_arr.shape[0] == 0:
        return X_adv_arr
    inv_pre = invalid_sample_mask(X_adv_arr)
    if not np.any(inv_pre):
        return np.asarray(projector(X_adv_arr, X_orig_arr), dtype=np.float32)
    valid = ~inv_pre
    out = X_adv_arr.copy()
    if np.any(valid):
        out[valid] = np.asarray(projector(X_adv_arr[valid], X_orig_arr[valid]), dtype=np.float32)
    return out


def _maybe_audit_realism(
    X_adv: np.ndarray,
    X_orig: np.ndarray,
    scaler: Any | None = None,
    schema: dict[str, Any] | None = None,
    *,
    enabled: bool = True,
) -> dict[str, Any] | None:
    """Run Member 4 ``audit_realism`` when schema and scaler match the matrix width."""
    if not enabled or X_adv.shape[0] == 0:
        return None
    schema_obj = schema
    if schema_obj is None and config.FEATURE_SCHEMA_PATH.is_file():
        schema_obj = load_feature_schema(config.FEATURE_SCHEMA_PATH)
    if schema_obj is None or not schema_obj.get("frozen"):
        return None
    ordered = schema_obj.get("ordered_features", [])
    if not ordered or X_adv.shape[1] != len(ordered):
        return None

    scaler_obj = scaler
    if scaler_obj is None:
        scaler_path = config.CHECKPOINTS_DIR / "scaler.joblib"
        if not scaler_path.is_file():
            return None
        scaler_obj = load_frozen_scaler(scaler_path)
    expected = getattr(scaler_obj, "n_features_in_", None)
    if expected is not None and int(expected) != X_adv.shape[1]:
        return None
    return audit_realism(X_adv, X_orig, scaler_obj, schema_obj)


# ---------------------------------------------------------------------------
# Surrogate transfer
# ---------------------------------------------------------------------------


def generate_surrogate_adversarial_examples(
    surrogate: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    target_estimator: Any | None = None,
    attack_all_malicious: bool = False,
    method: str = "pgd",
    epsilon: float = 0.10,
    projector: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    mutable_mask: np.ndarray | None = None,
    clip_values: tuple[float, float] | None = None,
    apply_constraints: bool = True,
) -> dict[str, Any]:
    """Craft adversarial flows on the surrogate.

    By default selects ``M_TP(surrogate)`` (or ``M_TP(target_estimator)`` if given).
    Set ``attack_all_malicious=True`` for pure black-box transfer evaluation so
    every downstream target model computes its own ``M_TP`` independently without
    pre-filtering by another target's predictions.
    """
    from attacks.whitebox_attacks import run_whitebox_attack

    X_arr, y_arr = _as_xy(X, y)
    if epsilon < 0:
        raise ValueError(f"epsilon must be >= 0, got {epsilon}.")

    if attack_all_malicious:
        tp_mask = y_arr == ATTACK_LABEL
    else:
        detector = target_estimator if target_estimator is not None else surrogate
        tp_mask = true_positive_malicious_mask(detector, X_arr, y_arr)
    tp_idx = np.flatnonzero(tp_mask)
    if tp_idx.size == 0:
        return {
            "X_adv": np.empty((0, X_arr.shape[1]), dtype=np.float32),
            "X_clean": np.empty((0, X_arr.shape[1]), dtype=np.float32),
            "y": np.empty((0,), dtype=np.int64),
            "tp_idx": tp_idx,
            "n_tp": 0,
            "invalid_mask": np.empty((0,), dtype=bool),
            "n_invalid": 0,
            "epsilon": float(epsilon),
            "method": method,
            "constraints_applied": bool(apply_constraints),
        }

    X_tp = X_arr[tp_idx]
    y_tp = y_arr[tp_idx]
    schema = load_feature_schema() if (apply_constraints and mutable_mask is None) else None
    mask = mutable_mask if mutable_mask is not None else (
        build_mutable_mask(schema) if apply_constraints else None
    )
    art_surrogate = as_art_classifier(
        surrogate,
        input_shape=(X_arr.shape[1],),
        clip_values=clip_values,
    )
    X_adv = run_whitebox_attack(
        art_surrogate,
        X_tp,
        y_tp,
        method=method,
        epsilon=epsilon,
        projector=None,
        mutable_mask=mask if method.strip().lower() != "deepfool" else None,
    )
    X_adv = np.asarray(X_adv, dtype=np.float32)
    if apply_constraints:
        proj = projector if projector is not None else make_domain_projector(schema=schema)
        X_adv = _project_finite_rows(X_adv, X_tp, proj)

    inv = invalid_sample_mask(X_adv)
    return {
        "X_adv": X_adv,
        "X_clean": X_tp,
        "y": y_tp,
        "tp_idx": tp_idx,
        "n_tp": int(tp_idx.size),
        "invalid_mask": inv,
        "n_invalid": int(np.sum(inv)),
        "epsilon": float(epsilon),
        "method": method,
        "constraints_applied": bool(apply_constraints),
    }


def evaluate_transfer_attack(
    surrogate: Any,
    target_estimators: dict[str, Any],
    X_clean: np.ndarray,
    y_true: np.ndarray,
    X_adv: np.ndarray,
    *,
    scaler: Any | None = None,
    schema: dict[str, Any] | None = None,
    run_realism_audit: bool = True,
) -> dict[str, Any]:
    """Compare surrogate ASR vs transfer ASR on M_TP of each named target.

    ASR uses Member 5's ``compute_tp_asr`` (true-positive malicious only).
    Empty M_TP yields ASR 0.0. Invalid (non-finite) rows are counted separately
    and excluded from ASR denominators by treating them as unsuccessful.
    """
    X_clean_arr, y_arr = _as_xy(X_clean, y_true)
    X_adv_arr = np.asarray(X_adv, dtype=np.float32)
    if X_adv_arr.shape != X_clean_arr.shape:
        raise ValueError(
            f"X_adv shape {X_adv_arr.shape} does not match X_clean {X_clean_arr.shape}."
        )
    inv = invalid_sample_mask(X_adv_arr)
    X_eval = X_adv_arr.copy()
    if np.any(inv):
        X_eval[inv] = X_clean_arr[inv]

    audit = _maybe_audit_realism(
        X_adv_arr, X_clean_arr, scaler=scaler, schema=schema, enabled=run_realism_audit
    )
    results: dict[str, Any] = {
        "n_samples": int(len(y_arr)),
        "n_invalid": int(np.sum(inv)),
        "invalid_mask": inv,
        "realism": audit,
        "realism_pass_rate": float(audit["overall_pass_rate"]) if audit is not None else None,
        "surrogate": {},
        "transfer": {},
    }
    sur_clean = predict_labels(surrogate, X_clean_arr)
    sur_adv = predict_labels(surrogate, X_eval)
    results["surrogate"] = {
        "n_tp": int(np.sum((y_arr == ATTACK_LABEL) & (sur_clean == ATTACK_LABEL))),
        "asr": compute_tp_asr(y_arr, sur_clean, sur_adv),
        "y_pred_clean": sur_clean,
        "y_pred_adv": sur_adv,
    }
    for name, est in target_estimators.items():
        y_clean = predict_labels(est, X_clean_arr)
        y_hat = predict_labels(est, X_eval)
        n_tp = int(np.sum((y_arr == ATTACK_LABEL) & (y_clean == ATTACK_LABEL)))
        results["transfer"][name] = {
            "n_tp": n_tp,
            "asr": compute_tp_asr(y_arr, y_clean, y_hat),
            "n_evaded_on_tp": int(
                np.sum((y_arr == ATTACK_LABEL) & (y_clean == ATTACK_LABEL) & (y_hat == BENIGN_LABEL))
            ),
            "y_pred_clean": y_clean,
            "y_pred_adv": y_hat,
        }
    return results


# ---------------------------------------------------------------------------
# ZOO
# ---------------------------------------------------------------------------


def run_zoo_attack(
    estimator: Any,
    X_mal_1k: np.ndarray,
    y_mal_1k: np.ndarray,
    max_iter: int = 50,
    *,
    learning_rate: float = 1e-2,
    confidence: float = 0.0,
    binary_search_steps: int = 1,
    nb_parallel: int = 1,
    projector: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    mutable_mask: np.ndarray | None = None,
    apply_constraints: bool = True,
    clip_values: tuple[float, float] | None = None,
    verbose: bool = False,
) -> np.ndarray:
    """Run query-limited ART ZooAttack on the frozen 1,000-sample malicious subset.

    Operates on ``X_test_mal_1k`` (never the full test set). Non-TP rows are
    left unchanged. Returns an array with the same shape as ``X_mal_1k``.
    Failures are re-raised; this function does not skip targets silently.
    """
    from art.attacks.evasion import ZooAttack

    X_arr, y_arr = _as_xy(X_mal_1k, y_mal_1k)
    if X_arr.shape[0] != config.TEST_MAL_SUBSET_SIZE:
        warnings.warn(
            f"ZOO expected {config.TEST_MAL_SUBSET_SIZE} rows in X_test_mal_1k, "
            f"got {X_arr.shape[0]}. Proceeding with the provided matrix only.",
            stacklevel=2,
        )
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1.")

    art_clf = as_art_classifier(
        estimator,
        input_shape=(X_arr.shape[1],),
        clip_values=clip_values,
    )
    tp_mask = true_positive_malicious_mask(estimator, X_arr, y_arr)
    X_out = X_arr.copy()
    if not np.any(tp_mask):
        return X_out

    X_tp = X_arr[tp_mask]
    y_tp = y_arr[tp_mask]
    mask = mutable_mask
    if apply_constraints and mask is None:
        mask = build_mutable_mask()

    attack = ZooAttack(
        classifier=art_clf,
        confidence=confidence,
        targeted=False,
        learning_rate=learning_rate,
        max_iter=max_iter,
        binary_search_steps=binary_search_steps,
        initial_const=1e-3,
        abort_early=True,
        use_resize=False,
        use_importance=False,
        nb_parallel=nb_parallel,
        batch_size=1,
        variable_h=1e-4,
        verbose=verbose,
    )
    try:
        if mask is not None:
            try:
                X_adv = attack.generate(x=X_tp, y=y_tp, mask=mask)
            except TypeError:
                X_adv = attack.generate(x=X_tp, y=y_tp)
        else:
            X_adv = attack.generate(x=X_tp, y=y_tp)
    except Exception as exc:  # noqa: BLE001 - surface ART/model failures explicitly
        raise RuntimeError(
            f"ZooAttack failed for estimator {type(estimator).__name__}: {exc}"
        ) from exc

    X_adv = np.asarray(X_adv, dtype=np.float32)
    if apply_constraints:
        proj = projector if projector is not None else make_domain_projector()
        X_adv = _project_finite_rows(X_adv, X_tp, proj)
    X_out[tp_mask] = X_adv
    return X_out


def evaluate_zoo_attack(
    estimator: Any,
    X_clean: np.ndarray,
    y_true: np.ndarray,
    X_adv: np.ndarray,
    *,
    n_queries: int | None = None,
    elapsed_seconds: float | None = None,
    model_name: str = "target",
    scaler: Any | None = None,
    schema: dict[str, Any] | None = None,
    run_realism_audit: bool = True,
) -> dict[str, Any]:
    """TP-only ASR plus optional query/time accounting and realism audit for a ZOO run."""
    X_clean_arr, y_arr = _as_xy(X_clean, y_true)
    X_adv_arr = np.asarray(X_adv, dtype=np.float32)
    inv = invalid_sample_mask(X_adv_arr)
    X_eval = X_adv_arr.copy()
    if np.any(inv):
        X_eval[inv] = X_clean_arr[inv]
    y_clean = predict_labels(estimator, X_clean_arr)
    y_hat = predict_labels(estimator, X_eval)
    n_tp = int(np.sum((y_arr == ATTACK_LABEL) & (y_clean == ATTACK_LABEL)))
    audit = _maybe_audit_realism(
        X_adv_arr, X_clean_arr, scaler=scaler, schema=schema, enabled=run_realism_audit
    )
    return {
        "model_name": model_name,
        "n_samples": int(len(y_arr)),
        "n_tp": n_tp,
        "n_invalid": int(np.sum(inv)),
        "asr": compute_tp_asr(y_arr, y_clean, y_hat),
        "n_queries": n_queries,
        "elapsed_seconds": elapsed_seconds,
        "realism": audit,
        "realism_pass_rate": float(audit["overall_pass_rate"]) if audit is not None else None,
        "y_pred_clean": y_clean,
        "y_pred_adv": y_hat,
    }


def run_and_evaluate_zoo(
    estimator: Any,
    X_mal_1k: np.ndarray,
    y_mal_1k: np.ndarray,
    model_name: str,
    **zoo_kwargs: Any,
) -> dict[str, Any]:
    """Timed ZOO with in-place ART predict instrumentation; returns samples plus metadata."""
    scaler = zoo_kwargs.pop("scaler", None)
    schema = zoo_kwargs.pop("schema", None)
    run_realism_audit = zoo_kwargs.pop("run_realism_audit", True)
    art_clf = as_art_classifier(
        estimator,
        input_shape=(np.asarray(X_mal_1k).shape[1],),
        clip_values=zoo_kwargs.get("clip_values"),
    )
    instrument_query_counter(art_clf)
    t0 = time.perf_counter()
    X_adv = run_zoo_attack(art_clf, X_mal_1k, y_mal_1k, **zoo_kwargs)
    elapsed = time.perf_counter() - t0
    metrics = evaluate_zoo_attack(
        estimator,
        X_mal_1k,
        y_mal_1k,
        X_adv,
        n_queries=query_count(art_clf),
        elapsed_seconds=elapsed,
        model_name=model_name,
        scaler=scaler,
        schema=schema,
        run_realism_audit=run_realism_audit,
    )
    metrics["attack_config"] = {
        "max_iter": int(zoo_kwargs.get("max_iter", 50)),
        "apply_constraints": bool(zoo_kwargs.get("apply_constraints", True)),
    }
    return {"X_adv": X_adv, "metrics": metrics}


# ---------------------------------------------------------------------------
# IDSGAN
# ---------------------------------------------------------------------------


def _malicious_only(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X_arr, y_arr = _as_xy(X, y)
    mal = X_arr[y_arr == ATTACK_LABEL]
    if mal.shape[0] == 0:
        raise ValueError("No malicious (label=1) rows available for IDSGAN.")
    return mal


def _surrogate_benign_loss(surrogate: Any, x_fake: torch.Tensor) -> torch.Tensor:
    """Push generated flows toward the benign class according to the surrogate."""
    if isinstance(surrogate, nn.Module):
        logits = surrogate(x_fake)
        target = torch.zeros(x_fake.size(0), dtype=torch.long, device=x_fake.device)
        return nn.functional.cross_entropy(logits, target)
    x_np = x_fake.detach().cpu().numpy().astype(np.float32)
    if hasattr(surrogate, "predict_proba"):
        probs = np.asarray(surrogate.predict_proba(x_np), dtype=np.float64)
        attack_p = np.clip(probs[:, ATTACK_LABEL], 1e-6, 1.0)
        loss_np = np.mean(np.log(attack_p))
        return x_fake.reshape(x_fake.size(0), -1).sum() * 0.0 + float(loss_np)
    raise TypeError(
        f"IDSGAN surrogate must be nn.Module or expose predict_proba, got {type(surrogate)!r}."
    )


def train_idsgan(
    X_train_main: np.ndarray,
    y_train_main: np.ndarray,
    surrogate: Any,
    schema: dict[str, Any],
    *,
    scaler: Any | None = None,
    projector: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    noise_dim: int = 16,
    hidden_dims: tuple[int, ...] = (128, 128),
    epochs: int = 20,
    batch_size: int = 256,
    lr_g: float = 1e-4,
    lr_c: float = 1e-4,
    n_critic: int = 5,
    lambda_gp: float = 10.0,
    lambda_ids: float = 1.0,
    perturb_scale: float = 0.10,
    seed: int = config.RANDOM_SEED,
    device: str | torch.device | None = None,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Train a WGAN-GP IDSGAN generator over mutable flow features.

    Uses **malicious rows of ``X_train_main`` only**. Validation/test arrays must
    not be passed in. ``surrogate`` is the shadow MLP (or compatible module)
    used as the local IDS stand-in. Derived/immutable columns are restored via
    Member 4's projector and fed to the generator step using straight-through
    estimation so forward losses match projected flows while gradients flow
    through the mutable residual path.
    """
    if schema is None or not schema.get("ordered_features"):
        raise ValueError("train_idsgan requires Member 4's feature schema with ordered_features.")
    if scaler is None and projector is None:
        try:
            scaler = load_frozen_scaler()
        except FileNotFoundError:
            warnings.warn(
                "IDSGAN training without Member 1 scaler.joblib; only immutable columns "
                "are restored unless a projector is provided.",
                stacklevel=2,
            )
    X_mal = _malicious_only(X_train_main, y_train_main)
    groups = schema_feature_groups(schema)
    n_features = len(groups["ordered"])
    if X_mal.shape[1] != n_features:
        raise ValueError(f"X_train_main width {X_mal.shape[1]} != schema {n_features}.")
    if groups["generated"].size == 0:
        raise ValueError("Schema defines no mutable integer/continuous features to generate.")

    _set_reproducibility(seed)
    torch_device = _select_device(device)
    n_imm = int(groups["immutable"].size)
    n_gen = int(groups["generated"].size)
    generator = IDSGANGenerator(noise_dim, n_imm, n_gen, hidden_dims=hidden_dims).to(torch_device)
    critic = IDSGANCritic(n_features, hidden_dims=hidden_dims).to(torch_device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=lr_g, betas=(0.0, 0.9))
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr_c, betas=(0.0, 0.9))

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_mal)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        drop_last=True if len(X_mal) >= batch_size else False,
        num_workers=0,
    )
    surr_orig_device: torch.device | None = None
    surr_orig_training: bool | None = None
    surr_orig_req_grad: list[bool] | None = None
    if isinstance(surrogate, nn.Module):
        try:
            surr_orig_device = next(surrogate.parameters()).device
        except StopIteration:
            surr_orig_device = torch.device("cpu")
        surr_orig_training = surrogate.training
        surr_orig_req_grad = [p.requires_grad for p in surrogate.parameters()]
        surrogate = surrogate.to(torch_device)
        surrogate.eval()
        for param in surrogate.parameters():
            param.requires_grad_(False)

    history: list[dict[str, float]] = []
    step = 0
    try:
        for epoch in range(epochs):
            epoch_c = 0.0
            epoch_g = 0.0
            n_c = 0
            n_g = 0
            for (real,) in loader:
                real = real.to(torch_device)
                bsz = real.size(0)
                noise = torch.randn(bsz, noise_dim, device=torch_device)
                if n_imm:
                    imm = real[:, torch.as_tensor(groups["immutable"], device=torch_device, dtype=torch.long)]
                else:
                    imm = real[:, :0]
                delta = generator(noise, imm)
                fake_raw = assemble_generated_flows(real, delta, groups["generated"], perturb_scale)
                fake_np = project_numpy_batch(
                    fake_raw.detach().cpu().numpy(),
                    real.detach().cpu().numpy(),
                    scaler,
                    schema,
                    projector,
                )
                fake = torch.from_numpy(fake_np).to(torch_device)

                opt_c.zero_grad()
                loss_c = critic(fake.detach()).mean() - critic(real).mean()
                gp = gradient_penalty(critic, real, fake.detach(), torch_device)
                loss_c = loss_c + lambda_gp * gp
                loss_c.backward()
                opt_c.step()
                epoch_c += float(loss_c.item())
                n_c += 1
                step += 1

                if step % n_critic == 0:
                    noise = torch.randn(bsz, noise_dim, device=torch_device)
                    delta = generator(noise, imm)
                    fake_raw = assemble_generated_flows(real, delta, groups["generated"], perturb_scale)
                    fake_np = project_numpy_batch(
                        fake_raw.detach().cpu().numpy(),
                        real.detach().cpu().numpy(),
                        scaler,
                        schema,
                        projector,
                    )
                    fake = torch.from_numpy(fake_np).to(device=torch_device)
                    # Straight-through estimation: forward pass evaluates exact
                    # projected flows `fake`, while gradients flow back through
                    # the differentiable residual `fake_diff` (immutables frozen).
                    fake_diff = fake_raw.clone()
                    if n_imm:
                        imm_idx = torch.as_tensor(groups["immutable"], device=torch_device, dtype=torch.long)
                        fake_diff[:, imm_idx] = real[:, imm_idx]
                    fake_st = fake_diff + (fake - fake_diff).detach()
                    opt_g.zero_grad()
                    ids_loss = _surrogate_benign_loss(surrogate, fake_st)
                    loss_g = -critic(fake_st).mean() + lambda_ids * ids_loss
                    loss_g.backward()
                    opt_g.step()
                    epoch_g += float(loss_g.item())
                    n_g += 1

            history.append(
                {
                    "epoch": epoch + 1,
                    "critic_loss": epoch_c / max(n_c, 1),
                    "generator_loss": epoch_g / max(n_g, 1),
                }
            )
    finally:
        if isinstance(surrogate, nn.Module) and surr_orig_device is not None:
            surrogate.to(surr_orig_device)
            if surr_orig_req_grad is not None:
                for param, req in zip(surrogate.parameters(), surr_orig_req_grad):
                    param.requires_grad_(req)
            if surr_orig_training is not None:
                surrogate.train(surr_orig_training)

    bundle = {
        "generator": generator.cpu(),
        "critic": critic.cpu(),
        "noise_dim": noise_dim,
        "hidden_dims": list(hidden_dims),
        "perturb_scale": perturb_scale,
        "n_features": n_features,
        "n_immutable": n_imm,
        "n_generated": n_gen,
        "history": history,
        "status": "trained",
        "seed": seed,
    }
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else config.IDSGAN_CKPT
    save_idsgan_checkpoint(bundle, ckpt)
    bundle["checkpoint_path"] = str(ckpt)
    return bundle


def save_idsgan_checkpoint(bundle: dict[str, Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generator: nn.Module = bundle["generator"]
    critic: nn.Module = bundle["critic"]
    payload = {
        k: v
        for k, v in bundle.items()
        if k not in {"generator", "critic"}
    }
    payload["generator_state"] = {k: t.detach().cpu() for k, t in generator.state_dict().items()}
    payload["critic_state"] = {k: t.detach().cpu() for k, t in critic.state_dict().items()}
    payload["model_class_g"] = type(generator).__name__
    payload["model_class_c"] = type(critic).__name__
    torch.save(payload, path)
    json_path = path.with_suffix(".json")
    json_safe = {k: v for k, v in payload.items() if k not in {"generator_state", "critic_state"}}
    json_path.write_text(json.dumps(json_safe, indent=2, default=str), encoding="utf-8")
    return path


def load_idsgan(
    path: Path | None = None,
    schema: dict[str, Any] | None = None,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Load IDSGAN generator/critic weights and rebuild modules from metadata."""
    path = Path(path) if path is not None else config.IDSGAN_CKPT
    if not path.is_file():
        raise FileNotFoundError(f"IDSGAN checkpoint not found: {path}.")
    payload = torch.load(path, map_location=map_location, weights_only=False)
    schema = schema if schema is not None else load_feature_schema()
    groups = schema_feature_groups(schema)
    noise_dim = int(payload.get("noise_dim", 16))
    hidden_dims = tuple(payload.get("hidden_dims", (128, 128)))
    generator = IDSGANGenerator(
        noise_dim,
        int(groups["immutable"].size),
        int(groups["generated"].size),
        hidden_dims=hidden_dims,
    )
    critic = IDSGANCritic(len(groups["ordered"]), hidden_dims=hidden_dims)
    generator.load_state_dict(payload["generator_state"])
    critic.load_state_dict(payload["critic_state"])
    generator.eval()
    critic.eval()
    return {
        "generator": generator,
        "critic": critic,
        "noise_dim": noise_dim,
        "hidden_dims": list(hidden_dims),
        "perturb_scale": float(payload.get("perturb_scale", 0.10)),
        "status": payload.get("status", "loaded"),
        "history": payload.get("history", []),
        "checkpoint_path": str(path),
        "fail_reason": payload.get("fail_reason"),
    }


def generate_idsgan_samples(
    generator: nn.Module,
    X_mal: np.ndarray,
    schema: dict[str, Any],
    *,
    scaler: Any | None = None,
    projector: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    noise_dim: int = 16,
    perturb_scale: float = 0.10,
    seed: int = config.RANDOM_SEED,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Generate constrained adversarial malicious flows from source attacks."""
    X_arr = np.asarray(X_mal, dtype=np.float32)
    groups = schema_feature_groups(schema)
    if X_arr.ndim != 2 or X_arr.shape[1] != len(groups["ordered"]):
        raise ValueError("X_mal does not match the frozen schema width.")
    torch_device = _select_device(device)
    generator = generator.to(torch_device)
    generator.eval()
    _set_reproducibility(seed)
    with torch.no_grad():
        real = torch.from_numpy(X_arr).to(torch_device)
        noise = torch.randn(len(X_arr), noise_dim, device=torch_device)
        if groups["immutable"].size:
            imm_idx = torch.as_tensor(groups["immutable"], device=torch_device, dtype=torch.long)
            imm = real[:, imm_idx]
        else:
            imm = real[:, :0]
        delta = generator(noise, imm)
        fake_raw = assemble_generated_flows(real, delta, groups["generated"], perturb_scale)
    fake_np = fake_raw.detach().cpu().numpy().astype(np.float32)
    return project_numpy_batch(fake_np, X_arr, scaler, schema, projector)


def evaluate_idsgan(
    generator: nn.Module,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    schema: dict[str, Any] | None = None,
    scaler: Any | None = None,
    projector: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    target_estimators: dict[str, Any] | None = None,
    noise_dim: int = 16,
    perturb_scale: float = 0.10,
    seed: int = config.RANDOM_SEED,
    realism_threshold: float = config.IDSGAN_REALISM_FAIL_THRESHOLD,
    min_unique_ratio: float = config.IDSGAN_MIN_UNIQUE_RATIO,
    min_std_ratio: float = config.IDSGAN_MIN_STD_RATIO,
    checkpoint_path: Path | None = None,
    critic: nn.Module | None = None,
    abort_on_fail: bool = True,
) -> dict[str, Any]:
    """Validate IDSGAN on ``X_val`` only (never used for training).

    Day-3 fail-safe: if mode collapse is detected **or** overall realism pass
    rate is below 50%, status becomes ``FAILED/ABORTED``, further generation
    should stop, and Surrogate Transfer + constrained ZOO are recommended.
    """
    schema = schema if schema is not None else load_feature_schema()
    scaler_obj = scaler if scaler is not None else load_frozen_scaler()
    X_val_arr, y_val_arr = _as_xy(X_val, y_val)
    X_mal = X_val_arr[y_val_arr == ATTACK_LABEL]
    y_mal = y_val_arr[y_val_arr == ATTACK_LABEL]
    groups = schema_feature_groups(schema)

    X_gen = generate_idsgan_samples(
        generator,
        X_mal,
        schema,
        scaler=scaler_obj,
        projector=projector,
        noise_dim=noise_dim,
        perturb_scale=perturb_scale,
        seed=seed,
    )
    audit = audit_realism(X_gen, X_mal, scaler_obj, schema)
    collapsed, collapse_stats = detect_mode_collapse(
        X_mal,
        X_gen,
        groups["generated"],
        min_unique_ratio=min_unique_ratio,
        min_std_ratio=min_std_ratio,
        perturb_scale=perturb_scale,
    )
    realism_rate = float(audit.get("overall_pass_rate", 0.0))
    immutable_pass = float(audit.get("immutability", {}).get("pass_rate", 0.0))
    reasons: list[str] = []
    if collapsed:
        reasons.append(
            f"mode collapse (unique_ratio={collapse_stats['unique_ratio']:.4f}, "
            f"std_ratio={collapse_stats['std_ratio']:.4f})"
        )
    if realism_rate < realism_threshold:
        reasons.append(f"realism pass rate {realism_rate:.4f} < {realism_threshold:.2f}")

    failed = bool(reasons)
    status = "FAILED/ABORTED" if failed else "passed"
    transfer: dict[str, Any] = {}
    if target_estimators:
        for name, est in target_estimators.items():
            y_clean = predict_labels(est, X_mal)
            y_hat = predict_labels(est, X_gen)
            transfer[name] = {
                "n_tp": int(np.sum((y_mal == ATTACK_LABEL) & (y_clean == ATTACK_LABEL))),
                "asr": compute_tp_asr(y_mal, y_clean, y_hat),
            }

    report = {
        "status": status,
        "failed": failed,
        "fail_reason": "; ".join(reasons) if reasons else None,
        "recommendation": (
            "Continue with Surrogate Transfer and constrained ZOO; freeze IDSGAN."
            if failed
            else "IDSGAN passed Day-3 go/no-go; generation may continue."
        ),
        "n_val_malicious": int(len(X_mal)),
        "realism": audit,
        "realism_pass_rate": realism_rate,
        "immutability_pass_rate": immutable_pass,
        "constraint_violations": {
            "bounds": audit.get("bounds"),
            "integer_consistency": audit.get("integer_consistency"),
            "derived_rate_consistency": audit.get("derived_rate_consistency"),
            "non_negativity": audit.get("non_negativity"),
        },
        "mode_collapse": collapse_stats,
        "mode_collapse_detected": collapsed,
        "evasion": transfer,
        "X_gen": X_gen if not (failed and abort_on_fail) else None,
        "X_src": X_mal,
    }
    if checkpoint_path is not None and critic is not None:
        ckpt_file = Path(checkpoint_path)
        preserved: dict[str, Any] = {}
        if ckpt_file.is_file():
            existing = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            if isinstance(existing, dict):
                preserved = {
                    k: v
                    for k, v in existing.items()
                    if k not in {"generator_state", "critic_state", "model_class_g", "model_class_c"}
                }
        preserved.update(
            {
                "generator": generator,
                "critic": critic,
                "noise_dim": noise_dim,
                "hidden_dims": list(getattr(generator, "hidden_dims", (128, 128))),
                "perturb_scale": perturb_scale,
                "status": status,
                "fail_reason": report["fail_reason"],
                "evaluation": {
                    k: report[k]
                    for k in (
                        "realism_pass_rate",
                        "immutability_pass_rate",
                        "mode_collapse",
                        "evasion",
                        "recommendation",
                    )
                },
            }
        )
        save_idsgan_checkpoint(preserved, ckpt_file)
    return report


# ---------------------------------------------------------------------------
# Export (Member 5 offline augmentation)
# ---------------------------------------------------------------------------


def _repo_rel_path(path_str: str | None) -> str | None:
    if path_str is None:
        return None
    p = Path(path_str).resolve()
    try:
        return p.relative_to(config.PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path_str)


def export_adversarial_set(
    X_adv: np.ndarray,
    *,
    name: str,
    out_dir: Path | None = None,
    metadata: dict[str, Any] | None = None,
    y: np.ndarray | None = None,
    y_pred_clean: np.ndarray | None = None,
    y_pred_adv: np.ndarray | None = None,
    X_orig: np.ndarray | None = None,
) -> dict[str, str]:
    """Write ``{name}.npy`` plus ``{name}.meta.json`` under ``attacks/generated_adv/``.

    Optional ``y`` is stored as ``{name}_y.npy`` (Member 5 ``train_augmented_rf``).
    Optional prediction vectors are stored as ``{name}_y_pred_clean.npy`` /
    ``{name}_y_pred_adv.npy``.
    """
    out_dir = Path(out_dir) if out_dir is not None else config.GENERATED_ADV_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(X_adv, dtype=np.float32)
    meta = dict(metadata or {})

    if y is None and "y" in meta and meta["y"] is not None:
        y = np.asarray(meta.pop("y"))
    if y_pred_clean is None and "y_pred_clean" in meta and meta["y_pred_clean"] is not None:
        y_pred_clean = np.asarray(meta.pop("y_pred_clean"))
    if y_pred_adv is None and "y_pred_adv" in meta and meta["y_pred_adv"] is not None:
        y_pred_adv = np.asarray(meta.pop("y_pred_adv"))
    if X_orig is None and "X_orig" in meta and meta["X_orig"] is not None:
        X_orig = np.asarray(meta.pop("X_orig"))

    npy_path = out_dir / f"{name}.npy"
    meta_path = out_dir / f"{name}.meta.json"
    np.save(npy_path, arr)
    paths = {"npy": str(npy_path), "meta": str(meta_path)}
    if y is not None:
        y_path = out_dir / f"{name}_y.npy"
        np.save(y_path, np.asarray(y, dtype=np.int64))
        paths["y"] = str(y_path)
    if y_pred_clean is not None:
        p_clean = out_dir / f"{name}_y_pred_clean.npy"
        np.save(p_clean, np.asarray(y_pred_clean, dtype=np.int64))
        paths["y_pred_clean"] = str(p_clean)
    if y_pred_adv is not None:
        p_adv = out_dir / f"{name}_y_pred_adv.npy"
        np.save(p_adv, np.asarray(y_pred_adv, dtype=np.int64))
        paths["y_pred_adv"] = str(p_adv)
    if X_orig is not None:
        orig_path = out_dir / f"{name}_orig.npy"
        np.save(orig_path, np.asarray(X_orig, dtype=np.float32))
        paths["orig"] = str(orig_path)

    realism_obj = meta.get("realism")
    realism_rate = meta.pop("realism_pass_rate", None)
    if realism_rate is None and isinstance(realism_obj, dict) and "overall_pass_rate" in realism_obj:
        realism_rate = float(realism_obj["overall_pass_rate"])
    constraint_val = meta.pop("feature_constraint_validation", None)
    if constraint_val is None and isinstance(realism_obj, dict):
        constraint_val = {
            k: realism_obj.get(k)
            for k in (
                "overall_pass_rate",
                "all_finite",
                "immutability",
                "bounds",
                "integer_consistency",
                "derived_rate_consistency",
                "non_negativity",
            )
            if k in realism_obj
        }

    payload = {
        "attack_name": meta.pop("attack_name", name),
        "target_model": meta.pop("target_model", None),
        "n_samples": int(arr.shape[0]),
        "n_features": int(arr.shape[1]) if arr.ndim == 2 else None,
        "asr": meta.pop("asr", None),
        "realism_pass_rate": realism_rate,
        "random_seed": meta.pop("random_seed", config.RANDOM_SEED),
        "attack_config": meta.pop("attack_config", {}),
        "feature_constraint_validation": constraint_val,
        "y_path": _repo_rel_path(paths.get("y")),
        "y_pred_clean_path": _repo_rel_path(paths.get("y_pred_clean")),
        "y_pred_adv_path": _repo_rel_path(paths.get("y_pred_adv")),
        "orig_path": _repo_rel_path(paths.get("orig")),
        **meta,
    }
    meta_path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    return paths


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        if obj.size > 64:
            return {"shape": list(obj.shape), "dtype": str(obj.dtype)}
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def export_member3_suite(
    *,
    surrogate_adv: np.ndarray | None = None,
    surrogate_meta: dict[str, Any] | None = None,
    surrogate_y: np.ndarray | None = None,
    surrogate_orig: np.ndarray | None = None,
    zoo_by_model: dict[str, np.ndarray] | None = None,
    zoo_meta_by_model: dict[str, dict[str, Any]] | None = None,
    zoo_y_by_model: dict[str, np.ndarray] | None = None,
    zoo_orig_by_model: dict[str, np.ndarray] | None = None,
    idsgan_adv: np.ndarray | None = None,
    idsgan_meta: dict[str, Any] | None = None,
    idsgan_y: np.ndarray | None = None,
    idsgan_orig: np.ndarray | None = None,
    out_dir: Path | None = None,
) -> dict[str, dict[str, str]]:
    """Export all Member 3 adversarial matrices expected by Member 5."""
    written: dict[str, dict[str, str]] = {}
    if surrogate_adv is not None:
        s_meta = dict(surrogate_meta or {})
        y_surr = surrogate_y if surrogate_y is not None else s_meta.pop("y", None)
        if y_surr is None:
            y_surr = np.ones(len(surrogate_adv), dtype=np.int64)
        x_orig_surr = surrogate_orig if surrogate_orig is not None else s_meta.pop("X_orig", None)
        written["surrogate"] = export_adversarial_set(
            surrogate_adv,
            name="surrogate_transfer",
            out_dir=out_dir,
            y=y_surr,
            X_orig=x_orig_surr,
            metadata={"attack_name": "surrogate_transfer", "target_model": "transfer", **s_meta},
        )
    for model_key, arr in (zoo_by_model or {}).items():
        slug = model_key.lower().replace(" ", "_")
        z_meta = dict((zoo_meta_by_model or {}).get(model_key, {}))
        z_y = (zoo_y_by_model or {}).get(model_key)
        if z_y is None:
            z_y = z_meta.pop("y", None)
        if z_y is None:
            z_y = np.ones(len(arr), dtype=np.int64)
        z_orig = (zoo_orig_by_model or {}).get(model_key)
        if z_orig is None:
            z_orig = z_meta.pop("X_orig", None)
        written[f"zoo_{slug}"] = export_adversarial_set(
            arr,
            name=f"zoo_{slug}",
            out_dir=out_dir,
            y=z_y,
            X_orig=z_orig,
            metadata={
                "attack_name": "zoo",
                "target_model": model_key,
                **z_meta,
            },
        )
    if idsgan_adv is not None:
        g_meta = dict(idsgan_meta or {})
        g_y = idsgan_y if idsgan_y is not None else g_meta.pop("y", None)
        if g_y is None:
            g_y = np.ones(len(idsgan_adv), dtype=np.int64)
        g_orig = idsgan_orig if idsgan_orig is not None else g_meta.pop("X_orig", None)
        written["idsgan"] = export_adversarial_set(
            idsgan_adv,
            name="idsgan",
            out_dir=out_dir,
            y=g_y,
            X_orig=g_orig,
            metadata={"attack_name": "idsgan", "target_model": "surrogate+transfer", **g_meta},
        )
    return written


# ---------------------------------------------------------------------------
# Frozen-split loaders (for later execution / Colab; unused at import)
# ---------------------------------------------------------------------------


def load_split_xy(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load ``X_{name}.npy`` / ``y_{name}.npy`` from Member 1 frozen splits."""
    x_path = config.FROZEN_SPLITS_DIR / f"X_{name}.npy"
    y_path = config.FROZEN_SPLITS_DIR / f"y_{name}.npy"
    if not x_path.is_file() or not y_path.is_file():
        raise FileNotFoundError(
            f"Missing frozen split '{name}'. Expected {x_path} and {y_path}."
        )
    return (
        np.load(x_path).astype(np.float32),
        np.load(y_path).astype(np.int64),
    )


def load_test_mal_1k() -> tuple[np.ndarray, np.ndarray]:
    x_path = config.FROZEN_SPLITS_DIR / "X_test_mal_1k.npy"
    y_path = config.FROZEN_SPLITS_DIR / "y_test_mal_1k.npy"
    if not x_path.is_file() or not y_path.is_file():
        raise FileNotFoundError(
            "Missing X_test_mal_1k / y_test_mal_1k. ZOO must use this frozen 1k subset."
        )
    X = np.load(x_path).astype(np.float32)
    y = np.load(y_path).astype(np.int64)
    if X.shape[0] != config.TEST_MAL_SUBSET_SIZE:
        warnings.warn(
            f"Frozen mal-1k has {X.shape[0]} rows, config expects {config.TEST_MAL_SUBSET_SIZE}.",
            stacklevel=2,
        )
    return X, y


def _cli(argv: list[str] | None = None) -> int:
    """CLI for later execution. Importing this module does not invoke it."""
    import argparse

    parser = argparse.ArgumentParser(description="Member 3 black-box attacks (run later).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_surr = sub.add_parser("train-surrogate", help="Train shadow surrogate on X_train_shadow.")
    p_surr.add_argument("--epochs", type=int, default=12)
    p_surr.add_argument("--batch-size", type=int, default=512)
    p_surr.add_argument("--checkpoint", type=Path, default=config.SHADOW_SURROGATE_CKPT)

    p_tr = sub.add_parser("transfer", help="Surrogate PGD transfer on X_test.")
    p_tr.add_argument("--epsilon", type=float, default=0.10)
    p_tr.add_argument("--all-epsilons", action="store_true", help="Evaluate all config.EPSILONS.")
    p_tr.add_argument("--method", type=str, default="pgd")

    p_zoo = sub.add_parser("zoo", help="Query-limited ZOO on X_test_mal_1k.")
    p_zoo.add_argument("--max-iter", type=int, default=50)
    p_zoo.add_argument("--model", type=str, default="ann", choices=["rf", "ann", "cnn", "ensemble"])

    p_gan = sub.add_parser("train-idsgan", help="Train IDSGAN on malicious X_train_main.")
    p_gan.add_argument("--epochs", type=int, default=20)
    p_gan.add_argument("--checkpoint", type=Path, default=config.IDSGAN_CKPT)

    p_ev = sub.add_parser("eval-idsgan", help="Day-3 IDSGAN go/no-go on X_val.")
    p_ev.add_argument("--checkpoint", type=Path, default=config.IDSGAN_CKPT)

    args = parser.parse_args(argv)
    schema = load_feature_schema()
    if args.cmd == "train-surrogate":
        X_s, y_s = load_split_xy("train_shadow")
        train_shadow_surrogate(
            X_s, y_s, None, None, epochs=args.epochs, batch_size=args.batch_size, checkpoint_path=args.checkpoint
        )
        return 0
    if args.cmd == "transfer":
        from models.wrappers import SoftVotingEnsemble, load_baseline_models

        surr = load_shadow_surrogate()
        scaler = load_frozen_scaler()
        X_te, y_te = load_split_xy("test")
        models = load_baseline_models()
        targets = {
            **models,
            "ensemble": SoftVotingEnsemble(
                [("rf", models["rf"]), ("ann", models["ann"]), ("cnn", models["cnn"])]
            ),
        }
        eps_list = list(config.EPSILONS) if args.all_epsilons else [args.epsilon]
        all_out: dict[str, Any] = {}
        for eps in eps_list:
            bundle = generate_surrogate_adversarial_examples(
                surr,
                X_te,
                y_te,
                attack_all_malicious=True,
                method=args.method,
                epsilon=eps,
            )
            metrics = evaluate_transfer_attack(
                surr,
                targets,
                bundle["X_clean"],
                bundle["y"],
                bundle["X_adv"],
                scaler=scaler,
                schema=schema,
            )
            export_name = f"surrogate_transfer_eps{eps:.2f}" if args.all_epsilons else "surrogate_transfer"
            export_adversarial_set(
                bundle["X_adv"],
                name=export_name,
                y=bundle["y"],
                y_pred_clean=metrics["surrogate"].get("y_pred_clean"),
                y_pred_adv=metrics["surrogate"].get("y_pred_adv"),
                X_orig=bundle["X_clean"],
                metadata={
                    "attack_name": export_name,
                    "target_model": "transfer",
                    "asr": {k: v["asr"] for k, v in metrics["transfer"].items()},
                    "surrogate_asr": metrics["surrogate"]["asr"],
                    "n_invalid": metrics["n_invalid"],
                    "attack_config": {"method": args.method, "epsilon": eps},
                    "realism": metrics.get("realism"),
                    "realism_pass_rate": metrics.get("realism_pass_rate"),
                },
            )
            all_out[str(eps)] = {k: v for k, v in metrics.items() if k != "invalid_mask"}
        payload = all_out[str(eps_list[0])] if not args.all_epsilons else all_out
        print(json.dumps(payload, default=_json_default, indent=2))
        return 0
    if args.cmd == "zoo":
        from models.wrappers import SoftVotingEnsemble, load_baseline_models

        models = load_baseline_models()
        scaler = load_frozen_scaler()
        if args.model == "ensemble":
            est = SoftVotingEnsemble(
                [("rf", models["rf"]), ("ann", models["ann"]), ("cnn", models["cnn"])]
            )
        else:
            est = models[args.model]
        X_m, y_m = load_test_mal_1k()
        art_est = instrument_query_counter(as_art_classifier(est, input_shape=(X_m.shape[1],)))
        t0 = time.perf_counter()
        X_adv = run_zoo_attack(art_est, X_m, y_m, max_iter=args.max_iter)
        metrics = evaluate_zoo_attack(
            est,
            X_m,
            y_m,
            X_adv,
            n_queries=query_count(art_est),
            elapsed_seconds=time.perf_counter() - t0,
            model_name=args.model,
            scaler=scaler,
            schema=schema,
        )
        export_adversarial_set(
            X_adv,
            name=f"zoo_{args.model}",
            y=y_m,
            y_pred_clean=metrics.get("y_pred_clean"),
            y_pred_adv=metrics.get("y_pred_adv"),
            X_orig=X_m,
            metadata={
                "attack_name": "zoo",
                "target_model": args.model,
                "asr": metrics["asr"],
                "attack_config": {"max_iter": args.max_iter},
                "n_queries": metrics["n_queries"],
                "elapsed_seconds": metrics["elapsed_seconds"],
                "n_tp": metrics["n_tp"],
                "n_invalid": metrics["n_invalid"],
                "realism": metrics.get("realism"),
                "realism_pass_rate": metrics.get("realism_pass_rate"),
            },
        )
        print(json.dumps(metrics, default=_json_default, indent=2))
        return 0
    if args.cmd == "train-idsgan":
        X_tr, y_tr = load_split_xy("train_main")
        surr = load_shadow_surrogate()
        train_idsgan(
            X_tr,
            y_tr,
            surr,
            schema,
            scaler=load_frozen_scaler(),
            checkpoint_path=args.checkpoint,
        )
        return 0
    if args.cmd == "eval-idsgan":
        bundle = load_idsgan(args.checkpoint, schema=schema)
        X_v, y_v = load_split_xy("val")
        target_estimators: dict[str, Any] | None = None
        if (config.CHECKPOINTS_DIR / "rf_baseline.joblib").is_file():
            from models.wrappers import SoftVotingEnsemble, load_baseline_models

            models = load_baseline_models()
            target_estimators = {
                **models,
                "ensemble": SoftVotingEnsemble(
                    [("rf", models["rf"]), ("ann", models["ann"]), ("cnn", models["cnn"])]
                ),
            }
        report = evaluate_idsgan(
            bundle["generator"],
            X_v,
            y_v,
            schema=schema,
            target_estimators=target_estimators,
            noise_dim=bundle["noise_dim"],
            perturb_scale=bundle["perturb_scale"],
            critic=bundle["critic"],
            checkpoint_path=args.checkpoint,
        )
        printable = {k: v for k, v in report.items() if k not in {"X_gen", "X_src", "realism"}}
        printable["realism_pass_rate"] = report["realism_pass_rate"]
        print(json.dumps(printable, default=_json_default, indent=2))
        if report["failed"]:
            return 2
        export_adversarial_set(
            report["X_gen"],
            name="idsgan",
            y=np.ones(len(report["X_gen"]), dtype=np.int64),
            X_orig=report["X_src"],
            metadata={
                "attack_name": "idsgan",
                "target_model": "surrogate+transfer",
                "status": report["status"],
                "realism_pass_rate": report["realism_pass_rate"],
                "immutability_pass_rate": report["immutability_pass_rate"],
                "feature_constraint_validation": report["constraint_violations"],
                "mode_collapse_detected": report["mode_collapse_detected"],
                "asr": report["evasion"],
            },
        )
        return 0
    raise ValueError(f"Unknown command {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(_cli())
