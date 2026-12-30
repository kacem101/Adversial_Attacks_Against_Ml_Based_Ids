"""IDSGAN Wasserstein GAN with gradient penalty (Member 3).

The generator edits attacker-controllable (mutable integer + mutable continuous)
features only. Immutable columns are copied from the source malicious flow.
Derived-rate features are restored by Member 4's semantic projector when a
scaler and schema are supplied.

This module defines architectures and helpers. Training is invoked from
``attacks.blackbox_attacks.train_idsgan`` and is not executed at import time.
"""

from __future__ import annotations

from typing import Any
import warnings

import numpy as np
import torch
import torch.nn as nn

from constraints.domain_constraints import get_category_indices, load_feature_schema


def schema_feature_groups(schema: dict[str, Any]) -> dict[str, np.ndarray]:
    """Return integer index arrays for immutable / generated-mutable / derived columns."""
    ordered = list(schema["ordered_features"])
    cats = get_category_indices(ordered, schema)
    generated = sorted(set(cats["mutable_integer"] + cats["mutable_continuous"]))
    derived = list(cats["derived_rate"])
    immutable = list(cats["immutable"])
    return {
        "ordered": ordered,
        "immutable": np.asarray(immutable, dtype=np.int64),
        "generated": np.asarray(generated, dtype=np.int64),
        "derived": np.asarray(derived, dtype=np.int64),
        "mutable_integer": np.asarray(cats["mutable_integer"], dtype=np.int64),
        "mutable_continuous": np.asarray(cats["mutable_continuous"], dtype=np.int64),
    }


class IDSGANGenerator(nn.Module):
    """MLP generator: noise + immutable features -> mutable (non-derived) features."""

    def __init__(
        self,
        noise_dim: int,
        n_immutable: int,
        n_generated: int,
        hidden_dims: tuple[int, ...] = (128, 128),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if noise_dim < 1 or n_generated < 1:
            raise ValueError("noise_dim and n_generated must be positive.")
        self.noise_dim = int(noise_dim)
        self.n_immutable = int(n_immutable)
        self.n_generated = int(n_generated)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        layers: list[nn.Module] = []
        in_dim = self.noise_dim + self.n_immutable
        for hidden in hidden_dims:
            layers.extend([nn.Linear(in_dim, hidden), nn.LeakyReLU(0.2, inplace=True)])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden
        layers.append(nn.Linear(in_dim, self.n_generated))
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, noise: torch.Tensor, immutable: torch.Tensor) -> torch.Tensor:
        if self.n_immutable == 0:
            return self.net(noise)
        return self.net(torch.cat([noise, immutable], dim=1))


class IDSGANCritic(nn.Module):
    """MLP critic scoring full scaled flow vectors (WGAN-GP)."""

    def __init__(
        self,
        n_features: int,
        hidden_dims: tuple[int, ...] = (128, 128),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_features < 1:
            raise ValueError("n_features must be positive.")
        self.n_features = int(n_features)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        layers: list[nn.Module] = []
        in_dim = int(n_features)
        for hidden in hidden_dims:
            layers.extend([nn.Linear(in_dim, hidden), nn.LeakyReLU(0.2, inplace=True)])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def gradient_penalty(
    critic: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """WGAN-GP penalty on interpolated real/fake samples."""
    batch = real.size(0)
    epsilon = torch.rand(batch, 1, device=device, dtype=real.dtype)
    interpolated = epsilon * real + (1.0 - epsilon) * fake
    interpolated.requires_grad_(True)
    scores = critic(interpolated)
    grads = torch.autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grads = grads.reshape(batch, -1)
    return ((grads.norm(2, dim=1) - 1.0) ** 2).mean()


def assemble_generated_flows(
    x_orig: torch.Tensor,
    mutable_delta: torch.Tensor,
    generated_idx: np.ndarray,
    perturb_scale: float,
) -> torch.Tensor:
    """Copy originals and replace generated-mutable columns with residual updates.

    ``mutable_delta`` is tanh-bounded in (-1, 1) and scaled by ``perturb_scale``
    in the same (already standardized) feature space as ``x_orig``.
    """
    x_out = x_orig.clone()
    idx = torch.as_tensor(generated_idx, device=x_orig.device, dtype=torch.long)
    x_out[:, idx] = x_orig[:, idx] + perturb_scale * mutable_delta
    return x_out


def project_numpy_batch(
    x_adv: np.ndarray,
    x_orig: np.ndarray,
    scaler: Any | None,
    schema: dict[str, Any] | None,
    projector: Any | None,
) -> np.ndarray:
    """Apply Member 4 projection when scaler+schema or an explicit projector exist."""
    x_adv = np.asarray(x_adv, dtype=np.float32)
    x_orig = np.asarray(x_orig, dtype=np.float32)
    if x_adv.shape[0] == 0:
        return x_adv.copy()
    finite_mask = np.isfinite(x_adv).all(axis=1) & np.isfinite(x_orig).all(axis=1)
    if not np.any(finite_mask):
        return x_adv.copy()
    if projector is not None:
        if np.all(finite_mask):
            return np.asarray(projector(x_adv, x_orig), dtype=np.float32)
        out = x_adv.copy()
        out[finite_mask] = np.asarray(projector(x_adv[finite_mask], x_orig[finite_mask]), dtype=np.float32)
        return out
    if scaler is None or schema is None:
        warnings.warn(
            "project_numpy_batch called without scaler/schema or projector; "
            "only immutable columns are restored.",
            stacklevel=2,
        )
        groups = schema_feature_groups(schema or load_feature_schema())
        if groups["immutable"].size:
            x_adv = x_adv.copy()
            x_adv[:, groups["immutable"]] = x_orig[:, groups["immutable"]]
        return x_adv
    from constraints.domain_constraints import project_adversarial_examples

    if np.all(finite_mask):
        return project_adversarial_examples(x_adv, x_orig, scaler, schema)
    out = x_adv.copy()
    out[finite_mask] = project_adversarial_examples(x_adv[finite_mask], x_orig[finite_mask], scaler, schema)
    return out


def detect_mode_collapse(
    x_real: np.ndarray,
    x_gen: np.ndarray,
    generated_idx: np.ndarray,
    min_unique_ratio: float,
    min_std_ratio: float,
    perturb_scale: float = 0.10,
) -> tuple[bool, dict[str, float]]:
    """Mode-collapse detector checking generated flows and residual perturbations.

    Generated-flow variance (``gen_std_ratio``) is normalized by ``std(x_real)``
    to catch single-point collapse, while residual perturbation variance
    (``delta_std_ratio``) is normalized by ``perturb_scale`` because IDSGAN
    residuals are bounded in ``[-perturb_scale, +perturb_scale]`` rather than
    spanning the full dataset feature variance.
    """
    x_real = np.asarray(x_real, dtype=np.float64)
    x_gen = np.asarray(x_gen, dtype=np.float64)
    delta_scale = max(float(perturb_scale), 1e-8)
    if x_gen.shape[0] == 0 or generated_idx.size == 0:
        stats = {
            "unique_ratio": 0.0,
            "std_ratio": 0.0,
            "gen_unique_ratio": 0.0,
            "gen_std_ratio": 0.0,
            "delta_unique_ratio": 0.0,
            "delta_std_ratio": 0.0,
            "perturb_scale": delta_scale,
            "n_generated": float(x_gen.shape[0]),
            "min_unique_ratio": float(min_unique_ratio),
            "min_std_ratio": float(min_std_ratio),
        }
        return True, stats

    gen_sub = x_gen[:, generated_idx]
    real_sub = x_real[:, generated_idx]
    gen_m = np.round(gen_sub, decimals=4)
    gen_unique_ratio = float(np.unique(gen_m, axis=0).shape[0] / max(len(gen_m), 1))
    real_std = np.std(real_sub, axis=0)
    gen_std = np.std(gen_sub, axis=0)
    denom = np.maximum(real_std, 1e-8)
    gen_std_ratio = float(np.mean(gen_std / denom))

    if x_real.shape == x_gen.shape:
        delta = gen_sub - real_sub
        delta_m = np.round(delta, decimals=4)
        delta_unique_ratio = float(np.unique(delta_m, axis=0).shape[0] / max(len(delta_m), 1))
        delta_std_ratio = float(np.mean(np.std(delta, axis=0) / delta_scale))
        unique_ratio = min(gen_unique_ratio, delta_unique_ratio)
        std_ratio = min(gen_std_ratio, delta_std_ratio)
    else:
        delta_unique_ratio = gen_unique_ratio
        delta_std_ratio = gen_std_ratio
        unique_ratio = gen_unique_ratio
        std_ratio = gen_std_ratio

    collapsed = (unique_ratio < min_unique_ratio) or (std_ratio < min_std_ratio)
    return collapsed, {
        "unique_ratio": unique_ratio,
        "std_ratio": std_ratio,
        "gen_unique_ratio": gen_unique_ratio,
        "gen_std_ratio": gen_std_ratio,
        "delta_unique_ratio": delta_unique_ratio,
        "delta_std_ratio": delta_std_ratio,
        "perturb_scale": delta_scale,
        "n_generated": float(x_gen.shape[0]),
        "min_unique_ratio": float(min_unique_ratio),
        "min_std_ratio": float(min_std_ratio),
    }
