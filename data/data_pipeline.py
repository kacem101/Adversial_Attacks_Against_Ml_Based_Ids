"""Leakage-free CIC-IDS2017 ingestion, session-grouped splitting, and scaling.

Owner: Member 1 (Data, Baselines & Ensemble Lead).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import config


def load_and_clean_cicids2017(raw_dir: Path = config.RAW_DATA_DIR) -> Any:
    """Load raw CIC-IDS2017 CSVs, normalize column names, and drop leaky/constant columns."""
    raise NotImplementedError("Member 1: implement CIC-IDS2017 loading and cleaning.")


def make_session_grouped_splits(
    df: Any,
    split_ratios: dict[str, float] = config.SPLIT_RATIOS,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Split data into train_main, train_shadow, val, and test without session leakage."""
    raise NotImplementedError("Member 1: implement session-grouped dataset splitting.")


def fit_and_apply_preprocessing(splits: dict[str, Any]) -> tuple[dict[str, Any], Any, Any]:
    """Fit median imputer and StandardScaler strictly on train_main, then transform all splits."""
    raise NotImplementedError("Member 1: implement train-only imputer and StandardScaler fitting.")


def export_frozen_splits(
    splits: dict[str, Any],
    output_dir: Path = config.FROZEN_SPLITS_DIR,
) -> None:
    """Persist frozen .npy split arrays, X_sample.npy, and X_test_mal_1k.npy."""
    raise NotImplementedError("Member 1: implement frozen split export.")
