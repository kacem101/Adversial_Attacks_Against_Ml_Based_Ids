"""Leakage-free CIC-IDS2017 ingestion, session-grouped splitting, and scaling.

Owner: Member 1 (Data, Baselines & Ensemble Lead).
"""

from __future__ import annotations
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd()

# If the notebook is running from the data folder:
if PROJECT_ROOT.name == "data":
    PROJECT_ROOT = PROJECT_ROOT.parent

sys.path.insert(0, str(PROJECT_ROOT))

print(PROJECT_ROOT)
print((PROJECT_ROOT / "config.py").exists())

import sys
import importlib

sys.modules.pop("config", None)

import config
importlib.reload(config)

print(config.__file__)
print(config.DATA_DIR)
print(config.RAW_DATA_DIR)



from pathlib import Path
from typing import Any

import config

import pandas
import polars as pl


def load_cicids2017(raw_dir: Path = config.RAW_DATA_DIR):
    """Load raw CIC-IDS2017 CSVs, normalize column names, and drop leaky/constant columns."""
    ml_csv_dir = raw_dir / "MachineLearningCSV" / "MachineLearningCVE"
    search_dir = ml_csv_dir if ml_csv_dir.is_dir() else raw_dir
    files = sorted(search_dir.rglob("*.csv"))
    dfs = []

    for file in files:
        day = file.name.split("-")[0].capitalize()

        temp = (
            pl.scan_csv(str(file), infer_schema_length=10000)
            .with_columns(
                pl.lit(day).alias("Day")
            )
        )

        dfs.append(temp)

    df = pl.concat(dfs, how="diagonal_relaxed")

    # Normalize column names before deduplication so whitespace variants collapse cleanly
    df = df.rename({
        col: col.strip()
        for col in df.collect_schema().names()
    })

    # Preserve original attack family labels
    df = df.with_columns(
        pl.col("Label")
        .cast(pl.String)
        .str.strip_chars()
        .alias("attack_family")
    )

    # Remove exact duplicates
    df = df.unique(maintain_order=False)

    # Binary classification target
    df = df.with_columns(
        pl.when(
            pl.col("attack_family").str.to_uppercase() == "BENIGN"
        )
        .then(0)
        .otherwise(1)
        .cast(pl.Int8)
        .alias("y")
    )

    #identify numirical columns 
    schema = df.collect_schema()

    numeric_cols = [
        col for col, dtype in schema.items()
        if dtype.is_numeric()
    ]

    #Replace infinite values with null

    float_cols = [
        col for col, dtype in schema.items()
        if dtype in (pl.Float32, pl.Float64)
    ]

    df = df.with_columns([
        pl.when(pl.col(col).is_infinite())
        .then(None)
        .otherwise(pl.col(col))
        .alias(col)
        for col in float_cols
    ])


    #removing constant columns

    columns = df.collect_schema().names()

    exclude = ["Label", "attack_family", "y", "Day"]

    feature_cols = [
        col for col in columns
        if col not in exclude
    ]

    unique_counts = df.select([
        pl.col(col).n_unique().alias(col)
        for col in feature_cols
    ]).collect()

    constant_cols = [
        col for col in feature_cols
        if unique_counts[col][0] <= 1
    ]

    df = df.drop(constant_cols)

    #dropping leaky elements 

    leaky_cols = [
        "Flow ID",
        "Source IP",
        "Destination IP",
        "Timestamp"
    ]

    # Only drop columns that actually exist
    cols_to_drop = [
        col for col in leaky_cols
        if col in df.collect_schema().names()
    ]

    df = df.drop(cols_to_drop)    

    return df



def make_session_grouped_splits(
    df: Any,
    split_ratios: dict[str, float] = config.SPLIT_RATIOS,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Split data into train_main, train_shadow, val, and test without session leakage."""
    import json
    import numpy as np
    import polars as pl
    from sklearn.model_selection import GroupShuffleSplit

    df_split = df.collect() if hasattr(df, "collect") else df

    # Normalize duplicate header name if needed
    if "Fwd Header Length_duplicated_0" in df_split.columns and "Fwd Header Length.1" not in df_split.columns:
        df_split = df_split.rename({"Fwd Header Length_duplicated_0": "Fwd Header Length.1"})

    schema = json.load(open(config.FEATURE_SCHEMA_PATH, "r", encoding="utf-8"))
    ordered_features = schema.get("ordered_features", [])
    dropped = set(schema.get("dropped_columns", []))
    exclude = {"Day", "source_file", "Label", "attack_family", "y"}
    if not ordered_features:
        ordered_features = [c for c in df_split.columns if c not in exclude and c not in dropped]

    # Build X/y/family arrays
    X_all = df_split.select(ordered_features).to_pandas().to_numpy(dtype=np.float32)
    y_all = df_split["y"].to_numpy().astype(np.int64)
    family_all = df_split["attack_family"].to_numpy()

    # Contiguous block group_id within (Day, attack_family) to avoid burst/session leakage.
    # MachineLearningCVE CSVs have no Flow ID/src-dst IP/Timestamp, so we use this fallback grouping.
    block_size = 100
    df_split = df_split.with_row_index("_row")
    df_split = df_split.with_columns(
        (pl.col("_row") - pl.col("_row").min().over(["Day", "attack_family"])).alias("_pos")
    )
    df_split = df_split.with_columns((pl.col("_pos") // block_size).cast(pl.Int64).alias("_block"))
    df_split = df_split.with_columns(
        (pl.col("Day").cast(pl.Utf8) + "_" + pl.col("attack_family").cast(pl.Utf8) + "_" + pl.col("_block").cast(pl.Utf8)).alias("group_id")
    )

    X = df_split.select(ordered_features).to_pandas().to_numpy(dtype=np.float32)
    y = df_split["y"].to_numpy().astype(np.int64)
    groups = df_split["group_id"].to_numpy()
    family = df_split["attack_family"].to_numpy()
    X[~np.isfinite(X)] = np.nan  # inf -> nan; imputer fit later on train_main only

    idx = np.arange(len(X))
    gss_test = GroupShuffleSplit(n_splits=1, test_size=split_ratios["test"], random_state=seed)
    trainval_idx, test_idx = next(gss_test.split(idx, y, groups=groups))

    val_rel = split_ratios["val"] / (split_ratios["train_main"] + split_ratios["train_shadow"] + split_ratios["val"])
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_rel, random_state=seed + 1)
    train_idx_rel, val_idx_rel = next(gss_val.split(trainval_idx, y[trainval_idx], groups=groups[trainval_idx]))
    train_idx = trainval_idx[train_idx_rel]
    val_idx = trainval_idx[val_idx_rel]

    shadow_rel = split_ratios["train_shadow"] / (split_ratios["train_main"] + split_ratios["train_shadow"])
    gss_shadow = GroupShuffleSplit(n_splits=1, test_size=shadow_rel, random_state=seed + 2)
    main_rel_idx, shadow_rel_idx = next(gss_shadow.split(train_idx, y[train_idx], groups=groups[train_idx]))
    train_main_idx = train_idx[main_rel_idx]
    train_shadow_idx = train_idx[shadow_rel_idx]

    # No group leakage
    g_main, g_shadow, g_val, g_test = (set(groups[i]) for i in [train_main_idx, train_shadow_idx, val_idx, test_idx])
    assert g_main.isdisjoint(g_shadow) and g_main.isdisjoint(g_val) and g_main.isdisjoint(g_test)
    assert g_shadow.isdisjoint(g_val) and g_shadow.isdisjoint(g_test)
    assert g_val.isdisjoint(g_test)

    splits = {
        "train_main": {"X": X[train_main_idx], "y": y[train_main_idx], "attack_family": family[train_main_idx]},
        "train_shadow": {"X": X[train_shadow_idx], "y": y[train_shadow_idx], "attack_family": family[train_shadow_idx]},
        "val": {"X": X[val_idx], "y": y[val_idx], "attack_family": family[val_idx]},
        "test": {"X": X[test_idx], "y": y[test_idx], "attack_family": family[test_idx]},
        "_meta": {"ordered_features": ordered_features},
    }
    return splits

def fit_and_apply_preprocessing(splits: dict[str, Any]) -> tuple[dict[str, Any], Any, Any]:
    """Fit median imputer and StandardScaler strictly on train_main, then transform all splits."""
    import joblib
    import numpy as np
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    # Fit ONLY on train_main
    X_train_main = imputer.fit_transform(splits["train_main"]["X"])
    splits["train_main"]["X"] = scaler.fit_transform(X_train_main).astype(np.float32)

    # Transform others with train_main-fitted objects
    for name in ["train_shadow", "val", "test"]:
        X = imputer.transform(splits[name]["X"])
        splits[name]["X"] = scaler.transform(X).astype(np.float32)

    # Sanity checks
    for name in ["train_main", "train_shadow", "val", "test"]:
        X = splits[name]["X"]
        y = splits[name]["y"]
        assert np.isfinite(X).all(), f"{name} contains NaN/Inf"
        assert X.shape[0] == len(y), f"{name} X/y row mismatch"

    # Save fitted preprocessing objects for Member 4 / later use
    Path(config.CHECKPOINTS_DIR).mkdir(parents=True, exist_ok=True)
    joblib.dump(imputer, Path(config.CHECKPOINTS_DIR) / "imputer.joblib")
    joblib.dump(scaler, Path(config.CHECKPOINTS_DIR) / "scaler.joblib")

    return splits, imputer, scaler

def make_scaled_sample(X: Any, y: Any, seed: int = config.RANDOM_SEED) -> tuple[Any, Any]:
    """Stratified sample from the already imputed and scaled train_main split."""
    import numpy as np

    rng = np.random.default_rng(seed)
    n_sample = min(config.SAMPLE_SIZE, len(y))
    idx_b, idx_a = np.where(y == 0)[0], np.where(y == 1)[0]
    n_b = min(int(round(n_sample * len(idx_b) / len(y))), len(idx_b))
    n_a = min(n_sample - n_b, len(idx_a))
    idx = np.concatenate([rng.choice(idx_b, n_b, replace=False), rng.choice(idx_a, n_a, replace=False)])
    rng.shuffle(idx)
    return X[idx].astype(np.float32), y[idx].astype(np.int64)

def export_frozen_splits(
    splits: dict[str, Any],
    output_dir: Path = config.FROZEN_SPLITS_DIR,
) -> None:
    """Persist frozen .npy split arrays, X_sample.npy, and X_test_mal_1k.npy."""
    import json
    import numpy as np

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save split arrays
    for name in ["train_main", "train_shadow", "val", "test"]:
        np.save(output_dir / f"X_{name}.npy", splits[name]["X"].astype(np.float32))
        np.save(output_dir / f"y_{name}.npy", splits[name]["y"].astype(np.int64))
        if "attack_family" in splits[name]:
            np.save(output_dir / f"family_{name}.npy", np.asarray(splits[name]["attack_family"]))

    # Fixed malicious test subset for slow attacks (ZOO/DeepFool)
    X_test = splits["test"]["X"]
    y_test = splits["test"]["y"]
    fam_test = np.asarray(splits["test"].get("attack_family", np.array(["unknown"] * len(y_test))))
    mal_mask = y_test == 1
    X_mal, y_mal, fam_mal = X_test[mal_mask], y_test[mal_mask], fam_test[mal_mask]

    rng = np.random.default_rng(config.RANDOM_SEED)
    take = min(config.TEST_MAL_SUBSET_SIZE, len(X_mal))
    families, counts = np.unique(fam_mal, return_counts=True)

    # Stratified pick by family (proportional)
    alloc = {f: int(np.floor(take * c / len(fam_mal))) for f, c in zip(families, counts)}
    for f in families:
        if alloc[f] == 0:
            alloc[f] = 1
    while sum(alloc.values()) > take:
        f = max(alloc, key=alloc.get)
        if alloc[f] > 1:
            alloc[f] -= 1
    while sum(alloc.values()) < take:
        alloc[families[int(np.argmax(counts))]] += 1

    pick_parts = []
    for f in families:
        idx_f = np.where(fam_mal == f)[0]
        n = min(alloc[f], len(idx_f))
        if n > 0:
            pick_parts.append(rng.choice(idx_f, size=n, replace=False))
    pick_idx = np.concatenate(pick_parts) if pick_parts else np.array([], dtype=int)
    rng.shuffle(pick_idx)

    np.save(output_dir / "X_test_mal_1k.npy", X_mal[pick_idx].astype(np.float32))
    np.save(output_dir / "y_test_mal_1k.npy", y_mal[pick_idx].astype(np.int64))
    np.save(output_dir / "family_test_mal_1k.npy", fam_mal[pick_idx])

    # Required unblock sample
    X_sample, y_sample = make_scaled_sample(splits["train_main"]["X"], splits["train_main"]["y"])
    np.save(output_dir / "X_sample.npy", X_sample)
    np.save(output_dir / "y_sample.npy", y_sample)

    manifest = {
        "rows": {name: int(len(splits[name]["X"])) for name in ["train_main", "train_shadow", "val", "test"]},
        "x_test_mal_1k_rows": int(len(pick_idx)),
        "random_seed": int(config.RANDOM_SEED),
    }
    with open(output_dir / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
