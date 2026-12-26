"""CIC-IDS2017 CSV schema auditor, feature_schema validator, and Hour-6 freeze CLI.

Owner: Member 4 (Domain-Constraint & Realism Lead).
"""

from __future__ import annotations

import argparse
import codecs
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

import config

SUPPORTED_ENCODINGS: tuple[str, ...] = ("utf-8", "cp1252", "latin1")

KNOWN_METADATA_COLUMNS: tuple[str, ...] = (
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Protocol",
    "Timestamp",
    "Label",
)

KNOWN_SENTINEL_VALUES: dict[str, tuple[float, ...]] = {
    "Init_Win_bytes_forward": (-1.0,),
    "Init_Win_bytes_backward": (-1.0,),
}

REQUIRED_SCHEMA_KEYS: set[str] = {
    "schema_version",
    "frozen",
    "dataset",
    "dropped_columns",
    "ordered_features",
    "categories",
    "feature_bounds",
    "derived_formulas",
}

REQUIRED_CATEGORIES: set[str] = {
    "immutable",
    "mutable_integer",
    "mutable_continuous",
    "derived_rate",
}


def detect_csv_encoding(
    csv_path: Path,
    encodings: Sequence[str] = SUPPORTED_ENCODINGS,
    chunk_bytes: int = 1024 * 1024,
) -> str:
    """Detect the first compatible text encoding by streaming bytes incrementally."""
    for encoding in encodings:
        decoder = codecs.getincrementaldecoder(encoding)()
        try:
            with csv_path.open("rb") as handle:
                while True:
                    block = handle.read(chunk_bytes)
                    if not block:
                        decoder.decode(b"", final=True)
                        return encoding
                    decoder.decode(block, final=False)
        except UnicodeDecodeError:
            continue
    return "latin1"


def _init_column_stats() -> dict[str, Any]:
    return {
        "count": 0,
        "nan_count": 0,
        "inf_count": 0,
        "neg_count": 0,
        "sentinel_neg_count": 0,
        "artifact_neg_count": 0,
        "min": float("inf"),
        "max": float("-inf"),
        "is_integer_valued": True,
    }


def _to_float64(series: pd.Series) -> np.ndarray:
    """Convert a pandas Series to float64 without redundant parsing when already numeric."""
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(dtype=np.float64, copy=False)
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)


def _update_column_stats(
    stats: dict[str, Any],
    series: pd.Series,
    sentinels: tuple[float, ...] = (),
) -> None:
    """Update streaming numeric bounds, NaN/Inf, integer, and negative counts."""
    arr = _to_float64(series)
    stats["count"] += int(arr.size)

    nan_mask = np.isnan(arr)
    inf_mask = np.isinf(arr)
    stats["nan_count"] += int(np.sum(nan_mask))
    stats["inf_count"] += int(np.sum(inf_mask))

    finite = arr[~(nan_mask | inf_mask)]
    if finite.size == 0:
        return

    col_min = float(np.min(finite))
    col_max = float(np.max(finite))
    if col_min < stats["min"]:
        stats["min"] = col_min
    if col_max > stats["max"]:
        stats["max"] = col_max

    neg_mask = finite < 0
    neg_count = int(np.sum(neg_mask))
    if neg_count > 0:
        stats["neg_count"] += neg_count
        if sentinels:
            sentinel_mask = np.isin(finite[neg_mask], sentinels)
            s_count = int(np.sum(sentinel_mask))
            stats["sentinel_neg_count"] += s_count
            stats["artifact_neg_count"] += neg_count - s_count
        else:
            stats["artifact_neg_count"] += neg_count

    if stats["is_integer_valued"] and not np.all(finite == np.floor(finite)):
        stats["is_integer_valued"] = False


def _update_rate_metrics(rate_acc: dict[str, Any], chunk: pd.DataFrame) -> None:
    """Verify microsecond Flow Duration rate scaling on finite positive-duration rows."""
    required = {
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
        "Flow Bytes/s",
        "Flow Packets/s",
        "Fwd Packets/s",
        "Bwd Packets/s",
    }
    if not required.issubset(chunk.columns):
        return

    fd = _to_float64(chunk["Flow Duration"])
    rate_acc["flow_duration_neg_count"] += int(np.sum(fd < 0))
    rate_acc["flow_duration_zero_count"] += int(np.sum(fd == 0))
    rate_acc["flow_duration_pos_count"] += int(np.sum(fd > 0))

    fbs = _to_float64(chunk["Flow Bytes/s"])
    fps = _to_float64(chunk["Flow Packets/s"])
    fwd_ps = _to_float64(chunk["Fwd Packets/s"])
    bwd_ps = _to_float64(chunk["Bwd Packets/s"])
    fwd_p = _to_float64(chunk["Total Fwd Packets"])
    bwd_p = _to_float64(chunk["Total Backward Packets"])
    fwd_b = _to_float64(chunk["Total Length of Fwd Packets"])
    bwd_b = _to_float64(chunk["Total Length of Bwd Packets"])

    valid = (
        (fd > 0)
        & np.isfinite(fbs)
        & np.isfinite(fps)
        & np.isfinite(fwd_ps)
        & np.isfinite(bwd_ps)
        & np.isfinite(fwd_p)
        & np.isfinite(bwd_p)
        & np.isfinite(fwd_b)
        & np.isfinite(bwd_b)
    )
    if not np.any(valid):
        return

    dur_sec = fd[valid] / 1e6
    checks = {
        "Flow Bytes/s": (fbs[valid], (fwd_b[valid] + bwd_b[valid]) / dur_sec),
        "Flow Packets/s": (fps[valid], (fwd_p[valid] + bwd_p[valid]) / dur_sec),
        "Fwd Packets/s": (fwd_ps[valid], fwd_p[valid] / dur_sec),
        "Bwd Packets/s": (bwd_ps[valid], bwd_p[valid] / dur_sec),
    }
    rate_acc["rows_checked"] += int(np.sum(valid))
    for col_name, (observed, expected) in checks.items():
        rel_err = np.abs(observed - expected) / np.maximum(np.abs(observed), 1e-9)
        max_err = float(np.max(rel_err))
        if max_err > rate_acc["max_rel_errors"][col_name]:
            rate_acc["max_rel_errors"][col_name] = max_err


def audit_csv_directory(csv_dir: Path, chunksize: int = 50_000) -> dict[str, Any]:
    """Stream-audit all CSV files in a CIC-IDS2017 directory without loading all rows into RAM."""
    if not csv_dir.is_dir():
        raise FileNotFoundError(f"CSV directory does not exist: {csv_dir}")

    csv_files = sorted(csv_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in directory: {csv_dir}")

    reference_stripped_cols: list[str] | None = None
    consistent_columns = True
    whitespace_columns: list[str] = []
    col_stats: dict[str, dict[str, Any]] = {}
    label_counts: Counter[str] = Counter()
    file_summaries: list[dict[str, Any]] = []
    total_raw_rows = 0
    total_non_empty_rows = 0
    fwd_header_mismatch_count = 0

    rate_acc: dict[str, Any] = {
        "duration_unit": "microseconds",
        "scale_factor": 1e6,
        "rows_checked": 0,
        "flow_duration_neg_count": 0,
        "flow_duration_zero_count": 0,
        "flow_duration_pos_count": 0,
        "max_rel_errors": {
            "Flow Bytes/s": 0.0,
            "Flow Packets/s": 0.0,
            "Fwd Packets/s": 0.0,
            "Bwd Packets/s": 0.0,
        },
    }

    metadata_set = set(KNOWN_METADATA_COLUMNS)

    for csv_path in csv_files:
        encoding = detect_csv_encoding(csv_path)
        file_raw_rows = 0
        file_non_empty_rows = 0
        file_labels: Counter[str] = Counter()
        file_raw_cols: list[str] = []
        file_stripped_cols: list[str] = []

        for chunk in pd.read_csv(csv_path, encoding=encoding, chunksize=chunksize, low_memory=False):
            if not file_raw_cols:
                file_raw_cols = list(chunk.columns)
                file_stripped_cols = [c.strip() for c in file_raw_cols]
                if reference_stripped_cols is None:
                    reference_stripped_cols = file_stripped_cols
                    whitespace_columns = [
                        s for raw, s in zip(file_raw_cols, file_stripped_cols) if raw != s
                    ]
                elif file_stripped_cols != reference_stripped_cols:
                    consistent_columns = False

            file_raw_rows += len(chunk)
            chunk.columns = [c.strip() for c in chunk.columns]
            chunk = chunk.dropna(how="all")
            if chunk.empty:
                continue

            file_non_empty_rows += len(chunk)
            if "Label" in chunk.columns:
                vc = chunk["Label"].fillna("<NA>").astype(str).value_counts().to_dict()
                file_labels.update(vc)
                label_counts.update(vc)

            numeric_cols = [c for c in chunk.columns if c not in metadata_set]
            for col in numeric_cols:
                if col not in col_stats:
                    col_stats[col] = _init_column_stats()
                _update_column_stats(
                    col_stats[col],
                    chunk[col],
                    sentinels=KNOWN_SENTINEL_VALUES.get(col, ()),
                )

            if "Fwd Header Length" in chunk.columns and "Fwd Header Length.1" in chunk.columns:
                hdr_a = _to_float64(chunk["Fwd Header Length"])
                hdr_b = _to_float64(chunk["Fwd Header Length.1"])
                diff_mask = (hdr_a != hdr_b) & ~(np.isnan(hdr_a) & np.isnan(hdr_b))
                fwd_header_mismatch_count += int(np.sum(diff_mask))

            _update_rate_metrics(rate_acc, chunk)

        total_raw_rows += file_raw_rows
        total_non_empty_rows += file_non_empty_rows
        file_summaries.append(
            {
                "file": csv_path.name,
                "encoding": encoding,
                "column_count": len(file_stripped_cols),
                "raw_rows": file_raw_rows,
                "non_empty_rows": file_non_empty_rows,
                "all_nan_rows": file_raw_rows - file_non_empty_rows,
                "labels": dict(file_labels),
            }
        )

    stripped_cols = reference_stripped_cols or []
    zero_variance_columns = [
        col for col, st in col_stats.items() if np.isfinite(st["min"]) and st["min"] == st["max"]
    ]
    nan_inf_columns = {
        col: {"nan_count": st["nan_count"], "inf_count": st["inf_count"]}
        for col, st in col_stats.items()
        if st["nan_count"] > 0 or st["inf_count"] > 0
    }
    negative_sentinel_columns = {
        col: {
            "count": st["sentinel_neg_count"],
            "sentinels": list(KNOWN_SENTINEL_VALUES[col]),
            "min": st["min"],
        }
        for col, st in col_stats.items()
        if st["sentinel_neg_count"] > 0
    }
    negative_artifact_columns = {
        col: {"count": st["artifact_neg_count"], "min": st["min"]}
        for col, st in col_stats.items()
        if st["artifact_neg_count"] > 0
    }

    return {
        "directory": str(csv_dir),
        "file_count": len(csv_files),
        "column_count": len(stripped_cols),
        "consistent_columns": consistent_columns,
        "whitespace_padded_columns": whitespace_columns,
        "stripped_columns": stripped_cols,
        "metadata_columns_present": [c for c in stripped_cols if c in metadata_set],
        "numeric_columns": [c for c in stripped_cols if c not in metadata_set],
        "total_raw_rows": total_raw_rows,
        "total_non_empty_rows": total_non_empty_rows,
        "all_nan_rows_dropped": total_raw_rows - total_non_empty_rows,
        "label_counts": dict(label_counts),
        "zero_variance_columns": zero_variance_columns,
        "fwd_header_duplicate_mismatch_count": fwd_header_mismatch_count,
        "nan_inf_columns": nan_inf_columns,
        "negative_sentinel_columns": negative_sentinel_columns,
        "negative_artifact_columns": negative_artifact_columns,
        "rate_scaling": rate_acc,
        "column_stats": col_stats,
        "files": file_summaries,
    }


def discover_csv_directories(raw_dir: Path = config.RAW_DATA_DIR) -> list[Path]:
    """Find all directories under raw_dir that directly contain CSV files."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")
    csv_dirs = sorted({path.parent for path in raw_dir.rglob("*.csv")})
    if not csv_dirs:
        raise FileNotFoundError(f"No CSV directories found under: {raw_dir}")
    return csv_dirs


def audit_raw_data(
    raw_dir: Path = config.RAW_DATA_DIR,
    chunksize: int = 50_000,
) -> dict[str, dict[str, Any]]:
    """Audit all staged CIC-IDS2017 CSV directories under raw_dir."""
    results: dict[str, dict[str, Any]] = {}
    for csv_dir in discover_csv_directories(raw_dir):
        try:
            key = str(csv_dir.relative_to(raw_dir))
        except ValueError:
            key = str(csv_dir)
        results[key] = audit_csv_directory(csv_dir, chunksize=chunksize)
    return results


def validate_feature_schema(
    schema: dict[str, Any],
    require_frozen: bool = False,
) -> list[str]:
    """Validate structure, disjoint categories, bounds, formulas, and freeze invariants."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return ["Schema root must be a JSON object."]

    missing_keys = REQUIRED_SCHEMA_KEYS - set(schema.keys())
    if missing_keys:
        errors.append(f"Schema missing required keys: {sorted(missing_keys)}")
        return errors

    if not isinstance(schema["frozen"], bool):
        errors.append("'frozen' must be a boolean.")
    if require_frozen and schema["frozen"] is not True:
        errors.append("Schema must have 'frozen': true.")

    dropped = schema["dropped_columns"]
    if not isinstance(dropped, list) or not all(isinstance(c, str) for c in dropped):
        errors.append("'dropped_columns' must be a list of strings.")
        dropped_set: set[str] = set()
    else:
        dropped_set = set(dropped)
        if len(dropped) != len(dropped_set):
            errors.append("'dropped_columns' contains duplicate column names.")

    categories = schema["categories"]
    categorized: set[str] = set()
    if not isinstance(categories, dict):
        errors.append("'categories' must be a dict.")
    else:
        if set(categories.keys()) != REQUIRED_CATEGORIES:
            errors.append(
                f"'categories' keys must be {sorted(REQUIRED_CATEGORIES)}, "
                f"got {sorted(categories.keys())}."
            )
        for cat_name, cols in categories.items():
            if not isinstance(cols, list) or not all(isinstance(c, str) for c in cols):
                errors.append(f"Category '{cat_name}' must be a list of strings.")
                continue
            if len(cols) != len(set(cols)):
                errors.append(f"Category '{cat_name}' contains duplicate feature names.")
            overlap = categorized.intersection(cols)
            if overlap:
                errors.append(
                    f"Feature(s) appear in multiple categories ({cat_name}): {sorted(overlap)}"
                )
            dropped_overlap = dropped_set.intersection(cols)
            if dropped_overlap:
                errors.append(
                    f"Dropped column(s) also listed in category '{cat_name}': "
                    f"{sorted(dropped_overlap)}"
                )
            categorized.update(cols)

    ordered = schema["ordered_features"]
    if not isinstance(ordered, list) or not all(isinstance(c, str) for c in ordered):
        errors.append("'ordered_features' must be a list of strings.")
        ordered_set: set[str] = set()
    else:
        ordered_set = set(ordered)
        if len(ordered) != len(ordered_set):
            errors.append("'ordered_features' contains duplicate feature names.")
        ordered_dropped_overlap = dropped_set.intersection(ordered_set)
        if ordered_dropped_overlap:
            errors.append(
                f"'ordered_features' overlaps 'dropped_columns': {sorted(ordered_dropped_overlap)}"
            )

    bounds = schema["feature_bounds"]
    if not isinstance(bounds, dict):
        errors.append("'feature_bounds' must be a dict.")
    else:
        missing_bounds = categorized - set(bounds.keys())
        if missing_bounds:
            errors.append(f"Missing 'feature_bounds' for features: {sorted(missing_bounds)}")
        for feat, entry in bounds.items():
            if not isinstance(entry, dict) or "min" not in entry or "max" not in entry:
                errors.append(f"Bounds for '{feat}' must contain 'min' and 'max'.")
                continue
            if float(entry["min"]) > float(entry["max"]):
                errors.append(f"Bounds for '{feat}' have min > max: {entry['min']} > {entry['max']}.")
            if "observed_min" in entry and "observed_max" in entry:
                if float(entry["observed_min"]) > float(entry["observed_max"]):
                    errors.append(f"Observed bounds for '{feat}' have observed_min > observed_max.")

    formulas = schema["derived_formulas"]
    if not isinstance(formulas, dict):
        errors.append("'derived_formulas' must be a dict.")
    elif isinstance(categories, dict) and isinstance(categories.get("derived_rate"), list):
        derived_set = set(categories["derived_rate"])
        extra_formulas = set(formulas.keys()) - derived_set
        if extra_formulas:
            errors.append(
                f"'derived_formulas' has keys outside 'derived_rate': {sorted(extra_formulas)}"
            )
        missing_formulas = derived_set - set(formulas.keys())
        if missing_formulas:
            errors.append(
                f"'derived_rate' features missing from 'derived_formulas': "
                f"{sorted(missing_formulas)}"
            )

    if schema.get("frozen") is True or require_frozen:
        if not ordered:
            errors.append("Frozen schema must define non-empty 'ordered_features'.")
        elif categorized != ordered_set:
            missing_from_cats = sorted(ordered_set - categorized)
            extra_in_cats = sorted(categorized - ordered_set)
            errors.append(
                "Frozen schema categories must exactly partition 'ordered_features' "
                f"(uncategorized={missing_from_cats}, extra_categorized={extra_in_cats})."
            )

    return errors


def assert_valid_feature_schema(
    schema: dict[str, Any],
    require_frozen: bool = False,
) -> None:
    """Raise ValueError if schema validation produces any errors."""
    errors = validate_feature_schema(schema, require_frozen=require_frozen)
    if errors:
        raise ValueError("Invalid feature schema:\n- " + "\n- ".join(errors))


def load_ordered_features_file(features_path: Path) -> list[str]:
    """Load an ordered feature list from JSON (list or dict) or newline-delimited text."""
    raw_text = features_path.read_text(encoding="utf-8").strip()
    if features_path.suffix.lower() == ".json":
        payload = json.loads(raw_text)
        if isinstance(payload, dict) and "ordered_features" in payload:
            payload = payload["ordered_features"]
        if not isinstance(payload, list) or not all(isinstance(x, str) for x in payload):
            raise ValueError(f"Expected list of feature names in {features_path}.")
        return [x.strip() for x in payload if x.strip()]

    return [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def freeze_feature_schema(
    ordered_features: Sequence[str],
    schema_path: Path = config.FEATURE_SCHEMA_PATH,
    output_path: Path | None = None,
    schema_version: str = "1.0.0",
    additional_dropped: Sequence[str] | None = None,
    prune_unlisted: bool = True,
) -> dict[str, Any]:
    """Lock Member 1's ordered_features into feature_schema.json and set frozen=True."""
    cleaned_ordered = [feat.strip() for feat in ordered_features if feat.strip()]
    if not cleaned_ordered:
        raise ValueError("ordered_features cannot be empty when freezing the schema.")
    if len(cleaned_ordered) != len(set(cleaned_ordered)):
        raise ValueError("ordered_features contains duplicate column names.")

    with schema_path.open("r", encoding="utf-8") as handle:
        schema: dict[str, Any] = json.load(handle)

    assert_valid_feature_schema(schema, require_frozen=False)

    ordered_set = set(cleaned_ordered)
    categorized_set = {
        feat for cols in schema["categories"].values() for feat in cols
    }
    unknown = sorted(ordered_set - categorized_set)
    if unknown:
        raise ValueError(
            "Cannot freeze schema; uncategorized feature(s) missing from draft categories: "
            f"{unknown}"
        )

    dropped = list(schema.get("dropped_columns", []))
    for col in additional_dropped or ():
        c = col.strip()
        if c and c not in dropped:
            dropped.append(c)

    if prune_unlisted:
        for cat_name, cols in schema["categories"].items():
            kept: list[str] = []
            for col in cols:
                if col in ordered_set:
                    kept.append(col)
                elif col not in dropped:
                    dropped.append(col)
            schema["categories"][cat_name] = kept

        schema["feature_bounds"] = {
            k: v for k, v in schema["feature_bounds"].items() if k in ordered_set
        }
        schema["derived_formulas"] = {
            k: v for k, v in schema["derived_formulas"].items() if k in ordered_set
        }

    schema["dropped_columns"] = dropped
    schema["ordered_features"] = cleaned_ordered
    schema["frozen"] = True
    schema["schema_version"] = schema_version

    assert_valid_feature_schema(schema, require_frozen=True)

    target_path = output_path or schema_path
    target_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    return schema


def format_audit_report(results: dict[str, dict[str, Any]]) -> str:
    """Format multi-directory audit output into a concise human-readable summary."""
    lines: list[str] = []
    for name, report in results.items():
        lines.append(f"=== {name} ({report['directory']}) ===")
        lines.append(
            f"Files: {report['file_count']} | Cols: {report['column_count']} "
            f"(consistent={report['consistent_columns']}, "
            f"whitespace_padded={len(report['whitespace_padded_columns'])})"
        )
        lines.append(
            f"Rows: {report['total_non_empty_rows']:,} non-empty / "
            f"{report['total_raw_rows']:,} raw "
            f"(all_nan_dropped={report['all_nan_rows_dropped']:,})"
        )
        non_utf8 = [
            f"{f['file']} ({f['encoding']})"
            for f in report["files"]
            if f["encoding"] != "utf-8"
        ]
        lines.append(f"Non-UTF-8 files: {non_utf8 or 'none'}")
        lines.append(f"Zero-variance columns ({len(report['zero_variance_columns'])}): {report['zero_variance_columns']}")
        lines.append(
            "Fwd Header Length == Fwd Header Length.1 mismatches: "
            f"{report['fwd_header_duplicate_mismatch_count']}"
        )
        lines.append(f"NaN/Inf columns: {report['nan_inf_columns']}")
        lines.append(f"Negative sentinels: {report['negative_sentinel_columns']}")
        lines.append(f"Negative CICFlowMeter artifacts: {report['negative_artifact_columns']}")
        rs = report["rate_scaling"]
        lines.append(
            f"Microsecond Flow Duration scaling (1e6) over {rs['rows_checked']:,} rows: "
            f"zero_dur={rs['flow_duration_zero_count']:,}, "
            f"neg_dur={rs['flow_duration_neg_count']:,}, "
            f"max_rel_errors={rs['max_rel_errors']}"
        )
        lines.append("")
    return "\n".join(lines).rstrip()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Member 4 CIC-IDS2017 CSV audit, schema validator, and Hour-6 freeze tool."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    audit_p = sub.add_parser("audit", help="Audit raw CIC-IDS2017 CSV directories.")
    audit_p.add_argument(
        "--raw-dir",
        type=Path,
        default=config.RAW_DATA_DIR,
        help="Root directory containing CIC-IDS2017 CSV subdirectories.",
    )
    audit_p.add_argument("--chunksize", type=int, default=50_000)
    audit_p.add_argument("--json-out", type=Path, default=None)

    val_p = sub.add_parser("validate", help="Validate constraints/feature_schema.json.")
    val_p.add_argument("--schema", type=Path, default=config.FEATURE_SCHEMA_PATH)
    val_p.add_argument("--require-frozen", action="store_true")

    frz_p = sub.add_parser("freeze", help="Hour-6 freeze of feature_schema.json.")
    frz_src = frz_p.add_mutually_exclusive_group(required=True)
    frz_src.add_argument("--features-file", type=Path, help="JSON or text file of ordered features.")
    frz_src.add_argument("--features", type=str, help="Comma-separated ordered feature names.")
    frz_p.add_argument("--schema", type=Path, default=config.FEATURE_SCHEMA_PATH)
    frz_p.add_argument("--output", type=Path, default=None)
    frz_p.add_argument("--version", type=str, default="1.0.0")
    frz_p.add_argument("--no-prune", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for CSV audit, schema validation, and Hour-6 freezing."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "audit":
        results = audit_raw_data(raw_dir=args.raw_dir, chunksize=args.chunksize)
        print(format_audit_report(results))
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        return 0

    if args.command == "validate":
        with args.schema.open("r", encoding="utf-8") as handle:
            schema = json.load(handle)
        assert_valid_feature_schema(schema, require_frozen=args.require_frozen)
        print(
            f"Valid schema: {args.schema} "
            f"(frozen={schema['frozen']}, ordered={len(schema['ordered_features'])})"
        )
        return 0

    if args.command == "freeze":
        if args.features_file is not None:
            ordered = load_ordered_features_file(args.features_file)
        else:
            ordered = [part.strip() for part in args.features.split(",") if part.strip()]
        frozen = freeze_feature_schema(
            ordered_features=ordered,
            schema_path=args.schema,
            output_path=args.output,
            schema_version=args.version,
            prune_unlisted=not args.no_prune,
        )
        target = args.output or args.schema
        print(
            f"Frozen schema written to {target} "
            f"({len(frozen['ordered_features'])} ordered features, version={frozen['schema_version']})."
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
