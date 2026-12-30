"""Member 4 tests for draft schema integrity, CSV audit tooling, Hour-6 freeze, and Day-2 contracts."""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

import config
from constraints import domain_constraints, realism_auditor, schema_audit


EXPECTED_ZERO_VAR_COLS = [
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
]


def _load_draft_schema() -> dict[str, Any]:
    return domain_constraints.load_feature_schema(config.FEATURE_SCHEMA_PATH)


def test_frozen_feature_schema_structure_and_validation() -> None:
    """Verify frozen feature_schema.json passes strict frozen validation with 68 ordered features."""
    schema = _load_draft_schema()
    assert schema["schema_version"] == "1.0.0"
    assert schema["frozen"] is True
    assert schema["dataset"] == "CIC-IDS2017"
    assert len(schema["ordered_features"]) == 68
    assert schema_audit.validate_feature_schema(schema, require_frozen=True) == []


def test_draft_feature_schema_partitions_68_candidate_features() -> None:
    """Verify disjoint 4-category coverage of the 68 shared CIC-IDS2017 features and dropped cols."""
    schema = _load_draft_schema()
    cats = schema["categories"]

    assert len(cats["immutable"]) == 24
    assert len(cats["mutable_integer"]) == 18
    assert len(cats["mutable_continuous"]) == 11
    assert len(cats["derived_rate"]) == 15

    all_features = [feat for cols in cats.values() for feat in cols]
    assert len(all_features) == 68
    assert len(set(all_features)) == 68

    dropped = set(schema["dropped_columns"])
    assert {"Destination Port", "Fwd Header Length.1"}.issubset(dropped)
    assert set(EXPECTED_ZERO_VAR_COLS).issubset(dropped)
    assert dropped.isdisjoint(all_features)


def test_draft_feature_bounds_and_sentinels() -> None:
    """Verify physical bounds, integer flags, and -1 protocol sentinels for TCP window features."""
    schema = _load_draft_schema()
    bounds = schema["feature_bounds"]
    all_features = {feat for cols in schema["categories"].values() for feat in cols}
    assert set(bounds.keys()) == all_features

    sentinel_cols = {"Init_Win_bytes_forward", "Init_Win_bytes_backward"}
    for feat, entry in bounds.items():
        assert entry["min"] <= entry["max"]
        assert entry["observed_min"] <= entry["observed_max"]
        if feat in sentinel_cols:
            assert entry["min"] == -1.0
            assert entry["max"] == 65535.0
            assert entry["sentinel"] == -1
        else:
            assert entry["min"] >= 0.0

    assert bounds["Total Fwd Packets"]["min"] >= 1.0
    assert bounds["Subflow Fwd Packets"]["min"] >= 1.0


def test_draft_derived_formulas_and_microsecond_rate_scaling() -> None:
    """Verify every derived_rate feature has a formula and per-second rates use Flow Duration / 1e6."""
    schema = _load_draft_schema()
    derived = set(schema["categories"]["derived_rate"])
    formulas = schema["derived_formulas"]
    assert set(formulas.keys()) == derived

    for rate_col in ("Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s"):
        assert "Flow Duration / 1e6" in formulas[rate_col]


def test_validate_feature_schema_rejects_broken_schemas() -> None:
    """Ensure schema validator catches duplicates, dropped overlap, bad bounds, and freeze errors."""
    base = _load_draft_schema()

    dup_cat = copy.deepcopy(base)
    dup_cat["categories"]["mutable_integer"].append("FIN Flag Count")
    assert any("multiple categories" in err for err in schema_audit.validate_feature_schema(dup_cat))

    dropped_overlap = copy.deepcopy(base)
    dropped_overlap["categories"]["immutable"].append("Destination Port")
    assert any("Dropped column" in err for err in schema_audit.validate_feature_schema(dropped_overlap))

    bad_bounds = copy.deepcopy(base)
    bad_bounds["feature_bounds"]["Flow Duration"]["min"] = 100.0
    bad_bounds["feature_bounds"]["Flow Duration"]["max"] = 10.0
    assert any("min > max" in err for err in schema_audit.validate_feature_schema(bad_bounds))

    bad_frozen = copy.deepcopy(base)
    bad_frozen["frozen"] = True
    bad_frozen["ordered_features"] = []
    assert any("non-empty" in err for err in schema_audit.validate_feature_schema(bad_frozen))

    incomplete_frozen = copy.deepcopy(base)
    incomplete_frozen["frozen"] = True
    incomplete_frozen["ordered_features"] = ["Flow Duration"]
    assert any(
        "partition" in err for err in schema_audit.validate_feature_schema(incomplete_frozen)
    )


def test_audit_csv_directory_cp1252_whitespace_sentinels_zero_var_and_rates(
    tmp_path: Path,
) -> None:
    """Test CSV directory audit across cp1252 encoding, trailing NaNs, sentinels, and rate scaling."""
    header = (
        " Flow Duration, Total Fwd Packets, Total Backward Packets,"
        "Total Length of Fwd Packets, Total Length of Bwd Packets,"
        "Flow Bytes/s, Flow Packets/s,Fwd Packets/s, Bwd Packets/s,"
        " Fwd Header Length, Fwd Header Length.1, Bwd PSH Flags,"
        " Init_Win_bytes_backward, Label\n"
    )

    csv_utf8 = tmp_path / "part1.csv"
    csv_utf8.write_text(
        header
        + "1000000,2,1,100,200,300.0,3.0,2.0,1.0,40,40,0,-1,BENIGN\n"
        + "0,1,0,0,0,0,Infinity,Infinity,0,20,20,0,-1,DDoS\n"
        + "-5,1,0,10,0,-2000000.0,-200000.0,-200000.0,0,20,20,0,29200,BENIGN\n",
        encoding="utf-8",
    )

    csv_cp1252 = tmp_path / "part2.csv"
    cp1252_content = (
        header
        + "500000,4,2,500,1000,3000.0,12.0,8.0,4.0,80,80,0,65535,Web Attack \u2013 Brute Force\n"
        + ",,,,,,,,,,,,,\n"
    )
    csv_cp1252.write_bytes(cp1252_content.encode("cp1252"))

    report = schema_audit.audit_csv_directory(tmp_path, chunksize=2)
    assert report["file_count"] == 2
    assert report["consistent_columns"] is True
    assert report["column_count"] == 14
    assert report["total_raw_rows"] == 5
    assert report["total_non_empty_rows"] == 4
    assert report["all_nan_rows_dropped"] == 1
    assert "Flow Duration" in report["whitespace_padded_columns"]
    assert "Label" in report["whitespace_padded_columns"]

    encodings = {item["file"]: item["encoding"] for item in report["files"]}
    assert encodings == {"part1.csv": "utf-8", "part2.csv": "cp1252"}
    assert report["label_counts"]["Web Attack \u2013 Brute Force"] == 1

    assert report["zero_variance_columns"] == ["Bwd PSH Flags"]
    assert report["fwd_header_duplicate_mismatch_count"] == 0
    assert report["nan_inf_columns"]["Flow Packets/s"]["inf_count"] == 1
    assert report["negative_sentinel_columns"]["Init_Win_bytes_backward"]["count"] == 2
    assert "Flow Duration" in report["negative_artifact_columns"]
    assert report["negative_artifact_columns"]["Flow Duration"]["count"] == 1

    rs = report["rate_scaling"]
    assert rs["rows_checked"] == 2
    assert rs["flow_duration_zero_count"] == 1
    assert rs["flow_duration_neg_count"] == 1
    assert max(rs["max_rel_errors"].values()) < 1e-9


def test_freeze_feature_schema_roundtrip_and_pruning(tmp_path: Path) -> None:
    """Verify Hour-6 freeze locks ordered_features, prunes unlisted cols, and validates."""
    draft = _load_draft_schema()
    draft_path = tmp_path / "feature_schema.json"
    draft_path.write_text(json.dumps(draft, indent=2), encoding="utf-8")

    all_68 = [feat for cols in draft["categories"].values() for feat in cols]
    subset_67 = [feat for feat in all_68 if feat != "Idle Min"]

    frozen = schema_audit.freeze_feature_schema(
        ordered_features=subset_67,
        schema_path=draft_path,
        schema_version="1.0.0",
    )
    assert frozen["frozen"] is True
    assert frozen["schema_version"] == "1.0.0"
    assert frozen["ordered_features"] == subset_67
    assert "Idle Min" in frozen["dropped_columns"]
    assert "Idle Min" not in frozen["feature_bounds"]
    assert schema_audit.validate_feature_schema(frozen, require_frozen=True) == []

    with pytest.raises(ValueError, match="uncategorized"):
        schema_audit.freeze_feature_schema(
            ordered_features=["NonExistentFeature"],
            schema_path=draft_path,
        )

    with pytest.raises(ValueError, match="duplicate"):
        schema_audit.freeze_feature_schema(
            ordered_features=["Flow Duration", "Flow Duration"],
            schema_path=draft_path,
        )


def test_schema_audit_cli_validate_and_freeze(tmp_path: Path) -> None:
    """Verify CLI validate and freeze subcommands end-to-end."""
    assert schema_audit.main(["validate", "--schema", str(config.FEATURE_SCHEMA_PATH)]) == 0

    draft = _load_draft_schema()
    draft_path = tmp_path / "draft_schema.json"
    out_path = tmp_path / "frozen_schema.json"
    features_path = tmp_path / "ordered_features.json"
    draft_path.write_text(json.dumps(draft, indent=2), encoding="utf-8")

    ordered = [feat for cols in draft["categories"].values() for feat in cols]
    features_path.write_text(json.dumps(ordered), encoding="utf-8")

    exit_code = schema_audit.main(
        [
            "freeze",
            "--features-file",
            str(features_path),
            "--schema",
            str(draft_path),
            "--output",
            str(out_path),
        ]
    )
    assert exit_code == 0
    assert (
        schema_audit.main(["validate", "--schema", str(out_path), "--require-frozen"]) == 0
    )


def test_day2_stub_signatures() -> None:
    """Verify Day-1 stub signatures in domain_constraints.py and realism_auditor.py stay intact."""
    assert list(inspect.signature(domain_constraints.load_feature_schema).parameters) == [
        "schema_path"
    ]
    assert list(inspect.signature(domain_constraints.project_adversarial_examples).parameters) == [
        "X_adv_scaled",
        "X_orig_scaled",
        "scaler",
        "schema",
    ]
    assert list(inspect.signature(realism_auditor.audit_realism).parameters) == [
        "X_adv_scaled",
        "X_orig_scaled",
        "scaler",
        "schema",
        "tol",
    ]
    assert list(inspect.signature(realism_auditor.compute_raw_unit_deltas).parameters) == [
        "X_adv_scaled",
        "X_orig_scaled",
        "scaler",
        "schema",
    ]


def _make_mini_frozen_fixture() -> tuple[np.ndarray, np.ndarray, StandardScaler, dict[str, Any]]:
    """Build a minimal 6-feature frozen schema and fitted StandardScaler for Day-2 contract tests."""
    ordered = [
        "FIN Flag Count",
        "Init_Win_bytes_backward",
        "Flow Duration",
        "Total Fwd Packets",
        "Total Length of Fwd Packets",
        "Flow Bytes/s",
    ]
    raw_orig = np.array(
        [
            [1.0, -1.0, 1_000_000.0, 2.0, 200.0, 200.0],
            [0.0, 29200.0, 500_000.0, 4.0, 500.0, 1000.0],
            [1.0, 65535.0, 2_000_000.0, 5.0, 1000.0, 500.0],
        ],
        dtype=np.float64,
    )
    scaler = StandardScaler().fit(raw_orig)
    X_orig_scaled = scaler.transform(raw_orig[:2])

    raw_adv = raw_orig[:2].copy()
    raw_adv[0, 0] = 0.25  # illegal immutable flag perturbation
    raw_adv[0, 1] = 123.4  # illegal immutable sentinel perturbation
    raw_adv[0, 2] = -50.3  # negative duration + fractional integer
    raw_adv[0, 3] = 3.7    # fractional packet count
    raw_adv[0, 4] = 400.4  # fractional byte count
    raw_adv[0, 5] = 999999.0  # stale/inconsistent derived rate
    X_adv_scaled = scaler.transform(raw_adv)

    schema = {
        "schema_version": "1.0.0",
        "frozen": True,
        "dataset": "CIC-IDS2017",
        "dropped_columns": [],
        "ordered_features": ordered,
        "categories": {
            "immutable": ["FIN Flag Count", "Init_Win_bytes_backward"],
            "mutable_integer": [
                "Flow Duration",
                "Total Fwd Packets",
                "Total Length of Fwd Packets",
            ],
            "mutable_continuous": [],
            "derived_rate": ["Flow Bytes/s"],
        },
        "feature_bounds": {
            "FIN Flag Count": {"min": 0.0, "max": 1.0, "dtype": "int"},
            "Init_Win_bytes_backward": {"min": -1.0, "max": 65535.0, "dtype": "int", "sentinel": -1},
            "Flow Duration": {"min": 0.0, "max": 120_000_000.0, "dtype": "int"},
            "Total Fwd Packets": {"min": 1.0, "max": 219759.0, "dtype": "int"},
            "Total Length of Fwd Packets": {"min": 0.0, "max": 12_900_000.0, "dtype": "int"},
            "Flow Bytes/s": {"min": 0.0, "max": 2_071_000_000.0, "dtype": "float"},
        },
        "derived_formulas": {
            "Flow Bytes/s": "(Total Length of Fwd Packets + Total Length of Bwd Packets) / (Flow Duration / 1e6)"
        },
    }
    return X_adv_scaled, X_orig_scaled, scaler, schema


def test_day2_project_adversarial_examples_contract() -> None:
    """Day-2 contract: 4-step projector restores immutables, rounds ints, clips bounds, and recomputes rates."""
    X_adv_scaled, X_orig_scaled, scaler, schema = _make_mini_frozen_fixture()
    X_proj_scaled = domain_constraints.project_adversarial_examples(
        X_adv_scaled, X_orig_scaled, scaler, schema
    )

    assert X_proj_scaled.shape == X_orig_scaled.shape
    assert X_proj_scaled.dtype == np.float32
    assert np.isfinite(X_proj_scaled).all()

    # Exact scaled-space preservation of immutable columns (including -1 sentinel).
    np.testing.assert_array_equal(X_proj_scaled[:, :2], X_orig_scaled.astype(np.float32)[:, :2])

    raw_orig = scaler.inverse_transform(X_orig_scaled)
    raw_proj = scaler.inverse_transform(X_proj_scaled)
    np.testing.assert_allclose(raw_proj[:, :2], raw_orig[:, :2], atol=1e-2)
    np.testing.assert_allclose(raw_proj[0, 2:5], [0.0, 4.0, 400.0], atol=0.1)
    # Flow Duration clamped to 0 -> divisor floored to 1 us -> 400 / 1e-6 = 4e8 bytes/s.
    np.testing.assert_allclose(raw_proj[0, 5], 400_000_000.0, rtol=1e-5)

    # Validation guards.
    unfrozen = copy.deepcopy(schema)
    unfrozen["frozen"] = False
    with pytest.raises(ValueError, match="frozen"):
        domain_constraints.project_adversarial_examples(X_adv_scaled, X_orig_scaled, scaler, unfrozen)

    with pytest.raises(ValueError, match="Shape mismatch"):
        domain_constraints.project_adversarial_examples(X_adv_scaled[:1], X_orig_scaled, scaler, schema)

    X_nan = X_adv_scaled.copy()
    X_nan[0, 2] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        domain_constraints.project_adversarial_examples(X_nan, X_orig_scaled, scaler, schema)


def test_day2_audit_realism_contract() -> None:
    """Day-2 contract: audit_realism flags unconstrained violations and passes projected samples."""
    X_adv_scaled, X_orig_scaled, scaler, schema = _make_mini_frozen_fixture()
    raw_report = realism_auditor.audit_realism(X_adv_scaled, X_orig_scaled, scaler, schema)
    assert raw_report["all_finite"] is True
    assert raw_report["overall_pass_rate"] == pytest.approx(0.5)
    assert raw_report["immutability"]["violating_rows"] == 1
    assert raw_report["sentinel_preservation"]["violating_rows"] == 1
    assert raw_report["non_negativity"]["violating_rows"] == 1
    assert raw_report["integer_consistency"]["violating_rows"] == 1
    assert raw_report["derived_rate_consistency"]["violating_rows"] == 1

    X_proj_scaled = domain_constraints.project_adversarial_examples(
        X_adv_scaled, X_orig_scaled, scaler, schema
    )
    proj_report = realism_auditor.audit_realism(X_proj_scaled, X_orig_scaled, scaler, schema)
    assert proj_report["overall_pass_rate"] == pytest.approx(1.0)
    assert proj_report["immutability"]["max_abs_drift"] == pytest.approx(0.0, abs=0.1)

    X_inf = X_adv_scaled.copy()
    X_inf[0, 0] = np.inf
    inf_report = realism_auditor.audit_realism(X_inf, X_orig_scaled, scaler, schema)
    assert inf_report["all_finite"] is False
    assert inf_report["overall_pass_rate"] == pytest.approx(0.5)


def test_day2_compute_raw_unit_deltas_contract() -> None:
    """Day-2 contract: compute_raw_unit_deltas translates scaled deltas into a raw-unit DataFrame."""
    X_adv_scaled, X_orig_scaled, scaler, schema = _make_mini_frozen_fixture()
    X_proj_scaled = domain_constraints.project_adversarial_examples(
        X_adv_scaled, X_orig_scaled, scaler, schema
    )
    deltas = realism_auditor.compute_raw_unit_deltas(X_proj_scaled, X_orig_scaled, scaler, schema)
    assert isinstance(deltas, pd.DataFrame)
    assert list(deltas["feature"]) == schema["ordered_features"]
    for col in (
        "category",
        "unit",
        "median_abs_delta",
        "p95_abs_delta",
        "max_abs_delta",
        "median_signed_delta",
        "scaler_std",
        "implied_eps_0_05",
        "implied_eps_0_10",
        "implied_eps_0_20",
    ):
        assert col in deltas.columns

    by_feat = deltas.set_index("feature")
    assert by_feat.loc["FIN Flag Count", "median_abs_delta"] == pytest.approx(0.0, abs=1e-6)
    assert by_feat.loc["Init_Win_bytes_backward", "median_abs_delta"] == pytest.approx(0.0, abs=1e-3)
    assert by_feat.loc["Total Fwd Packets", "median_abs_delta"] == pytest.approx(1.0, abs=1e-3)


def test_day2_full_68_feature_projection_and_audit_on_frozen_splits() -> None:
    """Validate 68-feature projection, realism audit, and delta table on real frozen splits."""
    scaler_path = config.CHECKPOINTS_DIR / "scaler.joblib"
    sample_path = config.FROZEN_SPLITS_DIR / "X_sample.npy"
    mal1k_path = config.FROZEN_SPLITS_DIR / "X_test_mal_1k.npy"
    if not (scaler_path.exists() and sample_path.exists() and mal1k_path.exists()):
        pytest.skip("Awaiting frozen splits and scaler.joblib.")

    scaler = joblib.load(scaler_path)
    schema = _load_draft_schema()
    cat_idx = domain_constraints.get_category_indices(schema["ordered_features"], schema)
    rng = np.random.default_rng(config.RANDOM_SEED)

    for arr_path in (sample_path, mal1k_path):
        X_orig = np.load(arr_path)
        X_uncon = (X_orig + rng.choice([-0.1, 0.1], size=X_orig.shape)).astype(np.float32)
        X_proj = domain_constraints.project_adversarial_examples(X_uncon, X_orig, scaler, schema)

        assert X_proj.shape == X_orig.shape
        assert X_proj.dtype == np.float32
        assert np.isfinite(X_proj).all()
        np.testing.assert_array_equal(X_proj[:, cat_idx["immutable"]], X_orig[:, cat_idx["immutable"]])

        uncon_report = realism_auditor.audit_realism(X_uncon, X_orig, scaler, schema)
        proj_report = realism_auditor.audit_realism(X_proj, X_orig, scaler, schema)
        assert uncon_report["overall_pass_rate"] == 0.0
        assert proj_report["overall_pass_rate"] == pytest.approx(1.0)

        deltas = realism_auditor.compute_raw_unit_deltas(X_proj, X_orig, scaler, schema)
        assert len(deltas) == 68
        by_feat = deltas.set_index("feature")
        assert by_feat.loc["Flow Duration", "median_abs_delta_ms"] > 0.0
        assert by_feat.loc["FIN Flag Count", "max_abs_delta"] == pytest.approx(0.0, abs=1e-6)


def test_day2_whitebox_projector_integration() -> None:
    """Verify Member 2's run_whitebox_attack integrates cleanly with M4's projector signature."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("art")
    from art.estimators.classification import PyTorchClassifier

    from attacks.whitebox_attacks import run_whitebox_attack

    scaler_path = config.CHECKPOINTS_DIR / "scaler.joblib"
    sample_path = config.FROZEN_SPLITS_DIR / "X_sample.npy"
    y_sample_path = config.FROZEN_SPLITS_DIR / "y_sample.npy"
    if not (scaler_path.exists() and sample_path.exists() and y_sample_path.exists()):
        pytest.skip("Awaiting frozen X_sample.npy, y_sample.npy, and scaler.joblib.")

    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    scaler = joblib.load(scaler_path)
    schema = _load_draft_schema()
    X_batch = np.load(sample_path)[:16]
    y_batch = np.load(y_sample_path)[:16]

    net = torch.nn.Sequential(
        torch.nn.Linear(68, 16),
        torch.nn.ReLU(),
        torch.nn.Linear(16, 2),
    )
    est = PyTorchClassifier(
        model=net,
        loss=torch.nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam(net.parameters(), lr=1e-3),
        input_shape=(68,),
        nb_classes=2,
    )

    def projector(x_adv: np.ndarray, x_orig: np.ndarray) -> np.ndarray:
        return domain_constraints.project_adversarial_examples(x_adv, x_orig, scaler, schema)

    X_adv_proj = run_whitebox_attack(
        est, X_batch, y_batch, method="pgd", epsilon=0.10, projector=projector
    )
    report = realism_auditor.audit_realism(X_adv_proj, X_batch, scaler, schema)
    assert X_adv_proj.shape == X_batch.shape
    assert np.isfinite(X_adv_proj).all()
    assert report["overall_pass_rate"] == pytest.approx(1.0)


def test_day3_audit_attacks_filename_parsing_and_alignment(tmp_path: Path) -> None:
    """Verify audit_attacks maps deepfool/zoo to mal1k TP indices and runs end-to-end."""
    from constraints import audit_attacks

    df_meta = audit_attacks.parse_attack_filename("ann_baseline_deepfool_constrained.npy")
    assert df_meta["model"] == "ann_baseline"
    assert df_meta["method"] == "deepfool"
    assert df_meta["epsilon"] is None
    assert df_meta["mode"] == "constrained"
    assert df_meta["subset"] == "mal1k"

    pgd_meta = audit_attacks.parse_attack_filename("cnn_baseline_pgd_eps0.10_unconstrained.npy")
    assert pgd_meta["model"] == "cnn_baseline"
    assert pgd_meta["method"] == "pgd"
    assert pgd_meta["epsilon"] == pytest.approx(0.10)
    assert pgd_meta["mode"] == "unconstrained"
    assert pgd_meta["subset"] == "test"

    # Build a self-contained mini splits/adv/schema/scaler directory.
    X_adv_s, X_orig_s, scaler, schema = _make_mini_frozen_fixture()
    splits_dir = tmp_path / "splits"
    adv_dir = tmp_path / "adv"
    splits_dir.mkdir()
    adv_dir.mkdir()
    scaler_path = tmp_path / "scaler.joblib"
    schema_path = tmp_path / "schema.json"
    joblib.dump(scaler, scaler_path)
    schema_path.write_text(json.dumps(schema), encoding="utf-8")

    np.save(splits_dir / "X_test.npy", X_orig_s.astype(np.float32))
    np.save(splits_dir / "y_test.npy", np.array([1, 1], dtype=np.int64))
    np.save(splits_dir / "X_test_mal_1k.npy", X_orig_s.astype(np.float32))
    np.save(splits_dir / "y_test_mal_1k.npy", np.array([1, 1], dtype=np.int64))

    np.save(adv_dir / "dummy_test_tp_idx.npy", np.array([0, 1], dtype=np.int64))
    np.save(adv_dir / "dummy_mal1k_tp_idx.npy", np.array([0, 1], dtype=np.int64))
    np.save(adv_dir / "dummy_pgd_eps0.10_unconstrained.npy", X_adv_s.astype(np.float32))
    X_proj = domain_constraints.project_adversarial_examples(X_adv_s, X_orig_s, scaler, schema)
    np.save(adv_dir / "dummy_deepfool_constrained.npy", X_proj.astype(np.float32))

    files = audit_attacks.discover_attack_files(adv_dir)
    assert [p.name for p in files] == [
        "dummy_deepfool_constrained.npy",
        "dummy_pgd_eps0.10_unconstrained.npy",
    ]

    summary_df, epsilon_df, full_report = audit_attacks.audit_attack_directory(
        adv_dir=adv_dir,
        splits_dir=splits_dir,
        scaler_path=scaler_path,
        schema_path=schema_path,
        compute_asr=False,
        key_features=("Flow Duration", "Total Fwd Packets", "Flow Bytes/s"),
    )
    assert full_report["n_attack_files"] == 2
    by_file = summary_df.set_index("attack_file")
    assert by_file.loc["dummy_deepfool_constrained.npy", "subset"] == "mal1k"
    assert by_file.loc["dummy_deepfool_constrained.npy", "overall_pass_rate"] == pytest.approx(1.0)
    assert by_file.loc["dummy_pgd_eps0.10_unconstrained.npy", "subset"] == "test"
    assert by_file.loc["dummy_pgd_eps0.10_unconstrained.npy", "overall_pass_rate"] == pytest.approx(0.5)
    assert len(epsilon_df) == 6


def test_day3_audit_attacks_sidecar_and_m3_helpers(tmp_path: Path) -> None:
    """Verify audit_attacks skips M3 helper suffixes and aligns sidecar *_orig.npy files."""
    from constraints import audit_attacks

    assert audit_attacks.parse_attack_filename("idsgan.npy")["subset"] == "val"
    assert audit_attacks.parse_attack_filename("surrogate_transfer.npy")["subset"] == "test"
    zoo_meta = audit_attacks.parse_attack_filename("zoo_ann.npy")
    assert zoo_meta["model"] == "ann_baseline"
    assert zoo_meta["subset"] == "mal1k"
    assert zoo_meta["mode"] == "blackbox_constrained"

    X_adv_s, X_orig_s, scaler, schema = _make_mini_frozen_fixture()
    splits_dir = tmp_path / "splits"
    adv_dir = tmp_path / "adv"
    splits_dir.mkdir()
    adv_dir.mkdir()
    scaler_path = tmp_path / "scaler.joblib"
    schema_path = tmp_path / "schema.json"
    joblib.dump(scaler, scaler_path)
    schema_path.write_text(json.dumps(schema), encoding="utf-8")

    X_proj = domain_constraints.project_adversarial_examples(X_adv_s, X_orig_s, scaler, schema)
    np.save(adv_dir / "idsgan.npy", X_proj.astype(np.float32))
    np.save(adv_dir / "idsgan_orig.npy", X_orig_s.astype(np.float32))
    np.save(adv_dir / "idsgan_y.npy", np.array([1, 1], dtype=np.int64))
    np.save(adv_dir / "idsgan_y_pred_clean.npy", np.array([1, 1], dtype=np.int64))
    np.save(adv_dir / "idsgan_y_pred_adv.npy", np.array([0, 1], dtype=np.int64))

    files = audit_attacks.discover_attack_files(adv_dir)
    assert [p.name for p in files] == ["idsgan.npy"]

    summary_df, _, full_report = audit_attacks.audit_attack_directory(
        adv_dir=adv_dir,
        splits_dir=splits_dir,
        scaler_path=scaler_path,
        schema_path=schema_path,
        compute_asr=False,
        key_features=("Flow Duration",),
    )
    assert full_report["n_attack_files"] == 1
    row = summary_df.set_index("attack_file").loc["idsgan.npy"]
    assert row["subset"] == "val"
    assert row["mode"] == "blackbox_constrained"
    assert row["overall_pass_rate"] == pytest.approx(1.0)
