"""Unit tests for Member 3 black-box surrogate, ZOO, IDSGAN, ASR, and export.

Uses synthetic tensors and mocks. Does not load CIC-IDS2017 frozen splits.
These tests are intended for later execution (`pytest tests/test_blackbox_attacks.py`).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import config
from attacks.blackbox_attacks import (
    QueryCountingEstimator,
    ShadowSurrogateMLP,
    as_art_classifier,
    instrument_query_counter,
    query_count,
    build_mutable_mask,
    build_shadow_surrogate,
    evaluate_idsgan,
    evaluate_transfer_attack,
    evaluate_zoo_attack,
    export_adversarial_set,
    export_member3_suite,
    generate_idsgan_samples,
    generate_surrogate_adversarial_examples,
    invalid_sample_mask,
    load_idsgan,
    load_shadow_surrogate,
    predict_labels,
    run_zoo_attack,
    save_idsgan_checkpoint,
    save_shadow_surrogate_checkpoint,
    train_idsgan,
    train_shadow_surrogate,
    true_positive_malicious_mask,
)
from attacks.idsgan import (
    IDSGANCritic,
    IDSGANGenerator,
    assemble_generated_flows,
    detect_mode_collapse,
    gradient_penalty,
    schema_feature_groups,
)
from constraints.domain_constraints import load_feature_schema
from evaluation.master_benchmark import compute_tp_asr as bench_asr
from models.wrappers import SoftVotingEnsemble, TabularANN


def _tiny_xy(n: int = 32, d: int = 68, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = rng.integers(0, 2, size=(n,), dtype=np.int64)
    y[: max(n // 2, 1)] = 1
    return X, y


class _ConstDetector:
    def __init__(self, label: int) -> None:
        self.label = int(label)

    def fit(self, X: np.ndarray, y: np.ndarray) -> _ConstDetector:
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.label, dtype=np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = np.zeros((len(X), 2), dtype=np.float64)
        probs[:, self.label] = 1.0
        return probs


def test_surrogate_architecture_default_matches_tabular_ann() -> None:
    model = build_shadow_surrogate(input_dim=68)
    assert isinstance(model, TabularANN)
    x = torch.zeros(4, 68)
    out = model(x)
    assert out.shape == (4, 2)


def test_surrogate_architecture_configurable_hidden() -> None:
    model = build_shadow_surrogate(input_dim=68, hidden_dims=(32, 16, 8), dropout=0.1)
    assert isinstance(model, ShadowSurrogateMLP)
    out = model(torch.zeros(3, 68))
    assert out.shape == (3, 2)


def test_surrogate_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = ShadowSurrogateMLP(input_dim=8, hidden_dims=(4,), dropout=0.0)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.5)
    path = tmp_path / "surr.pt"
    save_shadow_surrogate_checkpoint(
        model, path, extra={"input_dim": 8, "num_classes": 2, "hidden_dims": [4], "dropout": 0.0}
    )
    loaded = load_shadow_surrogate(path, input_dim=8, hidden_dims=(4,), dropout=0.0)
    x = torch.ones(2, 8)
    assert torch.allclose(model(x), loaded(x))


def test_train_shadow_surrogate_uses_only_shadow_and_saves(tmp_path: Path) -> None:
    X_s, y_s = _tiny_xy(24, 68, seed=1)
    X_v, y_v = _tiny_xy(24, 68, seed=99)
    ckpt = tmp_path / "shadow_surrogate.pt"
    model = train_shadow_surrogate(
        X_s,
        y_s,
        X_v,
        y_v,
        epochs=1,
        batch_size=8,
        hidden_dims=(16, 8),
        dropout=0.0,
        checkpoint_path=ckpt,
        device="cpu",
        seed=0,
    )
    assert ckpt.is_file()
    logits = model(torch.from_numpy(X_s[:4]))
    assert logits.shape == (4, 2)
    meta = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["trained_on"] == "X_train_shadow only"
    assert meta["epochs"] == 1


def test_asr_true_positive_only_and_empty_m_tp() -> None:
    y_true = np.array([1, 1, 1, 0])
    y_clean = np.array([1, 1, 0, 0])
    y_adv = np.array([0, 1, 0, 0])
    assert bench_asr(y_true, y_clean, y_adv) == pytest.approx(0.5)
    assert bench_asr(np.array([1, 1]), np.array([0, 0]), np.array([0, 0])) == 0.0


def test_true_positive_mask_and_invalid_rows() -> None:
    det = _ConstDetector(1)
    X = np.ones((5, 4), dtype=np.float32)
    y = np.array([1, 1, 0, 1, 0])
    mask = true_positive_malicious_mask(det, X, y)
    assert mask.tolist() == [True, True, False, True, False]
    adv = X.copy()
    adv[1, 0] = np.nan
    inv = invalid_sample_mask(adv)
    assert inv.tolist() == [False, True, False, False, False]


def test_mutable_mask_preserves_immutables_from_schema() -> None:
    schema = load_feature_schema()
    mask = build_mutable_mask(schema, freeze_derived=True)
    groups = schema_feature_groups(schema)
    assert mask.shape == (68,)
    assert np.all(mask[groups["immutable"]] == 0.0)
    assert np.all(mask[groups["generated"]] == 1.0)
    assert np.all(mask[groups["derived"]] == 0.0)


def test_transfer_evaluation_separates_surrogate_and_target() -> None:
    X, y = _tiny_xy(10, 8, seed=2)
    y[:] = 1
    surr = _ConstDetector(0)
    target = _ConstDetector(1)
    X_adv = X + 0.01
    report = evaluate_transfer_attack(surr, {"always_attack": target}, X, y, X_adv)
    assert report["surrogate"]["asr"] == 0.0
    assert report["transfer"]["always_attack"]["asr"] == 0.0
    target_benign = _ConstDetector(0)
    report2 = evaluate_transfer_attack(surr, {"always_benign": target_benign}, X, y, X_adv)
    # Target predicts benign on both clean and adv => empty M_TP => ASR 0
    assert report2["transfer"]["always_benign"]["n_tp"] == 0
    assert report2["transfer"]["always_benign"]["asr"] == 0.0


def test_generate_surrogate_examples_empty_m_tp() -> None:
    X, y = _tiny_xy(8, 8, seed=3)
    y[:] = 0
    surr = TabularANN(8, 2)
    out = generate_surrogate_adversarial_examples(
        surr, X, y, apply_constraints=False, epsilon=0.1, method="fgsm"
    )
    assert out["n_tp"] == 0
    assert out["X_adv"].shape[0] == 0


def test_zoo_interface_mocked_and_shape_preserving() -> None:
    X, y = _tiny_xy(12, 8, seed=4)
    y[:] = 1
    est = _ConstDetector(1)
    fake_adv = X[:12] + 0.5

    class _FakeZoo:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def generate(self, x: np.ndarray, y: np.ndarray | None = None, mask: np.ndarray | None = None) -> np.ndarray:
            return np.asarray(x, dtype=np.float32) + 0.25

    with (
        patch("art.attacks.evasion.ZooAttack", _FakeZoo),
        patch("attacks.blackbox_attacks.as_art_classifier", lambda model, **k: model),
        patch("attacks.blackbox_attacks.true_positive_malicious_mask", lambda e, X_, y_: np.ones(len(X_), dtype=bool)),
        patch("attacks.blackbox_attacks.make_domain_projector", lambda **k: (lambda a, b: a)),
        patch("attacks.blackbox_attacks.build_mutable_mask", lambda *a, **k: np.ones(8, dtype=np.float32)),
    ):
        X_out = run_zoo_attack(est, X, y, max_iter=50, apply_constraints=False)
    assert X_out.shape == X.shape
    metrics = evaluate_zoo_attack(est, X, y, fake_adv, n_queries=10, elapsed_seconds=0.01, model_name="rf")
    assert metrics["n_queries"] == 10
    assert "asr" in metrics


def test_as_art_classifier_rejects_unsupported() -> None:
    with pytest.raises(TypeError, match="Unsupported model interface"):
        as_art_classifier(object())


def test_query_counter_tracks_rows() -> None:
    inner = _ConstDetector(1)
    counted = QueryCountingEstimator(inner)
    counted.predict(np.zeros((7, 3), dtype=np.float32))
    counted.predict(np.zeros((2, 3), dtype=np.float32))
    assert counted.n_queries == 9
    assert counted.n_predict_calls == 2


def test_instrument_query_counter_keeps_estimator_type() -> None:
    inner = _ConstDetector(1)
    patched = instrument_query_counter(inner)
    assert type(patched).__name__ == "_ConstDetector"
    patched.predict(np.zeros((4, 3), dtype=np.float32))
    assert query_count(patched) == 4
    unwrapped = as_art_classifier(QueryCountingEstimator(_ConstDetector(0)), input_shape=(3,))
    assert type(unwrapped).__name__ == "BlackBoxClassifier"
    assert unwrapped.predict(np.zeros((2, 3), dtype=np.float32)).shape == (2, 2)


def test_as_art_classifier_supports_rf_reentry_and_ensemble() -> None:
    rf = RandomForestClassifier(n_estimators=3, random_state=0)
    X, y = _tiny_xy(16, 8, seed=7)
    rf.fit(X, y)
    art_rf = as_art_classifier(rf, input_shape=(8,))
    art_rf_again = as_art_classifier(instrument_query_counter(art_rf), input_shape=(8,))
    assert art_rf_again is art_rf

    ens = SoftVotingEnsemble([("rf", rf), ("ann", TabularANN(8, 2))])
    art_ens = as_art_classifier(ens, input_shape=(8,))
    assert type(art_ens).__name__ == "BlackBoxClassifier"
    scores = art_ens.predict(X)
    assert scores.shape == (len(X), 2)


def test_idsgan_generator_and_critic_shapes() -> None:
    gen = IDSGANGenerator(noise_dim=4, n_immutable=3, n_generated=5, hidden_dims=(8,))
    crit = IDSGANCritic(n_features=10, hidden_dims=(8,))
    noise = torch.randn(6, 4)
    imm = torch.randn(6, 3)
    delta = gen(noise, imm)
    assert delta.shape == (6, 5)
    scores = crit(torch.randn(6, 10))
    assert scores.shape == (6, 1)


def test_wgan_gp_penalty_is_finite() -> None:
    critic = IDSGANCritic(n_features=6, hidden_dims=(8,))
    real = torch.randn(4, 6, requires_grad=False)
    fake = torch.randn(4, 6, requires_grad=True)
    gp = gradient_penalty(critic, real, fake, torch.device("cpu"))
    assert torch.isfinite(gp)
    assert gp.ndim == 0


def test_generator_edits_only_generated_indices() -> None:
    x = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    delta = torch.ones(2, 2)
    idx = np.array([1, 4])
    out = assemble_generated_flows(x, delta, idx, perturb_scale=0.5)
    assert torch.allclose(out[:, [0, 2, 3, 5]], x[:, [0, 2, 3, 5]])
    assert torch.allclose(out[:, idx], x[:, idx] + 0.5)


def test_mode_collapse_and_fail_safe_threshold() -> None:
    real = np.random.default_rng(0).normal(size=(20, 5))
    collapsed_gen = np.repeat(real[:1], 20, axis=0)
    idx = np.array([0, 1, 2])
    is_c, stats = detect_mode_collapse(real, collapsed_gen, idx, min_unique_ratio=0.1, min_std_ratio=0.05)
    assert is_c is True
    assert stats["unique_ratio"] < 0.1
    diverse = real + np.random.default_rng(1).normal(scale=1.0, size=real.shape)
    is_c2, _ = detect_mode_collapse(real, diverse, idx, 0.1, 0.05)
    assert is_c2 is False

    constant_delta = real + 0.10
    is_c3, stats3 = detect_mode_collapse(real, constant_delta, idx, 0.1, 0.05, perturb_scale=0.10)
    assert is_c3 is True
    assert stats3["delta_std_ratio"] < 0.05

    zero_delta = real.copy()
    is_c4, stats4 = detect_mode_collapse(real, zero_delta, idx, 0.1, 0.05, perturb_scale=0.10)
    assert is_c4 is True
    assert stats4["delta_std_ratio"] == 0.0

    # Healthy bounded perturbation on heavy-variance real features should not false-trigger.
    high_var_real = np.random.default_rng(2).normal(scale=10.0, size=(40, 5))
    bounded_delta = np.random.default_rng(3).uniform(-0.10, 0.10, size=high_var_real.shape)
    is_c5, stats5 = detect_mode_collapse(
        high_var_real, high_var_real + bounded_delta, idx, 0.1, 0.05, perturb_scale=0.10
    )
    assert is_c5 is False
    assert stats5["delta_std_ratio"] > 0.05


def test_evaluate_idsgan_fail_safe_marks_aborted(tmp_path: Path) -> None:
    schema = load_feature_schema()
    n = len(schema["ordered_features"])
    groups = schema_feature_groups(schema)
    gen = IDSGANGenerator(8, int(groups["immutable"].size), int(groups["generated"].size), hidden_dims=(16,))
    X = np.random.default_rng(0).normal(size=(12, n)).astype(np.float32)
    y = np.ones(12, dtype=np.int64)
    scaler = StandardScaler()
    scaler.fit(X)

    collapsed = np.repeat(X[:1], 12, axis=0)

    def _fake_generate(*args: object, **kwargs: object) -> np.ndarray:
        return collapsed.astype(np.float32)

    fake_audit = {
        "overall_pass_rate": 0.2,
        "immutability": {"pass_rate": 1.0},
        "bounds": {},
        "integer_consistency": {},
        "derived_rate_consistency": {},
        "non_negativity": {},
    }
    with (
        patch("attacks.blackbox_attacks.generate_idsgan_samples", _fake_generate),
        patch("attacks.blackbox_attacks.audit_realism", lambda *a, **k: fake_audit),
        patch("attacks.blackbox_attacks.load_frozen_scaler", lambda *a, **k: scaler),
    ):
        report = evaluate_idsgan(
            gen,
            X,
            y,
            schema=schema,
            scaler=scaler,
            abort_on_fail=True,
            realism_threshold=0.5,
        )
    assert report["failed"] is True
    assert report["status"] == "FAILED/ABORTED"
    assert report["X_gen"] is None
    assert "realism" in (report["fail_reason"] or "") or "mode collapse" in (report["fail_reason"] or "")
    assert "Surrogate Transfer" in report["recommendation"]


def test_idsgan_checkpoint_roundtrip(tmp_path: Path) -> None:
    schema = load_feature_schema()
    groups = schema_feature_groups(schema)
    gen = IDSGANGenerator(8, int(groups["immutable"].size), int(groups["generated"].size), hidden_dims=(16,))
    crit = IDSGANCritic(len(groups["ordered"]), hidden_dims=(16,))
    path = tmp_path / "idsgan.pt"
    save_idsgan_checkpoint(
        {
            "generator": gen,
            "critic": crit,
            "noise_dim": 8,
            "hidden_dims": [16],
            "perturb_scale": 0.1,
            "status": "trained",
        },
        path,
    )
    loaded = load_idsgan(path, schema=schema)
    assert isinstance(loaded["generator"], IDSGANGenerator)
    assert loaded["noise_dim"] == 8


def test_npy_export_and_metadata(tmp_path: Path) -> None:
    X = np.ones((3, 68), dtype=np.float32)
    paths = export_adversarial_set(
        X,
        name="surrogate_transfer",
        out_dir=tmp_path,
        metadata={"target_model": "ann", "asr": 0.4, "random_seed": 42},
    )
    loaded = np.load(paths["npy"])
    assert loaded.shape == (3, 68)
    meta = json.loads(Path(paths["meta"]).read_text(encoding="utf-8"))
    assert meta["attack_name"] == "surrogate_transfer"
    assert meta["n_samples"] == 3
    assert meta["target_model"] == "ann"
    assert "feature_constraint_validation" in meta
    assert "random_seed" in meta
    written = export_member3_suite(
        zoo_by_model={"rf": X, "ann": X},
        idsgan_adv=X,
        out_dir=tmp_path,
        idsgan_meta={"realism_pass_rate": 0.8, "status": "passed"},
    )
    assert (tmp_path / "zoo_rf.npy").is_file()
    assert (tmp_path / "idsgan.meta.json").is_file()
    assert "zoo_rf" in written


def test_soft_voting_ensemble_label_helper() -> None:
    rf = RandomForestClassifier(n_estimators=3, random_state=0)
    X, y = _tiny_xy(16, 8, seed=5)
    rf.fit(X, y)
    ens = SoftVotingEnsemble([("rf", rf)])
    pred = predict_labels(ens, X)
    assert pred.shape == (len(X),)
    assert set(np.unique(pred)).issubset({0, 1})


def test_train_idsgan_one_epoch_synthetic(tmp_path: Path) -> None:
    schema = load_feature_schema()
    n = len(schema["ordered_features"])
    X, y = _tiny_xy(40, n, seed=6)
    y[:] = 1
    surr = TabularANN(n, 2)
    scaler = StandardScaler()
    scaler.fit(X)
    ckpt = tmp_path / "idsgan.pt"
    bundle = train_idsgan(
        X,
        y,
        surr,
        schema,
        scaler=scaler,
        projector=lambda adv, orig: adv,
        epochs=1,
        batch_size=8,
        n_critic=1,
        noise_dim=4,
        hidden_dims=(16,),
        checkpoint_path=ckpt,
        device="cpu",
        seed=0,
    )
    assert ckpt.is_file()
    assert bundle["status"] == "trained"
    X_g = generate_idsgan_samples(
        bundle["generator"],
        X[:5],
        schema,
        projector=lambda adv, orig: adv,
        noise_dim=4,
        perturb_scale=bundle["perturb_scale"],
        seed=0,
        device="cpu",
    )
    assert X_g.shape == (5, n)


def test_transfer_attack_all_malicious_independent_tp_and_nan_quarantine() -> None:
    X, y = _tiny_xy(10, 8, seed=11)
    y[:6] = 1
    y[6:] = 0
    surr = _ConstDetector(0)  # predicts benign on everything -> M_TP(surr) empty
    rf_like = _ConstDetector(1)  # detects all 6 malicious samples

    def _fake_wb(*args: object, **kwargs: object) -> np.ndarray:
        x_in = np.asarray(args[1], dtype=np.float32)
        out = x_in.copy()
        out[0, 0] = np.nan
        return out

    with patch("attacks.whitebox_attacks.run_whitebox_attack", _fake_wb):
        bundle = generate_surrogate_adversarial_examples(
            TabularANN(8, 2),
            X,
            y,
            attack_all_malicious=True,
            apply_constraints=True,
            projector=lambda adv, orig: adv,
            mutable_mask=np.ones(8, dtype=np.float32),
            epsilon=0.1,
            method="fgsm",
        )
    assert bundle["n_tp"] == 6
    assert bundle["n_invalid"] == 1
    report = evaluate_transfer_attack(surr, {"rf_like": rf_like}, bundle["X_clean"], bundle["y"], bundle["X_adv"])
    assert report["surrogate"]["n_tp"] == 0
    assert report["transfer"]["rf_like"]["n_tp"] == 6
    assert report["n_invalid"] == 1


def test_evaluate_idsgan_preserves_checkpoint_history_and_export_suite(tmp_path: Path) -> None:
    schema = load_feature_schema()
    n = len(schema["ordered_features"])
    groups = schema_feature_groups(schema)
    gen = IDSGANGenerator(4, int(groups["immutable"].size), int(groups["generated"].size), hidden_dims=(8,))
    crit = IDSGANCritic(n, hidden_dims=(8,))
    ckpt = tmp_path / "idsgan.pt"
    save_idsgan_checkpoint(
        {
            "generator": gen,
            "critic": crit,
            "noise_dim": 4,
            "hidden_dims": [8],
            "perturb_scale": 0.1,
            "history": [{"epoch": 1, "critic_loss": 0.5, "generator_loss": -0.2}],
            "status": "trained",
        },
        ckpt,
    )
    X = np.random.default_rng(2).normal(size=(6, n)).astype(np.float32)
    y = np.ones(6, dtype=np.int64)
    scaler = StandardScaler().fit(X)
    fake_audit = {
        "overall_pass_rate": 0.9,
        "immutability": {"pass_rate": 1.0},
        "bounds": {},
        "integer_consistency": {},
        "derived_rate_consistency": {},
        "non_negativity": {},
    }
    with patch("attacks.blackbox_attacks.audit_realism", lambda *a, **k: fake_audit):
        evaluate_idsgan(
            gen,
            X,
            y,
            schema=schema,
            scaler=scaler,
            projector=lambda adv, orig: adv,
            noise_dim=4,
            checkpoint_path=ckpt,
            critic=crit,
        )
    loaded = load_idsgan(ckpt, schema=schema)
    assert len(loaded["history"]) == 1

    written = export_member3_suite(
        zoo_by_model={"rf": X},
        zoo_meta_by_model={"rf": {"y_pred_clean": y, "y_pred_adv": np.zeros(6, dtype=np.int64), "realism": fake_audit}},
        zoo_orig_by_model={"rf": X},
        out_dir=tmp_path,
    )
    assert "y_pred_clean" in written["zoo_rf"]
    assert "orig" in written["zoo_rf"]
    meta = json.loads(Path(written["zoo_rf"]["meta"]).read_text(encoding="utf-8"))
    assert meta["realism_pass_rate"] == pytest.approx(0.9)
