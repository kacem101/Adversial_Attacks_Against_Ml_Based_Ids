"""Offline, read-only CLI demo for defense day (Realism Before Robustness — NSCS).

Runs in <2 s per mode directly on frozen repository artifacts with zero `art` import,
no training, and no file writes.

Usage:
  .venv\\Scripts\\python.exe scripts\\demo_defense.py                 # interactive menu
  .venv\\Scripts\\python.exe scripts\\demo_defense.py --mode row      # DDoS TP row #24
  .venv\\Scripts\\python.exe scripts\\demo_defense.py --mode row --row 24 --list-flipped
  .venv\\Scripts\\python.exe scripts\\demo_defense.py --mode audit --attack fgsm_005
  .venv\\Scripts\\python.exe scripts\\demo_defense.py --mode family --family "SSH-Patator"
  .venv\\Scripts\\python.exe scripts\\demo_defense.py --mode all      # run all 3 demos
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from constraints.domain_constraints import (  # noqa: E402
    compute_expected_derived_features,
    load_feature_schema,
)
from constraints.realism_auditor import audit_realism  # noqa: E402

ADV_DIR = REPO_ROOT / "attacks" / "generated_adv"
SPLITS_DIR = REPO_ROOT / "data" / "frozen_splits"
RESULTS_DIR = REPO_ROOT / "evaluation" / "results"
CKPT_DIR = REPO_ROOT / "models" / "checkpoints"


class _TabularANN(nn.Module):
    """Exact mirror of models.wrappers.TabularANN (avoids importing ART during demo)."""

    def __init__(self, input_dim: int, num_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _Palette:
    def __init__(self, enabled: bool) -> None:
        self.ok = "\033[92m" if enabled else ""
        self.bad = "\033[91m" if enabled else ""
        self.teal = "\033[96m" if enabled else ""
        self.bold = "\033[1m" if enabled else ""
        self.dim = "\033[2m" if enabled else ""
        self.end = "\033[0m" if enabled else ""


def _clean_fam(name: str) -> str:
    return str(name).replace("\ufffd", "\u2013").strip()


def _wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return (max(0.0, ctr - rad), min(1.0, ctr + rad))


def _load_ann(input_dim: int) -> _TabularANN:
    model = _TabularANN(input_dim=input_dim, num_classes=2)
    state = torch.load(CKPT_DIR / "ann_baseline.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def _p_mal(model: _TabularANN, x_arr: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        logits = model(torch.from_numpy(np.asarray(x_arr, dtype=np.float32)))
        return torch.softmax(logits, dim=1).numpy()[:, 1]


def demo_row(row_idx: int, list_flipped: bool, pal: _Palette) -> None:
    """Demo 1: Single-flow inspector comparing Clean vs. Unconstrained vs. Projected FGSM."""
    schema = load_feature_schema(REPO_ROOT / "constraints" / "feature_schema.json")
    ordered = schema["ordered_features"]
    fidx = {n: i for i, n in enumerate(ordered)}
    scaler = joblib.load(CKPT_DIR / "scaler.joblib")

    tp_idx = np.load(ADV_DIR / "ann_baseline_test_tp_idx.npy")
    x_clean = np.load(SPLITS_DIR / "X_test.npy")[tp_idx]
    fam = np.load(SPLITS_DIR / "family_test.npy", allow_pickle=True)[tp_idx]
    x_unc = np.load(ADV_DIR / "ann_baseline_fgsm_eps0.05_unconstrained.npy")
    x_prj = np.load(ADV_DIR / "ann_baseline_fgsm_eps0.05_constrained.npy")

    ann = _load_ann(x_clean.shape[1])
    if list_flipped:
        raw_o = scaler.inverse_transform(x_clean.astype(np.float64))
        raw_u = scaler.inverse_transform(x_unc.astype(np.float64))
        pu_all = _p_mal(ann, x_unc)
        pp_all = _p_mal(ann, x_prj)
        cands = np.where(
            (raw_o[:, fidx["Flow Duration"]] > 10)
            & (raw_o[:, fidx["Flow Duration"]] < 500_000)
            & (raw_u[:, fidx["Flow Duration"]] < 0)
            & (raw_o[:, fidx["Total Fwd Packets"]] >= 2)
            & (pu_all >= 0.5)
            & (pp_all < 0.5)
        )[0]
        print(f"\n{pal.bold}Projection-flipped candidate rows (total={len(cands)}):{pal.end} {cands[:20].tolist()}")

    if not (0 <= row_idx < len(x_clean)):
        raise ValueError(f"--row must be in [0, {len(x_clean) - 1}], got {row_idx}")

    pc = float(_p_mal(ann, x_clean[row_idx : row_idx + 1])[0])
    pu = float(_p_mal(ann, x_unc[row_idx : row_idx + 1])[0])
    pp = float(_p_mal(ann, x_prj[row_idx : row_idx + 1])[0])
    ro = scaler.inverse_transform(x_clean[row_idx : row_idx + 1].astype(np.float64))[0]
    ru = scaler.inverse_transform(x_unc[row_idx : row_idx + 1].astype(np.float64))[0]
    rp = scaler.inverse_transform(x_prj[row_idx : row_idx + 1].astype(np.float64))[0]

    print(f"\n{pal.bold}=== DEMO 1: SINGLE-FLOW INSPECTOR (ANN baseline FGSM eps=0.05) ==={pal.end}")
    print(f"TP row index: {row_idx} / {len(x_clean) - 1}   |   Family: {pal.teal}{_clean_fam(fam[row_idx])}{pal.end}")
    print(f"{'Feature':<26} {'Role':<18} {'Clean':>14} {'Unconstrained':>16} {'Projected':>18}")
    print("-" * 96)
    cats = schema["categories"]
    for nm in [
        "SYN Flag Count",
        "Total Backward Packets",
        "Total Fwd Packets",
        "Flow Duration",
        "Fwd Header Length",
        "Flow Bytes/s",
        "Flow Packets/s",
        "Packet Length Mean",
    ]:
        i = fidx[nm]
        role = (
            "immutable" if nm in cats["immutable"]
            else "mutable_int" if nm in cats["mutable_integer"]
            else "mutable_cont" if nm in cats["mutable_continuous"]
            else "derived_rate"
        )
        u_col = pal.bad if (role == "immutable" and abs(ru[i] - ro[i]) > 1e-2) or (ru[i] < 0 and nm != "SYN Flag Count") else ""
        p_col = pal.bad if (nm in {"Flow Bytes/s", "Flow Packets/s"} and rp[i] > 1e6) else pal.ok
        print(
            f"{nm:<26} {role:<18} {ro[i]:>14,.2f} "
            f"{u_col}{ru[i]:>16,.2f}{pal.end if u_col else ''} "
            f"{p_col}{rp[i]:>18,.2f}{pal.end}"
        )
    print("-" * 96)
    u_lbl = f"{pu:.3f} (EVADED)" if pu < 0.5 else f"{pu:.3f} (caught)"
    p_lbl = f"{pal.bad}{pp:.3f} (EVADED){pal.end}" if pp < 0.5 else f"{pal.ok}{pp:.3f} (caught){pal.end}"
    p_width = 18 + len(pal.bad) + len(pal.end)
    print(f"{'ANN p(malicious)':<26} {'output':<18} {pc:>14.3f} {u_lbl:>16} {p_lbl:>{p_width}}")


def _strict_1e3_audit(x_arr: np.ndarray, scaler, schema: dict) -> tuple[float, int, str, float]:
    ordered = schema["ordered_features"]
    fidx = {n: i for i, n in enumerate(ordered)}
    raw = np.asarray(scaler.inverse_transform(np.asarray(x_arr, dtype=np.float64)), dtype=np.float64)
    exp_d = compute_expected_derived_features(raw, ordered, schema)
    bad = np.zeros(len(raw), dtype=bool)
    worst_f, worst_e = "", 0.0
    for nm, ev in exp_d.items():
        obs = raw[:, fidx[nm]]
        denom = np.maximum(np.maximum(np.abs(obs), np.abs(ev)), 1.0)
        rel = np.abs(obs - ev) / denom
        if float(rel.max()) > worst_e:
            worst_e, worst_f = float(rel.max()), nm
        bad |= rel > 1e-3
    return float((~bad).mean()), int(bad.sum()), worst_f, worst_e


def demo_audit(attack: str, pal: _Palette) -> None:
    """Demo 2: Live schema auditor comparing Unconstrained vs. f32-aware vs. Strict 1e-3."""
    schema = load_feature_schema(REPO_ROOT / "constraints" / "feature_schema.json")
    scaler = joblib.load(CKPT_DIR / "scaler.joblib")

    specs = {
        "fgsm_005": (
            "ANN FGSM eps=0.05",
            SPLITS_DIR / "X_test.npy",
            ADV_DIR / "ann_baseline_test_tp_idx.npy",
            ADV_DIR / "ann_baseline_fgsm_eps0.05_unconstrained.npy",
            ADV_DIR / "ann_baseline_fgsm_eps0.05_constrained.npy",
        ),
        "pgd_020": (
            "ANN PGD-20 eps=0.20",
            SPLITS_DIR / "X_test.npy",
            ADV_DIR / "ann_baseline_test_tp_idx.npy",
            ADV_DIR / "ann_baseline_pgd_eps0.20_unconstrained.npy",
            ADV_DIR / "ann_baseline_pgd_eps0.20_constrained.npy",
        ),
        "idsgan": (
            "IDSGAN (X_val malicious)",
            ADV_DIR / "idsgan_orig.npy",
            None,
            None,
            ADV_DIR / "idsgan.npy",
        ),
    }
    title, orig_p, idx_p, unc_p, prj_p = specs[attack]
    x_orig = np.load(orig_p)
    if idx_p is not None:
        x_orig = x_orig[np.load(idx_p)]
    x_prj = np.load(prj_p)

    print(f"\n{pal.bold}=== DEMO 2: LIVE AUDITOR VS. STRICT 1e-3 ({title}) ==={pal.end}")
    print(f"Rows audited: {len(x_prj):,}\n")
    if unc_p is not None:
        x_unc = np.load(unc_p)
        r_u = audit_realism(x_unc, x_orig, scaler, schema, tol=1e-3)
        print(
            f"  [1] Unconstrained (f32-aware tol) : {pal.bad}{r_u['overall_pass_rate']*100:6.2f}% pass{pal.end}  "
            f"(immut={r_u['immutability']['violating_rows']:,}, int={r_u['integer_consistency']['violating_rows']:,}, "
            f"rate={r_u['derived_rate_consistency']['violating_rows']:,})"
        )
    r_p = audit_realism(x_prj, x_orig, scaler, schema, tol=1e-3)
    print(
        f"  [2] Projected (f32-aware tol)     : {pal.ok}{r_p['overall_pass_rate']*100:6.2f}% pass{pal.end}  "
        f"(immut={r_p['immutability']['violating_rows']:,}, int={r_p['integer_consistency']['violating_rows']:,}, "
        f"rate={r_p['derived_rate_consistency']['violating_rows']:,})"
    )
    s_pass, s_fail, w_feat, w_err = _strict_1e3_audit(x_prj, scaler, schema)
    print(
        f"  [3] Projected (STRICT naive 1e-3) : {pal.bad}{s_pass*100:6.2f}% pass{pal.end}  "
        f"({s_fail:,} rows fail; max rel. err. = {w_err*100:.2f}% on {w_feat})"
    )
    print(f"\n  {pal.dim}Why [2] != [3]: float32 StandardScaler floor 2*eps_f32*std = 6.34 B/s on Flow Bytes/s.{pal.end}")


def demo_family(family_query: str, pal: _Palette) -> None:
    """Demo 3: Jury-picked attack-family lookup with Wilson 95% CIs & adaptive ASR."""
    fm = pd.read_csv(RESULTS_DIR / "master_family_metrics.csv")
    fm["fc"] = fm["family"].apply(_clean_fam)
    ad = pd.read_csv(RESULTS_DIR / "master_asr_adaptive.csv")
    ad["fc"] = ad["family"].apply(_clean_fam)

    fams = sorted(f for f in fm["fc"].unique() if f != "BENIGN")
    match = [f for f in fams if family_query.lower() in f.lower()]
    if not match:
        print(f"{pal.bad}No family matching '{family_query}'. Available:{pal.end} {', '.join(fams)}")
        return
    fam_name = match[0]
    print(f"\n{pal.bold}=== DEMO 3: FAMILY DRILLDOWN — {fam_name} ==={pal.end}")
    print(f"{'Model':<22} {'TP / n':>12} {'Clean Recall':>14} {'95% Wilson CI':>20} {'Adapt. IL ASR (eps=0.20)':>26}")
    print("-" * 98)
    for mk in ("rf_adv", "ensemble_baseline", "ensemble_hardened"):
        r = fm[(fm["model"] == mk) & (fm["fc"] == fam_name)].iloc[0]
        k, n = int(r["attack_detected_tp"]), int(r["attack_rows"])
        lo, hi = _wilson(k, n)
        ad_sub = ad[(ad["model"] == mk) & (ad["fc"] == fam_name) & (ad["attack_file"].str.contains("eps0.20_adaptive_inloop"))]
        if not ad_sub.empty:
            nt = int(ad_sub["n_tp_family"].iloc[0])
            kt = int(round(float(ad_sub["asr_tp_only"].iloc[0]) * nt))
            alo, ahi = _wilson(kt, nt)
            asr_s = f"{ad_sub['asr_tp_only'].iloc[0]*100:5.1f}% ({kt}/{nt}) [{alo*100:.0f}-{ahi*100:.0f}%]"
        else:
            asr_s = "not run (non-diff./base)"
        col = pal.bad if (mk == "ensemble_hardened" and (k / n) < 0.75) else (pal.ok if (k / n) >= 0.95 else pal.teal)
        print(f"{mk:<22} {f'{k}/{n}':>12} {col}{k/n*100:>13.2f}%{pal.end} {f'[{lo*100:.1f}%, {hi*100:.1f}%]':>20} {asr_s:>26}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline NSCS ML-NIDS defense-day CLI demo (read-only).")
    ap.add_argument("--mode", choices=["menu", "row", "audit", "family", "all"], default="menu")
    ap.add_argument("--row", type=int, default=24, help="TP index for --mode row (default: 24, DDoS)")
    ap.add_argument("--list-flipped", action="store_true", help="Print first 20 projection-flipped candidate rows")
    ap.add_argument("--attack", choices=["fgsm_005", "pgd_020", "idsgan"], default="fgsm_005")
    ap.add_argument("--family", type=str, default="SSH-Patator")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args()
    pal = _Palette(enabled=not args.no_color)

    if args.mode == "row":
        demo_row(args.row, args.list_flipped, pal)
    elif args.mode == "audit":
        demo_audit(args.attack, pal)
    elif args.mode == "family":
        demo_family(args.family, pal)
    elif args.mode == "all":
        demo_row(args.row, True, pal)
        demo_audit("fgsm_005", pal)
        demo_audit("pgd_020", pal)
        demo_family("SSH-Patator", pal)
        demo_family("FTP-Patator", pal)
        demo_family("Bot", pal)
    else:
        print(f"\n{pal.bold}Realism Before Robustness — NSCS Offline Defense Demo{pal.end}")
        print("  1) Single-flow inspector (Clean vs. Unconstrained vs. Projected, row #24)")
        print("  2) Live auditor trap (Unconstrained vs. f32-aware vs. Strict 1e-3)")
        print("  3) Attack-family drilldown (Recall, Wilson 95% CI, Adaptive ASR)")
        print("  q) Quit")
        choice = input("Select [1/2/3/q]: ").strip().lower()
        if choice == "1":
            raw = input("TP row index [Enter = 24]: ").strip()
            demo_row(int(raw) if raw else 24, True, pal)
        elif choice == "2":
            atk = input("Attack [fgsm_005/pgd_020/idsgan, Enter = fgsm_005]: ").strip() or "fgsm_005"
            demo_audit(atk if atk in {"fgsm_005", "pgd_020", "idsgan"} else "fgsm_005", pal)
        elif choice == "3":
            fq = input("Family name [Enter = SSH-Patator]: ").strip() or "SSH-Patator"
            demo_family(fq, pal)


if __name__ == "__main__":
    main()
