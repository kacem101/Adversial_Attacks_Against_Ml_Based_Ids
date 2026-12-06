"""Master benchmarking suite enforcing TP-only ASR and per-attack-family reporting.

Owner: Member 5 (Inoculation, Restricted Defense & Benchmark Lead).
"""

from __future__ import annotations

import argparse

import numpy as np


def compute_tp_asr(
    y_true: np.ndarray,
    y_pred_clean: np.ndarray,
    y_pred_adv: np.ndarray,
) -> float:
    """Compute Attack Success Rate strictly over true-positive malicious test samples."""
    tp_mask = (y_true == 1) & (y_pred_clean == 1)
    tp_count = int(np.sum(tp_mask))
    if tp_count == 0:
        return 0.0
    evaded = int(np.sum(y_pred_adv[tp_mask] == 0))
    return float(evaded / tp_count)


def evaluate_model_suite(eval_only: bool = False) -> None:
    """Evaluate all baseline and defended checkpoints across clean and adversarial suites."""
    raise NotImplementedError("Member 5: implement full benchmark table and figure export.")


def main() -> None:
    """CLI entrypoint supporting Day 7 clean-clone verification (`--eval-only`)."""
    parser = argparse.ArgumentParser(description="Run master ML-IDS adversarial benchmark.")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluate frozen checkpoints and adversarial .npy sets without retraining.",
    )
    args = parser.parse_args()
    evaluate_model_suite(eval_only=args.eval_only)


if __name__ == "__main__":
    main()
