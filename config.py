"""Centralized configuration for paths, splits, seeds, and attack budgets."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
FROZEN_SPLITS_DIR = DATA_DIR / "frozen_splits"

MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"

CONSTRAINTS_DIR = PROJECT_ROOT / "constraints"
FEATURE_SCHEMA_PATH = CONSTRAINTS_DIR / "feature_schema.json"

ATTACKS_DIR = PROJECT_ROOT / "attacks"
GENERATED_ADV_DIR = ATTACKS_DIR / "generated_adv"

DEFENSES_DIR = PROJECT_ROOT / "defenses"
HARDENED_MODELS_DIR = DEFENSES_DIR / "hardened_models"

EVALUATION_DIR = PROJECT_ROOT / "evaluation"
RESULTS_DIR = EVALUATION_DIR / "results"

# Reproducibility
RANDOM_SEED = 42

# Leakage-free split fractions (sum = 1.0; shadow = 20% of 70% training pool)
SPLIT_RATIOS = {
    "train_main": 0.56,
    "train_shadow": 0.14,
    "val": 0.15,
    "test": 0.15,
}

# Fixed evaluation/smoke subset sizes
SAMPLE_SIZE = 2000
TEST_MAL_SUBSET_SIZE = 1000

# Scaled-space perturbation budgets
EPSILONS = [0.05, 0.10, 0.20]

# Primary binary classification labels
CLASS_NAMES = {
    0: "Benign",
    1: "Attack",
}

# Secondary per-attack-family reporting buckets for CIC-IDS2017
ATTACK_FAMILIES = [
    "DoS/DDoS",
    "PortScan",
    "Brute Force",
    "Web/Botnet",
]

# Member 3 (black-box) checkpoint and fail-safe defaults
SHADOW_SURROGATE_CKPT = CHECKPOINTS_DIR / "shadow_surrogate.pt"
IDSGAN_CKPT = CHECKPOINTS_DIR / "idsgan.pt"
IDSGAN_REALISM_FAIL_THRESHOLD = 0.50
IDSGAN_MIN_UNIQUE_RATIO = 0.10
IDSGAN_MIN_STD_RATIO = 0.05
# Fallback scaled-space ART clip bounds (Member 1 baseline_metadata.json).
DEFAULT_CLIP_VALUES = (-857.9366455078125, 1023.1686401367188)
