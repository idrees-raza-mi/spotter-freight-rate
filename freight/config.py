"""Paths and fixed settings. Change things here, not inside the code."""
from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TRAIN_FILE = DATA_DIR / "train_test.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
TEMPLATE_FILE = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_FILE = DATA_DIR / "december_chart_inputs.csv"

PREDICTIONS_FILE = ROOT / "validation_predictions.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_FILE = REPORTS_DIR / "metrics.json"

SEED = 42

# Time split that copies the real task: the real validation set is the
# 2 months after training, so the test set is the last 2 training months.
TEST_START = "2025-09-01"

# A training row is an outlier when its rate per mile is more than 1.5x
# (or less than 1/1.5) of the typical rate per mile for its distance band
# and equipment. Normal rows sit within about +/-15% of that, so 1.5x is a
# very safe gap.
OUTLIER_FACTOR = 1.5
OUTLIER_LOG_LIMIT = math.log(OUTLIER_FACTOR)
DISTANCE_BANDS = [0, 150, 250, 400, 600, 900, 1300, 1800, 2500, 10_000]

EQUIPMENT_TYPES = ["Dry Van", "Flatbed", "Reefer"]

# Target encoding: 5 folds for training rows, smoothing of 5 loads.
ENCODING_FOLDS = 5
ENCODING_SMOOTHING = 5.0

# LightGBM settings. Small and fixed, chosen once, not tuned to the test set.
LGBM_PARAMS = dict(
    objective="regression",
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=SEED,
    n_jobs=4,
    deterministic=True,
    force_row_wise=True,
    verbose=-1,
)
