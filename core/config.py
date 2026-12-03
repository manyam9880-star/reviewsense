"""Paths, constants and static descriptions shared by the whole app."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# --------------------------------------------------------------------------
# Paths (all can be overridden with environment variables)
# --------------------------------------------------------------------------
APP_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(
    os.environ.get("REVIEWSENSE_ARTIFACTS_DIR", APP_ROOT / "ReviewSense_Artifacts")
).resolve()
DB_PATH = Path(
    os.environ.get("REVIEWSENSE_DB_PATH", APP_ROOT / "database" / "reviewsense.db")
).resolve()
ASSETS_DIR = APP_ROOT / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"
CSS_PATH = ASSETS_DIR / "style.css"

MODELS_DIR = ARTIFACTS_DIR / "models"
PREPROCESSING_DIR = ARTIFACTS_DIR / "preprocessing"
RESULTS_DIR = ARTIFACTS_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"
CONFUSION_DIR = RESULTS_DIR / "confusion_matrices"
TRAINING_HISTORY_DIR = RESULTS_DIR / "training_histories"


# --------------------------------------------------------------------------
# Time zone used to display analysis times (stored internally in UTC)
# --------------------------------------------------------------------------
def _display_timezone():
    name = os.environ.get("REVIEWSENSE_TIMEZONE", "").strip()
    if name:
        try:
            return ZoneInfo(name), name
        except ZoneInfoNotFoundError:
            pass
    local_tz = datetime.now().astimezone().tzinfo
    return local_tz, str(local_tz)


DISPLAY_TZ, DISPLAY_TZ_NAME = _display_timezone()

# --------------------------------------------------------------------------
# Input limits for the analyzer
# --------------------------------------------------------------------------
MIN_CHARS = 20
MIN_WORDS = 3
MAX_CHARS = 30_000
SHORT_TEXT_WORDS = 40          # below this (after cleaning) we warn that results are less reliable
MAX_STORED_CHARS = 20_000      # longest article text kept in the history database

# --------------------------------------------------------------------------
# Navigation: (key, label, Material icon)
# --------------------------------------------------------------------------
PAGES = [
    ("overview", "Overview", "home"),
    ("analyzer", "AI News Analyzer", "search"),
    ("models", "Model Intelligence", "layers"),
    ("history", "Analysis History", "history"),
    ("dataset", "Dataset Explorer", "database"),
    ("how", "How It Works", "account_tree"),
    ("about", "About Project", "info"),
]

# --------------------------------------------------------------------------
# Models, metrics and colours
# --------------------------------------------------------------------------
MODEL_ORDER = ("RNN", "LSTM", "GRU", "BiRNN")

MODEL_COLORS = {"RNN": "#38bdf8", "LSTM": "#a78bfa", "GRU": "#2dd4bf", "BiRNN": "#f472b6"}

LABEL_COLORS = {"REAL": "#22c55e", "FAKE": "#f43f5e"}

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1_score": "F1-score",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
}
METRIC_COLORS = {
    "accuracy": "#38bdf8",
    "precision": "#a78bfa",
    "recall": "#2dd4bf",
    "f1_score": "#f472b6",
    "roc_auc": "#fbbf24",
    "pr_auc": "#818cf8",
}
METRIC_ICONS = {
    "accuracy": "target",
    "precision": "my_location",
    "recall": "autorenew",
    "f1_score": "stacks",
    "roc_auc": "monitoring",
    "pr_auc": "bar_chart",
}
METRIC_HELP = {
    "accuracy": "Share of all test articles classified correctly.",
    "precision": "Of the articles flagged FAKE, the share that really were fake.",
    "recall": "Of all fake articles, the share the model caught.",
    "f1_score": "Harmonic mean of precision and recall (FAKE = positive class).",
    "roc_auc": "How well the predicted probabilities separate REAL from FAKE across all thresholds.",
    "pr_auc": "Area under the precision-recall curve (average precision).",
}

MODEL_INFO = {
    "RNN": {
        "full_name": "Recurrent Neural Network",
        "layer": "SimpleRNN (64 units)",
        "icon": "timeline",
        "summary": "Reads the article one word at a time and carries a single hidden state forward, "
                   "like a short-term memory.",
        "strength": "Simple, small and a clear baseline for sequence models.",
        "weakness": "Struggles to remember words from early in long texts (vanishing gradients).",
    },
    "LSTM": {
        "full_name": "Long Short-Term Memory",
        "layer": "LSTM (64 units)",
        "icon": "memory",
        "summary": "Adds a cell state with input, forget and output gates that learn what to keep "
                   "and what to discard.",
        "strength": "Keeps useful information across long articles.",
        "weakness": "More parameters and computation per step than a SimpleRNN or GRU.",
    },
    "GRU": {
        "full_name": "Gated Recurrent Unit",
        "layer": "GRU (64 units)",
        "icon": "bolt",
        "summary": "A lighter gated network that merges the LSTM gates into an update gate and a "
                   "reset gate.",
        "strength": "Trains fast and often matches LSTM accuracy.",
        "weakness": "Slightly less flexible memory control than LSTM.",
    },
    "BiRNN": {
        "full_name": "Bidirectional Recurrent Neural Network",
        "layer": "Bidirectional SimpleRNN (64 + 64 units)",
        "icon": "swap_horiz",
        "summary": "Runs one SimpleRNN forward and another backward over the article and joins "
                   "their outputs.",
        "strength": "Every decision can use context from both directions.",
        "weakness": "Still limited by SimpleRNN memory; twice the recurrent computation.",
    },
}
