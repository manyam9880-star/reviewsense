"""Integration with the existing ReviewSense backend (reviewsense_backend.py).

All model loading and prediction goes through the backend module, so the app
uses exactly the preprocessing, tokenizer and models produced by training.
This module only adds Streamlit caching and friendly error handling.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

from core import config

# The backend reads this variable when it is imported, so set it first.
os.environ["REVIEWSENSE_ARTIFACTS_DIR"] = str(config.ARTIFACTS_DIR)
for _path in (config.ARTIFACTS_DIR, config.APP_ROOT):   # APP_ROOT ends up first on sys.path
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

try:
    import reviewsense_backend as rs

    BACKEND_IMPORT_ERROR = None
except Exception as error:  # noqa: BLE001 - show any import problem in the UI
    rs = None
    BACKEND_IMPORT_ERROR = f"{type(error).__name__}: {error}"

ARTIFACTS = str(config.ARTIFACTS_DIR)

REQUIRED_ARTIFACTS = {
    "Preprocessing configuration": config.PREPROCESSING_DIR / "preprocessing_config.json",
    "Tokenizer": config.PREPROCESSING_DIR / "tokenizer.pkl",
    "Model metrics": config.RESULTS_DIR / "model_metrics.json",
    "Best model information": config.RESULTS_DIR / "best_model.json",
    **{f"{name} model": config.MODELS_DIR / f"{name.lower()}_model.keras" for name in config.MODEL_ORDER},
}


# --------------------------------------------------------------------------
# Artifact availability and model loading
# --------------------------------------------------------------------------
def missing_artifacts() -> list[str]:
    return [label for label, path in REQUIRED_ARTIFACTS.items() if not path.exists()]


def backend_available() -> bool:
    return rs is not None


@st.cache_resource(show_spinner="Loading the four trained models and the tokenizer ...")
def load_backend_resources() -> dict:
    """Load the tokenizer and every model once per server process.

    The backend keeps the loaded objects in its own cache, so later calls to
    predict_news() reuse them instead of reading the files again.
    """
    status = {"tokenizer": False, "models": {}, "errors": {}}
    if rs is None:
        status["errors"]["backend"] = BACKEND_IMPORT_ERROR or "reviewsense_backend.py not found"
        return status
    try:
        rs.load_tokenizer(ARTIFACTS)
        status["tokenizer"] = True
    except Exception as error:  # noqa: BLE001
        status["errors"]["tokenizer"] = f"{type(error).__name__}: {error}"
    for name in config.MODEL_ORDER:
        try:
            rs.load_model(name, ARTIFACTS)
            status["models"][name] = True
        except Exception as error:  # noqa: BLE001
            status["models"][name] = False
            status["errors"][name] = f"{type(error).__name__}: {error}"
    return status


def loaded_models() -> list[str]:
    status = load_backend_resources()
    return [name for name in config.MODEL_ORDER if status["models"].get(name)]


def system_status() -> dict:
    """Overall health shown in the header and the sidebar."""
    status = load_backend_resources()
    missing = missing_artifacts()
    ready = loaded_models()
    if rs is None:
        return {"level": "offline", "label": "Backend unavailable", "detail": BACKEND_IMPORT_ERROR}
    if status["tokenizer"] and len(ready) == len(config.MODEL_ORDER) and not missing:
        return {"level": "online", "label": "System Online", "detail": "All four models loaded"}
    if status["tokenizer"] and ready:
        return {"level": "warning", "label": f"Limited: {len(ready)}/4 models",
                "detail": "; ".join(f"{k}: {v}" for k, v in status["errors"].items())}
    return {"level": "offline", "label": "Models unavailable",
            "detail": "; ".join(f"{k}: {v}" for k, v in status["errors"].items()) or ", ".join(missing)}


# --------------------------------------------------------------------------
# Saved results (read through the backend where it offers a function)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read_json_file(path_str: str, modified: int):
    with open(path_str, "r", encoding="utf-8") as file:
        return json.load(file)


def read_json(path: Path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        return _read_json_file(str(path), path.stat().st_mtime_ns)
    except (OSError, json.JSONDecodeError):
        return None


def get_metrics() -> dict | None:
    if rs is None:
        return read_json(config.RESULTS_DIR / "model_metrics.json")
    try:
        return rs.get_model_metrics(artifacts_dir=ARTIFACTS)
    except Exception:  # noqa: BLE001
        return None


def get_test_metrics() -> dict:
    """{model_name: test-metric dict} for the models present in model_metrics.json."""
    metrics = get_metrics() or {}
    models = metrics.get("models", {})
    return {name: models[name]["test"] for name in config.MODEL_ORDER if name in models}


def get_best_model_info() -> dict | None:
    if rs is None:
        return read_json(config.RESULTS_DIR / "best_model.json")
    try:
        return rs.get_best_model(artifacts_dir=ARTIFACTS)
    except Exception:  # noqa: BLE001
        return None


def get_preprocessing_config() -> dict | None:
    if rs is None:
        return read_json(config.PREPROCESSING_DIR / "preprocessing_config.json")
    try:
        return rs.load_preprocessing_config(artifacts_dir=ARTIFACTS)
    except Exception:  # noqa: BLE001
        return None


def get_dataset_summary() -> dict | None:
    return read_json(config.RESULTS_DIR / "dataset_summary.json")


def get_training_histories() -> dict | None:
    return read_json(config.TRAINING_HISTORY_DIR / "all_training_histories.json")


def get_classification_reports() -> dict | None:
    return read_json(config.RESULTS_DIR / "classification_reports.json")


def graph_path(file_name: str, folder: Path | None = None) -> Path | None:
    path = (folder or config.GRAPHS_DIR) / file_name
    return path if path.exists() else None


# --------------------------------------------------------------------------
# Prediction (real models only)
# --------------------------------------------------------------------------
def predict(text: str, model_name: str | None = None) -> dict:
    """One prediction with the chosen model (None = best model)."""
    if rs is None:
        raise RuntimeError(BACKEND_IMPORT_ERROR or "Backend not available")
    return rs.predict_news(text, model_name=model_name, artifacts_dir=ARTIFACTS)


def predict_all(text: str) -> dict:
    """Predictions from every available model for the same article."""
    if rs is None:
        raise RuntimeError(BACKEND_IMPORT_ERROR or "Backend not available")
    return rs.predict_news_all_models(text, artifacts_dir=ARTIFACTS)


def preprocess(text: str) -> str:
    return rs.preprocess_text(text, artifacts_dir=ARTIFACTS)


def encode(clean_text: str):
    """Padded integer sequence exactly as the models receive it."""
    return rs.encode_texts([clean_text], artifacts_dir=ARTIFACTS)[0]


def vocabulary_lookup(clean_text: str, limit: int = 20) -> list[tuple[str, int]]:
    """(word, token id) pairs for the first words of a cleaned text."""
    tokenizer = rs.load_tokenizer(ARTIFACTS)
    words = clean_text.split()[:limit]
    # With an OOV token every word maps to exactly one id (unknown words -> OOV id).
    ids = tokenizer.texts_to_sequences([" ".join(words)])[0]
    return list(zip(words, ids))
