"""
ReviewSense backend utilities
=============================

This file is written by ReviewSense_Backend.ipynb and is shipped inside the
ReviewSense_Artifacts/ folder. The training notebook and the Streamlit frontend
import the SAME functions from here, so an article is cleaned and encoded in
exactly the same way during training and during prediction.

Label convention used everywhere:
    0 -> REAL news
    1 -> FAKE news
Every model ends with one sigmoid neuron, so its output is the probability
that the article is FAKE.

Typical use in Streamlit:

    import reviewsense_backend as rs
    result = rs.predict_news(article_text)                    # best model
    result = rs.predict_news(article_text, model_name="GRU")  # chosen model
"""

from __future__ import annotations

import html
import json
import os
import pickle
import re
from pathlib import Path

import numpy as np

# Folder that holds models/, preprocessing/ and results/.
# By default it is the folder this file lives in. It can be overridden with the
# REVIEWSENSE_ARTIFACTS_DIR environment variable or the artifacts_dir argument.
ARTIFACTS_DIR = Path(
    os.environ.get("REVIEWSENSE_ARTIFACTS_DIR", Path(__file__).resolve().parent)
).resolve()

LABEL_MAP = {0: "REAL", 1: "FAKE"}
MODEL_NAMES = ("RNN", "LSTM", "GRU", "BiRNN")
MODEL_FILES = {
    "RNN": "rnn_model.keras",
    "LSTM": "lstm_model.keras",
    "GRU": "gru_model.keras",
    "BiRNN": "birnn_model.keras",
}
_MODEL_ALIASES = {
    "rnn": "RNN",
    "simplernn": "RNN",
    "lstm": "LSTM",
    "gru": "GRU",
    "birnn": "BiRNN",
    "bidirectional": "BiRNN",
    "bidirectionalrnn": "BiRNN",
    "bidirectionalsimplernn": "BiRNN",
}

# Negation words carry meaning ("not true"), so they are kept even though
# NLTK lists them as stopwords.
NEGATION_WORDS = frozenset({"no", "not", "nor"})
DEFAULT_MIN_TOKEN_LENGTH = 2
DEFAULT_THRESHOLD = 0.5

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S*|\bbit\.ly/\S*")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_HANDLE_RE = re.compile(r"@\w+")
_NEGATION_CONTRACTION_RE = re.compile(r"n['’]t\b")
# ISOT real articles almost all start with "CITY (Reuters) -". Leaving the
# dateline in lets a model "cheat" by spotting the news agency instead of reading
# the content, so it is removed.
_DATELINE_RE = re.compile(r"\b[A-Z][A-Z ,/'\-]{1,40}\s*\(\s*Reuters\s*\)\s*[-\u2013\u2014]?\s*")
_REUTERS_RE = re.compile(r"\(\s*reuters\s*\)|\breuters\b")
_NON_LETTER_RE = re.compile(r"[^a-z\s]")

_CACHE: dict = {}
_WORD_TOKENIZER = None


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _base_dir(artifacts_dir=None) -> Path:
    return Path(artifacts_dir).resolve() if artifacts_dir else ARTIFACTS_DIR


def _read_json(path: Path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _read_pickle(path: Path):
    with open(path, "rb") as file:
        return pickle.load(file)


def _cached_load(path, loader):
    """Load a file once and reuse it, reloading automatically if the file changes."""
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Required artifact not found: {path}")
    stamp = path.stat().st_mtime_ns
    entry = _CACHE.get(str(path))
    if entry is None or entry[0] != stamp:
        _CACHE[str(path)] = (stamp, loader(path))
    return _CACHE[str(path)][1]


def clear_cache() -> None:
    """Forget every cached config, tokenizer and model."""
    _CACHE.clear()


def normalize_model_name(model_name: str) -> str:
    """Turn 'gru', 'Bi-RNN', 'bidirectional' ... into RNN / LSTM / GRU / BiRNN."""
    key = re.sub(r"[\s_\-]", "", str(model_name).lower())
    if key not in _MODEL_ALIASES:
        raise ValueError(f"Unknown model '{model_name}'. Choose one of: {', '.join(MODEL_NAMES)}")
    return _MODEL_ALIASES[key]


# --------------------------------------------------------------------------
# Configuration and stopwords
# --------------------------------------------------------------------------
def load_preprocessing_config(artifacts_dir=None) -> dict:
    path = _base_dir(artifacts_dir) / "preprocessing" / "preprocessing_config.json"
    return dict(_cached_load(path, _read_json))


def build_default_stopwords(keep=NEGATION_WORDS, return_source=False):
    """English stopwords from NLTK (scikit-learn's list if NLTK is unavailable)."""
    try:
        import nltk
        from nltk.corpus import stopwords

        try:
            words = stopwords.words("english")
        except LookupError:
            nltk.download("stopwords", quiet=True)
            words = stopwords.words("english")
        source = "nltk"
    except Exception:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        words = list(ENGLISH_STOP_WORDS)
        source = "scikit-learn (NLTK stopwords unavailable)"
    result = frozenset(w.lower() for w in words) - set(keep)
    return (result, source) if return_source else result


def get_stopwords(artifacts_dir=None) -> frozenset:
    """The exact stopword list used in training (saved in preprocessing_config.json)."""
    try:
        config = load_preprocessing_config(artifacts_dir)
        if config.get("stopwords"):
            return frozenset(config["stopwords"])
    except FileNotFoundError:
        pass
    return build_default_stopwords()


def _word_tokenize(text: str) -> list:
    global _WORD_TOKENIZER
    if _WORD_TOKENIZER is None:
        try:
            from nltk.tokenize import RegexpTokenizer

            _WORD_TOKENIZER = RegexpTokenizer(r"[a-z]+")
        except Exception:
            _WORD_TOKENIZER = False
    if _WORD_TOKENIZER:
        return _WORD_TOKENIZER.tokenize(text)
    # Same rule without NLTK: runs of letters a-z.
    return re.findall(r"[a-z]+", text)


# --------------------------------------------------------------------------
# Text preprocessing
# --------------------------------------------------------------------------
def preprocess_text(text, stop_words=None, min_token_length=None, artifacts_dir=None) -> str:
    """Clean one news article exactly as during training.

    Steps: decode HTML entities -> remove HTML tags -> remove 'CITY (Reuters) -'
    dateline -> lowercase -> remove URLs,
    e-mails and @handles -> expand n't to not -> remove leftover 'Reuters' ->
    keep letters only -> tokenize -> drop stopwords and 1-letter tokens -> join
    with single spaces (this also removes extra whitespace).
    """
    if text is None:
        return ""
    if isinstance(text, float) and np.isnan(text):
        return ""
    text = str(text)

    if stop_words is None:
        stop_words = get_stopwords(artifacts_dir)
    if min_token_length is None:
        try:
            min_token_length = load_preprocessing_config(artifacts_dir).get(
                "min_token_length", DEFAULT_MIN_TOKEN_LENGTH
            )
        except FileNotFoundError:
            min_token_length = DEFAULT_MIN_TOKEN_LENGTH

    text = html.unescape(text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _DATELINE_RE.sub(" ", text)
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _HANDLE_RE.sub(" ", text)
    text = _NEGATION_CONTRACTION_RE.sub(" not", text)
    text = _REUTERS_RE.sub(" ", text)
    text = _NON_LETTER_RE.sub(" ", text)

    tokens = _word_tokenize(text)
    tokens = [t for t in tokens if len(t) >= min_token_length and t not in stop_words]
    return " ".join(tokens)


# --------------------------------------------------------------------------
# Tokenizer and sequences
# --------------------------------------------------------------------------
def _tokenizer_from_json_file(path: Path):
    try:
        from tensorflow.keras.preprocessing.text import tokenizer_from_json
    except ImportError:
        from tf_keras.preprocessing.text import tokenizer_from_json
    return tokenizer_from_json(Path(path).read_text(encoding="utf-8"))


def load_tokenizer(artifacts_dir=None):
    """Load the Keras Tokenizer fitted on the training data."""
    folder = _base_dir(artifacts_dir) / "preprocessing"
    try:
        return _cached_load(folder / "tokenizer.pkl", _read_pickle)
    except FileNotFoundError:
        raise
    except Exception as pickle_error:
        json_path = folder / "tokenizer.json"
        if not json_path.exists():
            raise RuntimeError(f"Could not load tokenizer.pkl: {pickle_error}") from pickle_error
        return _cached_load(json_path, _tokenizer_from_json_file)


def pad_token_sequences(sequences, maxlen, padding="pre", truncating="post", value=0) -> np.ndarray:
    """Same behaviour as keras.utils.pad_sequences (int32 output)."""
    output = np.full((len(sequences), int(maxlen)), value, dtype="int32")
    for row, sequence in enumerate(sequences):
        sequence = list(sequence)
        if not sequence:
            continue
        kept = sequence[-maxlen:] if truncating == "pre" else sequence[:maxlen]
        if padding == "post":
            output[row, : len(kept)] = kept
        else:
            output[row, -len(kept):] = kept
    return output


def encode_texts(clean_texts, tokenizer=None, config=None, artifacts_dir=None) -> np.ndarray:
    """Cleaned text(s) -> padded integer matrix ready for the models."""
    if config is None:
        config = load_preprocessing_config(artifacts_dir)
    if tokenizer is None:
        tokenizer = load_tokenizer(artifacts_dir)
    if isinstance(clean_texts, str):
        clean_texts = [clean_texts]
    sequences = tokenizer.texts_to_sequences(list(clean_texts))
    return pad_token_sequences(
        sequences,
        maxlen=config["max_sequence_length"],
        padding=config.get("padding", "pre"),
        truncating=config.get("truncating", "post"),
    )


# --------------------------------------------------------------------------
# Models, metrics and prediction
# --------------------------------------------------------------------------
def available_models(artifacts_dir=None) -> list:
    folder = _base_dir(artifacts_dir) / "models"
    return [name for name in MODEL_NAMES if (folder / MODEL_FILES[name]).exists()]


def load_model(model_name, artifacts_dir=None):
    """Load one trained model (RNN, LSTM, GRU or BiRNN) for inference."""
    name = normalize_model_name(model_name)
    path = _base_dir(artifacts_dir) / "models" / MODEL_FILES[name]

    def _loader(model_path):
        import tensorflow as tf

        return tf.keras.models.load_model(model_path, compile=False)

    return _cached_load(path, _loader)


def get_model_metrics(model_name=None, artifacts_dir=None) -> dict:
    """All saved metrics, or the metrics of one model."""
    path = _base_dir(artifacts_dir) / "results" / "model_metrics.json"
    metrics = _cached_load(path, _read_json)
    if model_name is None:
        return metrics
    name = normalize_model_name(model_name)
    models = metrics.get("models", {})
    if name not in models:
        raise KeyError(f"No metrics stored for {name}")
    return models[name]


def get_best_model(artifacts_dir=None) -> dict:
    """Information about the automatically selected best model."""
    path = _base_dir(artifacts_dir) / "results" / "best_model.json"
    return dict(_cached_load(path, _read_json))


def _clean_and_encode(text, artifacts_dir=None):
    config = load_preprocessing_config(artifacts_dir)
    clean = preprocess_text(
        text,
        stop_words=get_stopwords(artifacts_dir),
        min_token_length=config.get("min_token_length", DEFAULT_MIN_TOKEN_LENGTH),
    )
    if not clean:
        raise ValueError(
            "The article contains no usable words after preprocessing. "
            "Please enter a longer English news article."
        )
    tokenizer = load_tokenizer(artifacts_dir)
    sequence = encode_texts([clean], tokenizer=tokenizer, config=config)
    oov_index = int(config.get("oov_index", 1))
    known_tokens = int(np.sum(sequence > oov_index))
    return config, clean, sequence, known_tokens


def _build_result(model, name, sequence, config, clean, known_tokens, threshold):
    fake_probability = float(np.asarray(model.predict(sequence, verbose=0)).reshape(-1)[0])
    fake_probability = min(max(fake_probability, 0.0), 1.0)
    real_probability = 1.0 - fake_probability
    if threshold is None:
        threshold = float(config.get("decision_threshold", DEFAULT_THRESHOLD))
    label = LABEL_MAP[1] if fake_probability >= threshold else LABEL_MAP[0]
    confidence = fake_probability if label == LABEL_MAP[1] else real_probability
    return {
        "predicted_label": label,
        "confidence": confidence,
        "selected_model": name,
        "real_probability": real_probability,
        "fake_probability": fake_probability,
        "threshold": threshold,
        "known_token_count": known_tokens,
        "cleaned_text": clean,
    }


def predict_news(text, model_name=None, artifacts_dir=None, threshold=None) -> dict:
    """Classify one article as REAL or FAKE.

    model_name: 'RNN', 'LSTM', 'GRU' or 'BiRNN'. None uses the best model.
    Returns predicted_label, confidence, selected_model, real_probability,
    fake_probability (plus threshold, known_token_count and cleaned_text).
    """
    if model_name is None:
        model_name = get_best_model(artifacts_dir)["best_model"]
    name = normalize_model_name(model_name)
    config, clean, sequence, known_tokens = _clean_and_encode(text, artifacts_dir)
    model = load_model(name, artifacts_dir)
    return _build_result(model, name, sequence, config, clean, known_tokens, threshold)


def predict_news_all_models(text, artifacts_dir=None, threshold=None) -> dict:
    """Run every available model on the same article (for side-by-side comparison)."""
    config, clean, sequence, known_tokens = _clean_and_encode(text, artifacts_dir)
    results = {}
    for name in available_models(artifacts_dir):
        model = load_model(name, artifacts_dir)
        results[name] = _build_result(model, name, sequence, config, clean, known_tokens, threshold)
    return results
