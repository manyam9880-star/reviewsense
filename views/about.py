"""Page 7 – About Project."""

from __future__ import annotations

import streamlit as st

from core import config, services, ui


def _section(key: str, title: str, section_icon: str, body_html: str) -> None:
    with ui.card(key):
        ui.section_title(title, section_icon)
        ui.render(f'<div class="about-body">{body_html}</div>')


def _list(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"


def render() -> None:
    status = services.system_status()
    ui.page_header("About", "ReviewSense", "AI-Powered Fake News Detection Using Deep Learning", "info", status)

    metrics = services.get_metrics() or {}
    summary = services.get_dataset_summary() or {}
    best = services.get_best_model_info() or {}
    dataset = metrics.get("dataset", {})
    best_name = best.get("best_model", "–")
    best_accuracy = ui.pct(best.get("test_metrics", {}).get("accuracy"))
    max_length = (services.get_preprocessing_config() or {}).get("max_sequence_length", 300)

    ui.render(f"""
        <div class="hero">
            <div class="hero-kicker">Final-year Deep Learning project</div>
            <div class="hero-title">ReviewSense – <span class="gradient-text">AI-Powered Fake News Detection</span></div>
            <p>ReviewSense classifies news articles as REAL or FAKE with four recurrent neural networks trained on the
            ISOT Fake News Dataset. The best model, <b>{ui.esc(best_name)}</b>, reaches <b>{best_accuracy}</b> accuracy on
            {dataset.get('test_records', 0):,} unseen test articles.</p>
        </div>
    """)

    left, right = st.columns(2, gap="medium")
    with left:
        _section("about_problem", "Problem statement", "report",
                 "<p>False and misleading news spreads quickly online, and checking every article by hand is slow. "
                 "Readers need a fast, automated first signal that flags articles whose writing resembles known "
                 "fake news, so that they can decide what to verify further.</p>")
        _section("about_objectives", "Objectives", "flag", _list([
            "Build a complete NLP pipeline that cleans and encodes news text.",
            "Train and compare RNN, LSTM, GRU and Bidirectional RNN models.",
            "Select the best model from real validation results and report test metrics.",
            "Deliver an interactive dashboard for predictions, model comparison and history.",
        ]))
        _section("about_method", "Proposed methodology", "route", "<ol>" + "".join(f"<li>{s}</li>" for s in [
            "Load Fake.csv and True.csv, label FAKE = 1 and REAL = 0, combine title and text.",
            "Remove duplicates and contradictory records; clean the text with NLTK-based preprocessing.",
            "Split 80% / 20% (stratified), with 10% of the training data held out for validation.",
            "Fit a Keras Tokenizer on training data only; pad sequences to a fixed length.",
            "Train four recurrent models with identical settings, EarlyStopping and ModelCheckpoint.",
            "Evaluate on the test set (accuracy, precision, recall, F1, ROC-AUC, PR-AUC) and pick the best model.",
            "Serve the saved models through this Streamlit application.",
        ]) + "</ol>")
    with right:
        raw = summary.get("raw_class_counts", {})
        final = summary.get("final_class_counts", {})
        dataset_items = [f"<b>Source:</b> {ui.esc(summary.get('dataset', 'ISOT Fake News Dataset'))}"]
        if raw:
            dataset_items.append(f"<b>Raw records:</b> {sum(raw.values()):,} ({raw.get('REAL', 0):,} REAL, {raw.get('FAKE', 0):,} FAKE)")
        if final:
            dataset_items.append(f"<b>After cleaning:</b> {sum(final.values()):,} ({final.get('REAL', 0):,} REAL, {final.get('FAKE', 0):,} FAKE)")
        if dataset:
            dataset_items.append(f"<b>Split:</b> {dataset['train_records']:,} train · {dataset['validation_records']:,} "
                                 f"validation · {dataset['test_records']:,} test")
        dataset_items.append("<b>Features used:</b> title + article text (subject and date are not used)")
        _section("about_dataset", "Dataset information", "database", _list(dataset_items))

        model_items = []
        for name in config.MODEL_ORDER:
            test = metrics.get("models", {}).get(name, {}).get("test", {})
            star = " ★" if name == best_name else ""
            accuracy = f" – test accuracy {ui.pct(test['accuracy'])}" if test else ""
            model_items.append(f"<b>{name}{star}</b> ({ui.esc(config.MODEL_INFO[name]['full_name'])}){accuracy}")
        _section("about_models", "Deep learning models", "neurology", _list(model_items))
        _section("about_tech", "Technologies used", "construction", ui.chips([
            "Python", "TensorFlow / Keras", "NLTK", "scikit-learn", "Pandas", "NumPy", "Matplotlib", "Seaborn",
            "Streamlit", "Plotly", "SQLite", "Google Colab"]))

    left, right = st.columns(2, gap="medium")
    with left:
        _section("about_features", "Key features", "star", _list([
            "Real-time REAL / FAKE prediction with confidence and probabilities.",
            "Choice of model, plus a side-by-side comparison of all four models.",
            "Model Intelligence page with metrics, confusion matrices, ROC / PR curves and training curves.",
            "Persistent analysis history with search, filters, details, deletion and CSV export.",
            "Dataset explorer and a live demo of the preprocessing pipeline.",
        ]))
        _section("about_future", "Future enhancements", "rocket_launch", _list([
            "Transformer models (e.g. BERT) and pretrained word embeddings.",
            "Training on more recent and more diverse news sources and languages.",
            "Explainability: highlight the words that influenced each prediction.",
            "Links to fact-checking services and source-credibility signals.",
            "User accounts, feedback on predictions and cloud deployment.",
        ]))
    with right:
        _section("about_limits", "Limitations", "warning", _list([
            "The models learned the style of the ISOT data (2015–2018 political and world news, REAL articles "
            "from Reuters). Accuracy on other outlets, topics or years is usually lower.",
            "A prediction describes how the text is written; it is <b>not</b> a fact check.",
            "Very short texts and non-English text give unreliable results.",
            f"Only the first {max_length} cleaned words of an article are used.",
        ]))
        ui.disclaimer()
