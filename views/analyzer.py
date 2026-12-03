"""Page 2 – AI News Analyzer (real predictions from the trained models)."""

from __future__ import annotations

import sqlite3

import pandas as pd
import streamlit as st

from core import charts, config, database, services, ui

TEXT_KEY = "analyzer_text"
MODEL_KEY = "analyzer_model"
RESULT_KEY = "analysis_result"
COMPARISON_KEY = "comparison_result"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _clear_input() -> None:
    st.session_state[TEXT_KEY] = ""
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop(COMPARISON_KEY, None)


def _validate(text: str) -> str | None:
    stripped = text.strip()
    if not stripped:
        return "Please paste a news article first."
    if len(stripped) < config.MIN_CHARS or len(stripped.split()) < config.MIN_WORDS:
        return f"The text is too short. Enter at least {config.MIN_WORDS} words and {config.MIN_CHARS} characters."
    if len(stripped) > config.MAX_CHARS:
        return f"The text is too long. Please keep it under {config.MAX_CHARS:,} characters."
    return None


def _model_options(best_name: str | None, ready: list[str]) -> dict[str, str | None]:
    """Dropdown label -> backend model name (None = best model)."""
    options: dict[str, str | None] = {}
    if best_name and best_name in ready:
        options[f"Best Model ({best_name})"] = None
    for name in config.MODEL_ORDER:
        if name in ready:
            options[name] = name
    return options


def _loader(model_label: str) -> str:
    return f"""
        <div class="loader-card">
            <div class="loader-orbit"><span></span><span></span><span></span></div>
            <div><b>Analyzing with {ui.esc(model_label)}</b><br>
            <span class="muted">Cleaning text → tokenizing → padding → running the neural network</span></div>
        </div>
    """


def _explanation(result: dict, clean_word_count: int) -> str:
    label = result["predicted_label"]
    confidence = result["confidence"]
    model = result["selected_model"]
    text = (f"The <b>{model}</b> model estimates a <b>{result['fake_probability']:.1%}</b> probability that this "
            f"text matches the patterns of FAKE articles in its training data, and "
            f"<b>{result['real_probability']:.1%}</b> for REAL. ")
    if confidence >= 0.90:
        text += (f"The signal is <b>strong</b>: the wording and style closely resemble the {label} articles the "
                 f"model learned from. ")
    elif confidence >= 0.70:
        text += (f"The signal leans <b>{label}</b>, but not strongly. Comparing all four models can show whether "
                 f"they agree. ")
    else:
        text += ("The probability is <b>close to the 50% decision threshold</b>, so the model is uncertain about "
                 "this text. ")
    if clean_word_count < config.SHORT_TEXT_WORDS:
        text += (f"Only {clean_word_count} words remained after cleaning; the models were trained on full articles, "
                 "so results for short texts are less reliable. ")
    return text


def _run_prediction(text: str, model_label: str, model_name: str | None) -> None:
    placeholder = st.empty()
    placeholder.markdown(ui.clean_html(_loader(model_label)), unsafe_allow_html=True)
    try:
        result = services.predict(text, model_name)
    except ValueError as error:          # e.g. nothing left after preprocessing
        placeholder.empty()
        ui.note(ui.esc(str(error)), kind="warning", note_icon="warning")
        return
    except Exception as error:  # noqa: BLE001
        placeholder.empty()
        ui.note(f"Prediction failed: <code>{ui.esc(type(error).__name__)}: {ui.esc(error)}</code>",
                kind="danger", note_icon="error")
        return
    placeholder.empty()

    result["analyzed_text"] = text
    result["model_label"] = model_label
    try:
        result["history_id"] = database.insert_analysis(text, result)
        st.toast("Analysis saved to history", icon=":material/check_circle:")
    except sqlite3.Error as error:
        result["history_id"] = None
        st.toast(f"Result shown but not saved: {error}", icon=":material/warning:")
    st.session_state[RESULT_KEY] = result
    st.session_state.pop(COMPARISON_KEY, None)


def _run_comparison(text: str) -> None:
    with st.spinner("Running RNN, LSTM, GRU and BiRNN on the same article ..."):
        try:
            results = services.predict_all(text)
        except ValueError as error:
            ui.note(ui.esc(str(error)), kind="warning", note_icon="warning")
            return
        except Exception as error:  # noqa: BLE001
            ui.note(f"Comparison failed: <code>{ui.esc(type(error).__name__)}: {ui.esc(error)}</code>",
                    kind="danger", note_icon="error")
            return
    st.session_state[COMPARISON_KEY] = {"text": text, "results": results}


# --------------------------------------------------------------------------
# Result rendering
# --------------------------------------------------------------------------
def _render_result(result: dict, current_text: str, max_length: int) -> None:
    label = result["predicted_label"]
    css = "real" if label == "REAL" else "fake"
    verdict_icon = "verified" if label == "REAL" else "gpp_bad"
    headline = "Likely REAL news" if label == "REAL" else "Likely FAKE news"
    clean_words = len(result["cleaned_text"].split())

    if result["analyzed_text"] != current_text:
        ui.note("These results belong to the previously analyzed text. Press <b>Analyze</b> to check the new text.",
                kind="info", note_icon="history")

    with ui.card("analyzer_result"):
        ui.section_title("Analysis Result", "fact_check", result["model_label"])
        ui.render(f"""
            <div class="verdict verdict-{css}">
                <div class="verdict-icon">{ui.icon(verdict_icon)}</div>
                <div class="verdict-body">
                    <div class="verdict-kicker">Prediction</div>
                    <div class="verdict-label">{label}</div>
                    <div class="verdict-sub">{headline} · {result['confidence']:.2%} confidence</div>
                </div>
            </div>
        """)
        ui.mini_stat_grid([
            ui.mini_stat("Confidence", f"{result['confidence']:.2%}", "violet", "verified_user"),
            ui.mini_stat("Fake probability", f"{result['fake_probability']:.2%}", "red", "gpp_bad"),
            ui.mini_stat("Real probability", f"{result['real_probability']:.2%}", "green", "verified"),
            ui.mini_stat("Selected model", result["selected_model"], "blue", "neurology"),
        ])
        gauge_col, text_col = st.columns([1, 1.2], gap="medium")
        with gauge_col:
            charts.show(charts.probability_gauge(result["fake_probability"], result["threshold"]),
                        key="result_gauge")
        with text_col:
            st.markdown("**Probability split**")
            charts.show(charts.probability_split(result["real_probability"], result["fake_probability"]),
                        key="result_split")
            st.markdown("**What this means**")
            ui.render(f'<p class="explain">{_explanation(result, clean_words)}</p>')
        with st.expander("Preprocessing details for this article"):
            used = min(clean_words, max_length)
            st.markdown(
                f"- Words after cleaning: **{clean_words:,}** (the model reads the first **{used:,}**)\n"
                f"- Words found in the training vocabulary: **{result['known_token_count']:,}** of {used:,}\n"
                f"- Decision rule: FAKE when P(FAKE) ≥ **{result['threshold']:.2f}**"
            )
            st.text_area("Cleaned text passed to the tokenizer", result["cleaned_text"], height=140, disabled=True)
        ui.disclaimer()


def _render_comparison(comparison: dict, best_name: str | None, threshold: float) -> None:
    results = comparison["results"]
    fake_votes = sum(1 for r in results.values() if r["predicted_label"] == "FAKE")
    real_votes = len(results) - fake_votes
    with ui.card("analyzer_comparison"):
        ui.section_title("All-Model Comparison", "compare", "same article, four models")
        if fake_votes and real_votes:
            summary = (f"The models <b>disagree</b>: {fake_votes} say FAKE and {real_votes} say REAL. "
                       "Treat this article as uncertain.")
            kind = "warning"
        else:
            verdict = "FAKE" if fake_votes else "REAL"
            summary = f"All {len(results)} models agree: <b>{verdict}</b>."
            kind = "success"
        ui.note(summary, kind=kind, note_icon="how_to_vote")
        chart_col, table_col = st.columns([1.2, 1], gap="medium")
        with chart_col:
            charts.show(charts.model_vote_bars(results, threshold), key="comparison_chart")
        with table_col:
            table = pd.DataFrame([
                {"Model": f"{name} ★" if name == best_name else name,
                 "Prediction": r["predicted_label"],
                 "Confidence": r["confidence"] * 100,
                 "P(FAKE)": r["fake_probability"] * 100,
                 "P(REAL)": r["real_probability"] * 100}
                for name, r in results.items()
            ])
            st.dataframe(
                table, hide_index=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn("Confidence", format="%.2f%%",
                                                                  min_value=0, max_value=100),
                    "P(FAKE)": st.column_config.NumberColumn(format="%.2f%%"),
                    "P(REAL)": st.column_config.NumberColumn(format="%.2f%%"),
                },
            )
            st.caption("★ = best model. Comparison runs are not added to the history.")


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
def render() -> None:
    status = services.system_status()
    ui.page_header("AI News", "Analyzer", "Paste an article and let the trained models classify it", "search", status)

    ready = services.loaded_models()
    if not services.backend_available() or not ready:
        ui.note("The prediction backend is not available, so analysis is disabled. "
                f"Details: <code>{ui.esc(status.get('detail') or 'unknown')}</code>", kind="danger", note_icon="error")
        missing = services.missing_artifacts()
        if missing:
            ui.artifact_error(missing)
        return

    best = services.get_best_model_info() or {}
    best_name = best.get("best_model")
    metrics = (services.get_metrics() or {}).get("models", {})
    preprocessing = services.get_preprocessing_config() or {}
    max_length = int(preprocessing.get("max_sequence_length", 300))
    threshold = float(preprocessing.get("decision_threshold", 0.5))
    options = _model_options(best_name, ready)

    input_col, info_col = st.columns([1.75, 1], gap="medium")
    with input_col:
        with ui.card("analyzer_input"):
            ui.section_title("News Article", "edit_note")
            model_label = st.selectbox("Model", list(options), key=MODEL_KEY,
                                       help="'Best Model' uses the model selected automatically during training.")
            text = st.text_area(
                "Article text", key=TEXT_KEY, height=300, max_chars=config.MAX_CHARS,
                placeholder="Paste the headline and the full article text here ...",
            )
            words, chars = len(text.split()), len(text)
            ui.render(f'<div class="counter">{ui.icon("text_fields")}<b>{words:,}</b> words · '
                      f'<b>{chars:,}</b> / {config.MAX_CHARS:,} characters'
                      f'<span class="muted"> · counts update when you click outside the box or press Ctrl+Enter</span></div>')
            analyze_col, compare_col, clear_col = st.columns([1.3, 1.3, 1])
            analyze_clicked = analyze_col.button("Analyze", type="primary", icon=":material/bolt:",
                                                 key="analyze_button", width="stretch")
            compare_clicked = compare_col.button("Compare all 4 models", icon=":material/compare:",
                                                 key="compare_button", width="stretch")
            clear_col.button("Clear", icon=":material/backspace:", key="clear_button", on_click=_clear_input,
                             width="stretch")

    model_name = options[model_label]
    shown_model = model_name or best_name
    with info_col:
        with ui.card("analyzer_model_info"):
            info = config.MODEL_INFO.get(shown_model, {})
            test = metrics.get(shown_model, {}).get("test", {})
            ui.section_title("Selected Model", info.get("icon", "neurology"))
            star = '<span class="chip chip-best">★ Best model</span>' if shown_model == best_name else ""
            ui.render(f"""
                <div class="model-info">
                    <div class="model-info-name">{ui.esc(shown_model)} {star}</div>
                    <div class="muted">{ui.esc(info.get("full_name", ""))} · {ui.esc(info.get("layer", ""))}</div>
                    <p>{ui.esc(info.get("summary", ""))}</p>
                </div>
            """)
            if test:
                ui.mini_stat_grid([
                    ui.mini_stat("Test accuracy", ui.pct(test["accuracy"]), "blue"),
                    ui.mini_stat("Test F1-score", ui.pct(test["f1_score"]), "violet"),
                ])
        with ui.card("analyzer_tips"):
            ui.section_title("Reading the result", "lightbulb")
            ui.render("""
                <ul class="tips">
                    <li><b>Confidence</b> is the probability of the predicted label.</li>
                    <li>The label is FAKE when P(FAKE) is at least 50%.</li>
                    <li>Full articles work best; very short texts are less reliable.</li>
                    <li>Use <b>Compare all 4 models</b> to see whether the models agree.</li>
                </ul>
            """)

    if analyze_clicked or compare_clicked:
        error = _validate(text)
        if error:
            ui.note(ui.esc(error), kind="warning", note_icon="warning")
        elif analyze_clicked:
            _run_prediction(text, model_label, model_name)
        else:
            _run_comparison(text)

    result = st.session_state.get(RESULT_KEY)
    if result:
        _render_result(result, text, max_length)
    comparison = st.session_state.get(COMPARISON_KEY)
    if comparison:
        if comparison["text"] != text:
            ui.note("The comparison below belongs to a previous text.", kind="info", note_icon="history")
        _render_comparison(comparison, best_name, threshold)
    if not result and not comparison:
        with ui.card("analyzer_empty"):
            ui.empty_state("article", "Ready when you are",
                           "Paste an article, pick a model and press Analyze. Results appear here.")
