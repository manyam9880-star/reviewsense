"""Page 6 – How It Works (workflow, live preprocessing demo, architectures)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core import config, services, ui

DEMO_TEXT = ("<p>BREAKING: The city council didn't approve the new transport budget on Tuesday, "
             "officials said. Read more at https://example.com/news @CityDesk</p>")


def _pipeline(cfg: dict) -> None:
    vocab = cfg.get("vocab_size", "–")
    max_length = cfg.get("max_sequence_length", "–")
    threshold = cfg.get("decision_threshold", 0.5)
    steps = [
        ("edit_note", "News Article Input", "Headline and article text pasted by the user."),
        ("cleaning_services", "Text Preprocessing",
         "HTML, URLs, handles and the Reuters dateline removed; lowercase; stopwords removed."),
        ("tag", "Tokenization", f"Each word becomes an ID from a {vocab:,}-word vocabulary; unknown words → OOV."
         if isinstance(vocab, int) else "Each word becomes an ID from the training vocabulary."),
        ("view_week", "Sequence Padding", f"Every article becomes exactly {max_length} IDs (zeros in front, long texts cut at the end)."),
        ("neurology", "Deep Learning Model", "Embedding → RNN / LSTM / GRU / BiRNN → Dense layers."),
        ("percent", "Prediction Generation", "A sigmoid neuron outputs P(FAKE); P(REAL) = 1 − P(FAKE)."),
        ("fact_check", "REAL / FAKE Classification", f"FAKE if P(FAKE) ≥ {threshold:.2f}, otherwise REAL, with a confidence score."),
    ]
    items = "".join(
        f'<div class="flow-step"><div class="flow-num">{index}</div><div class="flow-icon">{ui.icon(step_icon)}</div>'
        f'<div class="flow-title">{ui.esc(title)}</div><div class="flow-text">{ui.esc(text)}</div></div>'
        for index, (step_icon, title, text) in enumerate(steps, start=1)
    )
    ui.render(f'<div class="flow">{items}</div>')


def _live_demo(cfg: dict) -> None:
    text = st.text_area("Try any text", DEMO_TEXT, height=110, key="demo_text")
    if not text.strip():
        ui.note("Type some text to see each step.", kind="info")
        return
    try:
        clean = services.preprocess(text)
    except Exception as error:  # noqa: BLE001
        ui.note(f"Preprocessing failed: <code>{ui.esc(error)}</code>", kind="danger", note_icon="error")
        return
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("**1 · Original text**")
        ui.render(f'<div class="code-box">{ui.esc(text)}</div>')
        st.markdown("**2 · After preprocessing** (`preprocess_text`)")
        ui.render(f'<div class="code-box accent">{ui.esc(clean) or "<i>(nothing left)</i>"}</div>')
    with right:
        if not clean:
            ui.note("No usable words remained after cleaning, so this text cannot be classified.",
                    kind="warning", note_icon="warning")
            return
        try:
            pairs = services.vocabulary_lookup(clean, limit=12)
            padded = services.encode(clean)
        except Exception as error:  # noqa: BLE001
            ui.note(f"Tokenizer could not be loaded: <code>{ui.esc(error)}</code>", kind="danger", note_icon="error")
            return
        oov_index = int(cfg.get("oov_index", 1))
        st.markdown("**3 · Tokenization** (first words → IDs)")
        st.dataframe(pd.DataFrame([{"Word": w, "Token ID": i, "In vocabulary": "yes" if i != oov_index else "no (OOV)"}
                                   for w, i in pairs]), hide_index=True, height=250)
        nonzero = int(np.count_nonzero(padded))
        st.markdown(f"**4 · Padding** → vector of length **{len(padded)}**: "
                    f"**{len(padded) - nonzero}** padding zeros + **{nonzero}** word IDs")
        tail = ", ".join(str(int(v)) for v in padded[-12:])
        ui.render(f'<div class="code-box">[0, 0, 0, …, {tail}]</div>')
    st.caption("This demo uses the real preprocessing function and the tokenizer saved during training.")


def _architecture(metrics: dict) -> None:
    hp = metrics.get("hyperparameters", {})
    layers = [
        ("input", "Input", f"{hp.get('max_sequence_length', 300)} token IDs"),
        ("grid_on", "Embedding", f"{hp.get('vocab_size', 20000):,} words × {hp.get('embedding_dim', 64)} dimensions (trainable)"),
        ("neurology", "Recurrent layer", f"SimpleRNN | LSTM | GRU | Bidirectional SimpleRNN · {hp.get('rnn_units', 64)} units"),
        ("blur_on", "Dropout", f"rate {hp.get('dropout_rate', 0.3)} – reduces overfitting"),
        ("hub", "Dense", f"{hp.get('dense_units', 32)} neurons, ReLU"),
        ("output", "Output", "1 neuron, sigmoid → P(FAKE)"),
    ]
    items = "".join(f'<div class="arch-layer"><div class="arch-icon">{ui.icon(i)}</div><div><b>{ui.esc(n)}</b>'
                    f'<span>{ui.esc(d)}</span></div></div>' for i, n, d in layers)
    ui.render(f'<div class="arch">{items}</div>')
    if hp:
        ui.render(ui.chips([f"Loss: {hp.get('loss')}", f"Optimizer: {hp.get('optimizer')}",
                            f"Batch size: {hp.get('batch_size')}", f"Max epochs: {hp.get('max_epochs')}",
                            f"Early stopping: {hp.get('early_stopping')}"]))


def _model_cards(metrics: dict, best_name: str | None) -> None:
    models = metrics.get("models", {})
    columns = st.columns(2, gap="medium")
    for index, name in enumerate(config.MODEL_ORDER):
        info = config.MODEL_INFO[name]
        test = models.get(name, {}).get("test", {})
        params = models.get(name, {}).get("training", {}).get("total_params")
        star = '<span class="chip chip-best">★ Best</span>' if name == best_name else ""
        stats = (f'<div class="model-card-stats"><span>Accuracy <b>{ui.pct(test.get("accuracy"))}</b></span>'
                 f'<span>F1 <b>{ui.pct(test.get("f1_score"))}</b></span>'
                 f'<span>Params <b>{params:,}</b></span></div>' if test and params else "")
        with columns[index % 2]:
            ui.render(f"""
                <div class="model-card" style="--model-color:{config.MODEL_COLORS[name]}">
                    <div class="model-card-head">{ui.icon(info["icon"])}<div><b>{name}</b> {star}
                    <span>{ui.esc(info["full_name"])}</span></div></div>
                    <p>{ui.esc(info["summary"])}</p>
                    <div class="pro-con"><div>{ui.icon("thumb_up")}{ui.esc(info["strength"])}</div>
                    <div>{ui.icon("thumb_down")}{ui.esc(info["weakness"])}</div></div>
                    {stats}
                </div>
            """)


def render() -> None:
    status = services.system_status()
    ui.page_header("How It", "Works", "From a pasted article to a REAL / FAKE classification", "account_tree", status)
    cfg = services.get_preprocessing_config() or {}
    metrics = services.get_metrics() or {}
    best_name = (services.get_best_model_info() or {}).get("best_model")

    with ui.card("how_flow"):
        ui.section_title("Prediction workflow", "route")
        _pipeline(cfg)

    left, right = st.columns([1.15, 1], gap="medium")
    with left:
        with ui.card("how_pre"):
            ui.section_title("Preprocessing steps (exactly as in training)", "cleaning_services")
            steps = cfg.get("preprocessing_steps", [])
            if steps:
                ui.render('<ol class="steps">' + "".join(f"<li>{ui.esc(s)}</li>" for s in steps) + "</ol>")
                ui.render(ui.chips([f"{len(cfg.get('stopwords', [])):,} stopwords ({cfg.get('stopwords_source', '')})",
                                    "Kept: " + ", ".join(cfg.get("negation_words_kept", [])),
                                    f"Min token length: {cfg.get('min_token_length', 2)}",
                                    f"Padding: {cfg.get('padding')} · Truncating: {cfg.get('truncating')}"]))
                ui.note("Why remove “CITY (Reuters) –”? Nearly every REAL article in ISOT starts with it. Keeping it "
                        "would let a model spot the news agency instead of learning from the writing.",
                        kind="info", note_icon="lightbulb")
            else:
                ui.note("preprocessing_config.json not found.", kind="warning")
    with right:
        with ui.card("how_arch"):
            ui.section_title("Shared model architecture", "stacks")
            _architecture(metrics)

    with ui.card("how_demo"):
        ui.section_title("Live preprocessing demo", "science", "real backend functions")
        if services.backend_available():
            _live_demo(cfg)
        else:
            ui.note("Backend not available, so the live demo is disabled.", kind="warning")

    with ui.card("how_models"):
        ui.section_title("The four models", "model_training")
        _model_cards(metrics, best_name)
        ui.note("All four models share the same embedding, dense layers, data and training settings; only the "
                "recurrent layer differs. This makes the comparison fair.", kind="success", note_icon="balance")
