"""Page 3 – Model Intelligence (metrics, curves and evaluation graphs from the artifacts)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core import charts, config, services, ui


def _comparison_table(models: dict, best_name: str) -> None:
    rows = []
    for name in config.MODEL_ORDER:
        if name not in models:
            continue
        test, val, training = models[name]["test"], models[name]["validation"], models[name]["training"]
        rows.append({
            "Model": name,
            **{config.METRIC_LABELS[k]: test[k] for k in config.METRIC_LABELS},
            "Val F1-score": val["f1_score"],
            "Epochs": training["epochs_trained"],
            "Best epoch": training["best_epoch"],
            "Train time (s)": training["training_time_sec"],
            "Parameters": training["total_params"],
        })
    table = pd.DataFrame(rows).set_index("Model")
    score_columns = list(config.METRIC_LABELS.values()) + ["Val F1-score"]
    styled = (table.style
              .format({c: "{:.2%}" for c in score_columns})
              .format({"Train time (s)": "{:.1f}", "Parameters": "{:,}"})
              .highlight_max(subset=score_columns, props="background-color: rgba(139,92,246,0.35); font-weight: 700;"))
    st.dataframe(styled)
    st.caption(f"Highlighted = best value per column. ★ Selected best model: {best_name}. "
               "All scores use FAKE as the positive class.")


def _comparison_tab(models: dict, test_metrics: dict, best: dict) -> None:
    best_name = best["best_model"]
    with ui.card("models_grid"):
        ui.section_title("Metric-by-metric comparison", "bar_chart", "test set · best value outlined")
        charts.show(charts.metric_grid(test_metrics, best_name), key="metric_grid_chart")
    left, right = st.columns([1.3, 1], gap="medium")
    with left:
        with ui.card("models_grouped"):
            ui.section_title("All metrics together", "leaderboard")
            charts.show(charts.grouped_metric_bars(test_metrics, list(config.METRIC_LABELS), height=420),
                        key="all_metric_chart")
    with right:
        with ui.card("models_radar"):
            ui.section_title("Performance profile", "radar")
            charts.show(charts.metric_radar(test_metrics), key="radar_chart")
    with ui.card("models_table"):
        ui.section_title("Comparison table", "table_chart")
        _comparison_table(models, best_name)
    left, right = st.columns(2, gap="medium")
    names = [n for n in config.MODEL_ORDER if n in models]
    colors = [config.MODEL_COLORS[n] for n in names]
    with left:
        with ui.card("models_time"):
            ui.section_title("Training time", "timer", models[names[0]]["training"].get("device", ""))
            charts.show(charts.simple_bars(names, [models[n]["training"]["training_time_sec"] for n in names],
                                           colors, "{:.1f} s", "Seconds"), key="time_chart")
    with right:
        with ui.card("models_params"):
            ui.section_title("Model size", "memory")
            charts.show(charts.simple_bars(names, [models[n]["training"]["total_params"] for n in names],
                                           colors, "{:,}", "Parameters"), key="params_chart")


def _deep_dive_tab(models: dict, best_name: str, reports: dict | None) -> None:
    names = [n for n in config.MODEL_ORDER if n in models]
    default_index = names.index(best_name) if best_name in names else 0
    selected = st.radio("Choose a model", names, index=default_index, horizontal=True, key="deep_dive_model")
    data = models[selected]
    test, validation, training = data["test"], data["validation"], data["training"]
    info = config.MODEL_INFO[selected]

    star = '<span class="chip chip-best">★ Best model</span>' if selected == best_name else ""
    ui.render(f"""
        <div class="model-banner" style="--model-color:{config.MODEL_COLORS[selected]}">
            <div class="model-banner-icon">{ui.icon(info["icon"])}</div>
            <div><div class="model-banner-name">{selected} {star}</div>
            <div class="muted">{ui.esc(info["full_name"])} · {ui.esc(info["layer"])}</div>
            <p>{ui.esc(info["summary"])}</p></div>
        </div>
    """)
    ui.mini_stat_grid([ui.mini_stat(config.METRIC_LABELS[k], ui.pct(test[k]), "violet", config.METRIC_ICONS[k])
                       for k in config.METRIC_LABELS])

    left, right = st.columns(2, gap="medium")
    with left:
        with ui.card("dive_confusion"):
            ui.section_title("Confusion matrix", "grid_view", "test set")
            charts.show(charts.confusion_heatmap(test["confusion_matrix"], selected), key="dive_cm")
            ui.mini_stat_grid([
                ui.mini_stat("True REAL", f"{test['true_negatives']:,}", "green"),
                ui.mini_stat("False FAKE alarms", f"{test['false_positives']:,}", "amber"),
                ui.mini_stat("Missed FAKE", f"{test['false_negatives']:,}", "amber"),
                ui.mini_stat("Caught FAKE", f"{test['true_positives']:,}", "red"),
            ])
    with right:
        with ui.card("dive_report"):
            ui.section_title("Classification report", "summarize", "test set")
            report = (reports or {}).get(selected)
            if report:
                frame = pd.DataFrame({key: report[key] for key in ("REAL", "FAKE", "macro avg", "weighted avg")}).T
                frame["support"] = frame["support"].astype(int)
                st.dataframe(frame.style.format({"precision": "{:.4f}", "recall": "{:.4f}",
                                                 "f1-score": "{:.4f}", "support": "{:,}"}))
                st.caption(f"Overall accuracy: {report['accuracy']:.4f}")
            else:
                ui.note("classification_reports.json not found.", kind="warning", note_icon="warning")
            ui.section_title("Validation vs test", "balance")
            compare = pd.DataFrame({
                "Metric": [config.METRIC_LABELS[k] for k in config.METRIC_LABELS],
                "Validation": [validation[k] for k in config.METRIC_LABELS],
                "Test": [test[k] for k in config.METRIC_LABELS],
            })
            st.dataframe(compare.style.format({"Validation": "{:.4f}", "Test": "{:.4f}"}), hide_index=True)
            ui.render(ui.chips([
                f"Epochs trained: {training['epochs_trained']}",
                f"Best epoch: {training['best_epoch']}",
                f"Batch size: {training['batch_size']}",
                f"Parameters: {training['total_params']:,}",
                f"Training time: {training['training_time_sec']:.1f} s ({training.get('device', '')})",
            ]))

    left, right = st.columns(2, gap="medium")
    with left:
        with ui.card("dive_roc"):
            ui.section_title("ROC curve", "show_chart", f"AUC {test['roc_auc']:.4f}")
            ui.image_card(services.graph_path(f"{selected.lower()}_roc_curve.png"), f"{selected} ROC curve")
    with right:
        with ui.card("dive_pr"):
            ui.section_title("Precision-Recall curve", "show_chart", f"AP {test['pr_auc']:.4f}")
            ui.image_card(services.graph_path(f"{selected.lower()}_precision_recall_curve.png"),
                          f"{selected} Precision-Recall curve")


def _training_tab(histories: dict | None, best_name: str) -> None:
    if not histories:
        ui.empty_state("history_toggle_off", "Training histories not found",
                       "results/training_histories/all_training_histories.json is missing.")
        return
    available = [n for n in config.MODEL_ORDER if n in histories]
    chosen = st.multiselect("Models to show", available, default=available, key="history_models")
    if not chosen:
        ui.note("Select at least one model.", kind="info")
        return
    ui.note("Solid lines = training data, dashed lines = validation data. Training stopped early when the "
            "validation loss stopped improving; the saved model is the epoch with the lowest validation loss.",
            kind="info", note_icon="info")
    left, right = st.columns(2, gap="medium")
    with left:
        with ui.card("train_accuracy"):
            ui.section_title("Training & validation accuracy", "trending_up")
            charts.show(charts.training_curves(histories, chosen, "accuracy"), key="acc_curves")
    with right:
        with ui.card("train_loss"):
            ui.section_title("Training & validation loss", "trending_down")
            charts.show(charts.training_curves(histories, chosen, "loss"), key="loss_curves")


def _graphs_tab(test_metrics: dict) -> None:
    with ui.card("graphs_overall"):
        ui.section_title("ROC and Precision-Recall curves – all models", "insights")
        ui.image_card(services.graph_path("all_models_roc_pr_curves.png"), "ROC and PR curves on the test set")
    with ui.card("graphs_confusion"):
        ui.section_title("Confusion matrices", "grid_view")
        columns = st.columns(2, gap="medium")
        for index, name in enumerate(n for n in config.MODEL_ORDER if n in test_metrics):
            with columns[index % 2]:
                ui.image_card(services.graph_path(f"{name.lower()}_confusion_matrix.png", config.CONFUSION_DIR),
                              f"{name} confusion matrix")
    left, right = st.columns(2, gap="medium")
    with left:
        with ui.card("graphs_history"):
            ui.section_title("Training history (saved figure)", "timeline")
            ui.image_card(services.graph_path("all_models_training_history.png"), "All models training history")
    with right:
        with ui.card("graphs_metrics"):
            ui.section_title("Metric comparison (saved figure)", "bar_chart")
            ui.image_card(services.graph_path("model_comparison_metrics.png"), "Test metrics per model")


def render() -> None:
    status = services.system_status()
    ui.page_header("Model", "Intelligence", "Evaluation results of the four trained models on the held-out test set",
                   "layers", status)
    metrics = services.get_metrics()
    best = services.get_best_model_info()
    if not metrics or not best:
        ui.empty_state("folder_off", "Model metrics not available",
                       "model_metrics.json and best_model.json are required for this page.")
        return

    models = metrics["models"]
    test_metrics = services.get_test_metrics()
    best_name = best["best_model"]
    best_test = best["test_metrics"]
    ui.render(f"""
        <div class="best-banner">
            <div class="best-banner-icon">{ui.icon("emoji_events")}</div>
            <div class="best-banner-body">
                <div class="muted">Best-performing model</div>
                <div class="best-banner-name">{best_name} <span>· {ui.esc(config.MODEL_INFO[best_name]["full_name"])}</span></div>
                <div class="muted small">{ui.esc(best["selection_criterion"])}</div>
            </div>
            <div class="best-banner-stats">
                <div><b>{ui.pct(best_test["accuracy"])}</b><span>Accuracy</span></div>
                <div><b>{ui.pct(best_test["f1_score"])}</b><span>F1-score</span></div>
                <div><b>{ui.pct(best_test["roc_auc"])}</b><span>ROC-AUC</span></div>
            </div>
        </div>
    """)

    tabs = st.tabs([":material/leaderboard: Comparison", ":material/manage_search: Model Deep Dive",
                    ":material/timeline: Training Curves", ":material/image: Evaluation Graphs"])
    with tabs[0]:
        _comparison_tab(models, test_metrics, best)
    with tabs[1]:
        _deep_dive_tab(models, best_name, services.get_classification_reports())
    with tabs[2]:
        _training_tab(services.get_training_histories(), best_name)
    with tabs[3]:
        _graphs_tab(test_metrics)
