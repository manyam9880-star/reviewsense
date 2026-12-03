"""Page 1 – Overview dashboard."""

from __future__ import annotations

import streamlit as st

from core import charts, config, database, services, ui


def _best_model_snapshot(best: dict) -> None:
    name = best["best_model"]
    test = best["test_metrics"]
    rows = "".join(
        f'<div class="snap-row">{ui.icon(config.METRIC_ICONS[key])}<span>{config.METRIC_LABELS[key]}</span>'
        f'<b>{ui.pct(test[key])}</b></div>'
        for key in ("precision", "recall", "f1_score", "roc_auc", "pr_auc")
    )
    accuracy = test["accuracy"]
    ui.render(f"""
        <div class="snapshot">
            <div class="snapshot-left">
                <div class="snapshot-name gradient-text">{ui.esc(name)}</div>
                <div class="snapshot-full">{ui.esc(config.MODEL_INFO.get(name, {}).get("full_name", ""))}</div>
                <div class="snap-rows">{rows}</div>
            </div>
            <div class="ring" style="--value:{accuracy * 100:.2f}">
                <div class="ring-inner"><b>{ui.pct(accuracy)}</b><span>Test accuracy</span></div>
            </div>
        </div>
    """)


def _recent_table(recent) -> None:
    rows = "".join(
        f"<tr><td>{index}</td><td class='preview-cell'>{ui.esc(row.preview)}</td>"
        f"<td>{ui.badge(row.prediction)}</td><td><b>{row.confidence * 100:.2f}%</b></td>"
        f"<td>{ui.esc(row.model)}</td><td class='muted'>{ui.esc(row.time_label)}</td></tr>"
        for index, row in enumerate(recent.itertuples(), start=1)
    )
    ui.render(f"""
        <div class="table-wrap">
            <table class="rs-table">
                <thead><tr><th>#</th><th>News (preview)</th><th>Prediction</th><th>Confidence</th>
                <th>Model</th><th>Time</th></tr></thead>
                <tbody>{rows}</tbody>
            </table>
        </div>
    """)


def render() -> None:
    status = services.system_status()
    ui.page_header("Welcome to", "ReviewSense", "AI-powered news credibility analysis with four deep learning models",
                   "insights", status)

    metrics = services.get_metrics()
    best = services.get_best_model_info()
    missing = services.missing_artifacts()
    if missing:
        ui.artifact_error(missing)
    if not metrics or not best:
        ui.empty_state("folder_off", "Evaluation results not found",
                       "model_metrics.json and best_model.json are needed for the dashboard.")
        return

    dataset = metrics.get("dataset", {})
    test_metrics = services.get_test_metrics()
    ready_models = services.loaded_models()
    best_name = best["best_model"]

    # ---------------- KPI cards ----------------
    ui.kpi_grid([
        ui.kpi_card("database", "Dataset Articles", f"{dataset.get('records_used', 0):,}",
                    f"Cleaned ISOT articles (from {dataset.get('raw_records', 0):,} raw)", "amber"),
        ui.kpi_card("stacks", "Deep Learning Models", str(len(ready_models)),
                    ", ".join(ready_models) if ready_models else "No model loaded", "cyan"),
        ui.kpi_card("emoji_events", "Best Model", best_name, "Highest validation F1-score", "violet"),
        ui.kpi_card("target", "Test Accuracy", ui.pct(best["test_metrics"]["accuracy"]),
                    f"On {dataset.get('test_records', 0):,} unseen test articles", "blue"),
    ])

    # ---------------- Performance + snapshot ----------------
    left, right = st.columns([1.7, 1], gap="medium")
    with left:
        with ui.card("overview_performance"):
            ui.section_title("Model Performance Comparison", "bar_chart", "test set")
            charts.show(charts.grouped_metric_bars(test_metrics, ["accuracy", "precision", "recall", "f1_score"]),
                        key="overview_perf_chart")
    with right:
        with ui.card("overview_snapshot"):
            ui.section_title("Best Model Snapshot", "workspace_premium")
            _best_model_snapshot(best)
            ui.nav_button("Explore model intelligence", "models", "overview_to_models", "layers", primary=False)

    # ---------------- Recent analyses + activity ----------------
    total_analyses = database.count_analyses()
    left, right = st.columns([1.55, 1], gap="medium")
    with left:
        with ui.card("overview_recent"):
            ui.section_title("Recent Analysis", "receipt_long",
                             f"{total_analyses:,} saved" if total_analyses else "")
            if total_analyses == 0:
                ui.empty_state("inbox", "No analyses yet",
                               "Your analyses will appear here after you check your first article.")
            else:
                _recent_table(database.fetch_history(limit=5))
                ui.nav_button("View all history", "history", "overview_to_history", "history", primary=False)
    with right:
        with ui.card("overview_activity"):
            ui.section_title("Detection Activity", "monitoring", "last 7 days")
            daily = database.daily_activity(7)
            if int(daily["total"].sum()) == 0:
                ui.empty_state("show_chart", "No activity in the last 7 days",
                               "The chart fills in automatically as you analyze articles.")
            else:
                charts.show(charts.activity_chart(daily), key="overview_activity_chart")
        with st.container(key="cta_analyze"):
            ui.nav_button("Analyze News Now", "analyzer", "overview_cta", "search", primary=True)
