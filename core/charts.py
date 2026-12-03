"""Plotly chart builders. Every chart is drawn from real artifact or database values."""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import config

TEXT_COLOR = "#cbd5f5"
MUTED_COLOR = "#8b93c3"
GRID_COLOR = "rgba(148, 163, 255, 0.10)"
FONT_FAMILY = "Inter, system-ui, sans-serif"


def style(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, color=TEXT_COLOR, size=12),
        margin=dict(l=10, r=10, t=30, b=10),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5,
                    bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_COLOR)),
        hoverlabel=dict(bgcolor="#141c44", bordercolor="#6d5dfc", font=dict(family=FONT_FAMILY, color="#ffffff")),
        bargap=0.25,
    )
    fig.update_xaxes(automargin=True, gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, linecolor=GRID_COLOR,
                     tickfont=dict(color=MUTED_COLOR))
    fig.update_yaxes(automargin=True, gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, linecolor=GRID_COLOR,
                     tickfont=dict(color=MUTED_COLOR))
    return fig


def show(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False, "responsive": True})


def _axis_floor(values, margin: float = 0.02, step: float = 0.02) -> float:
    low = min(values) - margin
    return max(0.0, math.floor(low / step) * step)


# --------------------------------------------------------------------------
# Model metrics
# --------------------------------------------------------------------------
def grouped_metric_bars(test_metrics: dict, metric_keys: list[str], height: int = 360) -> go.Figure:
    models = list(test_metrics)
    fig = go.Figure()
    all_values = []
    for metric in metric_keys:
        values = [test_metrics[m][metric] for m in models]
        all_values += values
        fig.add_bar(
            x=models, y=values, name=config.METRIC_LABELS[metric],
            marker=dict(color=config.METRIC_COLORS[metric], line=dict(width=0), cornerradius=4),
            text=[f"{v:.3f}" for v in values], textposition="outside", textfont=dict(size=10, color=TEXT_COLOR),
            hovertemplate="%{x} · " + config.METRIC_LABELS[metric] + ": %{y:.4f}<extra></extra>",
        )
    fig.update_layout(barmode="group", bargroupgap=0.08)
    fig.update_yaxes(range=[_axis_floor(all_values), 1.005], title="Score", tickformat=".2f")
    return style(fig, height)


def metric_grid(test_metrics: dict, best_model: str | None) -> go.Figure:
    """One small bar chart per metric (2 x 3)."""
    metric_keys = list(config.METRIC_LABELS)
    fig = make_subplots(rows=2, cols=3, subplot_titles=[config.METRIC_LABELS[k] for k in metric_keys],
                        vertical_spacing=0.2, horizontal_spacing=0.07)
    models = list(test_metrics)
    for index, metric in enumerate(metric_keys):
        row, col = index // 3 + 1, index % 3 + 1
        values = [test_metrics[m][metric] for m in models]
        top = max(values)
        colors = [config.MODEL_COLORS[m] for m in models]
        fig.add_bar(
            x=models, y=values, row=row, col=col, showlegend=False,
            marker=dict(color=colors, opacity=[1.0 if v == top else 0.55 for v in values], cornerradius=4,
                        line=dict(color=["#ffffff" if v == top else "rgba(0,0,0,0)" for v in values], width=1.5)),
            text=[f"{v:.4f}" for v in values], textposition="outside", textfont=dict(size=10),
            hovertemplate="%{x}: %{y:.4f}<extra>" + config.METRIC_LABELS[metric] + "</extra>",
        )
        fig.update_yaxes(range=[_axis_floor(values, 0.015, 0.01), 1.004], row=row, col=col, tickformat=".2f")
    fig.update_annotations(font=dict(color=TEXT_COLOR, size=13))
    return style(fig, 560, legend=False)


def metric_radar(test_metrics: dict) -> go.Figure:
    labels = list(config.METRIC_LABELS.values())
    fig = go.Figure()
    all_values = []
    for model, metrics in test_metrics.items():
        values = [metrics[k] for k in config.METRIC_LABELS]
        all_values += values
        fig.add_trace(go.Scatterpolar(
            r=values + values[:1], theta=labels + labels[:1], name=model, fill="toself", opacity=0.55,
            line=dict(color=config.MODEL_COLORS[model], width=2),
            hovertemplate="%{theta}: %{r:.4f}<extra>" + model + "</extra>",
        ))
    fig.update_layout(polar=dict(
        bgcolor="rgba(0,0,0,0)",
        radialaxis=dict(range=[_axis_floor(all_values, 0.01, 0.01), 1.0], gridcolor=GRID_COLOR,
                        tickfont=dict(color=MUTED_COLOR, size=9), tickformat=".2f"),
        angularaxis=dict(gridcolor=GRID_COLOR, tickfont=dict(color=TEXT_COLOR)),
    ))
    return style(fig, 420)


def simple_bars(labels: list[str], values: list[float], colors: list[str], value_format: str,
                axis_title: str, height: int = 300) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=labels, y=values, marker=dict(color=colors, cornerradius=4),
        text=[value_format.format(v) for v in values], textposition="outside",
        hovertemplate="%{x}: %{y}<extra></extra>",
    ))
    fig.update_yaxes(title=axis_title, range=[0, max(values) * 1.2 if values else 1])
    return style(fig, height, legend=False)


def confusion_heatmap(matrix: list[list[int]], model: str) -> go.Figure:
    labels = ["REAL", "FAKE"]
    totals = [sum(row) for row in matrix]
    text = [[f"<b>{matrix[i][j]:,}</b><br>{matrix[i][j] / totals[i]:.1%} of true {labels[i]}" for j in range(2)]
            for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=matrix, x=[f"Predicted {l}" for l in labels], y=[f"True {l}" for l in labels],
        text=text, texttemplate="%{text}", textfont=dict(size=14, color="#ffffff"),
        colorscale=[[0, "#141c44"], [0.5, "#4c3bcf"], [1, "#a78bfa"]], showscale=False,
        hovertemplate="%{y} → %{x}: %{z:,}<extra>" + model + "</extra>", xgap=4, ygap=4,
    ))
    fig.update_yaxes(autorange="reversed")
    return style(fig, 340, legend=False)


def training_curves(histories: dict, models: list[str], metric: str) -> go.Figure:
    """Training (solid) and validation (dashed) curves for one metric."""
    fig = go.Figure()
    for model in models:
        history = histories.get(model, {})
        if metric not in history:
            continue
        epochs = list(range(1, len(history[metric]) + 1))
        color = config.MODEL_COLORS[model]
        fig.add_scatter(x=epochs, y=history[metric], name=f"{model} · train", mode="lines+markers",
                        line=dict(color=color, width=2.5), marker=dict(size=7))
        fig.add_scatter(x=epochs, y=history[f"val_{metric}"], name=f"{model} · validation", mode="lines+markers",
                        line=dict(color=color, width=2.5, dash="dash"), marker=dict(size=7, symbol="diamond"))
    fig.update_xaxes(title="Epoch", dtick=1)
    fig.update_yaxes(title=metric.capitalize())
    return style(fig, 380)


# --------------------------------------------------------------------------
# Prediction visuals
# --------------------------------------------------------------------------
def probability_gauge(fake_probability: float, threshold: float) -> go.Figure:
    label_color = config.LABEL_COLORS["FAKE"] if fake_probability >= threshold else config.LABEL_COLORS["REAL"]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=fake_probability * 100,
        number=dict(suffix="%", font=dict(size=40, color="#ffffff"), valueformat=".1f"),
        title=dict(text="Probability of FAKE", font=dict(size=14, color=MUTED_COLOR)),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=MUTED_COLOR, tickfont=dict(color=MUTED_COLOR), ticksuffix="%"),
            bar=dict(color=label_color, thickness=0.28),
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            steps=[dict(range=[0, threshold * 100], color="rgba(34,197,94,0.16)"),
                   dict(range=[threshold * 100, 100], color="rgba(244,63,94,0.16)")],
            threshold=dict(line=dict(color="#ffffff", width=3), thickness=0.85, value=threshold * 100),
        ),
    ))
    return style(fig, 280, legend=False)


def probability_split(real_probability: float, fake_probability: float) -> go.Figure:
    fig = go.Figure()
    for label, value in (("REAL", real_probability), ("FAKE", fake_probability)):
        fig.add_bar(y=["Probability"], x=[value * 100], orientation="h", name=label,
                    marker=dict(color=config.LABEL_COLORS[label]),
                    text=f"{label} {value:.1%}", textposition="inside", insidetextanchor="middle",
                    textfont=dict(color="#ffffff", size=13),
                    hovertemplate=f"{label}: {value:.2%}<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=False)
    fig.update_yaxes(showticklabels=False, showgrid=False)
    fig = style(fig, 120, legend=False)
    fig.update_layout(margin=dict(l=0, r=0, t=6, b=6))
    return fig


def model_vote_bars(results: dict, threshold: float) -> go.Figure:
    models = list(results)
    fake_values = [results[m]["fake_probability"] * 100 for m in models]
    colors = [config.LABEL_COLORS[results[m]["predicted_label"]] for m in models]
    fig = go.Figure(go.Bar(
        x=models, y=fake_values, marker=dict(color=colors, cornerradius=5),
        text=[f"{v:.1f}%" for v in fake_values], textposition="outside",
        customdata=[results[m]["predicted_label"] for m in models],
        hovertemplate="%{x}: P(FAKE) %{y:.2f}% → %{customdata}<extra></extra>",
    ))
    fig.add_hline(y=threshold * 100, line=dict(color="#ffffff", dash="dot", width=1.5),
                  annotation_text=f"Decision threshold {threshold:.0%}", annotation_font_color=MUTED_COLOR)
    fig.update_yaxes(range=[0, 110], title="Probability of FAKE (%)")
    return style(fig, 330, legend=False)


# --------------------------------------------------------------------------
# History and dataset
# --------------------------------------------------------------------------
def activity_chart(daily: pd.DataFrame) -> go.Figure:
    labels = [pd.Timestamp(day).strftime("%b %d") for day in daily["day"]]
    fig = go.Figure()
    fig.add_scatter(x=labels, y=daily["total"], name="All analyses", mode="lines+markers",
                    line=dict(color="#a78bfa", width=3, shape="spline"), marker=dict(size=9, color="#f0abfc"),
                    fill="tozeroy", fillcolor="rgba(139, 92, 246, 0.22)",
                    hovertemplate="%{x}: %{y} analyses<extra></extra>")
    for label in ("REAL", "FAKE"):
        fig.add_scatter(x=labels, y=daily[label], name=label, mode="lines",
                        line=dict(color=config.LABEL_COLORS[label], width=1.5, dash="dot"),
                        hovertemplate="%{x}: %{y} " + label + "<extra></extra>")
    top = max(int(daily["total"].max()), 1)
    fig.update_yaxes(title="Analyses", range=[0, top * 1.25], dtick=max(1, math.ceil(top / 5)))
    return style(fig, 270)


def donut(values: dict, title: str, colors: dict | None = None, height: int = 300) -> go.Figure:
    labels = list(values)
    fig = go.Figure(go.Pie(
        labels=labels, values=[values[k] for k in labels], hole=0.62, sort=False,
        marker=dict(colors=[(colors or config.LABEL_COLORS).get(k, "#818cf8") for k in labels],
                    line=dict(color="#0b1130", width=3)),
        textinfo="percent", textfont=dict(color="#ffffff", size=13),
        hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>",
    ))
    total = sum(values.values())
    fig.add_annotation(text=f"<b>{total:,}</b><br><span style='font-size:11px'>{title}</span>",
                       showarrow=False, font=dict(size=18, color="#ffffff"))
    return style(fig, height)


def cleaning_funnel(stages: list[tuple[str, int]]) -> go.Figure:
    fig = go.Figure(go.Funnel(
        y=[s[0] for s in stages], x=[s[1] for s in stages], textinfo="value+percent initial",
        marker=dict(color=["#38bdf8", "#818cf8", "#a78bfa"][: len(stages)]),
        connector=dict(line=dict(color=GRID_COLOR)),
        hovertemplate="%{y}: %{x:,}<extra></extra>",
    ))
    return style(fig, 300, legend=False)


def split_bars(split: list[dict]) -> go.Figure:
    fig = go.Figure()
    names = [row["split"] for row in split]
    for label, key in (("REAL", "real"), ("FAKE", "fake")):
        values = [row[key] for row in split]
        fig.add_bar(x=names, y=values, name=label, marker=dict(color=config.LABEL_COLORS[label], cornerradius=4),
                    text=[f"{v:,}" for v in values], textposition="inside",
                    hovertemplate="%{x} · " + label + ": %{y:,}<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Articles")
    return style(fig, 320)


def length_percentiles(percentiles: dict, max_length: int) -> go.Figure:
    names = [k.upper() for k in percentiles]
    values = [round(v) for v in percentiles.values()]
    colors = ["#2dd4bf" if v <= max_length else "#818cf8" for v in values]
    fig = go.Figure(go.Bar(x=names, y=values, marker=dict(color=colors, cornerradius=4),
                           text=[f"{v:,}" for v in values], textposition="outside",
                           hovertemplate="%{x}: %{y} tokens<extra></extra>"))
    fig.add_hline(y=max_length, line=dict(color="#f472b6", dash="dash", width=2),
                  annotation_text=f"Model input length = {max_length}", annotation_font_color="#f472b6")
    fig.update_yaxes(title="Tokens after cleaning", range=[0, max(values + [max_length]) * 1.2])
    fig.update_xaxes(title="Percentile of training articles")
    return style(fig, 320, legend=False)
