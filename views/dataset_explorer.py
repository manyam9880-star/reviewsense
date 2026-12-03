"""Page 5 – Dataset Explorer (statistics saved by the training notebook)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core import charts, services, ui

EDA_FIGURES = [
    ("Class distribution", "eda_class_distribution.png", "Raw article counts per class before cleaning."),
    ("Subjects", "eda_subject_distribution.png",
     "Subject categories per class. They do not overlap between REAL and FAKE, so they were not used as a feature."),
    ("Article length", "eda_length_distribution.png", "Raw article and title lengths in words."),
    ("Publication dates", "eda_articles_per_month.png", "Articles published per month, by class."),
    ("Top words", "eda_top_words_per_class.png", "Most frequent words per class after preprocessing."),
    ("Data split", "data_split_distribution.png", "Training, validation and test sets."),
    ("Sequence length", "sequence_length_distribution.png", "Tokens per training article and the chosen input length."),
]


def _insights(summary: dict, cfg: dict) -> list[str]:
    raw = summary["raw_class_counts"]
    final = summary["final_class_counts"]
    raw_total, final_total = sum(raw.values()), sum(final.values())
    removed_fake = raw["FAKE"] - final["FAKE"]
    removed_real = raw["REAL"] - final["REAL"]
    removed_total = raw_total - final_total
    insights = [
        f"Cleaning removed <b>{removed_total:,}</b> records ({removed_total / raw_total:.1%} of the raw data), "
        f"mostly exact duplicates.",
        f"<b>{removed_fake:,}</b> of the removed records were FAKE and <b>{removed_real:,}</b> were REAL, so the FAKE "
        f"share fell from <b>{raw['FAKE'] / raw_total:.1%}</b> to <b>{final['FAKE'] / final_total:.1%}</b>.",
    ]
    fake_shares = {row["split"]: row["fake_%"] for row in summary.get("split", [])}
    if fake_shares and len(set(fake_shares.values())) == 1:
        insights.append(f"Stratified splitting kept the FAKE share at exactly <b>{next(iter(fake_shares.values()))}%</b> "
                        "in the training, validation and test sets.")
    missing_total = sum(summary.get("missing_values", {}).values())
    insights.append("The raw CSV files had <b>no missing values</b>." if missing_total == 0
                    else f"The raw CSV files had <b>{missing_total:,}</b> missing values, which were handled during cleaning.")
    percentiles = cfg.get("training_length_percentiles", {})
    max_length = cfg.get("max_sequence_length")
    if percentiles and max_length:
        covered = [name.upper() for name, value in percentiles.items() if value <= max_length]
        insights.append(f"The median training article has <b>{percentiles.get('p50', 0):.0f}</b> tokens after cleaning. "
                        f"With an input length of <b>{max_length}</b>, articles up to the "
                        f"<b>{covered[-1] if covered else 'P50'}</b> length fit completely; longer ones keep their beginning.")
    return insights


def render() -> None:
    status = services.system_status()
    ui.page_header("Dataset", "Explorer", "ISOT Fake News Dataset – statistics recorded during training", "database", status)

    summary = services.get_dataset_summary()
    metrics = services.get_metrics() or {}
    cfg = services.get_preprocessing_config() or {}
    if not summary:
        ui.empty_state("folder_off", "dataset_summary.json not found",
                       "The dataset statistics are saved by the training notebook in results/dataset_summary.json.")
        return

    raw = summary["raw_class_counts"]
    final = summary["final_class_counts"]
    cleaning = summary.get("cleaning_log", {})
    preprocessing = summary.get("preprocessing_log", {})

    ui.kpi_grid([
        ui.kpi_card("inventory_2", "Raw Records", f"{sum(raw.values()):,}", "Fake.csv + True.csv", "amber"),
        ui.kpi_card("cleaning_services", "Records Used", f"{sum(final.values()):,}", "After cleaning & de-duplication", "cyan"),
        ui.kpi_card("verified", "REAL Articles", f"{final['REAL']:,}", f"{final['REAL'] / sum(final.values()):.1%} of records used", "green"),
        ui.kpi_card("gpp_bad", "FAKE Articles", f"{final['FAKE']:,}", f"{final['FAKE'] / sum(final.values()):.1%} of records used", "red"),
    ])
    ui.note(f"Source: <a href='{ui.esc(summary.get('source', '#'))}' target='_blank'>{ui.esc(summary.get('dataset', 'ISOT'))}</a>. "
            "The raw articles are not bundled with the app; every number here comes from "
            "<code>dataset_summary.json</code> and the saved EDA figures.", kind="info", note_icon="info")

    left, middle, right = st.columns(3, gap="medium")
    with left:
        with ui.card("ds_raw"):
            ui.section_title("Raw class distribution", "donut_large")
            charts.show(charts.donut(raw, "raw records"), key="raw_donut")
    with middle:
        with ui.card("ds_final"):
            ui.section_title("After cleaning", "donut_small")
            charts.show(charts.donut(final, "records used"), key="final_donut")
    with right:
        with ui.card("ds_funnel"):
            ui.section_title("Cleaning pipeline", "filter_alt")
            stages = [("Raw records", cleaning.get("raw_records", sum(raw.values()))),
                      ("After de-duplication", cleaning.get("records_after_cleaning", 0)),
                      ("Final (after NLP cleaning)", preprocessing.get("final_records", sum(final.values())))]
            charts.show(charts.cleaning_funnel(stages), key="funnel_chart")

    left, right = st.columns([1.2, 1], gap="medium")
    with left:
        with ui.card("ds_split"):
            ui.section_title("Train / validation / test split", "call_split")
            charts.show(charts.split_bars(summary.get("split", [])), key="split_chart")
            split_table = pd.DataFrame(summary.get("split", []))
            if not split_table.empty:
                split_table.columns = ["Split", "Records", "REAL", "FAKE", "Share of data %", "FAKE %"]
                st.dataframe(split_table, hide_index=True)
    with right:
        with ui.card("ds_quality"):
            ui.section_title("Data quality", "rule")
            quality = pd.DataFrame([
                {"Check": "Missing values (all columns)", "Records": sum(summary.get("missing_values", {}).values())},
                {"Check": "Fully duplicated rows", "Records": summary["duplicates"]["fully_duplicated_rows"]},
                {"Check": "Duplicated title + text", "Records": summary["duplicates"]["duplicated_title_and_text"]},
                {"Check": "Duplicated text only", "Records": summary["duplicates"]["duplicated_text_only"]},
                {"Check": "Removed: duplicate title + text", "Records": cleaning.get("removed_duplicate_title_and_text", 0)},
                {"Check": "Removed: conflicting labels", "Records": cleaning.get("removed_conflicting_label_rows", 0)
                 + preprocessing.get("removed_conflicting_after_cleaning", 0)},
                {"Check": "Removed: empty after cleaning", "Records": preprocessing.get("removed_empty_after_cleaning", 0)},
                {"Check": "Removed: duplicates after cleaning", "Records": preprocessing.get("removed_duplicates_after_cleaning", 0)},
            ])
            st.dataframe(quality, hide_index=True,
                         column_config={"Records": st.column_config.NumberColumn("Records", format="%d")})
            dataset_info = metrics.get("dataset", {})
            if dataset_info:
                ui.render(ui.chips([f"Train {dataset_info['train_records']:,}",
                                    f"Validation {dataset_info['validation_records']:,}",
                                    f"Test {dataset_info['test_records']:,}"]))

    left, right = st.columns([1, 1], gap="medium")
    with left:
        with ui.card("ds_length"):
            ui.section_title("Article length after cleaning", "straighten", "training split")
            percentiles = cfg.get("training_length_percentiles")
            if percentiles:
                charts.show(charts.length_percentiles(percentiles, int(cfg.get("max_sequence_length", 300))),
                            key="length_chart")
                st.caption("Only percentiles were saved during training; the full distribution is in the "
                           "'Sequence length' figure below.")
            else:
                ui.note("Length percentiles are not in preprocessing_config.json.", kind="warning")
    with right:
        with ui.card("ds_insights"):
            ui.section_title("Insights from the data", "tips_and_updates")
            items = "".join(f"<li>{text}</li>" for text in _insights(summary, cfg))
            ui.render(f'<ul class="insights">{items}</ul>')

    with ui.card("ds_gallery"):
        ui.section_title("EDA visualizations", "photo_library", "saved by the training notebook")
        tabs = st.tabs([title for title, _, _ in EDA_FIGURES])
        for tab, (title, file_name, caption) in zip(tabs, EDA_FIGURES):
            with tab:
                ui.image_card(services.graph_path(file_name), caption)
