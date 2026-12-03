"""Page 4 – Analysis History (SQLite)."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from core import config, database, services, ui

CONFIRM_KEY = "confirm_clear_history"
SELECTED_KEY = "history_selected_id"


def _delete_entry(analysis_id: int) -> None:
    if database.delete_analysis(analysis_id):
        st.session_state.pop(SELECTED_KEY, None)
        st.toast(f"Entry #{analysis_id} deleted", icon=":material/delete:")


def _ask_clear() -> None:
    st.session_state[CONFIRM_KEY] = True


def _cancel_clear() -> None:
    st.session_state[CONFIRM_KEY] = False


def _clear_all() -> None:
    removed = database.clear_history()
    st.session_state[CONFIRM_KEY] = False
    st.session_state.pop(SELECTED_KEY, None)
    st.toast(f"History cleared ({removed} entries removed)", icon=":material/delete_sweep:")


def _details(record: dict) -> None:
    label = record["prediction"]
    with ui.card("history_detail"):
        ui.section_title(f"Analysis #{record['id']}", "description", record["time_label"])
        ui.render(f'<div class="detail-head">{ui.badge(label)}<span>Model: <b>{ui.esc(record["model"])}</b></span>'
                  f'<span>{record["word_count"]:,} words · {record["char_count"]:,} characters</span></div>')
        ui.mini_stat_grid([
            ui.mini_stat("Confidence", f"{record['confidence']:.2%}", "violet", "verified_user"),
            ui.mini_stat("Fake probability", f"{record['fake_probability']:.2%}", "red", "gpp_bad"),
            ui.mini_stat("Real probability", f"{record['real_probability']:.2%}", "green", "verified"),
        ])
        ui.render(f'<div class="article-box">{ui.esc(record["article_text"])}</div>')
        if record["char_count"] > len(record["article_text"]):
            st.caption(f"Only the first {config.MAX_STORED_CHARS:,} characters were stored.")
        st.button("Delete this entry", icon=":material/delete:", key=f"delete_{record['id']}",
                  on_click=_delete_entry, args=(record["id"],))


def render() -> None:
    status = services.system_status()
    ui.page_header("Analysis", "History", "Every saved analysis, stored in a local SQLite database", "history", status)

    total = database.count_analyses()
    if total == 0:
        with ui.card("history_empty"):
            ui.empty_state("inbox", "No saved analyses yet",
                           "Each article you analyze is saved here automatically, even after the app restarts.")
            ui.nav_button("Analyze your first article", "analyzer", "history_to_analyzer", "search")
        return

    # ---------------- Filters ----------------
    with ui.card("history_filters"):
        search_col, label_col, model_col, sort_col = st.columns([2.2, 1, 1, 1.1])
        search = search_col.text_input("Search article text", key="history_search", placeholder="e.g. election",
                                       icon=":material/search:")
        label = label_col.selectbox("Prediction", ["All", "REAL", "FAKE"], key="history_label")
        model_options = ["All"] + sorted(set(config.MODEL_ORDER) | set(database.models_in_history()))
        model = model_col.selectbox("Model", model_options, key="history_model")
        order = sort_col.selectbox("Sort by date", ["Newest first", "Oldest first"], key="history_order")

    frame = database.fetch_history(search=search, label=label, model=model, newest_first=order == "Newest first")

    ui.mini_stat_grid([
        ui.mini_stat("Matching entries", f"{len(frame):,} / {total:,}", "blue", "filter_list"),
        ui.mini_stat("Predicted REAL", f"{int((frame['prediction'] == 'REAL').sum()):,}", "green", "verified"),
        ui.mini_stat("Predicted FAKE", f"{int((frame['prediction'] == 'FAKE').sum()):,}", "red", "gpp_bad"),
        ui.mini_stat("Average confidence",
                     f"{frame['confidence'].mean():.2%}" if len(frame) else "–", "violet", "speed"),
    ])

    if frame.empty:
        with ui.card("history_nomatch"):
            ui.empty_state("search_off", "No entries match these filters", "Try a different search word or filter.")
    else:
        with ui.card("history_table"):
            ui.section_title("Saved analyses", "table_rows")
            table = frame[["id", "time_label", "preview", "prediction", "confidence", "fake_probability", "model"]].copy()
            table["confidence"] *= 100
            table["fake_probability"] *= 100
            st.dataframe(
                table, hide_index=True, height=min(420, 38 + 35 * len(table)),
                column_config={
                    "id": st.column_config.NumberColumn("ID", width="small"),
                    "time_label": st.column_config.TextColumn(f"Date & time ({config.DISPLAY_TZ_NAME})"),
                    "preview": st.column_config.TextColumn("Article preview", width="large"),
                    "prediction": st.column_config.TextColumn("Prediction"),
                    "confidence": st.column_config.ProgressColumn("Confidence", format="%.2f%%",
                                                                  min_value=0, max_value=100),
                    "fake_probability": st.column_config.NumberColumn("P(FAKE)", format="%.2f%%"),
                    "model": st.column_config.TextColumn("Model"),
                },
            )

            export = frame.drop(columns=["local_time"]).rename(columns={"time_label": "local_time",
                                                                         "created_at": "created_at_utc"})
            full_rows = {row["id"]: row for row in (database.get_analysis(i) for i in frame["id"]) if row}
            export.insert(3, "article_text", [full_rows[i]["article_text"] if i in full_rows else "" for i in frame["id"]])
            stamp = datetime.now(config.DISPLAY_TZ).strftime("%Y%m%d_%H%M")
            st.download_button("Export filtered history as CSV", export.to_csv(index=False).encode("utf-8"),
                               file_name=f"reviewsense_history_{stamp}.csv", mime="text/csv",
                               icon=":material/download:", key="history_export")

        # ---------------- Details ----------------
        ids = frame["id"].tolist()
        labels = {row.id: f"#{row.id} · {row.prediction} · {row.time_label} · {row.preview[:60]}"
                  for row in frame.itertuples()}
        if st.session_state.get(SELECTED_KEY) not in ids:
            st.session_state[SELECTED_KEY] = ids[0]
        selected = st.selectbox("View complete article details", ids, key=SELECTED_KEY,
                                format_func=lambda i: labels.get(i, f"#{i}"))
        record = database.get_analysis(selected)
        if record:
            _details(record)

    # ---------------- Clear all ----------------
    with ui.card("history_danger"):
        ui.section_title("Manage history", "settings")
        if st.session_state.get(CONFIRM_KEY):
            ui.note(f"This permanently deletes <b>all {total:,} saved analyses</b>. This cannot be undone.",
                    kind="danger", note_icon="warning")
            yes_col, no_col, _ = st.columns([1, 1, 2])
            yes_col.button("Yes, delete everything", type="primary", icon=":material/delete_forever:",
                           key="confirm_clear", on_click=_clear_all, width="stretch")
            no_col.button("Cancel", key="cancel_clear", on_click=_cancel_clear, width="stretch")
        else:
            st.button("Clear all history", icon=":material/delete_sweep:", key="ask_clear", on_click=_ask_clear)
