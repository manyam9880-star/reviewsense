"""SQLite storage for the analysis history.

Times are stored in UTC (ISO 8601) and converted to the display time zone
only when shown, so the history stays correct if the server time zone changes.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pandas as pd

from core import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT    NOT NULL,
    article_text     TEXT    NOT NULL,
    preview          TEXT    NOT NULL,
    char_count       INTEGER NOT NULL,
    word_count       INTEGER NOT NULL,
    prediction       TEXT    NOT NULL CHECK (prediction IN ('REAL', 'FAKE')),
    confidence       REAL    NOT NULL,
    real_probability REAL    NOT NULL,
    fake_probability REAL    NOT NULL,
    model            TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analyses_created_at ON analyses (created_at);
"""

HISTORY_COLUMNS = ["id", "created_at", "preview", "prediction", "confidence",
                   "real_probability", "fake_probability", "model", "word_count", "char_count"]


def _connect() -> sqlite3.Connection:
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(config.DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    with closing(_connect()) as connection, connection:
        connection.executescript(SCHEMA)


def make_preview(text: str, length: int = 120) -> str:
    single_line = re.sub(r"\s+", " ", text).strip()
    return single_line if len(single_line) <= length else single_line[: length - 1].rstrip() + "…"


def insert_analysis(article_text: str, result: dict) -> int:
    """Save one successful prediction and return its id."""
    stored_text = article_text.strip()[: config.MAX_STORED_CHARS]
    row = (
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        stored_text,
        make_preview(stored_text),
        len(article_text),
        len(article_text.split()),
        result["predicted_label"],
        float(result["confidence"]),
        float(result["real_probability"]),
        float(result["fake_probability"]),
        result["selected_model"],
    )
    with closing(_connect()) as connection, connection:
        cursor = connection.execute(
            """INSERT INTO analyses (created_at, article_text, preview, char_count, word_count,
                                     prediction, confidence, real_probability, fake_probability, model)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            row,
        )
        return int(cursor.lastrowid)


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def fetch_history(search: str = "", label: str = "All", model: str = "All",
                  newest_first: bool = True, limit: int | None = None) -> pd.DataFrame:
    """History rows as a DataFrame with a local-time column added."""
    query = f"SELECT {', '.join(HISTORY_COLUMNS)} FROM analyses WHERE 1 = 1"
    params: list = []
    if search.strip():
        query += " AND article_text LIKE ? ESCAPE '\\'"
        params.append(f"%{_escape_like(search.strip())}%")
    if label in ("REAL", "FAKE"):
        query += " AND prediction = ?"
        params.append(label)
    if model and model != "All":
        query += " AND model = ?"
        params.append(model)
    query += f" ORDER BY created_at {'DESC' if newest_first else 'ASC'}, id {'DESC' if newest_first else 'ASC'}"
    if limit:
        query += " LIMIT ?"
        params.append(int(limit))
    with closing(_connect()) as connection:
        frame = pd.read_sql_query(query, connection, params=params)
    return add_local_time(frame)


def add_local_time(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if frame.empty:
        frame["local_time"] = pd.Series(dtype="datetime64[ns]")
        frame["time_label"] = pd.Series(dtype="object")
        return frame
    frame["local_time"] = pd.to_datetime(frame["created_at"], utc=True).dt.tz_convert(config.DISPLAY_TZ)
    frame["time_label"] = frame["local_time"].dt.strftime("%d %b %Y, %I:%M %p")
    return frame


def get_analysis(analysis_id: int) -> dict | None:
    with closing(_connect()) as connection:
        row = connection.execute("SELECT * FROM analyses WHERE id = ?", (int(analysis_id),)).fetchone()
    if row is None:
        return None
    record = dict(row)
    local = pd.Timestamp(record["created_at"]).tz_convert(config.DISPLAY_TZ)
    record["time_label"] = local.strftime("%d %b %Y, %I:%M %p")
    return record


def delete_analysis(analysis_id: int) -> bool:
    with closing(_connect()) as connection, connection:
        cursor = connection.execute("DELETE FROM analyses WHERE id = ?", (int(analysis_id),))
        return cursor.rowcount > 0


def clear_history() -> int:
    with closing(_connect()) as connection, connection:
        cursor = connection.execute("DELETE FROM analyses")
        return cursor.rowcount


def count_analyses() -> int:
    with closing(_connect()) as connection:
        return int(connection.execute("SELECT COUNT(*) FROM analyses").fetchone()[0])


def models_in_history() -> list[str]:
    with closing(_connect()) as connection:
        rows = connection.execute("SELECT DISTINCT model FROM analyses ORDER BY model").fetchall()
    return [row[0] for row in rows]


def daily_activity(days: int = 7) -> pd.DataFrame:
    """REAL / FAKE analysis counts for each of the last `days` local days (zeros included)."""
    today = datetime.now(config.DISPLAY_TZ).date()
    start_day = today - timedelta(days=days - 1)
    since_utc = (datetime.now(timezone.utc) - timedelta(days=days + 1)).isoformat(timespec="seconds")
    with closing(_connect()) as connection:
        frame = pd.read_sql_query(
            "SELECT created_at, prediction FROM analyses WHERE created_at >= ?", connection, params=[since_utc])
    all_days = pd.date_range(start_day, today, freq="D").date
    result = pd.DataFrame({"day": all_days})
    if frame.empty:
        result["REAL"] = 0
        result["FAKE"] = 0
    else:
        frame["day"] = pd.to_datetime(frame["created_at"], utc=True).dt.tz_convert(config.DISPLAY_TZ).dt.date
        counts = frame.groupby(["day", "prediction"]).size().unstack(fill_value=0)
        for label in ("REAL", "FAKE"):
            values = counts[label] if label in counts.columns else pd.Series(dtype=int)
            result[label] = [int(values.get(day, 0)) for day in all_days]
    result["total"] = result["REAL"] + result["FAKE"]
    return result
