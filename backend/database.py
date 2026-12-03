"""SQLite history storage for pipeline predictive maintenance runs.

Stores diagnostics per pipe, with full section-wise data.
Each record is identified by a unique Pipe ID + date and time.
Different pipes or runs on the same date remain completely distinct.
"""
import datetime
import json
import sqlite3
import uuid
from pathlib import Path

DB_PATH = Path(__file__).parent / "history.db"


def _conn():
    c = sqlite3.connect(str(DB_PATH))
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    return c


def init_db():
    c = _conn()
    c.execute("""
        CREATE TABLE IF NOT EXISTS pipe_runs (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            pipe_run_id    TEXT UNIQUE NOT NULL,
            pipe_id        TEXT NOT NULL,
            pipeline_type  TEXT NOT NULL,
            created_at     TEXT NOT NULL,
            road           TEXT,
            area           TEXT,
            city           TEXT,
            section_count  INTEGER NOT NULL,
            summary_status TEXT NOT NULL,
            sections_json  TEXT NOT NULL,
            results_json   TEXT NOT NULL
        )
    """)
    c.execute("CREATE INDEX IF NOT EXISTS idx_pipe_run_id ON pipe_runs(pipe_run_id)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_pipe_id ON pipe_runs(pipe_id)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_pipeline_type ON pipe_runs(pipeline_type)")
    c.commit()
    c.close()


def save_pipe_run(
    pipe_id: str,
    pipeline_type: str,
    location: dict,
    sections: list[dict],
    results: list[dict],
    summary_status: str
) -> dict:
    """Save a full multi-section diagnostic run for a pipeline."""
    c = _conn()
    now_iso = datetime.datetime.now().isoformat()
    # Generate unique run ID: e.g. RUN-WATER-20261107-193045-A1B2
    run_uuid = uuid.uuid4().hex[:6].upper()
    date_stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    pipe_run_id = f"RUN-{pipeline_type.upper()}-{date_stamp}-{run_uuid}"

    final_pipe_id = (pipe_id or "").strip()
    if not final_pipe_id:
        road_slug = (location.get("road") or location.get("area") or "PIPE").replace(" ", "-").upper()
        final_pipe_id = f"PL-{road_slug}-{run_uuid}"

    cur = c.execute(
        """INSERT INTO pipe_runs
           (pipe_run_id, pipe_id, pipeline_type, created_at, road, area, city,
            section_count, summary_status, sections_json, results_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            pipe_run_id,
            final_pipe_id,
            pipeline_type,
            now_iso,
            location.get("road", ""),
            location.get("area", ""),
            location.get("city", ""),
            len(sections),
            summary_status.upper(),
            json.dumps(sections, default=str),
            json.dumps(results, default=str),
        ),
    )
    c.commit()
    row_id = cur.lastrowid
    c.close()

    return {
        "id": row_id,
        "pipe_run_id": pipe_run_id,
        "pipe_id": final_pipe_id,
        "created_at": now_iso,
    }


def get_pipe_runs(pipeline_type: str | None = None, limit: int = 50) -> list[dict]:
    """Retrieve list of previous diagnostic runs (summary view)."""
    c = _conn()
    if pipeline_type:
        rows = c.execute(
            """SELECT id, pipe_run_id, pipe_id, pipeline_type, created_at,
                      road, area, city, section_count, summary_status
               FROM pipe_runs
               WHERE pipeline_type = ?
               ORDER BY id DESC LIMIT ?""",
            (pipeline_type, limit),
        ).fetchall()
    else:
        rows = c.execute(
            """SELECT id, pipe_run_id, pipe_id, pipeline_type, created_at,
                      road, area, city, section_count, summary_status
               FROM pipe_runs
               ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    c.close()
    return [dict(r) for r in rows]


def get_pipe_run_by_id(run_id_or_num: str) -> dict | None:
    """Retrieve full details of a specific pipeline diagnostic run."""
    c = _conn()
    # Try by pipe_run_id first, then by primary key id
    row = c.execute(
        "SELECT * FROM pipe_runs WHERE pipe_run_id = ?", (run_id_or_num,)
    ).fetchone()

    if row is None and run_id_or_num.isdigit():
        row = c.execute(
            "SELECT * FROM pipe_runs WHERE id = ?", (int(run_id_or_num),)
        ).fetchone()

    c.close()
    if row is None:
        return None

    d = dict(row)
    secs = json.loads(d["sections_json"]) if d.get("sections_json") else []
    res = json.loads(d["results_json"]) if d.get("results_json") else []
    merged = []
    for i in range(max(len(secs), len(res))):
        s_item = secs[i] if i < len(secs) else {}
        r_item = res[i] if i < len(res) else {}
        m = {**s_item, **r_item}
        m["parameters"] = {**(s_item.get("parameters") or {}), **(r_item.get("parameters") or {})}
        merged.append(m)
    d["sections"] = merged
    d["results"] = res
    return d


def delete_pipe_runs(pipeline_type: str | None = None) -> int:
    """Delete diagnostic run history. If pipeline_type is specified, delete only for that pipeline."""
    c = _conn()
    if pipeline_type:
        clean_type = pipeline_type.strip().lower()
        cur = c.execute("DELETE FROM pipe_runs WHERE lower(pipeline_type) = ?", (clean_type,))
        deleted = cur.rowcount
        c.execute("DELETE FROM predictions WHERE lower(pipeline) = ?", (clean_type,))
    else:
        cur = c.execute("DELETE FROM pipe_runs")
        deleted = cur.rowcount
        c.execute("DELETE FROM predictions")
    c.commit()
    c.close()
    return deleted


