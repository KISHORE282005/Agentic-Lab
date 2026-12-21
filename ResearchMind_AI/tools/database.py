"""SQLite database tool for research history/reports."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import settings


def _connect() -> sqlite3.Connection:
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS research_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                query TEXT NOT NULL,
                category TEXT NOT NULL,
                num_papers INTEGER NOT NULL,
                report_markdown TEXT,
                report_json TEXT,
                evaluation_json TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS papers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                paper_id TEXT,
                title TEXT,
                year INTEGER,
                doi TEXT,
                url TEXT,
                source TEXT,
                metadata_json TEXT,
                FOREIGN KEY(run_id) REFERENCES research_runs(id)
            )
            """
        )
        conn.commit()


def save_run(
    *,
    query: str,
    category: str,
    papers: List[Dict[str, Any]],
    report_markdown: str,
    report_json: Dict[str, Any],
    evaluation_json: Optional[Dict[str, Any]] = None,
) -> int:
    init_db()
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        cur = conn.execute(
            """INSERT INTO research_runs (created_at, query, category, num_papers, report_markdown, report_json, evaluation_json)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                created_at,
                query,
                category,
                len(papers),
                report_markdown,
                json.dumps(report_json, ensure_ascii=False),
                json.dumps(evaluation_json, ensure_ascii=False) if evaluation_json else None,
            ),
        )
        run_id = int(cur.lastrowid)
        for p in papers:
            conn.execute(
                """INSERT INTO papers (run_id, paper_id, title, year, doi, url, source, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    p.get("paper_id"),
                    p.get("title"),
                    p.get("publication_year"),
                    p.get("doi"),
                    p.get("url"),
                    p.get("source"),
                    json.dumps(p, ensure_ascii=False),
                ),
            )
        conn.commit()
    return run_id


def list_runs(limit: int = 20) -> List[Dict[str, Any]]:
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, created_at, query, category, num_papers FROM research_runs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_run(run_id: int) -> Optional[Dict[str, Any]]:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM research_runs WHERE id = ?", (run_id,)).fetchone()
        if not row:
            return None
        papers = conn.execute("SELECT * FROM papers WHERE run_id = ? ORDER BY id", (run_id,)).fetchall()
    data = dict(row)
    data["papers"] = [dict(p) for p in papers]
    return data
