"""
db.py - tiny SQLite persistence (single local user, no login).

Stores: your parsed profile, the application tracker, alert settings and the
list of jobs already sent in alerts. Secrets (SMTP password, bot token, API
keys) are NOT stored here - they come from environment variables.
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

DB_PATH = os.getenv("JOBMATCH_DB", "jobmatch.db")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _conn():
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init():
    with _conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS profile (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            data TEXT NOT NULL, resume_text TEXT NOT NULL, updated TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS tracker (
            url TEXT PRIMARY KEY, status TEXT NOT NULL,
            job TEXT NOT NULL, updated TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS alert_config (
            id INTEGER PRIMARY KEY CHECK (id = 1), data TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS seen_jobs (
            url TEXT PRIMARY KEY, seen_at TEXT NOT NULL);
        """)


# ---- profile --------------------------------------------------------------
def save_profile(profile: dict, resume_text: str):
    with _conn() as c:
        c.execute("INSERT INTO profile (id, data, resume_text, updated) VALUES (1, ?, ?, ?) "
                  "ON CONFLICT(id) DO UPDATE SET data=excluded.data, "
                  "resume_text=excluded.resume_text, updated=excluded.updated",
                  (json.dumps(profile), resume_text, _now()))


def load_profile():
    with _conn() as c:
        row = c.execute("SELECT data, resume_text FROM profile WHERE id = 1").fetchone()
    return (json.loads(row["data"]), row["resume_text"]) if row else (None, "")


# ---- tracker --------------------------------------------------------------
def save_tracker_item(url: str, job: dict, status: str):
    with _conn() as c:
        c.execute("INSERT INTO tracker (url, status, job, updated) VALUES (?, ?, ?, ?) "
                  "ON CONFLICT(url) DO UPDATE SET status=excluded.status, "
                  "job=excluded.job, updated=excluded.updated",
                  (url, status, json.dumps(job), _now()))


def delete_tracker_item(url: str):
    with _conn() as c:
        c.execute("DELETE FROM tracker WHERE url = ?", (url,))


def load_tracker() -> dict:
    with _conn() as c:
        rows = c.execute("SELECT url, status, job FROM tracker ORDER BY updated DESC").fetchall()
    return {r["url"]: {"job": json.loads(r["job"]), "status": r["status"]} for r in rows}


# ---- alert settings -------------------------------------------------------
def save_alert_config(cfg: dict):
    with _conn() as c:
        c.execute("INSERT INTO alert_config (id, data) VALUES (1, ?) "
                  "ON CONFLICT(id) DO UPDATE SET data=excluded.data", (json.dumps(cfg),))


def load_alert_config() -> dict:
    with _conn() as c:
        row = c.execute("SELECT data FROM alert_config WHERE id = 1").fetchone()
    return json.loads(row["data"]) if row else {}


# ---- jobs already sent ----------------------------------------------------
def seen_urls(urls) -> set:
    urls = list(urls)
    if not urls:
        return set()
    with _conn() as c:
        q = ",".join("?" * len(urls))
        rows = c.execute(f"SELECT url FROM seen_jobs WHERE url IN ({q})", urls).fetchall()
    return {r["url"] for r in rows}


def mark_seen(urls):
    with _conn() as c:
        c.executemany("INSERT OR IGNORE INTO seen_jobs (url, seen_at) VALUES (?, ?)",
                      [(u, _now()) for u in urls])


# ---- wipe -----------------------------------------------------------------
def wipe():
    """Delete everything stored about the user."""
    with _conn() as c:
        for t in ("profile", "tracker", "alert_config", "seen_jobs"):
            c.execute(f"DELETE FROM {t}")


init()
