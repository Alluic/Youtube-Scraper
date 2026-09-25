from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest

from youtube_digest.storage import Storage, utc_now


def _video(video_id="v1", **overrides):
    base = {
        "video_id": video_id,
        "channel_id": "c1",
        "channel_title": "Macro Guy",
        "title": "Why the Fed pivots",
        "description": "macro talk",
        "published_at": "2026-08-01T10:00:00+00:00",
        "duration_seconds": 600,
        "url": f"https://www.youtube.com/watch?v={video_id}",
    }
    base.update(overrides)
    return base


def test_upsert_video_is_idempotent(tmp_path):
    with Storage(tmp_path / "db.sqlite") as storage:
        run_id = storage.start_run(utc_now())
        assert storage.upsert_video(_video(), run_id) is True
        assert storage.upsert_video(_video(), run_id) is False
        rows = storage.list_by_status(["discovered"])
        assert len(rows) == 1
        assert rows[0]["title"] == "Why the Fed pivots"


def test_channels_roundtrip(tmp_path):
    with Storage(tmp_path / "db.sqlite") as storage:
        storage.upsert_channel("c1", "Macro Guy", "UUplaylist")
        storage.commit()
        row = storage.get_channel("c1")
        assert row["uploads_playlist_id"] == "UUplaylist"


def test_update_video_and_set_insight(tmp_path):
    with Storage(tmp_path / "db.sqlite") as storage:
        run_id = storage.start_run(utc_now())
        storage.upsert_video(_video(), run_id)
        storage.update_video("v1", status="transcript_ready", transcript_path="/tmp/v1.txt")
        storage.set_insight("v1", {"relevant": True, "ideas": [1]}, status="summarized")
        row = storage.rows_for_ids(["v1"])[0]
        assert row["status"] == "summarized"
        assert "relevant" in row["insight_json"]


def test_update_video_rejects_unknown_field(tmp_path):
    with Storage(tmp_path / "db.sqlite") as storage:
        run_id = storage.start_run(utc_now())
        storage.upsert_video(_video(), run_id)
        with pytest.raises(ValueError):
            storage.update_video("v1", bogus="x")


def test_legacy_database_is_rebuilt(tmp_path):
    # Simulate a database left by the old pipeline: a videos table without
    # insight_json and a channels table with a NOT NULL updated_at column.
    db = tmp_path / "digest.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE channels (
            channel_id TEXT PRIMARY KEY, title TEXT, uploads_playlist_id TEXT,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE videos (video_id TEXT PRIMARY KEY, classification_json TEXT);
        CREATE TABLE runs (run_id TEXT PRIMARY KEY);
        CREATE TABLE video_stage_attempts (
            video_id TEXT REFERENCES videos(video_id), stage TEXT
        );
        PRAGMA user_version = 4;
        """
    )
    conn.execute("INSERT INTO meta VALUES('discovery_watermark', '2026-08-01T00:00:00+00:00')")
    conn.execute("INSERT INTO videos(video_id) VALUES('old1')")
    conn.execute("INSERT INTO video_stage_attempts VALUES('old1', 'summary')")
    conn.commit()
    conn.close()

    with Storage(db) as storage:
        # Legacy watermark is preserved; new operations that broke before now work.
        assert storage.get_meta("discovery_watermark") == "2026-08-01T00:00:00+00:00"
        storage.upsert_channel("c1", "Macro Guy", "UUplaylist")
        run_id = storage.start_run(utc_now())
        storage.finish_run(run_id, "success", discovered=1, delivered=1)
        assert "insight_json" in storage._columns("videos")


def test_half_migrated_database_self_heals(tmp_path):
    # channels dropped, runs still legacy shape, but user_version already bumped:
    # initialize must still rebuild rather than trust the version number.
    db = tmp_path / "digest.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE runs (run_id TEXT PRIMARY KEY, discovered_count INTEGER);
        CREATE TABLE videos (video_id TEXT PRIMARY KEY, classification_json TEXT);
        PRAGMA user_version = 1;
        """
    )
    conn.commit()
    conn.close()

    with Storage(db) as storage:
        storage.upsert_channel("c1", "Macro Guy", "UUplaylist")
        run_id = storage.start_run(utc_now())
        storage.finish_run(run_id, "success", discovered=2, delivered=1)
        assert "insight_json" in storage._columns("videos")
        assert "discovered" in storage._columns("runs")


def test_meta_roundtrip(tmp_path):
    with Storage(tmp_path / "db.sqlite") as storage:
        assert storage.get_meta("watermark") is None
        stamp = datetime.now(UTC).isoformat()
        storage.set_meta("watermark", stamp)
        assert storage.get_meta("watermark") == stamp
