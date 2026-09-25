from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

# Video lifecycle:
#   discovered -> transcript_ready -> summarized -> delivered
# Terminal side states: no_captions, skipped (model found nothing actionable),
# filtered_out (config filter), failed.
UPDATABLE_FIELDS = frozenset(
    {
        "status",
        "transcript_path",
        "transcript_source",
        "insight_json",
        "last_error",
        "delivered_at",
    }
)


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso_now() -> str:
    return utc_now().isoformat()


class Storage:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode = WAL")
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.initialize()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Storage:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _columns(self, table: str) -> set[str]:
        return {row["name"] for row in self.connection.execute(f"PRAGMA table_info({table})")}

    def _needs_rebuild(self) -> bool:
        """True if any of our tables exists with a pre-rewrite (incompatible) shape."""
        videos = self._columns("videos")
        channels = self._columns("channels")
        runs = self._columns("runs")
        if videos and "insight_json" not in videos:
            return True
        if channels and "updated_at" in channels:  # legacy channels had NOT NULL updated_at
            return True
        if runs and "discovered" not in runs:  # legacy runs used different columns
            return True
        return False

    def initialize(self) -> None:
        # A database created by the previous (pre-rewrite) pipeline has
        # incompatible tables. When any legacy shape is detected, drop every
        # table except the compatible `meta` table (which holds the watermark)
        # so they are rebuilt cleanly. Detection is by column, not version
        # number, and the create step always runs, so a half-migrated database
        # heals itself on the next open.
        if self._needs_rebuild():
            self.connection.commit()
            # Foreign keys off so dropping a parent table with legacy children
            # (e.g. video_stage_attempts referencing videos) cannot fail.
            self.connection.execute("PRAGMA foreign_keys = OFF")
            legacy_tables = [
                row["name"]
                for row in self.connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' "
                    "AND name NOT LIKE 'sqlite_%' AND name != 'meta'"
                )
            ]
            for table in legacy_tables:
                self.connection.execute(f'DROP TABLE IF EXISTS "{table}"')
            self.connection.commit()
            self.connection.execute("PRAGMA foreign_keys = ON")

        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS channels (
                channel_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                uploads_playlist_id TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                since_at TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL DEFAULT 'running',
                discovered INTEGER DEFAULT 0,
                delivered INTEGER DEFAULT 0,
                failures INTEGER DEFAULT 0,
                error TEXT
            );
            CREATE TABLE IF NOT EXISTS videos (
                video_id TEXT PRIMARY KEY,
                channel_id TEXT NOT NULL,
                channel_title TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                published_at TEXT NOT NULL,
                duration_seconds INTEGER,
                url TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'discovered',
                transcript_path TEXT,
                transcript_source TEXT,
                insight_json TEXT,
                last_error TEXT,
                discovered_run_id TEXT,
                delivered_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_videos_status ON videos(status);
            """
        )
        self.connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self.connection.commit()

    # --- meta -------------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        row = self.connection.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.connection.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        self.connection.commit()

    # --- runs -------------------------------------------------------------
    def start_run(self, since_at: datetime) -> str:
        run_id = uuid.uuid4().hex
        now = iso_now()
        self.connection.execute(
            "INSERT INTO runs(run_id, since_at, started_at, status) VALUES(?, ?, ?, 'running')",
            (run_id, since_at.astimezone(UTC).isoformat(), now),
        )
        self.connection.commit()
        return run_id

    def finish_run(
        self,
        run_id: str,
        status: str,
        *,
        discovered: int = 0,
        delivered: int = 0,
        failures: int = 0,
        error: str | None = None,
    ) -> None:
        self.connection.execute(
            """
            UPDATE runs SET finished_at = ?, status = ?, discovered = ?,
                delivered = ?, failures = ?, error = ? WHERE run_id = ?
            """,
            (iso_now(), status, discovered, delivered, failures, error, run_id),
        )
        self.connection.commit()

    # --- channels ---------------------------------------------------------
    def upsert_channel(self, channel_id: str, title: str, uploads_playlist_id: str) -> None:
        self.connection.execute(
            """
            INSERT INTO channels(channel_id, title, uploads_playlist_id) VALUES(?, ?, ?)
            ON CONFLICT(channel_id) DO UPDATE SET
                title = excluded.title,
                uploads_playlist_id = excluded.uploads_playlist_id
            """,
            (channel_id, title, uploads_playlist_id),
        )

    def get_channel(self, channel_id: str) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM channels WHERE channel_id = ?", (channel_id,)
        ).fetchone()

    # --- videos -----------------------------------------------------------
    def upsert_video(self, video: dict[str, Any], run_id: str) -> bool:
        existing = self.connection.execute(
            "SELECT * FROM videos WHERE video_id = ?", (video["video_id"],)
        ).fetchone()
        now = iso_now()
        values = {
            "channel_id": video["channel_id"],
            "channel_title": video["channel_title"],
            "title": video["title"],
            "description": video.get("description", ""),
            "published_at": video["published_at"],
            "duration_seconds": video.get("duration_seconds"),
            "url": video["url"],
        }
        if existing is None:
            self.connection.execute(
                """
                INSERT INTO videos(
                    video_id, channel_id, channel_title, title, description,
                    published_at, duration_seconds, url, discovered_run_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video["video_id"],
                    values["channel_id"],
                    values["channel_title"],
                    values["title"],
                    values["description"],
                    values["published_at"],
                    values["duration_seconds"],
                    values["url"],
                    run_id,
                    now,
                    now,
                ),
            )
            return True

        if values["duration_seconds"] is None:
            values["duration_seconds"] = existing["duration_seconds"]
        changed = {key: value for key, value in values.items() if existing[key] != value}
        if changed:
            changed["updated_at"] = now
            assignments = ", ".join(f"{key} = ?" for key in changed)
            self.connection.execute(
                f"UPDATE videos SET {assignments} WHERE video_id = ?",
                (*changed.values(), video["video_id"]),
            )
        return False

    def rows_for_ids(self, video_ids: Iterable[str]) -> list[sqlite3.Row]:
        ids = [str(value) for value in video_ids]
        if not ids:
            return []
        marks = ",".join("?" for _ in ids)
        return list(
            self.connection.execute(
                f"SELECT * FROM videos WHERE video_id IN ({marks})", tuple(ids)
            )
        )

    def existing_video_metadata(self, video_ids: Iterable[str]) -> dict[str, sqlite3.Row]:
        return {row["video_id"]: row for row in self.rows_for_ids(video_ids)}

    def known_video_ids(self, video_ids: Iterable[str]) -> set[str]:
        return set(self.existing_video_metadata(video_ids))

    def list_by_status(self, statuses: Sequence[str]) -> list[sqlite3.Row]:
        if not statuses:
            return []
        marks = ",".join("?" for _ in statuses)
        return list(
            self.connection.execute(
                f"SELECT * FROM videos WHERE status IN ({marks}) ORDER BY published_at ASC",
                tuple(statuses),
            )
        )

    def update_video(self, video_id: str, **fields: Any) -> bool:
        unknown = set(fields) - UPDATABLE_FIELDS
        if unknown:
            raise ValueError(f"Unsupported video fields: {sorted(unknown)}")
        if not fields:
            return False
        current = self.connection.execute(
            "SELECT * FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()
        if current is None:
            return False
        changed = {key: value for key, value in fields.items() if current[key] != value}
        if not changed:
            return False
        changed["updated_at"] = iso_now()
        assignments = ", ".join(f"{key} = ?" for key in changed)
        self.connection.execute(
            f"UPDATE videos SET {assignments} WHERE video_id = ?",
            (*changed.values(), video_id),
        )
        self.connection.commit()
        return True

    def set_insight(self, video_id: str, insight: dict[str, Any], status: str) -> None:
        self.update_video(
            video_id,
            insight_json=json.dumps(insight, ensure_ascii=False),
            status=status,
            last_error=None,
        )

    def commit(self) -> None:
        self.connection.commit()
