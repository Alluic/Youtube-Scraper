from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 4

_STAGE_RESUME_STATUS = {
    "classification": "discovered",
    "metadata_classification": "discovered",
    "caption": "classified",
    "captions": "classified",
    "transcript": "classified",
    "transcription": "classified",
    "summary": "transcript_ready",
    "summarization": "transcript_ready",
    "digest": "summarized",
    "synthesis": "summarized",
    "delivery": "queued",
}


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso_now() -> str:
    return utc_now().isoformat()


class Storage:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA journal_mode = WAL")
        self.initialize()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Storage:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def initialize(self) -> None:
        current = int(self.connection.execute("PRAGMA user_version").fetchone()[0])
        if current > SCHEMA_VERSION:
            raise RuntimeError(
                f"Database schema version {current} is newer than supported "
                f"version {SCHEMA_VERSION}."
            )
        migrations: tuple[Callable[[], None], ...] = (
            self._migrate_v1,
            self._migrate_v2,
            self._migrate_v3,
            self._migrate_v4,
        )
        for target_version, migration in enumerate(migrations, start=1):
            if current >= target_version:
                continue
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                migration()
                self.connection.execute(f"PRAGMA user_version = {target_version}")
            except Exception:
                self.connection.rollback()
                raise
            else:
                self.connection.commit()
                current = target_version

    def _migrate_v1(self) -> None:
        statements = (
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS channels (
                channel_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                uploads_playlist_id TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL,
                since_at TEXT,
                discovered_count INTEGER NOT NULL DEFAULT 0,
                delivered_count INTEGER NOT NULL DEFAULT 0,
                failure_count INTEGER NOT NULL DEFAULT 0,
                error TEXT
            )
            """,
            """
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
                classification_json TEXT,
                transcript_source TEXT,
                transcript_path TEXT,
                summary_json TEXT,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                discovered_run_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                delivered_at TEXT,
                FOREIGN KEY(discovered_run_id) REFERENCES runs(run_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS digest_batches (
                batch_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                video_ids_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                created_at TEXT NOT NULL,
                delivered_at TEXT,
                FOREIGN KEY(run_id) REFERENCES runs(run_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS outbox (
                outbox_id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                sequence INTEGER NOT NULL,
                payload_html TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                telegram_message_id TEXT,
                created_at TEXT NOT NULL,
                sent_at TEXT,
                UNIQUE(batch_id, sequence),
                FOREIGN KEY(batch_id) REFERENCES digest_batches(batch_id)
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_videos_status
                ON videos(status, attempts, published_at)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_outbox_status
                ON outbox(status, outbox_id)
            """,
        )
        for statement in statements:
            self.connection.execute(statement)

    def _column_names(self, table: str) -> set[str]:
        return {str(row["name"]) for row in self.connection.execute(f"PRAGMA table_info({table})")}

    def _migrate_v2(self) -> None:
        columns = self._column_names("videos")
        additions = {
            "transcript_hash": "transcript_hash TEXT",
            "transcript_version": "transcript_version TEXT",
            "caption_status": "caption_status TEXT",
            "caption_checked_at": "caption_checked_at TEXT",
            "duplicate_of_video_id": "duplicate_of_video_id TEXT",
            "duplicate_provenance_json": "duplicate_provenance_json TEXT",
            "failed_stage": "failed_stage TEXT",
            "resume_status": "resume_status TEXT",
            "terminal_failure": (
                "terminal_failure INTEGER NOT NULL DEFAULT 0 CHECK (terminal_failure IN (0, 1))"
            ),
        }
        for name, definition in additions.items():
            if name not in columns:
                self.connection.execute(f"ALTER TABLE videos ADD COLUMN {definition}")

        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS video_stage_attempts (
                video_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                terminal_failure INTEGER NOT NULL DEFAULT 0
                    CHECK (terminal_failure IN (0, 1)),
                updated_at TEXT NOT NULL,
                PRIMARY KEY(video_id, stage),
                FOREIGN KEY(video_id) REFERENCES videos(video_id) ON DELETE CASCADE
            )
            """
        )
        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_videos_processing
                ON videos(status, terminal_failure, published_at)
            """
        )
        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_videos_transcript_hash
                ON videos(transcript_hash, transcript_version)
            """
        )
        self.connection.execute(
            """
            UPDATE videos
            SET failed_stage = CASE
                    WHEN summary_json IS NOT NULL THEN 'digest'
                    WHEN transcript_path IS NOT NULL THEN 'summarization'
                    WHEN classification_json IS NOT NULL THEN 'transcription'
                    ELSE 'classification'
                END,
                resume_status = CASE
                    WHEN summary_json IS NOT NULL THEN 'summarized'
                    WHEN transcript_path IS NOT NULL THEN 'transcript_ready'
                    WHEN classification_json IS NOT NULL THEN 'classified'
                    ELSE 'discovered'
                END
            WHERE status = 'failed'
              AND (failed_stage IS NULL OR resume_status IS NULL)
            """
        )
        self.connection.execute(
            """
            INSERT OR IGNORE INTO video_stage_attempts(
                video_id, stage, attempts, last_error, terminal_failure, updated_at
            )
            SELECT
                video_id,
                failed_stage,
                CASE WHEN attempts > 0 THEN attempts ELSE 1 END,
                last_error,
                terminal_failure,
                updated_at
            FROM videos
            WHERE status = 'failed' AND failed_stage IS NOT NULL
            """
        )

    def _migrate_v3(self) -> None:
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_cache (
                cache_key TEXT PRIMARY KEY,
                artifact_kind TEXT NOT NULL,
                scope_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                transcript_hash TEXT,
                transcript_version TEXT,
                model TEXT,
                artifact_version TEXT,
                sequence INTEGER,
                provenance_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_analysis_cache_scope
                ON analysis_cache(artifact_kind, scope_id, sequence)
            """
        )
        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_analysis_cache_transcript
                ON analysis_cache(transcript_hash, transcript_version)
            """
        )

    def _migrate_v4(self) -> None:
        columns = self._column_names("videos")
        if "summary_artifact_version" not in columns:
            self.connection.execute(
                "ALTER TABLE videos ADD COLUMN summary_artifact_version TEXT"
            )
        self.connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_videos_summary_artifact
                ON videos(status, summary_artifact_version, delivered_at)
            """
        )

    def get_meta(self, key: str) -> str | None:
        row = self.connection.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.connection.execute(
            """
            INSERT INTO meta(key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
        self.connection.commit()

    def start_run(self, since_at: datetime) -> str:
        run_id = str(uuid.uuid4())
        self.connection.execute(
            "INSERT INTO runs(run_id, started_at, status, since_at) VALUES (?, ?, 'running', ?)",
            (run_id, iso_now(), since_at.isoformat()),
        )
        self.connection.commit()
        return run_id

    def finish_run(
        self,
        run_id: str,
        status: str,
        discovered_count: int = 0,
        delivered_count: int = 0,
        failure_count: int = 0,
        error: str | None = None,
    ) -> None:
        self.connection.execute(
            """
            UPDATE runs
            SET finished_at = ?, status = ?, discovered_count = ?,
                delivered_count = ?, failure_count = ?, error = ?
            WHERE run_id = ?
            """,
            (
                iso_now(),
                status,
                discovered_count,
                delivered_count,
                failure_count,
                error,
                run_id,
            ),
        )
        self.connection.commit()

    def mark_stale_runs_interrupted(
        self,
        error: str = "Process ended before the run completed.",
    ) -> int:
        now = iso_now()
        cursor = self.connection.execute(
            """
            UPDATE runs
            SET finished_at = ?, status = 'interrupted',
                error = COALESCE(error, ?)
            WHERE status = 'running'
            """,
            (now, error[:2000]),
        )
        self.connection.commit()
        return max(0, cursor.rowcount)

    def upsert_channel(self, channel_id: str, title: str, uploads_playlist_id: str) -> None:
        self.connection.execute(
            """
            INSERT INTO channels(channel_id, title, uploads_playlist_id, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(channel_id) DO UPDATE SET
                title = excluded.title,
                uploads_playlist_id = excluded.uploads_playlist_id,
                updated_at = excluded.updated_at
            """,
            (channel_id, title, uploads_playlist_id, iso_now()),
        )

    def get_channel(self, channel_id: str) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM channels WHERE channel_id = ?", (channel_id,)
        ).fetchone()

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

    def existing_video_metadata(
        self,
        video_ids: Iterable[str],
    ) -> dict[str, sqlite3.Row]:
        return {row["video_id"]: row for row in self.rows_for_ids(video_ids)}

    def known_video_ids(self, video_ids: Iterable[str]) -> set[str]:
        return set(self.existing_video_metadata(video_ids))

    def missing_video_ids(self, video_ids: Iterable[str]) -> set[str]:
        values = {str(video_id) for video_id in video_ids}
        return values - self.known_video_ids(values)

    def commit(self) -> None:
        self.connection.commit()

    def list_processing_candidates(self, max_attempts: int) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT * FROM videos
                WHERE status IN ('discovered', 'failed', 'classified', 'transcript_ready')
                  AND terminal_failure = 0
                  AND attempts < ?
                ORDER BY published_at ASC
                """,
                (max_attempts,),
            )
        )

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
        allowed = {
            "status",
            "classification_json",
            "transcript_source",
            "transcript_path",
            "transcript_hash",
            "transcript_version",
            "caption_status",
            "caption_checked_at",
            "summary_json",
            "summary_artifact_version",
            "last_error",
            "attempts",
            "delivered_at",
            "duplicate_of_video_id",
            "duplicate_provenance_json",
            "failed_stage",
            "resume_status",
            "terminal_failure",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Unsupported video fields: {sorted(unknown)}")
        if not fields:
            return False
        current = self.connection.execute(
            "SELECT * FROM videos WHERE video_id = ?",
            (video_id,),
        ).fetchone()
        if current is None:
            return False
        changed = {key: value for key, value in fields.items() if current[key] != value}
        if not changed:
            return False
        fields = changed
        fields["updated_at"] = iso_now()
        assignments = ", ".join(f"{key} = ?" for key in fields)
        values = [fields[key] for key in fields]
        self.connection.execute(
            f"UPDATE videos SET {assignments} WHERE video_id = ?",
            (*values, video_id),
        )
        self.connection.commit()
        return True

    def set_json(self, video_id: str, field: str, value: dict[str, Any], **extra: Any) -> None:
        if field not in {"classification_json", "summary_json"}:
            raise ValueError(field)
        self.update_video(video_id, **{field: json.dumps(value, ensure_ascii=False), **extra})

    def reset_stale_undelivered_summaries(self, artifact_version: str) -> list[str]:
        """Return stale canonical summaries to the analysis queue without replaying delivery."""
        rows = list(
            self.connection.execute(
                """
                SELECT video_id
                FROM videos
                WHERE status = 'summarized'
                  AND delivered_at IS NULL
                  AND duplicate_of_video_id IS NULL
                  AND summary_json IS NOT NULL
                  AND transcript_path IS NOT NULL
                  AND (
                      summary_artifact_version IS NULL
                      OR summary_artifact_version != ?
                  )
                ORDER BY published_at ASC, video_id ASC
                """,
                (artifact_version,),
            )
        )
        video_ids = [str(row["video_id"]) for row in rows]
        if not video_ids:
            return []
        marks = ",".join("?" for _ in video_ids)
        now = iso_now()
        with self.connection:
            self.connection.execute(
                f"""
                UPDATE videos
                SET status = 'transcript_ready',
                    last_error = NULL,
                    failed_stage = NULL,
                    resume_status = NULL,
                    terminal_failure = 0,
                    updated_at = ?
                WHERE video_id IN ({marks})
                """,
                (now, *video_ids),
            )
            self.connection.execute(
                f"""
                DELETE FROM video_stage_attempts
                WHERE video_id IN ({marks})
                  AND stage IN ('summary', 'summarization')
                """,
                tuple(video_ids),
            )
        return video_ids

    @staticmethod
    def _infer_resume_status(row: sqlite3.Row, stage: str | None = None) -> str:
        if row["resume_status"]:
            return str(row["resume_status"])
        if stage:
            mapped = _STAGE_RESUME_STATUS.get(stage.casefold())
            if mapped:
                return mapped
        status = str(row["status"])
        if status != "failed":
            return status
        if row["summary_json"] is not None:
            return "summarized"
        if row["transcript_path"] is not None:
            return "transcript_ready"
        if row["classification_json"] is not None:
            return "classified"
        return "discovered"

    @staticmethod
    def _infer_failure_stage(row: sqlite3.Row) -> str:
        if row["failed_stage"]:
            return str(row["failed_stage"])
        status = str(row["status"])
        by_status = {
            "discovered": "classification",
            "classified": "transcription",
            "transcript_ready": "summarization",
            "summarized": "digest",
            "queued": "delivery",
        }
        if status in by_status:
            return by_status[status]
        if row["summary_json"] is not None:
            return "digest"
        if row["transcript_path"] is not None:
            return "summarization"
        if row["classification_json"] is not None:
            return "transcription"
        return "classification"

    def get_stage_attempts(self, video_id: str, stage: str) -> int:
        row = self.connection.execute(
            """
            SELECT attempts
            FROM video_stage_attempts
            WHERE video_id = ? AND stage = ?
            """,
            (video_id, stage),
        ).fetchone()
        return int(row["attempts"]) if row else 0

    def record_stage_failure(
        self,
        video_id: str,
        stage: str,
        error: str,
        max_attempts: int,
        *,
        resume_status: str | None = None,
    ) -> bool:
        stage = stage.strip()
        if not stage:
            raise ValueError("Failure stage is required.")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        row = self.connection.execute(
            "SELECT * FROM videos WHERE video_id = ?",
            (video_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown video: {video_id}")
        attempts = self.get_stage_attempts(video_id, stage) + 1
        terminal = attempts >= max_attempts
        checkpoint = resume_status or self._infer_resume_status(row, stage)
        now = iso_now()
        message = error[:2000]
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO video_stage_attempts(
                    video_id, stage, attempts, last_error,
                    terminal_failure, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_id, stage) DO UPDATE SET
                    attempts = excluded.attempts,
                    last_error = excluded.last_error,
                    terminal_failure = excluded.terminal_failure,
                    updated_at = excluded.updated_at
                """,
                (video_id, stage, attempts, message, int(terminal), now),
            )
            self.connection.execute(
                """
                UPDATE videos
                SET status = ?, attempts = ?, last_error = ?,
                    failed_stage = ?, resume_status = ?,
                    terminal_failure = ?, updated_at = ?
                WHERE video_id = ?
                """,
                (
                    "failed" if terminal else checkpoint,
                    attempts,
                    message,
                    stage,
                    checkpoint,
                    int(terminal),
                    now,
                    video_id,
                ),
            )
        return terminal

    def clear_stage_failure(
        self,
        video_id: str,
        stage: str,
        *,
        status: str | None = None,
    ) -> bool:
        row = self.connection.execute(
            "SELECT * FROM videos WHERE video_id = ?",
            (video_id,),
        ).fetchone()
        if row is None:
            return False
        matching_failure = row["failed_stage"] == stage
        target_status = status
        if target_status is None and row["status"] == "failed" and matching_failure:
            target_status = self._infer_resume_status(row, stage)
        now = iso_now()
        with self.connection:
            deleted = self.connection.execute(
                """
                DELETE FROM video_stage_attempts
                WHERE video_id = ? AND stage = ?
                """,
                (video_id, stage),
            ).rowcount
            if matching_failure:
                self.connection.execute(
                    """
                    UPDATE videos
                    SET status = COALESCE(?, status), attempts = 0,
                        last_error = NULL, failed_stage = NULL,
                        resume_status = NULL, terminal_failure = 0,
                        updated_at = ?
                    WHERE video_id = ?
                    """,
                    (target_status, now, video_id),
                )
            elif target_status is not None:
                self.connection.execute(
                    """
                    UPDATE videos SET status = ?, updated_at = ?
                    WHERE video_id = ?
                    """,
                    (target_status, now, video_id),
                )
        return bool(deleted or matching_failure or target_status is not None)

    def resume_failed_video(
        self,
        video_id: str,
        *,
        reset_attempts: bool = False,
    ) -> str:
        row = self.connection.execute(
            "SELECT * FROM videos WHERE video_id = ?",
            (video_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown video: {video_id}")
        stage = str(row["failed_stage"] or self._infer_failure_stage(row))
        checkpoint = self._infer_resume_status(row, stage)
        now = iso_now()
        with self.connection:
            if reset_attempts:
                self.connection.execute(
                    """
                    DELETE FROM video_stage_attempts
                    WHERE video_id = ? AND stage = ?
                    """,
                    (video_id, stage),
                )
            else:
                self.connection.execute(
                    """
                    UPDATE video_stage_attempts
                    SET terminal_failure = 0, updated_at = ?
                    WHERE video_id = ? AND stage = ?
                    """,
                    (now, video_id, stage),
                )
            self.connection.execute(
                """
                UPDATE videos
                SET status = ?, attempts = CASE WHEN ? THEN 0 ELSE attempts END,
                    terminal_failure = 0, updated_at = ?
                WHERE video_id = ?
                """,
                (checkpoint, int(reset_attempts), now, video_id),
            )
        return checkpoint

    def record_failure(self, video_id: str, error: str) -> None:
        row = self.connection.execute(
            "SELECT * FROM videos WHERE video_id = ?", (video_id,)
        ).fetchone()
        if row is None:
            return
        stage = self._infer_failure_stage(row)
        attempts = self.get_stage_attempts(video_id, stage) + 1
        checkpoint = self._infer_resume_status(row, stage)
        now = iso_now()
        message = error[:2000]
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO video_stage_attempts(
                    video_id, stage, attempts, last_error,
                    terminal_failure, updated_at
                ) VALUES (?, ?, ?, ?, 0, ?)
                ON CONFLICT(video_id, stage) DO UPDATE SET
                    attempts = excluded.attempts,
                    last_error = excluded.last_error,
                    terminal_failure = 0,
                    updated_at = excluded.updated_at
                """,
                (video_id, stage, attempts, message, now),
            )
            self.connection.execute(
                """
                UPDATE videos
                SET status = 'failed', attempts = ?, last_error = ?,
                    failed_stage = ?, resume_status = ?,
                    terminal_failure = 0, updated_at = ?
                WHERE video_id = ?
                """,
                (attempts, message, stage, checkpoint, now, video_id),
            )

    def set_duplicate_provenance(
        self,
        video_id: str,
        duplicate_of_video_id: str | None,
        provenance: dict[str, Any] | None = None,
    ) -> bool:
        serialized = (
            json.dumps(provenance, ensure_ascii=False, sort_keys=True)
            if provenance is not None
            else None
        )
        return self.update_video(
            video_id,
            duplicate_of_video_id=duplicate_of_video_id,
            duplicate_provenance_json=serialized,
        )

    def find_transcript_match(
        self,
        transcript_hash: str,
        transcript_version: str | None = None,
        *,
        exclude_video_id: str | None = None,
    ) -> sqlite3.Row | None:
        conditions = ["transcript_hash = ?"]
        values: list[Any] = [transcript_hash]
        if transcript_version is not None:
            conditions.append("transcript_version = ?")
            values.append(transcript_version)
        if exclude_video_id is not None:
            conditions.append("video_id != ?")
            values.append(exclude_video_id)
        return self.connection.execute(
            f"""
            SELECT * FROM videos
            WHERE {" AND ".join(conditions)}
            ORDER BY
                CASE status
                    WHEN 'delivered' THEN 0
                    WHEN 'summarized' THEN 1
                    WHEN 'transcript_ready' THEN 2
                    ELSE 3
                END,
                created_at ASC
            LIMIT 1
            """,
            values,
        ).fetchone()

    def get_analysis_cache(self, cache_key: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT payload_json FROM analysis_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        payload = json.loads(row["payload_json"])
        if not isinstance(payload, dict):
            raise ValueError(f"Analysis cache entry {cache_key!r} is not a JSON object.")
        return payload

    def get_analysis_cache_record(self, cache_key: str) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM analysis_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()

    def put_analysis_cache(
        self,
        cache_key: str,
        artifact_kind: str,
        scope_id: str,
        payload_dict: dict[str, Any],
        *,
        transcript_hash: str | None = None,
        transcript_version: str | None = None,
        model: str | None = None,
        artifact_version: str | None = None,
        sequence: int | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> None:
        if not cache_key:
            raise ValueError("cache_key is required.")
        if not artifact_kind:
            raise ValueError("artifact_kind is required.")
        if not scope_id:
            raise ValueError("scope_id is required.")
        if not isinstance(payload_dict, dict):
            raise TypeError("payload_dict must be a dictionary.")
        now = iso_now()
        payload_json = json.dumps(
            payload_dict,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        provenance_json = (
            json.dumps(
                provenance,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            if provenance is not None
            else None
        )
        self.connection.execute(
            """
            INSERT INTO analysis_cache(
                cache_key, artifact_kind, scope_id, payload_json,
                transcript_hash, transcript_version, model,
                artifact_version, sequence, provenance_json,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                artifact_kind = excluded.artifact_kind,
                scope_id = excluded.scope_id,
                payload_json = excluded.payload_json,
                transcript_hash = excluded.transcript_hash,
                transcript_version = excluded.transcript_version,
                model = excluded.model,
                artifact_version = excluded.artifact_version,
                sequence = excluded.sequence,
                provenance_json = excluded.provenance_json,
                updated_at = excluded.updated_at
            """,
            (
                cache_key,
                artifact_kind,
                scope_id,
                payload_json,
                transcript_hash,
                transcript_version,
                model,
                artifact_version,
                sequence,
                provenance_json,
                now,
                now,
            ),
        )
        self.connection.commit()

    def delete_analysis_cache(
        self,
        *,
        artifact_kind: str | None = None,
        scope_id: str | None = None,
        transcript_hash: str | None = None,
    ) -> int:
        conditions: list[str] = []
        values: list[str] = []
        if artifact_kind is not None:
            conditions.append("artifact_kind = ?")
            values.append(artifact_kind)
        if scope_id is not None:
            conditions.append("scope_id = ?")
            values.append(scope_id)
        if transcript_hash is not None:
            conditions.append("transcript_hash = ?")
            values.append(transcript_hash)
        if not conditions:
            raise ValueError("At least one analysis-cache filter is required.")
        cursor = self.connection.execute(
            f"DELETE FROM analysis_cache WHERE {' AND '.join(conditions)}",
            values,
        )
        self.connection.commit()
        return max(0, cursor.rowcount)

    def summarized_unqueued(self) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                "SELECT * FROM videos WHERE status = 'summarized' ORDER BY published_at ASC"
            )
        )

    def queue_batch(self, run_id: str, video_ids: Sequence[str], messages: Sequence[str]) -> str:
        batch_id = str(uuid.uuid4())
        now = iso_now()
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO digest_batches(batch_id, run_id, video_ids_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (batch_id, run_id, json.dumps(list(video_ids)), now),
            )
            self.connection.executemany(
                """
                INSERT INTO outbox(batch_id, sequence, payload_html, created_at)
                VALUES (?, ?, ?, ?)
                """,
                [(batch_id, sequence, payload, now) for sequence, payload in enumerate(messages)],
            )
            marks = ",".join("?" for _ in video_ids)
            if video_ids:
                self.connection.execute(
                    f"UPDATE videos SET status = 'queued', updated_at = ? "
                    f"WHERE video_id IN ({marks})",
                    (now, *video_ids),
                )
        return batch_id

    def pending_outbox(self) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                "SELECT * FROM outbox WHERE status = 'pending' ORDER BY outbox_id ASC"
            )
        )

    def mark_outbox_sent(self, outbox_id: int, telegram_message_id: str) -> None:
        self.connection.execute(
            """
            UPDATE outbox
            SET status = 'sent', telegram_message_id = ?, sent_at = ?
            WHERE outbox_id = ?
            """,
            (telegram_message_id, iso_now(), outbox_id),
        )
        self.connection.commit()

    def complete_delivered_batches(self) -> int:
        rows = list(
            self.connection.execute(
                """
                SELECT b.batch_id, b.video_ids_json
                FROM digest_batches b
                WHERE b.status = 'queued'
                  AND NOT EXISTS (
                    SELECT 1 FROM outbox o
                    WHERE o.batch_id = b.batch_id AND o.status != 'sent'
                  )
                """
            )
        )
        delivered = 0
        now = iso_now()
        with self.connection:
            for row in rows:
                video_ids = json.loads(row["video_ids_json"])
                self.connection.execute(
                    "UPDATE digest_batches SET status = 'delivered', delivered_at = ? "
                    "WHERE batch_id = ?",
                    (now, row["batch_id"]),
                )
                if video_ids:
                    marks = ",".join("?" for _ in video_ids)
                    self.connection.execute(
                        f"UPDATE videos SET status = 'delivered', delivered_at = ?, updated_at = ? "
                        f"WHERE video_id IN ({marks})",
                        (now, now, *video_ids),
                    )
                    delivered += len(video_ids)
        return delivered

    def cleanup_transcripts(self, transcript_dir: Path, retention_days: int) -> int:
        cutoff = utc_now() - timedelta(days=retention_days)
        removed = 0
        for path in transcript_dir.glob("*.txt"):
            modified = datetime.fromtimestamp(path.stat().st_mtime, UTC)
            if modified < cutoff:
                path.unlink(missing_ok=True)
                self.connection.execute(
                    """
                    UPDATE videos
                    SET transcript_path = NULL, updated_at = ?
                    WHERE transcript_path = ?
                    """,
                    (iso_now(), str(path)),
                )
                removed += 1
        self.connection.commit()
        return removed

    def permanently_failed(self, max_attempts: int) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT * FROM videos
                WHERE terminal_failure = 1
                   OR (status = 'failed' AND attempts >= ?)
                ORDER BY published_at ASC
                """,
                (max_attempts,),
            )
        )

    def rows_for_ids(self, video_ids: Iterable[str]) -> list[sqlite3.Row]:
        values = list(dict.fromkeys(str(video_id) for video_id in video_ids))
        if not values:
            return []
        rows: list[sqlite3.Row] = []
        for offset in range(0, len(values), 900):
            batch = values[offset : offset + 900]
            marks = ",".join("?" for _ in batch)
            rows.extend(
                self.connection.execute(
                    f"SELECT * FROM videos WHERE video_id IN ({marks})",
                    batch,
                )
            )
        return sorted(rows, key=lambda row: str(row["published_at"]))
