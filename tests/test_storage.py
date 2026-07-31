import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from youtube_digest.storage import SCHEMA_VERSION, Storage


def video() -> dict:
    return {
        "video_id": "abc123",
        "channel_id": "channel",
        "channel_title": "Macro Channel",
        "title": "Inflation update",
        "description": "Rates and markets",
        "published_at": "2026-07-30T10:00:00+00:00",
        "duration_seconds": 600,
        "url": "https://www.youtube.com/watch?v=abc123",
    }


def test_video_upsert_is_idempotent(tmp_path: Path) -> None:
    with Storage(tmp_path / "state.db") as storage:
        run_id = storage.start_run(datetime.now(UTC))

        assert storage.upsert_video(video(), run_id) is True
        assert storage.upsert_video(video(), run_id) is False
        storage.commit()

        rows = storage.list_processing_candidates(3)
        assert len(rows) == 1
        assert rows[0]["video_id"] == "abc123"


def test_outbox_completes_batch_and_video(tmp_path: Path) -> None:
    with Storage(tmp_path / "state.db") as storage:
        run_id = storage.start_run(datetime.now(UTC))
        storage.upsert_video(video(), run_id)
        storage.commit()
        storage.update_video("abc123", status="summarized", summary_json="{}")

        storage.queue_batch(run_id, ["abc123"], ["one", "two"])
        pending = storage.pending_outbox()
        assert len(pending) == 2
        assert storage.complete_delivered_batches() == 0

        for item in pending:
            storage.mark_outbox_sent(item["outbox_id"], str(item["outbox_id"]))

        assert storage.complete_delivered_batches() == 1
        row = storage.rows_for_ids(["abc123"])[0]
        assert row["status"] == "delivered"
        assert not storage.pending_outbox()


def test_schema_migration_is_idempotent_and_preserves_legacy_failures(
    tmp_path: Path,
) -> None:
    path = tmp_path / "legacy.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE runs (
            run_id TEXT PRIMARY KEY,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            status TEXT NOT NULL,
            since_at TEXT,
            discovered_count INTEGER NOT NULL DEFAULT 0,
            delivered_count INTEGER NOT NULL DEFAULT 0,
            failure_count INTEGER NOT NULL DEFAULT 0,
            error TEXT
        );
        CREATE TABLE videos (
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
            delivered_at TEXT
        );
        INSERT INTO runs(run_id, started_at, status)
        VALUES ('legacy-run', '2026-07-30T10:00:00+00:00', 'running');
        INSERT INTO videos(
            video_id, channel_id, channel_title, title, published_at, url,
            status, classification_json, transcript_path, attempts, last_error,
            discovered_run_id, created_at, updated_at
        ) VALUES (
            'legacy-video', 'channel', 'Channel', 'Legacy',
            '2026-07-30T10:00:00+00:00', 'https://example.test/video',
            'failed', '{}', 'C:\\transcripts\\legacy-video.txt', 2, 'bad json',
            'legacy-run', '2026-07-30T10:00:00+00:00',
            '2026-07-30T11:00:00+00:00'
        );
        PRAGMA user_version = 0;
        """
    )
    connection.close()

    with Storage(path) as storage:
        assert storage.connection.execute("PRAGMA user_version").fetchone()[0] == (SCHEMA_VERSION)
        row = storage.rows_for_ids(["legacy-video"])[0]
        assert row["failed_stage"] == "summarization"
        assert row["resume_status"] == "transcript_ready"
        assert row["terminal_failure"] == 0
        assert storage.get_stage_attempts("legacy-video", "summarization") == 2
        storage.initialize()

    with Storage(path) as reopened:
        assert reopened.connection.execute("PRAGMA user_version").fetchone()[0] == (SCHEMA_VERSION)
        assert reopened.get_stage_attempts("legacy-video", "summarization") == 2


def test_stage_failures_preserve_checkpoint_and_become_terminal(
    tmp_path: Path,
) -> None:
    with Storage(tmp_path / "state.db") as storage:
        run_id = storage.start_run(datetime.now(UTC))
        storage.upsert_video(video(), run_id)
        storage.commit()

        assert (
            storage.record_stage_failure(
                "abc123",
                "classification",
                "temporary model failure",
                2,
            )
            is False
        )
        row = storage.rows_for_ids(["abc123"])[0]
        assert row["status"] == "discovered"
        assert row["attempts"] == 1
        assert row["failed_stage"] == "classification"
        assert row["resume_status"] == "discovered"
        assert row["terminal_failure"] == 0

        assert (
            storage.record_stage_failure(
                "abc123",
                "classification",
                "model failed again",
                2,
            )
            is True
        )
        row = storage.rows_for_ids(["abc123"])[0]
        assert row["status"] == "failed"
        assert row["terminal_failure"] == 1
        assert not storage.list_processing_candidates(2)
        assert [item["video_id"] for item in storage.permanently_failed(2)] == ["abc123"]

        assert storage.resume_failed_video("abc123", reset_attempts=True) == "discovered"
        assert storage.get_stage_attempts("abc123", "classification") == 0
        assert storage.clear_stage_failure("abc123", "classification") is True
        row = storage.rows_for_ids(["abc123"])[0]
        assert row["status"] == "discovered"
        assert row["attempts"] == 0
        assert row["failed_stage"] is None
        assert row["last_error"] is None


def test_stage_attempts_are_independent_and_success_advances_checkpoint(
    tmp_path: Path,
) -> None:
    with Storage(tmp_path / "state.db") as storage:
        run_id = storage.start_run(datetime.now(UTC))
        storage.upsert_video(video(), run_id)
        storage.commit()

        assert not storage.record_stage_failure(
            "abc123",
            "classification",
            "temporary classifier failure",
            3,
        )
        storage.clear_stage_failure(
            "abc123",
            "classification",
            status="classified",
        )
        assert storage.get_stage_attempts("abc123", "classification") == 0

        assert not storage.record_stage_failure(
            "abc123",
            "transcription",
            "temporary transcription failure",
            3,
        )
        row = storage.rows_for_ids(["abc123"])[0]
        assert row["status"] == "classified"
        assert row["resume_status"] == "classified"
        assert storage.get_stage_attempts("abc123", "transcription") == 1

        storage.clear_stage_failure(
            "abc123",
            "transcription",
            status="transcript_ready",
        )
        row = storage.rows_for_ids(["abc123"])[0]
        assert row["status"] == "transcript_ready"
        assert row["failed_stage"] is None
        assert storage.get_stage_attempts("abc123", "transcription") == 0


def test_analysis_cache_round_trip_and_metadata(tmp_path: Path) -> None:
    with Storage(tmp_path / "state.db") as storage:
        storage.put_analysis_cache(
            "chunk:abc123:0",
            "chunk",
            "abc123",
            {"claims": ["first"]},
            transcript_hash="sha256",
            transcript_version="normalized-v1",
            model="gemma",
            artifact_version="prompt-v2",
            sequence=0,
            provenance={"source": "transcript"},
        )

        assert storage.get_analysis_cache("chunk:abc123:0") == {"claims": ["first"]}
        record = storage.get_analysis_cache_record("chunk:abc123:0")
        assert record is not None
        assert record["artifact_kind"] == "chunk"
        assert record["scope_id"] == "abc123"
        assert record["sequence"] == 0
        assert json.loads(record["provenance_json"]) == {"source": "transcript"}

        storage.put_analysis_cache(
            "chunk:abc123:0",
            "reduction",
            "abc123",
            {"claims": ["updated"]},
        )
        assert storage.get_analysis_cache("chunk:abc123:0") == {"claims": ["updated"]}
        assert storage.delete_analysis_cache(scope_id="abc123") == 1
        assert storage.get_analysis_cache("chunk:abc123:0") is None


def test_known_video_lookup_and_identical_upsert_avoid_writes(
    tmp_path: Path,
) -> None:
    with Storage(tmp_path / "state.db") as storage:
        run_id = storage.start_run(datetime.now(UTC))
        assert storage.upsert_video(video(), run_id) is True
        storage.commit()
        changes = storage.connection.total_changes

        assert storage.upsert_video(video(), run_id) is False
        assert storage.connection.total_changes == changes
        assert storage.known_video_ids(["abc123", "missing"]) == {"abc123"}
        assert storage.missing_video_ids(["abc123", "missing"]) == {"missing"}
        metadata = storage.existing_video_metadata(["abc123"])
        assert metadata["abc123"]["duration_seconds"] == 600

        changed = {**video(), "title": "Revised title"}
        assert storage.upsert_video(changed, run_id) is False
        assert storage.connection.total_changes == changes + 1
        assert storage.rows_for_ids(["abc123"])[0]["title"] == "Revised title"


def test_transcript_duplicate_caption_and_stale_run_helpers(tmp_path: Path) -> None:
    with Storage(tmp_path / "state.db") as storage:
        stale_run = storage.start_run(datetime.now(UTC))
        completed_run = storage.start_run(datetime.now(UTC))
        storage.finish_run(completed_run, "success")

        first = video()
        second = {
            **video(),
            "video_id": "def456",
            "url": "https://www.youtube.com/watch?v=def456",
        }
        storage.upsert_video(first, stale_run)
        storage.upsert_video(second, stale_run)
        storage.commit()
        storage.update_video(
            "abc123",
            transcript_hash="same-hash",
            transcript_version="normalized-v1",
            caption_status="manual_captions",
            caption_checked_at="2026-07-30T12:00:00+00:00",
        )
        storage.update_video(
            "def456",
            transcript_hash="same-hash",
            transcript_version="normalized-v1",
        )

        match = storage.find_transcript_match(
            "same-hash",
            "normalized-v1",
            exclude_video_id="def456",
        )
        assert match is not None
        assert match["video_id"] == "abc123"
        assert storage.set_duplicate_provenance(
            "def456",
            "abc123",
            {"method": "transcript_containment", "score": 0.98},
        )
        duplicate = storage.rows_for_ids(["def456"])[0]
        assert duplicate["duplicate_of_video_id"] == "abc123"
        assert json.loads(duplicate["duplicate_provenance_json"])["score"] == 0.98

        assert storage.mark_stale_runs_interrupted() == 1
        assert storage.mark_stale_runs_interrupted() == 0
        run = storage.connection.execute(
            "SELECT * FROM runs WHERE run_id = ?",
            (stale_run,),
        ).fetchone()
        assert run["status"] == "interrupted"
        assert run["finished_at"] is not None


def test_summary_artifact_migration_and_stale_undelivered_reset(tmp_path: Path) -> None:
    with Storage(tmp_path / "state.db") as storage:
        run_id = storage.start_run(datetime.now(UTC))
        current = video()
        delivered = {
            **video(),
            "video_id": "delivered456",
            "url": "https://www.youtube.com/watch?v=delivered456",
        }
        storage.upsert_video(current, run_id)
        storage.upsert_video(delivered, run_id)
        storage.commit()
        storage.update_video(
            "abc123",
            status="summarized",
            transcript_path=str(tmp_path / "abc123.txt"),
            summary_json="{}",
            summary_artifact_version="summary-v2",
        )
        storage.update_video(
            "delivered456",
            status="delivered",
            transcript_path=str(tmp_path / "delivered456.txt"),
            summary_json="{}",
            summary_artifact_version="summary-v2",
            delivered_at="2026-07-30T12:00:00+00:00",
        )

        reset = storage.reset_stale_undelivered_summaries("summary-v3")

        assert reset == ["abc123"]
        rows = {row["video_id"]: row for row in storage.rows_for_ids(["abc123", "delivered456"])}
        current_row = rows["abc123"]
        delivered_row = rows["delivered456"]
        assert current_row["status"] == "transcript_ready"
        assert current_row["summary_json"] == "{}"
        assert current_row["summary_artifact_version"] == "summary-v2"
        assert delivered_row["status"] == "delivered"
        assert delivered_row["summary_artifact_version"] == "summary-v2"


def test_current_summary_artifact_is_not_requeued(tmp_path: Path) -> None:
    with Storage(tmp_path / "state.db") as storage:
        run_id = storage.start_run(datetime.now(UTC))
        storage.upsert_video(video(), run_id)
        storage.commit()
        storage.update_video(
            "abc123",
            status="summarized",
            transcript_path=str(tmp_path / "abc123.txt"),
            summary_json="{}",
            summary_artifact_version="summary-v3",
        )

        assert storage.reset_stale_undelivered_summaries("summary-v3") == []
        assert storage.rows_for_ids(["abc123"])[0]["status"] == "summarized"
