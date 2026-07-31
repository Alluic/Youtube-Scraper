from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any

import pytest

from youtube_digest import pipeline
from youtube_digest.config import AppConfig
from youtube_digest.storage import Storage
from youtube_digest.transcripts import (
    TRANSCRIPT_NORMALIZATION_VERSION,
    normalize_transcript,
    transcript_containment_score,
    transcript_sha256,
)


class Logger:
    def __init__(self) -> None:
        self.infos: list[str] = []
        self.warnings: list[str] = []

    def info(self, message: str, *args: Any) -> None:
        self.infos.append(message % args)

    def warning(self, message: str, *args: Any, **_kwargs: Any) -> None:
        self.warnings.append(message % args)

    def error(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def exception(self, *_args: Any, **_kwargs: Any) -> None:
        pass


def _video(
    video_id: str,
    published_at: datetime,
    *,
    channel_id: str = "channel-a",
) -> dict[str, Any]:
    return {
        "video_id": video_id,
        "channel_id": channel_id,
        "channel_title": channel_id,
        "title": f"Video {video_id}",
        "description": "",
        "published_at": published_at.astimezone(UTC).isoformat(),
        "duration_seconds": 600,
        "url": f"https://www.youtube.com/watch?v={video_id}",
    }


def _insert_transcript_video(
    storage: Storage,
    run_id: str,
    transcript_dir: Path,
    video: dict[str, Any],
    transcript: str,
    *,
    status: str = "transcript_ready",
) -> Path:
    path = transcript_dir / f"{video['video_id']}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(transcript, encoding="utf-8")
    storage.upsert_video(video, run_id)
    storage.commit()
    storage.update_video(
        str(video["video_id"]),
        status=status,
        transcript_path=str(path),
        transcript_source="test",
        transcript_hash=transcript_sha256(transcript),
        transcript_version=TRANSCRIPT_NORMALIZATION_VERSION,
    )
    return path


def _transcript(words: list[str]) -> str:
    return "[00:00:00] " + " ".join(words)


def test_duplicate_grouping_enforces_channel_window_and_containment(
    tmp_path: Path,
) -> None:
    published = datetime(2026, 7, 30, 12, tzinfo=UTC)
    canonical_words = [f"w{index:03d}" for index in range(100)]
    canonical = _transcript(canonical_words)
    contained = _transcript(canonical_words[:95])
    below_threshold = _transcript([*canonical_words[:81], *(f"x{index}" for index in range(9))])
    assert transcript_containment_score(below_threshold, canonical) < 0.90

    with Storage(tmp_path / "state.db") as storage:
        run_id = storage.start_run(published)
        transcript_dir = tmp_path / "transcripts"
        cases = (
            (_video("canonical", published), canonical),
            (_video("eligible", published + timedelta(hours=2)), contained),
            (
                _video(
                    "other-channel",
                    published + timedelta(hours=2),
                    channel_id="channel-b",
                ),
                contained,
            ),
            (
                _video("outside-window", published + timedelta(hours=6, seconds=1)),
                canonical,
            ),
            (_video("below-threshold", published + timedelta(hours=1)), below_threshold),
        )
        for video, transcript in cases:
            _insert_transcript_video(
                storage,
                run_id,
                transcript_dir,
                video,
                transcript,
            )

        groups = pipeline._group_duplicate_transcripts(storage, 0.90, Logger())
        rows = {
            row["video_id"]: row
            for row in storage.rows_for_ids(video["video_id"] for video, _ in cases)
        }

    assert [video["video_id"] for video in groups["canonical"]] == ["eligible"]
    assert rows["eligible"]["duplicate_of_video_id"] == "canonical"
    assert rows["other-channel"]["duplicate_of_video_id"] is None
    assert rows["outside-window"]["duplicate_of_video_id"] is None
    assert rows["below-threshold"]["duplicate_of_video_id"] is None


def test_terminal_canonical_failure_promotes_longest_duplicate(
    tmp_path: Path,
) -> None:
    published = datetime(2026, 7, 30, 12, tzinfo=UTC)
    with Storage(tmp_path / "state.db") as storage:
        run_id = storage.start_run(published)
        transcript_dir = tmp_path / "transcripts"
        _insert_transcript_video(
            storage,
            run_id,
            transcript_dir,
            _video("failed-canonical", published),
            _transcript([f"canonical{index}" for index in range(100)]),
        )
        _insert_transcript_video(
            storage,
            run_id,
            transcript_dir,
            _video("short-child", published + timedelta(minutes=10)),
            _transcript([f"short{index}" for index in range(30)]),
        )
        _insert_transcript_video(
            storage,
            run_id,
            transcript_dir,
            _video("long-child", published + timedelta(minutes=20)),
            _transcript([f"long{index}" for index in range(60)]),
        )
        storage.update_video(
            "failed-canonical",
            status="failed",
            terminal_failure=1,
        )
        storage.set_duplicate_provenance("short-child", "failed-canonical")
        storage.set_duplicate_provenance("long-child", "failed-canonical")

        promoted = pipeline._promote_duplicate(
            storage,
            "failed-canonical",
            Logger(),
        )
        rows = {
            row["video_id"]: row
            for row in storage.rows_for_ids(["failed-canonical", "short-child", "long-child"])
        }

    assert promoted is not None
    assert promoted["video_id"] == "long-child"
    assert rows["long-child"]["duplicate_of_video_id"] is None
    assert rows["short-child"]["duplicate_of_video_id"] == "long-child"
    provenance = json.loads(rows["short-child"]["duplicate_provenance_json"])
    assert provenance["method"] == "promoted_after_canonical_failure"
    assert provenance["failed_canonical_video_id"] == "failed-canonical"


def test_digest_source_collection_preserves_duplicate_urls_and_delivery_ids(
    tmp_path: Path,
) -> None:
    published = datetime(2026, 7, 30, 12, tzinfo=UTC)
    summary = {"creator_thesis": "Rates affect markets."}
    with Storage(tmp_path / "state.db") as storage:
        run_id = storage.start_run(published)
        storage.upsert_video(_video("canonical", published), run_id)
        storage.upsert_video(
            _video("related", published + timedelta(minutes=10)),
            run_id,
        )
        storage.commit()
        storage.update_video(
            "canonical",
            status="summarized",
            summary_json=json.dumps(summary),
        )
        storage.update_video("related", status="transcript_ready")
        storage.set_duplicate_provenance(
            "related",
            "canonical",
            {"method": "test"},
        )

        ready, delivery_ids = pipeline._ready_digest_sources(storage)

    assert delivery_ids == ["canonical", "related"]
    assert [source["video_id"] for source in ready] == ["canonical"]
    assert ready[0]["related_videos"] == [
        {
            "video_id": "related",
            "title": "Video related",
            "channel_title": "channel-a",
            "url": "https://www.youtube.com/watch?v=related",
            "published_at": (published + timedelta(minutes=10)).isoformat(),
        }
    ]


def test_preview_messages_are_reused_from_persistent_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

    def fake_render(
        synthesis: dict[str, Any],
        videos: list[dict[str, Any]],
    ) -> list[str]:
        calls.append((synthesis, videos))
        return [f"render-{len(calls)}"]

    monkeypatch.setattr(pipeline, "render_digest_messages", fake_render)
    video = {
        **_video("summary", datetime(2026, 7, 30, 12, tzinfo=UTC)),
        "transcript_source": "manual_captions",
        "summary_json": json.dumps({"creator_thesis": "Rates will fall."}),
        "related_videos": [],
    }
    synthesis = {"dominant_themes": ["Rates"]}
    database = tmp_path / "state.db"

    with Storage(database) as storage:
        first = pipeline._render_cached_preview(
            storage,
            synthesis,
            [video],
            Logger(),
        )

    logger = Logger()
    with Storage(database) as storage:
        second = pipeline._render_cached_preview(
            storage,
            synthesis,
            [video],
            logger,
        )
        changed = pipeline._render_cached_preview(
            storage,
            {"dominant_themes": ["Inflation"]},
            [video],
            logger,
        )
        monkeypatch.setattr(pipeline, "PREVIEW_CACHE_VERSION", "next-renderer")
        version_changed = pipeline._render_cached_preview(
            storage,
            synthesis,
            [video],
            logger,
        )

    assert first == ["render-1"]
    assert second == first
    assert changed == ["render-2"]
    assert version_changed == ["render-3"]
    assert len(calls) == 3
    assert any("Reusing cached digest preview messages" in item for item in logger.infos)


def test_run_pipeline_no_send_renders_without_queueing_or_delivery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = AppConfig(
        data_dir=tmp_path,
        telegram_chat_id="unused",
        ollama_model="quality-model",
        performance_profile="quality",
    )
    config.ensure_directories()
    published = datetime(2026, 7, 30, 12, tzinfo=UTC)
    summary = {
        "creator_view": {
            "thesis": "Falling real yields can support Bitcoin.",
            "supporting_claim_ids": ["c1"],
        },
        "claims": [
            {
                "claim_id": "c1",
                "kind": "driver",
                "paraphrase": "The creator expects real yields to fall.",
                "transcript_excerpt": "I expect real yields to fall.",
                "timestamp_seconds": 5,
            }
        ],
        "investor_setups": [],
    }
    with Storage(config.database_path) as storage:
        setup_run = storage.start_run(published)
        storage.upsert_video(_video("preview-only", published), setup_run)
        storage.commit()
        storage.update_video(
            "preview-only",
            status="summarized",
            summary_json=json.dumps(summary),
            summary_artifact_version=pipeline.SUMMARY_ARTIFACT_VERSION,
        )
        storage.finish_run(setup_run, "success")

    class FakeOllama:
        def __init__(self, _url: str, model: str, _logger: Any) -> None:
            assert model == "quality-model"

        def ensure_running(self) -> None:
            pass

        def synthesize(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise AssertionError("single-video runs must skip cross-video synthesis")

    class FakeDiscovery:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def discover(self, _since_at: datetime, _run_id: str) -> list[str]:
            return []

    rendered: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

    def fake_render(
        synthesis: dict[str, Any],
        videos: list[dict[str, Any]],
    ) -> list[str]:
        rendered.append((synthesis, videos))
        return ["<b>Preview only</b>"]

    monkeypatch.setattr(pipeline, "OllamaClient", FakeOllama)
    monkeypatch.setattr(pipeline, "build_youtube_service", lambda _path: object())
    monkeypatch.setattr(pipeline, "YouTubeDiscovery", FakeDiscovery)
    monkeypatch.setattr(
        pipeline.WhisperTranscriber,
        "cuda_runtime_diagnostic",
        lambda: (True, "test runtime"),
    )
    monkeypatch.setattr(pipeline, "render_digest_messages", fake_render)

    result = pipeline.run_pipeline(config, Logger(), no_send=True)

    assert result.preview_messages == ["<b>Preview only</b>"]
    assert result.delivered == 0
    assert rendered[0][0] == {
        "market_signals": [],
        "watch_items": [],
        "ranked_video_ids": ["preview-only"],
    }
    assert [video["video_id"] for video in rendered[0][1]] == ["preview-only"]
    with Storage(config.database_path) as storage:
        row = storage.rows_for_ids(["preview-only"])[0]
        assert row["status"] == "summarized"
        assert row["delivered_at"] is None
        assert storage.pending_outbox() == []


def test_negative_caption_cache_expires_at_ttl_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 7, 31, 12, tzinfo=UTC)
    monkeypatch.setattr(pipeline, "utc_now", lambda: now)

    def candidate(checked_at: datetime, status: str = "missing") -> dict[str, str]:
        return {
            "caption_status": status,
            "caption_checked_at": checked_at.isoformat(),
        }

    assert pipeline._caption_negative_is_fresh(
        candidate(now - timedelta(hours=5, minutes=59)),
        6,
    )
    assert not pipeline._caption_negative_is_fresh(
        candidate(now - timedelta(hours=6)),
        6,
    )
    assert not pipeline._caption_negative_is_fresh(
        candidate(now + timedelta(seconds=1)),
        6,
    )
    assert not pipeline._caption_negative_is_fresh(candidate(now, "error"), 6)
    assert not pipeline._caption_negative_is_fresh(candidate(now), 0)


def test_caption_workers_are_bounded_and_results_preserve_input_order() -> None:
    class Provider:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0
            self.lock = Lock()

        def captions(self, video_id: str, _url: str) -> None:
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            try:
                time.sleep({"first": 0.03, "second": 0.01, "third": 0.02}[video_id])
            finally:
                with self.lock:
                    self.active -= 1

    provider = Provider()
    videos = [
        {"video_id": video_id, "url": f"https://example.test/{video_id}"}
        for video_id in ("first", "second", "third")
    ]

    results = pipeline._fetch_captions_concurrently(  # type: ignore[arg-type]
        provider,
        videos,
        workers=2,
    )

    assert provider.max_active == 2
    assert [result.video["video_id"] for result in results] == [
        "first",
        "second",
        "third",
    ]


def test_recent_interrupted_discovery_reuse_respects_force_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 7, 31, 12, tzinfo=UTC)
    since = now - timedelta(hours=24)
    monkeypatch.setattr(pipeline, "utc_now", lambda: now)

    with Storage(tmp_path / "state.db") as storage:
        interrupted_run = storage.start_run(since)
        pipeline._save_discovery_snapshot(
            storage,
            interrupted_run,
            since,
            now - timedelta(minutes=1),
            ["video-1", "video-2"],
        )
        interrupted_count = storage.mark_stale_runs_interrupted()

        reusable = pipeline._recent_interrupted_discovery(
            storage,
            since,
            interrupted_count,
            False,
        )
        forced = pipeline._recent_interrupted_discovery(
            storage,
            since,
            interrupted_count,
            True,
        )

        pipeline._save_discovery_snapshot(
            storage,
            interrupted_run,
            since,
            now - timedelta(minutes=16),
            ["video-1", "video-2"],
        )
        expired = pipeline._recent_interrupted_discovery(
            storage,
            since,
            interrupted_count,
            False,
        )

    assert reusable == (since, ["video-1", "video-2"])
    assert forced is None
    assert expired is None


def test_reanalyze_video_preserves_delivery_and_does_not_send(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = AppConfig(
        data_dir=tmp_path,
        telegram_chat_id="unused",
        ollama_model="quality-model",
        performance_profile="quality",
    )
    config.ensure_directories()
    published = datetime(2026, 7, 30, 12, tzinfo=UTC)
    transcript = "[00:00:05] Liquidity expansion supports Bitcoin prices."
    with Storage(config.database_path) as storage:
        run_id = storage.start_run(published)
        _insert_transcript_video(
            storage,
            run_id,
            config.transcript_dir,
            _video("bitcoin", published),
            transcript,
        )
        storage.update_video(
            "bitcoin",
            status="delivered",
            summary_json=json.dumps({"creator_thesis": "Legacy"}),
            delivered_at="2026-07-30T13:00:00+00:00",
        )

    summary = {
        "creator_view": {
            "thesis": "Liquidity expansion supports Bitcoin.",
            "supporting_claim_ids": ["claim-1"],
        },
        "claims": [
            {
                "claim_id": "claim-1",
                "kind": "thesis",
                "paraphrase": "Liquidity supports Bitcoin.",
                "transcript_excerpt": "Liquidity expansion supports Bitcoin prices.",
                "timestamp_seconds": 5,
            }
        ],
        "investor_setups": [],
    }

    class FakeOllama:
        def __init__(self, _url: str, model: str, _logger: Any) -> None:
            assert model == "quality-model"

        def ensure_running(self) -> None:
            pass

        def summarize(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return summary

    monkeypatch.setattr(pipeline, "OllamaClient", FakeOllama)
    monkeypatch.setattr(
        pipeline,
        "render_digest_messages",
        lambda _synthesis, _videos: ["<b>Bitcoin preview</b>"],
    )

    result = pipeline.reanalyze_video(config, Logger(), "bitcoin")

    assert result.preview_messages == ["<b>Bitcoin preview</b>"]
    assert result.sent_messages == 0
    with Storage(config.database_path) as storage:
        row = storage.rows_for_ids(["bitcoin"])[0]
        assert row["status"] == "delivered"
        assert row["delivered_at"] == "2026-07-30T13:00:00+00:00"
        assert row["summary_artifact_version"] == pipeline.SUMMARY_ARTIFACT_VERSION
        assert json.loads(row["summary_json"]) == summary
        assert storage.pending_outbox() == []


def test_reanalyze_video_reports_missing_row_or_transcript(tmp_path: Path) -> None:
    config = AppConfig(data_dir=tmp_path, telegram_chat_id="unused")
    config.ensure_directories()

    with pytest.raises(ValueError, match="Unknown video ID"):
        pipeline.reanalyze_video(config, Logger(), "missing")

    with Storage(config.database_path) as storage:
        run_id = storage.start_run(datetime(2026, 7, 30, 12, tzinfo=UTC))
        storage.upsert_video(
            _video("no-transcript", datetime(2026, 7, 30, 12, tzinfo=UTC)),
            run_id,
        )
        storage.commit()

    with pytest.raises(FileNotFoundError, match="Retained transcript is unavailable"):
        pipeline.reanalyze_video(config, Logger(), "no-transcript")


def test_legacy_normalization_updates_only_undelivered_candidates(
    tmp_path: Path,
) -> None:
    legacy = """[00:00:02] Bloomberg Tech is live from the heart of
[00:00:04] Bloomberg Tech is live from the heart of Silicon Valley
[00:00:06] the heart of Silicon Valley
[00:00:08] the heart of Silicon Valley with market news.
[00:00:20] A separate timestamped statement.
"""
    normalized = normalize_transcript(legacy)
    assert normalized != legacy
    published = datetime(2026, 7, 30, 12, tzinfo=UTC)

    with Storage(tmp_path / "state.db") as storage:
        run_id = storage.start_run(published)
        transcript_dir = tmp_path / "transcripts"
        undelivered_path = _insert_transcript_video(
            storage,
            run_id,
            transcript_dir,
            _video("undelivered", published),
            legacy,
            status="classified",
        )
        delivered_path = _insert_transcript_video(
            storage,
            run_id,
            transcript_dir,
            _video("delivered", published + timedelta(minutes=1)),
            legacy,
            status="delivered",
        )
        summarized_path = _insert_transcript_video(
            storage,
            run_id,
            transcript_dir,
            _video("summarized", published + timedelta(minutes=2)),
            legacy,
            status="summarized",
        )
        storage.update_video(
            "undelivered",
            transcript_hash=None,
            transcript_version=None,
        )
        storage.update_video(
            "delivered",
            transcript_hash=None,
            transcript_version=None,
        )
        storage.update_video(
            "summarized",
            summary_json=json.dumps({"creator_thesis": "Existing checkpoint"}),
            transcript_hash=None,
            transcript_version=None,
        )
        delivered_before = dict(storage.rows_for_ids(["delivered"])[0])

        for row in storage.list_by_status(["classified", "transcript_ready", "summarized"]):
            assert pipeline._normalize_cached_transcript(
                storage,
                dict(row),
                Logger(),
            )

        undelivered = dict(storage.rows_for_ids(["undelivered"])[0])
        delivered = dict(storage.rows_for_ids(["delivered"])[0])
        summarized = dict(storage.rows_for_ids(["summarized"])[0])

    assert undelivered_path.read_text(encoding="utf-8") == normalized
    assert undelivered["status"] == "transcript_ready"
    assert undelivered["transcript_hash"] == transcript_sha256(normalized)
    assert undelivered["transcript_version"] == TRANSCRIPT_NORMALIZATION_VERSION
    assert delivered_path.read_text(encoding="utf-8") == legacy
    assert delivered == delivered_before
    assert summarized_path.read_text(encoding="utf-8") == normalized
    assert summarized["status"] == "summarized"
    assert summarized["summary_json"] == json.dumps({"creator_thesis": "Existing checkpoint"})
    assert summarized["transcript_version"] == TRANSCRIPT_NORMALIZATION_VERSION


def test_stale_temp_cleanup_stays_within_temp_root(tmp_path: Path) -> None:
    temp_dir = tmp_path / "runtime-temp"
    stale_dir = temp_dir / "stale-run"
    stale_dir.mkdir(parents=True)
    (stale_dir / "audio.webm").write_bytes(b"audio")
    (temp_dir / "subtitle.part").write_text("partial", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("preserve", encoding="utf-8")

    expected_removed = 2
    link = temp_dir / "outside-link"
    try:
        link.symlink_to(outside)
    except OSError:
        pass
    else:
        expected_removed += 1

    removed = pipeline._purge_stale_temp_entries(temp_dir, Logger())

    assert removed == expected_removed
    assert temp_dir.is_dir()
    assert list(temp_dir.iterdir()) == []
    assert outside.read_text(encoding="utf-8") == "preserve"
