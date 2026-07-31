from __future__ import annotations

import hashlib
import html
import json
import logging
import shutil
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from youtube_digest.config import AppConfig, get_telegram_token
from youtube_digest.digest import render_digest_messages
from youtube_digest.lock import ProcessLock
from youtube_digest.ollama_client import (
    SUMMARY_ARTIFACT_VERSION,
    OllamaClient,
    classification_decision,
)
from youtube_digest.storage import Storage, utc_now
from youtube_digest.telegram import TelegramClient
from youtube_digest.transcripts import (
    TRANSCRIPT_NORMALIZATION_VERSION,
    TranscriptProvider,
    WhisperTranscriber,
    atomic_write_transcript,
    is_transcript_contained,
    normalize_transcript,
    transcript_containment_score,
    transcript_sha256,
)
from youtube_digest.youtube import YouTubeDiscovery, build_youtube_service

DISCOVERY_REUSE_WINDOW = timedelta(minutes=15)
DUPLICATE_PUBLICATION_WINDOW = timedelta(hours=6)
PREVIEW_CACHE_VERSION = "3"


@dataclass(slots=True)
class RunResult:
    run_id: str
    discovered: int = 0
    delivered: int = 0
    failures: list[str] = field(default_factory=list)
    preview_messages: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ReanalysisResult:
    video_id: str
    preview_messages: list[str]
    sent_messages: int = 0


@dataclass(slots=True)
class _CaptionResult:
    video: dict[str, Any]
    caption: tuple[Path, str] | None = None
    error: Exception | None = None


def _row_dict(row: Any) -> dict[str, Any]:
    return dict(row)


def _override_decision(video: dict[str, Any], config: AppConfig) -> str | None:
    channel = str(video["channel_title"]).casefold()
    text = f"{video['title']} {video.get('description', '')}".casefold()
    if any(value.casefold() == channel for value in config.exclude_channels):
        return "exclude"
    if any(value.casefold() in text for value in config.exclude_keywords):
        return "exclude"
    if any(value.casefold() == channel for value in config.include_channels):
        return "include"
    if any(value.casefold() in text for value in config.include_keywords):
        return "include"
    return None


def _override_classification(decision: str) -> dict[str, Any]:
    relevant = decision == "include"
    return {
        "is_relevant": relevant,
        "confidence": 1.0,
        "category": "mixed" if relevant else "not_relevant",
        "reason": f"Configuration {decision} override.",
        "core_topics": [],
        "decision": decision,
        "classification_stage": "override",
    }


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _determine_since(storage: Storage, explicit: datetime | None) -> datetime:
    if explicit:
        return explicit.astimezone(UTC)
    watermark = storage.get_meta("discovery_watermark")
    if watermark:
        return _parse_utc(watermark) - timedelta(hours=2)
    return utc_now() - timedelta(hours=24)


def _read_transcript(path: str | None) -> str:
    if not path:
        raise FileNotFoundError("Video has no transcript path.")
    transcript_path = Path(path)
    if not transcript_path.exists():
        raise FileNotFoundError(f"Transcript not found: {transcript_path}")
    return transcript_path.read_text(encoding="utf-8")


def _video_label(video: dict[str, Any]) -> str:
    title = " ".join(str(video.get("title", "Untitled video")).split())
    if len(title) > 90:
        title = title[:87] + "..."
    return (
        f'"{title}" - {video.get("channel_title", "Unknown channel")} '
        f"[{video.get('video_id', 'unknown')}]"
    )


def _purge_stale_temp_entries(temp_dir: Path, logger: logging.Logger) -> int:
    """Remove artifacts left by an interrupted run after the process lock is held."""

    temp_dir.mkdir(parents=True, exist_ok=True)
    root = temp_dir.resolve()
    removed = 0
    for child in temp_dir.iterdir():
        try:
            if child.is_symlink():
                child.unlink()
                removed += 1
                continue
            resolved = child.resolve()
            if resolved.parent != root:
                logger.warning("Skipping unexpected temporary path outside %s: %s", root, child)
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
            removed += 1
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Unable to remove stale temporary artifact %s", child, exc_info=True)
    return removed


def _recent_interrupted_discovery(
    storage: Storage,
    explicit_since: datetime | None,
    interrupted_count: int,
    force_refresh: bool,
) -> tuple[datetime, list[str]] | None:
    if force_refresh or interrupted_count < 1:
        return None
    raw = storage.get_meta("last_completed_discovery")
    if not raw:
        return None
    try:
        snapshot = json.loads(raw)
        scan_since = _parse_utc(str(snapshot["since_at"]))
        completed_at = _parse_utc(str(snapshot["completed_at"]))
        run_id = str(snapshot["run_id"])
        video_ids = [str(value) for value in snapshot["video_ids"]]
        run = storage.connection.execute(
            "SELECT status FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if run is None or run["status"] != "interrupted":
        return None
    age = utc_now() - completed_at
    if age < timedelta(0) or age > DISCOVERY_REUSE_WINDOW:
        return None
    if explicit_since is not None:
        requested = explicit_since.astimezone(UTC)
        if requested != scan_since:
            return None
    return scan_since, video_ids


def _save_discovery_snapshot(
    storage: Storage,
    run_id: str,
    since_at: datetime,
    completed_at: datetime,
    video_ids: Sequence[str],
) -> None:
    storage.set_meta(
        "last_completed_discovery",
        json.dumps(
            {
                "run_id": run_id,
                "since_at": since_at.isoformat(),
                "completed_at": completed_at.isoformat(),
                "video_ids": list(video_ids),
            },
            sort_keys=True,
        ),
    )


def _resume_nonterminal_failures(
    storage: Storage,
    max_attempts: int,
    logger: logging.Logger,
) -> int:
    resumed = 0
    for row in storage.list_by_status(["failed"]):
        if bool(row["terminal_failure"]):
            continue
        reset_attempts = int(row["attempts"] or 0) >= max_attempts
        checkpoint = storage.resume_failed_video(
            str(row["video_id"]),
            reset_attempts=reset_attempts,
        )
        logger.info(
            "Resuming %s at checkpoint %s after %s failure",
            row["video_id"],
            checkpoint,
            row["failed_stage"] or "legacy",
        )
        resumed += 1
    return resumed


def _flush_outbox(
    storage: Storage,
    telegram: TelegramClient,
    logger: logging.Logger,
) -> int:
    pending = storage.pending_outbox()
    if not pending:
        logger.info("Telegram outbox is empty")
        return storage.complete_delivered_batches()
    logger.info("Sending %s pending Telegram message(s)", len(pending))
    for index, message in enumerate(pending, start=1):
        logger.info("Sending Telegram message %s/%s", index, len(pending))
        message_id = telegram.send_message(message["payload_html"])
        storage.mark_outbox_sent(message["outbox_id"], message_id)
        logger.info(
            "Telegram message %s/%s delivered (message ID %s)",
            index,
            len(pending),
            message_id,
        )
    return storage.complete_delivered_batches()


def _send_failure_alert(telegram: TelegramClient, failures: list[str]) -> None:
    if not failures:
        return
    selected = failures[:10]
    body = "<b>YouTube Investor Digest failures</b>\n" + "\n".join(
        f"&#8226; {html.escape(failure[:300])}" for failure in selected
    )
    if len(failures) > len(selected):
        body += f"\n&#8226; {len(failures) - len(selected)} additional failures are in local logs."
    telegram.send_message(body[:3900])


def _record_stage_failure(
    storage: Storage,
    result: RunResult,
    logger: logging.Logger,
    video: dict[str, Any],
    stage: str,
    error: Exception,
    max_attempts: int,
    *,
    resume_status: str,
) -> bool:
    message = f"{video['video_id']} {stage}: {error}"
    logger.exception(message)
    terminal = storage.record_stage_failure(
        str(video["video_id"]),
        stage,
        message,
        max_attempts,
        resume_status=resume_status,
    )
    if terminal:
        logger.error(
            "Video %s reached the terminal retry limit for %s",
            video["video_id"],
            stage,
        )
    result.failures.append(message)
    return terminal


def _store_metadata_classification(
    storage: Storage,
    video: dict[str, Any],
    classification: dict[str, Any],
    config: AppConfig,
    logger: logging.Logger,
) -> None:
    classification = dict(classification)
    if "decision" not in classification:
        classification["decision"] = classification_decision(
            classification,
            config.include_confidence,
            config.exclude_confidence,
        )
    classification.setdefault("classification_stage", "metadata")
    status = "filtered_out" if classification["decision"] == "exclude" else "classified"
    storage.set_json(
        str(video["video_id"]),
        "classification_json",
        classification,
        status=status,
        last_error=None,
    )
    storage.clear_stage_failure(str(video["video_id"]), "classification")
    logger.info(
        "Classification result: %s (confidence %.0f%%) - %s",
        str(classification["decision"]).upper(),
        float(classification["confidence"]) * 100,
        _video_label(video),
    )


def _normalize_cached_transcript(
    storage: Storage,
    video: dict[str, Any],
    logger: logging.Logger,
) -> bool:
    path_value = video.get("transcript_path")
    if not path_value:
        return False
    path = Path(str(path_value))
    if not path.exists():
        return False
    original = path.read_text(encoding="utf-8")
    normalized = normalize_transcript(original)
    if not normalized.strip():
        raise RuntimeError(f"Cached transcript is empty after normalization: {path}")
    if original != normalized:
        atomic_write_transcript(path, normalized)
        logger.info(
            "Canonicalized cached transcript %s: %s -> %s characters",
            video["video_id"],
            len(original),
            len(normalized),
        )
    target_status = "summarized" if video.get("status") == "summarized" else "transcript_ready"
    storage.update_video(
        str(video["video_id"]),
        status=target_status,
        transcript_path=str(path),
        transcript_source=video.get("transcript_source") or "legacy_cache",
        transcript_hash=transcript_sha256(normalized),
        transcript_version=TRANSCRIPT_NORMALIZATION_VERSION,
        last_error=None,
    )
    storage.clear_stage_failure(str(video["video_id"]), "transcription")
    return True


def _caption_negative_is_fresh(video: dict[str, Any], ttl_hours: int) -> bool:
    if ttl_hours <= 0 or video.get("caption_status") != "missing":
        return False
    checked_at = video.get("caption_checked_at")
    if not checked_at:
        return False
    try:
        age = utc_now() - _parse_utc(str(checked_at))
    except ValueError:
        return False
    return timedelta(0) <= age < timedelta(hours=ttl_hours)


def _fetch_caption(
    provider: TranscriptProvider,
    video: dict[str, Any],
) -> _CaptionResult:
    try:
        return _CaptionResult(
            video=video,
            caption=provider.captions(str(video["video_id"]), str(video["url"])),
        )
    except Exception as error:
        return _CaptionResult(video=video, error=error)


def _fetch_captions_concurrently(
    provider: TranscriptProvider,
    videos: Sequence[dict[str, Any]],
    workers: int,
) -> list[_CaptionResult]:
    """Fetch concurrently while returning results in deterministic input order."""

    if not videos:
        return []
    worker_count = min(max(1, workers), len(videos))
    with ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix="captions",
    ) as executor:
        return list(
            executor.map(
                lambda video: _fetch_caption(provider, video),
                videos,
            )
        )


def _published_at(video: dict[str, Any]) -> datetime:
    return _parse_utc(str(video["published_at"]))


def _duplicate_candidates(storage: Storage) -> list[tuple[dict[str, Any], str]]:
    candidates: list[tuple[dict[str, Any], str]] = []
    for row in storage.list_by_status(["transcript_ready", "summarized"]):
        video = _row_dict(row)
        if bool(video.get("terminal_failure")):
            continue
        try:
            transcript = _read_transcript(video.get("transcript_path"))
        except (FileNotFoundError, OSError, UnicodeError):
            continue
        if transcript.strip():
            candidates.append((video, transcript))
    return candidates


def _group_duplicate_transcripts(
    storage: Storage,
    threshold: float,
    logger: logging.Logger,
) -> dict[str, list[dict[str, Any]]]:
    candidates = sorted(
        _duplicate_candidates(storage),
        key=lambda item: (
            -len(item[1]),
            _published_at(item[0]),
            str(item[0]["video_id"]),
        ),
    )
    canonical: list[tuple[dict[str, Any], str]] = []
    desired: dict[str, tuple[str, dict[str, Any]]] = {}

    for video, transcript in candidates:
        best: tuple[float, dict[str, Any], str] | None = None
        for source, source_transcript in canonical:
            if str(video["channel_id"]).casefold() != str(source["channel_id"]).casefold():
                continue
            publication_delta = abs(_published_at(video) - _published_at(source))
            if publication_delta > DUPLICATE_PUBLICATION_WINDOW:
                continue
            if not is_transcript_contained(
                transcript,
                source_transcript,
                threshold=threshold,
            ):
                continue
            score = transcript_containment_score(transcript, source_transcript)
            if best is None or score > best[0]:
                best = (score, source, source_transcript)
        if best is None:
            canonical.append((video, transcript))
            continue
        score, source, _source_transcript = best
        source_id = str(source["video_id"])
        desired[str(video["video_id"])] = (
            source_id,
            {
                "method": "same_channel_transcript_containment",
                "canonical_video_id": source_id,
                "containment_score": round(score, 6),
                "threshold": threshold,
                "publication_window_hours": 6,
                "transcript_hash": video.get("transcript_hash"),
            },
        )

    groups: dict[str, list[dict[str, Any]]] = {}
    for video, _transcript in candidates:
        video_id = str(video["video_id"])
        target = desired.get(video_id)
        if target is None:
            storage.set_duplicate_provenance(video_id, None)
            continue
        canonical_id, provenance = target
        storage.set_duplicate_provenance(video_id, canonical_id, provenance)
        groups.setdefault(canonical_id, []).append(video)
        logger.info(
            "Reusing %s as duplicate of %s (containment %.1f%%)",
            video_id,
            canonical_id,
            float(provenance["containment_score"]) * 100,
        )
    return groups


def _promote_duplicate(
    storage: Storage,
    failed_canonical_id: str,
    logger: logging.Logger,
) -> dict[str, Any] | None:
    children = [
        _row_dict(row)
        for row in storage.connection.execute(
            """
            SELECT * FROM videos
            WHERE duplicate_of_video_id = ?
              AND status IN ('transcript_ready', 'summarized')
              AND terminal_failure = 0
            """,
            (failed_canonical_id,),
        )
    ]
    if not children:
        return None

    def transcript_length(video: dict[str, Any]) -> int:
        try:
            return len(_read_transcript(video.get("transcript_path")))
        except (FileNotFoundError, OSError, UnicodeError):
            return 0

    children.sort(
        key=lambda video: (
            -transcript_length(video),
            _published_at(video),
            str(video["video_id"]),
        )
    )
    promoted = children[0]
    promoted_id = str(promoted["video_id"])
    storage.set_duplicate_provenance(promoted_id, None)
    for child in children[1:]:
        storage.set_duplicate_provenance(
            str(child["video_id"]),
            promoted_id,
            {
                "method": "promoted_after_canonical_failure",
                "failed_canonical_video_id": failed_canonical_id,
                "canonical_video_id": promoted_id,
            },
        )
    logger.warning(
        "Promoted duplicate %s after terminal failure of canonical %s",
        promoted_id,
        failed_canonical_id,
    )
    return promoted


def _mark_duplicate_children_filtered(storage: Storage, canonical_id: str) -> None:
    children = storage.connection.execute(
        """
        SELECT video_id FROM videos
        WHERE duplicate_of_video_id = ?
          AND status IN ('transcript_ready', 'summarized')
        """,
        (canonical_id,),
    )
    for child in children:
        storage.update_video(str(child["video_id"]), status="filtered_out")


def _ready_digest_sources(
    storage: Storage,
) -> tuple[list[dict[str, Any]], list[str]]:
    related_rows = [
        _row_dict(row)
        for row in storage.list_by_status(["transcript_ready", "summarized"])
        if row["duplicate_of_video_id"]
    ]
    by_canonical: dict[str, list[dict[str, Any]]] = {}
    for related in related_rows:
        by_canonical.setdefault(str(related["duplicate_of_video_id"]), []).append(related)

    ready: list[dict[str, Any]] = []
    delivery_ids: list[str] = []
    seen_ids: set[str] = set()
    for row in storage.summarized_unqueued():
        source = _row_dict(row)
        if source.get("duplicate_of_video_id"):
            continue
        source_id = str(source["video_id"])
        related = sorted(
            by_canonical.get(source_id, []),
            key=lambda video: (_published_at(video), str(video["video_id"])),
        )
        source["related_videos"] = [
            {
                "video_id": video["video_id"],
                "title": video["title"],
                "channel_title": video["channel_title"],
                "url": video["url"],
                "published_at": video["published_at"],
            }
            for video in related
        ]
        ready.append(source)
        for video_id in (source_id, *(str(video["video_id"]) for video in related)):
            if video_id not in seen_ids:
                delivery_ids.append(video_id)
                seen_ids.add(video_id)
    return ready, delivery_ids


def _render_cached_preview(
    storage: Storage,
    synthesis: dict[str, Any],
    videos: Sequence[dict[str, Any]],
    logger: logging.Logger,
) -> list[str]:
    serialized = json.dumps(
        {
            "synthesis": synthesis,
            "videos": [
                {
                    "video_id": video["video_id"],
                    "title": video["title"],
                    "channel_title": video["channel_title"],
                    "url": video["url"],
                    "published_at": video["published_at"],
                    "duration_seconds": video.get("duration_seconds"),
                    "transcript_source": video.get("transcript_source"),
                    "summary_json": video["summary_json"],
                    "related_videos": video.get("related_videos", []),
                }
                for video in videos
            ],
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    cache_key = f"preview_messages:{PREVIEW_CACHE_VERSION}:{digest}"
    cached = storage.get_analysis_cache(cache_key)
    if cached is not None:
        messages = cached.get("messages")
        if isinstance(messages, list) and all(isinstance(item, str) for item in messages):
            logger.info("Reusing cached digest preview messages")
            return list(messages)
    messages = render_digest_messages(synthesis, videos)
    storage.put_analysis_cache(
        cache_key,
        "preview_messages",
        ",".join(str(video["video_id"]) for video in videos),
        {"messages": messages},
        artifact_version=PREVIEW_CACHE_VERSION,
    )
    return messages


def run_pipeline(
    config: AppConfig,
    logger: logging.Logger,
    since: datetime | None = None,
    no_send: bool = False,
    force_refresh: bool = False,
    profile: str | None = None,
) -> RunResult:
    config.ensure_directories()
    with ProcessLock(config.data_dir / "run.lock"):
        removed_temp = _purge_stale_temp_entries(config.temp_dir, logger)
        with Storage(config.database_path) as storage:
            interrupted_count = storage.mark_stale_runs_interrupted()
            stale_summary_ids = storage.reset_stale_undelivered_summaries(
                SUMMARY_ARTIFACT_VERSION
            )
            reusable_scan = _recent_interrupted_discovery(
                storage,
                since,
                interrupted_count,
                force_refresh,
            )
            since_at = reusable_scan[0] if reusable_scan else _determine_since(storage, since)
            run_id = storage.start_run(since_at)
            result = RunResult(run_id=run_id)
            telegram: TelegramClient | None = None
            analysis_model, synthesis_model = config.models_for_profile(profile)
            selected_profile = profile or config.performance_profile
            analysis_ollama = OllamaClient(config.ollama_url, analysis_model, logger)

            try:
                logger.info("=== YouTube Investor Digest started ===")
                logger.info(
                    "Run ID: %s | mode: %s | since: %s | profile: %s",
                    run_id,
                    "preview only" if no_send else "Telegram delivery",
                    since_at.isoformat(),
                    selected_profile,
                )
                logger.info(
                    "Model routing: analysis=%s synthesis=%s",
                    analysis_model,
                    synthesis_model,
                )
                if interrupted_count:
                    logger.warning("Marked %s stale run(s) as interrupted", interrupted_count)
                if stale_summary_ids:
                    logger.info(
                        "Queued %s stale undelivered summary/summaries for v3 reanalysis",
                        len(stale_summary_ids),
                    )
                if removed_temp:
                    logger.info("Removed %s stale temporary artifact(s)", removed_temp)

                cuda_ok, cuda_detail = WhisperTranscriber.cuda_runtime_diagnostic()
                if cuda_ok:
                    logger.info("Whisper CUDA preflight: %s", cuda_detail)
                else:
                    logger.warning(
                        "Whisper CUDA preflight failed; CPU int8 mode will be used: %s",
                        cuda_detail,
                    )

                resumed = _resume_nonterminal_failures(storage, config.max_attempts, logger)
                if resumed:
                    logger.info("Resumed %s checkpointed video(s)", resumed)

                logger.info("[1/7] Checking pending Telegram deliveries")
                if not no_send:
                    telegram = TelegramClient(
                        get_telegram_token(),
                        config.telegram_chat_id,
                    )
                    result.delivered += _flush_outbox(storage, telegram, logger)
                else:
                    logger.info("Telegram delivery disabled by --no-send")

                logger.info("[2/7] Checking Ollama analysis model %s", analysis_model)
                analysis_ollama.ensure_running()
                logger.info("Ollama is ready")

                logger.info("[3/7] Discovering subscription videos")
                if reusable_scan is not None:
                    discovered_ids = reusable_scan[1]
                    result.discovered = len(discovered_ids)
                    logger.info(
                        "Reused completed discovery from interrupted run (%s video IDs)",
                        len(discovered_ids),
                    )
                else:
                    service = build_youtube_service(config.oauth_token_path)
                    discovery = YouTubeDiscovery(
                        service,
                        storage,
                        logger,
                        channel_workers=config.discovery_workers,
                    )
                    scan_started = utc_now()
                    discovered_ids = discovery.discover(since_at, run_id)
                    scan_completed = utc_now()
                    result.discovered = len(discovered_ids)
                    storage.set_meta("discovery_watermark", scan_started.isoformat())
                    _save_discovery_snapshot(
                        storage,
                        run_id,
                        since_at,
                        scan_completed,
                        discovered_ids,
                    )

                classification_candidates = [
                    _row_dict(row) for row in storage.list_by_status(["discovered"])
                ]
                logger.info(
                    "[4/7] Classifying %s video(s) from metadata",
                    len(classification_candidates),
                )
                model_candidates: list[dict[str, Any]] = []
                for video in classification_candidates:
                    override = _override_decision(video, config)
                    if override is None:
                        model_candidates.append(video)
                        continue
                    try:
                        _store_metadata_classification(
                            storage,
                            video,
                            _override_classification(override),
                            config,
                            logger,
                        )
                    except Exception as error:
                        _record_stage_failure(
                            storage,
                            result,
                            logger,
                            video,
                            "classification",
                            error,
                            config.max_attempts,
                            resume_status="discovered",
                        )

                for offset in range(0, len(model_candidates), 8):
                    batch = model_candidates[offset : offset + 8]
                    try:
                        batch_results = analysis_ollama.classify_batch(batch)
                    except Exception as error:
                        logger.warning(
                            "Batched classification failed; retrying its %s item(s) "
                            "individually: %s",
                            len(batch),
                            error,
                        )
                        batch_results = {}
                    for video in batch:
                        try:
                            classification = batch_results.get(str(video["video_id"]))
                            if classification is None:
                                classification = analysis_ollama.classify(video)
                            _store_metadata_classification(
                                storage,
                                video,
                                classification,
                                config,
                                logger,
                            )
                        except Exception as error:
                            _record_stage_failure(
                                storage,
                                result,
                                logger,
                                video,
                                "classification",
                                error,
                                config.max_attempts,
                                resume_status="discovered",
                            )

                transcript_provider = TranscriptProvider(
                    config.transcript_dir,
                    config.temp_dir,
                    config.language,
                    logger,
                )
                for row in storage.list_by_status(["classified", "transcript_ready", "summarized"]):
                    video = _row_dict(row)
                    if not video.get("transcript_path"):
                        continue
                    try:
                        if _normalize_cached_transcript(storage, video, logger):
                            logger.info("Using cached transcript: %s", _video_label(video))
                    except Exception:
                        logger.warning(
                            "Cached transcript is unusable; reacquiring %s",
                            video["video_id"],
                            exc_info=True,
                        )
                        if video["status"] == "summarized":
                            continue
                        storage.set_duplicate_provenance(str(video["video_id"]), None)
                        storage.update_video(
                            str(video["video_id"]),
                            status="classified",
                            transcript_path=None,
                            transcript_hash=None,
                            transcript_version=None,
                        )

                caption_candidates: list[dict[str, Any]] = []
                whisper_needed: dict[str, dict[str, Any]] = {}
                for row in storage.list_by_status(["classified"]):
                    video = _row_dict(row)
                    if _caption_negative_is_fresh(
                        video,
                        config.caption_negative_ttl_hours,
                    ):
                        logger.info(
                            "Using cached no-caption result for %s",
                            _video_label(video),
                        )
                        whisper_needed[str(video["video_id"])] = video
                    else:
                        caption_candidates.append(video)

                logger.info(
                    "[5/7] Retrieving captions for %s video(s) with %s worker(s)",
                    len(caption_candidates),
                    min(config.caption_workers, max(1, len(caption_candidates))),
                )
                caption_results = _fetch_captions_concurrently(
                    transcript_provider,
                    caption_candidates,
                    config.caption_workers,
                )

                for caption_result in caption_results:
                    video = caption_result.video
                    video_id = str(video["video_id"])
                    checked_at = utc_now().isoformat()
                    if caption_result.error is not None:
                        logger.warning(
                            "Caption retrieval failed for %s; using Whisper: %s",
                            video_id,
                            caption_result.error,
                        )
                        storage.update_video(
                            video_id,
                            caption_status="error",
                            caption_checked_at=checked_at,
                        )
                        whisper_needed[video_id] = video
                        continue
                    if caption_result.caption is None:
                        logger.info(
                            "No usable English captions; Whisper required: %s",
                            _video_label(video),
                        )
                        storage.update_video(
                            video_id,
                            caption_status="missing",
                            caption_checked_at=checked_at,
                        )
                        whisper_needed[video_id] = video
                        continue
                    transcript_path, source = caption_result.caption
                    transcript = _read_transcript(str(transcript_path))
                    storage.update_video(
                        video_id,
                        status="transcript_ready",
                        transcript_path=str(transcript_path),
                        transcript_source=source,
                        transcript_hash=transcript_sha256(transcript),
                        transcript_version=TRANSCRIPT_NORMALIZATION_VERSION,
                        caption_status="available",
                        caption_checked_at=checked_at,
                        last_error=None,
                    )
                    storage.clear_stage_failure(video_id, "transcription")
                    logger.info(
                        "Transcript ready from %s: %s",
                        source.replace("_", " "),
                        _video_label(video),
                    )

                if whisper_needed:
                    logger.info(
                        "Preparing Whisper fallback for %s video(s); unloading %s",
                        len(whisper_needed),
                        analysis_model,
                    )
                    analysis_ollama.unload()
                    transcriber = WhisperTranscriber(config.whisper_model, logger)
                    for index, video in enumerate(whisper_needed.values(), start=1):
                        video_id = str(video["video_id"])
                        try:
                            logger.info(
                                "Transcribing audio %s/%s: %s",
                                index,
                                len(whisper_needed),
                                _video_label(video),
                            )
                            with transcript_provider.downloaded_audio(
                                video_id,
                                str(video["url"]),
                            ) as audio:
                                transcript = transcriber.transcribe(audio)
                            transcript_path = transcript_provider.save_whisper(
                                video_id,
                                transcript,
                            )
                            normalized = _read_transcript(str(transcript_path))
                            storage.update_video(
                                video_id,
                                status="transcript_ready",
                                transcript_path=str(transcript_path),
                                transcript_source=(
                                    "whisper_" + config.whisper_model.replace(".", "_")
                                ),
                                transcript_hash=transcript_sha256(normalized),
                                transcript_version=TRANSCRIPT_NORMALIZATION_VERSION,
                                last_error=None,
                            )
                            storage.clear_stage_failure(video_id, "transcription")
                            logger.info("Whisper transcript ready: %s", _video_label(video))
                        except Exception as error:
                            _record_stage_failure(
                                storage,
                                result,
                                logger,
                                video,
                                "transcription",
                                error,
                                config.max_attempts,
                                resume_status="classified",
                            )
                else:
                    logger.info("No Whisper transcription was required")

                duplicate_groups = _group_duplicate_transcripts(
                    storage,
                    config.duplicate_containment,
                    logger,
                )
                duplicate_count = sum(len(values) for values in duplicate_groups.values())
                if duplicate_count:
                    logger.info(
                        "Grouped %s duplicate upload(s) under %s canonical source(s)",
                        duplicate_count,
                        len(duplicate_groups),
                    )

                summary_queue = deque(
                    _row_dict(row)
                    for row in storage.list_by_status(["transcript_ready"])
                    if not row["duplicate_of_video_id"]
                )
                queued_ids = {str(video["video_id"]) for video in summary_queue}
                logger.info(
                    "[6/7] Analyzing and summarizing %s canonical transcript(s)",
                    len(summary_queue),
                )
                summary_index = 0
                while summary_queue:
                    video = summary_queue.popleft()
                    video_id = str(video["video_id"])
                    summary_index += 1
                    if video.get("duplicate_of_video_id"):
                        continue
                    try:
                        if not video.get("classification_json"):
                            raise RuntimeError("Classification checkpoint is missing.")
                        classification = json.loads(str(video["classification_json"]))
                        transcript = _read_transcript(video.get("transcript_path"))
                        if classification.get("decision") == "ambiguous":
                            logger.info(
                                "Running transcript-level classification %s: %s",
                                summary_index,
                                _video_label(video),
                            )
                            try:
                                second = analysis_ollama.classify(
                                    video,
                                    transcript_excerpt=transcript,
                                )
                                second_decision = classification_decision(
                                    second,
                                    max(0.60, config.include_confidence - 0.10),
                                    max(0.75, config.exclude_confidence - 0.10),
                                )
                                second["decision"] = (
                                    "exclude" if second_decision == "exclude" else "include"
                                )
                                second["classification_stage"] = "transcript"
                                classification = second
                                storage.set_json(
                                    video_id,
                                    "classification_json",
                                    classification,
                                )
                                storage.clear_stage_failure(
                                    video_id,
                                    "transcript_classification",
                                )
                            except Exception as error:
                                terminal = _record_stage_failure(
                                    storage,
                                    result,
                                    logger,
                                    video,
                                    "transcript_classification",
                                    error,
                                    config.max_attempts,
                                    resume_status="transcript_ready",
                                )
                                if terminal:
                                    promoted = _promote_duplicate(
                                        storage,
                                        video_id,
                                        logger,
                                    )
                                    if (
                                        promoted is not None
                                        and promoted["status"] == "transcript_ready"
                                        and str(promoted["video_id"]) not in queued_ids
                                    ):
                                        summary_queue.append(promoted)
                                        queued_ids.add(str(promoted["video_id"]))
                                continue

                        if classification.get("decision") == "exclude":
                            storage.update_video(video_id, status="filtered_out")
                            _mark_duplicate_children_filtered(storage, video_id)
                            logger.info("Transcript review excluded: %s", _video_label(video))
                            continue

                        logger.info(
                            "Summarizing video %s: %s",
                            summary_index,
                            _video_label(video),
                        )
                        summary = analysis_ollama.summarize(
                            video,
                            transcript,
                            cache=storage,
                            transcript_hash=(
                                str(video["transcript_hash"])
                                if video.get("transcript_hash")
                                else transcript_sha256(transcript)
                            ),
                        )
                        storage.set_json(
                            video_id,
                            "summary_json",
                            summary,
                            status="summarized",
                            summary_artifact_version=SUMMARY_ARTIFACT_VERSION,
                            last_error=None,
                        )
                        storage.clear_stage_failure(video_id, "summarization")
                        logger.info("Summary complete: %s", _video_label(video))
                    except Exception as error:
                        terminal = _record_stage_failure(
                            storage,
                            result,
                            logger,
                            video,
                            "summarization",
                            error,
                            config.max_attempts,
                            resume_status="transcript_ready",
                        )
                        if terminal:
                            promoted = _promote_duplicate(storage, video_id, logger)
                            if (
                                promoted is not None
                                and promoted["status"] == "transcript_ready"
                                and str(promoted["video_id"]) not in queued_ids
                            ):
                                summary_queue.append(promoted)
                                queued_ids.add(str(promoted["video_id"]))

                _group_duplicate_transcripts(
                    storage,
                    config.duplicate_containment,
                    logger,
                )
                ready, delivery_ids = _ready_digest_sources(storage)
                logger.info(
                    "[7/7] Building digest from %s canonical summary/summaries",
                    len(ready),
                )
                if ready:
                    synthesis_inputs = [
                        {
                            "video_id": str(source["video_id"]),
                            "title": str(source["title"]),
                            "summary": json.loads(str(source["summary_json"])),
                        }
                        for source in ready
                    ]
                    if len(ready) == 1:
                        synthesis = {
                            "market_signals": [],
                            "watch_items": [],
                            "ranked_video_ids": [str(ready[0]["video_id"])],
                        }
                    else:
                        if synthesis_model == analysis_model:
                            synthesis_ollama = analysis_ollama
                        else:
                            logger.info(
                                "Switching from analysis model %s to synthesis model %s",
                                analysis_model,
                                synthesis_model,
                            )
                            analysis_ollama.unload()
                            synthesis_ollama = OllamaClient(
                                config.ollama_url,
                                synthesis_model,
                                logger,
                            )
                            synthesis_ollama.ensure_running()
                        synthesis = synthesis_ollama.synthesize(
                            synthesis_inputs,
                            cache=storage,
                        )
                    messages = _render_cached_preview(
                        storage,
                        synthesis,
                        ready,
                        logger,
                    )
                    logger.info(
                        "Digest rendered into %s Telegram-safe message(s)",
                        len(messages),
                    )
                    if no_send:
                        result.preview_messages = messages
                        logger.info("Preview mode: digest will be printed, not sent")
                    else:
                        storage.queue_batch(run_id, delivery_ids, messages)
                        if telegram is None:  # pragma: no cover - defensive
                            raise RuntimeError("Telegram client is unavailable.")
                        result.delivered += _flush_outbox(storage, telegram, logger)
                else:
                    logger.info("No new qualifying summaries are ready for delivery")

                if telegram and result.failures:
                    try:
                        _send_failure_alert(telegram, result.failures)
                    except Exception:
                        logger.exception("Unable to send failure alert")

                status = "partial" if result.failures else "success"
                storage.finish_run(
                    run_id,
                    status,
                    discovered_count=result.discovered,
                    delivered_count=result.delivered,
                    failure_count=len(result.failures),
                )
                logger.info(
                    "=== Run complete: status=%s discovered=%s delivered=%s failures=%s ===",
                    status,
                    result.discovered,
                    result.delivered,
                    len(result.failures),
                )
            except Exception as error:
                logger.exception("Run %s failed", run_id)
                storage.finish_run(
                    run_id,
                    "failed",
                    discovered_count=result.discovered,
                    delivered_count=result.delivered,
                    failure_count=len(result.failures) + 1,
                    error=str(error),
                )
                if telegram:
                    try:
                        _send_failure_alert(telegram, [f"Run failed: {error}"])
                    except Exception:
                        logger.exception("Unable to send terminal failure alert")
                raise
            return result


def reanalyze_video(
    config: AppConfig,
    logger: logging.Logger,
    video_id: str,
    *,
    send: bool = False,
    profile: str | None = None,
) -> ReanalysisResult:
    """Rebuild one stored brief without changing or replaying prior delivery history."""
    config.ensure_directories()
    with ProcessLock(config.data_dir / "run.lock"):
        with Storage(config.database_path) as storage:
            rows = storage.rows_for_ids([video_id])
            if not rows:
                raise ValueError(f"Unknown video ID: {video_id}")
            video = _row_dict(rows[0])
            if video.get("duplicate_of_video_id"):
                raise ValueError(
                    f"{video_id} is a duplicate; reanalyze canonical video "
                    f"{video['duplicate_of_video_id']} instead."
                )
            if video.get("status") == "queued":
                raise RuntimeError(
                    "This video already belongs to a queued delivery; resolve the pending "
                    "outbox before reanalysis."
                )
            transcript_path = video.get("transcript_path")
            if not transcript_path or not Path(str(transcript_path)).is_file():
                raise FileNotFoundError(
                    f"Retained transcript is unavailable for video {video_id}."
                )
            if send and storage.pending_outbox():
                raise RuntimeError(
                    "Pending Telegram outbox messages exist; refusing to interleave a "
                    "reanalyzed card."
                )

            analysis_model, _ = config.models_for_profile(profile)
            ollama = OllamaClient(config.ollama_url, analysis_model, logger)
            logger.info("Reanalyzing stored video %s with model %s", video_id, analysis_model)
            ollama.ensure_running()
            transcript = _read_transcript(str(transcript_path))
            removed_cache = storage.delete_analysis_cache(
                artifact_kind="video_summary",
                scope_id=video_id,
            )
            if removed_cache:
                logger.info("Invalidated %s cached final summary artifact(s)", removed_cache)
            summary = ollama.summarize(
                video,
                transcript,
                cache=storage,
                transcript_hash=(
                    str(video["transcript_hash"])
                    if video.get("transcript_hash")
                    else transcript_sha256(transcript)
                ),
            )
            target_status = "delivered" if video.get("status") == "delivered" else "summarized"
            storage.set_json(
                video_id,
                "summary_json",
                summary,
                status=target_status,
                summary_artifact_version=SUMMARY_ARTIFACT_VERSION,
                last_error=None,
            )
            refreshed = _row_dict(storage.rows_for_ids([video_id])[0])
            refreshed["related_videos"] = []
            synthesis = {
                "market_signals": [],
                "watch_items": [],
                "ranked_video_ids": [video_id],
            }
            messages = render_digest_messages(synthesis, [refreshed])
            sent_messages = 0
            if send:
                run_id = storage.start_run(utc_now())
                try:
                    storage.queue_batch(run_id, [], messages)
                    telegram = TelegramClient(
                        get_telegram_token(),
                        config.telegram_chat_id,
                    )
                    _flush_outbox(storage, telegram, logger)
                except Exception as error:
                    storage.finish_run(
                        run_id,
                        "failed",
                        failure_count=1,
                        error=str(error),
                    )
                    raise
                else:
                    sent_messages = len(messages)
                    storage.finish_run(run_id, "success")
            return ReanalysisResult(
                video_id=video_id,
                preview_messages=messages,
                sent_messages=sent_messages,
            )
