"""Lean pipeline: discover new subscription videos, analyze transcripts, deliver a digest."""

from __future__ import annotations

import html
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from youtube_digest.config import AppConfig, get_telegram_token
from youtube_digest.digest import render_digest, render_empty_notice, render_video
from youtube_digest.lock import ProcessLock
from youtube_digest.ollama_client import OllamaClient
from youtube_digest.storage import Storage, utc_now
from youtube_digest.telegram import TelegramClient
from youtube_digest.transcripts import TranscriptProvider
from youtube_digest.youtube import (
    YouTubeDiscovery,
    build_youtube_service,
    extract_video_id,
    fetch_video,
)


@dataclass(slots=True)
class RunResult:
    run_id: str
    discovered: int = 0
    analyzed: int = 0
    delivered: int = 0
    failures: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)


@dataclass(slots=True)
class OneResult:
    video_id: str
    relevant: bool
    messages: list[str]
    sent: int = 0


def _row(row: Any) -> dict[str, Any]:
    return dict(row)


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _determine_since(storage: Storage, config: AppConfig, explicit: datetime | None) -> datetime:
    if explicit:
        return explicit.astimezone(UTC)
    watermark = storage.get_meta("discovery_watermark")
    if watermark:
        return _parse_utc(watermark) - timedelta(hours=2)
    return utc_now() - timedelta(hours=config.lookback_hours)


def _filter_decision(video: dict[str, Any], config: AppConfig) -> str | None:
    channel = str(video.get("channel_title", "")).casefold()
    text = f"{video.get('title', '')} {video.get('description', '')}".casefold()
    if any(v.casefold() == channel for v in config.exclude_channels):
        return "exclude"
    if any(v.casefold() in text for v in config.exclude_keywords):
        return "exclude"
    if any(v.casefold() == channel for v in config.include_channels):
        return "include"
    if any(v.casefold() in text for v in config.include_keywords):
        return "include"
    return None


def _label(video: dict[str, Any]) -> str:
    title = " ".join(str(video.get("title", "Untitled")).split())[:80]
    return f'"{title}" — {video.get("channel_title", "?")} [{video.get("video_id", "?")}]'


def _fetch_captions(
    provider: TranscriptProvider,
    videos: list[dict[str, Any]],
    workers: int,
) -> list[tuple[dict[str, Any], tuple[Path, str] | None, Exception | None]]:
    def fetch(video: dict[str, Any]):
        try:
            return video, provider.captions(str(video["video_id"]), str(video["url"])), None
        except Exception as error:  # noqa: BLE001 - reported per video
            return video, None, error

    if not videos:
        return []
    count = min(max(1, workers), len(videos))
    with ThreadPoolExecutor(max_workers=count, thread_name_prefix="captions") as executor:
        return list(executor.map(fetch, videos))


def _send(storage: Storage, telegram: TelegramClient, messages: list[str], logger) -> int:
    for index, message in enumerate(messages, start=1):
        logger.info("Sending Telegram message %s/%s", index, len(messages))
        telegram.send_message(message)
    return len(messages)


def _failure_alert(telegram: TelegramClient, failures: list[str]) -> None:
    if not failures:
        return
    shown = failures[:10]
    body = "<b>YouTube Investor Digest — failures</b>\n" + "\n".join(
        f"• {html.escape(item[:300])}" for item in shown
    )
    if len(failures) > len(shown):
        body += f"\n• {len(failures) - len(shown)} more in the logs."
    telegram.send_message(body[:MAX_ALERT])


MAX_ALERT = 3_900


def analyze_one(
    config: AppConfig,
    logger: logging.Logger,
    video_ref: str,
    *,
    send: bool = False,
) -> OneResult:
    """Analyze a single video end-to-end and return its rendered brief."""

    config.ensure_directories()
    video_id = extract_video_id(video_ref)
    ollama = OllamaClient(config.ollama_url, config.ollama_model, logger)
    logger.info("Analyzing single video %s with %s", video_id, config.ollama_model)
    ollama.ensure_running()

    service = build_youtube_service(config.oauth_token_path)
    video = fetch_video(service, video_id)
    logger.info("Fetching captions: %s", _label(video))
    provider = TranscriptProvider(
        config.transcript_dir, config.temp_dir, config.language, logger
    )
    caption = provider.captions(video_id, str(video["url"]))
    if caption is None:
        raise RuntimeError(f"No usable English captions for {video_id}.")
    path, _source = caption
    transcript = Path(str(path)).read_text(encoding="utf-8")

    logger.info("Running analysis (%s chars of transcript)", len(transcript))
    insight = ollama.analyze(video, transcript)
    video["insight"] = insight
    relevant = bool(insight.get("relevant") and insight.get("ideas"))
    messages = render_video(video) if relevant else [render_empty_notice()]

    sent = 0
    if send:
        telegram = TelegramClient(get_telegram_token(), config.telegram_chat_id)
        sent = _send(None, telegram, messages, logger)
    return OneResult(video_id=video_id, relevant=relevant, messages=messages, sent=sent)


def run_pipeline(
    config: AppConfig,
    logger: logging.Logger,
    since: datetime | None = None,
    no_send: bool = False,
) -> RunResult:
    config.ensure_directories()
    with ProcessLock(config.data_dir / "run.lock"), Storage(config.database_path) as storage:
        since_at = _determine_since(storage, config, since)
        run_id = storage.start_run(since_at)
        result = RunResult(run_id=run_id)
        telegram: TelegramClient | None = None
        ollama = OllamaClient(config.ollama_url, config.ollama_model, logger)
        try:
            logger.info("=== YouTube Investor Digest ===")
            logger.info(
                "run=%s since=%s model=%s mode=%s",
                run_id,
                since_at.isoformat(),
                config.ollama_model,
                "preview" if no_send else "deliver",
            )
            if not no_send:
                telegram = TelegramClient(get_telegram_token(), config.telegram_chat_id)

            logger.info("[1/4] Checking Ollama (%s)", config.ollama_model)
            ollama.ensure_running()

            logger.info("[2/4] Discovering subscription uploads")
            service = build_youtube_service(config.oauth_token_path)
            discovery = YouTubeDiscovery(
                service, storage, logger, channel_workers=config.discovery_workers
            )
            scan_started = utc_now()
            discovery.discover(since_at, run_id)
            storage.set_meta("discovery_watermark", scan_started.isoformat())

            candidates: list[dict[str, Any]] = []
            for row in storage.list_by_status(["discovered"]):
                video = _row(row)
                if _filter_decision(video, config) == "exclude":
                    storage.update_video(str(video["video_id"]), status="filtered_out")
                    logger.info("Filtered out: %s", _label(video))
                else:
                    candidates.append(video)
            result.discovered = len(candidates)

            logger.info("[3/4] Fetching captions for %s video(s)", len(candidates))
            provider = TranscriptProvider(
                config.transcript_dir, config.temp_dir, config.language, logger
            )
            caption_results = _fetch_captions(provider, candidates, config.caption_workers)
            ready: list[dict[str, Any]] = []
            for video, caption, error in caption_results:
                video_id = str(video["video_id"])
                if error is not None:
                    logger.warning("Caption error for %s: %s", _label(video), error)
                    storage.update_video(video_id, status="no_captions", last_error=str(error))
                    continue
                if caption is None:
                    logger.info("No English captions; skipping: %s", _label(video))
                    storage.update_video(video_id, status="no_captions")
                    continue
                path, source = caption
                storage.update_video(
                    video_id,
                    status="transcript_ready",
                    transcript_path=str(path),
                    transcript_source=source,
                    last_error=None,
                )
                video["transcript_path"] = str(path)
                ready.append(video)

            logger.info("[4/4] Analyzing %s transcript(s)", len(ready))
            delivered_rows: list[dict[str, Any]] = []
            for index, video in enumerate(ready, start=1):
                video_id = str(video["video_id"])
                try:
                    transcript = Path(str(video["transcript_path"])).read_text(encoding="utf-8")
                    logger.info("Analyzing %s/%s: %s", index, len(ready), _label(video))
                    insight = ollama.analyze(video, transcript)
                    result.analyzed += 1
                    if insight.get("relevant") and insight.get("ideas"):
                        storage.set_insight(video_id, insight, status="summarized")
                        video["insight"] = insight
                        delivered_rows.append(video)
                        logger.info(
                            "%s actionable idea(s): %s", len(insight["ideas"]), _label(video)
                        )
                    else:
                        storage.set_insight(video_id, insight, status="skipped")
                        logger.info("Nothing actionable: %s", _label(video))
                except Exception as error:  # noqa: BLE001 - reported per video
                    message = f"{video_id} analysis: {error}"
                    logger.exception(message)
                    storage.update_video(video_id, status="failed", last_error=str(error))
                    result.failures.append(message)

            messages = render_digest(delivered_rows) if delivered_rows else [render_empty_notice()]
            result.messages = messages
            if not no_send:
                assert telegram is not None
                result.delivered = _send(storage, telegram, messages, logger)
                for video in delivered_rows:
                    storage.update_video(
                        str(video["video_id"]),
                        status="delivered",
                        delivered_at=utc_now().isoformat(),
                    )
            if not delivered_rows:
                logger.info("No actionable videos; sent the empty-digest notice")

            if telegram and result.failures:
                try:
                    _failure_alert(telegram, result.failures)
                except Exception:
                    logger.exception("Unable to send failure alert")

            status = "partial" if result.failures else "success"
            storage.finish_run(
                run_id,
                status,
                discovered=result.discovered,
                delivered=result.delivered,
                failures=len(result.failures),
            )
            logger.info(
                "=== Done: discovered=%s analyzed=%s delivered=%s failures=%s ===",
                result.discovered,
                result.analyzed,
                result.delivered,
                len(result.failures),
            )
        except Exception as error:
            logger.exception("Run %s failed", run_id)
            storage.finish_run(
                run_id, "failed", failures=len(result.failures) + 1, error=str(error)
            )
            raise
        return result
