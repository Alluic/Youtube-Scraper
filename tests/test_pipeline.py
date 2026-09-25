from __future__ import annotations

import logging
from pathlib import Path

import pytest

from youtube_digest import pipeline as pipeline_module
from youtube_digest.config import AppConfig
from youtube_digest.pipeline import analyze_one, run_pipeline

logger = logging.getLogger("test")

VIDEOS = [
    {
        "video_id": "aaa",
        "channel_id": "c1",
        "channel_title": "Macro Guy",
        "title": "Fed pivot incoming",
        "description": "",
        "published_at": "2026-08-01T09:00:00+00:00",
        "duration_seconds": 600,
        "url": "https://www.youtube.com/watch?v=aaa",
    },
    {
        "video_id": "bbb",
        "channel_id": "c2",
        "channel_title": "Cat Videos",
        "title": "My cat is cute",
        "description": "",
        "published_at": "2026-08-01T09:30:00+00:00",
        "duration_seconds": 120,
        "url": "https://www.youtube.com/watch?v=bbb",
    },
]

INSIGHTS = {
    "aaa": {
        "relevant": True,
        "thesis": "Fed likely to cut into sticky inflation",
        "ideas": [
            {
                "asset": "Gold",
                "instrument": "GLD",
                "direction": "bullish",
                "action": "Add gold on dips",
                "mechanism": "Falling real yields lift non-yielding assets",
                "conviction": "high",
                "timeframe": "medium",
                "evidence": [{"timestamp_seconds": 120, "quote": "gold breaks out"}],
            }
        ],
        "matrix": None,
        "version": "2",
    },
    "bbb": {"relevant": False, "thesis": "cats", "ideas": [], "matrix": None, "version": "2"},
}


class FakeDiscovery:
    def __init__(self, service, storage, logger, channel_workers=8):
        self.storage = storage

    def discover(self, since_at, run_id):
        for video in VIDEOS:
            self.storage.upsert_video(dict(video), run_id)
        self.storage.commit()
        return [v["video_id"] for v in VIDEOS]


class FakeProvider:
    def __init__(self, transcript_dir, temp_dir, language, logger):
        self.transcript_dir = Path(transcript_dir)

    def captions(self, video_id, url):
        path = self.transcript_dir / f"{video_id}.txt"
        path.write_text(f"[00:00] transcript for {video_id}", encoding="utf-8")
        return path, "manual_captions"


class FakeOllama:
    def __init__(self, base_url, model, logger):
        pass

    def ensure_running(self, wait_seconds=60):
        return None

    def analyze(self, video, transcript):
        return INSIGHTS[video["video_id"]]


class FakeTelegram:
    sent: list[str] = []

    def __init__(self, token, chat_id):
        FakeTelegram.sent = []

    def send_message(self, html):
        FakeTelegram.sent.append(html)
        return str(len(FakeTelegram.sent))


def _patch(monkeypatch):
    FakeTelegram.sent = []
    monkeypatch.setattr(pipeline_module, "build_youtube_service", lambda path: object())
    monkeypatch.setattr(pipeline_module, "YouTubeDiscovery", FakeDiscovery)
    monkeypatch.setattr(pipeline_module, "TranscriptProvider", FakeProvider)
    monkeypatch.setattr(pipeline_module, "OllamaClient", FakeOllama)
    monkeypatch.setattr(pipeline_module, "TelegramClient", FakeTelegram)
    monkeypatch.setattr(pipeline_module, "get_telegram_token", lambda: "token")


def test_run_delivers_only_actionable(monkeypatch, tmp_path):
    _patch(monkeypatch)
    config = AppConfig(data_dir=tmp_path, telegram_chat_id="-100")
    result = run_pipeline(config, logger)

    assert result.discovered == 2
    assert result.analyzed == 2
    assert result.delivered >= 1
    assert FakeTelegram.sent, "a digest should have been sent"
    body = "\n".join(FakeTelegram.sent)
    assert "Gold" in body
    assert "My cat" not in body  # non-actionable video excluded


def test_no_send_previews(monkeypatch, tmp_path):
    _patch(monkeypatch)
    config = AppConfig(data_dir=tmp_path, telegram_chat_id="-100")
    result = run_pipeline(config, logger, no_send=True)
    assert result.messages
    assert FakeTelegram.sent == []


def test_channel_exclusion_filter(monkeypatch, tmp_path):
    _patch(monkeypatch)
    config = AppConfig(data_dir=tmp_path, telegram_chat_id="-100", exclude_channels=("Cat Videos",))
    result = run_pipeline(config, logger)
    # Only the macro video reaches analysis.
    assert result.discovered == 1
    assert result.analyzed == 1


def test_analyze_one(monkeypatch, tmp_path):
    _patch(monkeypatch)
    monkeypatch.setattr(pipeline_module, "extract_video_id", lambda ref: "aaa")
    monkeypatch.setattr(pipeline_module, "fetch_video", lambda service, vid: dict(VIDEOS[0]))
    config = AppConfig(data_dir=tmp_path, telegram_chat_id="-100")

    result = analyze_one(config, logger, "https://www.youtube.com/watch?v=aaa", send=True)
    assert result.video_id == "aaa"
    assert result.relevant is True
    assert result.sent == len(result.messages)
    assert "Gold" in "\n".join(result.messages)


def test_analyze_one_no_captions(monkeypatch, tmp_path):
    _patch(monkeypatch)
    monkeypatch.setattr(pipeline_module, "extract_video_id", lambda ref: "aaa")
    monkeypatch.setattr(pipeline_module, "fetch_video", lambda service, vid: dict(VIDEOS[0]))

    class NoCaptionProvider(FakeProvider):
        def captions(self, video_id, url):
            return None

    monkeypatch.setattr(pipeline_module, "TranscriptProvider", NoCaptionProvider)
    config = AppConfig(data_dir=tmp_path, telegram_chat_id="-100")
    with pytest.raises(RuntimeError):
        analyze_one(config, logger, "aaa")


def test_second_run_uses_watermark(monkeypatch, tmp_path):
    _patch(monkeypatch)
    config = AppConfig(data_dir=tmp_path, telegram_chat_id="-100")
    run_pipeline(config, logger, no_send=True)
    from youtube_digest.storage import Storage

    with Storage(config.database_path) as storage:
        assert storage.get_meta("discovery_watermark") is not None
