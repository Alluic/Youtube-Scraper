from datetime import UTC, datetime
from pathlib import Path
from threading import Barrier, Lock
from time import sleep
from typing import Any

from youtube_digest.storage import Storage
from youtube_digest.youtube import YouTubeDiscovery


class Request:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def execute(self) -> dict[str, Any]:
        return self.payload


class Resource:
    def __init__(self, handler: Any) -> None:
        self.handler = handler

    def list(self, **kwargs: Any) -> Request:
        return Request(self.handler(kwargs))


class FakeYouTube:
    def __init__(self) -> None:
        self.video_detail_calls = 0

    def subscriptions(self) -> Resource:
        return Resource(
            lambda _kwargs: {
                "items": [
                    {
                        "snippet": {
                            "resourceId": {"channelId": "channel-1"},
                            "title": "Macro Channel",
                        }
                    }
                ]
            }
        )

    def channels(self) -> Resource:
        return Resource(
            lambda _kwargs: {
                "items": [
                    {
                        "id": "channel-1",
                        "snippet": {"title": "Macro Channel"},
                        "contentDetails": {"relatedPlaylists": {"uploads": "uploads-1"}},
                    }
                ]
            }
        )

    def playlistItems(self) -> Resource:
        return Resource(
            lambda _kwargs: {
                "items": [
                    {
                        "snippet": {
                            "title": "Fed update",
                            "description": "Rates",
                            "publishedAt": "2026-07-30T12:00:00Z",
                        },
                        "contentDetails": {
                            "videoId": "video-1",
                            "videoPublishedAt": "2026-07-30T12:00:00Z",
                        },
                    },
                    {
                        "snippet": {
                            "title": "Old",
                            "description": "",
                            "publishedAt": "2026-07-20T12:00:00Z",
                        },
                        "contentDetails": {
                            "videoId": "old-video",
                            "videoPublishedAt": "2026-07-20T12:00:00Z",
                        },
                    },
                ]
            }
        )

    def videos(self) -> Resource:
        def response(_kwargs: dict[str, Any]) -> dict[str, Any]:
            self.video_detail_calls += 1
            return {
                "items": [
                    {
                        "id": "video-1",
                        "snippet": {
                            "title": "Fed update",
                            "description": "Rates",
                            "channelTitle": "Macro Channel",
                        },
                        "contentDetails": {"duration": "PT15M"},
                    }
                ]
            }

        return Resource(response)


class DeferredRequest:
    def __init__(self, handler: Any, kwargs: dict[str, Any]) -> None:
        self.handler = handler
        self.kwargs = kwargs

    def execute(self) -> dict[str, Any]:
        return self.handler(self.kwargs)


class DeferredResource:
    def __init__(self, handler: Any) -> None:
        self.handler = handler

    def list(self, **kwargs: Any) -> DeferredRequest:
        return DeferredRequest(self.handler, kwargs)


class ConcurrencyTracker:
    def __init__(self, workers: int) -> None:
        self.barrier = Barrier(workers)
        self.lock = Lock()
        self.active = 0
        self.max_active = 0

    def playlist_response(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        channel_number = int(kwargs["playlistId"].removeprefix("uploads-"))
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.barrier.wait(timeout=2)
            sleep((2 - (channel_number % 3)) * 0.005)
            return {
                "items": [
                    {
                        "snippet": {
                            "title": f"Video {channel_number}",
                            "publishedAt": "2026-07-30T12:00:00Z",
                        },
                        "contentDetails": {
                            "videoId": f"video-{channel_number}",
                            "videoPublishedAt": "2026-07-30T12:00:00Z",
                        },
                    }
                ]
            }
        finally:
            with self.lock:
                self.active -= 1


class ConcurrentPlaylistService:
    def __init__(self, tracker: ConcurrencyTracker) -> None:
        self.tracker = tracker

    def playlistItems(self) -> DeferredResource:
        return DeferredResource(self.tracker.playlist_response)


class FlakyPlaylistService:
    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.attempts = 0

    def playlistItems(self) -> DeferredResource:
        def response(_kwargs: dict[str, Any]) -> dict[str, Any]:
            self.attempts += 1
            if self.attempts <= self.failures:
                raise TimeoutError("temporary timeout")
            return {"items": []}

        return DeferredResource(response)


def video_record(duration_seconds: int | None) -> dict[str, Any]:
    return {
        "video_id": "video-1",
        "channel_id": "channel-1",
        "channel_title": "Macro Channel",
        "title": "Fed update",
        "description": "Rates",
        "published_at": "2026-07-30T12:00:00+00:00",
        "duration_seconds": duration_seconds,
        "url": "https://www.youtube.com/watch?v=video-1",
    }


class Logger:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def info(self, message: str, *args: Any) -> None:
        self.messages.append(message % args)

    def exception(self, *_args: Any) -> None:
        raise AssertionError("Discovery should not log an exception")


def test_discovery_filters_by_time_and_deduplicates(tmp_path: Path) -> None:
    with Storage(tmp_path / "state.db") as storage:
        run_id = storage.start_run(datetime(2026, 7, 30, tzinfo=UTC))
        logger = Logger()
        service = FakeYouTube()
        discovery = YouTubeDiscovery(service, storage, logger)

        first = discovery.discover(datetime(2026, 7, 29, tzinfo=UTC), run_id)
        second = discovery.discover(datetime(2026, 7, 29, tzinfo=UTC), run_id)

        assert discovery.channel_workers == 8
        assert first == ["video-1"]
        assert second == ["video-1"]
        assert service.video_detail_calls == 1
        rows = storage.rows_for_ids(["video-1", "old-video"])
        assert [row["video_id"] for row in rows] == ["video-1"]
        assert rows[0]["duration_seconds"] == 900
        assert any(
            "Scanned 1/1 channels; found 1 video(s)" in message for message in logger.messages
        )


def test_channel_feed_scanning_is_bounded_and_deterministic(tmp_path: Path) -> None:
    tracker = ConcurrencyTracker(workers=3)
    with Storage(tmp_path / "state.db") as storage:
        discovery = YouTubeDiscovery(
            ConcurrentPlaylistService(tracker),
            storage,
            Logger(),
            channel_workers=3,
            service_factory=lambda: ConcurrentPlaylistService(tracker),
        )
        channels = [
            {
                "channel_id": f"channel-{number}",
                "title": f"Channel {number}",
                "uploads_playlist_id": f"uploads-{number}",
            }
            for number in range(6)
        ]

        videos = discovery._scan_channel_feeds(
            channels,
            datetime(2026, 7, 29, tzinfo=UTC),
        )

    assert tracker.max_active == 3
    assert [video["video_id"] for video in videos] == [f"video-{number}" for number in range(6)]


def test_playlist_requests_retry_with_exponential_backoff(tmp_path: Path) -> None:
    service = FlakyPlaylistService(failures=2)
    sleeps: list[float] = []
    with Storage(tmp_path / "state.db") as storage:
        logger = Logger()
        discovery = YouTubeDiscovery(
            service,
            storage,
            logger,
            request_attempts=3,
            retry_backoff_seconds=0.25,
            sleep=sleeps.append,
        )

        videos = discovery._playlist_videos(
            {
                "channel_id": "channel-1",
                "title": "Macro Channel",
                "uploads_playlist_id": "uploads-1",
            },
            datetime(2026, 7, 29, tzinfo=UTC),
        )

    assert videos == []
    assert service.attempts == 3
    assert sleeps == [0.25, 0.5]
    assert (
        sum("Retrying YouTube playlistItems request" in message for message in logger.messages) == 2
    )


def test_known_video_with_missing_duration_still_fetches_details(
    tmp_path: Path,
) -> None:
    with Storage(tmp_path / "state.db") as storage:
        run_id = storage.start_run(datetime(2026, 7, 30, tzinfo=UTC))
        storage.upsert_video(video_record(duration_seconds=None), run_id)
        storage.commit()
        service = FakeYouTube()
        discovery = YouTubeDiscovery(service, storage, Logger())

        discovered = discovery.discover(
            datetime(2026, 7, 29, tzinfo=UTC),
            run_id,
        )

        row = storage.rows_for_ids(["video-1"])[0]
        assert discovered == ["video-1"]
        assert service.video_detail_calls == 1
        assert row["duration_seconds"] == 900
