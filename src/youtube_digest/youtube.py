from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock, local
from typing import Any

from youtube_digest.storage import Storage

YOUTUBE_READONLY_SCOPE = "https://www.googleapis.com/auth/youtube.readonly"
VIDEO_URL = "https://www.youtube.com/watch?v={video_id}"
DEFAULT_CHANNEL_WORKERS = 8
DEFAULT_REQUEST_ATTEMPTS = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 0.5
RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


def parse_youtube_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.astimezone(UTC)


_DURATION_PATTERN = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?"
    r"(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)


def parse_iso8601_duration(value: str | None) -> int | None:
    if not value:
        return None
    match = _DURATION_PATTERN.match(value)
    if not match:
        return None
    parts = {key: int(number or 0) for key, number in match.groupdict().items()}
    return (
        parts["days"] * 86_400 + parts["hours"] * 3_600 + parts["minutes"] * 60 + parts["seconds"]
    )


_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_video_id(value: str) -> str:
    """Accept a bare video ID or any common YouTube URL and return the ID."""

    text = value.strip()
    if _VIDEO_ID_RE.match(text):
        return text
    patterns = (
        r"[?&]v=([A-Za-z0-9_-]{11})",
        r"youtu\.be/([A-Za-z0-9_-]{11})",
        r"/shorts/([A-Za-z0-9_-]{11})",
        r"/embed/([A-Za-z0-9_-]{11})",
        r"/live/([A-Za-z0-9_-]{11})",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    raise ValueError(f"Could not extract a YouTube video ID from: {value!r}")


def fetch_video(service: Any, video_id: str) -> dict[str, Any]:
    """Return the digest video dict for a single ID using the Data API."""

    response = (
        service.videos()
        .list(part="snippet,contentDetails", id=video_id, maxResults=1)
        .execute()
    )
    items = response.get("items", [])
    if not items:
        raise ValueError(f"Video not found or not accessible: {video_id}")
    item = items[0]
    snippet = item.get("snippet", {})
    return {
        "video_id": video_id,
        "channel_id": snippet.get("channelId", ""),
        "channel_title": snippet.get("channelTitle", ""),
        "title": snippet.get("title", ""),
        "description": snippet.get("description", ""),
        "published_at": snippet.get("publishedAt", ""),
        "duration_seconds": parse_iso8601_duration(
            item.get("contentDetails", {}).get("duration")
        ),
        "url": VIDEO_URL.format(video_id=video_id),
    }


def authorize(client_secret_path: Path, token_path: Path) -> None:
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:  # pragma: no cover - installation guard
        raise RuntimeError("Google OAuth dependencies are not installed.") from exc
    if not client_secret_path.exists():
        raise FileNotFoundError(f"OAuth client JSON not found: {client_secret_path}")
    flow = InstalledAppFlow.from_client_secrets_file(
        str(client_secret_path),
        [YOUTUBE_READONLY_SCOPE],
    )
    credentials = flow.run_local_server(port=0, prompt="consent")
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(credentials.to_json(), encoding="utf-8")


def build_youtube_service(token_path: Path) -> Any:
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
    except ImportError as exc:  # pragma: no cover - installation guard
        raise RuntimeError("Google API dependencies are not installed.") from exc
    if not token_path.exists():
        raise FileNotFoundError(f"OAuth token not found: {token_path}. Run `youtube-digest auth`.")
    credentials = Credentials.from_authorized_user_file(
        str(token_path),
        [YOUTUBE_READONLY_SCOPE],
    )
    if credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
        token_path.write_text(credentials.to_json(), encoding="utf-8")
    if not credentials.valid:
        raise RuntimeError("Google OAuth credentials are invalid; re-run `youtube-digest auth`.")

    def service_factory() -> Any:
        worker_credentials = Credentials.from_authorized_user_file(
            str(token_path),
            [YOUTUBE_READONLY_SCOPE],
        )
        return build(
            "youtube",
            "v3",
            credentials=worker_credentials,
            cache_discovery=False,
        )

    service = build(
        "youtube",
        "v3",
        credentials=credentials,
        cache_discovery=False,
    )
    # googleapiclient's httplib2 transport is not thread-safe. Discovery workers
    # use this factory to get one independently authorized service per thread.
    service._youtube_digest_service_factory = service_factory
    return service


class YouTubeDiscovery:
    def __init__(
        self,
        service: Any,
        storage: Storage,
        logger: Any,
        *,
        channel_workers: int = DEFAULT_CHANNEL_WORKERS,
        service_factory: Callable[[], Any] | None = None,
        request_attempts: int = DEFAULT_REQUEST_ATTEMPTS,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if channel_workers < 1:
            raise ValueError("channel_workers must be at least 1")
        if request_attempts < 1:
            raise ValueError("request_attempts must be at least 1")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds cannot be negative")
        self.service = service
        self.storage = storage
        self.logger = logger
        self.channel_workers = channel_workers
        self.request_attempts = request_attempts
        self.retry_backoff_seconds = retry_backoff_seconds
        self._sleep = sleep
        self._service_factory = service_factory or getattr(
            service, "_youtube_digest_service_factory", None
        )
        self._worker_state = local()
        self._shared_service_lock = Lock()

    @staticmethod
    def _is_retryable_request_error(error: Exception) -> bool:
        status = getattr(getattr(error, "resp", None), "status", None)
        if status is not None:
            try:
                return int(status) in RETRYABLE_HTTP_STATUSES
            except (TypeError, ValueError):
                return False
        return isinstance(error, (ConnectionError, OSError, TimeoutError))

    def _execute_list(
        self,
        service: Any,
        resource_name: str,
        **parameters: Any,
    ) -> dict[str, Any]:
        for attempt in range(1, self.request_attempts + 1):
            try:
                lock = self._shared_service_lock if service is self.service else nullcontext()
                with lock:
                    resource = getattr(service, resource_name)()
                    request = resource.list(**parameters)
                    return request.execute()
            except Exception as error:
                if attempt >= self.request_attempts or not self._is_retryable_request_error(error):
                    raise
                delay = self.retry_backoff_seconds * (2 ** (attempt - 1))
                self.logger.info(
                    "Retrying YouTube %s request after attempt %s/%s in %.1fs: %s",
                    resource_name,
                    attempt,
                    self.request_attempts,
                    delay,
                    error,
                )
                self._sleep(delay)
        raise AssertionError("request retry loop exited unexpectedly")

    def _worker_service(self) -> Any:
        if self._service_factory is None:
            return self.service
        service = getattr(self._worker_state, "service", None)
        if service is None:
            service = self._service_factory()
            self._worker_state.service = service
        return service

    def _subscriptions(self) -> list[dict[str, str]]:
        subscriptions: list[dict[str, str]] = []
        token: str | None = None
        while True:
            response = self._execute_list(
                self.service,
                "subscriptions",
                part="snippet",
                mine=True,
                maxResults=50,
                pageToken=token,
            )
            for item in response.get("items", []):
                snippet = item["snippet"]
                subscriptions.append(
                    {
                        "channel_id": snippet["resourceId"]["channelId"],
                        "title": snippet.get("title", ""),
                    }
                )
            token = response.get("nextPageToken")
            if not token:
                return subscriptions

    def _resolve_upload_playlists(
        self, subscriptions: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        missing: list[dict[str, str]] = []
        resolved: list[dict[str, str]] = []
        for subscription in subscriptions:
            cached = self.storage.get_channel(subscription["channel_id"])
            if cached:
                resolved.append(
                    {
                        **subscription,
                        "uploads_playlist_id": cached["uploads_playlist_id"],
                    }
                )
            else:
                missing.append(subscription)

        for offset in range(0, len(missing), 50):
            batch = missing[offset : offset + 50]
            response = self._execute_list(
                self.service,
                "channels",
                part="snippet,contentDetails",
                id=",".join(item["channel_id"] for item in batch),
                maxResults=50,
            )
            for item in response.get("items", []):
                channel_id = item["id"]
                title = item.get("snippet", {}).get("title", "")
                uploads_id = (
                    item.get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
                )
                if not uploads_id:
                    continue
                self.storage.upsert_channel(channel_id, title, uploads_id)
                resolved.append(
                    {
                        "channel_id": channel_id,
                        "title": title,
                        "uploads_playlist_id": uploads_id,
                    }
                )
        self.storage.commit()
        return resolved

    def _playlist_videos(
        self,
        channel: dict[str, str],
        since_at: datetime,
        service: Any | None = None,
    ) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        token: str | None = None
        exhausted = False
        service = service or self.service
        while not exhausted:
            response = self._execute_list(
                service,
                "playlistItems",
                part="snippet,contentDetails",
                playlistId=channel["uploads_playlist_id"],
                maxResults=50,
                pageToken=token,
            )
            for item in response.get("items", []):
                snippet = item.get("snippet", {})
                content = item.get("contentDetails", {})
                video_id = content.get("videoId") or snippet.get("resourceId", {}).get("videoId")
                published_raw = content.get("videoPublishedAt") or snippet.get("publishedAt")
                if not video_id or not published_raw:
                    continue
                published = parse_youtube_datetime(published_raw)
                if published < since_at:
                    exhausted = True
                    continue
                found.append(
                    {
                        "video_id": video_id,
                        "channel_id": channel["channel_id"],
                        "channel_title": channel["title"],
                        "title": snippet.get("title", ""),
                        "description": snippet.get("description", ""),
                        "published_at": published.isoformat(),
                        "duration_seconds": None,
                        "url": VIDEO_URL.format(video_id=video_id),
                    }
                )
            token = response.get("nextPageToken")
            if exhausted or not token:
                break
        return found

    def _playlist_videos_worker(
        self,
        channel: dict[str, str],
        since_at: datetime,
    ) -> list[dict[str, Any]]:
        return self._playlist_videos(channel, since_at, self._worker_service())

    def _scan_channel_feeds(
        self,
        channels: list[dict[str, str]],
        since_at: datetime,
    ) -> list[dict[str, Any]]:
        videos: list[dict[str, Any]] = []
        if len(channels) <= 1 or self.channel_workers == 1:
            futures: Iterable[tuple[dict[str, str], Any]] = (
                (channel, None) for channel in channels
            )
            executor = None
        else:
            executor = ThreadPoolExecutor(
                max_workers=min(self.channel_workers, len(channels)),
                thread_name_prefix="youtube-feed",
            )
            futures = [
                (
                    channel,
                    executor.submit(
                        self._playlist_videos_worker,
                        channel,
                        since_at,
                    ),
                )
                for channel in channels
            ]

        try:
            for index, (channel, future) in enumerate(futures, start=1):
                try:
                    channel_videos = (
                        self._playlist_videos(channel, since_at)
                        if future is None
                        else future.result()
                    )
                    videos.extend(channel_videos)
                except Exception:
                    self.logger.exception(
                        "Failed to inspect uploads for channel %s",
                        channel["channel_id"],
                    )
                if index % 10 == 0 or index == len(channels):
                    self.logger.info(
                        "Scanned %s/%s channels; found %s video(s) in range so far",
                        index,
                        len(channels),
                        len(videos),
                    )
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
        return videos

    def _add_video_details(self, videos: list[dict[str, Any]]) -> None:
        by_id = {video["video_id"]: video for video in videos}
        ids = list(by_id)
        for offset in range(0, len(ids), 50):
            response = self._execute_list(
                self.service,
                "videos",
                part="snippet,contentDetails",
                id=",".join(ids[offset : offset + 50]),
                maxResults=50,
            )
            for item in response.get("items", []):
                target = by_id.get(item["id"])
                if not target:
                    continue
                snippet = item.get("snippet", {})
                target["title"] = snippet.get("title", target["title"])
                target["description"] = snippet.get("description", target["description"])
                target["channel_title"] = snippet.get("channelTitle", target["channel_title"])
                target["duration_seconds"] = parse_iso8601_duration(
                    item.get("contentDetails", {}).get("duration")
                )

    @staticmethod
    def _duration_from_metadata(metadata: Any) -> int | None:
        if metadata is None:
            return None
        if isinstance(metadata, (int, float, str)):
            try:
                return int(metadata)
            except (TypeError, ValueError):
                return None
        if isinstance(metadata, Mapping):
            duration = metadata.get("duration_seconds")
        else:
            try:
                duration = metadata["duration_seconds"]
            except (IndexError, KeyError, TypeError):
                duration = getattr(metadata, "duration_seconds", None)
        try:
            return int(duration) if duration is not None else None
        except (TypeError, ValueError):
            return None

    def _normalize_video_metadata(self, raw: Any) -> dict[str, int | None]:
        if isinstance(raw, Mapping):
            return {
                str(video_id): self._duration_from_metadata(metadata)
                for video_id, metadata in raw.items()
            }

        normalized: dict[str, int | None] = {}
        if not isinstance(raw, Iterable) or isinstance(raw, (str, bytes)):
            return normalized
        for item in raw:
            if isinstance(item, str):
                normalized[item] = None
                continue
            try:
                video_id = item["video_id"]
            except (IndexError, KeyError, TypeError):
                video_id = getattr(item, "video_id", None)
            if video_id:
                normalized[str(video_id)] = self._duration_from_metadata(item)
        return normalized

    def _existing_video_metadata(
        self,
        video_ids: list[str],
    ) -> dict[str, int | None]:
        for helper_name in (
            "existing_video_metadata",
            "rows_for_ids",
            "known_video_ids",
        ):
            helper = getattr(self.storage, helper_name, None)
            if not callable(helper):
                continue
            try:
                return self._normalize_video_metadata(helper(video_ids))
            except Exception as error:
                self.logger.info(
                    "Unable to reuse stored YouTube metadata via %s; "
                    "fetching video details instead: %s",
                    helper_name,
                    error,
                )
        return {}

    def _videos_requiring_details(
        self,
        videos: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], int]:
        existing = self._existing_video_metadata([video["video_id"] for video in videos])
        requiring_details: list[dict[str, Any]] = []
        reused_count = 0
        for video in videos:
            video_id = video["video_id"]
            duration = existing.get(video_id)
            if video_id not in existing or duration is None:
                requiring_details.append(video)
                continue
            video["duration_seconds"] = duration
            reused_count += 1
        return requiring_details, reused_count

    def discover(self, since_at: datetime, run_id: str) -> list[str]:
        subscriptions = self._subscriptions()
        self.logger.info("Resolved %s YouTube subscriptions", len(subscriptions))
        channels = self._resolve_upload_playlists(subscriptions)
        self.logger.info(
            "Scanning %s channel upload feeds since %s",
            len(channels),
            since_at.isoformat(),
        )
        videos = self._scan_channel_feeds(channels, since_at)
        deduplicated = list({video["video_id"]: video for video in videos}.values())
        detail_videos, reused_count = self._videos_requiring_details(deduplicated)
        if detail_videos:
            self.logger.info(
                "Retrieving duration and metadata for %s discovered video(s)",
                len(detail_videos),
            )
        if reused_count:
            self.logger.info(
                "Reused stored duration metadata for %s discovered video(s)",
                reused_count,
            )
        self._add_video_details(detail_videos)
        new_count = 0
        for video in deduplicated:
            new_count += int(self.storage.upsert_video(video, run_id))
        self.storage.commit()
        self.logger.info("Discovered %s videos in range (%s new)", len(deduplicated), new_count)
        return [video["video_id"] for video in deduplicated]
