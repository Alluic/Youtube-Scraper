from __future__ import annotations

import ctypes
import hashlib
import html
import os
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

_TIMING_LINE = re.compile(
    r"(?P<start>\d{2}:\d{2}:\d{2}[.,]\d{3})\s+-->\s+"
    r"(?P<end>\d{2}:\d{2}:\d{2}[.,]\d{3})"
)
_NORMALIZED_LINE = re.compile(
    r"^\[(?P<hours>\d{2,}):(?P<minutes>\d{2}):(?P<seconds>\d{2})\]\s*(?P<text>.*)$"
)
_TAG = re.compile(r"<[^>]+>")
_WORD = re.compile(r"\w+(?:['’\-]\w+)*", re.UNICODE)
_TIMESTAMP_PREFIX = re.compile(r"(?m)^\[\d{2,}:\d{2}:\d{2}\]\s*")

TRANSCRIPT_BLOCK_SECONDS = 15
TRANSCRIPT_BLOCK_CHARS = 240
TRANSCRIPT_NORMALIZATION_VERSION = "rolling-cues-v2"
ROLLING_CAPTION_WINDOW_SECONDS = 15
ROLLING_CAPTION_WINDOW_WORDS = 120
MIN_ROLLING_OVERLAP_WORDS = 3
DEFAULT_CONTAINMENT_NGRAM_SIZE = 5
DEFAULT_CONTAINMENT_THRESHOLD = 0.90
MIN_CONTAINMENT_TOKENS = 20


@dataclass(frozen=True, slots=True)
class _TranscriptCue:
    start: int
    text: str


def timestamp_to_seconds(value: str) -> int:
    normalized = value.replace(",", ".")
    hours, minutes, seconds = normalized.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + int(float(seconds))


def format_timestamp(seconds: int | float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _clean_text(value: str) -> str:
    cleaned = html.unescape(_TAG.sub("", value))
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_vtt_cues(text: str) -> list[_TranscriptCue]:
    lines = text.replace("\ufeff", "").splitlines()
    cues: list[_TranscriptCue] = []
    current_start: int | None = None
    current_text: list[str] = []

    def flush() -> None:
        nonlocal current_text
        if current_start is None or not current_text:
            current_text = []
            return
        cleaned = _clean_text(" ".join(current_text))
        if cleaned:
            cues.append(_TranscriptCue(current_start, cleaned))
        current_text = []

    for raw_line in lines:
        line = raw_line.strip()
        timing = _TIMING_LINE.search(line)
        if timing:
            flush()
            current_start = timestamp_to_seconds(timing.group("start"))
            continue
        if not line or line == "WEBVTT" or line.startswith(("NOTE", "Kind:", "Language:")):
            continue
        if line.isdigit():
            continue
        if current_start is not None:
            current_text.append(line)
    flush()
    return cues


def _parse_normalized_cues(text: str) -> list[_TranscriptCue]:
    cues: list[_TranscriptCue] = []
    for raw_line in text.replace("\ufeff", "").splitlines():
        match = _NORMALIZED_LINE.match(raw_line.strip())
        if not match:
            continue
        start = (
            int(match.group("hours")) * 3600
            + int(match.group("minutes")) * 60
            + int(match.group("seconds"))
        )
        cleaned = _clean_text(match.group("text"))
        if cleaned:
            cues.append(_TranscriptCue(start, cleaned))
    return cues


def _comparison_token(value: str) -> str:
    normalized = re.sub(r"[^\w]+", "", value.casefold(), flags=re.UNICODE)
    return normalized or value.casefold()


def _contains_words(haystack: list[str], needle: list[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    width = len(needle)
    return any(
        haystack[offset : offset + width] == needle for offset in range(len(haystack) - width + 1)
    )


def _novel_cues(cues: Iterable[_TranscriptCue]) -> Iterator[tuple[int, list[str]]]:
    recent: list[str] = []
    previous_start: int | None = None

    for cue in cues:
        words = cue.text.split()
        comparable = [_comparison_token(word) for word in words]
        if not words:
            continue
        if (
            previous_start is None
            or cue.start < previous_start
            or cue.start - previous_start > ROLLING_CAPTION_WINDOW_SECONDS
        ):
            recent = []

        overlap = 0
        limit = min(len(recent), len(comparable))
        for size in range(limit, MIN_ROLLING_OVERLAP_WORDS - 1, -1):
            if recent[-size:] == comparable[:size]:
                overlap = size
                break

        contained = len(comparable) >= MIN_ROLLING_OVERLAP_WORDS and _contains_words(
            recent, comparable
        )
        if overlap == len(comparable) or contained:
            novel_words: list[str] = []
        else:
            novel_words = words[overlap:]

        if novel_words:
            yield cue.start, novel_words
            recent.extend(_comparison_token(word) for word in novel_words)
            recent = recent[-ROLLING_CAPTION_WINDOW_WORDS:]
        previous_start = cue.start


def _render_blocks(
    cues: Iterable[_TranscriptCue],
    *,
    remove_overlap: bool = True,
) -> str:
    blocks: list[tuple[int, str]] = []
    block_start: int | None = None
    block_words: list[str] = []
    block_chars = 0

    def flush() -> None:
        nonlocal block_start, block_words, block_chars
        if block_start is not None and block_words:
            blocks.append((block_start, " ".join(block_words)))
        block_start = None
        block_words = []
        block_chars = 0

    cue_words: Iterable[tuple[int, list[str]]]
    if remove_overlap:
        cue_words = _novel_cues(cues)
    else:
        cue_words = ((cue.start, cue.text.split()) for cue in cues if cue.text.strip())

    for start, words in cue_words:
        if (
            block_start is not None
            and block_words
            and start - block_start >= TRANSCRIPT_BLOCK_SECONDS
        ):
            flush()
        for word in words:
            addition = len(word) + (1 if block_words else 0)
            if block_words and block_chars + addition > TRANSCRIPT_BLOCK_CHARS:
                flush()
            if block_start is None:
                block_start = start
            block_words.append(word)
            block_chars += len(word) + (1 if block_chars else 0)
    flush()
    return "\n".join(f"[{format_timestamp(start)}] {text}" for start, text in blocks)


def _is_canonical_normalized(cues: list[_TranscriptCue]) -> bool:
    if len(cues) <= 1:
        return bool(cues)
    average_chars = sum(len(cue.text) for cue in cues) / len(cues)
    gaps = [
        current.start - previous.start
        for previous, current in zip(cues, cues[1:], strict=False)
        if current.start >= previous.start
    ]
    return (
        average_chars >= TRANSCRIPT_BLOCK_CHARS * 0.60
        or bool(gaps)
        and median(gaps) >= TRANSCRIPT_BLOCK_SECONDS * 0.60
    )


def normalize_transcript(text: str) -> str:
    """Normalize raw VTT or legacy timestamped text into compact, stable blocks."""

    if _TIMING_LINE.search(text):
        cues = _parse_vtt_cues(text)
    else:
        cues = _parse_normalized_cues(text)
        if _is_canonical_normalized(cues):
            return "\n".join(f"[{format_timestamp(cue.start)}] {cue.text}" for cue in cues)
        if not cues:
            cleaned = _clean_text(text)
            cues = [_TranscriptCue(0, cleaned)] if cleaned else []
    return _render_blocks(cues)


def normalize_vtt(text: str) -> str:
    """Backward-compatible entry point for transcript normalization."""

    return normalize_transcript(text)


def normalized_whisper_segments(segments: Iterable[Any]) -> str:
    cues: list[_TranscriptCue] = []
    for segment in segments:
        text = _clean_text(str(segment.text))
        if text:
            cues.append(_TranscriptCue(max(0, int(segment.start)), text))
    return _render_blocks(cues, remove_overlap=False)


def transcript_sha256(transcript: str) -> str:
    """Return a stable SHA-256 for semantically normalized transcript text."""

    canonical = normalize_transcript(transcript)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def atomic_write_transcript(path: Path, transcript: str) -> None:
    """Atomically replace a transcript without exposing a partially written cache."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(transcript, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _transcript_words(transcript: str) -> tuple[str, ...]:
    without_timestamps = _TIMESTAMP_PREFIX.sub("", transcript)
    cleaned = _clean_text(without_timestamps).casefold()
    return tuple(_WORD.findall(cleaned))


def transcript_containment_score(
    candidate: str,
    container: str,
    ngram_size: int = DEFAULT_CONTAINMENT_NGRAM_SIZE,
) -> float:
    """Return the fraction of candidate n-grams represented by the container."""

    if ngram_size < 1:
        raise ValueError("ngram_size must be positive")
    candidate_words = _transcript_words(candidate)
    container_words = _transcript_words(container)
    if not candidate_words:
        return 0.0
    if candidate_words == container_words:
        return 1.0
    if len(candidate_words) < ngram_size or len(container_words) < ngram_size:
        return 0.0

    candidate_ngrams = Counter(
        tuple(candidate_words[offset : offset + ngram_size])
        for offset in range(len(candidate_words) - ngram_size + 1)
    )
    container_ngrams = Counter(
        tuple(container_words[offset : offset + ngram_size])
        for offset in range(len(container_words) - ngram_size + 1)
    )
    matched = sum(
        min(count, container_ngrams.get(ngram, 0)) for ngram, count in candidate_ngrams.items()
    )
    return matched / sum(candidate_ngrams.values())


def is_transcript_contained(
    candidate: str,
    container: str,
    threshold: float = DEFAULT_CONTAINMENT_THRESHOLD,
    ngram_size: int = DEFAULT_CONTAINMENT_NGRAM_SIZE,
) -> bool:
    """Conservatively detect whether a transcript is contained in another."""

    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    candidate_words = _transcript_words(candidate)
    container_words = _transcript_words(container)
    if len(candidate_words) < MIN_CONTAINMENT_TOKENS:
        return candidate_words == container_words and bool(candidate_words)
    return (
        transcript_containment_score(
            candidate,
            container,
            ngram_size=ngram_size,
        )
        >= threshold
    )


class TranscriptProvider:
    def __init__(self, transcript_dir: Path, temp_dir: Path, language: str, logger: Any):
        self.transcript_dir = transcript_dir
        self.temp_dir = temp_dir
        self.language = language
        self.logger = logger
        self.transcript_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _work_directory(self, video_id: str, purpose: str) -> Iterator[Path]:
        safe_video_id = re.sub(r"[^A-Za-z0-9_-]", "_", video_id)
        work = Path(
            tempfile.mkdtemp(
                prefix=f"{safe_video_id}-{purpose}-",
                dir=self.temp_dir,
            )
        )
        try:
            yield work
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _yt_dlp_logger(self) -> Any:
        provider = self

        class YtDlpLogger:
            def debug(self, message: str) -> None:
                provider.logger.debug("yt-dlp: %s", message)

            def info(self, message: str) -> None:
                provider.logger.debug("yt-dlp: %s", message)

            def warning(self, message: str) -> None:
                provider.logger.debug("yt-dlp warning: %s", message)

            def error(self, message: str) -> None:
                provider.logger.debug("yt-dlp error: %s", message)

        return YtDlpLogger()

    def _preferred_language(self, tracks: dict[str, Any]) -> str | None:
        if not tracks:
            return None
        requested = self.language.casefold()
        by_casefold = {key.casefold(): key for key in tracks}
        if requested in by_casefold:
            return by_casefold[requested]

        base = re.split(r"[-_.]", requested, maxsplit=1)[0]
        if base in by_casefold:
            return by_casefold[base]
        variants = sorted(
            key
            for folded, key in by_casefold.items()
            if folded.startswith((f"{base}-", f"{base}_", f"{base}."))
        )
        return variants[0] if variants else None

    def _caption_tracks(self, info: dict[str, Any]) -> Iterator[tuple[dict[str, Any], str]]:
        for field, source in (
            ("subtitles", "manual_captions"),
            ("automatic_captions", "auto_captions"),
        ):
            tracks = info.get(field) or {}
            language = self._preferred_language(tracks)
            if not language:
                continue
            formats = tracks.get(language) or []
            selected = next(
                (
                    item
                    for item in formats
                    if str(item.get("ext", "")).casefold() == "vtt"
                    and (item.get("url") or item.get("data") is not None)
                ),
                None,
            )
            if selected:
                yield selected, source

    @staticmethod
    def _read_caption_track(ydl: Any, track: dict[str, Any]) -> str:
        data = track.get("data")
        if data is None:
            response = ydl.urlopen(track["url"])
            try:
                data = response.read()
            finally:
                response.close()
        if isinstance(data, bytes):
            return data.decode("utf-8-sig", errors="replace")
        return str(data)

    def _retrieve_captions(self, video_id: str, url: str) -> tuple[str, str] | None:
        try:
            from yt_dlp import YoutubeDL
        except ImportError as exc:  # pragma: no cover - installation guard
            raise RuntimeError("The `yt-dlp` package is not installed.") from exc

        with self._work_directory(video_id, "subtitles") as work:
            options = {
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "skip_download": True,
                "outtmpl": str(work / f"{video_id}.%(ext)s"),
                "retries": 3,
                "fragment_retries": 3,
                "extractor_retries": 3,
                "logger": self._yt_dlp_logger(),
            }
            with YoutubeDL(options) as ydl:
                info = ydl.extract_info(url, download=False)
                if not isinstance(info, dict):
                    return None
                tracks = list(self._caption_tracks(info))
                if not tracks:
                    return None
                last_track_error: Exception | None = None
                for track, source in tracks:
                    try:
                        normalized = normalize_transcript(self._read_caption_track(ydl, track))
                    except Exception as exc:
                        last_track_error = exc
                        self.logger.debug(
                            "Unable to read %s for %s: %s",
                            source,
                            video_id,
                            exc,
                        )
                        continue
                    if normalized.strip():
                        return normalized, source
                if last_track_error:
                    raise last_track_error
                return None

    def captions(self, video_id: str, url: str) -> tuple[Path, str] | None:
        retrieved = self._retrieve_captions(video_id, url)
        if not retrieved:
            return None
        normalized, source = retrieved
        target = self.transcript_dir / f"{video_id}.txt"
        atomic_write_transcript(target, normalized)
        return target, source

    def _download_audio_to(self, video_id: str, url: str, work: Path) -> Path:
        try:
            from yt_dlp import YoutubeDL
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("The `yt-dlp` package is not installed.") from exc
        options = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "format": "bestaudio[protocol^=http]/bestaudio/best",
            "outtmpl": str(work / f"{video_id}.%(ext)s"),
            "logger": self._yt_dlp_logger(),
        }
        with YoutubeDL(options) as ydl:
            ydl.download([url])
        candidates = [
            path
            for path in work.iterdir()
            if path.is_file() and path.suffix.lower() not in {".part", ".ytdl"}
        ]
        if not candidates:
            raise RuntimeError(f"yt-dlp produced no audio file for {video_id}")
        return candidates[0]

    @contextmanager
    def downloaded_audio(self, video_id: str, url: str) -> Iterator[Path]:
        """Yield downloaded audio and remove its work directory on every exit path."""

        with self._work_directory(video_id, "audio") as work:
            yield self._download_audio_to(video_id, url, work)

    def download_audio(self, video_id: str, url: str) -> tuple[Path, Path]:
        """Compatibility API; callers should prefer ``downloaded_audio``."""

        safe_video_id = re.sub(r"[^A-Za-z0-9_-]", "_", video_id)
        work = Path(
            tempfile.mkdtemp(
                prefix=f"{safe_video_id}-audio-",
                dir=self.temp_dir,
            )
        )
        try:
            return self._download_audio_to(video_id, url, work), work
        except Exception:
            shutil.rmtree(work, ignore_errors=True)
            raise

    def save_whisper(self, video_id: str, transcript: str) -> Path:
        target = self.transcript_dir / f"{video_id}.txt"
        atomic_write_transcript(target, normalize_transcript(transcript))
        return target


class WhisperTranscriber:
    def __init__(self, model_name: str, logger: Any) -> None:
        self.model_name = model_name
        self.logger = logger
        self._model: Any | None = None
        self._device = "cuda"

    @staticmethod
    def cuda_runtime_diagnostic() -> tuple[bool, str]:
        """Check for a CUDA device and the Windows runtime DLLs used by CTranslate2."""

        try:
            import ctranslate2
        except ImportError:
            return False, "CTranslate2 is not installed."
        try:
            device_count = int(ctranslate2.get_cuda_device_count())
        except Exception as exc:
            return False, f"Unable to query CUDA devices: {exc}"
        if device_count < 1:
            return False, "CTranslate2 did not detect a CUDA device."
        if os.name == "nt":
            missing: list[str] = []
            for library in ("cublas64_12.dll", "cudnn64_9.dll"):
                try:
                    ctypes.WinDLL(library)
                except OSError:
                    missing.append(library)
            if missing:
                return False, "Missing CUDA runtime libraries: " + ", ".join(missing)
        return True, f"CUDA runtime available ({device_count} device(s))."

    def _load(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("The `faster-whisper` package is not installed.") from exc
            if self._device == "cpu":
                self.logger.info("Loading Whisper model %s on CPU int8", self.model_name)
                self._model = WhisperModel(
                    self.model_name,
                    device="cpu",
                    compute_type="int8",
                )
                return self._model
            self.logger.info("Loading Whisper model %s on CUDA", self.model_name)
            try:
                self._model = WhisperModel(
                    self.model_name,
                    device="cuda",
                    compute_type="float16",
                )
            except Exception:
                self.logger.warning(
                    "CUDA Whisper initialization failed; using CPU int8",
                    exc_info=True,
                )
                self._device = "cpu"
                self._model = WhisperModel(
                    self.model_name,
                    device="cpu",
                    compute_type="int8",
                )
        return self._model

    @staticmethod
    def _is_cuda_runtime_error(error: Exception) -> bool:
        message = str(error).casefold()
        markers = (
            "cublas",
            "cudnn",
            "cuda",
            "cannot be loaded",
            "not found",
        )
        return any(marker in message for marker in markers)

    def _transcribe_with_loaded_model(self, audio_path: Path) -> str:
        model = self._load()
        segments, _info = model.transcribe(
            str(audio_path),
            beam_size=5,
            vad_filter=True,
        )
        transcript = normalized_whisper_segments(segments)
        if not transcript.strip():
            raise RuntimeError("Whisper returned an empty transcript.")
        return transcript

    def transcribe(self, audio_path: Path) -> str:
        try:
            return self._transcribe_with_loaded_model(audio_path)
        except RuntimeError as exc:
            if self._device != "cuda" or not self._is_cuda_runtime_error(exc):
                raise
            self.logger.warning(
                "CUDA runtime is unavailable during transcription; retrying on CPU int8: %s",
                exc,
            )
            self._model = None
            self._device = "cpu"
            return self._transcribe_with_loaded_model(audio_path)
