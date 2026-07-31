import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from youtube_digest.transcripts import (
    TranscriptProvider,
    WhisperTranscriber,
    format_timestamp,
    is_transcript_contained,
    normalize_transcript,
    normalize_vtt,
    normalized_whisper_segments,
    transcript_containment_score,
    transcript_sha256,
)


class Logger:
    def debug(self, *_args: object) -> None:
        pass

    def info(self, *_args: object) -> None:
        pass

    def warning(self, *_args: object, **_kwargs: object) -> None:
        pass


def test_vtt_normalization_and_deduplication() -> None:
    source = """WEBVTT

00:00:01.000 --> 00:00:03.000
<c>Inflation is falling.</c>

00:00:03.000 --> 00:00:05.000
Inflation is falling.

00:01:05.000 --> 00:01:07.000
Watch <b>bond yields</b>.
"""

    normalized = normalize_vtt(source)

    assert normalized.count("Inflation is falling.") == 1
    assert "[00:01:05] Watch bond yields." in normalized


def test_vtt_normalization_removes_rolling_caption_overlap() -> None:
    source = """WEBVTT

00:00:02.000 --> 00:00:04.000
Bloomberg Tech is live from the heart of

00:00:04.000 --> 00:00:06.000
Bloomberg Tech is live from the heart of Silicon Valley

00:00:06.000 --> 00:00:08.000
the heart of Silicon Valley

00:00:08.000 --> 00:00:10.000
the heart of Silicon Valley with market news.
"""

    normalized = normalize_vtt(source)

    assert normalized == (
        "[00:00:02] Bloomberg Tech is live from the heart of Silicon Valley with market news."
    )


def test_normalization_creates_bounded_timestamped_blocks() -> None:
    source = """WEBVTT

00:00:00.000 --> 00:00:02.000
First statement.

00:00:14.000 --> 00:00:15.000
Second statement.

00:00:15.000 --> 00:00:17.000
Third statement.

00:00:16.000 --> 00:00:18.000
""" + " ".join(f"unique{index}" for index in range(60))

    normalized = normalize_transcript(source)
    lines = normalized.splitlines()

    assert lines[0] == "[00:00:00] First statement. Second statement."
    assert lines[1].startswith("[00:00:15] Third statement.")
    assert all(len(line.partition("] ")[2]) <= 240 for line in lines)


def test_normalization_is_idempotent_for_legacy_timestamped_text() -> None:
    legacy = """[00:00:02] Bloomberg Tech is live from the heart of
[00:00:04] Bloomberg Tech is live from the heart of Silicon Valley
[00:00:06] the heart of Silicon Valley
[00:00:08] the heart of Silicon Valley with market news.
[00:00:20] A separate timestamped statement.
"""

    normalized = normalize_transcript(legacy)

    assert normalize_transcript(normalized) == normalized
    assert normalized.count("Bloomberg Tech") == 1
    assert normalized.count("Silicon Valley") == 1


def test_transcript_sha_is_stable_across_line_endings_and_legacy_normalization() -> None:
    first = "[00:00:01] Inflation is falling.\r\n[00:00:20] Watch bond yields.\r\n"
    second = "[00:00:01] Inflation is falling.\n[00:00:20] Watch bond yields.\n"

    digest = transcript_sha256(first)

    assert digest == transcript_sha256(second)
    assert len(digest) == 64


def test_whisper_normalization_preserves_spoken_repetition() -> None:
    segments = [
        SimpleNamespace(start=1.0, text="This matters."),
        SimpleNamespace(start=2.0, text="This matters."),
    ]

    normalized = normalized_whisper_segments(segments)

    assert normalized == "[00:00:01] This matters. This matters."


def test_transcript_containment_uses_directional_five_gram_coverage() -> None:
    candidate_words = [f"term{index}" for index in range(40)]
    candidate = "[00:00:00] " + " ".join(candidate_words)
    container = (
        "[00:00:00] preface context words before candidate "
        + " ".join(candidate_words)
        + " trailing context words after candidate"
    )
    changed = "[00:00:00] " + " ".join(
        word if index % 4 else f"changed{index}" for index, word in enumerate(candidate_words)
    )

    assert transcript_containment_score(candidate, container) == 1.0
    assert is_transcript_contained(candidate, container)
    assert transcript_containment_score(changed, container) < 0.90
    assert not is_transcript_contained(changed, container)
    assert not is_transcript_contained("short exact phrase", container)


def test_caption_retrieval_extracts_once_and_prefers_manual_english(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Response:
        def __init__(self, value: str) -> None:
            self.value = value
            self.closed = False

        def read(self) -> bytes:
            return self.value.encode()

        def close(self) -> None:
            self.closed = True

    class FakeYoutubeDL:
        extract_calls = 0
        opened_urls: list[str] = []

        def __init__(self, _options: dict[str, object]) -> None:
            pass

        def __enter__(self) -> "FakeYoutubeDL":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def extract_info(self, _url: str, download: bool) -> dict[str, object]:
            assert not download
            type(self).extract_calls += 1
            return {
                "subtitles": {"en-US": [{"ext": "vtt", "url": "https://captions/manual"}]},
                "automatic_captions": {"en": [{"ext": "vtt", "url": "https://captions/auto"}]},
            }

        def urlopen(self, url: str) -> Response:
            type(self).opened_urls.append(url)
            return Response("WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nManual caption text.\n")

    monkeypatch.setitem(
        sys.modules,
        "yt_dlp",
        SimpleNamespace(YoutubeDL=FakeYoutubeDL),
    )
    transcript_dir = tmp_path / "transcripts"
    temp_dir = tmp_path / "temp"
    provider = TranscriptProvider(transcript_dir, temp_dir, "en", Logger())

    result = provider.captions("video-id", "https://youtube.test/watch")

    assert result is not None
    target, source = result
    assert source == "manual_captions"
    assert target.read_text(encoding="utf-8") == "[00:00:01] Manual caption text."
    assert FakeYoutubeDL.extract_calls == 1
    assert FakeYoutubeDL.opened_urls == ["https://captions/manual"]
    assert list(temp_dir.iterdir()) == []


def test_caption_retrieval_uses_automatic_english_when_manual_is_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeYoutubeDL:
        extract_calls = 0

        def __init__(self, _options: dict[str, object]) -> None:
            pass

        def __enter__(self) -> "FakeYoutubeDL":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def extract_info(self, _url: str, download: bool) -> dict[str, object]:
            assert not download
            type(self).extract_calls += 1
            return {
                "subtitles": {},
                "automatic_captions": {
                    "en": [
                        {
                            "ext": "vtt",
                            "data": (
                                "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nAutomatic caption text.\n"
                            ),
                        }
                    ]
                },
            }

    monkeypatch.setitem(
        sys.modules,
        "yt_dlp",
        SimpleNamespace(YoutubeDL=FakeYoutubeDL),
    )
    provider = TranscriptProvider(
        tmp_path / "transcripts",
        tmp_path / "temp",
        "en",
        Logger(),
    )

    result = provider.captions("video-id", "https://youtube.test/watch")

    assert result is not None
    target, source = result
    assert source == "auto_captions"
    assert target.read_text(encoding="utf-8") == "[00:00:01] Automatic caption text."
    assert FakeYoutubeDL.extract_calls == 1


def test_downloaded_audio_context_always_removes_work_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeYoutubeDL:
        def __init__(self, options: dict[str, object]) -> None:
            self.options = options

        def __enter__(self) -> "FakeYoutubeDL":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def download(self, _urls: list[str]) -> None:
            output = Path(str(self.options["outtmpl"]).replace("%(ext)s", "webm"))
            output.write_bytes(b"audio")

    monkeypatch.setitem(
        sys.modules,
        "yt_dlp",
        SimpleNamespace(YoutubeDL=FakeYoutubeDL),
    )
    transcript_dir = tmp_path / "transcripts"
    temp_dir = tmp_path / "temp"
    provider = TranscriptProvider(transcript_dir, temp_dir, "en", Logger())

    with pytest.raises(RuntimeError, match="consumer failed"):
        with provider.downloaded_audio("video-id", "https://youtube.test/watch") as audio:
            work = audio.parent
            assert audio.read_bytes() == b"audio"
            assert work.exists()
            raise RuntimeError("consumer failed")

    assert not work.exists()
    assert list(temp_dir.iterdir()) == []


def test_caption_extraction_failure_propagates_and_cleans_temp_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingYoutubeDL:
        def __init__(self, _options: dict[str, object]) -> None:
            pass

        def __enter__(self) -> "FailingYoutubeDL":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def extract_info(self, _url: str, download: bool) -> dict[str, object]:
            assert not download
            raise RuntimeError("caption network failed")

    monkeypatch.setitem(
        sys.modules,
        "yt_dlp",
        SimpleNamespace(YoutubeDL=FailingYoutubeDL),
    )
    temp_dir = tmp_path / "temp"
    provider = TranscriptProvider(tmp_path / "transcripts", temp_dir, "en", Logger())

    with pytest.raises(RuntimeError, match="caption network failed"):
        provider.captions("video-id", "https://youtube.test/watch")

    assert list(temp_dir.iterdir()) == []


def test_audio_download_failure_propagates_and_cleans_temp_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingYoutubeDL:
        def __init__(self, _options: dict[str, object]) -> None:
            pass

        def __enter__(self) -> "FailingYoutubeDL":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def download(self, _urls: list[str]) -> None:
            raise RuntimeError("audio network failed")

    monkeypatch.setitem(
        sys.modules,
        "yt_dlp",
        SimpleNamespace(YoutubeDL=FailingYoutubeDL),
    )
    temp_dir = tmp_path / "temp"
    provider = TranscriptProvider(tmp_path / "transcripts", temp_dir, "en", Logger())

    with pytest.raises(RuntimeError, match="audio network failed"):
        with provider.downloaded_audio("video-id", "https://youtube.test/watch"):
            raise AssertionError("download failure should occur before yielding")

    assert list(temp_dir.iterdir()) == []


def test_timestamp_format() -> None:
    assert format_timestamp(0) == "00:00:00"
    assert format_timestamp(3723) == "01:02:03"


def test_cuda_runtime_error_detection() -> None:
    assert WhisperTranscriber._is_cuda_runtime_error(
        RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
    )
    assert not WhisperTranscriber._is_cuda_runtime_error(
        RuntimeError("Whisper returned an empty transcript.")
    )


def test_cuda_diagnostic_reports_absent_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        sys.modules,
        "ctranslate2",
        SimpleNamespace(get_cuda_device_count=lambda: 0),
    )

    available, message = WhisperTranscriber.cuda_runtime_diagnostic()

    assert not available
    assert "did not detect" in message


def test_transcription_retries_on_cpu_after_lazy_cuda_failure() -> None:
    class CudaModel:
        def transcribe(self, *_args: object, **_kwargs: object) -> tuple[object, None]:
            def segments() -> object:
                raise RuntimeError("Library cublas64_12.dll is not found")
                yield  # pragma: no cover

            return segments(), None

    class CpuModel:
        def transcribe(self, *_args: object, **_kwargs: object) -> tuple[list[object], None]:
            return [SimpleNamespace(start=1.0, text="CPU fallback worked.")], None

    class TestTranscriber(WhisperTranscriber):
        def _load(self) -> object:
            return CudaModel() if self._device == "cuda" else CpuModel()

    transcriber = TestTranscriber("medium.en", Logger())

    transcript = transcriber.transcribe(Path("unused-audio.webm"))

    assert transcriber._device == "cpu"
    assert transcript == "[00:00:01] CPU fallback worked."
