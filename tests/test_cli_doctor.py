from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from youtube_digest import cli, doctor
from youtube_digest.config import AppConfig


@pytest.mark.parametrize(
    ("command", "profile"),
    (("run", "fast"), ("backfill", "quality")),
)
def test_profile_and_refresh_flags_parse(command: str, profile: str) -> None:
    args = cli.build_parser().parse_args([command, "--profile", profile, "--refresh"])

    assert args.command == command
    assert args.profile == profile
    assert args.refresh is True


def test_run_forwards_profile_and_refresh_to_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = SimpleNamespace(log_dir=Path("unused"))
    logger = object()
    captured: dict[str, Any] = {}

    monkeypatch.setattr(cli, "load_config", lambda: config)
    monkeypatch.setattr(cli, "configure_logging", lambda *_args: logger)

    def fake_run_pipeline(
        actual_config: object,
        actual_logger: object,
        **kwargs: Any,
    ) -> SimpleNamespace:
        captured.update(
            config=actual_config,
            logger=actual_logger,
            **kwargs,
        )
        return SimpleNamespace(
            preview_messages=[],
            run_id="run-1",
            discovered=0,
            delivered=0,
            failures=[],
        )

    monkeypatch.setattr(cli, "run_pipeline", fake_run_pipeline)

    exit_code = cli.main(["run", "--profile", "balanced", "--refresh"])

    assert exit_code == 0
    assert captured["config"] is config
    assert captured["logger"] is logger
    assert captured["profile"] == "balanced"
    assert captured["force_refresh"] is True


def test_reanalyze_defaults_to_preview_and_requires_explicit_send(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = SimpleNamespace(log_dir=Path("unused"))
    logger = object()
    captured: dict[str, Any] = {}

    monkeypatch.setattr(cli, "load_config", lambda: config)
    monkeypatch.setattr(cli, "configure_logging", lambda *_args: logger)

    def fake_reanalyze(
        actual_config: object,
        actual_logger: object,
        video_id: str,
        **kwargs: Any,
    ) -> SimpleNamespace:
        captured.update(
            config=actual_config,
            logger=actual_logger,
            video_id=video_id,
            **kwargs,
        )
        return SimpleNamespace(
            video_id=video_id,
            preview_messages=["<b>Preview</b>"],
            sent_messages=0,
        )

    monkeypatch.setattr(cli, "reanalyze_video", fake_reanalyze)

    exit_code = cli.main(["reanalyze", "video-123", "--profile", "quality"])

    assert exit_code == 0
    assert captured == {
        "config": config,
        "logger": logger,
        "video_id": "video-123",
        "send": False,
        "profile": "quality",
    }
    output = capsys.readouterr().out
    assert "<b>Preview</b>" in output
    assert "reanalyzed=video-123 sent_messages=0" in output


def test_missing_whisper_cuda_dlls_render_as_warning(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with monkeypatch.context() as cuda_patch:
        cuda_patch.setattr(doctor.os, "name", "nt")
        cuda_patch.setattr(
            doctor,
            "_windows_dll_available",
            lambda _name: False,
        )
        warning = doctor._whisper_cuda_check()

    assert warning.ok is True
    assert warning.warning is True
    assert "CPU fallback will be used" in warning.detail
    assert "cublas64_12.dll" in warning.detail
    assert "cudnn64_9.dll" in warning.detail

    monkeypatch.setattr(
        cli,
        "load_config",
        lambda: SimpleNamespace(log_dir=Path("unused")),
    )
    monkeypatch.setattr(cli, "configure_logging", lambda *_args: object())
    monkeypatch.setattr(cli, "run_checks", lambda *_args: [warning])

    exit_code = cli.main(["doctor"])

    assert exit_code == 0
    assert "[WARN] Whisper CUDA:" in capsys.readouterr().out


class _FakeYouTubeService:
    def subscriptions(self) -> _FakeYouTubeService:
        return self

    def list(self, **_kwargs: Any) -> _FakeYouTubeService:
        return self

    def execute(self) -> dict[str, Any]:
        return {"pageInfo": {"totalResults": 12}}


class _FakeTelegramClient:
    def __init__(self, token: str, chat_id: str) -> None:
        assert token == "fake-token"
        self.chat_id = chat_id

    def get_me(self) -> dict[str, str]:
        return {"username": "test-bot"}

    def get_chat(self) -> dict[str, str]:
        return {"id": self.chat_id}


class _FakeOllamaClient:
    instances: list[_FakeOllamaClient] = []

    def __init__(self, url: str, model: str, _logger: Any) -> None:
        self.url = url
        self.model = model
        self.requested_models: list[str] = []
        self.__class__.instances.append(self)

    def ensure_running(self) -> None:
        return None

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, str] | None = None,
        *,
        timeout: int,
    ) -> dict[str, Any]:
        if method == "GET" and path == "/api/ps":
            assert timeout == 10
            return {
                "models": [
                    {
                        "model": "analysis-model",
                        "size": 7_000,
                        "size_vram": 7_000,
                        "context_length": 4_096,
                    }
                ]
            }
        assert method == "POST" and path == "/api/show"
        assert timeout == 30 and payload is not None
        self.requested_models.append(payload["model"])
        return {
            "details": {
                "parameter_size": "7B",
                "quantization_level": "Q4_K_M",
            }
        }


def _patch_external_doctor_checks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ffmpeg_path: str | None,
) -> None:
    _FakeOllamaClient.instances.clear()
    monkeypatch.setattr(doctor, "OllamaClient", _FakeOllamaClient)
    monkeypatch.setattr(
        doctor,
        "build_youtube_service",
        lambda _token_path: _FakeYouTubeService(),
    )
    monkeypatch.setattr(doctor, "get_telegram_token", lambda: "fake-token")
    monkeypatch.setattr(doctor, "TelegramClient", _FakeTelegramClient)
    monkeypatch.setattr(
        doctor.shutil,
        "which",
        lambda executable: ffmpeg_path if executable == "ffmpeg" else None,
    )
    monkeypatch.setattr(
        doctor,
        "_whisper_cuda_check",
        lambda: doctor.CheckResult("Whisper CUDA", True, "stubbed"),
    )


def test_doctor_checks_models_for_configured_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_external_doctor_checks(
        monkeypatch,
        ffmpeg_path=r"C:\tools\ffmpeg.exe",
    )
    config = AppConfig(
        data_dir=tmp_path,
        telegram_chat_id="-123",
        ollama_model="quality-model",
        analysis_model="analysis-model",
        synthesis_model="synthesis-model",
        performance_profile="balanced",
    )

    results = doctor.run_checks(config, logger=object())

    ollama = _FakeOllamaClient.instances[0]
    assert ollama.model == "analysis-model"
    assert ollama.requested_models == ["analysis-model", "synthesis-model"]
    model_results = [result for result in results if result.name.startswith("Ollama ")]
    assert [result.name for result in model_results] == [
        "Ollama analysis model",
        "Ollama synthesis model",
    ]
    assert all(result.ok for result in model_results)
    assert "analysis-model 7B Q4_K_M" == model_results[0].detail
    assert "synthesis-model 7B Q4_K_M" == model_results[1].detail
    residency = next(result for result in results if result.name == "Model residency")
    assert residency.warning is True
    assert "analysis-model: GPU, context 4096" in residency.detail
    assert "not currently resident: synthesis-model" in residency.detail


@pytest.mark.parametrize(
    ("ffmpeg_path", "expected_ok"),
    ((r"C:\tools\ffmpeg.exe", True), (None, False)),
)
def test_doctor_reports_ffmpeg_availability(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ffmpeg_path: str | None,
    expected_ok: bool,
) -> None:
    _patch_external_doctor_checks(monkeypatch, ffmpeg_path=ffmpeg_path)
    config = AppConfig(data_dir=tmp_path, telegram_chat_id="-123")

    results = doctor.run_checks(config, logger=object())

    ffmpeg = next(result for result in results if result.name == "FFmpeg")
    assert ffmpeg.ok is expected_ok
    if ffmpeg_path:
        assert ffmpeg.detail == ffmpeg_path
    else:
        assert "Not found on PATH" in ffmpeg.detail
