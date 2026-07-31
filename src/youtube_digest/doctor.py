from __future__ import annotations

import ctypes
import os
import shutil
from dataclasses import dataclass
from typing import Any

from youtube_digest.config import AppConfig, get_telegram_token
from youtube_digest.ollama_client import OllamaClient
from youtube_digest.telegram import TelegramClient
from youtube_digest.transcripts import WhisperTranscriber
from youtube_digest.youtube import build_youtube_service


@dataclass(slots=True)
class CheckResult:
    name: str
    ok: bool
    detail: str
    warning: bool = False


def _windows_dll_available(name: str) -> bool:
    if os.name != "nt":
        return True
    try:
        ctypes.WinDLL(name)  # type: ignore[attr-defined]
        return True
    except OSError:
        return False


def _whisper_cuda_check() -> CheckResult:
    if os.name != "nt":
        return CheckResult(
            "Whisper CUDA",
            True,
            "CUDA DLL preflight is Windows-specific; runtime fallback remains enabled.",
            warning=True,
        )
    required = ("cublas64_12.dll", "cudnn64_9.dll")
    missing = [name for name in required if not _windows_dll_available(name)]
    if missing:
        return CheckResult(
            "Whisper CUDA",
            True,
            "CPU fallback will be used; unavailable DLLs: " + ", ".join(missing),
            warning=True,
        )
    available, detail = WhisperTranscriber.cuda_runtime_diagnostic()
    if not available:
        return CheckResult(
            "Whisper CUDA",
            True,
            f"CPU fallback will be used; {detail}",
            warning=True,
        )
    return CheckResult("Whisper CUDA", True, detail)


def _model_residency(
    ollama: OllamaClient,
    configured_models: tuple[str, ...],
) -> CheckResult:
    try:
        response = ollama._request(  # noqa: SLF001 - health diagnostic
            "GET",
            "/api/ps",
            timeout=10,
        )
        loaded = response.get("models", [])
        details: list[str] = []
        loaded_names: set[str] = set()
        for entry in loaded:
            name = str(entry.get("model") or entry.get("name") or "unknown")
            loaded_names.add(name)
            total_bytes = int(entry.get("size") or 0)
            vram_bytes = int(entry.get("size_vram") or 0)
            gpu_share = vram_bytes / total_bytes if total_bytes else 0.0
            if gpu_share >= 0.99:
                placement = "GPU"
            elif gpu_share > 0:
                placement = f"{gpu_share:.0%} GPU / {1 - gpu_share:.0%} CPU"
            else:
                placement = "CPU"
            context = entry.get("context_length")
            suffix = f", context {context}" if context else ""
            details.append(f"{name}: {placement}{suffix}")
        missing = [
            model
            for model in configured_models
            if not any(
                loaded_name == model or loaded_name.startswith(f"{model}:")
                for loaded_name in loaded_names
            )
        ]
        if missing:
            details.append("not currently resident: " + ", ".join(missing))
        return CheckResult(
            "Model residency",
            True,
            "; ".join(details) if details else "No Ollama models are currently resident.",
            warning=bool(missing),
        )
    except Exception as exc:
        return CheckResult(
            "Model residency",
            True,
            f"Unable to query /api/ps: {exc}",
            warning=True,
        )


def run_checks(config: AppConfig, logger: Any) -> list[CheckResult]:
    results: list[CheckResult] = []

    results.append(
        CheckResult(
            "OAuth client",
            config.oauth_client_path.exists(),
            str(config.oauth_client_path),
        )
    )
    results.append(
        CheckResult(
            "OAuth token",
            config.oauth_token_path.exists(),
            str(config.oauth_token_path),
        )
    )

    analysis_model, synthesis_model = config.models_for_profile()
    ollama = OllamaClient(config.ollama_url, analysis_model, logger)
    try:
        ollama.ensure_running()
        configured_models = tuple(dict.fromkeys((analysis_model, synthesis_model)))
        for role, model in dict.fromkeys(
            (("analysis", analysis_model), ("synthesis", synthesis_model))
        ):
            response = ollama._request(  # noqa: SLF001 - health diagnostic
                "POST", "/api/show", {"model": model}, timeout=30
            )
            details = response.get("details", {})
            results.append(
                CheckResult(
                    f"Ollama {role} model",
                    True,
                    f"{model} {details.get('parameter_size', '')} "
                    f"{details.get('quantization_level', '')}".strip(),
                )
            )
        results.append(_model_residency(ollama, configured_models))
    except Exception as exc:
        results.append(CheckResult("Ollama models", False, str(exc)))

    ffmpeg = shutil.which("ffmpeg")
    results.append(
        CheckResult(
            "FFmpeg",
            bool(ffmpeg),
            ffmpeg or "Not found on PATH; HLS-only audio downloads can fail.",
        )
    )
    results.append(_whisper_cuda_check())

    try:
        service = build_youtube_service(config.oauth_token_path)
        response = service.subscriptions().list(part="id", mine=True, maxResults=1).execute()
        total = response.get("pageInfo", {}).get("totalResults", "?")
        results.append(
            CheckResult(
                "YouTube API",
                True,
                f"Authenticated; total subscriptions: {total}",
            )
        )
    except Exception as exc:
        results.append(CheckResult("YouTube API", False, str(exc)))

    try:
        telegram = TelegramClient(get_telegram_token(), config.telegram_chat_id)
        bot = telegram.get_me()
        chat = telegram.get_chat()
        results.append(
            CheckResult(
                "Telegram",
                True,
                f"bot @{bot.get('username', '?')} -> "
                f"chat {chat.get('id', config.telegram_chat_id)}",
            )
        )
    except Exception as exc:
        results.append(CheckResult("Telegram", False, str(exc)))

    return results
