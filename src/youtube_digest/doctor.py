from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from youtube_digest.config import AppConfig, get_telegram_token
from youtube_digest.ollama_client import OllamaClient
from youtube_digest.telegram import TelegramClient
from youtube_digest.youtube import build_youtube_service


@dataclass(slots=True)
class CheckResult:
    name: str
    ok: bool
    detail: str
    warning: bool = False


def _ollama_checks(config: AppConfig, logger: Any) -> list[CheckResult]:
    ollama = OllamaClient(config.ollama_url, config.ollama_model, logger)
    try:
        ollama.ensure_running()
    except Exception as exc:
        return [CheckResult("Ollama", False, str(exc))]

    results: list[CheckResult] = []
    try:
        show = ollama._request("POST", "/api/show", {"model": config.ollama_model}, timeout=30)
        details = show.get("details", {})
        summary = (
            f"{config.ollama_model} "
            f"{details.get('parameter_size', '')} {details.get('quantization_level', '')}"
        ).strip()
        results.append(CheckResult("Ollama model", True, summary))
    except Exception as exc:
        results.append(
            CheckResult(
                "Ollama model",
                False,
                f"{config.ollama_model} not found. Run `ollama pull {config.ollama_model}`: {exc}",
            )
        )
        return results

    try:
        ps = ollama._request("GET", "/api/ps", timeout=10)
        resident = ps.get("models", [])
        placements: list[str] = []
        found = False
        for entry in resident:
            name = str(entry.get("model") or entry.get("name") or "?")
            if name == config.ollama_model or name.startswith(f"{config.ollama_model}:"):
                found = True
            total = int(entry.get("size") or 0)
            vram = int(entry.get("size_vram") or 0)
            share = vram / total if total else 0.0
            place = "GPU" if share >= 0.99 else (f"{share:.0%} GPU" if share else "CPU")
            placements.append(f"{name}: {place}")
        detail = "; ".join(placements) if placements else "no models resident"
        results.append(CheckResult("Model residency", True, detail, warning=not found))
    except Exception as exc:
        results.append(
            CheckResult("Model residency", True, f"/api/ps unavailable: {exc}", warning=True)
        )
    return results


def run_checks(config: AppConfig, logger: Any) -> list[CheckResult]:
    results = [
        CheckResult(
            "OAuth client", config.oauth_client_path.exists(), str(config.oauth_client_path)
        ),
        CheckResult(
            "OAuth token", config.oauth_token_path.exists(), str(config.oauth_token_path)
        ),
    ]
    results.extend(_ollama_checks(config, logger))

    try:
        service = build_youtube_service(config.oauth_token_path)
        response = service.subscriptions().list(part="id", mine=True, maxResults=1).execute()
        total = response.get("pageInfo", {}).get("totalResults", "?")
        results.append(CheckResult("YouTube API", True, f"Authenticated; subscriptions: {total}"))
    except Exception as exc:
        results.append(CheckResult("YouTube API", False, str(exc)))

    try:
        telegram = TelegramClient(get_telegram_token(), config.telegram_chat_id)
        bot = telegram.get_me()
        chat = telegram.get_chat()
        chat_id = chat.get("id", config.telegram_chat_id)
        results.append(
            CheckResult(
                "Telegram",
                True,
                f"bot @{bot.get('username', '?')} -> chat {chat_id}",
            )
        )
    except Exception as exc:
        results.append(CheckResult("Telegram", False, str(exc)))
    return results
