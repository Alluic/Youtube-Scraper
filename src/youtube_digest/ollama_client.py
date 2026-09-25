"""Minimal Ollama client: one call turns a transcript into a deep investor brief."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from typing import Any

# Prompt/schema version. Bump when the prompt or output shape changes so old
# cached insights are recognizably stale.
ANALYSIS_VERSION = "2"

# Watchdogs, not quality caps: they only fire if the server wedges. Set high so a
# long, legitimate generation is never killed prematurely.
FIRST_CHUNK_TIMEOUT = 600  # seconds to wait for the first streamed token (prefill)
STREAM_IDLE_TIMEOUT = 180  # seconds of silence mid-stream before aborting
TOTAL_TIMEOUT = 7_200  # 2h hard ceiling for one analysis call

# Quality-first defaults. The whole transcript is fed to the model and the
# context window is sized to hold it (up to MAX_NUM_CTX). num_ctx is the only
# limit bounded by hardware: a larger window needs more GPU/CPU memory for the
# KV cache and runs slower, so MAX_NUM_CTX is a memory ceiling, not a quality cap.
NUM_PREDICT = 8_192  # generous output budget; the schema stops it when the brief is done
MAX_NUM_CTX = 131_072  # ceiling on context window (VRAM/RAM bound)
_CHARS_PER_TOKEN = 3.0  # conservative estimate for sizing the context window
_PROMPT_OVERHEAD_TOKENS = 1_000  # instructions + chat framing


def _fit_num_ctx(transcript_chars: int) -> int:
    """Smallest power-of-two context window that holds the whole transcript + output."""

    needed = int(transcript_chars / _CHARS_PER_TOKEN) + _PROMPT_OVERHEAD_TOKENS + NUM_PREDICT
    ctx = 8_192
    while ctx < needed and ctx < MAX_NUM_CTX:
        ctx *= 2
    return min(ctx, MAX_NUM_CTX)


def _max_transcript_chars() -> int:
    """Largest transcript that still fits in the context ceiling alongside the output."""

    available = MAX_NUM_CTX - _PROMPT_OVERHEAD_TOKENS - NUM_PREDICT
    return int(available * _CHARS_PER_TOKEN)

DIRECTIONS = ("bullish", "bearish", "neutral")
TIMEFRAMES = ("short", "medium", "long")
CONVICTIONS = ("low", "medium", "high")

SYSTEM_PROMPT = (
    "You are a sharp buy-side analyst writing a desk note. You read a full "
    "transcript of a finance, macro, markets, crypto, or geopolitics video and "
    "extract only what is actionable for an investor. You are precise and "
    "quantitative: you cite the exact figures the speaker states and the "
    "timestamps where they say them. You name concrete instruments (tickers, "
    "ETFs, futures), not vague asset classes. You never invent numbers or price "
    "targets the speaker did not give. You ignore ads, chit-chat, and filler. "
    "Return JSON only — no prose, no markdown fences."
)

_EVIDENCE_SCHEMA = {
    "type": "object",
    "properties": {
        "timestamp": {"type": "string"},
        "quote": {"type": "string"},
    },
    "required": ["timestamp", "quote"],
}

_IDEA_SCHEMA = {
    "type": "object",
    "properties": {
        "asset": {"type": "string"},
        "instrument": {"type": "string"},
        "direction": {"type": "string", "enum": list(DIRECTIONS)},
        "conviction": {"type": "string", "enum": list(CONVICTIONS)},
        "timeframe": {"type": "string", "enum": list(TIMEFRAMES)},
        "action": {"type": "string"},
        "mechanism": {"type": "string"},
        "trigger": {"type": "string"},
        "risk": {"type": "string"},
        "evidence": {"type": "array", "items": _EVIDENCE_SCHEMA},
    },
    "required": ["asset", "direction", "action", "mechanism"],
}

_MATRIX_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "columns": {"type": "array", "items": {"type": "string"}},
        "rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
    },
}

ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "relevant": {"type": "boolean"},
        "thesis": {"type": "string"},
        "ideas": {"type": "array", "items": _IDEA_SCHEMA},
        "matrix": _MATRIX_SCHEMA,
    },
    "required": ["relevant", "thesis", "ideas"],
}


def _instructions() -> str:
    return (
        "Write a desk note on this video's investor-actionable content.\n"
        "The transcript is timestamped as [HH:MM:SS]. Return JSON with:\n"
        '- "relevant" (boolean): true only if the video contains concrete '
        "market/investment views. False for pure news recaps, tutorials, or "
        "off-topic clips.\n"
        '- "thesis" (string): 1-3 sentences stating the overarching framework or '
        "transmission mechanism the speaker argues (how a driver flows through to "
        "asset prices).\n"
        '- "ideas" (array, one per distinct actionable view): each with\n'
        '    "asset" (the plain underlying only, e.g. "US 10Y Treasuries", "Gold", '
        '"Mortgage REITs" — do NOT put the ticker here),\n'
        '    "instrument" (the CONCRETE vehicle in its own field: ticker, ETF, or '
        'futures — e.g. "TLT", "NLY", "GDX", "Dec-2026 silver futures"; empty only '
        "if the speaker implies none),\n"
        '    "direction" (bullish | bearish | neutral),\n'
        '    "conviction" (low | medium | high),\n'
        '    "timeframe" (short | medium | long),\n'
        '    "action" (a specific directive, e.g. "Underweight long-duration Treasuries"),\n'
        '    "mechanism" (the causal chain, and it MUST include the concrete '
        "figures the speaker states — yields, percentages, prices, ratios, spreads),\n"
        '    "trigger" (the observable condition to watch or the entry signal),\n'
        '    "risk" (what would break the thesis),\n'
        '    "evidence" (REQUIRED: 1-3 items, each {"timestamp": "H:MM:SS" copied '
        'exactly from the transcript, "quote": a short paraphrase of what is said '
        "there}). Always populate this array; do not leave it empty.\n"
        '- "matrix" (REQUIRED whenever the speaker compares three or more '
        "sub-classes, companies, or instruments — e.g. several REITs, insurer "
        'types, or ways to own a metal): give "title", "columns" (first column is '
        'the row label, e.g. ["Sub-class", "Mechanics", "Risk", "Positioning"]), '
        'and "rows" (each row a list of cells aligned to columns). Omit only when '
        "no such comparison is made.\n"
        "Ground every claim in the transcript. Do not invent figures or price "
        "targets. If nothing is actionable, return relevant=false with an empty "
        "ideas array."
    )


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return text.strip()


def _first_json_object(text: str) -> str:
    """Return the outermost JSON object substring, tolerating trailing prose."""

    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return text[start:]


def _clean_str(value: Any, limit: int = 600) -> str:
    if value is None:
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text[:limit].rstrip()


def _enum(value: Any, allowed: tuple[str, ...], default: str) -> str:
    text = _clean_str(value).casefold()
    return text if text in allowed else default


def _to_seconds(value: Any) -> int | None:
    """Parse a timestamp that may be an int, float, or 'HH:MM:SS' / 'MM:SS' string."""

    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return max(0, int(value))
    text = _clean_str(value, 20)
    if not text:
        return None
    if text.isdigit():
        return int(text)
    parts = text.split(":")
    if not all(part.isdigit() for part in parts) or not 2 <= len(parts) <= 3:
        return None
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + int(part)
    return seconds


def _normalize_evidence(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    items: list[dict[str, Any]] = []
    for entry in raw[:10]:
        if not isinstance(entry, dict):
            continue
        seconds = _to_seconds(entry.get("timestamp") or entry.get("timestamp_seconds"))
        quote = _clean_str(entry.get("quote"), 400)
        if seconds is None or not quote:
            continue
        items.append({"timestamp_seconds": seconds, "quote": quote})
    return items


def _normalize_matrix(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    columns = [_clean_str(c, 40) for c in raw.get("columns", []) if _clean_str(c, 40)]
    raw_rows = raw.get("rows")
    if len(columns) < 2 or not isinstance(raw_rows, list):
        return None
    rows: list[list[str]] = []
    for raw_row in raw_rows[:20]:
        if not isinstance(raw_row, list):
            continue
        cells = [_clean_str(cell, 300) for cell in raw_row[: len(columns)]]
        if any(cells):
            rows.append(cells)
    if not rows:
        return None
    return {"title": _clean_str(raw.get("title"), 80), "columns": columns, "rows": rows}


def normalize_insight(parsed: Any) -> dict[str, Any]:
    """Coerce a model response into the stable insight contract used downstream."""

    if not isinstance(parsed, dict):
        raise ValueError("Analysis response is not a JSON object")
    ideas: list[dict[str, Any]] = []
    raw_ideas = parsed.get("ideas") if isinstance(parsed.get("ideas"), list) else []
    for raw in raw_ideas:
        if not isinstance(raw, dict):
            continue
        asset = _clean_str(raw.get("asset"), 120)
        action = _clean_str(raw.get("action"), 800)
        if not asset or not action:
            continue
        ideas.append(
            {
                "asset": asset,
                "instrument": _clean_str(raw.get("instrument"), 100),
                "direction": _enum(raw.get("direction"), DIRECTIONS, "neutral"),
                "conviction": _enum(raw.get("conviction"), CONVICTIONS, ""),
                "timeframe": _enum(raw.get("timeframe"), TIMEFRAMES, ""),
                "action": action,
                "mechanism": _clean_str(raw.get("mechanism"), 1500),
                "trigger": _clean_str(raw.get("trigger"), 800),
                "risk": _clean_str(raw.get("risk"), 800),
                "evidence": _normalize_evidence(raw.get("evidence")),
            }
        )
    relevant = bool(parsed.get("relevant")) and bool(ideas)
    return {
        "relevant": relevant,
        "thesis": _clean_str(parsed.get("thesis"), 1500),
        "ideas": ideas,
        "matrix": _normalize_matrix(parsed.get("matrix")),
        "version": ANALYSIS_VERSION,
    }


class OllamaClient:
    def __init__(self, base_url: str, model: str, logger: Any) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.logger = logger

    # --- transport --------------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: int = 60,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        if payload and payload.get("stream"):
            first = min(FIRST_CHUNK_TIMEOUT, timeout)
            with urllib.request.urlopen(request, timeout=first) as response:
                return self._read_stream(response, time.monotonic() + timeout)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    @staticmethod
    def _tighten_timeout(response: Any, seconds: int) -> None:
        socket = getattr(getattr(response, "fp", None), "raw", None)
        socket = getattr(socket, "_sock", None)
        if socket is None:
            return
        try:
            socket.settimeout(seconds)
        except OSError:
            return

    def _read_stream(self, response: Any, deadline: float) -> dict[str, Any]:
        parts: list[str] = []
        final: dict[str, Any] = {}
        tightened = False
        while True:
            line = response.readline()
            if not tightened:
                self._tighten_timeout(response, STREAM_IDLE_TIMEOUT)
                tightened = True
            if not line:
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Ollama request exceeded its total deadline; aborting")
            chunk = json.loads(line)
            if not isinstance(chunk, dict):
                continue
            if chunk.get("error"):
                raise RuntimeError(f"Ollama error mid-stream: {chunk['error']}")
            piece = chunk.get("message", {}).get("content", "")
            if piece:
                parts.append(piece)
            if chunk.get("done"):
                final = chunk
                break
        final = dict(final)
        final["done"] = True
        final["message"] = {**final.get("message", {}), "content": "".join(parts)}
        return final

    # --- lifecycle --------------------------------------------------------
    def healthy(self) -> bool:
        try:
            response = self._request("GET", "/api/tags", timeout=5)
            return isinstance(response.get("models"), list)
        except Exception:
            return False

    def ensure_running(self, wait_seconds: int = 60) -> None:
        if self.healthy():
            self.logger.info("Connected to the existing Ollama service")
            return
        executable = shutil.which("ollama")
        if not executable:
            raise RuntimeError("Ollama is not installed or not available on PATH.")
        self.logger.info("Ollama is not responding; starting it in the background")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0  # type: ignore[attr-defined]
        subprocess.Popen(
            [executable, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            if self.healthy():
                return
            time.sleep(1)
        raise RuntimeError(f"Ollama did not become ready within {wait_seconds} seconds.")

    def unload(self) -> None:
        try:
            self._request(
                "POST",
                "/api/generate",
                {"model": self.model, "prompt": "", "keep_alive": 0, "stream": False},
                timeout=30,
            )
        except Exception:
            self.logger.warning("Unable to unload Ollama model", exc_info=True)

    # --- analysis ---------------------------------------------------------
    def analyze(self, video: dict[str, Any], transcript: str) -> dict[str, Any]:
        transcript = transcript.strip()
        if not transcript:
            raise ValueError("Transcript is empty")
        ceiling = _max_transcript_chars()
        if len(transcript) > ceiling:
            # Only ever truncated if a transcript cannot physically fit the
            # context ceiling — extremely long (multi-hour) videos.
            self.logger.warning(
                "Transcript is %s chars; truncating to %s to fit the context ceiling",
                len(transcript),
                ceiling,
            )
            transcript = transcript[:ceiling] + "\n[transcript truncated]"
        num_ctx = _fit_num_ctx(len(transcript))

        title = _clean_str(video.get("title"), 200)
        channel = _clean_str(video.get("channel_title"), 120)
        user = (
            f"{_instructions()}\n\n"
            f"VIDEO TITLE: {title}\n"
            f"CHANNEL: {channel}\n\n"
            f"TRANSCRIPT:\n{transcript}"
        )
        self.logger.info(
            "Analyzing %s transcript chars with num_ctx=%s num_predict=%s",
            len(transcript),
            num_ctx,
            NUM_PREDICT,
        )
        response = self._request(
            "POST",
            "/api/chat",
            {
                "model": self.model,
                "stream": True,
                # qwen3.5 is a reasoning model; without this it spends the whole
                # token budget "thinking" and returns empty content. We want the
                # structured JSON directly.
                "think": False,
                "format": ANALYSIS_SCHEMA,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                ],
                "options": {
                    "temperature": 0.2,
                    "num_ctx": num_ctx,
                    "num_predict": NUM_PREDICT,
                },
                "keep_alive": "10m",
            },
            timeout=TOTAL_TIMEOUT,
        )
        self._log_metrics(response)
        message = response.get("message", {})
        content = message.get("content", "")
        if not content.strip():
            detail = "reached the token limit" if response.get("done_reason") == "length" else ""
            raise RuntimeError(f"Ollama returned an empty analysis {detail}".strip())
        try:
            parsed = json.loads(_first_json_object(_strip_fences(content)))
        except json.JSONDecodeError as exc:
            if response.get("done_reason") == "length":
                raise RuntimeError(
                    "Analysis was truncated at the output-token limit; "
                    "reduce transcript size or raise NUM_PREDICT"
                ) from exc
            raise
        return normalize_insight(parsed)

    def _log_metrics(self, response: dict[str, Any]) -> None:
        ns = 1_000_000_000
        eval_count = int(response.get("eval_count") or 0)
        eval_duration = int(response.get("eval_duration") or 0)
        rate = eval_count / (eval_duration / ns) if eval_duration else 0.0
        self.logger.info(
            "Ollama model=%s done=%s total=%.1fs output_tokens=%s output_tps=%.1f",
            self.model,
            response.get("done_reason", "unknown"),
            int(response.get("total_duration") or 0) / ns,
            eval_count,
            rate,
        )
