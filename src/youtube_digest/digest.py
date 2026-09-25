"""Render analyzed videos into deep, per-video Telegram briefs."""

from __future__ import annotations

import html
import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

MAX_MESSAGE_CHARS = 3_800

_DIRECTION_MARK = {"bullish": "📈", "bearish": "📉", "neutral": "◻️"}
_CONVICTION_RANK = {"high": 0, "medium": 1, "low": 2, "": 3}
_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

DISCLAIMER = "<i>Model-derived from creator claims. Research only — not financial advice.</i>"


def _text(value: Any, limit: int = 600) -> str:
    if value is None:
        return ""
    cleaned = re.sub(r"\s+", " ", str(value)).strip()
    return html.escape(cleaned[:limit].rstrip())


# Optionally absorbs a single wrapping [ ] or ( ) so a cited "[04:32]" renders as
# one clean link rather than "[<link>]".
_TS_RE = re.compile(r"[\[(]?(?<![\d.])(\d{1,2}):([0-5]\d)(?::([0-5]\d))?(?![\d.])[\])]?")


def _linkify_timestamps(escaped_text: str, url: str) -> str:
    """Turn inline H:MM:SS / MM:SS timestamps into clickable &t= deep links."""

    def repl(match: re.Match[str]) -> str:
        a, b, c = match.group(1), match.group(2), match.group(3)
        if c is not None:
            seconds = int(a) * 3600 + int(b) * 60 + int(c)
            display = f"{a}:{b}:{c}"
        else:
            seconds = int(a) * 60 + int(b)
            display = f"{a}:{b}"
        sep = "&" if "?" in url else "?"
        href = html.escape(f"{url}{sep}t={seconds}s", quote=True)
        return f'<a href="{href}">{display}</a>'

    return _TS_RE.sub(repl, escaped_text)


def _prose(value: Any, url: str, limit: int = 600) -> str:
    return _linkify_timestamps(_text(value, limit), url)


def _insight(video: Mapping[str, Any]) -> dict[str, Any]:
    raw = video.get("insight")
    if raw is None:
        raw = video.get("insight_json")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return {}
    return dict(raw) if isinstance(raw, Mapping) else {}


def _video_url(video: Mapping[str, Any]) -> str:
    video_id = str(video.get("video_id") or "")
    if _VIDEO_ID.match(video_id):
        return f"https://www.youtube.com/watch?v={video_id}"
    url = str(video.get("url") or "")
    return url if url.startswith(("http://", "https://")) else "https://www.youtube.com/"


def _published_date(video: Mapping[str, Any]) -> str:
    raw = str(video.get("published_at") or "")
    if not raw:
        return ""
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return ""
    return parsed.strftime("%b %d, %Y")


def _fmt_ts(seconds: int) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _timestamp_link(url: str, seconds: int) -> str:
    sep = "&" if "?" in url else "?"
    href = html.escape(f"{url}{sep}t={int(seconds)}s", quote=True)
    return f'<a href="{href}">{_fmt_ts(seconds)}</a>'


def _header(video: Mapping[str, Any], url: str, *, cont: bool = False) -> str:
    title = _text(video.get("title"), 160) or "Untitled video"
    link = f'📊 <b><a href="{html.escape(url, quote=True)}">{title}</a></b>'
    if cont:
        return f"{link} <i>(cont.)</i>"
    parts = [_text(video.get("channel_title"), 70), _published_date(video)]
    meta = " · ".join(v for v in parts if v)
    return f"{link}\n{meta}" if meta else link


def _idea_block(idea: Mapping[str, Any], url: str) -> str:
    direction = str(idea.get("direction") or "neutral")
    mark = _DIRECTION_MARK.get(direction, "◻️")
    asset = _text(idea.get("asset"), 80) or "Market"
    instrument = _text(idea.get("instrument"), 60)
    head_asset = f"{asset} [{instrument}]" if instrument else asset

    tags = [direction.upper()]
    if idea.get("conviction"):
        tags.append(f"{_text(idea.get('conviction'), 12)} conviction")
    if idea.get("timeframe"):
        tags.append(f"{_text(idea.get('timeframe'), 12)}-term")

    lines = [f"{mark} <b>{head_asset}</b> — {' · '.join(tags)}"]
    action = _prose(idea.get("action"), url, 800)
    if action:
        lines.append(f"<b>Do:</b> {action}")
    mechanism = _prose(idea.get("mechanism"), url, 1500)
    if mechanism:
        lines.append(f"<b>Why:</b> {mechanism}")
    trigger = _prose(idea.get("trigger"), url, 800)
    if trigger:
        lines.append(f"<b>Watch:</b> {trigger}")
    risk = _prose(idea.get("risk"), url, 800)
    if risk:
        lines.append(f"<b>Risk:</b> {risk}")

    evidence = idea.get("evidence")
    if isinstance(evidence, list) and evidence:
        rendered = []
        for item in evidence[:10]:
            if not isinstance(item, Mapping):
                continue
            seconds = item.get("timestamp_seconds")
            quote = _text(item.get("quote"), 400)
            if seconds is None or not quote:
                continue
            rendered.append(f"• {_timestamp_link(url, int(seconds))} — {quote}")
        if rendered:
            lines.append("<b>Evidence:</b>")
            lines.extend(rendered)
    return "\n".join(lines)


def _matrix_block(matrix: Mapping[str, Any]) -> str:
    columns = matrix.get("columns") or []
    rows = matrix.get("rows") or []
    if len(columns) < 2 or not rows:
        return ""
    lines = []
    title = _text(matrix.get("title"), 80)
    lines.append(f"<b>{title}</b>" if title else "<b>Positioning</b>")
    for row in rows:
        if not isinstance(row, (list, tuple)) or not row:
            continue
        label = _text(row[0], 200)
        lines.append(f"<b>{label}</b>")
        for col_index in range(1, len(columns)):
            cell = _text(row[col_index], 300) if col_index < len(row) else ""
            if cell:
                lines.append(f"  {_text(columns[col_index], 40)}: {cell}")
    return "\n".join(lines)


def _split_oversized(block: str, budget: int) -> list[str]:
    """Split a block that exceeds the budget along line boundaries."""

    if len(block) <= budget:
        return [block]
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for line in block.split("\n"):
        addition = len(line) + (1 if current else 0)
        if current and length + addition > budget:
            chunks.append("\n".join(current))
            current = [line]
            length = len(line)
        else:
            current.append(line)
            length += addition
    if current:
        chunks.append("\n".join(current))
    return chunks


def _pack_video(header: str, cont_header: str, blocks: Sequence[str]) -> list[str]:
    """Pack one video's blocks into Telegram-safe messages, splitting oversized blocks."""

    budget = MAX_MESSAGE_CHARS - len(cont_header) - 8
    messages: list[str] = []
    current = [header]
    length = len(header)
    for block in blocks:
        for piece in _split_oversized(block, budget):
            addition = len(piece) + 2
            if length + addition > MAX_MESSAGE_CHARS and len(current) > 1:
                messages.append("\n\n".join(current))
                current = [cont_header, piece]
                length = len(cont_header) + addition
            else:
                current.append(piece)
                length += addition
    if len(current) > 1:
        messages.append("\n\n".join(current))
    return messages


def render_video(video: Mapping[str, Any]) -> list[str]:
    insight = _insight(video)
    ideas = insight.get("ideas")
    if not isinstance(ideas, list) or not ideas:
        return []
    url = _video_url(video)
    blocks: list[str] = []
    thesis = _prose(insight.get("thesis"), url, 1500)
    if thesis:
        blocks.append(f"<b>Thesis:</b> {thesis}")
    blocks.extend(_idea_block(idea, url) for idea in ideas if isinstance(idea, Mapping))
    matrix = insight.get("matrix")
    matrix_block = _matrix_block(matrix) if isinstance(matrix, Mapping) else ""
    if matrix_block:
        blocks.append(matrix_block)
    blocks.append(DISCLAIMER)
    return _pack_video(_header(video, url), _header(video, url, cont=True), blocks)


def _top_conviction(video: Mapping[str, Any]) -> int:
    ideas = _insight(video).get("ideas") or []
    ranks = [
        _CONVICTION_RANK.get(str(idea.get("conviction") or ""), 3)
        for idea in ideas
        if isinstance(idea, Mapping)
    ]
    return min(ranks, default=3)


def render_digest(videos: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return Telegram-safe messages, one (or more) per video, strongest first."""

    ranked = sorted(
        (dict(v) for v in videos),
        key=lambda v: (_top_conviction(v), -_published_score(v)),
    )
    messages: list[str] = []
    for video in ranked:
        messages.extend(render_video(video))
    return messages


def _published_score(video: Mapping[str, Any]) -> float:
    raw = str(video.get("published_at") or "")
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def render_empty_notice() -> str:
    date_label = datetime.now(UTC).strftime("%b %d, %Y")
    return f"🎯 <b>Investor Digest</b> · {date_label}\nNo actionable calls in today's new videos."
