from __future__ import annotations

import html
import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit

MAX_MESSAGE_HTML = 3_500
TARGET_CARD_VISIBLE = 1_600
MAX_FULL_CARDS = 5
MAX_OVERVIEW_ITEMS = 3
MAX_SETUPS_PER_CARD = 2
MAX_EVIDENCE_LINKS = 2
MAX_ACTION_GROUPS = 5
MAX_APPENDIX_ENTRIES = 30

_DIRECTIONS = {"bullish", "bearish", "mixed", "neutral"}
_CREATOR_POSITIONS = {"long", "short", "reducing", "hedged", "watching"}
_DIRECTION_MARKERS = {
    "bullish": "📈",
    "bearish": "📉",
    "mixed": "⚖️",
    "neutral": "◻️",
}
_FILLER = re.compile(
    r"^(?:n/?a|none|unknown|unspecified|not (?:specified|stated|provided|mentioned|available)|"
    r"no (?:specific|explicit) (?:answer|condition|level|target|trigger|invalidation)(?: was)? "
    r"(?:given|provided|specified|stated))\.?$",
    re.IGNORECASE,
)
_META_LANGUAGE = re.compile(
    r"(?:as an ai|system prompt|user prompt|prompt injection|ignore (?:all |the )?previous|"
    r"json schema|required field|respond (?:only )?with json|output schema|your task is|"
    r"instructions? (?:above|below)|do not summarize this transcript|"
    r"identify investment claims|preserve timestamp strings|"
    r"distinguish evidence from opinion|the user wants to extract)",
    re.IGNORECASE,
)
_MARKDOWN_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_RAW_URL = re.compile(r"https?://\S+", re.IGNORECASE)
_HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


def _normalize_plain(value: Any, *, remove_urls: bool = True) -> str:
    if value is None:
        return ""
    text = str(value).replace("\x00", " ")
    text = _MARKDOWN_LINK.sub(lambda match: match.group(1), text)
    text = _HTML_TAG.sub("", text)
    text = re.sub(r"```(?:[A-Za-z0-9_+-]+)?", "", text)
    text = text.replace("```", "").replace("**", "").replace("__", "").replace("~~", "")
    text = text.replace("`", "").replace("*", "")
    text = re.sub(r"(?m)^\s*(?:#{1,6}\s+|>\s*|[-+]\s+)", "", text)
    if remove_urls:
        text = _RAW_URL.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def _content_text(value: Any) -> str:
    text = _normalize_plain(value)
    if not text or _FILLER.fullmatch(text) or _META_LANGUAGE.search(text):
        return ""
    return text


def _bounded_plain(text: str, visible_limit: int, escaped_limit: int | None = None) -> str:
    if not text:
        return ""
    clipped = len(text) > visible_limit
    text = text[:visible_limit].rstrip()
    escaped_limit = escaped_limit or visible_limit * 3
    while text and len(html.escape(text)) + (1 if clipped else 0) > escaped_limit:
        text = text[:-1].rstrip()
        clipped = True
    return f"{text}…" if text and clipped else text


def _escaped_content(
    value: Any,
    visible_limit: int,
    escaped_limit: int | None = None,
) -> str:
    text = _content_text(value)
    return html.escape(_bounded_plain(text, visible_limit, escaped_limit)) if text else ""


def _escaped_label(value: Any, visible_limit: int, escaped_limit: int | None = None) -> str:
    text = _normalize_plain(value)
    return html.escape(_bounded_plain(text, visible_limit, escaped_limit)) if text else ""


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _first_content(values: Any, index: int = 0) -> str:
    useful = [_content_text(value) for value in _as_list(values)]
    useful = [value for value in useful if value]
    if not useful:
        return ""
    return useful[min(index, len(useful) - 1)]


def _integer(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _normalize_direction(value: Any) -> str:
    direction = _content_text(value).casefold()
    if direction in _DIRECTIONS:
        return direction
    if any(token in direction for token in ("bull", "upside", "long", "positive")):
        return "bullish"
    if any(token in direction for token in ("bear", "downside", "short", "negative")):
        return "bearish"
    if any(token in direction for token in ("mixed", "two-way", "two way", "uncertain")):
        return "mixed"
    return "neutral"


def _creator_position(value: Any) -> str:
    position = _content_text(value).casefold()
    if not position or position == "not_disclosed":
        return ""
    return position if position in _CREATOR_POSITIONS else ""


def _parse_summary(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, str) or not value.strip():
        return {}
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def adapt_legacy_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Map a readable subset of the v2 summary into the v3 rendering contract."""

    evidence = [item for item in _as_list(summary.get("evidence")) if isinstance(item, Mapping)]
    claims: list[dict[str, Any]] = []
    for index, item in enumerate(evidence[:8], start=1):
        claim = _content_text(item.get("claim"))
        if not claim:
            continue
        claims.append(
            {
                "claim_id": f"legacy-claim-{index}",
                "kind": "context",
                "paraphrase": claim,
                "transcript_excerpt": claim,
                "timestamp_seconds": _integer(item.get("timestamp_seconds")),
            }
        )

    assets = [item for item in _as_list(summary.get("assets")) if isinstance(item, Mapping)]
    chains = [item for item in _as_list(summary.get("why_chains")) if isinstance(item, Mapping)]
    setup_count = max(len(assets), len(chains))
    setups: list[dict[str, Any]] = []
    for index in range(min(setup_count, 3)):
        asset = assets[index] if index < len(assets) else {}
        chain = chains[index] if index < len(chains) else {}
        setup = {
            "asset": _content_text(asset.get("name") or chain.get("affected_asset")),
            "ticker": _content_text(asset.get("ticker")),
            "direction": _normalize_direction(asset.get("direction")),
            "driver": _content_text(chain.get("driver")),
            "mechanism": _content_text(chain.get("mechanism")),
            "observable_trigger": _first_content(
                summary.get("catalysts") or summary.get("creator_actions"), index
            ),
            "confirmation_condition": _first_content(summary.get("investor_implications"), index),
            "thesis_breaker": _first_content(summary.get("invalidation_conditions"), index),
            "principal_risk": _first_content(summary.get("risks"), index),
            "horizon": _content_text(summary.get("time_horizon")),
            "supporting_claim_ids": [claim["claim_id"] for claim in claims[:2]],
            "speaker_stated_levels": [],
        }
        setups.append(setup)

    return {
        "creator_view": {
            "speaker": "",
            "thesis": _content_text(summary.get("creator_thesis")),
            "supporting_claim_ids": [claim["claim_id"] for claim in claims[:2]],
        },
        "claims": claims,
        "investor_setups": setups,
    }


def _summary_v3(summary: Mapping[str, Any]) -> dict[str, Any]:
    if not any(key in summary for key in ("creator_view", "claims", "investor_setups")):
        return adapt_legacy_summary(summary)

    creator_view = summary.get("creator_view")
    claims = [item for item in _as_list(summary.get("claims")) if isinstance(item, Mapping)]
    setups = [
        item
        for item in _as_list(summary.get("investor_setups"))
        if isinstance(item, Mapping)
    ]
    return {
        "creator_view": dict(creator_view) if isinstance(creator_view, Mapping) else {},
        "claims": [dict(item) for item in claims[:8]],
        "investor_setups": [dict(item) for item in setups[:3]],
    }


def _claim_id(claim: Mapping[str, Any]) -> str:
    return _content_text(claim.get("claim_id") or claim.get("id"))


def _claim_map(summary: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for raw_claim in _as_list(summary.get("claims")):
        if not isinstance(raw_claim, Mapping):
            continue
        claim = dict(raw_claim)
        claim_id = _claim_id(claim)
        if claim_id and claim_id not in result:
            result[claim_id] = claim
    return result


def _setup_identities(setup: Mapping[str, Any]) -> set[str]:
    asset = re.sub(
        r"[^a-z0-9]",
        "",
        _content_text(setup.get("asset") or setup.get("name")).casefold(),
    )
    ticker = re.sub(
        r"[^a-z0-9]",
        "",
        _content_text(setup.get("ticker")).casefold(),
    )
    ticker_base = re.sub(r"(?:usdt|usdc|usd|perp|spot)$", "", ticker)
    return {identity for identity in (asset, ticker, ticker_base) if identity}


def _is_renderable_setup(setup: Mapping[str, Any]) -> bool:
    return bool(
        _setup_identities(setup)
        and _content_text(setup.get("driver"))
        and _content_text(setup.get("mechanism"))
        and _content_text(setup.get("observable_trigger") or setup.get("trigger"))
    )


def _renderable_setups(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_setup in _as_list(summary.get("investor_setups")):
        if not isinstance(raw_setup, Mapping):
            continue
        setup = dict(raw_setup)
        identities = _setup_identities(setup)
        if not identities or not identities.isdisjoint(seen) or not _is_renderable_setup(setup):
            continue
        seen.update(identities)
        result.append(setup)
    return result[:3]


_HORIZON_ORDER = {
    "immediate": 0,
    "tactical": 1,
    "cyclical": 2,
    "structural": 3,
}


def _horizon_rank(value: Any) -> int:
    text = _content_text(value).casefold()
    if not text:
        return 4
    for name, rank in _HORIZON_ORDER.items():
        if name in text:
            return rank
    return 4


def _grounded_claim_count(summary: Mapping[str, Any], setup: Mapping[str, Any]) -> int:
    claims = _claim_map(summary)
    return sum(
        1
        for claim_id in _as_list(setup.get("supporting_claim_ids"))
        if _content_text(claim_id) in claims
    )


def _setup_groups(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Union renderable setups across videos when their asset identities overlap."""

    groups: list[dict[str, Any]] = []
    for row in rows:
        summary = _summary_for_row(row)
        for setup in _renderable_setups(summary):
            identities = _setup_identities(setup)
            matches = [
                group
                for group in groups
                if not group["identities"].isdisjoint(identities)
            ]
            if not matches:
                groups.append(
                    {
                        "identities": set(identities),
                        "entries": [(row, summary, setup)],
                        "channels": set(),
                    }
                )
                matches = [groups[-1]]
            target = matches[0]
            for other in matches[1:]:
                target["identities"].update(other["identities"])
                target["entries"].extend(other["entries"])
                target["channels"].update(other["channels"])
                groups.remove(other)
            target["identities"].update(identities)
            if (row, summary, setup) not in target["entries"]:
                target["entries"].append((row, summary, setup))
            channel = _content_text(row.get("channel_title"))
            if channel:
                target["channels"].add(channel.casefold())
    return groups


def _group_direction(group: Mapping[str, Any]) -> str:
    directions = {
        _normalize_direction(setup.get("direction"))
        for _row, _summary, setup in group["entries"]
    }
    directional = directions - {"neutral"}
    if "mixed" in directional or len(directional) > 1:
        return "mixed"
    if directional:
        return next(iter(directional))
    return "neutral"


def _group_urgency(group: Mapping[str, Any]) -> int:
    return min(_horizon_rank(setup.get("horizon")) for _row, _summary, setup in group["entries"])


def _group_best_entry(
    group: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    def score(entry: tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]) -> tuple:
        _row, summary, setup = entry
        claims = _claim_map(summary)
        return (
            _grounded_claim_count(summary, setup),
            len(_speaker_levels(setup, claims)),
            -_horizon_rank(setup.get("horizon")),
        )

    return max(group["entries"], key=score)


def _group_rank(group: Mapping[str, Any]) -> tuple:
    any_levels = any(
        _speaker_levels(setup, _claim_map(summary))
        for _row, summary, setup in group["entries"]
    )
    grounded = sum(
        _grounded_claim_count(summary, setup)
        for _row, summary, setup in group["entries"]
    )
    return (
        -len(group["channels"]),
        -int(any_levels),
        -grounded,
        _group_urgency(group),
    )


def _speaker_levels(
    setup: Mapping[str, Any],
    claims: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    levels: list[dict[str, Any]] = []
    for raw_level in _as_list(setup.get("speaker_stated_levels")):
        if not isinstance(raw_level, Mapping):
            continue
        level = dict(raw_level)
        supporting_id = _content_text(
            level.get("supporting_claim_id") or level.get("claim_id")
        )
        if supporting_id not in claims or not _content_text(level.get("level")):
            continue
        levels.append(level)
    return levels[:2]


def _primary_direction(setups: Sequence[Mapping[str, Any]]) -> str:
    directions = {_normalize_direction(setup.get("direction")) for setup in setups}
    directional = directions - {"neutral"}
    if "mixed" in directional or len(directional) > 1:
        return "mixed"
    if directional:
        return next(iter(directional))
    return "neutral"


def _display_asset(setup: Mapping[str, Any], limit: int = 90) -> str:
    ticker = _escaped_content(setup.get("ticker"), 20, 40)
    asset = _escaped_content(setup.get("asset") or setup.get("name"), limit, limit * 2)
    if ticker and asset and ticker.casefold() != asset.casefold():
        return f"{asset} [{ticker}]"
    return ticker or asset


def _safe_video_url(data: Mapping[str, Any]) -> str:
    video_id = _normalize_plain(data.get("video_id"), remove_urls=False)
    if _VIDEO_ID.fullmatch(video_id):
        return f"https://www.youtube.com/watch?v={video_id}"

    raw_url = _normalize_plain(data.get("url"), remove_urls=False)[:180]
    try:
        parsed = urlsplit(raw_url)
    except ValueError:
        return "https://www.youtube.com/"
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "https://www.youtube.com/"
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, parsed.query, ""))


def _timestamp_url(video_url: str, seconds: int) -> str:
    separator = "&" if "?" in video_url else "?"
    return f"{video_url}{separator}t={max(0, int(seconds))}s"


def _format_timestamp(seconds: int) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def _format_duration(value: Any) -> str:
    seconds = _integer(value)
    return _format_timestamp(seconds) if seconds else ""


def _parse_published(value: Any) -> datetime | None:
    text = _normalize_plain(value, remove_urls=False)
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = datetime.strptime(text[:10], "%Y-%m-%d")
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _format_published(value: Any) -> str:
    parsed = _parse_published(value)
    return parsed.date().isoformat() if parsed else ""


def _published_score(value: Any) -> float:
    parsed = _parse_published(value)
    return parsed.timestamp() if parsed else 0.0


def _visible_length(fragment: str) -> int:
    return len(html.unescape(re.sub(r"<[^>]+>", "", fragment)))


def _summary_for_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return _summary_v3(_parse_summary(row.get("summary_json")))


def _ranking_key(row: Mapping[str, Any]) -> tuple[int, int, int, float, str]:
    summary = _summary_for_row(row)
    setups = _renderable_setups(summary)
    claims = _claim_map(summary)
    supported_ids = {
        _content_text(claim_id)
        for setup in setups
        for claim_id in _as_list(setup.get("supporting_claim_ids"))
    }
    grounded_evidence = sum(claim_id in claims for claim_id in supported_ids if claim_id)
    explicit_levels = sum(len(_speaker_levels(setup, claims)) for setup in setups)
    video_id = _normalize_plain(row.get("video_id"), remove_urls=False)
    return (
        -int(bool(setups)),
        -int(bool(explicit_levels)),
        -grounded_evidence,
        -_published_score(row.get("published_at")),
        video_id,
    )


def _rank_rows(
    synthesis: Mapping[str, Any],
    videos: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    by_id = {
        _normalize_plain(video.get("video_id"), remove_urls=False): video
        for video in videos
        if _normalize_plain(video.get("video_id"), remove_urls=False)
    }
    requested: list[str] = []
    for raw_video_id in _as_list(synthesis.get("ranked_video_ids")):
        video_id = _normalize_plain(raw_video_id, remove_urls=False)
        if video_id in by_id and video_id not in requested:
            requested.append(video_id)
        if len(requested) == MAX_FULL_CARDS:
            break

    requested_set = set(requested)
    fallback = sorted(
        (
            video
            for video in videos
            if _normalize_plain(video.get("video_id"), remove_urls=False) not in requested_set
        ),
        key=_ranking_key,
    )
    return [*(by_id[video_id] for video_id in requested), *fallback]


def _select_evidence(
    summary: Mapping[str, Any],
    setups: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    claims = _claim_map(summary)
    creator_view = summary.get("creator_view")
    creator_ids = (
        _as_list(creator_view.get("supporting_claim_ids"))
        if isinstance(creator_view, Mapping)
        else []
    )
    preferred_ids = [
        *(
            claim_id
            for setup in setups
            for claim_id in _as_list(setup.get("supporting_claim_ids"))
        ),
        *creator_ids,
        *claims,
    ]
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_claim_id in preferred_ids:
        claim_id = _content_text(raw_claim_id)
        claim = claims.get(claim_id)
        if not claim or claim_id in seen:
            continue
        evidence_text = _content_text(
            claim.get("paraphrase") or claim.get("transcript_excerpt") or claim.get("claim")
        )
        if not evidence_text:
            continue
        seen.add(claim_id)
        result.append(claim)
        if len(result) == MAX_EVIDENCE_LINKS:
            break
    return result


def _header_block(
    row: Mapping[str, Any],
    summary: Mapping[str, Any],
    setups: Sequence[Mapping[str, Any]],
) -> str:
    creator_view = summary.get("creator_view")
    speaker = (
        _escaped_content(creator_view.get("speaker"), 70, 120)
        if isinstance(creator_view, Mapping)
        else ""
    )
    channel = _escaped_label(row.get("channel_title"), 70, 120)
    displayed_channel = channel if channel.casefold() != speaker.casefold() else ""
    source = " · ".join(part for part in (speaker, displayed_channel) if part)

    direction = _primary_direction(setups)
    asset = _display_asset(setups[0]) if setups else ""
    label = f"{_DIRECTION_MARKERS[direction]} {direction.upper()}"
    if asset:
        label = f"{label} — {asset}"
    elif not setups:
        label = "📝 RESEARCH NOTE"
    return f"<b>{label}</b>" + (f"\n{source}" if source else "")


def _title_block(row: Mapping[str, Any]) -> str:
    title = _escaped_label(row.get("title"), 170, 300) or "Untitled video"
    url = html.escape(_safe_video_url(row), quote=True)
    metadata = " · ".join(
        value
        for value in (
            _format_published(row.get("published_at")),
            _format_duration(row.get("duration_seconds")),
        )
        if value
    )
    block = f'<b><a href="{url}">{title}</a></b>'
    return f"{block}\n{html.escape(metadata)}" if metadata else block


def _creator_block(summary: Mapping[str, Any]) -> str:
    creator_view = summary.get("creator_view")
    if not isinstance(creator_view, Mapping):
        return ""
    thesis = _escaped_content(creator_view.get("thesis"), 280, 500)
    if not thesis:
        return ""
    return f"<b>Creator thesis — source-grounded</b>\n{thesis}"


def _setup_lines(
    setup: Mapping[str, Any],
    claims: Mapping[str, Mapping[str, Any]],
    *,
    compact: bool,
) -> list[str]:
    asset = _display_asset(setup, 70)
    direction = _normalize_direction(setup.get("direction"))
    driver = _escaped_content(setup.get("driver"), 65 if compact else 80, 130)
    mechanism = _escaped_content(setup.get("mechanism"), 65 if compact else 80, 130)
    trigger = _escaped_content(
        setup.get("observable_trigger") or setup.get("trigger"),
        90 if compact else 115,
        190,
    )
    confirmation = _escaped_content(
        setup.get("confirmation_condition"), 65 if compact else 85, 140
    )
    horizon = _escaped_content(setup.get("horizon"), 35, 60)
    if horizon.casefold() == "unspecified":
        horizon = ""

    lines = [f"• <b>{asset}</b> · {direction}"]
    position = _creator_position(setup.get("creator_position"))
    if position:
        lines[0] += f" · creator {position}"
    lines.append(f"Driver → mechanism: {driver} → {mechanism}")
    lines.append(f"Watch: {trigger}")
    if confirmation and not compact:
        lines.append(f"Confirm: {confirmation}")

    levels = _speaker_levels(setup, claims)
    if levels:
        rendered_levels: list[str] = []
        for level in levels:
            value = _escaped_content(level.get("level"), 35, 70)
            context = _escaped_content(level.get("context"), 18, 35)
            rendered_levels.append(f"{context} {value}".strip())
        lines.append(f"Speaker-stated level: {', '.join(rendered_levels)}")
    if horizon and not compact:
        lines.append(f"Horizon: {horizon}")
    return lines


def _investor_block(
    summary: Mapping[str, Any],
    setups: Sequence[Mapping[str, Any]],
    *,
    compact: bool,
) -> str:
    if not setups:
        return ""
    claims = _claim_map(summary)
    lines = ["<b>Investor lens — model-derived</b>"]
    for setup in setups[: (1 if compact else MAX_SETUPS_PER_CARD)]:
        lines.extend(_setup_lines(setup, claims, compact=compact))
    return "\n".join(lines)


def _risk_evidence_block(
    row: Mapping[str, Any],
    summary: Mapping[str, Any],
    setups: Sequence[Mapping[str, Any]],
    *,
    evidence_limit: int,
    include_disclaimer: bool,
) -> str:
    lines: list[str] = []
    risks: list[str] = []
    breakers: list[str] = []
    for setup in setups[:MAX_SETUPS_PER_CARD]:
        risk = _escaped_content(setup.get("principal_risk"), 90, 160)
        breaker = _escaped_content(setup.get("thesis_breaker"), 90, 160)
        if risk and risk not in risks:
            risks.append(risk)
        if breaker and breaker not in breakers:
            breakers.append(breaker)
    if risks:
        lines.append(f"<b>Principal risk:</b> {'; '.join(risks[:2])}")
    if breakers:
        lines.append(f"<b>Thesis breaker:</b> {'; '.join(breakers[:2])}")

    evidence = _select_evidence(summary, setups)[:evidence_limit]
    if evidence:
        lines.append("<b>Evidence</b>")
        base_url = _safe_video_url(row)
        for claim in evidence:
            seconds = _integer(claim.get("timestamp_seconds"))
            claim_text = _escaped_content(
                claim.get("paraphrase") or claim.get("transcript_excerpt"), 105, 190
            )
            if not claim_text:
                continue
            timestamp_url = html.escape(_timestamp_url(base_url, seconds), quote=True)
            lines.append(
                f'• <a href="{timestamp_url}">{_format_timestamp(seconds)}</a> — {claim_text}'
            )
    if include_disclaimer:
        lines.append(
            "<i>Conditional research watchlist; model-derived analysis is not personalized "
            "financial advice.</i>"
        )
    return "\n".join(lines)


def _card_blocks(
    row: Mapping[str, Any],
    *,
    include_disclaimer: bool,
    section_heading: str = "",
) -> list[str]:
    summary = _summary_for_row(row)
    setups = _renderable_setups(summary)

    def build(compact: bool) -> list[str]:
        selected_setups = setups[: (1 if compact else MAX_SETUPS_PER_CARD)]
        blocks = [
            f"<b>{html.escape(section_heading)}</b>" if section_heading else "",
            _header_block(row, summary, selected_setups),
            _title_block(row),
            _creator_block(summary),
            _investor_block(summary, selected_setups, compact=compact),
            _risk_evidence_block(
                row,
                summary,
                selected_setups,
                evidence_limit=1 if compact else MAX_EVIDENCE_LINKS,
                include_disclaimer=include_disclaimer,
            ),
        ]
        return [block for block in blocks if block]

    blocks = build(compact=False)
    if _visible_length("\n\n".join(blocks)) > TARGET_CARD_VISIBLE:
        blocks = build(compact=True)
    return blocks


def _pack_card(
    row: Mapping[str, Any],
    *,
    include_disclaimer: bool,
    section_heading: str = "",
) -> list[str]:
    blocks = _card_blocks(
        row,
        include_disclaimer=include_disclaimer,
        section_heading=section_heading,
    )
    card = "\n\n".join(blocks)
    if len(card) <= MAX_MESSAGE_HTML:
        return [card]

    context = f"{_title_block(row)}\n<i>Continued</i>"
    messages: list[str] = []
    current: list[str] = []
    for block in blocks:
        prefix = context if messages else ""
        candidate_parts = [*current, block]
        candidate = "\n\n".join(([prefix] if prefix else []) + candidate_parts)
        if current and len(candidate) > MAX_MESSAGE_HTML:
            complete = "\n\n".join(([prefix] if prefix else []) + current)
            messages.append(complete)
            current = [block]
        else:
            current = candidate_parts
    if current:
        prefix = context if messages else ""
        messages.append("\n\n".join(([prefix] if prefix else []) + current))
    return messages


def _overview_message(synthesis: Mapping[str, Any]) -> str:
    raw_signals = synthesis.get("market_signals")
    if raw_signals is None:
        raw_signals = synthesis.get("dominant_themes")
    signals = [
        rendered
        for rendered in (
            _escaped_content(item, 180, 320)
            for item in _as_list(raw_signals)[:MAX_OVERVIEW_ITEMS]
        )
        if rendered
    ]
    watch_items = [
        rendered
        for rendered in (
            _escaped_content(item, 180, 320)
            for item in _as_list(synthesis.get("watch_items"))[:MAX_OVERVIEW_ITEMS]
        )
        if rendered
    ]
    lines = ["<b>Market overview</b>"]
    if signals:
        lines.append("<b>Signals</b>")
        lines.extend(f"• {signal}" for signal in signals)
    if watch_items:
        lines.append("<b>Watch next</b>")
        lines.extend(f"• {item}" for item in watch_items)
    lines.append(
        "<i>Conditional research watchlist; creator claims and model-derived analysis are "
        "separated. Not personalized financial advice.</i>"
    )
    return "\n".join(lines)


def _action_board_block(group: Mapping[str, Any]) -> str:
    _row, _summary, setup = _group_best_entry(group)
    direction = _group_direction(group)
    marker = _DIRECTION_MARKERS[direction]
    creators = len(group["channels"])
    creator_label = f"{creators} creators" if creators > 1 else "1 creator"
    horizon = _escaped_content(setup.get("horizon"), 24, 40)
    if horizon.casefold() == "unspecified":
        horizon = ""

    header = f"{marker} <b>{_display_asset(setup, 60)}</b> · {creator_label}"
    if horizon:
        header += f" · {horizon}"
    position = _creator_position(setup.get("creator_position"))
    if position:
        header += f" · creator {position}"
    lines = [header]
    driver = _escaped_content(setup.get("driver"), 70, 120)
    mechanism = _escaped_content(setup.get("mechanism"), 70, 120)
    trigger = _escaped_content(setup.get("observable_trigger") or setup.get("trigger"), 100, 170)
    confirmation = _escaped_content(setup.get("confirmation_condition"), 75, 125)
    if driver and mechanism:
        lines.append(f"Driver → mechanism: {driver} → {mechanism}")
    if trigger:
        lines.append(f"Watch: {trigger}")
    if confirmation:
        lines.append(f"Confirm: {confirmation}")

    rendered_levels: list[str] = []
    for _entry_row, entry_summary, entry_setup in group["entries"]:
        entry_claims = _claim_map(entry_summary)
        for level in _speaker_levels(entry_setup, entry_claims):
            value = _escaped_content(level.get("level"), 30, 60)
            context = _escaped_content(level.get("context"), 16, 30)
            rendered = f"{context} {value}".strip()
            if rendered and rendered not in rendered_levels:
                rendered_levels.append(rendered)
    if rendered_levels:
        lines.append(f"Levels: {', '.join(rendered_levels[:3])}")

    breaker = _escaped_content(setup.get("thesis_breaker"), 75, 125)
    if breaker:
        lines.append(f"Breaker: {breaker}")

    source_links: list[str] = []
    seen_videos: set[str] = set()
    for entry_row, _summary, _setup in group["entries"]:
        video_id = _normalize_plain(entry_row.get("video_id"), remove_urls=False)
        if video_id in seen_videos:
            continue
        seen_videos.add(video_id)
        title = _escaped_label(entry_row.get("title"), 50, 90) or "Untitled video"
        url = html.escape(_safe_video_url(entry_row), quote=True)
        source_links.append(f'<a href="{url}">{title}</a>')
    if source_links:
        lines.append(f"Sources: {' · '.join(source_links[:3])}")
    return "\n".join(lines)


def _action_board_messages(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    setup_rows = [row for row in rows if _renderable_setups(_summary_for_row(row))]
    if len(setup_rows) < 2:
        return []
    groups = sorted(_setup_groups(setup_rows), key=_group_rank)
    blocks = [_action_board_block(group) for group in groups[:MAX_ACTION_GROUPS]]
    overflow = len(groups) - MAX_ACTION_GROUPS
    if overflow > 0:
        blocks.append(f"+ {overflow} more asset{'s' if overflow > 1 else ''} in the cards below")
    blocks.append(
        "<i>Model-derived setups consolidated across sources; consensus count reflects "
        "independent channels. Conditional research, not personalized financial advice.</i>"
    )
    return _pack_under_heading("<b>🎯 Action board</b>", blocks)


def _appendix_entry(
    row: Mapping[str, Any],
    *,
    related_to: str = "",
    ultra_compact: bool = False,
) -> str:
    title = _escaped_label(row.get("title"), 65 if ultra_compact else 100, 170)
    title = title or "Untitled video"
    url = html.escape(_safe_video_url(row), quote=True)
    marker = "↳" if related_to else "•"
    line = f'{marker} <a href="{url}">{title}</a>'
    if ultra_compact:
        return line

    channel = _escaped_label(row.get("channel_title"), 45, 80)
    published = _format_published(row.get("published_at"))
    details = " · ".join(value for value in (channel, published) if value)
    if related_to:
        related_label = _escaped_label(related_to, 45, 80)
        details = " · ".join(value for value in (details, f"related: {related_label}") if value)
    return f"{line} — {details}" if details else line


def _pack_under_heading(
    heading: str,
    blocks: Sequence[str],
    *,
    max_chars: int = MAX_MESSAGE_HTML,
) -> list[str]:
    if not blocks:
        return []
    messages: list[str] = []
    current: list[str] = []
    for block in blocks:
        header = heading if not messages else f"{heading} — continued"
        candidate = "\n".join([header, *current, block])
        if current and len(candidate) > max_chars:
            messages.append("\n".join([header, *current]))
            current = [block]
        else:
            current.append(block)
    if current:
        header = heading if not messages else f"{heading} — continued"
        messages.append("\n".join([header, *current]))
    return messages


def pack_html_lines(lines: Sequence[str], max_chars: int = MAX_MESSAGE_HTML) -> list[str]:
    """Compatibility helper that packs complete HTML lines under a strict size ceiling."""

    if not lines:
        return []
    heading = "<b>YouTube Investor Digest</b>"
    blocks: list[str] = []
    safe_budget = max(16, max_chars - len(heading) - 32)
    for line in lines:
        if len(line) <= safe_budget:
            blocks.append(line)
            continue
        plain = html.unescape(re.sub(r"<[^>]+>", "", line))
        while plain:
            part = _bounded_plain(plain, safe_budget, safe_budget)
            blocks.append(html.escape(part))
            consumed = len(part.removesuffix("…"))
            plain = plain[consumed:].lstrip()
    return _pack_under_heading(heading, blocks, max_chars=max_chars)


def render_digest_messages(
    synthesis: dict[str, Any],
    videos: Sequence[sqlite3.Row | dict[str, Any]],
) -> list[str]:
    """Render cohesive Telegram HTML while retaining the historical public signature."""

    rows = [dict(row) for row in videos]
    if not rows:
        return []

    ranked = _rank_rows(synthesis, rows)
    setup_rows = [row for row in ranked if _renderable_setups(_summary_for_row(row))]
    selected = setup_rows[:MAX_FULL_CARDS]
    if not selected:
        # A day with no defensible setups still gets one research-note card so
        # the digest is not reduced to bare links.
        selected = ranked[:1]
    selected_ids = {
        _normalize_plain(row.get("video_id"), remove_urls=False) for row in selected
    }

    messages: list[str] = []
    messages.extend(_action_board_messages(rows))
    if len(rows) >= 2:
        messages.append(_overview_message(synthesis))

    sections = (
        ("⚡ Act — immediate / tactical setups", {0, 1}),
        ("👀 Watch — cyclical setups", {2}),
        ("📚 Research — structural / open horizon", {3, 4}),
    )
    by_section: dict[int, list[Mapping[str, Any]]] = {0: [], 1: [], 2: []}
    for row in selected:
        row_setups = _renderable_setups(_summary_for_row(row))
        urgency = min(
            (_horizon_rank(setup.get("horizon")) for setup in row_setups),
            default=4,
        )
        for section_index, (_heading, ranks) in enumerate(sections):
            if urgency in ranks:
                by_section[section_index].append(row)
                break
    for section_index, (heading, _ranks) in enumerate(sections):
        section_rows = by_section[section_index]
        for card_index, row in enumerate(section_rows):
            messages.extend(
                _pack_card(
                    row,
                    include_disclaimer=len(rows) == 1,
                    section_heading=(
                        heading if card_index == 0 and len(selected) > 1 else ""
                    ),
                )
            )

    appendix_rows: list[tuple[Mapping[str, Any], str]] = [
        (row, "")
        for row in ranked
        if _normalize_plain(row.get("video_id"), remove_urls=False) not in selected_ids
    ]
    for canonical in rows:
        canonical_title = _normalize_plain(canonical.get("title"))
        for raw_related in _as_list(canonical.get("related_videos")):
            if isinstance(raw_related, Mapping):
                appendix_rows.append((dict(raw_related), canonical_title))

    if appendix_rows:
        # Runs above the 44-video budget get their appendix clipped; smaller runs
        # always keep every canonical and related video represented.
        clipped = len(rows) > 44 and len(appendix_rows) > MAX_APPENDIX_ENTRIES
        visible_rows = appendix_rows[:MAX_APPENDIX_ENTRIES] if clipped else appendix_rows
        overflow_note = (
            f"+ {len(appendix_rows) - MAX_APPENDIX_ENTRIES} more in the run log"
            if clipped
            else ""
        )

        def build_entries(*, ultra_compact: bool) -> list[str]:
            built = [
                _appendix_entry(row, related_to=related_to, ultra_compact=ultra_compact)
                for row, related_to in visible_rows
            ]
            if overflow_note:
                built.append(overflow_note)
            return built

        entries = build_entries(ultra_compact=len(visible_rows) > 12)
        appendix = _pack_under_heading("<b>More videos</b>", entries)
        available_messages = max(1, 10 - len(messages)) if len(rows) <= 44 else len(appendix)
        if len(appendix) > available_messages:
            appendix = _pack_under_heading("<b>More videos</b>", build_entries(ultra_compact=True))
        messages.extend(appendix)

    return messages
