from __future__ import annotations

import json

from youtube_digest.digest import (
    MAX_MESSAGE_CHARS,
    render_digest,
    render_empty_notice,
    render_video,
)

IDEA = {
    "asset": "US 10Y Treasuries",
    "instrument": "TLT",
    "direction": "bearish",
    "conviction": "high",
    "timeframe": "medium",
    "action": "Underweight long-duration Treasuries",
    "mechanism": "6% deficit-to-GDP keeps supply high; 10Y near 4.7%",
    "trigger": "10Y sustained above 4.5%",
    "risk": "Recession triggers a flight to quality",
    "evidence": [
        {"timestamp_seconds": 648, "quote": "Treasury is the dog, Fed the tail"},
        {"timestamp_seconds": 406, "quote": "double-digit margin lending growth"},
    ],
}


def _video(
    video_id="BgRvK6Ug-SA",
    ideas=(IDEA,),
    thesis="Fiscal dominance",
    matrix=None,
    title="Whalen on gold",
):
    insight = {"relevant": bool(ideas), "thesis": thesis, "ideas": list(ideas), "matrix": matrix}
    return {
        "video_id": video_id,
        "title": title,
        "channel_title": "The Julia La Roche Show",
        "published_at": "2026-08-02T09:00:00+00:00",
        "insight_json": json.dumps(insight),
    }


def test_per_video_message_has_header_thesis_and_evidence_links():
    messages = render_video(_video())
    assert len(messages) == 1
    body = messages[0]
    assert "Whalen on gold" in body
    assert "The Julia La Roche Show · Aug 02, 2026" in body
    assert "<b>Thesis:</b> Fiscal dominance" in body
    assert "US 10Y Treasuries [TLT]" in body
    assert "BEARISH · high conviction · medium-term" in body
    assert "<b>Do:</b>" in body and "<b>Why:</b>" in body
    # timestamped clickable evidence: 648s -> 10:48
    assert 'watch?v=BgRvK6Ug-SA&amp;t=648s">10:48</a>' in body
    assert "not financial advice" in body.lower()


def test_matrix_renders():
    matrix = {
        "title": "REIT matrix",
        "columns": ["Sub-class", "Mechanics", "Positioning"],
        "rows": [["Agency MREIT", "spread income", "overweight"]],
    }
    body = render_video(_video(matrix=matrix))[0]
    assert "REIT matrix" in body
    assert "<b>Agency MREIT</b>" in body
    assert "Mechanics: spread income" in body


def test_no_ideas_yields_no_message():
    assert render_video(_video(ideas=())) == []


def test_multiple_videos_ranked_by_conviction():
    low = {**IDEA, "conviction": "low"}
    v_low = _video(video_id="lowvidaaaa", ideas=(low,), title="Low conviction")
    v_high = _video(video_id="highvidbbb", ideas=(IDEA,), title="High conviction")
    messages = render_digest([v_low, v_high])
    joined = "\n".join(messages)
    assert joined.index("High conviction") < joined.index("Low conviction")


def test_long_video_splits_with_continuation():
    big = {**IDEA, "mechanism": "y" * 580, "action": "z" * 300}
    ideas = [dict(big, asset=f"Asset {i}") for i in range(12)]
    messages = render_video(_video(ideas=ideas))
    assert len(messages) > 1
    assert all(len(m) <= MAX_MESSAGE_CHARS for m in messages)
    assert "(cont.)" in messages[1]


def test_single_oversized_idea_stays_within_telegram_limit():
    huge = {
        **IDEA,
        "mechanism": "m " * 1500,
        "action": "a " * 400,
        "risk": "r " * 400,
        "evidence": [{"timestamp_seconds": 60 * i, "quote": "q " * 200} for i in range(10)],
    }
    messages = render_video(_video(ideas=(huge,)))
    assert messages
    assert all(len(m) <= MAX_MESSAGE_CHARS for m in messages)


def test_inline_timestamps_become_clickable():
    idea = {
        **IDEA,
        "evidence": [],
        "mechanism": "He calc mortgages at [00:04:45] and cites the deficit at (9:47).",
    }
    body = render_video(_video(ideas=(idea,)))[0]
    # [00:04:45] -> 285s ; (9:47) -> 587s
    assert 'watch?v=BgRvK6Ug-SA&amp;t=285s">00:04:45</a>' in body
    assert 'watch?v=BgRvK6Ug-SA&amp;t=587s">9:47</a>' in body


def test_linkify_ignores_non_timestamps():
    from youtube_digest.digest import _linkify_timestamps

    out = _linkify_timestamps("book value 0.7x and a 6% deficit", "https://x")
    assert "<a" not in out


def test_empty_notice():
    assert "No actionable calls" in render_empty_notice()
