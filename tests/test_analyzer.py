from __future__ import annotations

import io
import json
import logging

import pytest

from youtube_digest.ollama_client import (
    OllamaClient,
    _first_json_object,
    _strip_fences,
    _to_seconds,
    normalize_insight,
)

logger = logging.getLogger("test")


def test_normalize_insight_v2_full():
    raw = {
        "relevant": True,
        "thesis": "  Fiscal dominance keeps long yields high.  ",
        "ideas": [
            {
                "asset": "US 10Y Treasuries",
                "instrument": "TLT",
                "direction": "BEARISH",
                "conviction": "HIGH",
                "timeframe": "medium",
                "action": "Underweight long-duration Treasuries",
                "mechanism": "6% deficit-to-GDP keeps supply high; 10Y near 4.7%",
                "trigger": "10Y sustained above 4.5%",
                "risk": "Recession forces a flight to quality",
                "evidence": [
                    {"timestamp": "10:48", "quote": "Treasury is the dog, Fed the tail"},
                    {"timestamp": "6:46", "quote": "double-digit margin lending growth"},
                ],
            },
            {"asset": "", "action": "dropped"},  # no asset
        ],
        "matrix": {
            "title": "REIT matrix",
            "columns": ["Sub-class", "Mechanics", "Positioning"],
            "rows": [["Agency MREIT", "spread income", "overweight"]],
        },
    }
    out = normalize_insight(raw)
    assert out["relevant"] is True
    assert out["thesis"] == "Fiscal dominance keeps long yields high."
    assert len(out["ideas"]) == 1
    idea = out["ideas"][0]
    assert idea["direction"] == "bearish"
    assert idea["conviction"] == "high"
    assert idea["instrument"] == "TLT"
    assert idea["evidence"][0]["timestamp_seconds"] == 648
    assert idea["evidence"][0]["quote"] == "Treasury is the dog, Fed the tail"
    assert out["matrix"]["columns"][0] == "Sub-class"
    assert out["version"] == "2"


def test_relevant_forced_false_without_ideas():
    out = normalize_insight({"relevant": True, "thesis": "t", "ideas": []})
    assert out["relevant"] is False
    assert out["matrix"] is None


def test_bad_matrix_dropped():
    out = normalize_insight(
        {"relevant": True, "thesis": "t", "ideas": [{"asset": "Gold", "action": "buy"}],
         "matrix": {"columns": ["only one"], "rows": []}}
    )
    assert out["matrix"] is None


def test_to_seconds_variants():
    assert _to_seconds("10:48") == 648
    assert _to_seconds("1:02:03") == 3723
    assert _to_seconds(280) == 280
    assert _to_seconds("280") == 280
    assert _to_seconds("garbage") is None
    assert _to_seconds(True) is None


def test_evidence_requires_timestamp_and_quote():
    out = normalize_insight(
        {"relevant": True, "thesis": "t", "ideas": [
            {"asset": "Gold", "action": "buy", "evidence": [
                {"timestamp": "bad", "quote": "x"},
                {"timestamp": "1:00", "quote": ""},
                {"timestamp": "2:00", "quote": "valid"},
            ]},
        ]}
    )
    assert out["ideas"][0]["evidence"] == [{"timestamp_seconds": 120, "quote": "valid"}]


def test_strip_fences_and_first_object():
    fenced = '```json\n{"relevant": false, "thesis": "x", "ideas": []}\n```'
    assert json.loads(_strip_fences(fenced))["relevant"] is False
    assert _first_json_object('{"a": {"b": 1}} trailing') == '{"a": {"b": 1}}'


class _FakeResponse:
    def __init__(self, lines):
        self._buffer = io.BytesIO(b"".join(lines))

    def readline(self):
        return self._buffer.readline()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_analyze_assembles_stream(monkeypatch):
    payload = {
        "relevant": True,
        "thesis": "macro",
        "ideas": [{"asset": "Oil", "action": "long", "direction": "bullish", "mechanism": "war"}],
    }
    body = json.dumps(payload)
    done = {"done": True, "done_reason": "stop", "eval_count": 5, "eval_duration": 1}
    chunks = [
        json.dumps({"message": {"content": body[:20]}}).encode() + b"\n",
        json.dumps({"message": {"content": body[20:]}}).encode() + b"\n",
        json.dumps(done).encode() + b"\n",
    ]
    monkeypatch.setattr(
        "youtube_digest.ollama_client.urllib.request.urlopen",
        lambda request, timeout: _FakeResponse(chunks),
    )
    client = OllamaClient("http://x", "qwen3.5:9b", logger)
    out = client.analyze({"title": "t", "channel_title": "c"}, "[00:00] transcript text")
    assert out["ideas"][0]["asset"] == "Oil"
    assert out["thesis"] == "macro"


def test_analyze_rejects_empty_transcript():
    client = OllamaClient("http://x", "m", logger)
    with pytest.raises(ValueError):
        client.analyze({"title": "t"}, "   ")
