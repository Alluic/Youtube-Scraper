import pytest

from youtube_digest.ollama_client import (
    CLASSIFICATION_SCHEMA,
    PARTIAL_SCHEMA,
    SUMMARY_SCHEMA,
    OllamaClient,
    chunk_transcript,
    classification_decision,
)


def test_classification_thresholds() -> None:
    assert (
        classification_decision({"is_relevant": True, "confidence": 0.70}, 0.70, 0.85) == "include"
    )
    assert (
        classification_decision({"is_relevant": False, "confidence": 0.85}, 0.70, 0.85) == "exclude"
    )
    assert (
        classification_decision({"is_relevant": False, "confidence": 0.50}, 0.70, 0.85)
        == "ambiguous"
    )


def test_transcript_chunking_preserves_timestamp_lines() -> None:
    transcript = "\n".join(f"[00:00:{index:02d}] statement {index}" for index in range(40))

    chunks = chunk_transcript(transcript, max_chars=200, overlap_chars=40)

    assert len(chunks) > 1
    assert chunks[0].startswith("[00:00:00]")
    assert chunks[-1].endswith("statement 39")
    assert all(chunk.strip() for chunk in chunks)


def test_schema_validation_rejects_wrong_types() -> None:
    invalid = {
        "is_relevant": "yes",
        "confidence": 0.8,
        "category": "investing",
        "reason": "test",
        "core_topics": [],
    }

    with pytest.raises(ValueError, match="boolean"):
        OllamaClient._validate_required(invalid, CLASSIFICATION_SCHEMA)


def test_schema_validation_enforces_bounds() -> None:
    invalid = {
        "is_relevant": True,
        "confidence": 0.8,
        "category": "investing",
        "reason": "x" * 301,
        "core_topics": [],
    }

    with pytest.raises(ValueError, match="maximum length"):
        OllamaClient._validate_required(invalid, CLASSIFICATION_SCHEMA)


def test_batch_classification_returns_only_expected_unique_ids() -> None:
    class StubClient(OllamaClient):
        def _chat_json(self, *_args: object, **_kwargs: object) -> dict:
            result = {
                "is_relevant": True,
                "confidence": 0.8,
                "category": "investing",
                "reason": "Markets",
                "core_topics": ["rates"],
            }
            return {
                "results": [
                    {"video_id": "one", **result},
                    {"video_id": "extra", **result},
                    {"video_id": "one", **result},
                ]
            }

    videos = [
        {
            "video_id": "one",
            "title": "Rates",
            "channel_title": "Macro",
            "description": "",
        },
        {
            "video_id": "two",
            "title": "Stocks",
            "channel_title": "Markets",
            "description": "",
        },
    ]

    results = StubClient("", "model", None).classify_batch(videos)

    assert list(results) == ["one"]


def test_summary_artifacts_are_reused_from_cache() -> None:
    class Cache:
        def __init__(self) -> None:
            self.values: dict[str, dict] = {}

        def get_analysis_cache(self, key: str) -> dict | None:
            return self.values.get(key)

        def put_analysis_cache(
            self,
            key: str,
            _artifact_kind: str,
            _scope_id: str,
            value: dict,
        ) -> None:
            self.values[key] = value

    class Logger:
        def info(self, *_args: object) -> None:
            pass

    class StubClient(OllamaClient):
        def __init__(self) -> None:
            super().__init__("", "model", Logger())
            self.calls = 0

        def _chat_json(
            self,
            _system: str,
            _user: str,
            schema: dict,
            **_kwargs: object,
        ) -> dict:
            self.calls += 1
            if schema is PARTIAL_SCHEMA:
                return {
                    "claims": [],
                }
            assert schema is SUMMARY_SCHEMA
            return {
                "creator_view": {
                    "thesis": "The creator presents a source-grounded thesis.",
                    "supporting_claim_ids": ["c1"],
                },
                "claims": [
                    {
                        "claim_id": "c1",
                        "kind": "thesis",
                        "paraphrase": "The creator presents a source-grounded thesis.",
                        "transcript_excerpt": "statement 0",
                        "timestamp_seconds": 0,
                    }
                ],
                "investor_setups": [],
            }

    transcript = "\n".join(
        f"[00:{index // 60:02d}:{index % 60:02d}] statement {index} " + "x" * 100
        for index in range(500)
    )
    video = {
        "video_id": "video",
        "title": "Title",
        "channel_title": "Channel",
        "published_at": "2026-07-30T00:00:00+00:00",
        "description": "",
    }
    cache = Cache()
    client = StubClient()

    first = client.summarize(video, transcript, cache=cache)
    calls_after_first = client.calls
    second = client.summarize(video, transcript, cache=cache)

    assert first == second
    assert calls_after_first >= 2
    assert client.calls == calls_after_first
