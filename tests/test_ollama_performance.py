from __future__ import annotations

import io
import json
import logging
import time
from typing import Any

import pytest

import youtube_digest.ollama_client as ollama_module
from youtube_digest.ollama_client import (
    PARTIAL_SCHEMA,
    SUMMARY_SCHEMA,
    OllamaClient,
    _validate_summary_timestamps,
)

SIMPLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"value": {"type": "string"}},
    "required": ["value"],
}


def _response(content: dict[str, Any], done_reason: str = "stop") -> dict[str, Any]:
    return {
        "done_reason": done_reason,
        "message": {"content": json.dumps(content)},
    }


def _classification(video_id: str, confidence: float = 0.8) -> dict[str, Any]:
    return {
        "video_id": video_id,
        "is_relevant": True,
        "confidence": confidence,
        "category": "investing",
        "reason": "Material market analysis",
        "core_topics": ["rates"],
    }


def _summary() -> dict[str, Any]:
    return {
        "creator_view": {
            "thesis": "Rates affect asset prices.",
            "supporting_claim_ids": ["c1"],
        },
        "claims": [
            _claim(
                "c1",
                "Rates affect asset prices.",
                0,
            )
        ],
        "investor_setups": [],
    }


def _partial() -> dict[str, Any]:
    return {"claims": []}


def _claim(
    claim_id: str,
    transcript_excerpt: str,
    timestamp_seconds: int,
) -> dict[str, Any]:
    return {
        "claim_id": claim_id,
        "kind": "thesis",
        "paraphrase": transcript_excerpt,
        "transcript_excerpt": transcript_excerpt,
        "timestamp_seconds": timestamp_seconds,
    }


def _video(video_id: str = "video") -> dict[str, Any]:
    return {
        "video_id": video_id,
        "title": "Rates and markets",
        "channel_title": "Macro Channel",
        "published_at": "2026-07-30T00:00:00+00:00",
        "description": "A discussion of monetary policy.",
    }


class MemoryCache:
    def __init__(self) -> None:
        self.values: dict[str, dict[str, Any]] = {}

    def get_analysis_cache(self, key: str) -> dict[str, Any] | None:
        return self.values.get(key)

    def put_analysis_cache(
        self,
        key: str,
        _artifact_kind: str,
        _scope_id: str,
        value: dict[str, Any],
    ) -> None:
        self.values[key] = value


def test_output_length_retries_once_with_larger_prediction_cap() -> None:
    client = OllamaClient("", "model", logging.getLogger(__name__))
    payloads: list[dict[str, Any]] = []
    responses = [
        _response({}, done_reason="length"),
        _response({"value": "complete"}),
    ]

    def fake_request(
        _method: str,
        _path: str,
        payload: dict[str, Any] | None = None,
        _timeout: int = 600,
    ) -> dict[str, Any]:
        assert payload is not None
        payloads.append(payload)
        return responses[len(payloads) - 1]

    client._request = fake_request  # type: ignore[method-assign]

    result = client._chat_json(
        "system",
        "task",
        SIMPLE_SCHEMA,
        task="unit",
        context_tokens=4_096,
        output_tokens=600,
    )

    assert result == {"value": "complete"}
    assert len(payloads) == 2
    assert payloads[0]["options"]["num_predict"] == 600
    assert payloads[1]["options"]["num_predict"] == 900


def test_validation_failure_gets_one_constrained_repair_attempt() -> None:
    client = OllamaClient("", "model", logging.getLogger(__name__))
    payloads: list[dict[str, Any]] = []
    responses = [
        _response({"value": 17}),
        _response({"value": "repaired"}),
    ]

    def fake_request(
        _method: str,
        _path: str,
        payload: dict[str, Any] | None = None,
        _timeout: int = 600,
    ) -> dict[str, Any]:
        assert payload is not None
        payloads.append(payload)
        return responses[len(payloads) - 1]

    client._request = fake_request  # type: ignore[method-assign]

    result = client._chat_json(
        "system",
        "original request",
        SIMPLE_SCHEMA,
        task="unit",
        context_tokens=4_096,
        output_tokens=600,
    )

    assert result == {"value": "repaired"}
    assert len(payloads) == 2
    repair_prompt = payloads[1]["messages"][1]["content"]
    assert "Return only valid JSON matching the supplied schema" in repair_prompt
    assert "confidence value must be a JSON number from 0.0 through 1.0" in repair_prompt
    assert "Original task:\noriginal request" in repair_prompt


def test_semantic_validation_gets_one_constrained_repair_attempt() -> None:
    client = OllamaClient("", "model", logging.getLogger(__name__))
    payloads: list[dict[str, Any]] = []
    responses = [
        _response({"value": "invalid"}),
        _response({"value": "valid"}),
    ]

    def fake_request(
        _method: str,
        _path: str,
        payload: dict[str, Any] | None = None,
        _timeout: int = 600,
    ) -> dict[str, Any]:
        assert payload is not None
        payloads.append(payload)
        return responses[len(payloads) - 1]

    def validate(value: dict[str, Any]) -> None:
        if value["value"] != "valid":
            raise ValueError("semantic evidence check failed")

    client._request = fake_request  # type: ignore[method-assign]

    result = client._chat_json(
        "system",
        "original request",
        SIMPLE_SCHEMA,
        task="unit",
        context_tokens=4_096,
        output_tokens=600,
        semantic_validator=validate,
    )

    assert result == {"value": "valid"}
    assert len(payloads) == 2
    assert "semantic evidence check failed" in payloads[1]["messages"][1]["content"]


def test_summary_timestamp_validation_checks_duration_and_claim_conversion() -> None:
    transcript = "[00:00:00] Start.\n[00:10:43] Material claim."

    with pytest.raises(ValueError, match="expected 643"):
        _validate_summary_timestamps(
            {
                "evidence": [
                    {
                        "claim": "[00:10:43] Material claim.",
                        "timestamp_seconds": 1043,
                    }
                ]
            },
            transcript,
        )

    with pytest.raises(ValueError, match="exceeds the transcript duration"):
        _validate_summary_timestamps(
            {
                "evidence": [
                    {
                        "claim": "Material claim without a timestamp prefix.",
                        "timestamp_seconds": 10_000,
                    }
                ]
            },
            transcript,
        )


def _run_summary_chat(client: OllamaClient, transcript: str) -> dict[str, Any]:
    return client._chat_json(
        "system",
        "summarize",
        SUMMARY_SCHEMA,
        task="video_summary",
        context_tokens=16_384,
        output_tokens=2_200,
        semantic_validator=lambda value: _validate_summary_timestamps(value, transcript),
    )


def test_summary_recovery_prunes_out_of_range_claim_after_repair() -> None:
    transcript = "[00:00:00] Opening.\n[00:01:40] Closing."
    valid_claim = _claim("c1", "Closing.", 100)
    invalid_claim = _claim("c2", "This sentence was not spoken.", 10_000)
    summary = _summary()
    summary["claims"] = [valid_claim, invalid_claim]
    client = OllamaClient("", "model", logging.getLogger(__name__))
    requests = 0

    def fake_request(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal requests
        requests += 1
        return _response(summary)

    client._request = fake_request  # type: ignore[method-assign]

    recovered = _run_summary_chat(client, transcript)

    # Early recovery salvages the first attempt, so no repair generation runs.
    assert requests == 1
    assert recovered["claims"] == [valid_claim]


def test_summary_recovery_normalizes_embedded_claim_timestamp() -> None:
    transcript = (
        "[00:00:30] Supported claim.\n"
        "[00:10:43] Material claim whose timestamp must convert to 643 seconds."
    )
    valid_claim = _claim("c1", "Supported claim.", 30)
    malformed_claim = _claim(
        "c2",
        "[00:10:43] Material claim whose timestamp must convert to 643 seconds.",
        1043,
    )
    summary = _summary()
    summary["claims"] = [valid_claim, malformed_claim]
    client = OllamaClient("", "model", logging.getLogger(__name__))
    client._request = lambda *_args, **_kwargs: _response(summary)  # type: ignore[method-assign]

    recovered = _run_summary_chat(client, transcript)

    assert recovered["claims"] == [
        valid_claim,
        {
            **malformed_claim,
            "transcript_excerpt": (
                "Material claim whose timestamp must convert to 643 seconds."
            ),
            "timestamp_seconds": 643,
        },
    ]


def test_summary_recovery_rejects_artifact_without_valid_claims() -> None:
    transcript = "[00:00:00] Opening.\n[00:01:40] Closing."
    summary = _summary()
    summary["claims"] = [_claim("c1", "This sentence was not spoken.", 10_000)]
    client = OllamaClient("", "model", logging.getLogger(__name__))
    requests = 0

    def fake_request(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal requests
        requests += 1
        return _response(summary)

    client._request = fake_request  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="did not return valid structured output"):
        _run_summary_chat(client, transcript)

    assert requests == 2


def test_summary_recovery_uses_salvageable_first_attempt_without_repair() -> None:
    transcript = "[00:00:00] Opening.\n[00:01:40] Closing."
    retained = _claim("c1", "Closing.", 100)
    invalid = _claim("c2", "Out-of-range claim.", 10_000)
    first_attempt = _summary()
    first_attempt["claims"] = [retained, invalid]
    client = OllamaClient("", "model", logging.getLogger(__name__))
    requests = 0

    def fake_request(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal requests
        requests += 1
        return _response(first_attempt)

    client._request = fake_request  # type: ignore[method-assign]

    recovered = _run_summary_chat(client, transcript)

    # Early recovery salvages the first attempt, so no repair generation runs.
    assert requests == 1
    assert recovered["claims"] == [retained]


def test_summary_recovery_returns_first_salvageable_attempt_without_repair() -> None:
    transcript = (
        "[00:00:10] First supported claim.\n"
        "[00:00:50] Second supported claim.\n"
        "[00:01:30] Repair-only supported claim."
    )
    first_valid = [
        _claim("c1", "First supported claim.", 10),
        _claim("c2", "Second supported claim.", 50),
    ]
    invalid = _claim("c3", "Out-of-range claim.", 10_000)
    first_attempt = _summary()
    first_attempt["claims"] = [*first_valid, invalid]
    client = OllamaClient("", "model", logging.getLogger(__name__))
    request_index = 0

    def fake_request(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal request_index
        request_index += 1
        return _response(first_attempt)

    client._request = fake_request  # type: ignore[method-assign]

    recovered = _run_summary_chat(client, transcript)

    # Early recovery salvages the first attempt, so no repair generation runs.
    assert request_index == 1
    assert recovered["claims"] == first_valid


def test_summary_recovery_derives_seconds_from_embedded_timestamp() -> None:
    transcript = "[00:00:00] Opening.\n[00:10:43] Material supported claim."
    original = _claim(
        "c1",
        "[00:10:43] Material supported claim.",
        4_190_000_000_000_000,
    )
    summary = _summary()
    summary["claims"] = [original]
    client = OllamaClient("", "model", logging.getLogger(__name__))
    client._request = lambda *_args, **_kwargs: _response(summary)  # type: ignore[method-assign]

    recovered = _run_summary_chat(client, transcript)

    assert recovered["claims"] == [
        {**original, "transcript_excerpt": "Material supported claim.", "timestamp_seconds": 643}
    ]
    assert summary["claims"][0]["timestamp_seconds"] == 4_190_000_000_000_000


def test_summary_recovery_divides_exact_trillion_scale_timestamp() -> None:
    transcript = (
        "[00:00:00] Opening.\n"
        "[00:41:36] Supported claim without an embedded timestamp.\n"
        "[01:02:28] Closing."
    )
    original_timestamp = 2_496_000_000_000_000
    original = _claim(
        "c1",
        "Supported claim without an embedded timestamp.",
        original_timestamp,
    )
    summary = _summary()
    summary["claims"] = [original]
    client = OllamaClient("", "model", logging.getLogger(__name__))
    client._request = lambda *_args, **_kwargs: _response(summary)  # type: ignore[method-assign]

    recovered = _run_summary_chat(client, transcript)

    assert recovered["claims"] == [{**original, "timestamp_seconds": 2_496}]
    assert summary["claims"][0]["timestamp_seconds"] == original_timestamp


def test_summary_recovery_rejects_nondivisible_scaled_timestamp() -> None:
    transcript = "[00:00:00] Opening.\n[01:02:28] Closing."
    summary = _summary()
    summary["claims"] = [_claim("c1", "Closing.", 2_496_000_000_000_001)]
    client = OllamaClient("", "model", logging.getLogger(__name__))
    client._request = lambda *_args, **_kwargs: _response(summary)  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="did not return valid structured output"):
        _run_summary_chat(client, transcript)


def test_summary_recovery_rejects_scaled_quotient_beyond_transcript() -> None:
    transcript = "[00:00:00] Opening.\n[01:02:28] Closing."
    summary = _summary()
    summary["claims"] = [_claim("c1", "Closing.", 4_190_000_000_000_000)]
    client = OllamaClient("", "model", logging.getLogger(__name__))
    client._request = lambda *_args, **_kwargs: _response(summary)  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="did not return valid structured output"):
        _run_summary_chat(client, transcript)


def test_summary_recovery_prefers_embedded_timestamp_over_scale_division() -> None:
    transcript = "[00:00:00] Opening.\n[00:10:43] Material supported claim."
    original = _claim(
        "c1",
        "[00:10:43] Material supported claim.",
        2_496_000_000_000_000,
    )
    summary = _summary()
    summary["claims"] = [original]
    client = OllamaClient("", "model", logging.getLogger(__name__))
    client._request = lambda *_args, **_kwargs: _response(summary)  # type: ignore[method-assign]

    recovered = _run_summary_chat(client, transcript)

    assert recovered["claims"] == [
        {**original, "transcript_excerpt": "Material supported claim.", "timestamp_seconds": 643}
    ]


def test_summary_recovery_rejects_claim_timestamp_beyond_transcript() -> None:
    transcript = "[00:00:00] Opening.\n[00:01:40] Closing."
    summary = _summary()
    summary["claims"] = [
        _claim("c1", "[00:10:43] Claim is beyond the transcript.", 4_190_000_000_000_000)
    ]
    client = OllamaClient("", "model", logging.getLogger(__name__))
    client._request = lambda *_args, **_kwargs: _response(summary)  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="did not return valid structured output"):
        _run_summary_chat(client, transcript)


def test_summary_recovery_rejects_unspoken_claims() -> None:
    transcript = "[00:00:00] Opening.\n[00:01:40] Closing."
    summary = _summary()
    summary["claims"] = [
        _claim("c1", "Numerically valid but unspoken claim.", 50),
        _claim("c2", "[00:10:43] Claim outside the transcript.", 3_990_000_000_000_000),
    ]
    client = OllamaClient("", "model", logging.getLogger(__name__))
    client._request = lambda *_args, **_kwargs: _response(summary)  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="did not return valid structured output"):
        _run_summary_chat(client, transcript)


def test_batch_classification_exposes_missing_items_for_individual_fallback() -> None:
    class PartialBatchClient(OllamaClient):
        def _chat_json(self, *_args: object, **_kwargs: object) -> dict[str, Any]:
            return {"results": [_classification("one")]}

    results = PartialBatchClient("", "model", logging.getLogger(__name__)).classify_batch(
        [_video("one"), _video("two")]
    )

    assert results == {
        "one": {
            "is_relevant": True,
            "confidence": 0.8,
            "category": "investing",
            "reason": "Material market analysis",
            "core_topics": ["rates"],
        }
    }
    assert "two" not in results


def test_batch_classification_salvages_valid_siblings_of_invalid_items() -> None:
    client = OllamaClient("", "model", logging.getLogger(__name__))
    response = _response(
        {
            "results": [
                _classification("one"),
                _classification("two", confidence=80),
            ]
        }
    )

    def fake_request(
        _method: str,
        _path: str,
        _payload: dict[str, Any] | None = None,
        _timeout: int = 600,
    ) -> dict[str, Any]:
        return response

    client._request = fake_request  # type: ignore[method-assign]

    parsed = client.classify_batch([_video("one"), _video("two")])

    assert parsed == {
        "one": {
            "is_relevant": True,
            "confidence": 0.8,
            "category": "investing",
            "reason": "Material market analysis",
            "core_topics": ["rates"],
        }
    }


@pytest.mark.parametrize("interrupt_at", (1, 2, 3))
def test_completed_chunks_are_reused_after_each_interruption_point(
    interrupt_at: int,
) -> None:
    class InterruptingClient(OllamaClient):
        def __init__(self) -> None:
            super().__init__("", "model", logging.getLogger(__name__))
            self.chunk_calls: dict[str, int] = {}
            self.interrupted = False

        def _chat_json(
            self,
            _system: str,
            user: str,
            schema: dict[str, Any],
            *,
            task: str,
            **_kwargs: object,
        ) -> dict[str, Any]:
            if task == "transcript_chunk":
                chunk_label = user.splitlines()[0]
                self.chunk_calls[chunk_label] = self.chunk_calls.get(chunk_label, 0) + 1
                if chunk_label == f"Chunk {interrupt_at}/3" and not self.interrupted:
                    self.interrupted = True
                    raise RuntimeError("simulated interruption")
                assert schema is PARTIAL_SCHEMA
                return _partial()
            assert schema is SUMMARY_SCHEMA
            return _summary()

    transcript = "\n".join(f"[00:00:0{index}] " + ("word " * 6_000) for index in range(3))
    cache = MemoryCache()
    client = InterruptingClient()

    with pytest.raises(RuntimeError, match="simulated interruption"):
        client.summarize(
            _video(),
            transcript,
            cache=cache,
            transcript_hash="stable-transcript",
        )

    assert client.chunk_calls == {f"Chunk {index}/3": 1 for index in range(1, interrupt_at + 1)}

    result = client.summarize(
        _video(),
        transcript,
        cache=cache,
        transcript_hash="stable-transcript",
    )

    assert result == _summary()
    assert client.chunk_calls == {
        f"Chunk {index}/3": 2 if index == interrupt_at else 1 for index in range(1, 4)
    }


def test_cache_invalidates_for_transcript_model_prompt_and_chunker_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class SummaryClient(OllamaClient):
        def _chat_json(
            self,
            _system: str,
            _user: str,
            schema: dict[str, Any],
            *,
            task: str,
            **_kwargs: object,
        ) -> dict[str, Any]:
            assert schema is SUMMARY_SCHEMA
            assert task == "video_summary"
            calls.append(self.model)
            return _summary()

    cache = MemoryCache()
    video = _video()
    transcript = "[00:00:00] Rates may remain high."
    client = SummaryClient("", "model-a", logging.getLogger(__name__))

    client.summarize(video, transcript, cache=cache)
    client.summarize(video, transcript, cache=cache)
    assert calls == ["model-a"]

    client.summarize(video, transcript + " Inflation persists.", cache=cache)
    assert calls == ["model-a", "model-a"]

    other_model = SummaryClient("", "model-b", logging.getLogger(__name__))
    other_model.summarize(video, transcript, cache=cache)
    assert calls == ["model-a", "model-a", "model-b"]

    monkeypatch.setattr(ollama_module, "PROMPT_VERSION", "next-prompt")
    client.summarize(video, transcript, cache=cache)
    assert calls == ["model-a", "model-a", "model-b", "model-a"]

    monkeypatch.setattr(ollama_module, "SCHEMA_VERSION", "next-schema")
    client.summarize(video, transcript, cache=cache)
    assert calls == ["model-a", "model-a", "model-b", "model-a", "model-a"]

    monkeypatch.setattr(ollama_module, "CHUNKER_VERSION", "next-chunker")
    client.summarize(video, transcript, cache=cache)
    assert calls == [
        "model-a",
        "model-a",
        "model-b",
        "model-a",
        "model-a",
        "model-a",
    ]


def _ndjson(chunks: list[dict[str, Any]]) -> io.BytesIO:
    payload = b"".join((json.dumps(chunk) + "\n").encode("utf-8") for chunk in chunks)
    return io.BytesIO(payload)


def test_streaming_chat_assembles_ndjson_into_nonstreaming_shape() -> None:
    chunks = [
        {"message": {"content": "Hel"}, "done": False},
        {"message": {"content": "lo"}, "done": False},
        {
            "message": {"content": ""},
            "done": True,
            "done_reason": "stop",
            "eval_count": 2,
            "total_duration": 5,
        },
    ]
    client = OllamaClient("", "model", logging.getLogger(__name__))

    response = client._read_streaming_chat(_ndjson(chunks), time.monotonic() + 60)

    assert response["done"] is True
    assert response["done_reason"] == "stop"
    assert response["eval_count"] == 2
    assert response["message"]["content"] == "Hello"


def test_streaming_chat_raises_on_midstream_server_error() -> None:
    chunks = [
        {"message": {"content": "Hel"}, "done": False},
        {"error": "model runner crashed"},
    ]
    client = OllamaClient("", "model", logging.getLogger(__name__))

    with pytest.raises(RuntimeError, match="mid-stream"):
        client._read_streaming_chat(_ndjson(chunks), time.monotonic() + 60)


def test_streaming_chat_enforces_total_deadline() -> None:
    chunks = [{"message": {"content": "Hel"}, "done": False}]
    client = OllamaClient("", "model", logging.getLogger(__name__))

    with pytest.raises(TimeoutError, match="total deadline"):
        client._read_streaming_chat(_ndjson(chunks), time.monotonic() - 1)


def test_summary_scaled_timestamp_validates_without_repair_generation() -> None:
    transcript = (
        "[00:00:00] Opening.\n"
        "[00:41:36] Supported claim without an embedded timestamp."
    )
    original = _claim(
        "c1",
        "Supported claim without an embedded timestamp.",
        2_496_000_000_000_000,
    )
    summary = _summary()
    summary["claims"] = [original]
    client = OllamaClient("", "model", logging.getLogger(__name__))
    requests = 0

    def fake_request(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal requests
        requests += 1
        return _response(summary)

    client._request = fake_request  # type: ignore[method-assign]

    recovered = _run_summary_chat(client, transcript)

    # Pre-validation normalization repairs the scale factor deterministically,
    # so the first generation validates without a repair attempt or recovery.
    assert requests == 1
    assert recovered["claims"] == [{**original, "timestamp_seconds": 2_496}]
    assert summary["claims"][0]["timestamp_seconds"] == 2_496_000_000_000_000
