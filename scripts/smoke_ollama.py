"""Credential-free local Ollama smoke test for the analysis call."""

from __future__ import annotations

import json
import logging

from youtube_digest.ollama_client import OllamaClient


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("ollama-smoke")
    client = OllamaClient("http://127.0.0.1:11434", "qwen3.5:9b", logger)
    client.ensure_running()
    video = {
        "video_id": "synthetic-smoke",
        "title": "Synthetic CPI and Treasury Market Update",
        "channel_title": "Fixture Research",
    }
    transcript = "\n".join(
        [
            "[00:00:05] Headline CPI slowed from three point two to two point eight percent.",
            "[00:00:18] The speaker expects lower inflation to reduce expected policy rates.",
            "[00:00:32] Lower expected rates can support long-duration Treasury prices.",
            "[00:00:48] The speaker likes TLT here as a way to express the view.",
            "[00:01:03] A renewed inflation acceleration would invalidate the thesis.",
        ]
    )
    insight = client.analyze(video, transcript)
    assert "relevant" in insight
    assert isinstance(insight["ideas"], list)
    print("Ollama smoke test passed:")
    print(json.dumps(insight, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
