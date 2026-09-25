# Architecture

The pipeline is a single linear pass. One local model does all the analysis.

```text
YouTube OAuth subscriptions
        │  (discovery_workers threads)
        ▼
new uploads since watermark ──► SQLite videos (status: discovered)
        │  config include/exclude filters
        ▼
caption fetch via yt-dlp (caption_workers threads)
        │  English captions only; others → no_captions
        ▼
transcript ──► Ollama analyze() ──► insight JSON
        │            (single call per video)
        ▼
relevant + ideas?  ── no ──► status: skipped
        │ yes
        ▼
render punchy digest ──► Telegram (highest conviction first)
        │
        ▼
status: delivered
```

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | Load/write `config.toml`; single `ollama_model`; Telegram token via keyring |
| `youtube.py` | OAuth, subscription discovery, upload scanning |
| `transcripts.py` | yt-dlp caption retrieval and normalization into timestamped blocks |
| `ollama_client.py` | Streaming Ollama transport + `analyze(video, transcript) -> insight` |
| `digest.py` | Render insights into Telegram-safe HTML, most actionable first |
| `storage.py` | SQLite: `meta`, `channels`, `runs`, `videos` |
| `pipeline.py` | Orchestrates discover → captions → analyze → render → send |
| `telegram.py` | `sendMessage` / `getMe` / `getChat` |
| `doctor.py` | Health checks for Ollama, YouTube, Telegram |
| `scheduler.py`, `lock.py`, `logging_utils.py` | Windows task, run lock, logging |

## Insight contract

`analyze()` returns:

```json
{
  "relevant": true,
  "summary": "one-line takeaway",
  "ideas": [
    {
      "asset": "Gold", "ticker": "XAU", "direction": "bullish",
      "action": "punchy actionable line",
      "rationale": "driver and mechanism",
      "trigger": "what to watch / entry",
      "risk": "what breaks the thesis",
      "timeframe": "short|medium|long",
      "conviction": "low|medium|high"
    }
  ],
  "version": "1"
}
```

`relevant` is forced to `false` when there are no valid ideas, so only genuinely
actionable videos reach the digest.

## Design choices

- **One model, one call per video.** No classification pass, no cross-video
  synthesis, no chunking. The model sees the whole (truncated) transcript and
  returns the investor takeaway directly.
- **Watermark, not full history.** `run` scans from the last completed scan minus
  a two-hour overlap; a fresh database uses `lookback_hours`.
- **Fail soft per video.** A caption miss or analysis error marks that one video
  and never blocks the rest; failures are summarized in a Telegram alert.
