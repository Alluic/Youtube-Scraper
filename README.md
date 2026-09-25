# YouTube Investor Digest

A private, Windows-native pipeline that turns your YouTube subscriptions into a
short list of actionable investment calls in Telegram. It is deliberately simple:

1. find new uploads from your subscriptions;
2. pull English captions (skip videos that have none);
3. send each transcript to one local model and ask for the actionable investor takeaway; and
4. deliver a punchy, source-linked digest to Telegram.

Everything runs locally. This repository contains only source, safe config
examples, and tests — no credentials or runtime data.

## How it works

One model does all the analysis. For each video it returns, as JSON, an
overarching `thesis` and a set of actionable `ideas` — each with a named
instrument (ticker/ETF/futures), direction, conviction, timeframe, a specific
directive, the causal `mechanism` including the concrete figures the speaker
stated, what to watch, the risk, and timestamped `evidence`. When the speaker
compares sub-classes it also returns a positioning `matrix`. Videos with nothing
actionable are dropped.

Telegram delivery is one message per video: a linked title/channel/date header,
the thesis, each idea as a structured block, evidence rendered as clickable
`&t=NNNs` deep links to the exact moment in the video, and the positioning
matrix. Long videos split across continuation messages. Videos are ordered
strongest-conviction first.

## Requirements

- Windows 11
- [Ollama](https://ollama.com/) with your chosen model pulled (default `qwen3.5:9b`)
- NVIDIA GPU recommended (8 GB is enough for a 9B model)
- A YouTube Data API OAuth desktop-client JSON
- A Telegram bot token and destination chat ID
- Python 3.12 via [`uv`](https://docs.astral.sh/uv/), PowerShell, and Git

## Install

```powershell
winget install --id astral-sh.uv -e
uv python install 3.12
uv sync --extra dev
ollama pull qwen3.5:9b
ollama list
```

Confirm your model appears in `ollama list`; the tag must match `ollama_model`
in the config.

## Configure

```powershell
uv run youtube-digest configure
uv run youtube-digest auth
uv run youtube-digest doctor
```

`configure` copies your OAuth client JSON, stores the Telegram token in Windows
Credential Manager, and writes non-secret settings to
`%LOCALAPPDATA%\YoutubeFinanceDigest\config.toml`. `doctor` verifies Ollama (and
that the model is resident), YouTube auth, and Telegram.

## Run

Preview the last 24 hours without sending:

```powershell
uv run youtube-digest backfill --hours 24 --no-send
```

Deliver the digest:

```powershell
uv run youtube-digest run
```

`run` resumes from a durable watermark, so re-running is safe and only processes
new uploads. Use `--since 2026-07-29T12:00:00Z` to override the discovery window.
Add the global `--verbose` flag before the command for debug logging.

## Commands

| Command | Behavior |
|---|---|
| `youtube-digest configure` | Copy OAuth credentials, save settings, store the Telegram token |
| `youtube-digest auth` | Complete Google OAuth in the browser |
| `youtube-digest doctor` | Check Ollama, model residency, YouTube auth, and Telegram |
| `youtube-digest run [--since ... ] [--no-send]` | Discover, analyze, and deliver new videos |
| `youtube-digest backfill --hours N [--no-send]` | Process a fixed historical window |
| `youtube-digest analyze URL\|ID [--send]` | Analyze one video and print its brief (add `--send` to deliver) |
| `youtube-digest schedule install\|status\|remove` | Manage the daily Windows Scheduled Task |

## Daily scheduling

```powershell
uv run youtube-digest schedule install   # runs daily at digest_time (default 07:30)
uv run youtube-digest schedule status
uv run youtube-digest schedule remove
```

## Configuration

Settings live in `config.toml` (see `config.example.toml`). Key fields:

- `ollama_model` — the single model every request uses; must match `ollama list`.
- `lookback_hours` — window used on a fresh database and as the backfill default.
- `discovery_workers` / `caption_workers` — bounded concurrency for scanning and captions.
- `[filters]` — optional `include_/exclude_channels` and `include_/exclude_keywords`
  to force a channel or keyword in or out before analysis.

## Runtime directory

`%LOCALAPPDATA%\YoutubeFinanceDigest`:

```text
config.toml         Non-secret settings
client_secret.json  Google desktop OAuth client
oauth_token.json    Refresh/access token
digest.db           SQLite state: channels, videos, insights, runs
logs/               Rotating logs
transcripts/        Cached captions
tmp/                Temporary downloads
```

A filesystem lock prevents overlapping runs. The database and transcript cache
persist between runs; delivered videos are not reprocessed.

## Development

```powershell
uv run ruff check .
uv run pytest
```

Tests use fakes and temporary databases — they never contact YouTube, Ollama, or
Telegram.

## Financial-use boundary

This software generates research summaries from creator claims. Those claims and
the model's interpretation can be wrong, incomplete, or stale. Output is not
personalized financial advice, and the application never places trades.
