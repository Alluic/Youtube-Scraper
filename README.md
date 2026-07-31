# YouTube Investor Digest

A private, Windows-native research pipeline that:

1. reads new uploads from your YouTube subscriptions;
2. selects finance, macroeconomics, investing, markets, and trading videos;
3. obtains captions or transcribes audio locally;
4. analyzes transcripts with a selectable local Ollama performance profile; and
5. sends a source-grounded investor digest to Telegram.

Runtime data and credentials remain on the PC. This public repository contains
only source code, safe configuration examples, documentation, and tests.

## System requirements

- Windows 11
- [Ollama](https://ollama.com/) with `qwen2.5:7b` and `gemma4:12b` for the
  default balanced profile
- [FFmpeg](https://ffmpeg.org/) on `PATH` for yt-dlp audio fallbacks
- NVIDIA GPU recommended; the configured fallback is an RTX 4060-class 8 GB GPU
- Existing YouTube Data API OAuth desktop-client JSON
- Existing Telegram bot token and destination chat ID
- PowerShell and Git

The project uses Python 3.12 through `uv`. Faster Whisper normally decodes
downloaded media through PyAV, but FFmpeg is required for some HLS-only yt-dlp
paths and is checked by `doctor`.

## Install

From PowerShell:

```powershell
winget install --id astral-sh.uv -e
uv python install 3.12
uv sync --extra dev
ollama list
```

Confirm that both `qwen2.5:7b` and `gemma4:12b` appear in `ollama list`.

## Configure credentials

Run:

```powershell
uv run youtube-digest configure
```

The command:

- copies the selected OAuth client JSON to
  `%LOCALAPPDATA%\YoutubeFinanceDigest\client_secret.json`;
- stores the Telegram bot token in Windows Credential Manager;
- writes non-secret settings to
  `%LOCALAPPDATA%\YoutubeFinanceDigest\config.toml`; and
- never writes credentials into the repository.

Authorize YouTube and validate every dependency:

```powershell
uv run youtube-digest auth
uv run youtube-digest doctor
```

The Google Cloud project must have YouTube Data API v3 enabled. The OAuth
client must be a desktop application and the authorizing account must have
access to the intended YouTube subscriptions.

## Safe first run

Generate the previous 24 hours without sending Telegram messages:

```powershell
uv run youtube-digest backfill --hours 24 --no-send
```

The command prints Telegram-formatted HTML to the terminal. After reviewing it:

```powershell
uv run youtube-digest run
```

Every run prints live progress for the seven pipeline stages, periodic channel-scan
counters, and per-video classification, transcript, summarization, and delivery
results. Detailed logs are retained at
`%LOCALAPPDATA%\YoutubeFinanceDigest\logs\youtube-digest.log`. To include lower-level
diagnostic messages, place the global `--verbose` option before the command:

```powershell
uv run youtube-digest --verbose backfill --hours 2 --no-send
```

An immediate rerun is safe. YouTube video IDs, processing states, and Telegram
outbox records are durable in SQLite. Validated transcript chunks, reductions,
video summaries, cross-video synthesis, and rendered preview messages are also
cached, so an interrupted run does not repeat completed model work.

## Performance profiles

`balanced` is the default. Override it per run or backfill without changing the
configuration:

```powershell
uv run youtube-digest run --profile fast
uv run youtube-digest backfill --hours 24 --profile quality --no-send
```

| Profile | Classification, transcript analysis, video summaries | Cross-video synthesis |
|---|---|---|
| `balanced` | `qwen2.5:7b` | `gemma4:12b` |
| `fast` | `qwen2.5:7b` | `qwen2.5:7b` |
| `quality` | `gemma4:12b` | `gemma4:12b` |

The model names are configurable. `ollama_model` remains the backward-compatible
quality model and balanced synthesis fallback. Ollama requests remain sequential
to maximize throughput on a single GPU. Metadata classifications are batched in
groups of eight; only missing or invalid results fall back to individual calls.

## Daily scheduling

Install the 7:30 AM local-time Windows task:

```powershell
uv run youtube-digest schedule install
uv run youtube-digest schedule status
```

Remove it with:

```powershell
uv run youtube-digest schedule remove
```

The task starts missed runs when the user next signs in, retries failures three
times at 15-minute intervals, ignores overlapping starts, and has a six-hour
execution limit. It uses Windows local time, so daylight-saving changes are
automatic. Because credentials reside in the user's Windows profile, the task
uses an interactive-user principal.

## Commands

| Command | Behavior |
|---|---|
| `youtube-digest configure` | Copy OAuth credentials, save settings, and store the Telegram token |
| `youtube-digest auth` | Complete Google OAuth in the browser |
| `youtube-digest doctor` | Check configured Ollama models and CPU/GPU residency, FFmpeg, Whisper CUDA dependencies, YouTube authentication, and Telegram |
| `youtube-digest run` | Resume from the durable watermark and deliver summaries |
| `youtube-digest run --since 2026-07-29T12:00:00Z` | Override the discovery window |
| `youtube-digest run --no-send` | Process and print without sending |
| `youtube-digest run --profile balanced\|fast\|quality` | Override model routing for this run |
| `youtube-digest run --refresh` | Force a new discovery scan instead of reusing an eligible interrupted scan |
| `youtube-digest backfill --hours 24` | Process a fixed historical window |
| `youtube-digest backfill --profile fast --refresh` | Apply the same profile and discovery controls to a backfill |
| `youtube-digest reanalyze VIDEO_ID` | Rebuild, persist, and print one stored brief without sending it |
| `youtube-digest reanalyze VIDEO_ID --send` | Explicitly queue and send the rebuilt card after a successful preview build |
| `youtube-digest schedule install\|status\|remove` | Manage Task Scheduler |

## Selection and output

Every new subscription video receives a local metadata classification:

- relevant with confidence at least `0.70`: include;
- irrelevant with confidence at least `0.85`: exclude;
- otherwise: retrieve the transcript and classify again.

Channel and keyword overrides are available in the private `config.toml`.
Transcript-level uncertainty is included conservatively to reduce false
negatives.

Caption retrieval uses three bounded workers by default while SQLite mutations
remain on the main thread. Each caption check uses one yt-dlp metadata
extraction, with manual English captions preferred over automatic captions. A
missing-caption result is cached for six hours before another caption request is
attempted.
Discovery scans use eight workers with isolated YouTube API transports and
bounded retry/backoff. Video details are fetched only for new videos or rows
missing duration.

Rolling caption cues are normalized by merging adjacent suffix/prefix overlap
and retaining only novel words. Output is regrouped into timestamped blocks at
15-second or 240-character boundaries. Legacy transcript caches that still
require processing are normalized idempotently and recorded with a
normalization version and SHA-256; delivered records are not rewritten.

Near-duplicate uploads are grouped only when they come from the same channel,
were published within six hours, and at least 90% of the shorter normalized
transcript is contained in the longer transcript. The longest source is
summarized once, while the digest preserves every related URL and SQLite records
the duplicate provenance. If the canonical source reaches a terminal analysis
failure, an eligible duplicate is promoted.

Each investor-decision card separates a source-grounded creator thesis from an
explicitly labeled model-derived investor lens. The lens consolidates the
driver, transmission mechanism, affected asset, observable trigger, confirmation
condition, principal risk, and thesis breaker instead of repeating the same
thesis under multiple headings. Speaker-stated price levels appear only when a
timestamped transcript claim supports them.

For multi-video runs, Telegram first receives an action board: model-derived
setups consolidated across videos by asset, with the independent-channel
consensus count, the strongest driver/trigger/confirmation/breaker, and source
links. A compact market overview follows, then full cards for the five
highest-actionability videos grouped into Act (immediate/tactical), Watch
(cyclical), and Research (structural/open horizon) sections. Videos without a
defensible setup become one-line appendix entries instead of full cards; every
remaining canonical or related upload keeps a linked appendix entry, and
oversized appendices are clipped with a run-log note. A single-video run skips
cross-video synthesis and the action board. Cards target roughly 1,600 visible
characters and are packed as atomic HTML blocks below 3,500 characters; a
continuation always repeats its video context.

## Persistence and privacy

The runtime directory is `%LOCALAPPDATA%\YoutubeFinanceDigest`:

```text
config.toml             Non-secret settings
client_secret.json      Google desktop OAuth client
oauth_token.json        Refresh/access token
digest.db               SQLite state, runs, summaries, outbox
logs/                   Rotating operational logs
transcripts/            Versioned, hashed normalized transcript cache
tmp/                    Temporary downloads
```

Temporary audio and subtitle work directories are deleted after every attempt.
After the process lock is acquired, stale app-owned temporary artifacts from an
interrupted run are purged. The database and transcript cache are not deleted or
replaced by migrations or ordinary processing. Existing delivered rows are
never invalidated or renormalized.

SQLite schema upgrades are additive, idempotent migrations tracked through
`PRAGMA user_version`. They preserve existing videos, transcripts, delivery
history, and outbox rows while adding transcript identity, duplicate provenance,
stage-specific retry state, analysis caches, and the persisted summary-artifact
version. A new schema automatically requeues only stale undelivered summaries;
delivered rows and sent outbox payloads are never replayed.

Do not copy the runtime directory into the repository. Before every release,
inspect staged files and scan for API keys, bot tokens, OAuth tokens, media, and
databases.

## Failure and recovery behavior

- A filesystem lock prevents simultaneous runs.
- Ollama chat requests stream with a 75-second idle watchdog and a bounded total
  deadline (10 minutes; 15 for summaries/chunks). A stalled or wedged server
  aborts the request and the video's stage instead of blocking the run, and
  closing the stream cancels server-side generation.
- Discovery uses a two-hour overlap, video-ID deduplication, bounded workers,
  and per-request retry/backoff.
- A completed discovery scan from an interrupted run is reused only when it is
  less than 15 minutes old and has the identical `since` boundary. `--refresh`
  always forces a new scan.
- Stale `running` runs are marked `interrupted` at startup.
- Classification, transcription, transcript classification, and summarization
  have independent attempt counters. A failure preserves the last successful
  lifecycle checkpoint, so retry resumes at that stage instead of metadata.
- Every validated transcript chunk and reduction is cached immediately. Cache
  keys include transcript content, model, prompt/schema version, and chunker
  version; a relevant change causes a cache miss without deleting old data.
- Persisted summaries record their prompt/schema artifact version. Startup
  returns stale undelivered summaries to the analysis checkpoint while leaving
  delivered history unchanged.
- Duplicate provenance is durable. Canonical and related video IDs enter the
  same delivery batch, so all represented URLs advance to `delivered` together.
- Telegram messages are written to an outbox before transmission.
- A restart resumes unsent outbox rows before creating a new digest.
- A crash after Telegram accepts a message but before the returned message ID
  is committed can cause one duplicate; the Telegram Bot API provides no
  idempotency key.
- Permanent inaccessible-video failures are retained in SQLite and summarized
  in a Telegram failure alert.

## Troubleshooting

### Ollama is unavailable

Run `ollama list`, then `ollama serve`. The application will try to start
Ollama hidden, but it cannot install Ollama or the model.

### GPU memory errors

The balanced and fast profiles keep Qwen resident for analysis. The analysis
model is explicitly unloaded before Whisper starts and before switching to a
different synthesis model. `doctor` reports each resident Ollama model as GPU,
hybrid CPU/GPU, or CPU and warns when a configured model is not currently
resident. If Whisper CUDA DLLs or the CTranslate2 CUDA runtime cannot load,
`doctor` and the run preflight emit an explicit CPU-mode warning; transcription
then falls back to CPU `int8`, which is slower.

### Captions or audio fail

Update `yt-dlp`:

```powershell
uv lock --upgrade-package yt-dlp
uv sync
```

Age-restricted, members-only, private, deleted, or bot-protected videos may
remain inaccessible and will be reported.

### Google authentication fails

Delete only `%LOCALAPPDATA%\YoutubeFinanceDigest\oauth_token.json`, then run
`youtube-digest auth` again. Do not delete the SQLite database.

### Telegram fails

Run `youtube-digest doctor`. Confirm the bot belongs to the destination chat
and that the chat ID includes its leading minus sign for groups.

## Development

```powershell
uv sync --extra dev
uv run ruff check .
uv run pytest
```

The automated tests use fakes and temporary databases. They do not contact
YouTube, Ollama, Telegram, or load Whisper.

## Financial-use boundary

This software generates research summaries. Creator claims and model-derived
implications can be wrong, incomplete, stale, or misleading. Output is not
personalized financial advice and the application never places trades.
