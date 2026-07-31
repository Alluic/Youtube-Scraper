# Architecture

## Data flow

```text
YouTube OAuth subscriptions
          |
          v
8 isolated playlist workers -- overlap/retry --> SQLite videos
          |
          v
8-item metadata batches -- Qwen or Gemma by profile
     | include/ambiguous
     v
3 caption workers -> rolling-cue normalization -> transcript SHA-256
     | no caption (negative result cached for 6 hours)
     v
temporary audio + Whisper
          |
          v
transcript-level classification for ambiguous videos
          |
          v
cached chunk extraction/reduction -> cached video brief
          |
          v
duplicate grouping/provenance -> ranked cross-video synthesis
          |
          v
decision cards + linked appendix -> cached preview -> durable outbox -> Telegram
```

## Processing invariants

- YouTube video ID is the durable deduplication key.
- A discovery watermark advances only after a successful feed scan.
- The two-hour overlap protects against clock skew and delayed publication
  indexing.
- Discovery uses independent Google API transports in eight bounded workers;
  caption retrieval uses three bounded workers. Worker threads return results
  and the pipeline performs SQLite mutations on the main thread.
- Each caption candidate uses one yt-dlp metadata extraction. Manual English
  captions are preferred over automatic captions.
- Transcript identity is the normalized SHA-256 plus normalization version.
- Delivered rows and transcript files are never renormalized or invalidated.
- A video is delivered only after every outbox message in its digest batch has
  a recorded Telegram message ID.
- A canonical source and all duplicate children enter one digest batch, so all
  represented URLs transition to `delivered` together.
- Audio and subtitle artifacts live only inside app-owned temporary directories
  and are removed on every success and failure path. Stale temporary artifacts
  are purged only after the process lock is held.
- Credentials and runtime data never use repository-relative paths.

## Performance profiles

| Profile | Classification, chunks, video summaries | Cross-video synthesis |
|---|---|---|
| `balanced` (default) | `analysis_model` (`qwen2.5:7b`) | `synthesis_model` (`gemma4:12b`) |
| `fast` | `analysis_model` | `analysis_model` |
| `quality` | `ollama_model` (`gemma4:12b`) | `ollama_model` |

`--profile` overrides routing for one `run` or `backfill`. The legacy
`ollama_model` setting remains the quality model and balanced synthesis
fallback. Metadata requests use a 4,096-token context and batches of at most
eight. Transcript requests use a 16,384-token context. Ollama calls are
sequential because concurrent inference does not improve a single GPU's
throughput.

Responses are JSON-schema constrained with confidence limited to `0.0-1.0`,
bounded strings, and bounded lists. Every call logs its completion reason,
model-load time, input/output token counts, and generation rate. Output-length
termination retries that artifact once with a larger cap; schema failure gets
one constrained repair attempt.

## Transcript normalization and duplicate reuse

Rolling captions often repeat a growing suffix in each cue. Normalization
compares adjacent recent cues, removes suffix/prefix overlap, preserves novel
words, and emits timestamped blocks every 15 seconds or 240 characters.
Legacy caches that still require transcript processing are canonicalized
idempotently and then stored with a normalization version and SHA-256.
Delivered records remain untouched.

A transcript is treated as a duplicate only when all three tests pass:

1. the channel is identical;
2. publication times differ by no more than six hours; and
3. at least 90% of the shorter normalized transcript is contained in the
   longer transcript.

The longest candidate becomes canonical and is summarized once. SQLite retains
the duplicate relationship and matching evidence, while digest rendering
preserves every related title and URL. A duplicate is promoted if its canonical
source reaches a terminal transcript-classification or summarization failure.

## Video states

| State | Meaning |
|---|---|
| `discovered` | Metadata is persisted but not classified |
| `classified` | Included or ambiguous; transcript is required |
| `transcript_ready` | Normalized timestamped transcript is available |
| `summarized` | Structured investor brief exists |
| `queued` | Digest messages are persisted in the outbox |
| `delivered` | Entire outbox batch was accepted by Telegram |
| `filtered_out` | High-confidence non-finance content |
| `failed` | A stage reached its terminal retry threshold |

Failures before the terminal threshold retain the last successful lifecycle
state. The failed stage, resume checkpoint, terminal flag, and independent
per-stage attempt counter are stored separately.

## Model and GPU sequencing

The pipeline:

1. batches metadata classifications;
2. obtains all available captions;
3. unloads the analysis model once if any Whisper work is required;
4. transcribes all missing-caption videos with one Whisper model instance; and
5. reloads the analysis model implicitly, then unloads it only if a different
   synthesis model is routed.

This avoids holding Ollama and Whisper models in VRAM simultaneously. `doctor`
checks configured Ollama models, queries `/api/ps` to report GPU, hybrid, CPU,
or nonresident placement, checks FFmpeg, and validates both Whisper CUDA DLLs
and the CTranslate2 runtime. Missing CUDA dependencies produce a warning and the
run announces CPU `int8` mode before transcription begins.

## Durable schema, caching, and restart

- Schema changes are additive, idempotent SQLite migrations tracked by
  `PRAGMA user_version`. The database, transcript files, delivered rows, and
  delivery history are preserved.
- Legacy failed rows are assigned the latest recoverable stage by inspecting
  retained classification, transcript, and summary artifacts.
- Startup marks stale `running` runs as `interrupted` and resumes nonterminal
  video failures from their stored checkpoints.
- Validated chunks and reductions are cached immediately. Video summaries,
  cross-video synthesis, and rendered preview messages are also cached.
- Analysis cache identity includes transcript hash, chunk index, model,
  prompt/schema version, and chunker version. Changes invalidate by key without
  destructive cache deletion.
- Each persisted video summary records its artifact version. Startup requeues
  only stale undelivered canonical summaries; delivered rows and sent outbox
  payloads remain historical records.
- Negative caption results expire after six hours.
- A completed discovery scan is reusable only for an interrupted run less than
  15 minutes old with an identical `since` boundary. `--refresh` bypasses this
  optimization.

## Delivery semantics

The SQLite outbox provides restart-safe, ordered, at-least-once delivery.
Telegram has no request idempotency key, so an operating-system crash in the
small interval between remote acceptance and local commit may duplicate one
message. Every successful response's Telegram message ID is retained.

The renderer keeps cards atomic below a conservative HTML size limit. Multi-video
runs send one short overview, five ranked full cards, and compact linked appendix
messages so every represented upload remains discoverable without flooding the
chat with full repeated schemas.
