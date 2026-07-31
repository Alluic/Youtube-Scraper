# Performance Review — YouTube Investor Digest

Date: 2026-07-31
Basis: full source review (`src/youtube_digest/*.py`) plus measured timing from
`%LOCALAPPDATA%\YoutubeFinanceDigest\logs\youtube-digest.log` (runs of 2026-07-30/31).

> **Update (2026-07-31):** the Whisper transcription fallback has been removed
> entirely. Videos without usable English captions are now skipped (logged, kept
> `classified`, and re-checked after the 6-hour negative-caption TTL). Section
> 1.4, the Whisper rows of the action table, and the Whisper/audio enhancement
> ideas are retained below as historical context only and no longer apply.

---

## 1. What the logs actually show

The 09:10 run on 2026-07-31 took **4 h 26 min** (09:10:32 → 13:36:00, ended
`status=partial`, 8 failures). Measured breakdown of that run:

| Stage / task | Calls | Total LLM time | Avg per call |
|---|---|---|---|
| `video_summary` (gemma4:12b) | 40 | 65 min | 98 s |
| `transcript_chunk` | 10 | 11 min | 65 s |
| `digest_synthesis` | 10 | 7 min | 41 s |
| `classification_batch` | 1 | 45 s | 45 s |
| `transcript_classification` | 1 | 22 s | 22 s |
| **One stuck `video_summary` request** | 1 | **~3 h 01 m** | — |

Five root causes, in order of impact:

### 1.1 A single Ollama request hung for 3 hours (worst offender)

`09:15:23 → 12:16:06`: one `video_summary` request for video `yQzAgh12KNM`
blocked the entire pipeline, then failed with `HTTP Error 500`.

`OllamaClient._request()` uses `urllib.request.urlopen(..., timeout=600)`, but
that timeout applies to individual socket reads, not the whole request. When the
Ollama server wedges (here almost certainly VRAM exhaustion — see 1.2), the
client waits indefinitely. The four `live-restart*` logs from the same morning
show the process was killed and restarted four times because it appeared frozen.

**Fix (P0): switch `_chat_json` to `stream: true` and enforce two deadlines in
client code:**

- idle deadline: abort if no streamed chunk arrives for ~60 s;
- total deadline: abort the whole request after ~10 min for summaries
  (measured healthy max is ~145 s, so 10 min is generous).

On abort, retry once; on second abort, record a stage failure and move on. This
converts an unbounded 3-hour stall into a bounded ~20-minute failure. Streaming
also enables live "generating… N tokens" progress lines, which directly
addresses the "it looks frozen" problem.

### 1.2 gemma4:12b does not fit in 8 GB VRAM → 13 tokens/s everywhere

Live `ollama` state:

- `gemma4:12b` weights = **7.56 GB**; every run used `profile: quality`
  (all tasks on the 12B model).
- Every request sets `num_ctx=16384`; the KV cache for a 12B model at 16k
  context adds roughly 1–2 GB.
- Measured output: **~13 tokens/s** (prompt eval ~900 t/s) — the classic
  signature of hybrid CPU/GPU offload. A fully GPU-resident 7B model on the
  same card would produce 40–80 t/s.
- Under memory pressure, offload can degrade into near-zero throughput — the
  likely mechanism behind the 3-hour stall in 1.1.

Additional signal: `nvidia-smi` currently fails with
`Failed to initialize NVML: Unknown Error` — the GPU/driver stack on this
machine is unhealthy and should be re-checked (reboot / driver reinstall)
before tuning anything else.

**Fixes (P0/P1, pick in this order):**

1. Use the `fast` profile (`qwen2.5:7b`, 4.7 GB — fits fully in VRAM) for the
   daily scheduled run; reserve `quality` for occasional backfills. Expected
   3–5× faster summarization with modest quality loss.
2. If keeping the 12B model: set `OLLAMA_KV_CACHE_TYPE=q8_0` (halves KV cache)
   and/or lower per-request `num_ctx` (see 1.5) so the model becomes fully
   GPU-resident.
3. Ensure `OLLAMA_MAX_LOADED_MODELS=1` so the 7B and 12B are never resident
   together on an 8 GB card.

### 1.3 Validation-retry doubling: 29 failed attempts in one run

The dominant failure is `timestamp_seconds exceeds the transcript duration`,
including repeated `…=3900000000000000` values — the model emits timestamps
scaled by 10¹². `_chat_json` then burns a **second full 60–140 s generation**
per video before `_recover_summary_by_pruning_evidence` deterministically fixes
exactly this class of error. Roughly 35–45 minutes of this run was wasted on
doomed retry generations.

**Fixes (P1):**

- Normalize before validating: after `json.loads`, deterministically fix
  timestamps *before* running validators — divide values divisible by
  10¹² (the code already knows this factor), clamp/snap to the nearest
  `[HH:MM:SS]` marker, drop claims whose excerpt cannot be grounded. Most
  "failures" never reach the retry path.
- Tell the model the valid range: the transcript's maximum timestamp is known
  before the call — add `Valid timestamps: 0 through {max_seconds} seconds`
  to the summary prompt. Cheap and measurably reduces out-of-range outputs.
- Run the pruning recovery after attempt 1, not only after both attempts.

### 1.4 Whisper runs on CPU (CUDA DLLs missing)

Every run logs: `Whisper CUDA preflight failed; CPU int8 mode will be used:
Missing CUDA runtime libraries: cublas64_12.dll`.

`medium.en` on CPU int8 is brutally slow for long videos (observed ~18 min for
a couple of transcriptions on 2026-07-30). Any caption-less video triggers
this path, so one podcast can dominate a run.

**Fix (P1):** install the CUDA 12 runtime DLLs into the venv
(`uv pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`) and register them with
`os.add_dll_directory()` before importing `ctranslate2`, or install the CUDA
12 toolkit system-wide. `doctor` already detects the gap, so the fix is
verifiable. Once on GPU, consider `distil-large-v3` for a further 2–6×
transcription speedup.

### 1.5 Other measured inefficiencies

- **Hierarchical synthesis reduction:** 41 summaries exceeded the 44 KB JSON
  threshold → 9 reduction calls + 1 final call ≈ 7 min. Slimming each record
  (keep `creator_view.thesis` + `investor_setups`, drop claim excerpts/claims)
  shrinks payloads ~60–70% and makes the single-call path the common case.
- **Oversized `num_ctx`:** classification uses 4,096 and everything else 16,384
  regardless of input. Most single-chunk summaries need far less. Size
  `num_ctx` from the actual prompt (`max(4_096, next_power_of_2(tokens + output + 512))`)
  to cut KV-cache pressure and prompt-eval time.
- **Duplicate detection runs twice per run** (before and after summarization)
  and each pass re-reads and re-tokenizes **every** cached transcript, then
  computes pairwise n-gram Counters O(n²) — with tokenization repeated 4× per
  pair (`is_transcript_contained` and `transcript_containment_score` each
  re-tokenize both transcripts). This grows every day. Fix: tokenize once per
  transcript keyed by `transcript_hash`, reuse across calls, and skip pairs
  that were both already grouped in the previous pass.
- **Per-write commits:** `Storage.update_video` commits on every call inside
  the classification/caption loops. WAL makes this moderate, but batching the
  loop writes into one transaction removes dozens of fsyncs per run.
- **Double normalization:** `_normalize_cached_transcript` normalizes, then
  `transcript_sha256` normalizes again. Cache by `(path, mtime, size)`.

---

## 2. Prioritized action list

| Priority | Change | Effort | Expected effect |
|---|---|---|---|
| P0 | Streaming requests + idle/total watchdog in `_chat_json` | ~½ day | Worst-case stall: 3 h → ≤ ~20 min; live progress |
| P0 | Daily runs on `fast` profile; `quality` only for backfill | 0 (config) | Summarization 3–5× faster |
| P0 | Restore GPU health: reboot/driver (`nvidia-smi` fails), fix Whisper CUDA DLLs | ~1 h | Caption-less videos: CPU-hours → GPU-minutes |
| P1 | Deterministic timestamp normalization **before** validation + max-timestamp hint in prompt | ~½ day | Removes most of the 29 wasted retry generations/run |
| P1 | `OLLAMA_KV_CACHE_TYPE=q8_0` + adaptive `num_ctx` | ~1 h | 12B becomes GPU-resident; prompt eval faster |
| P1 | Slim synthesis payloads to avoid hierarchical reduction | ~½ day | Stage 7: ~7 min → ~40 s on busy days |
| P2 | Memoized tokenization + single-pass duplicate grouping | ~½ day | Removes a daily-growing O(n²) cost |
| P2 | Batch SQLite commits; cache transcript normalization by mtime | ~2 h | Minor but free |

Projected daily-run wall time: **~4.4 h (observed) → ~20–40 min** typical with
P0+P1 applied, even on the same hardware.

## 3. Enhancement ideas beyond raw speed

- **Per-stage wall-time summary** in the final log line (the per-call metrics
  already exist; aggregate them per stage at `finish_run`). Makes the next
  regression obvious without log archaeology.
- **Overlap caption fetching with classification**: captions are network-bound,
  classification is GPU-bound; running stage 5's worker pool concurrently with
  stage 4 hides nearly all caption latency.
- **Overlap audio download with Whisper**: download video *i+1*'s audio while
  *i* is transcribing (one-ahead prefetch inside the Whisper loop).
- **Preflight VRAM check in `doctor`**: query `/api/ps` after loading the
  configured models and fail loudly if `size_vram < size` (partial offload) —
  turns the silent 13 t/s regime into an explicit warning.
- **Consider `small.en`/`distil` Whisper tiers per video length**: short clips
  don't need `medium.en`.
- **Cap digest volume**: 48 Telegram messages in one run is a lot; the top-5
  card cap exists, but consider a weekday/weekend volume knob.

## 4. What is already good (don't regress these)

- Durable checkpointing (stage-level resume, chunk/summary/synthesis caches
  keyed on content + versions) — the reason the four restarts lost so little
  work.
- Batched metadata classification (8 per call) with per-item fallback.
- Thread-isolated YouTube transports with bounded retry/backoff.
- WAL-mode SQLite with additive `user_version` migrations.
- Outbox-first Telegram delivery (no lost messages on crash).
- Schema-constrained decoding (`format` + JSON schema) with `think: false`.
