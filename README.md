# jimaku-llm (字幕)

Automatically translates the English subtitles of a Jellyfin/Plex media library into other languages
(`*.fr.srt`, `*.ja.srt`, …) with an LLM, and generates a Japanese `*.ja.ass` with **furigana** above every kanji
— handy for watching anime/films while learning Japanese.

Works with Gemini, Claude, or any OpenAI-compatible API (OpenAI, Ollama, vLLM, LiteLLM, OpenRouter).

![pipeline](https://img.shields.io/badge/pipeline-.en.srt%20→%20LLM%20→%20.fr.srt%20%2F%20.ja.srt%20%2B%20furigana%20.ass-blue)

## How it works

```
library scan ──► video with Japanese audio, missing <lang> subtitles
                    │
                    ▼
         English source: external *.en.srt, else embedded track (ffmpeg)
                    │
                    ▼
         batches of ~60 cues + rolling context (previous lines)
                    │  JSON in / JSON out, ids validated
                    ▼
         LLM (Gemini / Claude / OpenAI-compatible)  ◄── SQLite cache (resume)
                    │
                    ▼
         *.fr.srt, *.ja.srt  ──► MeCab/UniDic (fugashi) ──► *.ja.ass with furigana
```

- **Translation** is done by the LLM, with a per-film or global **glossary** to keep names consistent.
- **Furigana** are *not* LLM-generated: readings come from MeCab + UniDic (deterministic, free, fast),
  with a small override table for context-dependent words (何 なに/なん, 一日, …). Each reading is placed
  with `\pos` above its kanji, okurigana excluded.

## What gets translated

For every video under `LIBRARY_PATHS`:

1. **Audio filter** — skipped unless it has an audio track in `REQUIRE_AUDIO_LANGS` (default `ja`:
   Japanese films, anime, tokusatsu…). Untagged (`und`) audio does not match: fix the tag with
   `mkvpropedit X.mkv --edit track:a1 --set language=jpn`, or set `REQUIRE_AUDIO_LANGS=` to disable the filter.
2. **Existing subtitles win** — a target language is skipped when subtitles already exist, either
   - next to the video, with Bazarr/Radarr naming: `X.fr.srt`, `X.fre.srt`, `X.fra.hi.srt`, `X.ja.ass`… (`*.forced.*` does not count), or
   - embedded in the container as a full text or image track (not forced, not "Signs & Songs").
     A title that explicitly says full (`Complets`, `Full`, `Intégral`) wins over a forced flag, which is often wrong.
3. **Source subtitles** — the first language of `SOURCE_LANGS` (default `en,fr`) that is available:
   an external file (`X.en.srt`, `X.fre.srt`…), otherwise the **embedded** text track, extracted with
   `ffprobe`/`ffmpeg` (SubRip preferred over ASS, plain over SDH). **PGS** (Blu-ray image subtitles)
   are OCR'd: Tesseract locally for most languages, a vision LLM for `OCR_VISION_LANGS` (default `ja`, where
   Tesseract is weak). VobSub (DVD) is not supported yet. Embedded **ASS** tracks are cleaned before translation: signs, songs/karaoke
   and animated effect lines are dropped and layered duplicates merged (a fansub track can hold 100k+ effect
   events for ~1.5k dialogue lines). Files we generated ourselves are **never** used as a source
   (no translation of a translation); if Bazarr later replaces one with a real subtitle, it becomes eligible again.
   The extracted copy stays in the cache dir (`KEEP_EXTRACTED=1` writes `X.en.srt` next to the video instead).
   A target language that already exists as an image track (PGS/VobSub) is not translated either: it is watchable as is.
4. **Furigana** — `X.ja.ass` is built from **real Japanese subtitles** when the video has some (embedded or external),
   and only falls back to our own Japanese translation otherwise.

`ffprobe` results are cached by path/size/mtime, so periodic rescans of a large library do not re-read the files.

## What was skipped, and why

Every video's last outcome is stored in the cache DB, and each scan ends with a one-line summary
(`not translated: skipped/no_source=23, skipped/too_many_cues=1 …`). Details:

```bash
docker compose run --rm subtrans report                        # everything not done (audio filter hidden)
docker compose run --rm subtrans report --reason too_many_cues
docker compose run --rm subtrans report --all --json           # machine-readable
```

| state / reason | meaning |
|---|---|
| `skipped/audio_language` | no audio track in `REQUIRE_AUDIO_LANGS` (or untagged) |
| `skipped/no_source` | no text subtitle in `SOURCE_LANGS` |
| `skipped/image_subs_only` | only image subtitles that could not be OCR'd (VobSub, `OCR=0`, nothing recognised) |
| `skipped/too_many_cues` | source above `MAX_CUES` |
| `skipped/probe_failed` | ffprobe could not read the file |
| `failed/provider_busy` | all models overloaded / out of quota (resumes next scan) |
| `failed/error` | unexpected error, message in `detail` |
| `done/translated`, `done/already_available` | OK |

## Metrics (Prometheus)

In `scan --watch` mode, `/metrics` is served on `METRICS_PORT` (default `9108`, `0` disables it).
The Kubernetes CronJob runs one-shot scans and does not expose metrics.

| metric | type | labels |
|---|---|---|
| `jimaku_llm_requests_total` | counter | `model`, `outcome` = ok / overloaded / quota / bad_output / unavailable |
| `jimaku_llm_request_seconds_total` | counter | `model` |
| `jimaku_llm_tokens_total` | counter | `model`, `kind` = input / output (as reported by the provider) |
| `jimaku_cache_hits_total` | counter | |
| `jimaku_cues_translated_total` | counter | `lang` |
| `jimaku_files_written_total` | counter | `kind` (e.g. `fr.srt`, `ja.ass`) |
| `jimaku_ocr_cues_total` | counter | `lang`, `engine` = tesseract / vision |
| `jimaku_active_tasks` | gauge | |
| `jimaku_videos` | gauge | `state`, `reason` (same as `subtrans report`, persisted) |
| `jimaku_scan_duration_seconds`, `jimaku_scan_last_success_timestamp_seconds` | gauge | |

Counters reset on restart (use `increase()`/`rate()`). Scrape config and alert rules
(stale scan, quota exhausted, high failure ratio, skipped files) are in [`deploy/prometheus/`](deploy/prometheus/).

## Choosing models

Quality matters most where you learn from the output. A sensible split on Gemini:

```yaml
MODELS: gemini-3.5-flash-lite,gemini-3.8-flash      # default (French): cheap and fast
MODELS_JA: gemini-3.8-flash,gemini-3.5-flash-lite   # Japanese: better quality for study
OCR_MODELS: gemini-3.8-flash                        # reading kanji from images
THINKING_LEVEL: auto
```

Reasoning models default to a high/medium thinking level: slow (minutes per batch) and billed as output
tokens. Subtitle translation needs little reasoning, hence `THINKING_LEVEL=auto` (`low`). Check the real cost
with `jimaku_llm_tokens_total`.

## Parallelism

Batches of one video stay sequential (each batch gets the previous translations as context, which keeps
names and register consistent). What runs in parallel: the target languages of a video (`PARALLEL_LANGS`)
and several videos (`WORKERS`). All workers share one rate limiter (`MAX_RPM` / `MIN_INTERVAL_S`), a 429/5xx
puts **every** worker on cooldown, and a `ProviderBusy` stops them all. Example for a paid Gemini key:
`WORKERS=3 MAX_RPM=60`.
## Cost control

Every response's token usage (thinking included) is priced with a built-in table (overridable with `PRICES`)
and stored per UTC day in the cache DB. When `DAILY_BUDGET_USD` is reached, the run stops like a busy
provider and resumes the next day; in-flight requests can overshoot by about one batch.

```bash
docker compose run --rm subtrans usage      # spend per day and model
```

Metrics: `jimaku_llm_cost_usd_total{model}`, `jimaku_budget_spent_today_usd`. These are estimates: the
provider bill (taxes included) is the source of truth.

## Reliability

- **Idempotent**: an existing output is never overwritten (`--force` redoes our own files only). A human-made
  subtitle downloaded by Bazarr always wins, even at our output name (`X.fr.srt`, `X.ja.ass`).
- **Resumable**: every translated batch is cached in SQLite — a 503 halfway through a film only costs the current batch.
- **Resilient**:
  - capacity errors (429, 5xx, timeouts): backoff honouring `Retry-After`, longer waits on 429 (quota windows),
    then the next model in `MODELS`. If every model is overloaded, the run **stops cleanly** instead of hammering
    the API: `file` exits with code `75` (EX_TEMPFAIL) and `scan` stops until the next cycle. Progress is cached,
    rerunning resumes where it stopped;
  - broken output (invalid JSON, missing ids): retry, then split the batch in half;
  - retired model (404): disabled for the rest of the run.
- **Atomic writes** (`.tmp` + rename): the media server never sees a half-written file.
- Ignores sources modified less than `SETTLE_S` ago (Bazarr still writing).
- The API key is sent as a header, never in the URL, so it does not leak into proxy/app logs.

## Quick start (Docker Compose)

```bash
cp .env.example .env && $EDITOR .env      # API_KEY=...
$EDITOR docker-compose.yml                 # set your media volume
docker compose pull
# try a single file first
docker compose run --rm subtrans file "/media/Movies/X (1993)/X.mkv" -v
# then run as a service (rescans every 15 min)
docker compose up -d
```

## Kubernetes

`k8s/cronjob.yaml` runs a scan every 30 minutes (`concurrencyPolicy: Forbid`), media over NFS, API key from a Secret:

```bash
kubectl -n media create secret generic subtrans-api --from-literal=API_KEY=...
kubectl apply -f k8s/cronjob.yaml
```

## Glossary

`glossary.txt` in the film folder (or a global one via `GLOSSARY_FILE`):

```
Burikin Hotel => ブリキンホテル / Hôtel Burikin
Bamboo copter => タケコプター / hélicoptère de bambou
```

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `BACKEND` | `gemini` | `gemini` \| `anthropic` \| `openai` \| `dummy` (offline tests) |
| `API_KEY` | — | not needed for a local OpenAI-compatible server |
| `MODELS` | `gemini-3.8-flash` | comma-separated, tried in order |
| `MODELS_<LANG>` | — | per target language override, e.g. `MODELS_JA=gemini-3.8-flash`, `MODELS_FR=gemini-3.5-flash-lite` |
| `OCR_MODELS` | — | vision models for OCR (default: the target language's models) |
| `THINKING_LEVEL` | `auto` | Gemini 3 reasoning effort: `auto` (= `low`, `*-lite` models keep their default), `none`, `minimal`, `low`, `medium`, `high` |
| `OPENAI_BASE_URL` | `http://ollama:11434/v1` | `openai` backend only |
| `TARGET_LANGS` | `fr,ja` | |
| `OCR` | `1` | OCR image-based PGS tracks |
| `OCR_MEDIA_RESOLUTION` | `low` | Gemini image resolution for OCR: `low` (~280 tokens/image), `medium`, `high`, empty = API default (~1120 tokens/image on Gemini 3) |
| `DAILY_BUDGET_USD` | `1.0` | estimated spend per UTC day; once reached, no new request until 00:00 UTC (`0` = unlimited) |
| `PRICES` | built-in | override the price table, USD per 1M tokens: `model=in/out,model2=in/out` |
| `OCR_VISION_LANGS` | `ja` | languages OCR'd with the vision LLM (others: Tesseract) |
| `METRICS_PORT` | `9108` | `/metrics` in `scan --watch` mode; `0` disables |
| `MAX_CUES` | `5000` | safety net: sources with more cues are skipped (runaway effects, broken files) |
| `SOURCE_LANGS` | `en,fr` | source subtitle languages, in order of preference |
| `REQUIRE_AUDIO_LANGS` | `ja` | only process videos with one of these audio languages; empty = all |
| `EXTRACT_EMBEDDED` | `1` | fall back to the embedded English track |
| `KEEP_EXTRACTED` | `0` | `1` = write the extracted `<video>.en.srt` next to the video |
| `VIDEO_EXTS` | `.mkv,.mp4,.m4v,.avi` | |
| `FURIGANA` | `1` | generate `.ja.ass` |
| `FURIGANA_STRIP_SDH` | `1` | drop hearing-impaired annotations (`［銃声］`, `（ため息）`, speaker names, `♪`) from the furigana ASS |
| `BATCH_SIZE` / `CONTEXT_CUES` | `60` / `8` | |
| `MAX_RETRIES` / `MIN_INTERVAL_S` | `6` / `1.0` | per model / minimum seconds between two requests (all workers) |
| `MAX_RPM` | `0` | global requests/minute cap shared by all workers (`0` = `MIN_INTERVAL_S` only) |
| `WORKERS` | `1` | videos processed in parallel during a scan |
| `PARALLEL_LANGS` | `1` | translate the target languages of a video concurrently |
| `MAX_BACKOFF_S` | `300` | longest wait between retries |
| `HTTP_TIMEOUT_S` | `180` | raise it for slow "thinking" models |
| `LIBRARY_PATHS` | `/media` | `:`-separated |
| `SETTLE_S` | `120` | |
| `CACHE_DB` | `/cache/subtrans.db` | |

## Playback notes

- Jellyfin web/desktop renders ASS client-side: enable **fallback fonts** (Dashboard → Playback) and drop a
  Japanese font there, e.g. `NotoSansCJKjp-Regular.otf` (not the `.ttc`).
- TV clients often ignore ASS positioning: set subtitles to **burn-in** for this track, or use mpv / Jellyfin Media Player.

## Image

`ghcr.io/scharret/jimaku-llm`, built by CI: `latest` and `sha-*` (amd64) on every push to `main`; semver tags (amd64 + arm64) on `v*` tags.

## Development

```bash
# needs ffmpeg on PATH for the embedded-subtitle test
pip install requests "fugashi[unidic-lite]" pytest && pytest -q
```

## Contributing

- Work on a branch and open a PR to `main`; `main` is protected.
- Commits and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `docs:`, `chore:`, `ci:`, `refactor:`, `test:`, `perf:`, `build:`), enforced in CI.
- PRs are squash-merged: the PR title becomes the commit message on `main`.

## Disclaimer

Machine translation: good enough to follow a film, not a substitute for official subtitles.
Translate only subtitles you have the right to use.
