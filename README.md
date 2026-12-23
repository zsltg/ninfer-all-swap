# NInfer-all-swap

[![CI](https://img.shields.io/github/actions/workflow/status/zsltg/ninfer-all-swap/master.yml?branch=master&label=CI)](https://github.com/zsltg/ninfer-all-swap/actions/workflows/master.yml)
[![Release](https://img.shields.io/github/v/release/zsltg/ninfer-all-swap)](https://github.com/zsltg/ninfer-all-swap/releases)
[![Based on NInfer-all](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/zsltg/ninfer-all-swap/badges/upstream.json)](https://github.com/iamwavecut/ninfer-all/commits/master)<br>
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20Windows%20(WDDM)-informational)](docs/serving.md#several-models-router)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%2B%20%7C%2013.x-76B900)](docs/build-linux.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey)](LICENSE)

NInfer-all-swap is a fork of [NInfer-all](https://github.com/iamwavecut/ninfer-all) that adds memory-aware multi-model routing and swapping to `ninfer-serve`.

See the [contribution guide](CONTRIBUTING.md) for work on this fork and the [contributors](CONTRIBUTORS.md) for credits across projects.

Upstream [NInfer-all](https://github.com/iamwavecut/ninfer-all#readme) is a C++ and CUDA inference engine for NVIDIA GPUs (`sm_60` through `sm_120a`) that runs Qwen3.5, Qwen3.6, Qwen3.8, Qwen4, Gemma 4, Flint, DeepSeek-V4.1-Flash, Hy4-Flash, and Inkling 2 models over the OpenAI, Anthropic, and llama.cpp APIs. For general documentation, supported models, build steps, and single-model server usage, read the [upstream NInfer-all README](https://github.com/iamwavecut/ninfer-all#readme) and [docs/README.md](docs/README.md).

## What's New

- **2026-12-23** `ninfer-serve` now falls back to a compatible Qwen4 n-gram table in another supported row format when no exact match exists beside the model or in `--models-dir`. Gemma 4 and Qwen4 models now support native VMM GPU suspension and resume while preserving prefix caches. CI now runs `ASan`, `UBSan`, and `TSan` on router and memory tests, scans for secrets, and updates the upstream base badge.
- **2026-12-18** Router mode added `--model-suspend auto`, standalone n-gram and Engram table auto-binding, bulk VRAM release (`POST /models/unload` with `{"all": true}`), and loading progress fields in `GET /models`. It also added `--models-cache-dir` and `--models-cache-gib-per-model` for per-model disk prefix caches.
- **2026-12-17** Router mode added a read-only admission planner with `POST /models/plan`, structured `status.memory` plans in `GET /models`, `model_memory` events in `/models/sse`, admission wait cancellation on client disconnect, and 21 `ninfer:router_*` Prometheus metrics in `GET /metrics`.
- **2026-12-16** Router mode added reservation-coordinated concurrent loading (`--models-load-concurrency`), elastic host memory admission for MoE models with automatic disk spill, and structured `router | <event>` logs. Windows builds now keep a standalone `VCPKG_ROOT` and stage `libz.dll` automatically.
- **2026-12-15** `ninfer-serve` gained memory-aware routing and swapping with pre-load VRAM, host RAM, and pinned memory estimation, live GPU and host probes (including WDDM budgets on Windows and WSL2), automatic LRU eviction and suspension, sleeping eviction without GPU resume, and HTTP 503 error codes.

See [CHANGELOG](./CHANGELOG) for the upstream NInfer-all release timeline.

## Demo

The recording below shows `ninfer-serve` running in router mode on a 24 GB GPU with 64 GB or more of host RAM (top pane: `ninfer-serve` logs, bottom pane: client requests). `qwen3.8-27b` suspends to host RAM when `gemma-4-26b-a4b` loads, and requesting `qwen3.8-27b` again evicts `gemma-4-26b-a4b` and wakes `qwen3.8-27b` from host RAM. See [scripts/demo/README.md](scripts/demo/README.md) to re-record it.

<p align="center"><img src="./docs/assets/demo-cross-family-swap.svg" width="100%" alt="ninfer-serve router swapping qwen3.8-27b (suspend and wake) and gemma-4-26b-a4b (evict and load) on a 24 GB GPU"></p>

## What this fork adds

`ninfer-serve` in router mode (`--models-dir` or `--models-preset`) now manages models against live GPU VRAM, host RAM, and pinnable host memory instead of relying on a fixed model count alone.

- Pre-load memory estimation: before loading a model, the router reads its artifact metadata to estimate per-GPU VRAM, host RAM, and pinned host memory requirements, then probes live free VRAM, free host RAM, and pinnable host memory. On Windows and WSL2, free VRAM is clamped to the WDDM local video memory budget from DXGI or `/dev/dxg`.
- Automatic co-residency and LRU eviction: the router keeps as many models resident as memory allows. When host RAM or pinned memory is short, it unloads eligible sleeping models before evicting loaded models. When GPU VRAM is short, it suspends idle models that support `--model-suspend` when host memory fits both the snapshot and the incoming load, or unloads them otherwise.
- Sleeping eviction without GPU resume: when the router evicts a sleeping model, it saves host-resident hybrid prefix caches without resuming the model on the GPU.
- Elastic host memory admission for MoE models: when `--expert-residency host` runs without an explicit `--expert-host-mib` or `--host-cache-mib` cap, the router still evicts idle models first to free host RAM, then admits on the non-elastic floor when no other model can release host memory. The engine then pins what fits and spills overflow routed experts to disk automatically.
- Concurrent cold loading and OOM recovery: `--models-load-concurrency` coordinates parallel loads with peak VRAM and host RAM reservations while keeping evictions serialized. If an external process causes an out-of-memory error during a load, the router evicts an eligible idle model and retries once.
- Router telemetry, preview, cancellation, and Windows build fixes: `GET /models` reports structured memory plans per GPU and host, `POST /models/plan` previews admission without side effects, `/models/sse` emits `model_memory` events, client disconnects cancel abandoned admission waits, `GET /metrics` exports 21 `ninfer:router_*` Prometheus series, logs emit structured `router | <event>` lines, `scripts/build.ps1` preserves a standalone `VCPKG_ROOT`, and Windows builds stage `libz.dll` automatically.

## Quick start in router mode

The shortest setup serves every `.ninfer` file in a directory. Models load when a request names them, and a model that nobody used for five minutes unloads:

```bash
./build/apps/ninfer-serve --models-dir /path/to/models --models-max auto \
  --model-suspend auto --unload-idle-seconds 300 --host 127.0.0.1 --port 8080
```

`--model-suspend auto` lets a model suspend to host RAM when its family (Qwen3.5, Gemma 4, or Qwen4) and GPU support it. Other models unload. The router skips standalone n-gram and Engram table files, so they do not appear in `GET /v1/models`. A model that needs a separate table binds a matching table file of the same family, digest, and format beside the model or in the models directory (including Engram tables). For Qwen4 n-gram tables only, when no exact match exists in either directory, the router falls back to a single compatible table in another supported row format (for example `IQ4_NL` beside a model naming `BF16`) with matching hash constants and geometry; ambiguous multi-table setups require `--ngram-table`.

To give back the GPU memory at once, for example before you start a game, unload every model:

```bash
curl -X POST http://127.0.0.1:8080/models/unload -d '{"all": true}'
```

The process keeps its CUDA context on each GPU it used (a few hundred MiB per GPU) until `ninfer-serve` exits. The next request for a model loads it again.

For per-model options, create a preset file (`router.ini`) that lists your `.ninfer` models and their per-model flags:

```ini
[qwen4-35b-a3b]
model = /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer
ngram-table = /path/to/Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
expert-residency = host
max-context = 65536
kv-dtype = fp8

[gemma-4-26b-a4b]
model = /path/to/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-ninfer-v3.ninfer
expert-residency = host
spec = mtp
draft-tokens = 2
max-context = 32768
kv-dtype = fp8
```

Start `ninfer-serve` with automatic memory-based co-residency:

```bash
./build/apps/ninfer-serve --models-preset router.ini --models-max auto --host 127.0.0.1 --port 8080
```

If only one large model fits on your GPU at a time and you want that active model to claim all free VRAM for its automatic KV and expert caches, pass `--models-max 1`:

```bash
./build/apps/ninfer-serve --models-preset router.ini --models-max 1 --host 127.0.0.1 --port 8080
```

## New and changed CLI parameters

These flags apply to router mode only. Single-model runs and per-model preset sections reject the reserve and concurrency flags. Full router behavior is documented in [docs/serving.md](docs/serving.md#several-models-router).

| Flag | Default | Behavior |
|---|---|---|
| `--models-max auto\|N` | `auto` | Controls how many models can stay loaded at once. `auto` uses live VRAM and host RAM budgets with no fixed count cap. A positive integer `N` adds a count cap on top of memory budgets. `--models-max 1` disables multi-model cache sizing so one active model can claim remaining free VRAM. Passing `0` fails with an error because `auto` replaces the old unbounded count value. |
| `--models-vram-reserve-mib N` | `1024` | Sets the global free VRAM reserve per GPU in MiB. The router applies the larger of this reserve and each model's own VRAM headroom once per GPU. |
| `--models-ram-reserve-mib N` | `3072` | Sets the global free host RAM reserve in MiB. The router applies the larger of this reserve and each model's own RAM headroom once on the host. |
| `--models-load-concurrency 1\|N\|auto` | `1` | Limits how many cold loads or wakes run at the same time. `1` runs one load at a time. A positive integer `N` allows up to `N` concurrent loads when their combined peak VRAM and host RAM reservations fit. `auto` overlaps loads that target separate GPUs when host reservations fit, and keeps loads that share a GPU sequential. |
| `--model-suspend [auto\|on\|off]` | off | A bare `--model-suspend` (or `on`) enables suspension and refuses a model that cannot suspend. `auto` enables it for each model that can suspend on this host and leaves the other models without it. An explicit `model-suspend` in a preset section overrides an `auto` from the router. |
| `--models-cache-dir DIR` | off | Gives every catalog model that sets no prefix cache of its own `--disk-kv-path DIR` and `--disk-kv-restore`. Each model writes prompt prefixes into its own subdirectory by artifact, KV format, and drafter up to 64 GiB by default. Subdirectories for removed artifacts or retired KV formats stay on disk until you remove them. This persists prompt prefixes only, separate from `--slot-save-path`. |
| `--models-cache-gib-per-model N` | `64` | Sets the per-model GiB cap passed as `--disk-kv-gib N` under `--models-cache-dir`. |

Startup group admission also changed for `load-on-startup = true` sections in `--models-preset`. All startup models must fit together within the memory budgets and any positive `--models-max` cap before the first model loads. If the group does not fit, startup fails without loading any model.

## HTTP telemetry, error codes, logs, and metrics

Router mode adds memory diagnostics across HTTP responses, error payloads, server logs, and Prometheus metrics.

### `GET /models` fields

Each model entry in `GET /models` adds these fields under `status`:

| Field | Values and meaning |
|---|---|
| `status.memory` | Structured memory plan with `minimum`, `preferred`, `load_peak`, `wake_peak`, `effective`, `guaranteed`, `suspended` (`predicted` and `observed`), and optional `blocked` (`resource`, `missing_bytes`). Each view reports per-GPU `devices`, `ram_bytes`, and `pinned_bytes` (`null` when unavailable, `0` when measured zero). |
| `status.last_load_ms` | Duration in milliseconds of the latest load or wake. |
| `status.last_evict_ms` | Duration in milliseconds of the latest suspend or unload. |
| `status.last_eviction_reason` | Reason for the latest eviction: `vram`, `ram`, `pinned_memory`, `count_limit`, `idle`, `manual`, or `oom_recovery`. |
| `status.held` | `true` when the model stays out of memory until you load or resume it. A held model refuses requests with `model_not_loaded`. |
| `status.loading_phase` | The startup phase of a model that is loading, for example `weights_materialize`. |
| `status.loading_progress` | `current`, `total`, and `unit` (`bytes`) of the running phase. The field is absent when the phase reports no counter. |

### HTTP 503 error codes

Inference routes return these machine-readable `error.code` values on HTTP 503:

| Code | Meaning |
|---|---|
| `model_insufficient_memory` | The requested model cannot fit in GPU VRAM, host RAM, or pinnable host memory even after evicting all eligible models. Resident models stay loaded, and the error message names any manually held sleeping model (`auto_resume: false`) that blocks admission. |
| `model_room_timeout` | The request waited past the ten-minute room deadline while other models served requests or loaded. |
| `model_load_failed` | Model loading, waking, or configuration validation failed. |

### Operational logs

The router writes one structured log line per lifecycle transition in the format `router | <event> | <model> | <detail>`. Events cover `load_admitted`, `load_complete`, `wake_admitted`, `wake_complete`, `suspend`, `evict`, `memory_shortage`, `room_timeout`, `load_failed`, `oom_recovery`, and `admission_cancelled`. Each line includes the measured memory footprint, transition duration, or eviction reason so you can trace swaps without enabling debug logging:

```text
router | load_admitted | gemma-4-26b-a4b | est_vram=4629 MiB est_ram=20827 MiB
router | evict | qwen4-35b-a3b | reason=vram
router | load_complete | gemma-4-26b-a4b | seconds=9.15 measured_vram=4238 MiB measured_ram=20443 MiB
```

### Prometheus metrics (`GET /metrics`)

When the server runs in router mode, `GET /metrics` appends 21 router series:

| Metric | Type | Meaning |
|---|---|---|
| `ninfer:router_models_loaded` | gauge | Catalog models currently loaded on GPU. |
| `ninfer:router_models_sleeping` | gauge | Catalog models currently suspended in host memory. |
| `ninfer:router_models_loading` | gauge | Catalog models currently loading or waking. |
| `ninfer:router_pending_loads` | gauge | Models currently waiting for admission. |
| `ninfer:router_waiting_requests` | gauge | Waiting callers, including callers sharing an admission attempt. |
| `ninfer:router_reserved_vram_bytes` | gauge | Outstanding VRAM reservations per GPU (`device` label). |
| `ninfer:router_reserved_ram_bytes` | gauge | Total outstanding host RAM reservations, including pinned bytes. |
| `ninfer:router_reserved_pinned_bytes` | gauge | Pinned subset of outstanding host reservations. |
| `ninfer:router_loads_total` | counter | Cold model loads completed by the router. |
| `ninfer:router_wakes_total` | counter | Suspended model wakes completed by the router. |
| `ninfer:router_load_failures_total` | counter | Model load or wake attempts that ended in an error. |
| `ninfer:router_memory_shortages_total` | counter | Admissions refused for insufficient VRAM, host RAM, or pinned memory. |
| `ninfer:router_room_timeouts_total` | counter | Admissions that timed out waiting for room. |
| `ninfer:router_suspensions_total` | counter | Model suspensions completed by the router. |
| `ninfer:router_evictions_total` | counter | Non-manual model unloads performed by the router. |
| `ninfer:router_oom_recoveries_total` | counter | Out-of-memory load failures that evicted an idle model and retried. |
| `ninfer:router_cancelled_admissions_total` | counter | Admission attempts abandoned by all callers before commitment. |
| `ninfer:router_swap_duration_seconds` | histogram | Time from the first eviction action until the requested model is ready. |
| `ninfer:router_admission_wait_seconds` | histogram | Admission queue time excluding transition time. |
| `ninfer:router_estimation_overestimate_bytes` | histogram | Positive excess of predicted peak over observed peak (`resource`, `phase` labels). |
| `ninfer:router_estimation_underestimate_bytes` | histogram | Positive excess of observed peak over predicted peak (`resource`, `phase` labels). |

### Measured swap tradeoff on RTX 3090

Measured on an NVIDIA GeForce RTX 3090 (24 GB VRAM, 62 GB RAM, warm OS page cache, `--models-max auto`) swapping between `Qwen3.8-27B-GSQ-RCO-IQ3_S` (14 GB) and `Gemma-4-26B-A4B-QAT-Q4_0-MTP` (15 GB):

- Short prompt (`A -> B -> A`): `--suspend-weights artifact` returned to A in `1.89 to 3.58 s` (full round trip `7.08 to 8.47 s`), while `--suspend-weights host` returned in `1.20 to 1.22 s` at the cost of slower swap-out (`6.63 s` steady, `14.87 s` on first host weight copy).
- Long conversation (~12K-token prefix, `A -> B -> A`): both suspend modes preserved 99.8% of the cached prefix across the swap, cutting return TTFT to `1.65 to 1.71 s` (`artifact`, round trip `7.00 to 9.51 s`) and `1.21 to 1.25 s` (`host`, round trip `8.34 to 8.52 s`) compared with `12.54 to 12.67 s` return TTFT (`16.61 to 17.09 s` round trip) when unloading.
- Native VMM suspension on Gemma 4 (`gemma-4-26B-A4B-QAT-Q4_0-MTP`) and Qwen4 (`Qwen4-35B-A3B-GSQ-RCO-IQ2_S`) on an RTX 3090 (14K-token prefix, `--models-max 1`, swapping against `Ternary-Bonsai-2.5-27B-PTQ1_0`) released 97.3% to 98.1% of GPU memory while sleeping and preserved 99.94% to 99.96% of prefix tokens in host RAM. Round-trip return latency dropped from `12.76 s` to `4.43 s` (`host`) and `4.94 s` (`artifact`, `0.14 s` suspend) on `gemma4-gpu`, from `20.39 s` to `5.47 s` on `qwen4-gpu`, and from `21.32 s` to `3.37 s` (`0.78 s` wake) on `qwen4-disk`.
- Keep the default `--suspend-weights artifact` on fast NVMe storage when host RAM is tight. Use `--suspend-weights host` when host RAM is plentiful and minimum return latency matters more than swap-out latency.
