# NInfer-all-swap

[![Based on NInfer-all](https://img.shields.io/badge/based%20on%20ninfer--all-2026--12--15%20(3e211e999)-blue)](https://github.com/iamwavecut/ninfer-all/commit/3e211e9992cf4f0b89dd4369f68bbdabdd18bf9d)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20Windows%20(WDDM)-informational)](docs/serving.md#several-models-router)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%2B%20%7C%2013.x-76B900)](docs/build-linux.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey)](LICENSE)

NInfer-all-swap is a fork of [NInfer-all](https://github.com/iamwavecut/ninfer-all) that adds memory-aware multi-model routing and swapping to `ninfer-serve`.

Upstream [NInfer-all](https://github.com/iamwavecut/ninfer-all#readme) is a C++ and CUDA inference engine for NVIDIA GPUs (`sm_60` through `sm_120a`) that runs Qwen3.5, Qwen3.6, Qwen3.8, Qwen4, Gemma 4, Flint, DeepSeek-V4.1-Flash, Hy4-Flash, and Inkling 2 models over the OpenAI, Anthropic, and llama.cpp APIs. For general documentation, supported models, build steps, and single-model server usage, read the [upstream NInfer-all README](https://github.com/iamwavecut/ninfer-all#readme) and [docs/README.md](docs/README.md).

## Demos

The two recordings below show `ninfer-serve` running in router mode on a 24 GB GPU with 64 GB or more of host RAM (top pane: `ninfer-serve` logs, bottom pane: client requests and `GET /metrics`). See [scripts/demo/README.md](scripts/demo/README.md) to re-record them.

RAM suspend and wake (`qwen3.8-27b` and `bonsai2-27b`): both models use `--model-suspend --suspend-weights host --suspend-snapshot pinned`, so switching models suspends the idle model to host RAM and wakes it back to VRAM at PCIe bus speed without reloading from disk.

<p align="center"><img src="docs/assets/demo-suspend-swap.svg" width="100%" alt="ninfer-serve router swapping qwen3.8-27b and bonsai2-27b between GPU VRAM and host RAM with suspend and wake"></p>

Cross-family swap (`qwen3.8-27b` and `gemma-4-26b-a4b`): `qwen3.8-27b` suspends to host RAM when `gemma-4-26b-a4b` loads, and requesting `qwen3.8-27b` again evicts `gemma-4-26b-a4b` and wakes `qwen3.8-27b` from host RAM.

<p align="center"><img src="docs/assets/demo-cross-family-swap.svg" width="100%" alt="ninfer-serve router swapping qwen3.8-27b (suspend and wake) and gemma-4-26b-a4b (evict and load) on a 24 GB GPU"></p>

## What this fork adds

`ninfer-serve` in router mode (`--models-dir` or `--models-preset`) now manages models against live GPU VRAM, host RAM, and pinnable host memory instead of relying on a fixed model count alone.

- Pre-load memory estimation: before loading a model, the router reads its artifact metadata to estimate per-GPU VRAM, host RAM, and pinned host memory requirements, then probes live free VRAM, free host RAM, and pinnable host memory. On Windows and WSL2, free VRAM is clamped to the WDDM local video memory budget from DXGI or `/dev/dxg`.
- Automatic co-residency and LRU eviction: the router keeps as many models resident as memory allows. When host RAM or pinned memory is short, it unloads eligible sleeping models before evicting loaded models. When GPU VRAM is short, it suspends idle models that support `--model-suspend` when host memory fits both the snapshot and the incoming load, or unloads them otherwise.
- Sleeping eviction without GPU resume: when the router evicts a sleeping model, it saves host-resident hybrid prefix caches without resuming the model on the GPU.
- Elastic host memory admission for MoE models: when `--expert-residency host` runs without an explicit `--expert-host-mib` or `--host-cache-mib` cap, the router still evicts idle models first to free host RAM, then admits on the non-elastic floor when no other model can release host memory. The engine then pins what fits and spills overflow routed experts to disk automatically.
- Concurrent cold loading and OOM recovery: `--models-load-concurrency` coordinates parallel loads with peak VRAM and host RAM reservations while keeping evictions serialized. If an external process causes an out-of-memory error during a load, the router evicts an eligible idle model and retries once.
- Router telemetry and Windows build fixes: `GET /models` reports estimated and measured memory per model, `GET /metrics` exports 11 `ninfer:router_*` Prometheus series, logs emit structured `router | <event>` lines, `scripts/build.ps1` preserves a standalone `VCPKG_ROOT`, and Windows builds stage `libz.dll` automatically.

## Quick start in router mode

Create a preset file (`router.ini`) that lists your `.ninfer` models and their per-model flags:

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

Startup group admission also changed for `load-on-startup = true` sections in `--models-preset`. All startup models must fit together within the memory budgets and any positive `--models-max` cap before the first model loads. If the group does not fit, startup fails without loading any model.

## HTTP telemetry, error codes, logs, and metrics

Router mode adds memory diagnostics across HTTP responses, error payloads, server logs, and Prometheus metrics.

### `GET /models` fields

Each model entry in `GET /models` adds these fields under `status`:

| Field | Values and meaning |
|---|---|
| `status.memory` | Object with `estimated_vram_bytes`, `estimated_ram_bytes`, `measured_vram_bytes`, and `measured_ram_bytes`. |
| `status.last_load_ms` | Duration in milliseconds of the latest load or wake. |
| `status.last_evict_ms` | Duration in milliseconds of the latest suspend or unload. |
| `status.last_eviction_reason` | Reason for the latest eviction: `vram`, `ram`, `pinned_memory`, `count_limit`, `idle`, `manual`, or `oom_recovery`. |

### HTTP 503 error codes

Inference routes return these machine-readable `error.code` values on HTTP 503:

| Code | Meaning |
|---|---|
| `model_insufficient_memory` | The requested model cannot fit in GPU VRAM, host RAM, or pinnable host memory even after evicting all eligible models. Resident models stay loaded, and the error message names any manually held sleeping model (`auto_resume: false`) that blocks admission. |
| `model_room_timeout` | The request waited past the ten-minute room deadline while other models served requests or loaded. |
| `model_load_failed` | Model loading, waking, or configuration validation failed. |

### Operational logs

The router writes one structured log line per lifecycle transition in the format `router | <event> | <model> | <detail>`. Events cover `load_admitted`, `load_complete`, `wake_admitted`, `wake_complete`, `suspend`, `evict`, `memory_shortage`, `room_timeout`, `load_failed`, and `oom_recovery`. Each line includes the measured memory footprint, transition duration, or eviction reason so you can trace swaps without enabling debug logging:

```text
router | load_admitted | gemma-4-26b-a4b | est_vram=4629 MiB est_ram=20827 MiB
router | evict | qwen4-35b-a3b | reason=vram
router | load_complete | gemma-4-26b-a4b | seconds=9.15 measured_vram=4238 MiB measured_ram=20443 MiB
```

### Prometheus metrics (`GET /metrics`)

When the server runs in router mode, `GET /metrics` appends 11 router series:

| Metric | Type | Meaning |
|---|---|---|
| `ninfer:router_models_loaded` | gauge | Catalog models currently loaded on GPU. |
| `ninfer:router_models_sleeping` | gauge | Catalog models currently suspended in host memory. |
| `ninfer:router_models_loading` | gauge | Catalog models currently loading or waking. |
| `ninfer:router_loads_total` | counter | Cold model loads completed by the router. |
| `ninfer:router_wakes_total` | counter | Suspended model wakes completed by the router. |
| `ninfer:router_load_failures_total` | counter | Model load or wake attempts that ended in an error. |
| `ninfer:router_memory_shortages_total` | counter | Admissions refused for insufficient VRAM, host RAM, or pinned memory. |
| `ninfer:router_room_timeouts_total` | counter | Admissions that timed out waiting for room. |
| `ninfer:router_suspensions_total` | counter | Model suspensions completed by the router. |
| `ninfer:router_evictions_total` | counter | Non-manual model unloads performed by the router. |
| `ninfer:router_oom_recoveries_total` | counter | Out-of-memory load failures that evicted an idle model and retried. |
