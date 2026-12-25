# Model routing and replicas

Route requests to different models or run several copies of one model.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Several models (router)

Started with `--models-dir` or `--models-preset` and no artifact path, the server runs in router
mode. It serves every model of a catalog at one address, loads each model on demand, and keeps as
many models resident as available GPU VRAM and host RAM allow. Every model runs as an `Engine` in
the same process.

```bash
./build/apps/ninfer-serve --models-dir models --models-max auto --model-suspend \
  --max-context 65536 --sleep-idle-seconds 600
```

- `--models-dir DIR` serves every `.ninfer` directly in `DIR` under its file stem, and every
  subdirectory holding one model under the subdirectory name. Standalone n-gram and Engram table
  artifacts are not models: the router leaves them out of the catalog and of `GET /v1/models`, and
  a subdirectory that holds one model and its table still counts as one model. A model that names
  a table it does not store (Qwen4 n-gram table, DeepSeek-V4.1 or Hy4-Flash Engram table) prefers
  the table artifact with the same family, SHA-256 digest, and row format from its own directory or
  from `DIR`. Engram tables require that exact digest and format match. For Qwen4 n-gram tables
  only, when no exact match exists in either directory, the router checks both directories for a
  single eligible table in another supported row format (for example `IQ4_NL` beside a model naming
  `BF16`) with a valid digest, required descriptor metadata, and matching hash constants and
  geometry. A table of the same format with a different digest is excluded from the fallback count.
  Matching geometry and hash constants cannot prove that the rows hold the same values, so if more
  than one eligible cross-format table exists across the model directory and `DIR` (or none exists),
  the router leaves it unbound and you must set `--ngram-table` explicitly. The router does not
  bind a table when the model stores its table, or when `--ngram-table` or `--no-ngram-table` is
  set for the model. The bound path appears in `status.args` of `GET /models`.
- `--models-preset FILE` is an INI file in llama.cpp's preset format. `[*]` holds options for every
  model. Every other section names a model with `model = PATH` (or `artifact`), `alias = a, b` for
  extra names, `load-on-startup = true`, and any serve option without leading dashes, as in a
  [launch configuration file](configuration.md#launch-configuration-files): `kv-capacity = 65536`, a switch
  `model-suspend = true` or `false`, and every other word (`device-profile = off`) as the option
  value. A section named after a model in `--models-dir` configures that model and needs no path.
  Comments start with `;` or `#`.
- `--models-max auto|N` controls how many models can stay loaded at once. The default is `auto`,
  which uses GPU VRAM and host RAM budgets with no fixed count cap. A positive integer `N` adds a
  count cap on top of the memory budgets. Passing `0` fails with an error because `auto` replaces
  the old unbounded count value.
- `--models-vram-reserve-mib N` and `--models-ram-reserve-mib N` set the router global free memory
  reserves per GPU (default 1024 MiB) and on the host (default 3072 MiB). These two flags apply to
  router mode only. Single-model runs and per-model preset sections reject them. The router uses the
  larger of the global reserve and each model's own headroom once per resource.
- `--models-load-concurrency 1|N|auto` limits how many model loads or wakes run at the same time in
  router mode. The default is `1`, which loads and wakes one model at a time. A positive integer `N`
  permits up to `N` simultaneous loads or wakes when their combined peak VRAM and host RAM
  reservations fit. `auto` overlaps loads that target separate GPUs when host reservations fit, and
  keeps loads that share a GPU sequential. Single-model runs and per-model preset sections reject
  this flag.
- `--model-suspend auto` (router option, or per model in a preset) suspends each model that can on
  this host: a Qwen3.5-core, Gemma 4, or Qwen4 model, CUDA virtual memory management on every device
  of the model, and no `--wddm-evictable-budget`. Every other model runs without suspension and
  unloads when the router needs its memory. A `model-suspend = true` or `false` in a model's own
  preset section overrides an `auto` from the router configuration files or command line. An
  explicit `--model-suspend` or `--no-model-suspend` on the router command line overrides the preset
  section, as every command line option does. A model with `model-suspend = true` stays strict: its
  load fails when its family, its devices, or the WDDM budget do not allow suspension. This replaces
  the earlier rule that rejected `--model-suspend` in `[*]` for a family that cannot suspend.
- `--models-cache-dir DIR` and `--models-cache-gib-per-model N` enable incremental disk prefix
  caching across router swaps. Both options apply only to the router command line and router
  configuration files. Single-model runs and preset sections reject them. For every catalog model
  that sets no `--disk-kv-path`, `--prefix-cache-file`, `--no-prefix-reuse`, or hybrid-only
  prefix option, the router prepends `--disk-kv-path DIR` and `--disk-kv-restore` (plus
  `--disk-kv-gib N` when `--models-cache-gib-per-model N` is set). A per-model preset section can
  still override `--disk-kv-gib` or `--no-disk-kv-restore`. Each model writes inside its own
  subdirectory under `DIR` keyed by artifact, KV format, and drafter up to 64 GiB by default, and
  subdirectories for removed models or retired KV formats remain on disk for operator cleanup.
  `--models-cache-dir` keeps the automatic host KV cache funded inside the router RAM budget (up to
  8 GiB or any lower `--host-cache-max-mib`) and rejects `--host-cache-mib 0` or `--host-kv-mib 0`.
  This cache persists prompt prefixes across unloads and restarts, separate from saved
  conversation sessions under `--slot-save-path`.
- Explicit `--prefix-cache-file` in router mode is allowed only inside individual `[model]` preset
  sections. The router rejects `--prefix-cache-file` on the router command line and in `[*]`.
  Every normalized `--prefix-cache-file` path must be unique across the catalog. At shutdown, a
  second Ctrl+C can abandon any in-progress router prefix-cache saves.
- Each model receives its configuration in layers, lowest first: `[*]`, the model section, the
  router `--config` files, then the router command line. A later layer overrides an earlier one by
  the rules of [launch configuration files](configuration.md#launch-configuration-files). Each model runs
  with the same configuration as a single-model server started with those arguments, except that
  the router owns the host, port, API key, and memory admission budget.

All models marked `load-on-startup` must fit together within both the memory budgets and any
positive `--models-max` limit. If the startup group does not fit, the router fails before it loads
the first model. If a startup load fails, the router unloads the models that already loaded. Idle
timers apply after the group finishes loading. Disabling autoload still permits explicit startup
loads.

A request names its model in the body `model` field (POST) or in the `model` query parameter (GET).
A request that names no model goes to the most recently used loaded model. If the target model is
not loaded, the router loads it or wakes it from sleep unless `--no-models-autoload` is set (per
request, `?autoload=0|1` overrides it, and `--models-autoload` names the default). If autoload is
off, the request fails with HTTP 503 `model_not_loaded`. An unknown model name returns HTTP 404
`model_not_found`. If a model cannot fit in available GPU VRAM, host RAM, or pinnable host memory
even after evicting all eligible models, the router refuses the request before evicting any
resident model and returns HTTP 503 `model_insufficient_memory`. If the request waits past the
ten-minute room deadline, it returns HTTP 503 `model_room_timeout`. An actual load or wake failure
returns HTTP 503 `model_load_failed` on inference routes and HTTP 500 on `POST /models/load` and
`POST /v1/models/{id}/resume`.

Before loading a model, the router estimates its per-device VRAM and host RAM footprint from
artifact metadata outside the registry lock, then probes live free VRAM (clamped to the OS local
video memory budget on Windows and WSL where available), free host RAM, and pinnable host memory.
When several models wait for room, the router admits the oldest waiting model that fits right now,
so a small model on a free GPU or in unreserved headroom can load while a larger model waits. Once
a waiting model reaches `--models-switch-seconds`, the router reserves existing headroom for it
while its drain victims finish so smaller models cannot starve it. Active loads and wakes follow
`--models-load-concurrency` (default `1`) and reserve their peak VRAM and host RAM before starting.
Evictions run one at a time so two operations never pick the same victim, while requests for other
resident models continue. If several callers
join one attempt and it fails, they receive the same error. The ten-minute room timeout includes
queue time and excludes eviction and load or wake time for that attempt.

To make room, the router evicts only models that release a resource the incoming model lacks, in
strict least-recently-used order. If host RAM or pinnable memory is short, the router unloads
eligible sleeping models before evicting loaded models. If GPU VRAM is short, an idle loaded model
goes to sleep only when it was started with [`--model-suspend`](server-endpoints.md#model-suspend) and host memory can
hold both its snapshot and the incoming model load. Otherwise the router unloads it. If suspension
fails for a reason other than a settling request, the router unloads the idle model instead. When
the router evicts a sleeping model, it saves host-resident prefix caches (hybrid caches on Qwen3.5
and host `ContextImageStore` images on Gemma 4 and Qwen4) without resuming the model on the GPU,
and logs a warning if GPU-dependent disk KV flushing is skipped. A sleeping model keeps its Engine,
host caches, and retained conversations and gives back its device memory.
It wakes in about two seconds where a cold load takes over ten (27B, RTX 3090: 1.8 s against
11.6 s), and its retained conversations reuse their prefixes as before. If an external process
causes a CUDA or host out-of-memory error during a load, the router evicts an eligible idle model
and retries.

A model with requests in flight is never suspended or unloaded while those requests run. When busy
models block the oldest waiter for `--models-switch-seconds N` (default 30), the router drains the
smallest least-recently-used set of busy models that cover the deficit and have stayed loaded for
at least `--models-hold-seconds N` (default 60). A draining model accepts no new requests, finishes
its active requests, and then makes way for the waiting model. `--models-switch-seconds 0` never
drains a model. `--sleep-idle-seconds N` puts a model idle for N seconds to sleep (it needs
`--model-suspend`) and `--unload-idle-seconds N` unloads an idle model. In router mode, the router
unloads an idle model that cannot suspend after `--sleep-idle-seconds` and loads it again on its
next request, because the router does not hold it. Both idle timers apply to
a single-model server too. If you suspend a model with `auto_resume: false`, the router keeps it
asleep until you explicitly resume or unload it, and names that held model in any
`model_insufficient_memory` error it blocks. Polling a model state (`/props`, `/metrics`, `/slots`)
does not keep it awake. Once the router selects an idle model for eviction, it stops accepting new
observations and waits for existing readers before releasing the service.
A model whose Engine fails Engine-wide is unloaded and loads again on its next request
(see [Stop the server](serving.md#stop-the-server)).

On an RTX 3090 with Ternary Bonsai 2 27B and Qwen3.8-27B in the catalog (`--models-max 1
--max-concurrency 8`), eight clients sent Bonsai 512-token requests one after another and a ninth
asked Qwen3.8-27B for 16 tokens 30 s in. Its answer came 54.8 s later: the 30 s switch delay,
Bonsai's running requests (7.8 s) and Qwen's load (10.9 s). Without draining it waited 224.3 s,
until the eight clients stopped. Bonsai's longest request took 29.5 s against 16.6 s: the requests
sent during the switch waited for Qwen's answer and Bonsai's load (8.8 s).

| Method and path | Behavior |
|---|---|
| `GET /models` | every catalog model: `status.value` (`unloaded`, `loading`, `loaded`, `sleeping`, `unloading`), `status.args` (its serve arguments), `status.held` while the model stays out of memory until you load or resume it, `status.loading_phase` and `status.loading_progress` while it loads, `status.draining` while a loaded model takes no new requests to make way for another, `status.memory` (structured per-GPU, host RAM, and pinned byte views under `minimum`, `preferred`, `load_peak`, `wake_peak`, `effective`, `guaranteed`, `suspended.predicted`, `suspended.observed`, plus `blocked.resource` and `blocked.missing_bytes` when admission was blocked), `status.last_load_ms`, `status.last_evict_ms`, `status.last_eviction_reason` (`vram`, `ram`, `pinned_memory`, `count_limit`, `idle`, `manual`, `oom_recovery`), `status.failed` and `status.error` after a failed load, `aliases`, `path`, `max_model_len` (`--max-context`). A loaded or sleeping model adds the fields of [`GET /v1/models`](server-endpoints.md#models) |
| `POST /models/load` | `{"model": "<id>"}`: load the model, or wake it when it sleeps |
| `POST /models/unload` | `{"model": "<id>"}`: unload it once its requests have finished. `{"model": "<id>", "wait": false}` does not wait: it answers `409` with the outcome `busy`, `loading`, or `unloading` instead. `{"all": true}` releases every model (see below) |
| `POST /models/sleep` | `{"model": "<id>"}`: NInfer's addition, put an idle model to sleep; `409 model_busy` while it has requests. `"auto_resume": false` holds the model. When the model cannot suspend, host RAM cannot hold its snapshot, or the suspension fails, the router unloads the model instead, so the request always frees GPU memory. `{"all": true}` releases every model (see below) |
| `POST /models/plan` | `{"model": "<id>"}`: read-only admission preview returning `fits`, `already_loaded`, `requires_eviction`, ordered `actions` (`suspend`, `unload`, or `drain`), per-device `remaining_vram_bytes`, `remaining_ram_bytes`, `remaining_pinned_bytes`, and `blocked` details without reserving memory or mutating model state |
| `GET /models/sse` | one event per status change (`{"model": "<id>", "event": "model_status", "data": {"status": "<state>"}}`, with `failed` and `error` after a failed load), one `model_memory` event whenever a memory estimate becomes available, changes, or fails, and `model_progress` events while a model loads (`data.phase`, and `data.progress` with `current`, `total`, `unit` when the phase reports a counter) |

A model with `status.held` stays out of memory, whether it sleeps or is unloaded. A request for it
fails with HTTP 503 `model_not_loaded` until `POST /models/load` or `POST /v1/models/{id}/resume`
loads it. A held model that is unloaded holds no RAM or VRAM and does not block the admission of
other models.

`POST /models/unload` and `POST /models/sleep` accept `{"all": true}` in router mode to release every
model in the catalog. A single-model server rejects it. `all` and `model` exclude each other, and
the router rejects `wait: true` with `all: true` so one call cannot block behind running requests.
`POST /models/sleep` takes `auto_resume` (default `true`): with `true`, a model that sleeps or
unloads loads again on its next request. With `false`, the router holds the model. A model that is
already held stays held. While the call runs, new requests for any model fail with `model_not_loaded`
instead of loading a model behind the call. Callers that wait for a model to load, and queued
admissions, fail with the same error. A model that loads at that moment goes straight to unloading and
runs no request. The response lists each model:

```json
{"success": false,
 "results": [{"model": "qwen3.8-27b", "outcome": "unloaded"},
             {"model": "gemma-4-26b-a4b", "outcome": "busy"}],
 "note": "..."}
```

`outcome` is `unloaded`, `unloading` (teardown still runs), `sleeping`, `held`, `busy`, `loading`,
`not_loaded`, or `failed` (with an `error` string). The HTTP status is `200` when every model
completed, `409` when no model failed but some are `busy`, `loading`, or `unloading`, and `500` when
any model failed. Unloading every model still leaves the process's primary CUDA context on each GPU
it used (a few hundred MiB per GPU) until `ninfer-serve` exits.

`status.loading_phase` names the startup phase of a loading model (`engine_startup`,
`cuda_initialize`, `artifact_inspect`, `target_plan`, `weights_materialize`, `weights_staging_pin`,
`target_finalize`, `frontend_initialize`, `program_initialize`, `host_state_pin`, `host_kv_pin`,
`cuda_graph_prepare`, `prefix_cache_load`, `engine_finalize`). `status.loading_progress` holds
`current`, `total`, and `unit` of the running phase and is absent when the phase has no counter. The
router reports no global percentage. Warm-up after Engine construction, and wakes from sleep, emit no
phase events, and a load retry can repeat phases. `model_progress` events use their own queue, so
progress traffic never pushes `model_status` events out. They arrive at the start of each phase and at
most every 250 ms inside a phase.

If an HTTP client disconnects while waiting for model admission, the router polls the connection status, removes the caller from the shared attempt, transfers ownership when other callers remain, and releases queue entries and drain flags when the last caller leaves before eviction or reservation commitment.

Read-only endpoints (`/props`, `/slots`, `/v1/load`, `/metrics`, `/v1/models/{id}/residency`) report
a sleeping model as it is and neither load nor wake it. `/props` without a `model` carries
llama.cpp's router fields `role: "router"`, `max_instances` and `models_autoload`, by which its
WebUI recognises a router, also while no model is loaded. Neither do `/tokenize`, `/detokenize` and
`/apply-template`, which run on the host. The `/models` routes exist on a single-model server too,
whose catalog is its one model.

## Copies of one model

`--copies "0;1"` loads the artifact once per device list, separated by `;`, and serves the copies
under the model's one name at one address: every copy is an Engine in the one process, with its own
weights, caches and `--max-concurrency` requests. A list of several devices is one copy split over
them, as `--devices` splits it, so `--copies "0,1;2,3"` runs two copies of two GPUs each. Every
other option applies to each copy; one that needs several devices (`--tensor-parallel`,
`--stage-layers`) is dropped for a copy that has one.

```bash
./build/apps/ninfer-serve models/qwen4-35b-a3b.ninfer --copies "0;1" --max-concurrency 8
```

Each request goes to the copy that will answer it first by this rule: the bytes of the prompt that
the copy has not read yet, plus 32 KiB for every request it is running, plus 128 KiB for every
request that would wait there for a place. A conversation therefore returns to the copy that holds
its prefix, and new conversations spread over the copies. The server remembers what a copy read by
hashes of the conversation's text, at every message and every 4 KiB; a model's reasoning does not
count, because clients leave it out of the next turn.

- `/v1/models` lists the model once. A copy after the first one is `NAME@2`, `NAME@3`: a request that
  names such an id runs on that copy, and `/metrics`, `/slots`, `/props` and `/v1/load`, which report
  the first copy, report another with `?model=NAME@2`. The request counters of `/metrics` count all
  copies.
- `/health` stays `ok` while one copy serves. Requests go around a copy whose Engine failed.
- `--prefix-cache-file` and `--disk-kv-path` get the suffix `.copy2`, `.copy3` for the copies after
  the first, so each keeps its own file.
- Every copy holds its whole share in host memory too: an n-gram table with `--ngram-residency
  ram`, host experts and `--host-kv-mib` count once per copy.
- `--copies` serves one artifact: it excludes `--device`, `--devices` and the router's
  `--models-dir` and `--models-preset`.

Copies multiply the speed of many requests at once; one request runs at the speed of one copy. For
one fast request, or a model larger than one card, split the model instead
(`--devices`, `--tensor-parallel`). Qwen4-35B-A3B UD-IQ4_XS on two RTX 3090 (390 W and 350 W, PCIe
4.0 x8 each), 16,384-token contexts, `--kv-dtype int8`, no drafts, 16 places per copy, 512 tokens a
request, decode tok/s of all requests together:

| Requests at once | One GPU | `--copies "0;1"` | `--devices 0,1 --tensor-parallel` |
|---:|---:|---:|---:|
| 1 | 176.4 | 173.0 | 196.7 |
| 2 | 267.6 | 349.9 | 198.5 |
| 4 | 394.8 | 537.5 | 345.6 |
| 8 | 566.3 | 801.9 | 538.2 |
| 16 | 633.2 | 1,136.2 | 555.4 |

With 32 requests one GPU runs 16 and queues the rest: the batch, prompts included, gives 420 tok/s
there and 772 tok/s over two copies.
