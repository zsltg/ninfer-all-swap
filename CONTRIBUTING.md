# Contributing to NInfer-all-swap

NInfer-all-swap adds memory-aware routing and model swapping to `ninfer-serve`.
The [README](README.md) summarizes the fork's features. The
[serving guide](docs/serving.md#several-models-router) explains how the router admits
models, protects active requests and releases memory.

## Project scope and decisions

The fork maintainer decides which changes this project accepts and maintains. Preserve
the inference behavior of [NInfer-all](https://github.com/iamwavecut/ninfer-all) outside
the agreed scope. Use the [documentation map](docs/README.md) to find the relevant
model, runtime and architecture contracts.

## When to discuss a change

The maintainer can work directly on the fork. Contributors can submit a focused bug fix,
test or documentation correction directly. Include enough detail for a reviewer to
reproduce the problem or understand the correction.

For a substantial external contribution, open an issue or discussion in this fork before
implementation. Describe the use case, expected behavior, affected interfaces and proposed
design. Wait for the fork maintainer to agree on the scope and approach. This applies to
new features, changes to public behavior and changes to architecture or ownership.

### Bug reports

Identify the fork commit or release, artifact source and any custom recipe. Give the
GPU, driver, CUDA toolchain, build options and runtime options. Include the smallest
command or request that triggers the failure and the relevant logs as text.

Describe what you expected, what happened and how often the failure occurs. For
router failures, include the model load order, active requests and available memory.
List the cases you tried and any steps you could not reproduce.

### Performance reports

State whether you measured an operator, a schedule, a request phase or end-to-end
inference. Follow the [comparison rules](#comparable-measurements). Report the
workload, commands, hardware, toolchain, warmup and repetitions.

Include changes in memory use, transfer cost, numerical quality and other affected
paths. For an operator optimization, include a direct benchmark and correctness
results. A whole request can spend time in many operators.

### Feature and architecture proposals

Describe the use case and the limits of the current behavior. Explain what users
need and which module will own the change. Identify any new interfaces or long-term
maintenance responsibilities for this fork.

## Pull request scope

Target the fork's designated integration branch. Use the fork's default branch unless
the maintainer names another target. Keep each pull request focused on one change.
Include the implementation, tests, tools and documentation that the change needs.

Separate independent fixes, optimizations and refactors. A change can cross several
modules when they share a contract. Explain why each module needs to change and how
the reviewer can test the result.

## Upstream changes

Use [NInfer-all](https://github.com/iamwavecut/ninfer-all) as the direct upstream.
[Neroued/ninfer](https://github.com/Neroued/ninfer) is the original project.
Prefer changes that upstream already merged. If you port work under review, link the
proposal and explain why the fork needs it now.

Preserve the original commits or record the original authors. Name the source repository
and commit. State whether you applied the change as written or adapted it for this fork.
When you update the upstream base, update the README badge to the integrated commit.
Keep the [upstream credits](CONTRIBUTORS.md#upstream-contributors) intact.

## Engineering rules

These rules apply to people and coding agents. They cover direct changes and pull
requests. If a change cannot meet a rule, name the rule and explain why in your report.

### Lossless by default

An optimization must not change model output. Exact transforms, codecs and expert placements stay
exact: device, host and disk residency and the CPU share of expert products give the same results.
Floating-point changes stay within the oracle criterion of each Op
([Op development](docs/maintainer/op-development.md)).

A change that trades accuracy for speed is lossy. Examples include skipping experts or
tokens, approximate attention, lower precision and early exits. Get the fork maintainer's
explicit agreement before adding a lossy mode. Keep it off by default. Report its effect
on perplexity or task accuracy alongside its speed. User options such as `--kv-dtype`
and quantized artifacts can also change accuracy.

After a change to expert residency, slot pools, prefetch or the expert cache, run
`ninfer-perplexity` on the same text with `--expert-residency host` and with `disk`.
The results must match. Time both short prompts and prompts of at least 5K tokens.
On long prompts, compare greedy token IDs and log probabilities with the baseline
commit. Perplexity alone does not exercise every prompt path.

### Every family

A change to a shared mechanism covers every family that uses it. These include Qwen3.5-core
(dense and MoE), Qwen3.8-Flash-Next and its Qwen4 variants, Gemma 4, Flint, DeepSeek-V4.1,
Hy4-Flash and Inkling 2. Shared mechanisms include KV formats, branching prefix reuse, rotary
scaling, prompt chunking, CUDA Graphs, concurrency,
speculative decoding, sampling, expert residency and the CPU share, pipeline stages, tensor
parallelism, serving features, and kernels that several families call.

- Write the change once where the families share code. A speedup that one checkpoint, shape or
  family gets while the others could use it is incomplete.
- A dense change names its MoE counterpart and covers it in the same pull request, and the reverse.
- A family that does not get the change is named in the pull request and in its guide, with the
  reason.
- Every text generation family supports [branching prefix reuse](https://iamwavecut.github.io/ninfer-all/docs/context-cache.html#branching-conversations).
  Test concurrent readers, a late second continuation, and an edit within a block. Check that
  siblings share immutable pages, writes stay private, and cold leaves give way before an active
  common prefix. Use the same policy for each cache with prefix reuse enabled by default.
  Check the last page reference, cancellation, concurrent restores, tool calls and edits inside messages.
  Show that old hits lose weight as other requests use the cache. Count successful restores only.
  Check each pass of a loop and each rank of a split model. Compare a cold request and a normal
  continuation separately. Report cache hits, repeated work, copy volume and the ordinary turn cost.
- A new family brings the shared features of the other families: the `--kv-dtype` formats it can
  store, concurrency above one, CUDA Graphs, 2048-token prompt chunks, grouped Q/K/V projections,
  `--tensor-parallel`, YaRN, and the serving features in [docs/serving.md](docs/serving.md).

### Every platform

Changes must build and run on all supported targets. These include `sm_60`, `sm_61`,
`sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89` and `120a`. Support Linux with GCC and
Windows with MSVC across the supported CUDA 12.x and 13.x builds. Pascal and Volta
require CUDA 12.x. The `120a` build requires CUDA 13.1 or later and excludes 13.2.0
and 13.2.1. See the [build system](docs/maintainer/build-system.md) and
[Windows build guide](docs/build-windows.md) for the supported combinations.

- A kernel that needs newer instructions or more shared memory is gated by compute capability, and
  the other targets keep a working route. A format, option or artifact that runs on one card class
  only is not a supported feature.
- Routes and tuning constants come from measured [device profiles](docs/device-profiles.md). A
  constant from upstream, another fork or another card is a hypothesis until it is measured on each
  card that it affects.
- Add a profile for a GPU model that has no built-in one: calibrate it at its default power limit
  ([Calibrating by hand](docs/device-profiles.md#calibrating-by-hand)) and add its row to
  [docs/gpus.md](docs/gpus.md).
- Memory budgets and defaults follow the free memory of the card and the host. They do not assume
  one card size: check the smallest card that the change affects.

### Best default

Users get the best configuration without flags. The default is the fastest lossless configuration
measured on the affected families, card classes and KV formats.

- A lossless change that wins on all of them becomes the default in its pull request, with the
  measurements.
- A change that wins on some and loses on others selects itself from measured conditions (device
  profile, request shape, free memory), or stays behind an option until it can.
- A lossy mode is never the default, except the KV format a release trained with: Inkling 2 stores
  its full-attention KV in MXFP8 ([Inkling 2](docs/inkling2.md#kv-cache)).

### Comparable measurements

Identify the baseline and candidate by repository and commit. Choose the baseline that
matches the claim, such as the fork before a fix or the upstream commit for a comparison
with NInfer-all. Label published upstream results separately from measurements on this fork.

- A speed claim covers every affected family and card class, and every KV format that each family
  supports, with at least one point each. One short run per configuration is enough when it
  separates the arms. Report the worst change and every regression next to the best case.
- Both arms of an A/B run on the same host with the same build options, artifact and inputs: the
  same prompt token ids, a unique nonce in each prompt so that the prefix cache cannot reuse a
  shared prefix, interleaved runs, and no other CPU or GPU load on the host.
- A comparison with another engine uses that engine's latest release with its fastest documented
  configuration, on the same host and weights. Record its version and each flag with the reason for
  it, and show its lossy modes as separate rows. A perplexity comparison with llama.cpp uses the
  same windows and KV type ([Perplexity](docs/perplexity.md)).

### Documentation describes the current state

- Describe current behavior. Keep development history, failed attempts, local paths
  and CI logs out of the product guides. Include test conditions with measurements.
  Put credits in [CONTRIBUTORS.md](CONTRIBUTORS.md).
- When the fork's features, defaults or examples change, update the
  [README](README.md#what-this-fork-adds). Link to upstream for general background.
- Update the applicable family guide, [CLI guide](docs/cli.md),
  [serving guide](docs/serving.md) and executable `--help` in the same change.
  For new artifacts, update the relevant model and [conversion guide](docs/weight-conversion.md).

### Tests and tooling

- A new kernel gets an independent FP32 or FP64 oracle test at real model shapes and route
  boundaries, for every schedule it can take, and one `compute-sanitizer` racecheck and synccheck
  run ([Op development](docs/maintainer/op-development.md)).
- Tests follow [tests/README.md](tests/README.md). A test that needs a real artifact is skipped when
  the artifact is absent.
- Product modes and tuning are command-line or serve options, or device-profile entries.
  Environment variables only force routes for diagnosis and A/B runs; a mode that users need is
  never an environment variable.
- Commit subjects follow Conventional Commits with lowercase types such as `feat`, `fix`, `perf`,
  `bench`, `test`, `build`, `refactor`, `docs` or `chore`.

## Engineering and verification

Read the active documentation governing the code being changed and preserve its ownership and
semantic contracts. In particular:

- validate exact transformations and formats with exact comparison;
- validate floating-point work against an independent mathematical oracle with a justified
  numerical criterion;
- verify the complete affected transition for stateful behavior;
- exercise relevant supported shapes and execution routes for CUDA changes;
- measure performance at the level being claimed; and
- keep externally observable implementation, schema tests, and documentation consistent.

Use the existing project workflows:

- [`tests/README.md`](tests/README.md) for test organization and commands;
- [`bench/README.md`](bench/README.md) for product and operator benchmarks; and
- [`docs/maintainer/op-development.md`](docs/maintainer/op-development.md) for numerical Op
  development and qualification.

Run the focused checks needed to establish the changed behavior and its material claims. Record the
exact commands and summarize the results. If a relevant check could not be run, state that
limitation and its consequence. Do not claim validation that was not performed.

### Router verification

Select the cases that exercise the changed behavior. Use simulated services to control
event order and memory limits. For claims about actual allocations, restoration or
inference, exercise the affected Engine with a real model on the target hardware.

| Change | Evidence |
| --- | --- |
| Admission and reservations | Test exact fits and shortages of one byte for each GPU, host RAM and pinned memory. Include pending growth and startup groups in different load orders. |
| Concurrent loads and eviction | Control the order of loads, wakes and drains. Make sure that reservations prevent excess allocation and that eligible waiters can proceed. |
| Active requests | Keep a request running during a competing load. Make sure that it finishes before its model releases memory. |
| Suspension and restoration | Exercise supported snapshot and weight sources. Compare retained state and output after resume. Test eviction while asleep. |
| Out-of-memory recovery | Force a load failure. Test the retry limit, errors for callers that share the attempt, release of reservations and the next request. |
| Serving and single-model behavior | Exercise the affected routes, status codes and metrics. Run the same workload in single-model mode when the change affects shared code. |
| Platform memory limits | Test Linux host and GPU limits and the local video memory and pin limits on Windows and WSL. Report which probes and platforms you exercised. |

## Contributor responsibility and AI assistance

The contributor is responsible for every submitted change, regardless of which tools were used to
produce it. Tool choice neither qualifies nor disqualifies a contribution.

The contributor must understand the complete diff, explain the design and its boundary conditions,
review generated output, perform the stated verification, and respond to technical review. Code
that the contributor cannot explain, validate, or maintain is not ready for submission. Maintainer
review is not a substitute for contributor debugging or engineering supervision.

For agent commits, follow the [orchestrator attribution rule](.agents/commits.md).
Preserve the original authors and their existing credits when importing upstream work.

## Pull request description

Use the [PR template](.github/pull_request_template.md). Describe the problem, scope,
design and affected contracts. Link the issue or discussion when one applies.

Include the exact commands and summarized results. For performance claims, include the
baseline, workload, hardware, toolchain and method. State which relevant tests you
could not run and how that limits your conclusions.

Choose the verification details relevant to your change:

| Change | Evidence to include |
|---|---|
| Bug fix | The trigger, expected behavior, and verification of the fix. |
| Recipe or conversion method | The source, target representation, conversion command, and which stages were actually verified: conversion, loading, or execution. |
| New Op or shape | Supported inputs, independent numerical verification, and relevant boundaries. Follow [Op development](docs/maintainer/op-development.md). |
| Performance tuning | Correctness evidence and measurements at the claimed scope on the cards it affects: an Op benchmark for an Op claim, a whole request for an end-to-end claim. A route or schedule change states which [device profiles](docs/device-profiles.md) it changes. |
| Runtime or interface change | Reproduction and verification of the affected behavior. |
| Documentation, build, or tooling | Checks relevant to the change, such as links, affected build targets, or tool invocations. |

## Review policy

The fork maintainer can close a substantial external contribution that skips the
[scope discussion](#when-to-discuss-a-change). The maintainer can also close a pull
request that combines unrelated work, exceeds the agreed scope or lacks evidence
for its claims. Contributors remain responsible for resolving problems with correctness,
ownership and resource lifetimes. The maintainer can use a separate implementation
to address a confirmed report.
