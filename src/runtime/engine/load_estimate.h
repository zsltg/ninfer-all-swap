#pragma once

// Cold artifact load estimation and live-Engine transition accounting (load, sleep, wake and
// unload). Pure host C++ with no CUDA dependency so every model family and budget boundary
// can be qualified directly on host.

#include "artifact/schema.h"
#include "ninfer/engine_options.h"
#include "ninfer/observability/resources.h"
#include "ninfer/observability/snapshot.h"

#include <optional>
#include <vector>

namespace ninfer::runtime {

// Build the cold-load TransitionMemoryEstimate from estimated per-device and host footprints.
[[nodiscard]] TransitionMemoryEstimate
build_load_transition(const std::vector<DeviceMemoryEstimate>& devices,
                      const HostMemoryEstimate& host);

// Build sleep, wake and unload TransitionMemoryEstimates from a live Engine's MemorySummary and
// ResidencyStatus. Wake accounts for the existing snapshot until restoration completes without
// charging that snapshot twice; sleep accounts for pre-reserved pinned snapshots vs newly
// allocated pageable snapshots.
[[nodiscard]] TransitionMemoryEstimate
build_sleep_transition(const MemorySummary& memory, const ResidencyStatus& residency,
                       std::uint64_t host_expert_bytes             = 0,
                       std::uint64_t host_ngram_bytes              = 0,
                       std::optional<ModelSuspendOptions> suspend  = std::nullopt,
                       std::optional<std::uint64_t> sequence_snapshot_bytes = std::nullopt);

[[nodiscard]] TransitionMemoryEstimate
build_wake_transition(const MemorySummary& memory, const ResidencyStatus& residency,
                      std::uint64_t host_expert_bytes              = 0,
                      std::uint64_t host_ngram_bytes               = 0,
                      std::optional<ModelSuspendOptions> suspend        = std::nullopt);

[[nodiscard]] TransitionMemoryEstimate
build_unload_transition(const MemorySummary& memory, const ResidencyStatus& residency,
                        std::uint64_t host_expert_bytes            = 0,
                        std::uint64_t host_ngram_bytes             = 0,
                        std::optional<ModelSuspendOptions> suspend      = std::nullopt);

// Estimate device and host memory requirements from normalized EngineOptions and an artifact's
// parsed directory without allocating GPU memory. Returns the resolved plan and its minimum
// requirements even when they exceed `budget` (`fits == false`).
[[nodiscard]] LoadMemoryEstimate
estimate_artifact_load(EngineOptions resolved_options, const artifact::Directory& directory,
                       std::optional<EngineMemoryBudget> budget       = std::nullopt,
                       bool devices_support_vmm                       = true,
                       std::vector<std::uint64_t> device_vmm_granules = {});

} // namespace ninfer::runtime
