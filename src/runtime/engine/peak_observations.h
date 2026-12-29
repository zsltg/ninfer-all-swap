#pragma once

// Process-local peak memory observations used to raise underestimated requirements after a real
// load or execution. Never persisted to disk, never caches free memory, and never lowers a
// guaranteed peak. Excludes one-time CUDA context initialization on a GPU so the first model to
// touch a device is not permanently overcharged on later reloads.

#include "ninfer/engine_options.h"
#include "runtime/engine/load_estimate.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace ninfer::runtime {

struct PeakObservationKey {
    std::string artifact_path;
    std::string architecture;
    std::string loop_adapter;
    bool enable_vision              = false;
    VisionResidency vision_residency = VisionResidency::Resident;
    SpeculativeBackend speculative  = SpeculativeBackend::None;
    std::uint32_t draft_tokens      = 0;
    bool ngram_disabled             = false;
    NgramResidency ngram_residency  = NgramResidency::Disk;
    std::uint32_t max_context       = 0;
    std::uint32_t max_concurrency   = 0;
    KvCacheStorage kv_cache         = KvCacheStorage::BFloat16;
    KvCapacityMode kv_mode          = KvCapacityMode::Automatic;
    std::uint32_t kv_explicit_tokens = 0;
    std::uint32_t kv_recall_tokens  = 0;
    std::optional<std::uint64_t> expert_cache_bytes;
    std::optional<std::size_t> host_cache_budget_bytes;
    bool multi_model_sizing         = false;
    ExpertResidency expert_residency = ExpertResidency::Device;
    std::vector<int> devices;
    bool tensor_parallel            = false;
    std::vector<std::uint32_t> stage_layers;
    bool suspend_enabled            = false;
    SuspendSnapshotMemory suspend_snapshot = SuspendSnapshotMemory::Pageable;
    SuspendWeightSource suspend_weights    = SuspendWeightSource::Artifact;
    bool host_snapshots             = false;
    bool shared_streamed_kv         = false;
    bool shared_sparse_kv           = false;

    auto operator<=>(const PeakObservationKey&) const = default;
};

struct PeakObservation {
    std::map<int, std::uint64_t> device_peak_bytes;
    std::uint64_t host_ram_peak_bytes    = 0;
    std::uint64_t host_pinned_peak_bytes = 0;
};

[[nodiscard]] inline PeakObservationKey
make_peak_observation_key(const LoadMemoryEstimate& estimate) {
    const EngineOptions& o = estimate.resolved_options;
    PeakObservationKey key;
    key.artifact_path           = o.artifact_path.string();
    key.architecture            = estimate.architecture;
    key.loop_adapter            = o.loop_depth.adapter.string();
    key.enable_vision           = o.enable_vision;
    key.vision_residency        = o.vision_residency;
    key.speculative             = o.speculative.backend;
    key.draft_tokens            = o.speculative.draft_tokens;
    key.ngram_disabled          = o.ngram_table.disabled;
    key.ngram_residency         = o.ngram_table.residency;
    key.max_context             = o.max_context;
    key.max_concurrency         = o.max_concurrency;
    key.kv_cache                = o.kv_cache;
    key.kv_mode                 = o.kv_capacity.mode;
    key.kv_explicit_tokens      = o.kv_capacity.explicit_tokens;
    key.kv_recall_tokens        = o.kv_recall.tokens;
    key.expert_cache_bytes      = o.expert_cache_bytes;
    key.host_cache_budget_bytes = o.context_cache.host_cache_budget_bytes;
    key.multi_model_sizing      = o.memory_budget && o.memory_budget->multi_model_sizing;
    key.expert_residency        = o.expert_residency;
    key.devices = o.devices.empty() ? std::vector<int>{o.device} : o.devices;
    key.tensor_parallel         = o.tensor_parallel;
    key.stage_layers            = o.stage_layers;
    key.suspend_enabled         = o.suspend.enabled;
    key.suspend_snapshot        = o.suspend.snapshot_memory;
    key.suspend_weights         = o.suspend.weights;
    key.host_snapshots          = estimate.host_snapshots;
    key.shared_streamed_kv      = estimate.shared_streamed_kv;
    key.shared_sparse_kv        = estimate.shared_sparse_kv;
    return key;
}

class PeakObservationCache {
public:
    // Record observed peaks for `key`. For any GPU ordinal listed in `first_context_init_devices`
    // (or whose measured one-time context overhead is given in `context_init_overhead_bytes`),
    // subtract that one-time CUDA context overhead before updating the per-model device peak.
    // A lower observation never reduces an already recorded peak.
    void record(const PeakObservationKey& key, const PeakObservation& observed,
                const std::map<int, std::uint64_t>& context_init_overhead_bytes = {}) {
        if (key.artifact_path.empty()) { return; }
        std::lock_guard lock(mutex_);
        PeakObservation& entry = entries_[key];
        for (const auto& [device, bytes] : observed.device_peak_bytes) {
            std::uint64_t adjusted = bytes;
            const auto overhead    = context_init_overhead_bytes.find(device);
            if (overhead != context_init_overhead_bytes.end()) {
                adjusted = adjusted > overhead->second ? adjusted - overhead->second : 0ULL;
            }
            auto& slot = entry.device_peak_bytes[device];
            slot       = std::max(slot, adjusted);
        }
        entry.host_ram_peak_bytes =
            std::max(entry.host_ram_peak_bytes, observed.host_ram_peak_bytes);
        entry.host_pinned_peak_bytes =
            std::max(entry.host_pinned_peak_bytes, observed.host_pinned_peak_bytes);
    }

    // Mark a GPU as having completed its one-time CUDA context initialization in this process.
    // Returns true on the first call for that device (so the caller knows this load paid the
    // one-time context cost), false on subsequent loads.
    [[nodiscard]] bool mark_device_context_initialized(int device) {
        std::lock_guard lock(mutex_);
        return initialized_devices_.insert(device).second;
    }

    [[nodiscard]] std::optional<PeakObservation> find(const PeakObservationKey& key) const {
        if (key.artifact_path.empty()) { return std::nullopt; }
        std::lock_guard lock(mutex_);
        const auto found = entries_.find(key);
        if (found == entries_.end()) { return std::nullopt; }
        return found->second;
    }

    // Raise underestimated requirements in `estimate` from in-process observations.
    // Never lowers a guaranteed peak. Rebuilds `estimate.load_transition` if any peak rose.
    void apply(LoadMemoryEstimate& estimate) const {
        const auto found = find(make_peak_observation_key(estimate));
        if (!found) { return; }
        bool raised = false;
        for (DeviceMemoryEstimate& dev : estimate.devices) {
            const auto obs = found->device_peak_bytes.find(dev.device);
            if (obs != found->device_peak_bytes.end()) {
                if (obs->second > dev.steady_bytes) {
                    dev.steady_bytes = obs->second;
                    raised           = true;
                }
                if (obs->second > dev.peak_bytes) {
                    dev.peak_bytes = obs->second;
                    raised         = true;
                }
                dev.transient_peak_bytes =
                    dev.peak_bytes > dev.steady_bytes ? dev.peak_bytes - dev.steady_bytes : 0ULL;
            }
        }
        if (found->host_ram_peak_bytes > estimate.host.steady_ram_bytes) {
            estimate.host.steady_ram_bytes = found->host_ram_peak_bytes;
            raised                         = true;
        }
        if (found->host_ram_peak_bytes > estimate.host.peak_ram_bytes) {
            estimate.host.peak_ram_bytes = found->host_ram_peak_bytes;
            raised                       = true;
        }
        if (found->host_pinned_peak_bytes > estimate.host.steady_pinned_bytes) {
            estimate.host.steady_pinned_bytes = found->host_pinned_peak_bytes;
            if (estimate.host.steady_pinned_bytes > estimate.host.steady_ram_bytes) {
                estimate.host.steady_ram_bytes = estimate.host.steady_pinned_bytes;
            }
            raised = true;
        }
        if (found->host_pinned_peak_bytes > estimate.host.peak_pinned_bytes) {
            estimate.host.peak_pinned_bytes = found->host_pinned_peak_bytes;
            if (estimate.host.peak_pinned_bytes > estimate.host.peak_ram_bytes) {
                estimate.host.peak_ram_bytes = estimate.host.peak_pinned_bytes;
            }
            raised = true;
        }
        if (raised) {
            estimate.load_transition = build_load_transition(estimate.devices, estimate.host);
        }
    }

    void clear() {
        std::lock_guard lock(mutex_);
        entries_.clear();
        initialized_devices_.clear();
    }

private:
    mutable std::mutex mutex_;
    std::map<PeakObservationKey, PeakObservation> entries_;
    std::set<int> initialized_devices_;
};

} // namespace ninfer::runtime
