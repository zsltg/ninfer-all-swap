#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::serve {

struct RouterHistogramSnapshot {
    std::vector<double> bucket_bounds;
    std::vector<std::uint64_t> bucket_counts; // cumulative, same length as bucket_bounds
    std::uint64_t count = 0;
    double sum          = 0.0;
};

struct EstimationErrorKey {
    std::string resource; // "vram", "ram", "pinned"
    std::string phase;    // "load", "wake"
    auto operator<=>(const EstimationErrorKey&) const = default;
};

struct MemoryFootprintView {
    std::map<int, std::optional<std::uint64_t>> devices;
    std::optional<std::uint64_t> ram_bytes;
    std::optional<std::uint64_t> pinned_bytes;

    [[nodiscard]] bool empty() const noexcept {
        return devices.empty() && !ram_bytes.has_value() && !pinned_bytes.has_value();
    }
};

struct ModelMemoryReport {
    bool populated = false;
    // Smallest valid configuration under explicit settings (excluding elastic bytes).
    MemoryFootprintView minimum;
    // Preferred steady configuration before reducing optional allocations.
    MemoryFootprintView preferred;
    // Transient load and wake peaks, separate from steady use.
    MemoryFootprintView load_peak;
    MemoryFootprintView wake_peak;
    // Observed current physical backing (null when unavailable, 0 when measured zero).
    MemoryFootprintView effective;
    // Guaranteed capacity the Engine can grow into during execution.
    MemoryFootprintView guaranteed;
    // Memory retained while asleep, separating predictions from observations.
    MemoryFootprintView suspended_predicted;
    MemoryFootprintView suspended_observed;
    // Last admission blocker when a resource shortage prevented loading or waking.
    std::string blocked_resource;
    std::uint64_t blocked_missing_bytes = 0;
};

// The running startup phase of a model while it loads, and optional byte counters inside it.
struct ModelLoadingProgress {
    std::string phase;
    bool has_counter      = false;
    std::uint64_t current = 0;
    std::uint64_t total   = 0;
    std::string unit;
};

} // namespace ninfer::serve
