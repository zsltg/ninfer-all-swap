#pragma once

// GET /metrics in the Prometheus text format. The llamacpp:-prefixed series keep llama.cpp's
// --metrics names and meanings, so dashboards and autoscalers built against it read this server
// unchanged: computed prefill tokens (prefix-cache hits excluded) against prefill execution time,
// committed decode tokens against decode execution time. Both come from the Engine's live
// RuntimeStats, so rates advance during a long request instead of jumping at its completion. The
// ninfer:-prefixed series report what llama.cpp has no name for.

#include "core/gpu_telemetry.h"
#include "serve/generation_service.h"
#include "serve/load_report.h"
#include "serve/model_memory_report.h"

#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string>

namespace ninfer::serve {

struct RouterMetrics {
    std::uint64_t loads_total                = 0;
    std::uint64_t wakes_total                = 0;
    std::uint64_t load_failures_total        = 0;
    std::uint64_t memory_shortages_total     = 0;
    std::uint64_t room_timeouts_total        = 0;
    std::uint64_t suspensions_total          = 0;
    std::uint64_t evictions_total            = 0;
    std::uint64_t oom_recoveries_total       = 0;
    std::uint64_t cancelled_admissions_total = 0;
    std::uint64_t models_loaded              = 0;
    std::uint64_t models_sleeping            = 0;
    std::uint64_t models_loading             = 0;
    std::uint64_t pending_loads              = 0;
    std::uint64_t waiting_requests           = 0;
    std::map<int, std::uint64_t> reserved_vram_bytes;
    std::uint64_t reserved_ram_bytes         = 0;
    std::uint64_t reserved_pinned_bytes      = 0;
    RouterHistogramSnapshot swap_duration_seconds;
    RouterHistogramSnapshot admission_wait_seconds;
    std::map<EstimationErrorKey, RouterHistogramSnapshot> estimation_overestimate_bytes;
    std::map<EstimationErrorKey, RouterHistogramSnapshot> estimation_underestimate_bytes;
};

class ServeMetrics {
public:
    // Accumulates one completed request. Called from the request-done funnel, so every protocol
    // and both streaming modes count exactly once.
    void record_done(const GenerationOutcome& outcome);
    // Counts one accepted request that ended in an error instead of an outcome.
    void record_failure();
    // Counts one request refused before it reached the Engine (one per request_rejected event):
    // overload, an invalid or oversized prompt or media.
    void record_rejection();

    // `gpus` are the NVML readings of the process's devices (ninfer::read_gpu_telemetry()); a
    // field NVML did not read gives no sample. `router` adds router lifecycle series when set.
    [[nodiscard]] std::string render(const LoadCapacity& capacity, const LoadSample& sample,
                                     std::span<const ninfer::GpuReading> gpus = {},
                                     std::optional<RouterMetrics> router = std::nullopt) const;

private:
    mutable std::mutex mutex_;
    std::uint64_t requests_total_                = 0;
    std::uint64_t requests_failed_total_         = 0;
    std::uint64_t requests_rejected_total_       = 0;
    std::uint64_t prefix_cache_hit_tokens_total_ = 0;
    std::uint64_t draft_tokens_total_            = 0;
    std::uint64_t draft_accepted_tokens_total_   = 0;
    std::uint64_t bad_words_rewinds_total_        = 0;
    std::uint64_t bad_words_dropped_tokens_total_ = 0;
    double bad_words_rewind_seconds_total_        = 0.0;
};

} // namespace ninfer::serve
