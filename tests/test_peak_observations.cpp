#include "runtime/engine/backing_tracker.h"
#include "runtime/engine/memory_budget.h"
#include "runtime/engine/peak_observations.h"

#include <atomic>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::runtime;

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

int failures = 0;

void expect(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void test_backing_tracker_ordering_invariant() {
    // Simulate concurrent growth, shrink and rapid ABA cycles:
    //   Each allocation/release runs inside tracker.begin_change().
    //   The sampler retries until sample_consistent() holds, or falls back conservatively
    //   to backing = 0 (charging full peak) under continuous churn.
    // The computed net available bytes (live_free - unbacked(peak, backing)) must NEVER exceed
    // the true steady available bytes (initial_free - peak).
    constexpr std::uint64_t kInitialFree = 16 * kGiB;
    constexpr std::uint64_t kPeak        = 6 * kGiB;
    constexpr std::uint64_t kTrueNet     = kInitialFree - kPeak;

    std::atomic<std::uint64_t> live_free{kInitialFree};
    BackingTracker tracker({0});
    std::atomic<bool> done{false};
    std::atomic<bool> undercounted{false};

    std::thread worker([&] {
        for (int round = 0; round < 5000; ++round) {
            {
                auto scope = tracker.begin_change();
                live_free.fetch_sub(2 * kGiB, std::memory_order_release);
                tracker.note_device_allocated(0, 2 * kGiB);
            }
            {
                auto scope = tracker.begin_change();
                tracker.note_device_releasing(0, 2 * kGiB);
                live_free.fetch_add(2 * kGiB, std::memory_order_release);
            }
        }
        done.store(true, std::memory_order_release);
    });

    while (!done.load(std::memory_order_acquire)) {
        std::uint64_t backing = 0;
        std::uint64_t free    = 0;
        bool consistent       = false;
        for (int attempt = 0; attempt < 4; ++attempt) {
            const auto token = tracker.begin_sample();
            backing          = tracker.sample_device(0);
            free             = live_free.load(std::memory_order_acquire);
            if (tracker.sample_consistent(token)) {
                consistent = true;
                break;
            }
        }
        if (!consistent) {
            // Conservative fallback: charge full peak when allocation is in flight.
            backing = 0;
            free    = live_free.load(std::memory_order_acquire);
        }
        const std::uint64_t unbacked        = unbacked_commitment_bytes(kPeak, backing);
        const std::uint64_t effective_avail = free > unbacked ? free - unbacked : 0ULL;
        if (effective_avail > kTrueNet) { undercounted.store(true, std::memory_order_relaxed); }
    }
    worker.join();

    expect(!undercounted.load(),
           "consistent backing sampling never opens an under-counted free-memory gap");
    expect(tracker.sample_device(0) == 0 && live_free.load() == kInitialFree,
           "backing and live free return to baseline after balanced allocations");

    // Saturating release never underflows.
    tracker.note_device_releasing(0, 100);
    expect(tracker.sample_device(0) == 0, "saturating device release clamps to zero");
    tracker.note_host_allocated(4 * kGiB, 2 * kGiB);
    tracker.note_host_releasing(5 * kGiB, 3 * kGiB);
    expect(tracker.sample_ram() == 0 && tracker.sample_pinned() == 0,
           "saturating host release clamps to zero");
}

void test_peak_observation_cache() {
    artifact::Directory dir;
    artifact::Component text;
    text.config = artifact::Json{
        {"architectures", artifact::Json::array({"Qwen4ExpForCausalLM"})},
        {"num_hidden_layers", 32},
        {"num_key_value_heads", 4},
        {"head_dim", 128},
        {"hidden_size", 2048},
    };
    dir.components.emplace("text", std::move(text));
    dir.objects.push_back(artifact::TensorObject{.id = "model.layers.0.attn.q", .bytes = 4 * kGiB});

    EngineOptions opts;
    opts.artifact_path = "/models/qwen4.ninfer";
    opts.device        = 0;
    opts.max_context   = 8192;
    opts.max_concurrency = 2;

    LoadMemoryEstimate base = estimate_artifact_load(opts, dir);
    const std::uint64_t initial_peak = base.devices[0].peak_bytes;

    PeakObservationCache cache;
    expect(cache.mark_device_context_initialized(0),
           "first device context initialization returns true");
    expect(!cache.mark_device_context_initialized(0),
           "subsequent checks on the same device return false");

    // Subtract 512 MiB of one-time CUDA context overhead from the first model's observed peak.
    const auto key = make_peak_observation_key(base);
    PeakObservation first_obs;
    first_obs.device_peak_bytes[0]   = initial_peak + 900 * kMiB;
    first_obs.host_ram_peak_bytes    = base.host.peak_ram_bytes + 256 * kMiB;
    first_obs.host_pinned_peak_bytes = base.host.peak_pinned_bytes + 128 * kMiB;
    cache.record(key, first_obs, {{0, 512 * kMiB}});

    // Lower observation must never reduce a previously recorded peak or guaranteed estimate.
    PeakObservation low_obs;
    low_obs.device_peak_bytes[0] = initial_peak / 2;
    low_obs.host_ram_peak_bytes  = 1 * kMiB;
    cache.record(key, low_obs);

    LoadMemoryEstimate adjusted = base;
    cache.apply(adjusted);
    expect(adjusted.devices[0].peak_bytes == initial_peak + 388 * kMiB &&
               adjusted.devices[0].steady_bytes == initial_peak + 388 * kMiB,
           "peak observation raises both peak and steady estimates after excluding CUDA context overhead");
    expect(adjusted.host.peak_ram_bytes == base.host.peak_ram_bytes + 256 * kMiB &&
               adjusted.host.steady_ram_bytes == base.host.peak_ram_bytes + 256 * kMiB &&
               adjusted.host.peak_pinned_bytes == base.host.peak_pinned_bytes + 128 * kMiB &&
               adjusted.host.steady_pinned_bytes == base.host.peak_pinned_bytes + 128 * kMiB,
           "peak observation raises host RAM and pinned steady and peak estimates");
    expect(adjusted.load_transition.additional_peak_devices[0].budget_bytes ==
               adjusted.devices[0].peak_bytes,
           "load_transition reflects raised peak observation");

    // Different sharing mode produces a distinct observation key.
    LoadMemoryEstimate shared = base;
    shared.shared_sparse_kv   = true;
    cache.apply(shared);
    expect(shared.devices[0].peak_bytes == initial_peak,
           "resolved Qwen4 sharing mode is part of the peak observation key");

    // Different --kv-recall token count produces a distinct observation key.
    LoadMemoryEstimate recall_est          = base;
    recall_est.resolved_options.kv_recall.tokens = 4096;
    cache.apply(recall_est);
    expect(recall_est.devices[0].peak_bytes == initial_peak,
           "kv_recall.tokens is part of the peak observation key");
}

} // namespace

int main() {
    test_backing_tracker_ordering_invariant();
    test_peak_observation_cache();
    if (failures == 0) { std::cout << "backing tracker and peak observation tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
