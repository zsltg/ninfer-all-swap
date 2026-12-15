#pragma once

// Lock-free per-device and host backing counters with consistent-snapshot sampling.
// Workers bracket each allocation or release in a ChangeScope (incrementing in_flight_ and
// epoch_ before touching CUDA/host memory and updating backing counters inside the scope).
// The registry sampler checks (in_flight == 0 && epoch_before == epoch_after) around
// sampling backing and probing live free memory, retrying up to a small bound and falling
// back conservatively to backing = 0 (charging the full guaranteed peak) under continuous
// churn. This prevents under-counted gaps during growth, shrink and rapid grow/shrink ABA.

#include "ninfer/engine_options.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace ninfer::runtime {

class BackingTracker {
public:
    class ChangeScope {
    public:
        explicit ChangeScope(BackingTracker& tracker) noexcept : tracker_(&tracker) {
            tracker_->in_flight_.fetch_add(1, std::memory_order_acq_rel);
            tracker_->epoch_.fetch_add(1, std::memory_order_acq_rel);
        }

        ~ChangeScope() {
            if (tracker_ != nullptr) {
                tracker_->epoch_.fetch_add(1, std::memory_order_release);
                tracker_->in_flight_.fetch_sub(1, std::memory_order_release);
            }
        }

        ChangeScope(const ChangeScope&)            = delete;
        ChangeScope& operator=(const ChangeScope&) = delete;

    private:
        BackingTracker* tracker_ = nullptr;
    };

    struct SampleToken {
        std::uint64_t epoch     = 0;
        std::uint64_t in_flight = 0;
    };

    BackingTracker() = default;

    explicit BackingTracker(const std::vector<int>& devices) {
        devices_.reserve(devices.size());
        for (const int ordinal : devices) {
            devices_.push_back({ordinal, std::make_unique<std::atomic<std::uint64_t>>(0)});
        }
    }

    [[nodiscard]] ChangeScope begin_change() noexcept { return ChangeScope(*this); }

    [[nodiscard]] SampleToken begin_sample() const noexcept {
        const std::uint64_t in_flight = in_flight_.load(std::memory_order_acquire);
        const std::uint64_t epoch     = epoch_.load(std::memory_order_acquire);
        return {.epoch = epoch, .in_flight = in_flight};
    }

    [[nodiscard]] bool sample_consistent(SampleToken before) const noexcept {
        if (before.in_flight != 0) { return false; }
        const std::uint64_t epoch_after     = epoch_.load(std::memory_order_acquire);
        const std::uint64_t in_flight_after = in_flight_.load(std::memory_order_acquire);
        return in_flight_after == 0 && epoch_after == before.epoch;
    }

    void note_device_allocated(int device, std::uint64_t bytes) noexcept {
        if (auto* counter = find_device(device)) {
            counter->fetch_add(bytes, std::memory_order_release);
        }
    }

    void note_device_releasing(int device, std::uint64_t bytes) noexcept {
        if (auto* counter = find_device(device)) { saturating_sub(*counter, bytes); }
    }

    void set_device_backing(int device, std::uint64_t bytes) noexcept {
        if (auto* counter = find_device(device)) {
            counter->store(bytes, std::memory_order_release);
        }
    }

    void note_host_allocated(std::uint64_t ram_bytes, std::uint64_t pinned_bytes) noexcept {
        if (ram_bytes != 0) { ram_bytes_.fetch_add(ram_bytes, std::memory_order_release); }
        if (pinned_bytes != 0) { pinned_bytes_.fetch_add(pinned_bytes, std::memory_order_release); }
    }

    void note_host_releasing(std::uint64_t ram_bytes, std::uint64_t pinned_bytes) noexcept {
        if (ram_bytes != 0) { saturating_sub(ram_bytes_, ram_bytes); }
        if (pinned_bytes != 0) { saturating_sub(pinned_bytes_, pinned_bytes); }
    }

    void set_host_backing(std::uint64_t ram_bytes, std::uint64_t pinned_bytes) noexcept {
        ram_bytes_.store(ram_bytes, std::memory_order_release);
        pinned_bytes_.store(pinned_bytes, std::memory_order_release);
    }

    [[nodiscard]] std::uint64_t sample_device(int device) const noexcept {
        if (const auto* counter = find_device(device)) {
            return counter->load(std::memory_order_acquire);
        }
        return 0;
    }

    [[nodiscard]] std::vector<DeviceMemoryCeiling> sample_devices() const {
        std::vector<DeviceMemoryCeiling> out;
        out.reserve(devices_.size());
        for (const auto& [ordinal, counter] : devices_) {
            out.push_back(
                {.device = ordinal, .budget_bytes = counter->load(std::memory_order_acquire)});
        }
        return out;
    }

    [[nodiscard]] std::uint64_t sample_ram() const noexcept {
        return ram_bytes_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::uint64_t sample_pinned() const noexcept {
        return pinned_bytes_.load(std::memory_order_acquire);
    }

private:
    static void saturating_sub(std::atomic<std::uint64_t>& counter, std::uint64_t bytes) noexcept {
        std::uint64_t current = counter.load(std::memory_order_acquire);
        for (;;) {
            const std::uint64_t next = current > bytes ? current - bytes : 0ULL;
            if (counter.compare_exchange_weak(current, next, std::memory_order_acq_rel,
                                              std::memory_order_acquire)) {
                return;
            }
        }
    }

    [[nodiscard]] std::atomic<std::uint64_t>* find_device(int device) const noexcept {
        for (const auto& [ordinal, counter] : devices_) {
            if (ordinal == device) { return counter.get(); }
        }
        return nullptr;
    }

    std::vector<std::pair<int, std::unique_ptr<std::atomic<std::uint64_t>>>> devices_;
    std::atomic<std::uint64_t> ram_bytes_{0};
    std::atomic<std::uint64_t> pinned_bytes_{0};
    std::atomic<std::uint64_t> in_flight_{0};
    std::atomic<std::uint64_t> epoch_{0};
};

} // namespace ninfer::runtime
