#pragma once

// Unified per-GPU VRAM and host RAM admission accounting shared by Engine estimation and
// router admission. Pure C++ with no CUDA dependency so every boundary tests directly on host.

#include "ninfer/engine_options.h"
#include "runtime/engine/host_admission.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::runtime {

// Default reserves owned by the router when no explicit override or larger participating model
// headroom applies (1 GiB per GPU and 3 GiB of host RAM).
inline constexpr std::uint64_t kDefaultRouterDeviceHeadroomBytes = std::uint64_t{1} << 30;
inline constexpr std::uint64_t kDefaultRouterHostHeadroomBytes   = std::uint64_t{3} << 30;

// Limit free VRAM on Windows and WSL to the smaller of CUDA free bytes and the remaining local
// video memory budget (budget - usage, clamped to zero). Shared host RAM never counts as dedicated
// VRAM. When the OS local video memory budget is unavailable, return CUDA free bytes unchanged.
[[nodiscard]] constexpr std::uint64_t
effective_device_free_bytes(std::uint64_t cuda_free_bytes,
                            std::optional<std::uint64_t> local_budget_bytes,
                            std::optional<std::uint64_t> local_usage_bytes) noexcept {
    if (!local_budget_bytes || !local_usage_bytes) { return cuda_free_bytes; }
    const std::uint64_t remaining =
        *local_budget_bytes > *local_usage_bytes ? *local_budget_bytes - *local_usage_bytes : 0ULL;
    return std::min(cuda_free_bytes, remaining);
}

// Compute the single effective reserve applied once across participating models: the larger of
// the router reserve (or Engine default when unset) and the largest explicit headroom among
// participating models.
[[nodiscard]] constexpr std::uint64_t
effective_headroom_bytes(std::optional<std::uint64_t> router_reserve_bytes,
                         std::uint64_t default_reserve_bytes,
                         std::uint64_t max_participating_model_headroom_bytes = 0) noexcept {
    const std::uint64_t base = router_reserve_bytes.value_or(default_reserve_bytes);
    return std::max(base, max_participating_model_headroom_bytes);
}

// Charge the unbacked portion of a resident Engine's guaranteed peak (peak - current_backing,
// clamped to zero). Callers read current_backing before probing live memory so any concurrent
// allocation race briefly over-counts usage instead of opening an under-counted gap.
[[nodiscard]] constexpr std::uint64_t
unbacked_commitment_bytes(std::uint64_t guaranteed_peak_bytes,
                          std::uint64_t current_backing_bytes) noexcept {
    return guaranteed_peak_bytes > current_backing_bytes
               ? guaranteed_peak_bytes - current_backing_bytes
               : 0ULL;
}

struct DeviceAdmissionBudget {
    int device = 0;
    // Effective free VRAM from the live device probe. Empty when free VRAM cannot be determined.
    std::optional<std::uint64_t> live_free_bytes = std::nullopt;
    // Unbacked commitments of resident Engines and active reservations on this GPU.
    std::uint64_t pending_unbacked_bytes = 0;
    // Effective reserve to keep free on this GPU after admission, subtracted once.
    std::uint64_t headroom_bytes = 0;
};

struct DeviceMemoryDemand {
    int device                        = 0;
    std::uint64_t additional_peak_bytes = 0;
};

enum class DeviceAdmissionFailure : std::uint8_t {
    None,
    Vram,
    VramUnavailable,
};

struct DeviceAdmissionResult {
    DeviceAdmissionFailure failure = DeviceAdmissionFailure::None;
    int device                     = 0;
    std::uint64_t available_bytes  = 0;
    std::uint64_t required_bytes   = 0;

    [[nodiscard]] constexpr bool admitted() const noexcept {
        return failure == DeviceAdmissionFailure::None;
    }
};

// Remaining usable bytes on one device after subtracting pending commitments and headroom.
// Returns nullopt when the live device probe is unavailable.
[[nodiscard]] constexpr std::optional<std::uint64_t>
usable_device_bytes(const DeviceAdmissionBudget& budget) noexcept {
    if (!budget.live_free_bytes) { return std::nullopt; }
    std::uint64_t remaining = *budget.live_free_bytes;
    if (budget.pending_unbacked_bytes >= remaining) { return 0ULL; }
    remaining -= budget.pending_unbacked_bytes;
    if (budget.headroom_bytes >= remaining) { return 0ULL; }
    return remaining - budget.headroom_bytes;
}

// Remaining usable host RAM bytes after subtracting pending commitments and headroom.
// Returns nullopt when the live RAM probe is unavailable.
[[nodiscard]] constexpr std::optional<std::uint64_t>
usable_host_ram_bytes(const HostAdmissionBudget& budget) noexcept {
    if (!budget.live_free_ram_bytes) { return std::nullopt; }
    std::uint64_t remaining = *budget.live_free_ram_bytes;
    if (budget.pending_unbacked.ram_bytes >= remaining) { return 0ULL; }
    remaining -= budget.pending_unbacked.ram_bytes;
    if (budget.headroom_bytes >= remaining) { return 0ULL; }
    return remaining - budget.headroom_bytes;
}

// Remaining usable pinned host bytes after subtracting pending pins and pin headroom.
// Returns nullopt when the platform reports no pin limit.
[[nodiscard]] constexpr std::optional<std::uint64_t>
usable_host_pinned_bytes(const HostAdmissionBudget& budget) noexcept {
    if (!budget.pin_limit_bytes) { return std::nullopt; }
    std::uint64_t remaining = *budget.pin_limit_bytes;
    if (budget.pending_unbacked.pinned_bytes >= remaining) { return 0ULL; }
    remaining -= budget.pending_unbacked.pinned_bytes;
    if (budget.pin_headroom_bytes >= remaining) { return 0ULL; }
    return remaining - budget.pin_headroom_bytes;
}

[[nodiscard]] constexpr DeviceAdmissionResult
assess_device_admission(const DeviceAdmissionBudget& budget,
                        std::uint64_t additional_peak_bytes) noexcept {
    const std::optional<std::uint64_t> usable = usable_device_bytes(budget);
    if (!usable) {
        return {.failure        = DeviceAdmissionFailure::VramUnavailable,
                .device         = budget.device,
                .available_bytes = 0,
                .required_bytes = additional_peak_bytes};
    }
    if (additional_peak_bytes > *usable) {
        return {.failure        = DeviceAdmissionFailure::Vram,
                .device         = budget.device,
                .available_bytes = *usable,
                .required_bytes = additional_peak_bytes};
    }
    return {.failure        = DeviceAdmissionFailure::None,
            .device         = budget.device,
            .available_bytes = *usable,
            .required_bytes = additional_peak_bytes};
}

enum class MemoryAdmissionFailure : std::uint8_t {
    None,
    Vram,
    VramUnavailable,
    Ram,
    RamUnavailable,
    PinnedMemory,
    InvalidFootprint,
};

struct MemoryAdmissionResult {
    MemoryAdmissionFailure failure = MemoryAdmissionFailure::None;
    std::optional<int> device      = std::nullopt;
    std::uint64_t available_bytes  = 0;
    std::uint64_t required_bytes   = 0;

    [[nodiscard]] constexpr bool admitted() const noexcept {
        return failure == MemoryAdmissionFailure::None;
    }
};

// Assess every target GPU and host RAM / pin limit together. Returns the first limiting
// resource (missing probe or capacity shortfall) with its device ordinal and byte counts.
[[nodiscard]] inline MemoryAdmissionResult
assess_memory_admission(std::span<const DeviceAdmissionBudget> device_budgets,
                        const HostAdmissionBudget& host_budget,
                        std::span<const DeviceMemoryDemand> device_demands,
                        const HostMemoryFootprint& host_demand) noexcept {
    for (const DeviceMemoryDemand& demand : device_demands) {
        const auto found = std::find_if(
            device_budgets.begin(), device_budgets.end(),
            [&](const DeviceAdmissionBudget& budget) { return budget.device == demand.device; });
        if (found == device_budgets.end()) {
            return {.failure        = MemoryAdmissionFailure::VramUnavailable,
                    .device         = demand.device,
                    .available_bytes = 0,
                    .required_bytes = demand.additional_peak_bytes};
        }
        const DeviceAdmissionResult dev =
            assess_device_admission(*found, demand.additional_peak_bytes);
        if (!dev.admitted()) {
            return {.failure        = dev.failure == DeviceAdmissionFailure::VramUnavailable
                                          ? MemoryAdmissionFailure::VramUnavailable
                                          : MemoryAdmissionFailure::Vram,
                    .device         = dev.device,
                    .available_bytes = dev.available_bytes,
                    .required_bytes = dev.required_bytes};
        }
    }

    const HostAdmissionResult host = assess_host_admission(host_budget, host_demand);
    if (!host.admitted()) {
        MemoryAdmissionFailure reason = MemoryAdmissionFailure::Ram;
        switch (host.failure) {
        case HostAdmissionFailure::None:
            reason = MemoryAdmissionFailure::None;
            break;
        case HostAdmissionFailure::Ram:
            reason = MemoryAdmissionFailure::Ram;
            break;
        case HostAdmissionFailure::RamUnavailable:
            reason = MemoryAdmissionFailure::RamUnavailable;
            break;
        case HostAdmissionFailure::PinnedMemory:
            reason = MemoryAdmissionFailure::PinnedMemory;
            break;
        case HostAdmissionFailure::InvalidFootprint:
            reason = MemoryAdmissionFailure::InvalidFootprint;
            break;
        }
        return {.failure        = reason,
                .device         = std::nullopt,
                .available_bytes = host.available_bytes,
                .required_bytes = host.required_bytes};
    }

    return {};
}

// Convert live host and per-device admission budgets (already reflecting headroom once and
// pending commitments) into an EngineMemoryBudget passed to Engine::estimate_load and
// EngineOptions::memory_budget.
[[nodiscard]] inline EngineMemoryBudget
build_engine_memory_budget(std::span<const DeviceAdmissionBudget> device_budgets,
                           const HostAdmissionBudget& host_budget,
                           bool multi_model_sizing) {
    EngineMemoryBudget out;
    out.host_ram_bytes     = usable_host_ram_bytes(host_budget);
    out.host_pinned_bytes  = usable_host_pinned_bytes(host_budget);
    out.multi_model_sizing = multi_model_sizing;
    out.devices.reserve(device_budgets.size());
    for (const DeviceAdmissionBudget& budget : device_budgets) {
        if (const auto usable = usable_device_bytes(budget)) {
            out.devices.push_back({.device = budget.device, .budget_bytes = *usable});
        }
    }
    return out;
}

// Clamp each rank's measured free VRAM to the per-device ceiling in `memory_budget`.
// When several ranks share one CUDA device, divide that device's ceiling evenly across them.
[[nodiscard]] inline std::vector<std::uint64_t>
clamp_rank_free_bytes(std::span<const std::uint64_t> free_bytes,
                      std::span<const int> rank_devices,
                      const std::optional<EngineMemoryBudget>& memory_budget) {
    std::vector<std::uint64_t> out(free_bytes.begin(), free_bytes.end());
    if (!memory_budget || memory_budget->devices.empty()) { return out; }
    const std::size_t count = std::min(out.size(), rank_devices.size());
    for (std::size_t rank = 0; rank < count; ++rank) {
        const int dev = rank_devices[rank];
        const auto it = std::find_if(
            memory_budget->devices.begin(), memory_budget->devices.end(),
            [dev](const DeviceMemoryCeiling& c) { return c.device == dev; });
        if (it == memory_budget->devices.end()) { continue; }
        std::size_t sharing = 0;
        for (std::size_t other = 0; other < count; ++other) {
            if (rank_devices[other] == dev) { ++sharing; }
        }
        const std::uint64_t cap = sharing > 0 ? it->budget_bytes / sharing : it->budget_bytes;
        out[rank]               = std::min(out[rank], cap);
    }
    return out;
}

} // namespace ninfer::runtime
