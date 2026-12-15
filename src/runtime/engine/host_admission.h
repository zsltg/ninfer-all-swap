#pragma once

#include <cstdint>
#include <optional>

namespace ninfer::runtime {

// Pinned bytes are included in the total RAM bytes.
struct HostMemoryFootprint {
    std::uint64_t ram_bytes    = 0;
    std::uint64_t pinned_bytes = 0;
};

struct HostAdmissionBudget {
    // Free RAM from the live host memory probe.
    std::uint64_t live_free_ram_bytes = 0;
    // Commitments not yet reflected in the live RAM or pin samples.
    HostMemoryFootprint pending_unbacked;
    // RAM to keep free after admission.
    std::uint64_t headroom_bytes = 0;
    // Remaining pin allowance from the live probe, before pending pins. Empty when unknown.
    std::optional<std::uint64_t> pin_limit_bytes = std::nullopt;
};

enum class HostAdmissionFailure : std::uint8_t {
    None,
    Ram,
    PinnedMemory,
    InvalidFootprint,
};

struct HostAdmissionResult {
    HostAdmissionFailure failure = HostAdmissionFailure::None;

    [[nodiscard]] constexpr bool admitted() const noexcept {
        return failure == HostAdmissionFailure::None;
    }
};

// Measure free memory and pending claims at the same time. Pinned pages count against both
// total RAM and the optional pin limit. Only total RAM needs the general host reserve.
[[nodiscard]] constexpr HostAdmissionResult
assess_host_admission(const HostAdmissionBudget& budget,
                      const HostMemoryFootprint& additional_peak) noexcept {
    if (budget.pending_unbacked.pinned_bytes > budget.pending_unbacked.ram_bytes ||
        additional_peak.pinned_bytes > additional_peak.ram_bytes) {
        return {HostAdmissionFailure::InvalidFootprint};
    }

    std::uint64_t ram_remaining = budget.live_free_ram_bytes;
    if (budget.pending_unbacked.ram_bytes > ram_remaining) {
        return {HostAdmissionFailure::Ram};
    }
    ram_remaining -= budget.pending_unbacked.ram_bytes;
    if (budget.headroom_bytes > ram_remaining) { return {HostAdmissionFailure::Ram}; }
    ram_remaining -= budget.headroom_bytes;
    if (additional_peak.ram_bytes > ram_remaining) { return {HostAdmissionFailure::Ram}; }

    if (budget.pin_limit_bytes) {
        std::uint64_t pin_remaining = *budget.pin_limit_bytes;
        if (budget.pending_unbacked.pinned_bytes > pin_remaining) {
            return {HostAdmissionFailure::PinnedMemory};
        }
        pin_remaining -= budget.pending_unbacked.pinned_bytes;
        if (additional_peak.pinned_bytes > pin_remaining) {
            return {HostAdmissionFailure::PinnedMemory};
        }
    }

    return {};
}

} // namespace ninfer::runtime
