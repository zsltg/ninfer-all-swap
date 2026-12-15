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
    // Free RAM from the live host memory probe. Empty when the platform cannot report it.
    std::optional<std::uint64_t> live_free_ram_bytes = std::nullopt;
    // Commitments not yet reflected in the live RAM or pin samples.
    HostMemoryFootprint pending_unbacked;
    // General host RAM to keep free after admission.
    std::uint64_t headroom_bytes = 0;
    // Pinned host memory margin to keep free under pin_limit_bytes, separate from pending claims.
    std::uint64_t pin_headroom_bytes = 0;
    // Remaining pin allowance from the live probe, before pending pins. Empty when unknown.
    std::optional<std::uint64_t> pin_limit_bytes = std::nullopt;
    // False (the router default) refuses admission when live_free_ram_bytes is unknown.
    // True preserves fallible single-Engine fallback when the OS reports no RAM probe.
    bool allow_unknown_ram = false;
};

enum class HostAdmissionFailure : std::uint8_t {
    None,
    Ram,
    RamUnavailable,
    PinnedMemory,
    InvalidFootprint,
};

struct HostAdmissionResult {
    HostAdmissionFailure failure = HostAdmissionFailure::None;
    // Remaining usable bytes and required bytes for the failing resource (zero on success or
    // unknown probe).
    std::uint64_t available_bytes = 0;
    std::uint64_t required_bytes  = 0;

    [[nodiscard]] constexpr bool admitted() const noexcept {
        return failure == HostAdmissionFailure::None;
    }
};

// Measure free memory and pending claims at the same time. Pinned pages count against both
// total RAM and the optional pin limit. General RAM headroom applies to total RAM; optional
// pin headroom applies only to the pin limit.
[[nodiscard]] constexpr HostAdmissionResult
assess_host_admission(const HostAdmissionBudget& budget,
                      const HostMemoryFootprint& additional_peak) noexcept {
    if (budget.pending_unbacked.pinned_bytes > budget.pending_unbacked.ram_bytes ||
        additional_peak.pinned_bytes > additional_peak.ram_bytes) {
        return {.failure = HostAdmissionFailure::InvalidFootprint};
    }

    if (!budget.live_free_ram_bytes) {
        if (!budget.allow_unknown_ram) {
            return {.failure        = HostAdmissionFailure::RamUnavailable,
                    .available_bytes = 0,
                    .required_bytes = additional_peak.ram_bytes};
        }
    } else {
        std::uint64_t ram_remaining = *budget.live_free_ram_bytes;
        if (budget.pending_unbacked.ram_bytes > ram_remaining) {
            return {.failure        = HostAdmissionFailure::Ram,
                    .available_bytes = 0,
                    .required_bytes = additional_peak.ram_bytes};
        }
        ram_remaining -= budget.pending_unbacked.ram_bytes;
        if (budget.headroom_bytes > ram_remaining) {
            return {.failure        = HostAdmissionFailure::Ram,
                    .available_bytes = 0,
                    .required_bytes = additional_peak.ram_bytes};
        }
        ram_remaining -= budget.headroom_bytes;
        if (additional_peak.ram_bytes > ram_remaining) {
            return {.failure        = HostAdmissionFailure::Ram,
                    .available_bytes = ram_remaining,
                    .required_bytes = additional_peak.ram_bytes};
        }
    }

    if (budget.pin_limit_bytes) {
        std::uint64_t pin_remaining = *budget.pin_limit_bytes;
        if (budget.pending_unbacked.pinned_bytes > pin_remaining) {
            return {.failure        = HostAdmissionFailure::PinnedMemory,
                    .available_bytes = 0,
                    .required_bytes = additional_peak.pinned_bytes};
        }
        pin_remaining -= budget.pending_unbacked.pinned_bytes;
        if (budget.pin_headroom_bytes > pin_remaining) {
            return {.failure        = HostAdmissionFailure::PinnedMemory,
                    .available_bytes = 0,
                    .required_bytes = additional_peak.pinned_bytes};
        }
        pin_remaining -= budget.pin_headroom_bytes;
        if (additional_peak.pinned_bytes > pin_remaining) {
            return {.failure        = HostAdmissionFailure::PinnedMemory,
                    .available_bytes = pin_remaining,
                    .required_bytes = additional_peak.pinned_bytes};
        }
    }

    return {};
}

} // namespace ninfer::runtime
