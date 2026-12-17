#include "runtime/engine/host_admission.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>

namespace {

using ninfer::runtime::HostAdmissionBudget;
using ninfer::runtime::HostAdmissionFailure;
using ninfer::runtime::assess_host_admission;

int failures = 0;

void expect(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void test_ram_budget() {
    const HostAdmissionBudget budget{
        .live_free_ram_bytes = 100,
        .pending_unbacked   = {.ram_bytes = 10, .pinned_bytes = 4},
        .headroom_bytes     = 20,
    };

    auto result = assess_host_admission(budget, {.ram_bytes = 70, .pinned_bytes = 4});
    expect(result.admitted(), "a peak that exactly uses RAM after claims and headroom is admitted");

    result = assess_host_admission(budget, {.ram_bytes = 71, .pinned_bytes = 4});
    expect(result.failure == HostAdmissionFailure::Ram && result.available_bytes == 70 &&
               result.required_bytes == 71,
           "one byte over the RAM budget reports RAM, available and required bytes");

    HostAdmissionBudget unknown_ram = budget;
    unknown_ram.live_free_ram_bytes = std::nullopt;
    result = assess_host_admission(unknown_ram, {.ram_bytes = 1, .pinned_bytes = 0});
    expect(result.failure == HostAdmissionFailure::RamUnavailable && result.required_bytes == 1,
           "an unknown RAM probe refuses admission by default");

    unknown_ram.allow_unknown_ram = true;
    unknown_ram.pin_limit_bytes   = 10;
    unknown_ram.pending_unbacked  = {};
    unknown_ram.pin_headroom_bytes = 4;
    result = assess_host_admission(unknown_ram, {.ram_bytes = 6, .pinned_bytes = 6});
    expect(result.admitted(), "allow_unknown_ram permits unknown RAM when pin limit fits");
    result = assess_host_admission(unknown_ram, {.ram_bytes = 7, .pinned_bytes = 7});
    expect(result.failure == HostAdmissionFailure::PinnedMemory && result.available_bytes == 6 &&
               result.required_bytes == 7,
           "allow_unknown_ram still enforces pin_limit_bytes and pin_headroom_bytes");

    auto unavailable = budget;
    unavailable.live_free_ram_bytes = 9;
    result = assess_host_admission(unavailable, {.ram_bytes = 0, .pinned_bytes = 0});
    expect(result.failure == HostAdmissionFailure::Ram,
           "pending claims above live free RAM fail without underflow");

    unavailable.live_free_ram_bytes = 30;
    unavailable.pending_unbacked = {};
    unavailable.headroom_bytes = 31;
    result = assess_host_admission(unavailable, {.ram_bytes = 0, .pinned_bytes = 0});
    expect(result.failure == HostAdmissionFailure::Ram,
           "headroom above live free RAM fails without underflow");
}

void test_pin_budget() {
    HostAdmissionBudget budget{
        .live_free_ram_bytes = 100,
        .pending_unbacked   = {.ram_bytes = 10, .pinned_bytes = 8},
        .headroom_bytes     = 5,
        .pin_limit_bytes    = 20,
    };

    auto result = assess_host_admission(budget, {.ram_bytes = 85, .pinned_bytes = 12});
    expect(result.admitted(), "pending and additional pins fit the remaining pin allowance");

    result = assess_host_admission(budget, {.ram_bytes = 85, .pinned_bytes = 13});
    expect(result.failure == HostAdmissionFailure::PinnedMemory && result.available_bytes == 12 &&
               result.required_bytes == 13,
           "a pin shortage reports pinned memory as the limit");

    budget.pin_headroom_bytes = 2;
    result = assess_host_admission(budget, {.ram_bytes = 85, .pinned_bytes = 10});
    expect(result.admitted(), "separate pin headroom applies to the pin allowance");
    result = assess_host_admission(budget, {.ram_bytes = 85, .pinned_bytes = 11});
    expect(result.failure == HostAdmissionFailure::PinnedMemory && result.available_bytes == 10 &&
               result.required_bytes == 11,
           "pin headroom reduces remaining pinned allowance without altering pending claims");
    budget.pin_headroom_bytes = 0;

    budget.pin_limit_bytes = 7;
    result = assess_host_admission(budget, {.ram_bytes = 0, .pinned_bytes = 0});
    expect(result.failure == HostAdmissionFailure::PinnedMemory,
           "pending pins above the live pin allowance fail");

    budget.pin_limit_bytes = 0;
    budget.pending_unbacked = {};
    result = assess_host_admission(budget, {.ram_bytes = 1, .pinned_bytes = 0});
    expect(result.admitted(), "pageable RAM remains usable when no more pages can be pinned");
    result = assess_host_admission(budget, {.ram_bytes = 1, .pinned_bytes = 1});
    expect(result.failure == HostAdmissionFailure::PinnedMemory,
           "a zero pin allowance rejects new pinned bytes");

    budget.pin_limit_bytes = std::nullopt;
    result = assess_host_admission(budget, {.ram_bytes = 1, .pinned_bytes = 1});
    expect(result.admitted(), "an unknown pin allowance does not block a RAM-valid peak");
}

void test_overflow_boundaries() {
    constexpr std::uint64_t max = std::numeric_limits<std::uint64_t>::max();
    const HostAdmissionBudget exact{
        .live_free_ram_bytes = max,
        .pending_unbacked   = {.ram_bytes = max - 5, .pinned_bytes = max - 5},
        .headroom_bytes     = 3,
        .pin_limit_bytes    = max,
    };
    auto result = assess_host_admission(exact, {.ram_bytes = 2, .pinned_bytes = 2});
    expect(result.admitted(), "the maximum live value admits an exact fit without overflow");

    result = assess_host_admission(exact, {.ram_bytes = 6, .pinned_bytes = 6});
    expect(result.failure == HostAdmissionFailure::Ram,
           "claims and demand above the largest representable RAM size cannot wrap to zero");

    auto invalid = exact;
    invalid.pending_unbacked.pinned_bytes = invalid.pending_unbacked.ram_bytes + 1;
    result = assess_host_admission(invalid, {.ram_bytes = 0, .pinned_bytes = 0});
    expect(result.failure == HostAdmissionFailure::InvalidFootprint,
           "a pending pin footprint larger than its RAM footprint is invalid");
}

} // namespace

int main() {
    test_ram_budget();
    test_pin_budget();
    test_overflow_boundaries();
    if (failures == 0) { std::cout << "host admission tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
