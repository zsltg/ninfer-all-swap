// Expert parallelism's placement of routed experts (models::place_experts): without a profile each
// rank holds a run of consecutive experts; with one, each layer's experts ranked by count (the
// lower id first on a tie) are dealt in rank order, every rank keeping its count. The expected
// owners and route shares are worked out by hand. The built-in profiles of Gemma 4, Flint and
// Inkling 2 serve their device-expert geometries (models::placement_profile), and the startup line
// names the shares of the profile's routes each rank holds.

#include "core/device_buffer.h"
#include "core/tensor_split.h"
#include "models/expert_parallel.h"
#include "models/expert_profile.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer::models;
using Held = std::vector<std::uint32_t>;
using Counts = std::vector<std::vector<std::uint64_t>>;

int failures = 0;

void check(bool condition, const std::string& label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

template <class Fn>
void check_throws(Fn&& fn, const std::string& label) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    std::cerr << "expected std::invalid_argument: " << label << '\n';
    ++failures;
}

void contiguous_cases() {
    const std::vector<std::uint64_t> ends{0, 2, 8};
    const ExpertOwners owners = place_experts(8, 3, ends, {});
    check(owners.size() == 3, "one row per layer");
    for (const auto& layer : owners) {
        check(layer == std::vector<Held>{{0, 1}, {2, 3, 4, 5, 6, 7}},
              "runs of consecutive experts");
    }
    check(describe_expert_owners(owners, {}) == "0-1, 2-7", "runs named by their ends");
}

void hot_cases() {
    const std::vector<std::uint64_t> ends{0, 2, 5, 8};
    // Layer 0: 6 and 1 most routed, then 3 = 7 = 4 (a tie: lower id first), then 0, 2, 5.
    // Layer 1: counts rising with the id.
    const Counts counts{{10, 90, 5, 40, 40, 1, 95, 40}, {1, 2, 3, 4, 5, 6, 7, 8}};
    const ExpertOwners owners = place_experts(8, 2, ends, counts);
    check(owners[0] == std::vector<Held>{{1, 6}, {3, 4, 7}, {0, 2, 5}},
          "the most routed on rank 0, ties by id, each rank ascending");
    check(owners[1] == std::vector<Held>{{6, 7}, {3, 4, 5}, {0, 1, 2}},
          "each layer by its own counts");
    for (const auto& layer : owners) {
        Held all;
        for (std::size_t r = 0; r < layer.size(); ++r) {
            check(layer[r].size() == ends[r + 1] - ends[r], "each rank keeps its count");
            all.insert(all.end(), layer[r].begin(), layer[r].end());
        }
        std::sort(all.begin(), all.end());
        Held every(8);
        std::iota(every.begin(), every.end(), 0U);
        check(all == every, "every expert held once");
    }
    // Of the 321 + 36 = 357 routes rank 0 holds 90 + 95 + 7 + 8 = 200, rank 1 40 + 40 + 40 + 4 +
    // 5 + 6 = 135 and rank 2 10 + 5 + 1 + 1 + 2 + 3 = 22.
    const std::string line = describe_expert_owners(owners, counts);
    check(line == "2 (56.0% of the profile's routes), 3 (37.8%), 3 (6.2%)",
          "counts and route shares: " + line);
    check_throws([&] { (void)place_experts(8, 3, ends, counts); }, "a profile of other layers");
    using Ends = std::vector<std::uint64_t>;
    check_throws([&] { (void)place_experts(9, 2, Ends{0, 2, 5, 9}, counts); },
                 "a profile of other widths");
    check_throws([&] { (void)place_experts(8, 2, Ends{0, 2, 7}, counts); },
                 "shares that leave experts");
    check_throws([&] { (void)place_experts(8, 2, Ends{0, 3, 3, 8}, counts); },
                 "a rank without experts");
}

// Shares of a layer's bytes. Layer 0's experts are equal, so its shares are those of the count.
// Layer 1 holds 4 + 6 x 1 + 2 = 12 bytes: half of them are experts 0 to 2.
void sized_cases() {
    const std::vector<std::uint64_t> ends{0, 4, 8};
    const Counts bytes{{3, 3, 3, 3, 3, 3, 3, 3}, {4, 1, 1, 1, 1, 1, 1, 2}};
    const ExpertOwners owners = place_experts(8, 2, ends, {}, bytes);
    check(owners[0] == std::vector<Held>{{0, 1, 2, 3}, {4, 5, 6, 7}}, "equal experts by count");
    check(owners[1] == std::vector<Held>{{0, 1, 2}, {3, 4, 5, 6, 7}}, "half of the bytes");
    check(describe_expert_owners(owners, {}) == "3 to 4, 4 to 5 a block",
          "counts without a profile: " + describe_expert_owners(owners, {}));
    // By routes layer 1's order is 0, 7, 6, ..., 1, and its two widest are half of the bytes.
    const Counts counts{{8, 7, 6, 5, 4, 3, 2, 1}, {9, 1, 2, 3, 4, 5, 6, 7}};
    const ExpertOwners hot = place_experts(8, 2, ends, counts, bytes);
    check(hot[0] == std::vector<Held>{{0, 1, 2, 3}, {4, 5, 6, 7}} &&
              hot[1] == std::vector<Held>{{0, 7}, {1, 2, 3, 4, 5, 6}},
          "the most routed up to half of the bytes");
    check_throws([&] { (void)place_experts(8, 3, ends, {}, bytes); }, "sizes of other layers");
}

void builtin_cases() {
    // Inkling 2: 24 layers of 128 experts; Gemma 4 26B-A4B: 30 blocks of 128; Flint: 47 MoE
    // blocks of 256. Rank 0 takes a fifth of them (--tensor-split 1,4).
    struct Family {
        std::string name;
        std::size_t layers;
        std::uint32_t experts;
    };
    const ninfer::artifact::ArtifactId artifact{};
    for (const Family& f : std::vector<Family>{{"inkling2", 24, 128}, {"gemma4", 30, 128},
                                               {"flint", 47, 256}}) {
        const std::vector<std::size_t> widths(f.layers, f.experts);
        const Counts counts = placement_profile({}, artifact, f.name, widths);
        check(counts.size() == f.layers, f.name + ": a built-in profile row per layer");
        const std::vector<std::uint64_t> ends{0, f.experts / 5, f.experts};
        const ExpertOwners owners = place_experts(f.experts, f.layers, ends, counts);
        for (std::size_t layer = 0; layer < f.layers; ++layer) {
            std::uint64_t least_held = ~0ULL, most_left = 0;
            for (const auto e : owners[layer][0]) {
                least_held = std::min(least_held, counts[layer][e]);
            }
            for (const auto e : owners[layer][1]) {
                most_left = std::max(most_left, counts[layer][e]);
            }
            check(least_held >= most_left, f.name + ": rank 0 holds the layer's most routed");
        }
    }
    check_throws(
        [&] {
            (void)placement_profile({}, artifact, "inkling2", std::vector<std::size_t>(5, 7));
        },
        "no built-in profile of that geometry");
}

// Rooms in units of 1 GiB: free memory less 3 GiB on the first rank (or what a start measured) and
// 1 GiB on the others, over the experts' bytes.
void capacity_cases() {
    constexpr std::uint64_t gib = 1ULL << 30;
    const std::vector<std::uint64_t> free{23 * gib, 23 * gib, 23 * gib};
    const auto near = [](double a, double b) { return a > b - 1e-9 && a < b + 1e-5; };

    const auto fixed = expert_capacities(free, 8 * gib, 40 * gib, {});
    check(near(fixed[0], 12.0 / 40) && near(fixed[1], 22.0 / 40) && near(fixed[2], 22.0 / 40),
          "the fixed reservation");
    const auto measured = expert_capacities(free, 8 * gib, 40 * gib, 10 * gib);
    check(near(measured[0], 5.0 / 40) && measured[1] == fixed[1], "a measured reservation");

    // The largest reserve leaves the first rank what the others cannot hold, or next to nothing,
    // and the rooms still add up to all experts.
    constexpr std::uint64_t all = std::numeric_limits<std::uint64_t>::max();
    const auto rest             = expert_capacities(free, 8 * gib, 50 * gib, all);
    check(near(rest[0], 6.0 / 50) && rest[0] + rest[1] + rest[2] > 1.0, "the peers' remainder");
    const auto least = expert_capacities(free, 8 * gib, 40 * gib, all);
    check(least[0] > 0.0 && near(least[0], 0.0), "a first rank with next to nothing");
    const auto full =
        expert_capacities(std::vector<std::uint64_t>{gib, 2 * gib}, 8 * gib, 4 * gib, {});
    check(full[0] > 0.0 && near(full[0], 0.0) && near(full[1], 0.25), "no room on the first rank");

    // When margin-reduced capacities sum below 1.0, bounded_expert_shares falls back to exact
    // whole-expert shares so a peer never exceeds its limit even after rounding, and keeps the
    // 1 GiB peer margin whenever the GPUs can still hold all experts.
    {
        constexpr std::uint64_t mib = 1ULL << 20;
        const std::vector<double> speed{1.0, 3.0};
        for (const std::uint64_t peer_limit : {16384 * mib, 16336 * mib}) {
            const std::vector<std::uint64_t> clamped{16384 * mib, peer_limit};
            const auto shares = bounded_expert_shares(clamped, speed, 8 * gib, 22 * gib, {}, 256);
            const auto ends   = ninfer::split_experts(256, shares);
            const std::uint64_t root_experts = ends[1] - ends[0];
            const std::uint64_t peer_experts = ends[2] - ends[1];
            const std::uint64_t root_bytes   = 8 * gib + (22 * gib * root_experts) / 256;
            const std::uint64_t peer_bytes   = (22 * gib * peer_experts) / 256;
            check(root_bytes <= 16384 * mib && peer_bytes + gib <= peer_limit,
                  "bounded_expert_shares keeps rounded experts inside both limits with peer margin");
        }
        // Tight case with less than 1 GiB peer slack: falls back to exact hard whole-expert cap
        // (16,336 MiB / 88 MiB = 185 experts -> 16,280 MiB <= 16,336 MiB).
        const std::vector<std::uint64_t> tight{14500 * mib, 16336 * mib};
        const auto tight_shares = bounded_expert_shares(tight, speed, 8 * gib, 22 * gib, {}, 256);
        const auto tight_ends   = ninfer::split_experts(256, tight_shares);
        const std::uint64_t tight_root_bytes = 8 * gib + (22 * gib * (tight_ends[1] - tight_ends[0])) / 256;
        const std::uint64_t tight_peer_bytes = (22 * gib * (tight_ends[2] - tight_ends[1])) / 256;
        check(tight_root_bytes <= 14500 * mib && tight_peer_bytes <= 16336 * mib,
              "bounded_expert_shares prevents whole-expert rounding overrun on tight peer limit");
    }

    // When even hard limits cannot hold fixed + divided weights, bounded_expert_shares throws.
    {
        bool threw = false;
        try {
            (void)bounded_expert_shares(std::vector<std::uint64_t>{12 * gib, 12 * gib},
                                        std::vector<double>{1.0, 3.0}, 8 * gib, 22 * gib, {}, 256);
        } catch (const ninfer::DeviceMemoryExhausted&) { threw = true; }
        check(threw, "bounded_expert_shares rejects infeasible hard limits");
    }

    // P2: when rank 0 has less than one expert of room after fixed weights, bounded_expert_shares
    // must throw DeviceMemoryExhausted rather than returning a 0.0 share (which fails split_shares
    // with std::invalid_argument and bypasses memory recovery).
    {
        constexpr std::uint64_t mib = 1ULL << 20;
        bool threw                  = false;
        try {
            (void)bounded_expert_shares(std::vector<std::uint64_t>{8232 * mib, 24576 * mib},
                                        std::vector<double>{1.0, 3.0}, 8 * gib, 22 * gib, {}, 256);
        } catch (const ninfer::DeviceMemoryExhausted&) { threw = true; }
        check(threw, "bounded_expert_shares rejects rank 0 with room for zero experts");
    }

    // P1: unequal expert sizes (Hy4-Flash STQ) checked against actual per-rank placed bytes for
    // both contiguous and profile-based placement.
    {
        constexpr std::uint64_t mib = 1ULL << 20;
        std::vector<std::uint64_t> sizes(256, 88 * mib);
        sizes[70] = 64 * mib;
        sizes[71] = 112 * mib;
        const std::vector<std::vector<std::uint64_t>> bytes{sizes};
        const std::vector<std::uint64_t> ends{0, 71, 256};

        // Contiguous: GPU 0 has 84 MiB free (cannot take 112 MiB expert 71) and GPU 1 is 16 MiB
        // over its 16,288 MiB limit -> no boundary fits, must throw DeviceMemoryExhausted.
        bool threw = false;
        try {
            (void)place_experts_within_limits(
                256, 1, ends, {}, bytes, std::vector<std::uint64_t>{14500 * mib, 16288 * mib},
                8 * gib);
        } catch (const ninfer::DeviceMemoryExhausted&) { threw = true; }
        check(threw, "place_experts_within_limits rejects unequal contiguous overrun");

        // Contiguous with room on GPU 0 (14,600 MiB): shifts boundary expert 71 to GPU 0.
        const auto adjusted = place_experts_within_limits(
            256, 1, ends, {}, bytes, std::vector<std::uint64_t>{14600 * mib, 16288 * mib},
            8 * gib);
        std::uint64_t r0 = 8 * gib, r1 = 0;
        for (const std::uint32_t e : adjusted[0][0]) { r0 += sizes[e]; }
        for (const std::uint32_t e : adjusted[0][1]) { r1 += sizes[e]; }
        check(r0 <= 14600 * mib && r1 <= 16288 * mib,
              "place_experts_within_limits shifts contiguous boundary when adjacent rank has room");

        // Profile-based placement: ascending counts reverse the order (255 down to 0), placing
        // indices 185 (64 MiB) and 184 (112 MiB) at positions 70 and 71.
        std::vector<std::uint64_t> profile(256);
        for (std::uint32_t i = 0; i < 256; ++i) { profile[i] = i + 1; }
        std::vector<std::uint64_t> profile_sizes(256, 88 * mib);
        profile_sizes[185] = 64 * mib;
        profile_sizes[184] = 112 * mib;
        const std::vector<std::vector<std::uint64_t>> profile_bytes{profile_sizes};
        bool threw_profile = false;
        try {
            (void)place_experts_within_limits(
                256, 1, ends, std::vector<std::vector<std::uint64_t>>{profile}, profile_bytes,
                std::vector<std::uint64_t>{14500 * mib, 16288 * mib}, 8 * gib);
        } catch (const ninfer::DeviceMemoryExhausted&) { threw_profile = true; }
        check(threw_profile, "place_experts_within_limits rejects unequal profile overrun");

        const auto adjusted_profile = place_experts_within_limits(
            256, 1, ends, std::vector<std::vector<std::uint64_t>>{profile}, profile_bytes,
            std::vector<std::uint64_t>{14600 * mib, 16288 * mib}, 8 * gib);
        std::uint64_t p0 = 8 * gib, p1 = 0;
        for (const std::uint32_t e : adjusted_profile[0][0]) { p0 += profile_sizes[e]; }
        for (const std::uint32_t e : adjusted_profile[0][1]) { p1 += profile_sizes[e]; }
        const bool moved_184_to_gpu0 =
            std::find(adjusted_profile[0][0].begin(), adjusted_profile[0][0].end(), 184U) !=
                adjusted_profile[0][0].end() &&
            std::find(adjusted_profile[0][1].begin(), adjusted_profile[0][1].end(), 184U) ==
                adjusted_profile[0][1].end();
        check(p0 <= 14600 * mib && p1 <= 16288 * mib && moved_184_to_gpu0,
              "place_experts_within_limits shifts reversed-profile expert 184 to GPU 0");

        // P2: three-layer case where moving the smallest boundary expert (36 MiB from layer 0)
        // leaves too little slack for a second move, while moving expert 128 (44 MiB) from layer 1
        // covers the 44 MiB deficit in a single move.
        std::vector<std::vector<std::uint64_t>> three_layers(3,
                                                             std::vector<std::uint64_t>(256, 44 * mib));
        three_layers[0][127] = 28 * mib;
        three_layers[0][128] = 36 * mib;
        three_layers[0][129] = 68 * mib;
        three_layers[1][127] = 28 * mib;
        three_layers[1][128] = 44 * mib;
        three_layers[1][129] = 60 * mib;
        three_layers[2][127] = 28 * mib;
        three_layers[2][128] = 52 * mib;
        three_layers[2][129] = 52 * mib;
        const std::vector<std::uint64_t> even_ends{0, 128, 256};
        const auto three_adjusted = place_experts_within_limits(
            256, 3, even_ends, {}, three_layers,
            std::vector<std::uint64_t>{25089 * mib, 16900 * mib}, 8 * gib);
        std::uint64_t t0 = 8 * gib, t1 = 0;
        for (std::size_t l = 0; l < 3; ++l) {
            for (const std::uint32_t e : three_adjusted[l][0]) { t0 += three_layers[l][e]; }
            for (const std::uint32_t e : three_adjusted[l][1]) { t1 += three_layers[l][e]; }
        }
        const bool moved_l1_128 =
            std::find(three_adjusted[1][0].begin(), three_adjusted[1][0].end(), 128U) !=
                three_adjusted[1][0].end() &&
            std::find(three_adjusted[0][0].begin(), three_adjusted[0][0].end(), 128U) ==
                three_adjusted[0][0].end();
        check(t0 <= 25089 * mib && t1 <= 16900 * mib && moved_l1_128,
              "place_experts_within_limits picks single deficit-covering move on layer 1");

        // P2: four-layer case where layers 0, 2, 3 and layer 1 share the same first boundary
        // expert size (36 MiB), but layer 1 exposes a 24 MiB expert while the others expose 68 MiB.
        // Moving 36 + 24 MiB from layer 1 covers the 60 MiB deficit inside the 64 MiB slack.
        std::vector<std::vector<std::uint64_t>> four_layers(4,
                                                            std::vector<std::uint64_t>(256, 44 * mib));
        for (std::size_t l : {0UL, 2UL, 3UL}) {
            four_layers[l][127] = 28 * mib;
            four_layers[l][128] = 36 * mib;
            four_layers[l][129] = 68 * mib;
        }
        four_layers[1][127] = 28 * mib;
        four_layers[1][128] = 36 * mib;
        four_layers[1][129] = 24 * mib;
        four_layers[1][130] = 88 * mib;
        const auto four_adjusted = place_experts_within_limits(
            256, 4, even_ends, {}, four_layers,
            std::vector<std::uint64_t>{30720 * mib, 22532 * mib}, 8 * gib);
        std::uint64_t f0 = 8 * gib, f1 = 0;
        for (std::size_t l = 0; l < 4; ++l) {
            for (const std::uint32_t e : four_adjusted[l][0]) { f0 += four_layers[l][e]; }
            for (const std::uint32_t e : four_adjusted[l][1]) { f1 += four_layers[l][e]; }
        }
        const bool moved_l1_both =
            std::find(four_adjusted[1][0].begin(), four_adjusted[1][0].end(), 128U) !=
                four_adjusted[1][0].end() &&
            std::find(four_adjusted[1][0].begin(), four_adjusted[1][0].end(), 129U) !=
                four_adjusted[1][0].end();
        check(f0 <= 30720 * mib && f1 <= 22532 * mib && moved_l1_both,
              "place_experts_within_limits explores distinct exposed boundaries in search");

        // Six-layer case where layers 0, 2..5 and layer 1 share the first two boundary sizes
        // (36, 36 MiB) and differ only at the third expert (76 vs 20 MiB). Moving 36 + 36 + 20 MiB
        // from layer 1 covers the 92 MiB deficit inside the 96 MiB slack.
        std::vector<std::vector<std::uint64_t>> six_layers(6,
                                                           std::vector<std::uint64_t>(256, 44 * mib));
        for (std::size_t l : {0UL, 2UL, 3UL, 4UL, 5UL}) {
            six_layers[l][127] = 28 * mib;
            six_layers[l][128] = 36 * mib;
            six_layers[l][129] = 36 * mib;
            six_layers[l][130] = 76 * mib;
        }
        six_layers[1][127] = 28 * mib;
        six_layers[1][128] = 36 * mib;
        six_layers[1][129] = 36 * mib;
        six_layers[1][130] = 20 * mib;
        six_layers[1][131] = 100 * mib;
        const auto six_adjusted = place_experts_within_limits(
            256, 6, even_ends, {}, six_layers,
            std::vector<std::uint64_t>{41984 * mib, 33796 * mib}, 8 * gib);
        std::uint64_t s0 = 8 * gib, s1 = 0;
        for (std::size_t l = 0; l < 6; ++l) {
            for (const std::uint32_t e : six_adjusted[l][0]) { s0 += six_layers[l][e]; }
            for (const std::uint32_t e : six_adjusted[l][1]) { s1 += six_layers[l][e]; }
        }
        const bool moved_l1_three =
            std::find(six_adjusted[1][0].begin(), six_adjusted[1][0].end(), 128U) !=
                six_adjusted[1][0].end() &&
            std::find(six_adjusted[1][0].begin(), six_adjusted[1][0].end(), 129U) !=
                six_adjusted[1][0].end() &&
            std::find(six_adjusted[1][0].begin(), six_adjusted[1][0].end(), 130U) !=
                six_adjusted[1][0].end();
        check(s0 <= 41984 * mib && s1 <= 33796 * mib && moved_l1_three,
              "place_experts_within_limits explores layers differing at the third boundary expert");
    }
}

// The weights that leave a first rank which lacks room, in their order.
void relief_cases() {
    using Bytes = std::vector<std::uint64_t>;
    using Ranks = std::vector<int>;
    const Bytes pieces{2, 3, 3, 4};
    check(relieve_first_rank(pieces, 24, Bytes{24, 24}, 4) == Ranks{0, 0, 0, 0},
          "a first rank with room keeps every weight");
    check(relieve_first_rank(pieces, 28, Bytes{24, 24}, 4) == Ranks{1, 1, 0, 0},
          "no more weights leave than must");
    check(relieve_first_rank(pieces, 40, Bytes{24, 12, 10}, 4) == Ranks{1, 1, 2, 0},
          "each to the peer with the most room, none without it");
    check(relieve_first_rank(pieces, 40, Bytes{24, 8}, 5) == Ranks{1, 0, 0, 0},
          "a peer keeps its own room");
    check(relieve_first_rank(pieces, 40, Bytes{24, 3}, 4) == Ranks{0, 0, 0, 0},
          "a peer with less than its own room");
    check(relieve_first_rank(pieces, 40, Bytes{24}, 4) == Ranks{0, 0, 0, 0}, "one rank");
}

} // namespace

int main() {
    capacity_cases();
    relief_cases();
    try {
        contiguous_cases();
        hot_cases();
        sized_cases();
        builtin_cases();
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "expert placement tests passed\n";
    return 0;
}
