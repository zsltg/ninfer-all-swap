#include "models/expert_parallel.h"

#include "core/device_buffer.h"
#include "core/tensor_split.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numeric>
#include <set>
#include <stdexcept>

namespace ninfer::models {

std::uint64_t stored_bytes(const artifact::Reader& reader,
                           const std::function<bool(std::string_view)>& picked) {
    std::set<std::size_t> objects;
    for (const auto& [name, binding] : reader.directory().bindings) {
        if (!picked(name)) { continue; }
        for (const auto& part : binding.parts) { objects.insert(part.object.index); }
    }
    std::uint64_t total = 0;
    for (const std::size_t index : objects) {
        total += artifact::object_bytes(reader.directory().object(artifact::ObjectHandle{index}));
    }
    return total;
}

std::vector<double> expert_capacities(std::span<const std::uint64_t> free_bytes,
                                      std::uint64_t first, std::uint64_t divided,
                                      std::optional<std::uint64_t> reserve) {
    // Beside the weights: the sequences' state, KV and the activation planes on rank 0, a peer's
    // planes, workspace and exchange buffers.
    constexpr std::uint64_t kFirstMargin = 3ULL << 30, kPeerMargin = 1ULL << 30;
    std::vector<double> capacity(free_bytes.size());
    double peers = 0.0;
    for (std::size_t rank = free_bytes.size(); rank-- > 0;) {
        std::uint64_t room       = free_bytes[rank];
        const std::uint64_t kept = rank == 0 ? reserve.value_or(kFirstMargin) : kPeerMargin;
        room -= std::min(room, kept);
        if (rank == 0) { room -= std::min(room, first); }
        capacity[rank] = double(room) / double(divided);
        if (rank != 0) { peers += capacity[rank]; }
    }
    if (!capacity.empty()) {
        // An expert on every rank, and with `reserve` on rank 0 what the peers leave (past their
        // room by more than the sum's rounding).
        capacity.front() =
            std::max(capacity.front(), (reserve ? std::max(0.0, 1.0 - peers) : 0.0) + 1e-6);
    }
    return capacity;
}

namespace {

[[nodiscard]] std::uint64_t routed_expert_count(const artifact::Reader& reader) {
    const auto it = reader.directory().components.find("text");
    if (it == reader.directory().components.end()) { return 0; }
    const auto& cfg = it->second.config;
    if (const auto n = cfg.find("num_experts"); n != cfg.end() && n->is_number_unsigned()) {
        return n->get<std::uint64_t>();
    }
    if (const auto n = cfg.find("n_routed_experts"); n != cfg.end() && n->is_number_unsigned()) {
        return n->get<std::uint64_t>();
    }
    if (const auto moe = cfg.find("moe"); moe != cfg.end() && moe->is_object()) {
        if (const auto n = moe->find("num_experts"); n != moe->end() && n->is_number_unsigned()) {
            return n->get<std::uint64_t>();
        }
    }
    return 0;
}

// Compute exact integer-multiple shares for `experts` whole experts so that `split_experts`
// assigns each rank at most `max_e[r]` experts (and at least 1 to every peer rank r > 0).
// Returns std::nullopt when no valid integer placement exists.
[[nodiscard]] std::optional<std::vector<double>>
exact_expert_shares(std::span<const std::uint64_t> room_bytes, std::span<const double> speed,
                    std::uint64_t divided, std::uint64_t experts) {
    const std::size_t ranks = room_bytes.size();
    std::vector<std::uint64_t> max_e(ranks, 0);
    std::uint64_t max_sum = 0;
    for (std::size_t r = 0; r < ranks; ++r) {
        std::uint64_t count =
            std::min(experts, static_cast<std::uint64_t>(
                                  std::floor(double(room_bytes[r]) * double(experts) /
                                             double(divided))));
        // Guard against floating-point overshoot by checking ceiling bytes per expert.
        while (count > 0 &&
               double(divided) * double(count) / double(experts) > double(room_bytes[r]) + 1e-6) {
            --count;
        }
        if (count == 0) { return std::nullopt; }
        max_e[r] = count;
        max_sum += count;
    }
    if (max_sum < experts) { return std::nullopt; }
    std::vector<double> cap(ranks, 0.0);
    for (std::size_t r = 0; r < ranks; ++r) { cap[r] = double(max_e[r]) / double(experts); }
    const std::vector<double> ideal = fill_shares(speed, cap);
    std::vector<std::uint64_t> counts(ranks, 0);
    std::vector<double> frac(ranks, 0.0);
    std::uint64_t assigned = 0;
    for (std::size_t r = 0; r < ranks; ++r) {
        const double target = ideal[r] * double(experts);
        std::uint64_t base  = std::min(max_e[r], static_cast<std::uint64_t>(std::floor(target)));
        if (base == 0) { base = 1; }
        counts[r] = base;
        frac[r]   = target - double(base);
        assigned += base;
    }
    // If minimum clamping pushed assigned above experts, trim from ranks with slack.
    while (assigned > experts) {
        std::size_t best = ranks;
        for (std::size_t r = 0; r < ranks; ++r) {
            constexpr std::uint64_t floor_min = 1ULL;
            if (counts[r] <= floor_min) { continue; }
            if (best == ranks || frac[r] < frac[best]) { best = r; }
        }
        if (best == ranks) { return std::nullopt; }
        --counts[best];
        --assigned;
    }
    while (assigned < experts) {
        std::size_t best = ranks;
        for (std::size_t r = 0; r < ranks; ++r) {
            if (counts[r] >= max_e[r]) { continue; }
            if (best == ranks || frac[r] > frac[best] ||
                (frac[r] == frac[best] && speed[r] > speed[best])) {
                best = r;
            }
        }
        if (best == ranks) { return std::nullopt; }
        ++counts[best];
        ++assigned;
    }
    std::vector<double> out(ranks, 0.0);
    for (std::size_t r = 0; r < ranks; ++r) { out[r] = double(counts[r]) / double(experts); }
    return out;
}

} // namespace

std::vector<double> bounded_expert_shares(std::span<const std::uint64_t> free_bytes,
                                          std::span<const double> speed, std::uint64_t first,
                                          std::uint64_t divided,
                                          std::optional<std::uint64_t> reserve,
                                          std::uint64_t experts) {
    if (free_bytes.size() < 2 || speed.size() != free_bytes.size()) {
        throw std::invalid_argument("an expert split needs the free bytes and speed of each rank");
    }
    if (divided == 0) { return std::vector<double>(speed.begin(), speed.end()); }
    const auto soft            = expert_capacities(free_bytes, first, divided, reserve);
    std::vector<double> shares = fill_shares(speed, soft);
    std::vector<std::uint64_t> hard_room(free_bytes.size(), 0);
    std::vector<std::uint64_t> peer_safe_room(free_bytes.size(), 0);
    std::vector<double> hard(free_bytes.size(), 0.0);
    constexpr std::uint64_t kPeerMargin = 1ULL << 30;
    double hard_sum                     = 0.0;
    for (std::size_t rank = 0; rank < free_bytes.size(); ++rank) {
        std::uint64_t room = free_bytes[rank];
        if (rank == 0) { room = room > first ? room - first : 0ULL; }
        hard_room[rank] = room;
        peer_safe_room[rank] =
            rank == 0 ? room : (room > kPeerMargin ? room - kPeerMargin : 0ULL);
        hard[rank] = double(room) / double(divided);
        hard_sum += hard[rank];
    }
    const double share_sum = std::accumulate(shares.begin(), shares.end(), 0.0);
    bool exceeds_hard      = false;
    if (experts > 0) {
        const auto ends = split_experts(experts, shares);
        for (std::size_t rank = 0; rank < shares.size(); ++rank) {
            const std::uint64_t count = ends[rank + 1] - ends[rank];
            if (double(divided) * double(count) / double(experts) >
                double(hard_room[rank]) + 1e-6) {
                exceeds_hard = true;
                break;
            }
        }
    } else {
        for (std::size_t rank = 0; rank < shares.size(); ++rank) {
            if (share_sum <= 0.0 || shares[rank] / share_sum > hard[rank] + 1e-9) {
                exceeds_hard = true;
                break;
            }
        }
    }
    if (!exceeds_hard) { return shares; }
    if (experts > 0) {
        if (auto safe = exact_expert_shares(peer_safe_room, speed, divided, experts)) {
            return *safe;
        }
        if (auto exact = exact_expert_shares(hard_room, speed, divided, experts)) { return *exact; }
        throw DeviceMemoryExhausted(
            "expert parallelism: device free memory limits cannot hold the model weights");
    }
    if (hard_sum + 1e-9 < 1.0) {
        throw DeviceMemoryExhausted(
            "expert parallelism: device free memory limits cannot hold the model weights");
    }
    return fill_shares(speed, hard);
}

std::vector<double> default_expert_split(const artifact::Reader& reader,
                                         const std::function<bool(std::string_view)>& loaded,
                                         const std::function<bool(std::string_view)>& expert,
                                         std::span<const std::uint64_t> free_bytes,
                                         std::span<const double> speed,
                                         std::optional<std::uint64_t> reserve) {
    if (free_bytes.size() < 2 || speed.size() != free_bytes.size()) {
        throw std::invalid_argument("an expert split needs the free bytes and speed of each rank");
    }
    const std::uint64_t divided =
        stored_bytes(reader, [&](std::string_view name) { return loaded(name) && expert(name); });
    const std::uint64_t first =
        stored_bytes(reader, [&](std::string_view name) { return loaded(name) && !expert(name); });
    if (divided == 0) { return std::vector<double>(speed.begin(), speed.end()); }
    return bounded_expert_shares(free_bytes, speed, first, divided, reserve,
                                 routed_expert_count(reader));
}

std::vector<int> relieve_first_rank(std::span<const std::uint64_t> bytes, std::uint64_t need,
                                    std::span<const std::uint64_t> free_bytes,
                                    std::uint64_t peer_room) {
    std::vector<int> ranks(bytes.size(), 0);
    std::vector<std::uint64_t> room(free_bytes.begin(), free_bytes.end());
    for (std::size_t i = 0; i < bytes.size() && room.size() > 1 && need > free_bytes[0]; ++i) {
        const auto most = std::max_element(room.begin() + 1, room.end());
        if (*most < peer_room || *most - peer_room < bytes[i]) { continue; }
        *most -= bytes[i];
        need -= bytes[i];
        ranks[i] = int(most - room.begin());
    }
    return ranks;
}

std::vector<std::uint64_t> expert_bytes(const artifact::Reader& reader,
                                        std::span<const std::string> names, std::uint32_t experts) {
    std::vector<std::uint64_t> out(experts, 0);
    for (const std::string& name : names) {
        const auto& binding        = reader.directory().bindings.at(name);
        const std::uint64_t values = binding.elements / experts;
        std::size_t e              = 0;
        for (const auto& part : binding.parts) {
            const auto& shape = reader.geometry(part.object).shape;
            const double size = double(artifact::object_bytes(reader.directory().object(part.object))) /
                                double(std::accumulate(shape.begin(), shape.end(), std::uint64_t{1},
                                                       std::multiplies<>()));
            for (auto left = (part.end - part.begin) / values; left > 0; --left) {
                out.at(e++) += std::uint64_t(size * double(values));
            }
        }
        if (e != experts || binding.elements % experts != 0) {
            throw artifact::ArtifactError(name + ": its parts are not whole experts");
        }
    }
    return out;
}

ExpertOwners place_experts(std::uint32_t experts, std::size_t layers,
                           std::span<const std::uint64_t> ends,
                           std::span<const std::vector<std::uint64_t>> counts,
                           std::span<const std::vector<std::uint64_t>> bytes) {
    if (ends.size() < 2 || ends.front() != 0 || ends.back() != experts) {
        throw std::invalid_argument("expert placement: the shares do not cover the experts");
    }
    for (std::size_t r = 0; r + 1 < ends.size(); ++r) {
        if (ends[r + 1] <= ends[r]) {
            throw std::invalid_argument("expert placement: every rank needs an expert");
        }
    }
    if (!counts.empty() && counts.size() != layers) {
        throw std::invalid_argument("expert placement: the routing profile has " +
                                    std::to_string(counts.size()) + " layers, the model " +
                                    std::to_string(layers));
    }
    if (!bytes.empty() && bytes.size() != layers) {
        throw std::invalid_argument("expert placement: sizes of " + std::to_string(bytes.size()) +
                                    " layers, the model has " + std::to_string(layers));
    }
    const std::size_t ranks = ends.size() - 1;
    ExpertOwners owners(layers, std::vector<std::vector<std::uint32_t>>(ranks));
    std::vector<std::uint32_t> order(experts);
    std::vector<double> shares;
    for (std::size_t r = 0; r < ranks; ++r) { shares.push_back(double(ends[r + 1] - ends[r])); }
    for (std::size_t layer = 0; layer < layers; ++layer) {
        std::iota(order.begin(), order.end(), 0U);
        if (!counts.empty()) {
            const auto& routed = counts[layer];
            if (routed.size() != experts) {
                throw std::invalid_argument("expert placement: a profile layer of " +
                                            std::to_string(routed.size()) + " experts, the model's " +
                                            std::to_string(experts));
            }
            std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
                return routed[a] > routed[b];
            });
        }
        std::vector<std::uint64_t> cuts(ends.begin(), ends.end());
        if (!bytes.empty()) {
            std::vector<std::uint64_t> filled; // the bytes of the order's first i + 1 experts
            for (const std::uint32_t e : order) {
                filled.push_back((filled.empty() ? 0 : filled.back()) + bytes[layer].at(e));
            }
            const auto at = split_shares(filled.back(), std::span(filled).first(experts - 1), shares);
            for (std::size_t r = 1; r < ranks; ++r) {
                cuts[r] = std::uint64_t(std::ranges::lower_bound(filled, at[r]) - filled.begin()) + 1;
            }
        }
        for (std::size_t r = 0; r < ranks; ++r) {
            auto& held = owners[layer][r];
            held.assign(order.begin() + std::ptrdiff_t(cuts[r]),
                        order.begin() + std::ptrdiff_t(cuts[r + 1]));
            std::sort(held.begin(), held.end());
        }
    }
    return owners;
}

ExpertOwners place_experts_within_limits(std::uint32_t experts, std::size_t layers,
                                         std::span<const std::uint64_t> ends,
                                         std::span<const std::vector<std::uint64_t>> counts,
                                         std::span<const std::vector<std::uint64_t>> bytes,
                                         std::span<const std::uint64_t> free_bytes,
                                         std::uint64_t first) {
    ExpertOwners owners = place_experts(experts, layers, ends, counts, bytes);
    if (free_bytes.empty() || bytes.empty()) { return owners; }
    const std::size_t ranks = ends.size() - 1;
    if (free_bytes.size() != ranks) {
        throw std::invalid_argument("expert placement: limits need one entry per rank");
    }

    // Reconstruct each layer's placement order and boundary cuts so any adjustment preserves both
    // the routing profile order and the minimum of one expert per rank.
    std::vector<std::vector<std::uint32_t>> orders(layers, std::vector<std::uint32_t>(experts));
    std::vector<std::vector<std::uint64_t>> layer_cuts(layers, std::vector<std::uint64_t>(ranks + 1, 0));
    std::vector<std::uint64_t> rank_bytes(ranks, 0);
    rank_bytes[0] = first;
    for (std::size_t layer = 0; layer < layers; ++layer) {
        auto& order = orders[layer];
        std::iota(order.begin(), order.end(), 0U);
        if (!counts.empty()) {
            const auto& routed = counts[layer];
            std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
                return routed[a] > routed[b];
            });
        }
        std::uint64_t pos = 0;
        for (std::size_t r = 0; r < ranks; ++r) {
            layer_cuts[layer][r] = pos;
            pos += owners[layer][r].size();
            for (const std::uint32_t e : owners[layer][r]) { rank_bytes[r] += bytes[layer].at(e); }
        }
        layer_cuts[layer][ranks] = pos;
    }

    const auto fits_all = [&]() {
        for (std::size_t r = 0; r < ranks; ++r) {
            if (rank_bytes[r] > free_bytes[r]) { return false; }
        }
        return true;
    };
    if (fits_all()) { return owners; }

    // Try a smart greedy pass first: when an over-budget rank can cover its deficit in one
    // boundary move, pick the smallest such move that fits; otherwise pick the largest fitting
    // boundary move. If greedy gets stuck (for example on a subset-sum combination), fall back to
    // bounded backtracking over distinct-size boundary moves.
    const auto initial_cuts  = layer_cuts;
    const auto initial_bytes = rank_bytes;

    const auto apply_move = [&](std::vector<std::vector<std::uint64_t>>& cuts,
                                std::vector<std::uint64_t>& rbytes, std::size_t r,
                                std::size_t layer, int dir, std::uint64_t sz) {
        if (dir < 0) {
            ++cuts[layer][r];
            rbytes[r] -= sz;
            rbytes[r - 1] += sz;
        } else {
            --cuts[layer][r + 1];
            rbytes[r] -= sz;
            rbytes[r + 1] += sz;
        }
    };

    bool moved = true;
    while (!fits_all() && moved) {
        moved = false;
        for (std::size_t r = 0; r < ranks; ++r) {
            while (rank_bytes[r] > free_bytes[r]) {
                const std::uint64_t deficit = rank_bytes[r] - free_bytes[r];
                std::size_t cover_layer = layers, part_layer = layers;
                int cover_dir = 0, part_dir = 0;
                std::uint64_t cover_sz = std::numeric_limits<std::uint64_t>::max();
                std::uint64_t part_sz  = 0;
                for (std::size_t layer = 0; layer < layers; ++layer) {
                    const std::uint64_t lo = layer_cuts[layer][r];
                    const std::uint64_t hi = layer_cuts[layer][r + 1];
                    if (hi - lo <= 1) { continue; }
                    auto consider = [&](int dir, std::uint64_t sz, std::size_t neighbor) {
                        if (rank_bytes[neighbor] + sz > free_bytes[neighbor]) { return; }
                        if (sz >= deficit) {
                            if (sz < cover_sz) {
                                cover_sz    = sz;
                                cover_layer = layer;
                                cover_dir   = dir;
                            }
                        } else if (sz > part_sz) {
                            part_sz    = sz;
                            part_layer = layer;
                            part_dir   = dir;
                        }
                    };
                    if (r > 0) { consider(-1, bytes[layer].at(orders[layer][lo]), r - 1); }
                    if (r + 1 < ranks) {
                        consider(+1, bytes[layer].at(orders[layer][hi - 1]), r + 1);
                    }
                }
                if (cover_layer != layers) {
                    apply_move(layer_cuts, rank_bytes, r, cover_layer, cover_dir, cover_sz);
                    moved = true;
                } else if (part_layer != layers) {
                    apply_move(layer_cuts, rank_bytes, r, part_layer, part_dir, part_sz);
                    moved = true;
                } else {
                    break;
                }
            }
        }
    }

    if (!fits_all()) {
        layer_cuts       = initial_cuts;
        rank_bytes       = initial_bytes;
        std::size_t step = 0;
        constexpr std::size_t kMaxSearchSteps = 256;
        constexpr int kMaxSearchDepth         = 8;
        std::function<bool(int)> search       = [&](int depth) -> bool {
            if (fits_all()) { return true; }
            if (depth <= 0 || step >= kMaxSearchSteps) { return false; }
            ++step;
            std::size_t r = ranks;
            for (std::size_t i = 0; i < ranks; ++i) {
                if (rank_bytes[i] > free_bytes[i]) {
                    r = i;
                    break;
                }
            }
            if (r == ranks) { return true; }
            struct Candidate {
                std::size_t layer;
                int dir;
                std::uint64_t sz;
            };
            std::vector<Candidate> cands;
            // Two layers are equivalent for the remaining `depth` moves in `dir` only when
            // their full reachable boundary sequence of up to `depth` experts is identical.
            std::set<std::pair<int, std::vector<std::uint64_t>>> seen;
            for (std::size_t layer = 0; layer < layers; ++layer) {
                const std::uint64_t lo = layer_cuts[layer][r];
                const std::uint64_t hi = layer_cuts[layer][r + 1];
                if (hi - lo <= 1) { continue; }
                const std::uint64_t take =
                    std::min<std::uint64_t>(hi - lo - 1, static_cast<std::uint64_t>(depth));
                auto add = [&](int dir, std::size_t neighbor) {
                    const std::uint64_t sz =
                        dir < 0 ? bytes[layer].at(orders[layer][lo])
                                : bytes[layer].at(orders[layer][hi - 1]);
                    if (rank_bytes[neighbor] + sz > free_bytes[neighbor]) { return; }
                    std::vector<std::uint64_t> sig;
                    sig.reserve(static_cast<std::size_t>(take) + 1);
                    if (ranks > 2) { sig.push_back(hi - lo); }
                    for (std::uint64_t k = 0; k < take; ++k) {
                        const std::uint64_t idx = dir < 0 ? lo + k : hi - 1 - k;
                        sig.push_back(bytes[layer].at(orders[layer][idx]));
                    }
                    if (seen.emplace(dir, std::move(sig)).second) {
                        cands.push_back({layer, dir, sz});
                    }
                };
                if (r > 0) { add(-1, r - 1); }
                if (r + 1 < ranks) { add(+1, r + 1); }
            }
            for (const auto& c : cands) {
                apply_move(layer_cuts, rank_bytes, r, c.layer, c.dir, c.sz);
                if (search(depth - 1)) { return true; }
                // Undo move.
                if (c.dir < 0) {
                    --layer_cuts[c.layer][r];
                    rank_bytes[r] += c.sz;
                    rank_bytes[r - 1] -= c.sz;
                } else {
                    ++layer_cuts[c.layer][r + 1];
                    rank_bytes[r] += c.sz;
                    rank_bytes[r + 1] -= c.sz;
                }
            }
            return false;
        };
        (void)search(kMaxSearchDepth);
    }

    if (!fits_all()) {
        throw DeviceMemoryExhausted(
            "expert parallelism: unequal expert placement exceeds device free memory limits");
    }

    for (std::size_t layer = 0; layer < layers; ++layer) {
        const auto& order = orders[layer];
        for (std::size_t r = 0; r < ranks; ++r) {
            auto& held = owners[layer][r];
            held.assign(order.begin() + std::ptrdiff_t(layer_cuts[layer][r]),
                        order.begin() + std::ptrdiff_t(layer_cuts[layer][r + 1]));
            std::sort(held.begin(), held.end());
        }
    }
    return owners;
}

std::string describe_expert_owners(const ExpertOwners& owners,
                                   std::span<const std::vector<std::uint64_t>> counts) {
    if (owners.empty()) { return {}; }
    const std::size_t ranks = owners.front().size();
    const auto consecutive  = [](const std::vector<std::uint32_t>& held) {
        return !held.empty() && held.back() - held.front() + 1 == held.size();
    };
    bool runs = true;
    for (const auto& layer : owners) {
        for (std::size_t r = 0; r < ranks; ++r) {
            runs = runs && consecutive(layer[r]) && layer[r] == owners.front()[r];
        }
    }
    std::string out;
    if (runs) {
        for (std::size_t r = 0; r < ranks; ++r) {
            const auto& held = owners.front()[r];
            out += (r == 0 ? "" : ", ") + std::to_string(held.front()) + "-" +
                   std::to_string(held.back());
        }
        return out;
    }
    std::vector<double> share(ranks, 0.0);
    double total = 0;
    for (std::size_t layer = 0; layer < owners.size() && layer < counts.size(); ++layer) {
        for (std::size_t r = 0; r < ranks; ++r) {
            for (const std::uint32_t e : owners[layer][r]) {
                share[r] += double(counts[layer][e]);
                total += double(counts[layer][e]);
            }
        }
    }
    for (std::size_t r = 0; r < ranks; ++r) {
        std::size_t least = owners.front()[r].size(), most = least;
        for (const auto& layer : owners) {
            least = std::min(least, layer[r].size());
            most  = std::max(most, layer[r].size());
        }
        out += (r == 0 ? "" : ", ") + std::to_string(least) +
               (most != least ? " to " + std::to_string(most) : "");
        if (counts.empty()) { continue; }
        char percent[32];
        std::snprintf(percent, sizeof(percent), "%.1f%%", total > 0 ? 100.0 * share[r] / total : 0.0);
        out += r == 0 ? " (" + std::string(percent) + " of the profile's routes)"
                      : " (" + std::string(percent) + ")";
    }
    return counts.empty() ? out + " a block" : out;
}

} // namespace ninfer::models
