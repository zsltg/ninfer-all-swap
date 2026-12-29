#pragma once

// Shared Mistral 5 pipeline stage planner used by both admission estimation (load_estimate.cpp)
// and model loading (models/mistral5/model.cpp). Pure C++ with no CUDA dependencies.

#include "artifact/schema.h"
#include "core/stage_plan.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace ninfer::models::mistral5 {

// Sum the stored bytes of every unique artifact object referenced by a binding whose parameter
// name matches `picked`. Matches models::stored_bytes(reader, picked) and stays invariant to
// opaque object IDs; falls back to scanning tensor object IDs only for synthetic directories
// that have no bindings table.
template <class Predicate>
[[nodiscard]] inline std::uint64_t directory_stored_bytes(const artifact::Directory& directory,
                                                          Predicate&& picked) {
    if (!directory.bindings.empty()) {
        std::set<std::size_t> objects;
        for (const auto& [name, binding] : directory.bindings) {
            if (!picked(name)) { continue; }
            for (const auto& part : binding.parts) {
                if (part.object.index < directory.objects.size()) {
                    objects.insert(part.object.index);
                }
            }
        }
        std::uint64_t total = 0;
        for (const std::size_t index : objects) {
            const std::uint64_t bytes =
                std::visit([](const auto& o) noexcept { return o.bytes; }, directory.objects[index]);
            total = detail::saturating_add(total, bytes);
        }
        return total;
    }
    std::uint64_t total = 0;
    for (const auto& obj : directory.objects) {
        const auto* t = std::get_if<artifact::TensorObject>(&obj);
        if (t && picked(std::string_view(t->id))) {
            total = detail::saturating_add(total, t->bytes);
        }
    }
    return total;
}

struct Mistral5StageCosts {
    std::vector<LayerCost> layers;
    std::uint64_t first_weight_bytes = 0; // non-block loaded weights (+ MTP experts on Device)
    std::uint64_t bank_bytes         = 0; // largest single-layer routed expert bank
};

// Shared calculation of per-block LayerCosts, rank-0 fixed weights, and transfer-bank size for
// Mistral 5 pipeline stages. Used identically by both admission estimation and model loading.
[[nodiscard]] inline Mistral5StageCosts
build_mistral5_stage_costs(const artifact::Directory& directory, std::string_view pattern,
                           const std::function<bool(std::string_view)>& loaded, bool delivered,
                           std::uint64_t attention_state_bytes,
                           std::uint64_t recurrent_state_bytes) {
    constexpr std::uint64_t kParts = 1024;
    Mistral5StageCosts out;
    std::uint64_t placed = 0;
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        if (pattern[i] == 'E') { continue; }
        const std::string block = "text/layers/" + std::to_string(i) + "/";
        const std::uint64_t experts = directory_stored_bytes(
            directory, [&](std::string_view name) { return name.starts_with(block + "experts/w"); });
        LayerCost cost;
        cost.weight_bytes = directory_stored_bytes(
            directory, [&](std::string_view name) {
                return name.starts_with(block) && loaded(name);
            });
        placed         = detail::saturating_add(placed, cost.weight_bytes);
        out.bank_bytes = std::max(out.bank_bytes, experts);
        if (delivered) {
            cost.kv_bytes_per_page_group = (experts + kParts - 1) / kParts;
        } else {
            cost.weight_bytes = detail::saturating_add(cost.weight_bytes, experts);
        }
        cost.state_bytes = pattern[i] == '*'   ? attention_state_bytes
                           : pattern[i] == 'M' ? recurrent_state_bytes
                                               : 0ULL;
        out.layers.push_back(cost);
    }
    const std::uint64_t total_loaded = directory_stored_bytes(directory, loaded);
    out.first_weight_bytes = total_loaded > placed ? total_loaded - placed : 0ULL;
    if (loaded("mtp/layers/0/gate/weight")) {
        const std::uint64_t experts = directory_stored_bytes(
            directory, [](std::string_view name) {
                return name.starts_with("mtp/layers/0/experts/w");
            });
        if (delivered) {
            if (!out.layers.empty()) {
                out.layers.front().kv_bytes_per_page_group = detail::saturating_add(
                    out.layers.front().kv_bytes_per_page_group, (experts + kParts - 1) / kParts);
            }
        } else {
            out.first_weight_bytes = detail::saturating_add(out.first_weight_bytes, experts);
        }
    }
    return out;
}

// Initial prompt chunk ceiling for Mistral 5 (matching mistral5_core.cpp).
[[nodiscard]] constexpr std::uint32_t
mistral5_prompt_chunk_ceiling(std::uint32_t prefill_chunk, std::uint32_t max_context) noexcept {
    return std::min({8192U, prefill_chunk ? prefill_chunk : 8192U, std::max(256U, max_context)});
}

// GPU 0 vision buffers (activations, per-sequence image embeddings, MTP prompt-chunk image_input
// when both vision and MTP are active, and the 2-block streaming window when vision is streamed).
// Shared by admission estimation and model loading.
[[nodiscard]] inline std::uint64_t
mistral5_vision_buffer_bytes(const artifact::Directory& directory, bool enable_vision,
                             bool stream_vision, bool mtp_active, std::uint32_t prompt_chunk,
                             std::uint32_t max_context, std::uint32_t vision_max_merged_tokens,
                             std::uint32_t max_concurrency, std::uint64_t hidden_dim) {
    if (!enable_vision) { return 0ULL; }
    const std::uint64_t cells = std::min<std::uint32_t>(
        {3025U, max_context, vision_max_merged_tokens ? vision_max_merged_tokens : 3025U});
    const std::uint64_t activations =
        detail::saturating_mul(4ULL * 8ULL * 2048ULL * sizeof(std::uint16_t), cells);
    const std::uint64_t embeddings = detail::saturating_mul(
        detail::saturating_mul(std::uint64_t(max_concurrency), cells),
        detail::saturating_mul(hidden_dim, sizeof(std::uint16_t)));
    const std::uint64_t mtp_image_input =
        mtp_active ? detail::saturating_mul(
                         std::uint64_t(prompt_chunk),
                         detail::saturating_mul(hidden_dim, sizeof(std::uint16_t)))
                   : 0ULL;
    std::uint64_t total =
        detail::saturating_add(detail::saturating_add(activations, embeddings), mtp_image_input);
    if (stream_vision) {
        const std::uint64_t block0 = directory_stored_bytes(directory, [](std::string_view name) {
            return name.starts_with("vision/vision_encoder/transformer/layers/0/");
        });
        total = detail::saturating_add(total, detail::saturating_mul(2ULL, block0));
    }
    return total;
}

struct StagePoolConstraint {
    std::uint64_t kv_page_budget_bytes = 0; // 0 => no KV page pool
    std::uint64_t attention_row_bytes  = 0; // bytes per token per '*' attention layer
    std::uint64_t mtp_row_bytes        = 0; // 1280 when MTP active (stage 0 only), else 0
    std::uint64_t max_context          = 0;
    std::vector<std::uint64_t> granules;    // per-stage VMM allocation unit (bytes)
};

[[nodiscard]] inline std::string pattern_block_kinds(std::string_view pattern) {
    std::string out;
    out.reserve(pattern.size());
    for (const char c : pattern) {
        if (c != 'E') { out.push_back(c); }
    }
    return out;
}

[[nodiscard]] inline std::uint64_t stage_pool_granule(std::size_t stage,
                                                      const StagePoolConstraint& pool) noexcept {
    constexpr std::uint64_t kDefaultGranule = std::uint64_t{2} << 20;
    if (stage < pool.granules.size() && pool.granules[stage] > 0) { return pool.granules[stage]; }
    return kDefaultGranule;
}

[[nodiscard]] inline std::uint64_t stage_pool_capacity(std::size_t stage,
                                                       const StagePoolConstraint& pool) noexcept {
    const std::uint64_t g = stage_pool_granule(stage, pool);
    return (pool.kv_page_budget_bytes / g) * g;
}

[[nodiscard]] inline std::uint64_t stage_kv_min_bytes(std::size_t stage,
                                                      std::uint64_t attn_layers,
                                                      const StagePoolConstraint& pool) noexcept {
    const std::uint64_t g = stage_pool_granule(stage, pool);
    const std::uint64_t per_tok =
        detail::saturating_add(detail::saturating_mul(attn_layers, pool.attention_row_bytes),
                               stage == 0 ? pool.mtp_row_bytes : 0ULL);
    const std::uint64_t raw = detail::saturating_mul(per_tok, pool.max_context);
    if (raw == 0 || g == 0) { return raw; }
    if (raw > std::numeric_limits<std::uint64_t>::max() - (g - 1)) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return ((raw + g - 1) / g) * g;
}

[[nodiscard]] inline std::optional<StagePlan>
plan_mistral5_stages(std::string_view pattern, std::span<const LayerCost> layers,
                     std::uint64_t first_fixed_bytes, std::uint64_t every_fixed_bytes,
                     std::span<const std::uint64_t> workspaces,
                     std::span<const std::uint64_t> free_bytes,
                     const StagePoolConstraint& pool) {
    if (layers.empty() || free_bytes.empty() || free_bytes.size() > layers.size()) {
        return std::nullopt;
    }
    const std::string kinds = pattern_block_kinds(pattern);
    if (kinds.size() != layers.size()) { return std::nullopt; }

    // Prefix sums of '*' (attention) and 'M' (recurrent) blocks so range checks are O(1).
    std::vector<std::uint32_t> attn_prefix(kinds.size() + 1, 0);
    std::vector<std::uint32_t> gdp_prefix(kinds.size() + 1, 0);
    for (std::size_t i = 0; i < kinds.size(); ++i) {
        attn_prefix[i + 1] = attn_prefix[i] + (kinds[i] == '*' ? 1U : 0U);
        gdp_prefix[i + 1]  = gdp_prefix[i] + (kinds[i] == 'M' ? 1U : 0U);
    }

    const auto allowed = [&](std::size_t stage, std::uint32_t begin, std::uint32_t end) noexcept {
        const std::uint32_t attn = attn_prefix[end] - attn_prefix[begin];
        const std::uint32_t gdp  = gdp_prefix[end] - gdp_prefix[begin];
        if (attn == 0 || gdp == 0) { return false; }
        if (pool.kv_page_budget_bytes > 0) {
            const std::uint64_t min_bytes = stage_kv_min_bytes(stage, attn, pool);
            const std::uint64_t cap_bytes = stage_pool_capacity(stage, pool);
            if (min_bytes > 0 && cap_bytes < min_bytes) { return false; }
        }
        return true;
    };

    for (const std::uint64_t workspace : workspaces) {
        std::vector<StageBudget> budgets;
        budgets.reserve(free_bytes.size());
        for (std::size_t rank = 0; rank < free_bytes.size(); ++rank) {
            budgets.push_back(StageBudget{
                .available_bytes = free_bytes[rank],
                .fixed_bytes     = detail::saturating_add(
                    workspace, detail::saturating_add(every_fixed_bytes,
                                                      rank == 0 ? first_fixed_bytes : 0ULL)),
            });
        }
        try {
            return solve_stage_plan(layers, budgets, allowed).plan;
        } catch (const std::runtime_error&) {}
    }

    // If real free_bytes couldn't fit weights+workspace, still find a pool-valid & complete split
    // under unbounded capacity (preserving relative device proportions) so admission and loading
    // agree on the split and report the true device-memory shortage rather than a pool failure.
    if (!workspaces.empty()) {
        std::uint64_t max_free = 0;
        for (const std::uint64_t f : free_bytes) { max_free = std::max(max_free, f); }
        constexpr std::uint64_t kVirtualCap = std::uint64_t{1} << 48; // 256 TiB
        std::vector<StageBudget> budgets;
        budgets.reserve(free_bytes.size());
        for (std::size_t rank = 0; rank < free_bytes.size(); ++rank) {
            const double rel =
                max_free > 0 && free_bytes[rank] > 0
                    ? static_cast<double>(free_bytes[rank]) / static_cast<double>(max_free)
                    : 1.0;
            budgets.push_back(StageBudget{
                .available_bytes =
                    std::max<std::uint64_t>(1ULL, static_cast<std::uint64_t>(rel * kVirtualCap)),
                .fixed_bytes = detail::saturating_add(
                    workspaces.back(),
                    detail::saturating_add(every_fixed_bytes,
                                           rank == 0 ? first_fixed_bytes : 0ULL)),
            });
        }
        try {
            return solve_stage_plan(layers, budgets, allowed).plan;
        } catch (const std::runtime_error&) {}
    }
    return std::nullopt;
}

} // namespace ninfer::models::mistral5
