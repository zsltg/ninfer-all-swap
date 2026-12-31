#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5::detail {

// Slab records start on page boundaries so every DMA run begins aligned.
inline constexpr std::size_t kHybridHostSlabAlignment = 4096;
// StateImage host regions align on 256-byte boundaries (matching state_image.cpp).
inline constexpr std::size_t kStateImageHostAlignment = 256;

[[nodiscard]] inline std::size_t align_hybrid_host_slab(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - (kHybridHostSlabAlignment - 1U)) {
        throw std::overflow_error("hybrid Host slab size overflows");
    }
    return (bytes + kHybridHostSlabAlignment - 1U) / kHybridHostSlabAlignment *
           kHybridHostSlabAlignment;
}

[[nodiscard]] inline std::size_t align_state_image_host(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - (kStateImageHostAlignment - 1U)) {
        throw std::overflow_error("StateImage host layout overflows");
    }
    return (bytes + kStateImageHostAlignment - 1U) / kStateImageHostAlignment *
           kStateImageHostAlignment;
}

[[nodiscard]] inline std::uint32_t padded_dflash_local_capacity(std::uint32_t capacity) {
    if (capacity == 0) {
        throw std::invalid_argument("StateImage DFlash capacity must be positive");
    }
    constexpr std::uint64_t alignment = 128;
    const std::uint64_t padded =
        (static_cast<std::uint64_t>(capacity) + alignment - 1U) & ~(alignment - 1U);
    if (padded > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("StateImage DFlash padded capacity exceeds int32");
    }
    return static_cast<std::uint32_t>(padded);
}

// Mirror dspine::ring_capacity without pulling CUDA or dspine model headers into CPU estimators.
[[nodiscard]] inline std::uint32_t dspine_ring_capacity(std::uint32_t sliding_window,
                                                        std::uint32_t block_size,
                                                        std::uint32_t max_context) noexcept {
    constexpr std::uint32_t kWindows[] = {2048, 4096, 8192};
    const std::uint64_t reach          = static_cast<std::uint64_t>(max_context) + block_size;
    for (const std::uint32_t window : kWindows) {
        if (window >= sliding_window) { break; }
        if (window >= reach) { return window; }
    }
    return sliding_window;
}

struct HybridStateImageGeometry {
    std::uint32_t linear_layers        = 0;
    std::uint64_t conv_channels        = 0;
    std::uint64_t conv_width           = 0;
    std::uint64_t conv_elem_bytes      = 2;
    std::uint64_t key_head_dim         = 0;
    std::uint64_t value_head_dim       = 0;
    std::uint64_t value_heads          = 0;
    std::uint64_t recurrent_elem_bytes = 4;
    std::uint64_t hidden               = 0;

    struct DFlashLocal {
        std::uint32_t layers   = 0;
        std::uint32_t capacity = 0;
        std::uint32_t kv_heads = 0;
        std::uint32_t head_dim = 0;
    };
    std::optional<DFlashLocal> dflash_local;

    struct SealedEdges {
        std::uint32_t layers          = 0;
        std::uint64_t edge_role_bytes = 0;
    };
    std::optional<SealedEdges> sealed_edges;
};

// Exact packed host byte size of one Qwen3.5 StateImage (matches plan_host_state_image).
[[nodiscard]] inline std::size_t
plan_state_image_host_bytes(const HybridStateImageGeometry& geom) {
    const auto checked_mul = [](std::size_t a, std::size_t b, const char* label) -> std::size_t {
        if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
            throw std::overflow_error(label);
        }
        return a * b;
    };
    const auto checked_add = [](std::size_t a, std::size_t b, const char* label) -> std::size_t {
        if (b > std::numeric_limits<std::size_t>::max() - a) {
            throw std::overflow_error(label);
        }
        return a + b;
    };
    const auto add_region = [&](std::size_t& cursor, std::size_t bytes, const char* label) {
        cursor = align_state_image_host(cursor);
        cursor = checked_add(cursor, bytes, label);
    };

    std::size_t cursor = 0;
    if (geom.linear_layers > 0) {
        const std::size_t conv_layer = checked_mul(
            checked_mul(static_cast<std::size_t>(geom.conv_channels),
                        static_cast<std::size_t>(geom.conv_width),
                        "StateImage host convolution bytes overflow"),
            static_cast<std::size_t>(geom.conv_elem_bytes),
            "StateImage host convolution bytes overflow");
        add_region(cursor,
                   checked_mul(conv_layer, geom.linear_layers,
                               "StateImage host convolution bytes overflow"),
                   "StateImage host convolution");

        const std::size_t rec_layer = checked_mul(
            checked_mul(static_cast<std::size_t>(geom.key_head_dim),
                        static_cast<std::size_t>(geom.value_head_dim),
                        "StateImage host recurrent bytes overflow"),
            checked_mul(static_cast<std::size_t>(geom.value_heads),
                        static_cast<std::size_t>(geom.recurrent_elem_bytes),
                        "StateImage host recurrent bytes overflow"),
            "StateImage host recurrent bytes overflow");
        add_region(cursor,
                   checked_mul(rec_layer, geom.linear_layers,
                               "StateImage host recurrent bytes overflow"),
                   "StateImage host recurrent");
    }
    add_region(cursor,
               checked_mul(static_cast<std::size_t>(geom.hidden), 2U,
                           "StateImage host continuation hidden overflow"),
               "StateImage host continuation hidden");
    if (geom.dflash_local && geom.dflash_local->layers > 0 && geom.dflash_local->capacity > 0 &&
        geom.dflash_local->kv_heads > 0 && geom.dflash_local->head_dim > 0) {
        const std::uint32_t padded = padded_dflash_local_capacity(geom.dflash_local->capacity);
        const std::size_t local_layer = checked_mul(
            checked_mul(static_cast<std::size_t>(geom.dflash_local->head_dim),
                        static_cast<std::size_t>(padded),
                        "StateImage host DFlash local bytes overflow"),
            checked_mul(static_cast<std::size_t>(geom.dflash_local->kv_heads), 2U,
                        "StateImage host DFlash local bytes overflow"),
            "StateImage host DFlash local bytes overflow");
        const std::size_t component =
            checked_mul(local_layer, geom.dflash_local->layers,
                        "StateImage host DFlash local bytes overflow");
        add_region(cursor, component, "StateImage host DFlash local K");
        add_region(cursor, component, "StateImage host DFlash local V");
    }
    if (geom.sealed_edges && geom.sealed_edges->layers > 0 &&
        geom.sealed_edges->edge_role_bytes > 0) {
        const std::size_t edge_bytes =
            checked_mul(static_cast<std::size_t>(geom.sealed_edges->edge_role_bytes),
                        checked_mul(2U, geom.sealed_edges->layers,
                                    "StateImage host edge store bytes overflow"),
                        "StateImage host edge store bytes overflow");
        add_region(cursor, edge_bytes, "StateImage host edge store");
    }
    return align_state_image_host(cursor);
}

[[nodiscard]] inline std::uint32_t hybrid_host_image_slabs(std::size_t image_bytes,
                                                           std::size_t slab_bytes) {
    if (image_bytes == 0 || slab_bytes == 0) {
        throw std::invalid_argument("hybrid Host layout has no StateImage");
    }
    const std::size_t slabs = 1U + (image_bytes - 1U) / slab_bytes;
    if (slabs > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("hybrid StateImage slab count exceeds uint32");
    }
    return static_cast<std::uint32_t>(slabs);
}

// Slabs a Host budget buys. A zero budget disables the Host tier. With separate limits (`images`
// set), buys whole KV slabs plus `image_slabs` slabs per state image. With a combined budget, a
// nonzero budget must hold at least one complete snapshot (image and tail) and one block.
[[nodiscard]] inline std::uint32_t hybrid_host_slab_count(std::size_t slab_bytes,
                                                          std::uint32_t image_slabs,
                                                          std::uint64_t budget_bytes,
                                                          std::optional<std::uint32_t> images = {}) {
    if (!budget_bytes && !images.value_or(0)) { return 0; }
    if (!slab_bytes || (images.value_or(0) && !image_slabs)) {
        throw std::logic_error("hybrid Host layout is empty");
    }
    if (images) {
        const auto limit  = std::numeric_limits<std::uint32_t>::max() / 2U;
        const auto states = std::uint64_t{*images} * image_slabs;
        const auto blocks = budget_bytes / slab_bytes;
        if (states > limit || blocks > limit - states ||
            states + blocks > std::numeric_limits<std::size_t>::max() / slab_bytes) {
            throw std::overflow_error("separate Host capacities exceed the hybrid slab range");
        }
        return static_cast<std::uint32_t>(states + blocks);
    }
    const std::uint64_t slabs   = budget_bytes / slab_bytes;
    const std::uint64_t minimum = static_cast<std::uint64_t>(image_slabs) + 2U;
    if (slabs < minimum) {
        const std::uint64_t minimum_mib = (minimum * slab_bytes + (1ULL << 20U) - 1U) >> 20U;
        throw std::invalid_argument(
            "--host-cache-mib is too small for the hybrid prefix cache: one state snapshot needs " +
            std::to_string(minimum_mib) + " MiB; use at least that or 0 to disable the Host tier");
    }
    if (slabs > std::numeric_limits<std::uint32_t>::max() / 2U) {
        throw std::overflow_error("hybrid Host slab count is not representable");
    }
    return static_cast<std::uint32_t>(slabs);
}

} // namespace ninfer::models::qwen3_5::detail
