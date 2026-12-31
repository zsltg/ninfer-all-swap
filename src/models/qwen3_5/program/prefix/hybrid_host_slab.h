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

[[nodiscard]] inline std::size_t align_hybrid_host_slab(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - (kHybridHostSlabAlignment - 1U)) {
        throw std::overflow_error("hybrid Host slab size overflows");
    }
    return (bytes + kHybridHostSlabAlignment - 1U) / kHybridHostSlabAlignment *
           kHybridHostSlabAlignment;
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
