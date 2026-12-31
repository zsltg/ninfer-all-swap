#include "models/qwen3_5/program/prefix/hybrid_host_layout.h"
#include "models/qwen3_5/program/prefix/hybrid_host_slab.h"

#include <stdexcept>

namespace ninfer::models::qwen3_5::detail {

HybridHostLayout plan_hybrid_host_layout(const KVPageGeometry& text, const KVPageGeometry* backend,
                                         const StateImageHostLayout& image) {
    const auto image_bytes = image.image_bytes;
    if (image_bytes == 0) { throw std::invalid_argument("hybrid Host layout has no StateImage"); }
    HybridHostLayout out;
    out.text                = plan_host_kv_page_layout(text);
    std::size_t bytes       = out.text.page_stride;
    out.block_record_bytes = out.text.page_stride;
    out.text_payload       = plan_host_kv_transfer_work(out.text, 1, 1).payload_bytes;
    out.image_payload      = state_image_transfer_work(image).payload_bytes;
    if (backend != nullptr) {
        out.backend        = plan_host_kv_page_layout(*backend);
        out.backend_offset = align_hybrid_host_slab(bytes);
        bytes              = out.backend_offset + out.backend->page_stride;
        out.block_record_bytes += out.backend->page_stride;
        out.backend_payload = plan_host_kv_transfer_work(*out.backend, 1, 1).payload_bytes;
    }
    out.slab_bytes  = align_hybrid_host_slab(bytes);
    out.image_bytes = image_bytes;
    out.image_slabs = hybrid_host_image_slabs(image_bytes, out.slab_bytes);
    return out;
}

std::uint32_t hybrid_host_slabs(const HybridHostLayout& layout, std::uint64_t budget_bytes,
                                std::optional<std::uint32_t> images) {
    return hybrid_host_slab_count(layout.slab_bytes, layout.image_slabs, budget_bytes, images);
}

} // namespace ninfer::models::qwen3_5::detail
