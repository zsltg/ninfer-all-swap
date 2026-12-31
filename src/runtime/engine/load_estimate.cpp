#include "runtime/engine/load_estimate.h"

#include "artifact/reader.h"
#include "core/paged_kv_storage.h"
#include "core/sealed_kv.h"
#include "models/dspine/config.h"
#include "models/mistral5/stage_plan.h"
#include "models/qwen3_5/program/prefix/hybrid_host_slab.h"
#include "runtime/contract/draft_round.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/engine/memory_budget.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::runtime {
namespace {

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
// Conservative cold-estimate transient staging buffer during artifact upload (256 MiB).
constexpr std::uint64_t kDefaultUploadStagingBytes = 256ULL * kMiB;
// Conservative cold-estimate per-device workspace baseline when family-specific workspace is
// not yet specialized (256 MiB).
constexpr std::uint64_t kDefaultWorkspaceBytes = 256ULL * kMiB;
// Conservative cold-estimate CUDA Graph driver allowance when enabled and unset (256 MiB).
constexpr std::uint64_t kDefaultCudaGraphEstimateBytes = 256ULL * kMiB;
// Minimum functional transfer banks per GPU when routed experts live off-GPU (256 MiB).
constexpr std::uint64_t kMinimumExpertBankBytes = 256ULL * kMiB;
// Default host pinned delivery buffer for off-GPU routed experts (128 MiB).
constexpr std::uint64_t kDefaultExpertPinnedDeliveryBytes = 128ULL * kMiB;
// Default RAM budget for NgramResidency::RamHot when unset (4 GiB).
constexpr std::uint64_t kDefaultNgramRamHotBytes = std::uint64_t{4} << 30;
// Default small host row cache for disk n-gram / Engram reads (64 MiB).
constexpr std::uint64_t kDefaultNgramDiskCacheBytes = 64ULL * kMiB;

std::uint64_t sat_add(std::uint64_t a, std::uint64_t b) noexcept {
    const std::uint64_t max = std::numeric_limits<std::uint64_t>::max();
    return b > max - a ? max : a + b;
}

std::uint64_t sat_mul(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0 || b == 0) { return 0; }
    const std::uint64_t max = std::numeric_limits<std::uint64_t>::max();
    return a > max / b ? max : a * b;
}

std::string format_mib(std::uint64_t bytes) {
    const std::uint64_t mib = (bytes + kMiB - 1) / kMiB;
    return std::to_string(mib) + " MiB";
}

std::string read_architecture(const artifact::Directory& directory) {
    const auto text = directory.components.find("text");
    if (text == directory.components.end()) {
        throw std::invalid_argument("artifact directory has no 'text' component");
    }
    const auto& config = text->second.config;
    if (config.is_object() && config.contains("architectures") &&
        config.at("architectures").is_array() && !config.at("architectures").empty() &&
        config.at("architectures")[0].is_string()) {
        return config.at("architectures")[0].get<std::string>();
    }
    throw std::invalid_argument("artifact text component config lacks 'architectures'");
}

bool is_qwen35_core(std::string_view architecture) noexcept {
    return architecture == "Qwen3_5ForCausalLM" || architecture == "Qwen3_5MoeForCausalLM";
}

bool starts_with(std::string_view text, std::string_view prefix) noexcept {
    return text.size() >= prefix.size() && text.substr(0, prefix.size()) == prefix;
}

bool ends_with(std::string_view text, std::string_view suffix) noexcept {
    return text.size() >= suffix.size() &&
           text.substr(text.size() - suffix.size(), suffix.size()) == suffix;
}

bool contains(std::string_view text, std::string_view needle) noexcept {
    return text.find(needle) != std::string_view::npos;
}

enum class TensorRole : std::uint8_t {
    TextCore,
    TokenEmbedding,
    RoutedExpert,
    Vision,
    DrafterMtp,
    DrafterProposal,
    DrafterDFlash,
    DrafterDFly2,
    DrafterDSpark,
    DrafterDSpine,
    DrafterEagle3,
    NgramTable,
    LoopAdapter,
};

// Classify a v3 parameter binding name (slash-separated, e.g. text/layers/0/moe/experts/0/gate
// or text/layers/0/moe/gate_up) or standalone tensor id (dot-separated in unit fixtures).
TensorRole classify_tensor(std::string_view id) noexcept {
    if (starts_with(id, "vision/") || starts_with(id, "vision.") || starts_with(id, "visual.") ||
        starts_with(id, "mmproj.")) {
        return TensorRole::Vision;
    }
    if (starts_with(id, "mtp/") || starts_with(id, "mtp.")) { return TensorRole::DrafterMtp; }
    if (starts_with(id, "proposal/") || starts_with(id, "proposal.")) {
        return TensorRole::DrafterProposal;
    }
    if (starts_with(id, "dflash/") || starts_with(id, "dflash2/") || starts_with(id, "dflash.") ||
        starts_with(id, "dflash2.")) {
        return TensorRole::DrafterDFlash;
    }
    if (starts_with(id, "dfly2/") || starts_with(id, "dfly2.")) {
        return TensorRole::DrafterDFly2;
    }
    if (starts_with(id, "dspark/") || starts_with(id, "dspark.")) {
        return TensorRole::DrafterDSpark;
    }
    if (starts_with(id, "dspine/") || starts_with(id, "dspine.")) {
        return TensorRole::DrafterDSpine;
    }
    if (starts_with(id, "eagle3/") || starts_with(id, "eagle3.")) {
        return TensorRole::DrafterEagle3;
    }
    if (starts_with(id, "loop/") || starts_with(id, "loop.")) { return TensorRole::LoopAdapter; }
    if (starts_with(id, "ngram/") || starts_with(id, "engram/") || starts_with(id, "ngram.") ||
        starts_with(id, "engram.") || contains(id, "ngram_table") || contains(id, "engram_table")) {
        return TensorRole::NgramTable;
    }
    // Text routed experts across all MoE families:
    // - Qwen3.5 MoE, Qwen4Exp, Edge0: text/layers/*/moe/experts/*
    // - Gemma 4, Flint, Hy4-Flash, Inkling 2, DeepSeek-V4.1: text/layers/*/moe/gate_up, /moe/down
    // - Mistral 5 Nano and Flash: text/layers/*/experts/w1, /experts/w2 (shared_experts/* stays core)
    // - Legacy/synthetic fixtures: .experts., .routed_experts., .latent_experts., experts_
    if (contains(id, "/moe/experts/") || ends_with(id, "/moe/gate_up") ||
        ends_with(id, "/moe/gate") || ends_with(id, "/moe/up") ||
        ends_with(id, "/moe/down") || contains(id, "/moe/gate_up/") ||
        contains(id, "/moe/gate/") || contains(id, "/moe/up/") ||
        contains(id, "/moe/down/") || ends_with(id, "/experts/w1") ||
        ends_with(id, "/experts/w2") || contains(id, "/experts/w1/") ||
        contains(id, "/experts/w2/") || contains(id, ".experts.") ||
        contains(id, ".routed_experts.") || contains(id, ".latent_experts.") ||
        contains(id, "experts_")) {
        return TensorRole::RoutedExpert;
    }
    if (contains(id, "embed_tokens") || contains(id, "token_embedding") ||
        contains(id, "tok_embeddings")) {
        return TensorRole::TokenEmbedding;
    }
    return TensorRole::TextCore;
}

bool drafter_role_active(TensorRole role, const SpeculativeOptions& speculative) noexcept {
    switch (role) {
    case TensorRole::DrafterMtp:
        return speculative.backend == SpeculativeBackend::Mtp ||
               speculative.backend == SpeculativeBackend::DMtp;
    case TensorRole::DrafterProposal:
        return speculative.backend != SpeculativeBackend::None &&
               speculative.proposal_head != ProposalHead::Full;
    case TensorRole::DrafterDFlash:
        return speculative.backend == SpeculativeBackend::DFlash ||
               speculative.backend == SpeculativeBackend::DFlash2;
    case TensorRole::DrafterDFly2:
        return speculative.backend == SpeculativeBackend::DFly2;
    case TensorRole::DrafterDSpark:
        return speculative.backend == SpeculativeBackend::DSpark;
    case TensorRole::DrafterDSpine:
        return speculative.backend == SpeculativeBackend::DSpine;
    case TensorRole::DrafterEagle3:
        return speculative.backend == SpeculativeBackend::Eagle3;
    default:
        return false;
    }
}

// Bytes per element (numerator / denominator) for KV cache storage formats.
std::pair<std::uint64_t, std::uint64_t> kv_element_ratio(KvCacheStorage storage) noexcept {
    switch (storage) {
    case KvCacheStorage::BFloat16:
    case KvCacheStorage::Float16:
        return {2, 1};
    case KvCacheStorage::Bf16Packed:
        return {392, 256};
    case KvCacheStorage::Int8Group64:
    case KvCacheStorage::Fp8E4M3Row256:
    case KvCacheStorage::Mxfp8:
        return {1, 1};
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return {3, 4}; // average of 8-bit K and 4-bit V
    case KvCacheStorage::Nvfp4Group16:
    case KvCacheStorage::RotatedLloyd4KeyInt4Value:
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
        return {1, 2};
    case KvCacheStorage::RotatedE8RootKeyInt4Value:
        return {3, 8}; // average of 2-bit K and 4-bit V
    }
    return {2, 1};
}

std::uint64_t json_u64(const artifact::Json& object, std::string_view key,
                       std::uint64_t fallback = 0) noexcept {
    if (!object.is_object()) { return fallback; }
    const auto found = object.find(std::string(key));
    if (found == object.end()) { return fallback; }
    if (found->is_number_unsigned()) { return found->get<std::uint64_t>(); }
    if (found->is_number_integer()) {
        const auto value = found->get<std::int64_t>();
        return value > 0 ? static_cast<std::uint64_t>(value) : fallback;
    }
    return fallback;
}

// Normalize per-device split weights across `devices`. Uses explicit tensor_split or stage_layers
// when valid, otherwise splits evenly.
std::vector<double> device_shares(const EngineOptions& options, std::size_t count) {
    if (count <= 1) { return {1.0}; }
    if (options.tensor_split.size() == count) {
        double sum = 0.0;
        bool valid = true;
        for (const double value : options.tensor_split) {
            if (!(value > 0.0) || !std::isfinite(value)) {
                valid = false;
                break;
            }
            sum += value;
        }
        if (valid && sum > 0.0) {
            std::vector<double> shares;
            shares.reserve(count);
            for (const double value : options.tensor_split) { shares.push_back(value / sum); }
            return shares;
        }
    }
    if (options.stage_layers.size() == count) {
        std::uint64_t sum = 0;
        bool valid        = true;
        for (const std::uint32_t layers : options.stage_layers) {
            if (layers == 0) {
                valid = false;
                break;
            }
            sum += layers;
        }
        if (valid && sum > 0) {
            std::vector<double> shares;
            shares.reserve(count);
            for (const std::uint32_t layers : options.stage_layers) {
                shares.push_back(static_cast<double>(layers) / static_cast<double>(sum));
            }
            return shares;
        }
    }
    return std::vector<double>(count, 1.0 / static_cast<double>(count));
}

std::vector<std::uint64_t> split_bytes(std::uint64_t total, const std::vector<double>& shares) {
    const std::size_t count = shares.size();
    std::vector<std::uint64_t> out(count, 0);
    if (count == 0 || total == 0) { return out; }
    if (count == 1) {
        out[0] = total;
        return out;
    }
    std::uint64_t assigned = 0;
    for (std::size_t i = 0; i + 1 < count; ++i) {
        const auto part = static_cast<std::uint64_t>(
            std::llround(static_cast<double>(total) * shares[i]));
        const std::uint64_t clamped = std::min(part, total - assigned);
        out[i]                      = clamped;
        assigned += clamped;
    }
    out[count - 1] = total - assigned;
    return out;
}

std::vector<DeviceMemoryCeiling>
live_device_totals(const MemorySummary& memory) {
    std::vector<DeviceMemoryCeiling> out;
    if (!memory.devices.empty()) {
        out.reserve(memory.devices.size());
        for (const DeviceMemorySummary& dev : memory.devices) {
            const std::uint64_t total = sat_add(
                sat_add(dev.weights.capacity_bytes, dev.sequence.capacity_bytes),
                sat_add(dev.workspace.capacity_bytes, dev.expert_cache_bytes));
            out.push_back({.device = dev.device, .budget_bytes = total});
        }
        return out;
    }
    const std::uint64_t total = sat_add(
        sat_add(memory.weights.capacity_bytes, memory.sequence.capacity_bytes),
        sat_add(memory.workspace.capacity_bytes, memory.expert_cache_bytes));
    out.push_back({.device = memory.device, .budget_bytes = total});
    return out;
}

std::vector<DeviceMemoryCeiling>
scale_device_bytes(const std::vector<DeviceMemoryCeiling>& totals,
                   std::uint64_t target_total) {
    if (totals.empty()) { return {}; }
    std::uint64_t sum = 0;
    for (const DeviceMemoryCeiling& dev : totals) { sum = sat_add(sum, dev.budget_bytes); }
    std::vector<double> shares;
    shares.reserve(totals.size());
    for (const DeviceMemoryCeiling& dev : totals) {
        shares.push_back(sum > 0 ? static_cast<double>(dev.budget_bytes) / static_cast<double>(sum)
                                 : 1.0 / static_cast<double>(totals.size()));
    }
    const std::vector<std::uint64_t> parts = split_bytes(target_total, shares);
    std::vector<DeviceMemoryCeiling> out;
    out.reserve(totals.size());
    for (std::size_t i = 0; i < totals.size(); ++i) {
        out.push_back({.device = totals[i].device, .budget_bytes = parts[i]});
    }
    return out;
}

std::uint64_t total_device_weight_capacity(const MemorySummary& memory) noexcept {
    if (!memory.devices.empty()) {
        std::uint64_t total = 0;
        for (const auto& d : memory.devices) { total = sat_add(total, d.weights.capacity_bytes); }
        return total;
    }
    return memory.weights.capacity_bytes;
}

std::pair<std::uint64_t, std::uint64_t>
live_host_resident_bytes(const MemorySummary& memory, const ResidencyStatus& residency,
                         std::uint64_t host_expert_bytes, std::uint64_t host_ngram_bytes,
                         std::optional<ModelSuspendOptions> suspend = std::nullopt) {
    const std::uint64_t kv_host = sat_add(
        memory.kv_host_tier_bytes,
        memory.host_kv_pinned_bytes.value_or(memory.host_kv_capacity_bytes));
    const std::uint64_t state_host =
        sat_mul(memory.host_state_capacity_slots, memory.host_state_image_bytes);
    const std::uint64_t cache_host =
        memory.host_cache_budget_bytes > 0 ? memory.host_cache_budget_bytes
                                           : sat_add(kv_host, state_host);
    const std::uint64_t pinned_base = sat_add(cache_host, host_expert_bytes);
    const bool snapshot_is_pinned   = suspend
                                          ? (suspend->snapshot_memory == SuspendSnapshotMemory::Pinned)
                                          : (residency.host_reserved_bytes > 0);
    const std::uint64_t pinned_snapshot = snapshot_is_pinned ? residency.host_reserved_bytes : 0ULL;
    const std::uint64_t pinned_total    = sat_add(pinned_base, pinned_snapshot);
    const std::uint64_t pageable_snapshot =
        residency.state != ModelResidency::Suspended
            ? 0ULL
            : (snapshot_is_pinned
                   ? (residency.host_snapshot_bytes > residency.host_reserved_bytes
                          ? residency.host_snapshot_bytes - residency.host_reserved_bytes
                          : 0ULL)
                   : std::max(residency.host_snapshot_bytes, residency.host_reserved_bytes));
    const std::uint64_t ram_total =
        sat_add(sat_add(pinned_total, host_ngram_bytes), pageable_snapshot);
    return {ram_total, pinned_total};
}

struct FamilyKvAndState {
    std::uint64_t total_kv_bytes             = 0;
    std::uint64_t pooled_kv_bytes            = 0;
    std::uint64_t fixed_kv_bytes             = 0;
    std::uint64_t one_seq_pooled_kv_bytes    = 0;
    std::uint64_t pool_unit_bytes            = 0;
    std::uint64_t qwen4_one_seq_pages        = 0;
    std::uint64_t per_seq_kv_bytes           = 0;
    std::uint64_t total_state_bytes          = 0;
    std::uint64_t snapshot_bytes_total       = 0;
    std::uint64_t streamed_device_pool_bytes = 0;
    std::uint64_t streamed_host_kv_bytes     = 0;
    bool streaming_upfront                           = false;
    std::uint64_t workspace_per_device               = kDefaultWorkspaceBytes;
    std::uint64_t first_device_extra_workspace_bytes = 0;
    std::vector<double> kv_shares_by_device;
    std::vector<std::uint64_t> explicit_kv_bytes_by_device;
    std::vector<std::uint64_t> explicit_weights_bytes_by_device;
    std::vector<double> state_shares_by_device;
};

std::uint64_t round_up_u64(std::uint64_t value, std::uint64_t align) noexcept {
    if (align == 0) { return value; }
    const std::uint64_t rem = value % align;
    return rem == 0 ? value : sat_add(value, align - rem);
}

// Extract the integer layer index N from a binding or tensor name containing "/layers/N/" or
// ".layers.N.". Returns std::nullopt when no layer index is present.
std::optional<std::uint64_t> extract_layer_index(std::string_view id) noexcept {
    for (std::string_view marker : {std::string_view{"/layers/"}, std::string_view{".layers."}}) {
        const std::size_t pos = id.find(marker);
        if (pos == std::string_view::npos) { continue; }
        std::size_t cur = pos + marker.size();
        if (cur >= id.size() || id[cur] < '0' || id[cur] > '9') { continue; }
        std::uint64_t val = 0;
        while (cur < id.size() && id[cur] >= '0' && id[cur] <= '9') {
            val = val * 10 + static_cast<std::uint64_t>(id[cur] - '0');
            ++cur;
        }
        return val;
    }
    return std::nullopt;
}

// Per-head K/V stored code and scale bytes per position, matching src/ops/kv_cache/kv_row.h.
struct KvHeadRowBytes {
    std::uint64_t k_code  = 0;
    std::uint64_t k_scale = 0;
    std::uint64_t v_code  = 0;
    std::uint64_t v_scale = 0;

    [[nodiscard]] std::uint64_t total() const noexcept {
        return sat_add(sat_add(k_code, k_scale), sat_add(v_code, v_scale));
    }
};

KvHeadRowBytes kv_head_row_bytes(KvCacheStorage storage, std::uint64_t head_dim) noexcept {
    switch (storage) {
    case KvCacheStorage::Float16:
    case KvCacheStorage::BFloat16:
        return {sat_mul(head_dim, 2ULL), 0ULL, sat_mul(head_dim, 2ULL), 0ULL};
    case KvCacheStorage::Bf16Packed:
        return {sat_mul(head_dim, 3ULL) / 2ULL, head_dim / 32ULL,
                sat_mul(head_dim, 3ULL) / 2ULL, head_dim / 32ULL};
    case KvCacheStorage::Int8Group64:
        return {head_dim, sat_mul(2ULL, head_dim / 64ULL), head_dim,
                sat_mul(2ULL, head_dim / 64ULL)};
    case KvCacheStorage::Mxfp8:
        return {head_dim, head_dim / 32ULL, head_dim, head_dim / 32ULL};
    case KvCacheStorage::Fp8E4M3Row256: {
        const std::uint64_t sc = sat_mul(2ULL, (head_dim + 255ULL) / 256ULL);
        return {head_dim, sc, head_dim, sc};
    }
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        return {head_dim, sat_mul(2ULL, head_dim / 64ULL), head_dim / 2ULL,
                sat_mul(2ULL, head_dim / 32ULL)};
    case KvCacheStorage::Fp8KeyNvfp4Value:
        return {head_dim, sat_mul(2ULL, (head_dim + 255ULL) / 256ULL), head_dim / 2ULL,
                head_dim / 16ULL};
    case KvCacheStorage::Nvfp4Group16:
        return {head_dim / 2ULL, head_dim / 16ULL, head_dim / 2ULL, head_dim / 16ULL};
    case KvCacheStorage::RotatedLloyd4KeyInt4Value:
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
        return {head_dim / 2ULL, sat_mul(2ULL, head_dim / 64ULL), head_dim / 2ULL,
                sat_mul(2ULL, head_dim / 32ULL)};
    case KvCacheStorage::RotatedE8RootKeyInt4Value:
        return {head_dim / 4ULL, sat_mul(2ULL, head_dim / 64ULL), head_dim / 2ULL,
                sat_mul(2ULL, head_dim / 32ULL)};
    case KvCacheStorage::SealedK4V4: {
        const auto row = static_cast<std::uint64_t>(
            sealed_kv_row_bytes(4, static_cast<std::int32_t>(head_dim)));
        return {row, 0ULL, row, 0ULL};
    }
    case KvCacheStorage::SealedK4V2: {
        const auto k = static_cast<std::uint64_t>(
            sealed_kv_row_bytes(4, static_cast<std::int32_t>(head_dim)));
        const auto v = static_cast<std::uint64_t>(
            sealed_kv_row_bytes(2, static_cast<std::int32_t>(head_dim)));
        return {k, 0ULL, v, 0ULL};
    }
    case KvCacheStorage::SealedK2V2: {
        const auto row = static_cast<std::uint64_t>(
            sealed_kv_row_bytes(2, static_cast<std::int32_t>(head_dim)));
        return {row, 0ULL, row, 0ULL};
    }
    }
    return {sat_mul(head_dim, 2ULL), 0ULL, sat_mul(head_dim, 2ULL), 0ULL};
}

bool is_sealed_kv(KvCacheStorage storage) noexcept {
    return storage == KvCacheStorage::SealedK4V4 || storage == KvCacheStorage::SealedK4V2 ||
           storage == KvCacheStorage::SealedK2V2;
}

bool is_qwen4_family(std::string_view architecture) noexcept {
    return architecture == "Qwen4ExpForCausalLM" || architecture == "Qwen4ForCausalLM";
}

// Count full-attention vs non-full (GDN / sliding-window) layers from config.layer_types when
// present, else from full_attention_interval.
std::pair<std::uint64_t, std::uint64_t> count_layer_kinds(const artifact::Json& text_cfg,
                                                          std::uint64_t layers,
                                                          std::uint64_t default_interval) noexcept {
    if (text_cfg.is_object() && text_cfg.contains("layer_types") &&
        text_cfg.at("layer_types").is_array() && !text_cfg.at("layer_types").empty()) {
        std::uint64_t full  = 0;
        std::uint64_t other = 0;
        for (const auto& entry : text_cfg.at("layer_types")) {
            if (!entry.is_string()) { continue; }
            const std::string& kind = entry.get_ref<const std::string&>();
            if (kind == "full_attention" || kind == "sparse_attention") {
                ++full;
            } else {
                ++other;
            }
        }
        if (full + other > 0) { return {full, other}; }
    }
    const std::uint64_t interval = json_u64(text_cfg, "full_attention_interval", default_interval);
    if (interval > 1 && layers >= interval) {
        const std::uint64_t full = layers / interval;
        return {full, layers - full};
    }
    return {layers, 0};
}

// Expand stored Qwen3.5 layers into (full_attention_visits, linear_attention_visits) when a loop
// adapter is embedded or supplied via --loop-adapter, matching models/qwen3_5/config.cpp.
std::pair<std::uint64_t, std::uint64_t>
resolve_qwen35_visit_counts(const artifact::Directory& directory, const artifact::Json& text_cfg,
                            const EngineOptions& options) {
    const std::uint64_t stored_layers = json_u64(text_cfg, "num_hidden_layers", 1);
    std::optional<artifact::Json> loop_cfg;
    if (const auto it = directory.components.find("loop");
        it != directory.components.end() && it->second.config.is_object()) {
        loop_cfg = it->second.config;
    } else if (!options.loop_depth.adapter.empty()) {
        const artifact::Reader adapter(options.loop_depth.adapter);
        const auto it = adapter.directory().components.find("loop");
        if (it == adapter.directory().components.end() || !it->second.config.is_object()) {
            throw artifact::ArtifactError("loop adapter artifact has no 'loop' component: " +
                                          options.loop_depth.adapter.string());
        }
        loop_cfg = it->second.config;
    }
    if (!loop_cfg || !loop_cfg->contains("core_layers") ||
        !loop_cfg->at("core_layers").is_array() || loop_cfg->at("core_layers").size() != 2) {
        return count_layer_kinds(text_cfg, stored_layers, 4);
    }
    const auto& core = loop_cfg->at("core_layers");
    if (!core[0].is_number_integer() || !core[1].is_number_integer() ||
        core[0].get<std::int64_t>() < 0 || core[1].get<std::int64_t>() < 0) {
        return count_layer_kinds(text_cfg, stored_layers, 4);
    }
    const std::uint64_t core_begin = static_cast<std::uint64_t>(core[0].get<std::int64_t>());
    const std::uint64_t core_end   = static_cast<std::uint64_t>(core[1].get<std::int64_t>());
    if (core_begin >= core_end || core_end > stored_layers) {
        return count_layer_kinds(text_cfg, stored_layers, 4);
    }
    const std::uint64_t passes =
        options.loop_depth.passes != 0 ? static_cast<std::uint64_t>(options.loop_depth.passes)
                                       : json_u64(*loop_cfg, "passes", 1);
    if (passes <= 1) { return count_layer_kinds(text_cfg, stored_layers, 4); }

    const bool has_layer_types = text_cfg.is_object() && text_cfg.contains("layer_types") &&
                                 text_cfg.at("layer_types").is_array() &&
                                 text_cfg.at("layer_types").size() >= stored_layers;
    const std::uint64_t interval = json_u64(text_cfg, "full_attention_interval", 4);
    const auto is_full = [&](std::uint64_t layer) -> bool {
        if (has_layer_types) {
            const auto& entry = text_cfg.at("layer_types")[layer];
            if (entry.is_string()) {
                const std::string& kind = entry.get_ref<const std::string&>();
                return kind == "full_attention" || kind == "sparse_attention";
            }
        }
        return interval <= 1 || ((layer + 1ULL) % interval == 0ULL);
    };

    std::uint64_t full_visits   = 0;
    std::uint64_t linear_visits = 0;
    for (std::uint64_t layer = 0; layer < stored_layers; ++layer) {
        const std::uint64_t weight = (layer >= core_begin && layer < core_end) ? passes : 1ULL;
        if (is_full(layer)) {
            full_visits = sat_add(full_visits, weight);
        } else {
            linear_visits = sat_add(linear_visits, weight);
        }
    }
    return {full_visits, linear_visits};
}

std::uint64_t inkling2_visit_count(const artifact::Json& text_cfg,
                                   std::uint64_t stored_layers) noexcept {
    std::uint64_t core_begin  = json_u64(text_cfg, "loop_core_begin", stored_layers / 4);
    std::uint64_t core_end    = json_u64(text_cfg, "loop_core_end", (stored_layers * 3) / 4);
    std::uint64_t core_passes = json_u64(text_cfg, "loop_passes", 3);
    if (text_cfg.is_object() && text_cfg.contains("loop") && text_cfg.at("loop").is_object()) {
        const auto& loop = text_cfg.at("loop");
        core_passes      = json_u64(loop, "num_passes", core_passes);
        if (core_passes > 1) {
            core_begin = json_u64(loop, "core_start", core_begin);
            core_end   = json_u64(loop, "core_end", core_end);
        } else {
            core_begin = 0;
            core_end   = 0;
        }
    }
    if (core_passes <= 1 || core_end <= core_begin || core_end > stored_layers) {
        return stored_layers;
    }
    return sat_add(stored_layers, sat_mul(core_passes - 1ULL, core_end - core_begin));
}

// Read the standalone external DSpine drafter configuration using the loader's exact parser,
// propagating read and schema errors so router admission fails before evicting another model.
std::optional<models::dspine::Config> read_dspine_config(const EngineOptions& options) {
    if (options.speculative.backend != SpeculativeBackend::DSpine) { return std::nullopt; }
    if (options.speculative.draft_model.empty()) {
        throw std::invalid_argument("--spec dspine requires --draft-model");
    }
    return models::dspine::read_config(options.speculative.draft_model);
}

struct Qwen35HybridHostSlabGeometry {
    std::size_t slab_bytes    = 0;
    std::uint32_t image_slabs = 0;
};

// Mirror plan_host_kv_page_layout + plan_host_state_image + plan_hybrid_host_layout so
// admission reserves the exact slab pool startup.cpp allocates for split Qwen3.5 Host limits.
Qwen35HybridHostSlabGeometry
estimate_qwen35_hybrid_host_slab_geometry(const artifact::Directory& directory,
                                          const artifact::Json& text_cfg,
                                          const EngineOptions& options,
                                          const std::optional<models::dspine::Config>& dspine_cfg) {
    constexpr std::uint64_t kHostAlignment = 256ULL;
    const auto align256 = [](std::uint64_t bytes) noexcept -> std::uint64_t {
        return (sat_add(bytes, kHostAlignment - 1ULL) / kHostAlignment) * kHostAlignment;
    };
    const auto kv_page_stride = [&](std::uint64_t attn_layers, std::uint64_t heads,
                                    std::uint64_t dim, KvCacheStorage storage) -> std::uint64_t {
        if (attn_layers == 0 || heads == 0 || dim == 0) { return 0ULL; }
        const std::uint64_t page_tokens = static_cast<std::uint64_t>(kPagedKVPageSize);
        if (dim <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
            try {
                const PagedKVStorageLayout layout =
                    paged_kv_storage_layout(storage, static_cast<std::int32_t>(dim));
                const auto add_plane = [&](std::uint64_t& cursor, std::int32_t leading,
                                           DType dtype) {
                    cursor = align256(cursor);
                    const std::uint64_t head_bytes =
                        sat_mul(sat_mul(static_cast<std::uint64_t>(leading), page_tokens),
                                static_cast<std::uint64_t>(dtype_size(dtype)));
                    cursor = sat_add(cursor, sat_mul(head_bytes, heads));
                };
                std::uint64_t cursor = 0;
                for (std::uint64_t layer = 0; layer < attn_layers; ++layer) {
                    add_plane(cursor, layout.key.data_leading_extent, layout.key.data_dtype);
                    if (layout.key.has_scale()) {
                        add_plane(cursor, layout.key.scale_leading_extent, layout.key.scale_dtype);
                    }
                    add_plane(cursor, layout.value.data_leading_extent, layout.value.data_dtype);
                    if (layout.value.has_scale()) {
                        add_plane(cursor, layout.value.scale_leading_extent,
                                  layout.value.scale_dtype);
                    }
                }
                return align256(cursor);
            } catch (const std::invalid_argument&) {}
        }
        const std::uint64_t raw =
            sat_mul(attn_layers,
                    sat_mul(sat_mul(heads, page_tokens), kv_head_row_bytes(storage, dim).total()));
        return align256(raw);
    };

    const std::uint64_t kv_heads =
        json_u64(text_cfg, "num_key_value_heads", json_u64(text_cfg, "num_attention_heads", 1));
    const std::uint64_t head_dim = json_u64(text_cfg, "head_dim", 128);
    const std::uint64_t hidden   = json_u64(text_cfg, "hidden_size", 2048);
    const auto [full_layers, linear_layers] =
        resolve_qwen35_visit_counts(directory, text_cfg, options);

    const std::uint64_t text_stride =
        kv_page_stride(full_layers, kv_heads, head_dim, options.kv_cache);
    if (text_stride == 0) { return {}; }

    std::uint64_t backend_stride = 0;
    std::optional<models::qwen3_5::detail::HybridStateImageGeometry::DFlashLocal> dflash_local;
    if (options.speculative.backend == SpeculativeBackend::Mtp &&
        directory.components.contains("mtp")) {
        backend_stride =
            kv_page_stride(1ULL, kv_heads, head_dim, unsealed_kv_storage(options.kv_cache));
    } else if (options.speculative.backend == SpeculativeBackend::DFlash ||
               options.speculative.backend == SpeculativeBackend::DFlash2) {
        const char* comp = options.speculative.backend == SpeculativeBackend::DFlash2 ? "dflash2"
                                                                                      : "dflash";
        const auto it = directory.components.find(comp);
        if (it != directory.components.end()) {
            const auto& dcfg             = it->second.config;
            const std::uint64_t d_layers = json_u64(dcfg, "num_hidden_layers", 0);
            const auto [d_full, d_local] =
                (dcfg.is_object() && (!dcfg.contains("layer_types") || !dcfg.at("layer_types").is_array()) &&
                 dcfg.contains("sliding_window"))
                    ? std::pair<std::uint64_t, std::uint64_t>{0ULL, d_layers}
                    : count_layer_kinds(dcfg, d_layers, 1);
            const std::uint64_t d_heads = json_u64(dcfg, "num_key_value_heads", kv_heads);
            const std::uint64_t d_dim   = json_u64(dcfg, "head_dim", head_dim);
            if (d_full > 0) {
                backend_stride = kv_page_stride(d_full, d_heads, d_dim, KvCacheStorage::BFloat16);
            }
            const std::uint64_t d_window = json_u64(dcfg, "sliding_window", 0);
            if (d_local > 0 && d_window > 0 && d_heads > 0 && d_dim > 0) {
                dflash_local = models::qwen3_5::detail::HybridStateImageGeometry::DFlashLocal{
                    .layers   = static_cast<std::uint32_t>(d_local),
                    .capacity = static_cast<std::uint32_t>(d_window),
                    .kv_heads = static_cast<std::uint32_t>(d_heads),
                    .head_dim = static_cast<std::uint32_t>(d_dim),
                };
            }
        }
    } else if (dspine_cfg) {
        if (dspine_cfg->num_hidden_layers > 0 && dspine_cfg->sliding_window > 0 &&
            dspine_cfg->num_key_value_heads > 0 && dspine_cfg->head_dim > 0) {
            const std::uint32_t ring =
                models::dspine::ring_capacity(*dspine_cfg, options.max_context);
            dflash_local = models::qwen3_5::detail::HybridStateImageGeometry::DFlashLocal{
                .layers   = dspine_cfg->num_hidden_layers,
                .capacity = ring,
                .kv_heads = dspine_cfg->num_key_value_heads,
                .head_dim = dspine_cfg->head_dim,
            };
        }
    }

    std::size_t slab_bytes = static_cast<std::size_t>(text_stride);
    if (backend_stride > 0) {
        slab_bytes = models::qwen3_5::detail::align_hybrid_host_slab(slab_bytes) +
                     static_cast<std::size_t>(backend_stride);
    }
    slab_bytes = models::qwen3_5::detail::align_hybrid_host_slab(slab_bytes);

    models::qwen3_5::detail::HybridStateImageGeometry state_geom;
    state_geom.linear_layers = static_cast<std::uint32_t>(linear_layers);
    if (linear_layers > 0) {
        const std::uint64_t v_heads = json_u64(text_cfg, "linear_num_value_heads", 32);
        const std::uint64_t k_heads =
            json_u64(text_cfg, "linear_num_key_heads", std::min<std::uint64_t>(v_heads, 16));
        const std::uint64_t k_dim  = json_u64(text_cfg, "linear_key_head_dim", 128);
        const std::uint64_t v_dim  = json_u64(text_cfg, "linear_value_head_dim", 128);
        const std::uint64_t conv_k = json_u64(text_cfg, "linear_conv_kernel_dim", 4);
        state_geom.conv_channels =
            sat_add(sat_mul(2ULL, sat_mul(k_heads, k_dim)), sat_mul(v_heads, v_dim));
        state_geom.conv_width           = conv_k > 1 ? conv_k - 1ULL : 0ULL;
        state_geom.conv_elem_bytes      = 2ULL;
        state_geom.key_head_dim         = k_dim;
        state_geom.value_head_dim       = v_dim;
        state_geom.value_heads          = v_heads;
        state_geom.recurrent_elem_bytes = options.gdn_state_fp16 ? 2ULL : 4ULL;
    }
    state_geom.hidden       = hidden;
    state_geom.dflash_local = dflash_local;
    if (kv_storage_sealed(options.kv_cache) && full_layers > 0 &&
        head_dim <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) &&
        kv_heads <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        state_geom.sealed_edges = models::qwen3_5::detail::HybridStateImageGeometry::SealedEdges{
            .layers          = static_cast<std::uint32_t>(full_layers),
            .edge_role_bytes = static_cast<std::uint64_t>(sealed_kv_edge_role_bytes(
                static_cast<std::int32_t>(head_dim), static_cast<std::int32_t>(kv_heads))),
        };
    }
    const std::size_t image_bytes =
        models::qwen3_5::detail::plan_state_image_host_bytes(state_geom);
    const std::uint32_t image_slabs =
        models::qwen3_5::detail::hybrid_host_image_slabs(image_bytes, slab_bytes);
    return {.slab_bytes = slab_bytes, .image_slabs = image_slabs};
}

FamilyKvAndState estimate_family_kv_and_state(std::string_view architecture,
                                              const artifact::Directory& directory,
                                              const artifact::Json& text_cfg,
                                              const EngineOptions& options,
                                              bool qwen4_wide_exact,
                                              const std::vector<std::uint64_t>& device_vmm_granules,
                                              bool devices_support_vmm,
                                              const std::vector<double>& shares,
                                              const std::optional<EngineMemoryBudget>& budget) {
    const auto granule_for = [&](std::size_t rank) noexcept -> std::uint64_t {
        return (rank < device_vmm_granules.size() && device_vmm_granules[rank] > 0)
                   ? device_vmm_granules[rank]
                   : 2ULL * kMiB;
    };
    const auto rank_supports_vmm = [&](std::size_t rank) noexcept -> bool {
        if (rank < device_vmm_granules.size()) { return device_vmm_granules[rank] > 0; }
        return devices_support_vmm;
    };
    FamilyKvAndState out;
    const std::uint64_t layers    = json_u64(text_cfg, "num_hidden_layers", 1);
    const std::uint64_t kv_heads  = json_u64(text_cfg, "num_key_value_heads",
                                             json_u64(text_cfg, "num_attention_heads", 1));
    const std::uint64_t head_dim  = json_u64(text_cfg, "head_dim", 128);
    const std::uint64_t hidden    = json_u64(text_cfg, "hidden_size", 2048);
    const std::uint64_t sequences = std::max<std::uint64_t>(1, options.max_concurrency);
    const std::uint64_t tokens    = options.kv_capacity.mode == KvCapacityMode::Explicit &&
                                         options.kv_capacity.explicit_tokens > 0
                                        ? static_cast<std::uint64_t>(options.kv_capacity.explicit_tokens)
                                        : sat_mul(sequences, options.max_context);
    const auto [elem_num, elem_den] = kv_element_ratio(options.kv_cache);
    const auto scale_elem           = [&](std::uint64_t elements) {
        return elem_den > 0 ? (sat_mul(elements, elem_num) + elem_den - 1) / elem_den : 0ULL;
    };

    if (is_qwen35_core(architecture)) {
        const auto [full_layers, linear_layers] =
            resolve_qwen35_visit_counts(directory, text_cfg, options);
        const std::uint64_t kv_per_tok =
            scale_elem(sat_mul(sat_mul(2ULL, full_layers), sat_mul(kv_heads, head_dim)));
        out.total_kv_bytes   = sat_mul(kv_per_tok, tokens);
        out.per_seq_kv_bytes = sequences > 0 ? out.total_kv_bytes / sequences : out.total_kv_bytes;
        const std::uint64_t v_heads = json_u64(text_cfg, "linear_num_value_heads", 32);
        const std::uint64_t k_dim   = json_u64(text_cfg, "linear_key_head_dim", 128);
        const std::uint64_t v_dim   = json_u64(text_cfg, "linear_value_head_dim", 128);
        const std::uint64_t state_elem = options.gdn_state_fp16 ? 2ULL : 4ULL;
        const std::uint64_t gdn_per_seq =
            sat_mul(linear_layers, sat_mul(sat_mul(v_heads, k_dim), sat_mul(v_dim, state_elem)));
        out.total_state_bytes = sat_mul(sequences, gdn_per_seq);
        if (options.kv_recall.enabled() && options.devices.size() <= 1) {
            const std::uint64_t physical_pages =
                (tokens + static_cast<std::uint64_t>(kPagedKVPageSize) - 1ULL) /
                static_cast<std::uint64_t>(kPagedKVPageSize);
            const std::uint64_t rows = sat_mul(kv_heads, 5ULL);
            const std::uint64_t page_bytes =
                sat_add(sat_mul(rows, 256ULL),
                        ((sat_mul(rows, 4ULL) + 255ULL) / 256ULL) * 256ULL);
            const std::uint64_t index_bytes =
                sat_add(sat_mul(full_layers, sat_mul(physical_pages, page_bytes)), 16384ULL);
            out.total_state_bytes = sat_add(out.total_state_bytes, index_bytes);
        }
        return out;
    }

    if (is_qwen4_family(architecture)) {
        constexpr std::uint64_t kDefaultKvResidentPositions = 32768ULL;
        constexpr std::uint64_t kKvStreamPageTokens         = 4ULL;
        constexpr std::uint64_t kKvStreamQueryBlocks        = 513ULL;
        constexpr std::uint64_t kVectorTokens               = 8ULL;
        const auto [sparse_layers, gdn_layers] = count_layer_kinds(text_cfg, layers, 4);
        const bool has_mtp_kv =
            (options.speculative.backend == SpeculativeBackend::Mtp ||
             options.speculative.backend == SpeculativeBackend::DMtp) &&
            options.speculative.draft_tokens > 0;
        const auto physical_head_bytes = [&](KvCacheStorage storage) noexcept -> std::uint64_t {
            if (head_dim > 0 && head_dim <= static_cast<std::uint64_t>(
                                                std::numeric_limits<std::int32_t>::max())) {
                try {
                    return static_cast<std::uint64_t>(
                        paged_kv_storage_layout(storage, static_cast<std::int32_t>(head_dim))
                            .physical_bytes_per_token_head());
                } catch (const std::invalid_argument&) {}
            }
            return kv_head_row_bytes(storage, head_dim).total();
        };
        const std::uint64_t text_head_bytes = physical_head_bytes(options.kv_cache);
        const std::uint64_t mtp_head_bytes =
            physical_head_bytes(unsealed_kv_storage(options.kv_cache));
        const std::uint64_t text_kv_per_tok =
            sat_mul(sparse_layers, sat_mul(kv_heads, text_head_bytes));
        const std::uint64_t mtp_kv_per_tok =
            has_mtp_kv ? sat_mul(kv_heads, mtp_head_bytes) : 0ULL;
        const std::uint64_t kv_per_tok = sat_add(text_kv_per_tok, mtp_kv_per_tok);
        const std::uint64_t page_tokens = static_cast<std::uint64_t>(kPagedKVPageSize);
        const std::uint64_t one_seq_pages =
            (options.max_context + page_tokens - 1) / page_tokens;
        const std::uint64_t page_bytes = sat_mul(kv_per_tok, page_tokens);
        out.qwen4_one_seq_pages        = one_seq_pages;
        out.pool_unit_bytes            = page_bytes;
        out.per_seq_kv_bytes           = sat_mul(one_seq_pages, page_bytes);
        out.total_kv_bytes             = sat_mul(sequences, out.per_seq_kv_bytes);
        out.pooled_kv_bytes            = out.total_kv_bytes;
        out.one_seq_pooled_kv_bytes    = out.per_seq_kv_bytes;
        const std::uint64_t v_heads = json_u64(text_cfg, "linear_num_value_heads", 32);
        const std::uint64_t k_dim   = json_u64(text_cfg, "linear_key_head_dim", 128);
        const std::uint64_t v_dim   = json_u64(text_cfg, "linear_value_head_dim", 128);
        const std::uint64_t gdn_per_seq =
            sat_mul(gdn_layers, sat_mul(sat_mul(v_heads, k_dim), sat_mul(v_dim, 4ULL)));
        out.total_state_bytes = sat_mul(sequences, gdn_per_seq);
        const std::uint64_t kept =
            (options.context_cache.enabled || options.structured_output) ? 2ULL : 1ULL;
        out.snapshot_bytes_total = sat_mul(kept, out.total_state_bytes);
        // Match streamed_kv_policy.h and executor.cpp: --kv-resident all (explicit 0) or sealed KV
        // disables streaming. For upfront streaming, executor.cpp first computes slots with
        // verify_width (wide_exact = false) and only recomputes with kVectorTokens if the initial
        // slot count was positive; automatic streaming computes once after wide_exact is known.
        if (sparse_layers > 0 && !kv_storage_sealed(options.kv_cache)) {
            const bool explicit_all =
                options.kv_resident_positions.has_value() && *options.kv_resident_positions == 0U;
            const auto backend = options.speculative.backend;
            const bool drafts  = backend == SpeculativeBackend::Mtp ||
                                 backend == SpeculativeBackend::DMtp ||
                                 backend == SpeculativeBackend::DFlash2 ||
                                 backend == SpeculativeBackend::DSpine;
            const std::uint64_t draft_tokens = drafts ? options.speculative.draft_tokens : 0ULL;
            const std::uint64_t lookup_tokens =
                (drafts && options.speculative.lookup_ngram != 0)
                    ? (options.speculative.lookup_draft_tokens != 0
                           ? static_cast<std::uint64_t>(options.speculative.lookup_draft_tokens)
                           : static_cast<std::uint64_t>(
                                 SpeculativeOptions::kAutomaticLookupDraftTokens))
                    : 0ULL;
            const std::uint64_t verify_width =
                draft_tokens > 0 ? std::max(draft_tokens, lookup_tokens) + 1ULL : 1ULL;
            const auto compute_slots = [&](std::uint64_t req, std::uint64_t width) -> std::uint64_t {
                if (req == 0 || req >= options.max_context) { return 0ULL; }
                const std::uint64_t min_slots = sat_mul(width, kKvStreamQueryBlocks);
                const std::uint64_t s =
                    std::max((req + kKvStreamPageTokens - 1) / kKvStreamPageTokens, min_slots);
                return sat_mul(s, kKvStreamPageTokens) < options.max_context ? s : 0ULL;
            };
            const std::uint64_t upfront_requested =
                options.kv_resident_positions.has_value()
                    ? static_cast<std::uint64_t>(*options.kv_resident_positions)
                    : ((!options.tensor_parallel &&
                        options.expert_residency != ExpertResidency::Device)
                           ? kDefaultKvResidentPositions
                           : 0ULL);
            std::uint64_t slots = 0ULL;
            if (upfront_requested > 0) {
                slots = compute_slots(upfront_requested, verify_width);
                if (qwen4_wide_exact && slots > 0) {
                    slots = compute_slots(upfront_requested, kVectorTokens);
                }
            } else if (!explicit_all) {
                const std::uint64_t auto_width = qwen4_wide_exact ? kVectorTokens : verify_width;
                slots = compute_slots(kDefaultKvResidentPositions, auto_width);
            }
            if (slots > 0) {
                out.streamed_device_pool_bytes =
                    sat_mul(sat_mul(slots, kKvStreamPageTokens), kv_per_tok);
                out.streamed_host_kv_bytes = sat_mul(sequences, out.per_seq_kv_bytes);
                out.streaming_upfront      = upfront_requested > 0;
                if (out.streaming_upfront) {
                    out.total_kv_bytes = sat_mul(sequences, out.streamed_device_pool_bytes);
                }
            }
        }
        const std::size_t ranks  = options.devices.empty() ? 1U : options.devices.size();
        out.workspace_per_device = ranks > 1 ? 1024ULL * kMiB : 1536ULL * kMiB;
        return out;
    }

    if (architecture == "Gemma4ForCausalLM" || architecture == "FlintForCausalLM") {
        const auto [full_layers, sliding_layers] = count_layer_kinds(text_cfg, layers, 6);
        const std::uint64_t window = json_u64(text_cfg, "sliding_window", 1024);
        const std::uint64_t full_per_tok =
            scale_elem(sat_mul(sat_mul(2ULL, full_layers), sat_mul(kv_heads, head_dim)));
        const std::uint64_t slide_per_tok =
            scale_elem(sat_mul(sat_mul(2ULL, sliding_layers), sat_mul(kv_heads, head_dim)));
        const std::uint64_t slide_tokens =
            sat_mul(sequences, std::min<std::uint64_t>(window, options.max_context));
        out.pooled_kv_bytes         = sat_mul(full_per_tok, tokens);
        out.fixed_kv_bytes          = sat_mul(slide_per_tok, slide_tokens);
        out.one_seq_pooled_kv_bytes = sat_mul(full_per_tok, options.max_context);
        out.total_kv_bytes          = sat_add(out.pooled_kv_bytes, out.fixed_kv_bytes);
        out.per_seq_kv_bytes     = sequences > 0 ? out.total_kv_bytes / sequences : out.total_kv_bytes;
        out.total_state_bytes    = sat_mul(sat_mul(sequences, layers), sat_mul(hidden, 2ULL));
        out.workspace_per_device = 1024ULL * kMiB;
        return out;
    }

    if (architecture == "MuseGlimmerForCausalLM" ||
        architecture == "MuseGlimmerForConditionalGeneration") {
        // Muse Glimmer keeps full context only in its full-attention layers (13 of 52) and fixed
        // F16 rings in the remaining sliding-window layers, doubled only for generation with the
        // context cache enabled (matching muse_glimmer_core.cpp).
        constexpr std::uint64_t kRewindSlack     = 64ULL;
        const auto [full_layers, sliding_layers] = count_layer_kinds(text_cfg, layers, 4);
        const std::uint64_t window               = json_u64(text_cfg, "sliding_window", 2048);
        const std::uint64_t verify_drafts        = std::max<std::uint64_t>(
            options.speculative.draft_tokens, options.speculative.lookup_draft_tokens);
        const std::uint64_t ring =
            round_up_u64(sat_add(sat_add(window, verify_drafts), kRewindSlack), 16ULL);
        const std::uint64_t one_seq_slots =
            round_up_u64(sat_add(options.max_context, 1ULL), 256ULL);
        const std::uint64_t global_slots = sat_mul(sequences, one_seq_slots);
        const KvHeadRowBytes row_bytes   = kv_head_row_bytes(options.kv_cache, head_dim);
        const std::uint64_t full_per_tok =
            sat_mul(full_layers, sat_mul(kv_heads, row_bytes.total()));
        // Sliding-window rings always store F16 keys and values (2 bytes per element).
        const std::uint64_t ring_per_tok =
            sat_mul(sat_mul(2ULL, sliding_layers), sat_mul(sat_mul(kv_heads, head_dim), 2ULL));
        const std::uint64_t copies =
            (options.context_cache.enabled && options.purpose == EnginePurpose::Generation)
                ? 2ULL
                : 1ULL;
        out.pooled_kv_bytes = sat_mul(full_per_tok, global_slots);
        // KvPagePool maps whole 2 MiB device granules per K/V code and scale area on each GPU
        // rank that owns KV heads (matching src/models/muse_glimmer/executor.cpp and
        // src/models/kv_page_pool.cpp: sum areas per sequence first, then take the max).
        const std::uint64_t total_ranks  = options.devices.empty() ? 1ULL : options.devices.size();
        const std::uint64_t active_ranks = std::max<std::uint64_t>(1ULL, std::min(total_ranks, kv_heads));
        const std::uint64_t area_elems[4] = {
            row_bytes.k_code, row_bytes.k_scale, row_bytes.v_code, row_bytes.v_scale};
        std::vector<std::uint64_t> rank_heads_vec(total_ranks, 0ULL);
        for (std::uint64_t r = 0; r < active_ranks; ++r) {
            rank_heads_vec[r] =
                kv_heads / active_ranks + (r < (kv_heads % active_ranks) ? 1ULL : 0ULL);
        }
        out.kv_shares_by_device.assign(total_ranks, 0.0);
        std::uint64_t min_total_pool_bytes = 0;
        std::uint64_t sum_rank_granules    = 0;
        for (std::uint64_t r = 0; r < active_ranks; ++r) {
            const std::uint64_t rank_heads    = rank_heads_vec[r];
            const std::uint64_t rank_granule  = granule_for(static_cast<std::size_t>(r));
            if (rank_heads == 0) { continue; }
            sum_rank_granules = sat_add(sum_rank_granules, rank_granule);
            out.kv_shares_by_device[r] =
                kv_heads > 0 ? static_cast<double>(rank_heads) / static_cast<double>(kv_heads) : 0.0;
            std::uint64_t max_seq_pages_per_layer = 0;
            for (std::uint64_t o = 0; o < sequences; ++o) {
                std::uint64_t seq_pages = 0;
                for (const std::uint64_t elem : area_elems) {
                    if (elem == 0) { continue; }
                    const std::uint64_t area_bytes =
                        sat_mul(sat_mul(rank_heads, one_seq_slots), elem);
                    const std::uint64_t lo = sat_mul(o, area_bytes);
                    const std::uint64_t hi = sat_add(lo, area_bytes);
                    const std::uint64_t pages =
                        ((hi + rank_granule - 1) / rank_granule) - (lo / rank_granule);
                    seq_pages = sat_add(seq_pages, pages);
                }
                max_seq_pages_per_layer = std::max(max_seq_pages_per_layer, seq_pages);
            }
            const std::uint64_t rank_min_bytes =
                sat_mul(sat_mul(full_layers, max_seq_pages_per_layer), rank_granule);
            // Total pool is split across active ranks by rank_heads / kv_heads; scale up so this
            // rank receives at least rank_min_bytes.
            const std::uint64_t needed_total =
                (sat_mul(rank_min_bytes, kv_heads) + rank_heads - 1) / rank_heads;
            min_total_pool_bytes = std::max(min_total_pool_bytes, needed_total);
        }
        out.one_seq_pooled_kv_bytes = min_total_pool_bytes;
        out.pool_unit_bytes         = sum_rank_granules;
        out.fixed_kv_bytes  = sat_mul(sat_mul(copies, sequences), sat_mul(ring, ring_per_tok));
        out.total_kv_bytes  = sat_add(out.pooled_kv_bytes, out.fixed_kv_bytes);
        out.per_seq_kv_bytes = sequences > 0 ? out.total_kv_bytes / sequences : out.total_kv_bytes;
        out.total_state_bytes    = sat_mul(sat_mul(sequences, layers), sat_mul(hidden, 2ULL));
        out.workspace_per_device = 1024ULL * kMiB;
        return out;
    }

    if (architecture == "DeepseekV41ForCausalLM" || architecture == "HYV4FlashForCausalLM") {
        // MLA latent KV cache (kv_lora_rank + qk_rope_head_dim) plus indexer cache.
        const std::uint64_t lora_rank = json_u64(text_cfg, "kv_lora_rank", 512);
        const std::uint64_t rope_dim  = json_u64(text_cfg, "qk_rope_head_dim", 64);
        const std::uint64_t latent_dim = sat_add(lora_rank, rope_dim);
        const std::uint64_t indexer_dim = 128ULL;
        const std::uint64_t per_tok =
            sat_mul(layers, sat_add(scale_elem(latent_dim), sat_mul(indexer_dim, 2ULL)));
        out.total_kv_bytes          = sat_mul(per_tok, tokens);
        out.pooled_kv_bytes         = out.total_kv_bytes;
        out.one_seq_pooled_kv_bytes = sat_mul(per_tok, options.max_context);
        out.per_seq_kv_bytes  = sequences > 0 ? out.total_kv_bytes / sequences : out.total_kv_bytes;
        out.total_state_bytes = sat_mul(sat_mul(sequences, layers), sat_mul(hidden, 2ULL));
        // Measured workspaces: DeepSeek-V4.1-Flash uses about 1,460 MiB on sm_86; Hy4-Flash keeps a
        // conservative 384 MiB allowance for prefill chunking (2048 -> 1024 -> 512).
        out.workspace_per_device =
            architecture == "DeepseekV41ForCausalLM" ? 1536ULL * kMiB : 384ULL * kMiB;
        return out;
    }

    if (architecture == "Inkling2ForCausalLM") {
        // Inkling 2 runs prelude + num_passes * core + coda (48 visits for 24 stored layers). Only
        // full-attention visits own context-sized KV (8 of 48 for PerPass, 4 of 48 for LastFull/
        // LastAll); the remaining visits keep fixed F16 sliding-window rings outside any KV pool.
        constexpr std::uint64_t kPageTokens = 64ULL;
        constexpr std::uint64_t kRingExtra  = 32ULL;
        std::uint64_t core_begin            = json_u64(text_cfg, "loop_core_begin", layers / 4);
        std::uint64_t core_end              = json_u64(text_cfg, "loop_core_end", (layers * 3) / 4);
        std::uint64_t core_passes           = json_u64(text_cfg, "loop_passes", 3);
        if (text_cfg.is_object() && text_cfg.contains("loop") && text_cfg.at("loop").is_object()) {
            const auto& loop = text_cfg.at("loop");
            core_passes      = json_u64(loop, "num_passes", core_passes);
            if (core_passes > 1) {
                core_begin = json_u64(loop, "core_start", core_begin);
                core_end   = json_u64(loop, "core_end", core_end);
            } else {
                core_begin = 0;
                core_end   = 0;
            }
        }
        std::uint64_t full_in_core       = 0;
        std::uint64_t full_outside_core  = 0;
        std::uint64_t slide_in_core      = 0;
        std::uint64_t slide_outside_core = 0;
        if (text_cfg.is_object() && text_cfg.contains("layer_types") &&
            text_cfg.at("layer_types").is_array() && text_cfg.at("layer_types").size() == layers) {
            const auto& types = text_cfg.at("layer_types");
            for (std::uint64_t i = 0; i < layers; ++i) {
                const bool in_core = core_passes > 1 && i >= core_begin && i < core_end;
                const bool is_full =
                    types[i].is_string() && types[i].get_ref<const std::string&>() == "full_attention";
                if (is_full) {
                    ++(in_core ? full_in_core : full_outside_core);
                } else {
                    ++(in_core ? slide_in_core : slide_outside_core);
                }
            }
        } else {
            const std::uint64_t core_layers =
                core_passes > 1 && core_end > core_begin ? core_end - core_begin : 0;
            const std::uint64_t non_core_layers = layers > core_layers ? layers - core_layers : 0;
            const auto [total_full_layers, total_slide_layers] =
                count_layer_kinds(text_cfg, layers, 6);
            full_in_core       = layers > 0 ? (total_full_layers * core_layers) / layers : 0;
            full_outside_core  = total_full_layers > full_in_core ? total_full_layers - full_in_core : 0;
            slide_in_core      = core_layers > full_in_core ? core_layers - full_in_core : 0;
            slide_outside_core =
                non_core_layers > full_outside_core ? non_core_layers - full_outside_core : 0;
        }
        const std::uint64_t full_visits =
            options.loop_kv == LoopKvCache::PerPass
                ? sat_add(full_outside_core, sat_mul(full_in_core, core_passes))
                : sat_add(full_outside_core, full_in_core);
        const std::uint64_t slide_visits =
            options.loop_kv == LoopKvCache::LastAll
                ? sat_add(slide_outside_core, slide_in_core)
                : sat_add(slide_outside_core, sat_mul(slide_in_core, core_passes));
        const std::uint64_t total_visits = sat_add(full_visits, slide_visits);

        const std::uint64_t full_pos_bytes =
            sat_mul(kv_heads, kv_head_row_bytes(options.kv_cache, head_dim).total());
        const std::uint64_t global_slots =
            round_up_u64(sat_add(options.max_context, 1ULL), 256ULL);
        const std::uint64_t lane_pages = global_slots / kPageTokens;
        const std::uint64_t page_group_bytes =
            sat_mul(sat_mul(kPageTokens, full_visits), full_pos_bytes);
        out.one_seq_pooled_kv_bytes = sat_mul(lane_pages, page_group_bytes);
        out.pooled_kv_bytes         = sat_mul(sequences, out.one_seq_pooled_kv_bytes);
        out.pool_unit_bytes         = page_group_bytes;

        // Inkling 2 converter writes sliding_window_size (1,024 on the released model).
        const std::uint64_t window =
            json_u64(text_cfg, "sliding_window_size", json_u64(text_cfg, "sliding_window", 1024));
        const std::uint64_t ring   = round_up_u64(sat_add(window, kRingExtra), 16ULL);
        const std::uint64_t copies =
            (options.context_cache.enabled && options.purpose == EnginePurpose::Generation)
                ? 2ULL
                : 1ULL;
        const std::uint64_t ring_per_tok =
            sat_mul(sat_mul(2ULL, slide_visits), sat_mul(sat_mul(kv_heads, head_dim), 2ULL));
        out.fixed_kv_bytes = sat_mul(sat_mul(copies, sequences), sat_mul(ring, ring_per_tok));
        if (kv_storage_sealed(options.kv_cache)) {
            // Sealed KV keeps INT8 edge stores (and their checkpoints) outside the page pool.
            const std::uint64_t edge_per_visit_seq = sat_mul(
                2ULL, static_cast<std::uint64_t>(sealed_kv_edge_role_bytes(
                          static_cast<std::int32_t>(head_dim), static_cast<std::int32_t>(kv_heads))));
            const std::uint64_t sealed_edges =
                sat_mul(sat_mul(copies, full_visits), sat_mul(sequences, edge_per_visit_seq));
            out.fixed_kv_bytes = sat_add(out.fixed_kv_bytes, sealed_edges);
        }
        out.total_kv_bytes   = sat_add(out.pooled_kv_bytes, out.fixed_kv_bytes);
        out.per_seq_kv_bytes = sequences > 0 ? out.total_kv_bytes / sequences : out.total_kv_bytes;
        out.total_state_bytes = sat_mul(sat_mul(sequences, total_visits), sat_mul(hidden, 2ULL));
        // Measured sm_86 workspace is about 1,182 MiB for device experts and 1,974 MiB for off-GPU
        // experts (4096-token prompt spans).
        out.workspace_per_device =
            options.expert_residency == ExpertResidency::Device ? 1280ULL * kMiB : 2048ULL * kMiB;
        return out;
    }

    if (architecture == "Mistral5ForCausalLM") {
        const auto sub_u64 = [&](const char* section, const char* key,
                                 std::uint64_t fallback) noexcept -> std::uint64_t {
            if (!text_cfg.is_object() || !text_cfg.contains(section)) { return fallback; }
            const auto& sec = text_cfg.at(section);
            return sec.is_object() ? json_u64(sec, key, fallback) : fallback;
        };
        std::string pattern_str;
        std::uint64_t attn_layers = layers;
        std::uint64_t gdp_layers  = 0;
        if (text_cfg.is_object() && text_cfg.contains("hybrid_layer_pattern") &&
            text_cfg.at("hybrid_layer_pattern").is_string()) {
            pattern_str = text_cfg.at("hybrid_layer_pattern").get_ref<const std::string&>();
            attn_layers = static_cast<std::uint64_t>(std::count(pattern_str.begin(), pattern_str.end(), '*'));
            gdp_layers  = static_cast<std::uint64_t>(std::count(pattern_str.begin(), pattern_str.end(), 'M'));
        }
        const std::size_t device_count = options.devices.empty() ? 1U : options.devices.size();
        const bool mistral_tp          = options.tensor_parallel && device_count > 1;
        const bool mistral_pp          = !options.tensor_parallel && device_count == 2;
        if (mistral_tp) {
            out.kv_shares_by_device.assign(device_count, 0.0);
            out.kv_shares_by_device[0] = 1.0;
            out.state_shares_by_device.assign(device_count, 0.0);
            out.state_shares_by_device[0] = 1.0;
        }
        const std::uint64_t m_hidden     = json_u64(text_cfg, "dim", 3072ULL);
        const std::uint64_t latent       = sub_u64("moe", "expert_latent_dim", 768ULL);
        const std::uint64_t expert_width = sub_u64("moe", "expert_hidden_dim", 4096ULL);
        const std::uint64_t selected     = sub_u64("moe", "num_experts_per_tok", 10ULL);
        const std::uint64_t v_heads      = sub_u64("gdp", "n_v_heads", 24ULL);
        const std::uint64_t qk_dim       = sub_u64("gdp", "qk_head_dim", 128ULL);
        const std::uint64_t v_dim        = sub_u64("gdp", "v_head_dim", 64ULL);
        const std::uint64_t conv_kernel  = sub_u64("gdp", "conv_kernel_size", 4ULL);
        const std::uint64_t householder  = sub_u64("gdp", "num_householder", 3ULL);
        const bool mtp_active =
            options.speculative.backend == SpeculativeBackend::Mtp &&
            options.speculative.draft_tokens > 0;
        std::uint64_t row_bytes = 656ULL;
        switch (options.kv_cache) {
        case KvCacheStorage::BFloat16:
        case KvCacheStorage::Float16:
            row_bytes = 1280ULL;
            break;
        case KvCacheStorage::Fp8KeyNvfp4Value:
        case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
            row_bytes = 544ULL;
            break;
        case KvCacheStorage::Nvfp4Group16:
            row_bytes = 432ULL;
            break;
        case KvCacheStorage::RotatedLloyd4KeyInt4Value:
        case KvCacheStorage::RotatedInt4KeyInt4ValueE8:
            row_bytes = 416ULL;
            break;
        case KvCacheStorage::RotatedE8RootKeyInt4Value:
            row_bytes = 352ULL;
            break;
        default:
            row_bytes = 656ULL;
            break;
        }
        const std::uint64_t kv_per_tok =
            sat_add(sat_mul(attn_layers, row_bytes), mtp_active ? 1280ULL : 0ULL);
        out.per_seq_kv_bytes = sat_mul(kv_per_tok, options.max_context);
        out.total_kv_bytes   = sat_mul(sequences, out.per_seq_kv_bytes);
        out.pooled_kv_bytes  = out.total_kv_bytes;
        const std::uint64_t g0 = granule_for(0);
        out.pool_unit_bytes    = g0;
        out.one_seq_pooled_kv_bytes = round_up_u64(out.per_seq_kv_bytes, g0);

        const std::uint64_t conv_hist = conv_kernel > 1ULL ? conv_kernel - 1ULL : 0ULL;
        const std::uint64_t state_stride = sat_add(
            sat_mul(sat_mul(v_heads, qk_dim), sat_mul(v_dim, 4ULL)),
            sat_mul(conv_hist,
                    sat_mul(sat_add(sat_mul(sat_add(1ULL, householder), sat_mul(v_heads, qk_dim)),
                                    sat_mul(householder, sat_mul(v_heads, v_dim))),
                            2ULL)));
        const std::uint64_t one_copy =
            sat_add(sat_mul(gdp_layers, state_stride), mtp_active ? sat_mul(m_hidden, 2ULL) : 0ULL);
        const std::uint32_t mtp_tokens = mtp_active ? options.speculative.draft_tokens : 0U;
        const std::uint32_t lookup_tokens =
            lookup_widths(options.speculative, 14, SpeculativeOptions::kAutomaticLookupDraftTokens,
                          "Mistral 5")
                .rows;
        const std::uint32_t widest = std::max(lookup_tokens, mtp_tokens);
        const std::uint32_t shared_rows =
            (options.max_concurrency > 1 && widest != 0)
                ? (options.expert_residency == ExpertResidency::Device ? 16U : 8U)
                : 0U;
        const std::uint64_t trail_rows =
            mistral5_verification_trail_rows(options.max_concurrency, widest, shared_rows);
        const std::uint64_t copies =
            sat_add(sat_mul(sequences, options.structured_output ? 3ULL : 2ULL),
                    sat_add(1ULL, trail_rows));
        out.total_state_bytes = sat_mul(copies, one_copy);
        const std::uint64_t least_workspace = sat_add(
            1024ULL * kMiB,
            sat_mul(2048ULL,
                    sat_mul(sat_add(sat_add(sat_mul(3ULL, m_hidden), latent),
                                    sat_mul(selected, sat_add(expert_width, latent))),
                            2ULL)));
        const std::uint64_t stage_workspace = sat_add(
            sat_add(1024ULL * kMiB,
                    sat_mul(4ULL, least_workspace > 1024ULL * kMiB
                                      ? least_workspace - 1024ULL * kMiB
                                      : 0ULL)),
            sat_mul(2ULL * 8192ULL, sat_mul(sat_mul(3ULL, m_hidden), 4ULL)));
        out.workspace_per_device = least_workspace;
        const bool stream_vision =
            options.enable_vision && options.vision_residency == VisionResidency::Overlay;
        const std::uint32_t prompt_chunk = models::mistral5::mistral5_prompt_chunk_ceiling(
            options.prefill_chunk, options.max_context);
        const std::uint64_t vision_buffer_bytes = models::mistral5::mistral5_vision_buffer_bytes(
            directory, options.enable_vision, stream_vision, mtp_active, prompt_chunk,
            options.max_context, options.vision_max_merged_tokens, options.max_concurrency,
            m_hidden);
        out.first_device_extra_workspace_bytes = vision_buffer_bytes;

        if (options.kv_page_budget_mib != 0) {
            if (is_sealed_kv(options.kv_cache)) {
                throw std::invalid_argument(
                    "--kv-page-budget: a sealed KV cache keeps pages of its own (--kv-dtype)");
            }
            const bool pool_vmm_ok =
                mistral_pp ? (rank_supports_vmm(0) && rank_supports_vmm(1)) : rank_supports_vmm(0);
            if (!pool_vmm_ok) {
                throw std::invalid_argument(
                    "--kv-page-budget requires CUDA virtual memory management");
            }
        }

        const std::uint64_t raw_budget =
            options.kv_page_budget_mib != 0 ? (std::uint64_t(options.kv_page_budget_mib) << 20)
                                            : 0ULL;
        if (mistral_pp) {
            std::uint64_t s0_attn = 0;
            std::uint64_t s1_attn = 0;
            std::uint64_t s0_gdp  = 0;
            std::uint64_t s1_gdp  = 0;
            bool have_split       = false;
            std::uint32_t stage0_blocks = 0;
            std::optional<models::mistral5::Mistral5StageCosts> stage_costs;
            if (!pattern_str.empty()) {
                const bool delivered      = options.expert_residency != ExpertResidency::Device;
                const bool host_embedding = options.embedding_residency == EmbeddingResidency::Host;
                const auto text_it        = directory.components.find("text");
                const bool draft_head     = text_it != directory.components.end() &&
                                        text_it->second.proposal.has_value() &&
                                        !text_it->second.proposal->indexed &&
                                        options.speculative.proposal_head != ProposalHead::Full;
                const auto held = [&](std::string_view name) {
                    if (name == "proposal/head") { return mtp_active && draft_head; }
                    if (starts_with(name, "vision/")) {
                        return options.enable_vision &&
                               !(stream_vision &&
                                 starts_with(name, "vision/vision_encoder/transformer/layers/"));
                    }
                    if (starts_with(name, "mtp/")) {
                        return mtp_active && !ends_with(name, "/experts/w1") &&
                               !ends_with(name, "/experts/w2");
                    }
                    if (starts_with(name, "text/")) {
                        if (host_embedding && name == "text/tok_embeddings/weight") {
                            return false;
                        }
                        return !ends_with(name, "/experts/w1") && !ends_with(name, "/experts/w2");
                    }
                    return false;
                };
                const std::optional<std::uint64_t> effective_expert_cache =
                    options.expert_cache_bytes
                        ? options.expert_cache_bytes
                        : (budget && budget->multi_model_sizing
                               ? std::optional<std::uint64_t>{0ULL}
                               : std::nullopt);
                const std::uint64_t kv_copies =
                    raw_budget > 0 ? 0ULL
                    : (options.expert_residency == ExpertResidency::Device ||
                       effective_expert_cache.has_value())
                        ? sequences
                        : 1ULL;
                const std::uint64_t attn_state_bytes =
                    sat_mul(kv_copies, sat_mul(row_bytes, options.max_context));
                const std::uint64_t gdp_state_bytes = sat_mul(copies, state_stride);
                const std::uint64_t drafter_kv_bytes =
                    mtp_active ? sat_mul(kv_copies, sat_mul(1280ULL, options.max_context)) : 0ULL;
                stage_costs = models::mistral5::build_mistral5_stage_costs(
                    directory, pattern_str, held, delivered, attn_state_bytes, gdp_state_bytes);

                if (options.stage_layers.size() == 2) {
                    stage0_blocks = options.stage_layers[0];
                    have_split    = true;
                } else {
                    const std::uint64_t first = sat_add(
                        stage_costs->first_weight_bytes,
                        sat_add(drafter_kv_bytes, vision_buffer_bytes));
                    const std::uint64_t every = sat_add(
                        sat_add(raw_budget, effective_expert_cache.value_or(0ULL)),
                        delivered ? stage_costs->bank_bytes : 0ULL);
                    std::array<std::uint64_t, 2> free_bytes{};
                    for (std::size_t r = 0; r < 2; ++r) {
                        std::uint64_t avail = 0;
                        if (budget) {
                            const int dev_id = r < options.devices.size()
                                                   ? options.devices[r]
                                                   : static_cast<int>(r);
                            for (const auto& d : budget->devices) {
                                if (d.device == dev_id) {
                                    avail = d.budget_bytes;
                                    break;
                                }
                            }
                        }
                        if (avail == 0) {
                            const double sh =
                                r < shares.size() && shares[r] > 0.0 ? shares[r] : 0.5;
                            avail = std::max<std::uint64_t>(
                                1ULL,
                                static_cast<std::uint64_t>(sh * double(std::uint64_t{1} << 40)));
                        }
                        free_bytes[r] = avail;
                    }
                    models::mistral5::StagePoolConstraint pool_constraint;
                    if (raw_budget > 0) {
                        pool_constraint.kv_page_budget_bytes = raw_budget;
                        pool_constraint.attention_row_bytes  = row_bytes;
                        pool_constraint.mtp_row_bytes        = mtp_active ? 1280ULL : 0ULL;
                        pool_constraint.max_context          = options.max_context;
                        pool_constraint.granules             = {granule_for(0), granule_for(1)};
                    }
                    const std::array<std::uint64_t, 2> workspaces = {stage_workspace,
                                                                     least_workspace};
                    const auto planned = models::mistral5::plan_mistral5_stages(
                        pattern_str, stage_costs->layers, first, every, workspaces, free_bytes,
                        pool_constraint);
                    if (planned) {
                        stage0_blocks = planned->stage_layers(0);
                        have_split    = true;
                    } else if (raw_budget > 0) {
                        throw std::invalid_argument(
                            "--kv-page-budget: one sequence of --max-context positions does not "
                            "fit in any pipeline stage split");
                    }
                }
            }

            if (have_split) {
                std::uint32_t blocks = 0;
                for (const char ch : pattern_str) {
                    if (ch == 'E') { continue; }
                    if (ch == '*') {
                        if (blocks < stage0_blocks) {
                            ++s0_attn;
                        } else {
                            ++s1_attn;
                        }
                    } else if (ch == 'M') {
                        if (blocks < stage0_blocks) {
                            ++s0_gdp;
                        } else {
                            ++s1_gdp;
                        }
                    }
                    ++blocks;
                }
                if (stage_costs) {
                    std::uint64_t w0 = stage_costs->first_weight_bytes;
                    std::uint64_t w1 = 0;
                    for (std::size_t b = 0; b < stage_costs->layers.size(); ++b) {
                        if (b < stage0_blocks) {
                            w0 = sat_add(w0, stage_costs->layers[b].weight_bytes);
                        } else {
                            w1 = sat_add(w1, stage_costs->layers[b].weight_bytes);
                        }
                    }
                    out.explicit_weights_bytes_by_device = {w0, w1};
                }
            } else {
                const double share0 = shares.empty() ? 0.5 : shares[0];
                s0_attn = attn_layers > 0
                              ? std::clamp<std::uint64_t>(
                                    static_cast<std::uint64_t>(
                                        std::llround(double(attn_layers) * share0)),
                                    1ULL, attn_layers)
                              : 0ULL;
                s1_attn = attn_layers - s0_attn;
                s0_gdp  = gdp_layers > 0
                              ? std::clamp<std::uint64_t>(
                                    static_cast<std::uint64_t>(
                                        std::llround(double(gdp_layers) * share0)),
                                    1ULL, gdp_layers)
                              : 0ULL;
                s1_gdp  = gdp_layers - s0_gdp;
            }

            if (raw_budget > 0) {
                out.explicit_kv_bytes_by_device.reserve(2);
                out.total_kv_bytes = 0;
                for (std::size_t r = 0; r < 2; ++r) {
                    const std::uint64_t g = granule_for(r);
                    const std::uint64_t stage_kv_per_tok =
                        sat_add(sat_mul(r == 0 ? s0_attn : s1_attn, row_bytes),
                                (r == 0 && mtp_active) ? 1280ULL : 0ULL);
                    const std::uint64_t stage_min =
                        round_up_u64(sat_mul(stage_kv_per_tok, options.max_context), g);
                    const std::uint64_t pool_r = (raw_budget / g) * g;
                    if (stage_min > 0 && pool_r < stage_min) {
                        throw std::invalid_argument(
                            "--kv-page-budget: one sequence of --max-context positions needs " +
                            format_mib(stage_min) + " of KV pool");
                    }
                    out.explicit_kv_bytes_by_device.push_back(pool_r);
                    out.total_kv_bytes = sat_add(out.total_kv_bytes, pool_r);
                }
            } else if (kv_per_tok > 0) {
                const std::uint64_t s0_kv =
                    sat_add(sat_mul(s0_attn, row_bytes), mtp_active ? 1280ULL : 0ULL);
                const std::uint64_t s1_kv = sat_mul(s1_attn, row_bytes);
                const std::uint64_t denom = sat_add(s0_kv, s1_kv);
                if (denom > 0) {
                    out.kv_shares_by_device = {static_cast<double>(s0_kv) / double(denom),
                                               static_cast<double>(s1_kv) / double(denom)};
                }
            }
            if (one_copy > 0) {
                const std::uint64_t s0_st = sat_add(sat_mul(s0_gdp, state_stride),
                                                    mtp_active ? sat_mul(m_hidden, 2ULL) : 0ULL);
                const std::uint64_t s1_st = sat_mul(s1_gdp, state_stride);
                const std::uint64_t denom = sat_add(s0_st, s1_st);
                if (denom > 0) {
                    out.state_shares_by_device = {static_cast<double>(s0_st) / double(denom),
                                                  static_cast<double>(s1_st) / double(denom)};
                }
            }
        } else if (raw_budget > 0) {
            const std::uint64_t pool0 = (raw_budget / g0) * g0;
            const std::uint64_t min0  = round_up_u64(out.per_seq_kv_bytes, g0);
            if (min0 > 0 && pool0 < min0) {
                throw std::invalid_argument(
                    "--kv-page-budget: one sequence of --max-context positions needs " +
                    format_mib(min0) + " of KV pool");
            }
            out.explicit_kv_bytes_by_device.assign(device_count, 0ULL);
            out.explicit_kv_bytes_by_device[0] = pool0;
            out.total_kv_bytes                 = pool0;
        }
        return out;
    }

    const std::uint64_t kv_elements = sat_mul(sat_mul(2ULL, layers), sat_mul(kv_heads, head_dim));
    const std::uint64_t kv_per_tok  = scale_elem(kv_elements);
    out.total_kv_bytes              = sat_mul(kv_per_tok, tokens);
    out.pooled_kv_bytes             = out.total_kv_bytes;
    out.one_seq_pooled_kv_bytes     = sat_mul(kv_per_tok, options.max_context);
    out.per_seq_kv_bytes            = sequences > 0 ? out.total_kv_bytes / sequences : out.total_kv_bytes;
    out.total_state_bytes           = sat_mul(sat_mul(sequences, layers), sat_mul(hidden, 4ULL));
    return out;
}

} // namespace

TransitionMemoryEstimate
build_load_transition(const std::vector<DeviceMemoryEstimate>& devices,
                      const HostMemoryEstimate& host) {
    TransitionMemoryEstimate out;
    out.source_devices.reserve(devices.size());
    out.target_devices.reserve(devices.size());
    out.additional_peak_devices.reserve(devices.size());
    out.released_devices.reserve(devices.size());
    for (const DeviceMemoryEstimate& dev : devices) {
        out.source_devices.push_back({.device = dev.device, .budget_bytes = 0});
        out.target_devices.push_back({.device = dev.device, .budget_bytes = dev.steady_bytes});
        out.additional_peak_devices.push_back(
            {.device = dev.device, .budget_bytes = dev.peak_bytes});
        out.released_devices.push_back({.device = dev.device, .budget_bytes = 0});
    }
    out.source_ram_bytes             = 0;
    out.source_pinned_bytes          = 0;
    out.target_ram_bytes             = host.steady_ram_bytes;
    out.target_pinned_bytes          = host.steady_pinned_bytes;
    out.additional_peak_ram_bytes    = host.peak_ram_bytes;
    out.additional_peak_pinned_bytes = host.peak_pinned_bytes;
    out.released_ram_bytes           = 0;
    out.released_pinned_bytes        = 0;
    return out;
}

TransitionMemoryEstimate
build_sleep_transition(const MemorySummary& memory, const ResidencyStatus& residency,
                       std::uint64_t host_expert_bytes, std::uint64_t host_ngram_bytes,
                       std::optional<ModelSuspendOptions> suspend,
                       std::optional<std::uint64_t> sequence_snapshot_bytes) {
    TransitionMemoryEstimate out;
    const auto totals = live_device_totals(memory);
    const auto released =
        scale_device_bytes(totals, residency.enabled ? residency.releasable_device_bytes : 0ULL);
    out.source_devices = totals;
    out.released_devices = released;
    out.target_devices.reserve(totals.size());
    out.additional_peak_devices.reserve(totals.size());
    for (std::size_t i = 0; i < totals.size(); ++i) {
        const std::uint64_t retained = totals[i].budget_bytes > released[i].budget_bytes
                                           ? totals[i].budget_bytes - released[i].budget_bytes
                                           : 0ULL;
        out.target_devices.push_back({.device = totals[i].device, .budget_bytes = retained});
        out.additional_peak_devices.push_back({.device = totals[i].device, .budget_bytes = 0});
    }

    const auto [source_ram, source_pinned] =
        live_host_resident_bytes(memory, residency, host_expert_bytes, host_ngram_bytes, suspend);
    out.source_ram_bytes    = source_ram;
    out.source_pinned_bytes = source_pinned;

    // Pinned snapshots were already reserved at initial load; pageable snapshots allocate new
    // host RAM during suspension (including the weight copy when --suspend-weights host is set,
    // and any pageable retained-slot buffers reported by own-core families even under pinned
    // weight snapshots).
    const bool pre_reserved_pinned = suspend
                                         ? (suspend->snapshot_memory == SuspendSnapshotMemory::Pinned)
                                         : (residency.host_reserved_bytes > 0);
    const bool weights_to_host     = suspend && suspend->weights == SuspendWeightSource::Host;
    const std::uint64_t seq_snapshot =
        sequence_snapshot_bytes.value_or(memory.sequence.capacity_bytes);
    const std::uint64_t planned_pageable =
        pre_reserved_pinned
            ? (sequence_snapshot_bytes.has_value() ? *sequence_snapshot_bytes : 0ULL)
            : sat_add(seq_snapshot, weights_to_host ? total_device_weight_capacity(memory) : 0ULL);
    const std::uint64_t existing_pageable =
        pre_reserved_pinned
            ? (residency.host_snapshot_bytes > residency.host_reserved_bytes
                   ? residency.host_snapshot_bytes - residency.host_reserved_bytes
                   : 0ULL)
            : residency.host_snapshot_bytes;
    const std::uint64_t pageable_needed =
        (!residency.enabled || residency.state == ModelResidency::Suspended)
            ? 0ULL
            : (existing_pageable > 0 ? existing_pageable : planned_pageable);
    out.additional_peak_ram_bytes    = pageable_needed;
    out.additional_peak_pinned_bytes = 0;
    out.target_ram_bytes             = sat_add(source_ram, pageable_needed);
    out.target_pinned_bytes          = source_pinned;
    out.released_ram_bytes           = 0;
    out.released_pinned_bytes        = 0;
    return out;
}

TransitionMemoryEstimate
build_wake_transition(const MemorySummary& memory, const ResidencyStatus& residency,
                      std::uint64_t host_expert_bytes, std::uint64_t host_ngram_bytes,
                      std::optional<ModelSuspendOptions> suspend) {
    TransitionMemoryEstimate out;
    const auto full_totals = live_device_totals(memory);
    const auto needed =
        scale_device_bytes(full_totals, residency.enabled ? residency.releasable_device_bytes : 0ULL);
    out.target_devices          = full_totals;
    out.additional_peak_devices = needed;
    out.source_devices.reserve(full_totals.size());
    out.released_devices.reserve(full_totals.size());
    for (std::size_t i = 0; i < full_totals.size(); ++i) {
        const std::uint64_t retained = full_totals[i].budget_bytes > needed[i].budget_bytes
                                           ? full_totals[i].budget_bytes - needed[i].budget_bytes
                                           : 0ULL;
        out.source_devices.push_back({.device = full_totals[i].device, .budget_bytes = retained});
        out.released_devices.push_back({.device = full_totals[i].device, .budget_bytes = 0});
    }

    const auto [source_ram, source_pinned] =
        live_host_resident_bytes(memory, residency, host_expert_bytes, host_ngram_bytes, suspend);
    // The existing snapshot stays live until restoration finishes, without charging it twice.
    // Pageable snapshots release after wake; pre-reserved pinned snapshots stay reserved.
    const bool snapshot_is_pinned = suspend
                                        ? (suspend->snapshot_memory == SuspendSnapshotMemory::Pinned)
                                        : (residency.host_reserved_bytes > 0);
    const std::uint64_t released_pageable =
        snapshot_is_pinned
            ? (residency.host_snapshot_bytes > residency.host_reserved_bytes
                   ? residency.host_snapshot_bytes - residency.host_reserved_bytes
                   : 0ULL)
            : std::max(residency.host_snapshot_bytes, residency.host_reserved_bytes);
    out.source_ram_bytes             = source_ram;
    out.source_pinned_bytes          = source_pinned;
    out.additional_peak_ram_bytes    = 0;
    out.additional_peak_pinned_bytes = 0;
    out.released_ram_bytes           = released_pageable;
    out.released_pinned_bytes        = 0;
    out.target_ram_bytes =
        source_ram > released_pageable ? source_ram - released_pageable : 0ULL;
    out.target_pinned_bytes = source_pinned;
    return out;
}

TransitionMemoryEstimate
build_unload_transition(const MemorySummary& memory, const ResidencyStatus& residency,
                        std::uint64_t host_expert_bytes, std::uint64_t host_ngram_bytes,
                        std::optional<ModelSuspendOptions> suspend) {
    TransitionMemoryEstimate out;
    const auto full_totals = live_device_totals(memory);
    const bool sleeping    = residency.state == ModelResidency::Suspended;
    const auto freed_when_sleeping =
        scale_device_bytes(full_totals, sleeping ? residency.releasable_device_bytes : 0ULL);
    out.source_devices.reserve(full_totals.size());
    out.target_devices.reserve(full_totals.size());
    out.additional_peak_devices.reserve(full_totals.size());
    out.released_devices.reserve(full_totals.size());
    for (std::size_t i = 0; i < full_totals.size(); ++i) {
        const std::uint64_t current =
            full_totals[i].budget_bytes > freed_when_sleeping[i].budget_bytes
                ? full_totals[i].budget_bytes - freed_when_sleeping[i].budget_bytes
                : 0ULL;
        out.source_devices.push_back({.device = full_totals[i].device, .budget_bytes = current});
        out.target_devices.push_back({.device = full_totals[i].device, .budget_bytes = 0});
        out.additional_peak_devices.push_back({.device = full_totals[i].device, .budget_bytes = 0});
        out.released_devices.push_back({.device = full_totals[i].device, .budget_bytes = current});
    }

    const auto [source_ram, source_pinned] =
        live_host_resident_bytes(memory, residency, host_expert_bytes, host_ngram_bytes, suspend);
    out.source_ram_bytes             = source_ram;
    out.source_pinned_bytes          = source_pinned;
    out.target_ram_bytes             = 0;
    out.target_pinned_bytes          = 0;
    out.additional_peak_ram_bytes    = 0;
    out.additional_peak_pinned_bytes = 0;
    out.released_ram_bytes           = source_ram;
    out.released_pinned_bytes        = source_pinned;
    return out;
}

LoadMemoryEstimate estimate_artifact_load(EngineOptions resolved_options,
                                          const artifact::Directory& directory,
                                          std::optional<EngineMemoryBudget> budget,
                                          bool devices_support_vmm,
                                          std::vector<std::uint64_t> device_vmm_granules) {
    LoadMemoryEstimate out;
    out.architecture = read_architecture(directory);
    const bool suspend_capable =
        is_qwen35_core(out.architecture) || out.architecture == "Gemma4ForCausalLM" ||
        is_qwen4_family(out.architecture);
    out.suspend_supported = suspend_capable && resolved_options.suspend.enabled &&
                            !resolved_options.wddm_evictable_budget && devices_support_vmm;
    if (budget) { resolved_options.memory_budget = budget; }
    out.resolved_options = std::move(resolved_options);
    const EngineOptions& options = out.resolved_options;

    std::vector<int> target_devices =
        options.devices.empty() ? std::vector<int>{options.device} : options.devices;
    const std::size_t device_count    = target_devices.size();
    const std::vector<double> shares  = device_shares(options, device_count);
    const bool multi_model_sizing =
        options.memory_budget && options.memory_budget->multi_model_sizing;

    // Validate external DSpine drafter once up front with the loader's exact parser so missing or
    // malformed drafter files fail during estimation rather than after evicting a resident model.
    const std::optional<models::dspine::Config> dspine_cfg = read_dspine_config(options);
    if (dspine_cfg) {
        const auto text_it = directory.components.find("text");
        if (text_it != directory.components.end() && text_it->second.config.is_object()) {
            const auto& cfg          = text_it->second.config;
            const std::uint64_t h    = json_u64(cfg, "hidden_size", dspine_cfg->hidden_size);
            const std::uint64_t v    = json_u64(cfg, "vocab_size", dspine_cfg->vocab_size);
            const std::uint64_t stored =
                json_u64(cfg, "num_hidden_layers", dspine_cfg->num_target_layers);
            const std::uint64_t target_layers =
                out.architecture == "Inkling2ForCausalLM"
                    ? inkling2_visit_count(cfg, stored)
                    : stored;
            models::dspine::check_target(*dspine_cfg, h, v, target_layers, out.architecture);
        }
    }

    // Classify each object from v3 parameter bindings and use auxiliaries when present so opaque
    // object ids map accurately to text, routed experts, vision, and drafter components.
    std::vector<std::optional<TensorRole>> object_roles(directory.objects.size());
    std::vector<std::optional<std::uint64_t>> object_layers(directory.objects.size());
    if (!directory.bindings.empty()) {
        for (const auto& [name, binding] : directory.bindings) {
            const TensorRole role                     = classify_tensor(name);
            const std::optional<std::uint64_t> layer  = extract_layer_index(name);
            for (const artifact::Part& part : binding.parts) {
                if (part.object.index < object_roles.size()) {
                    if (!object_roles[part.object.index]) {
                        object_roles[part.object.index] = role;
                    }
                    if (layer && !object_layers[part.object.index]) {
                        object_layers[part.object.index] = layer;
                    }
                }
            }
        }
        for (const auto& [key, use] : directory.uses) {
            const TensorRole role                    = classify_tensor(use.parameter);
            const std::optional<std::uint64_t> layer = extract_layer_index(use.parameter);
            for (const auto& [aux_name, aux_binding] : use.auxiliaries) {
                for (const artifact::Part& part : aux_binding.parts) {
                    if (part.object.index < object_roles.size()) {
                        if (!object_roles[part.object.index]) {
                            object_roles[part.object.index] = role;
                        }
                        if (layer && !object_layers[part.object.index]) {
                            object_layers[part.object.index] = layer;
                        }
                    }
                }
            }
        }
    }

    // Tally artifact tensor bytes by role so active optional components and expert placement
    // follow the resolved EngineOptions.
    std::uint64_t text_core_bytes       = 0;
    std::uint64_t token_embedding_bytes = 0;
    std::uint64_t routed_expert_bytes   = 0;
    std::uint64_t vision_bytes          = 0;
    std::uint64_t drafter_bytes         = 0;
    std::uint64_t ngram_bytes           = 0;
    std::uint64_t loop_bytes            = 0;
    bool has_routed_experts             = false;
    bool all_routed_experts_wide_exact  = true;
    std::unordered_map<std::uint64_t, std::uint64_t> routed_bytes_by_layer;
    for (std::size_t idx = 0; idx < directory.objects.size(); ++idx) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&directory.objects[idx]);
        if (tensor == nullptr) { continue; }
        const TensorRole role = object_roles[idx].value_or(classify_tensor(tensor->id));
        switch (role) {
        case TensorRole::TextCore:
            text_core_bytes = sat_add(text_core_bytes, tensor->bytes);
            break;
        case TensorRole::TokenEmbedding:
            token_embedding_bytes = sat_add(token_embedding_bytes, tensor->bytes);
            break;
        case TensorRole::RoutedExpert: {
            has_routed_experts = true;
            if (!starts_with(tensor->format, "gguf_") && !starts_with(tensor->format, "stq")) {
                all_routed_experts_wide_exact = false;
            }
            routed_expert_bytes = sat_add(routed_expert_bytes, tensor->bytes);
            const auto layer = object_layers[idx] ? object_layers[idx]
                                                  : extract_layer_index(tensor->id);
            if (layer) {
                routed_bytes_by_layer[*layer] =
                    sat_add(routed_bytes_by_layer[*layer], tensor->bytes);
            }
            break;
        }
        case TensorRole::Vision:
            if (options.enable_vision) { vision_bytes = sat_add(vision_bytes, tensor->bytes); }
            break;
        case TensorRole::DrafterMtp:
        case TensorRole::DrafterProposal:
        case TensorRole::DrafterDFlash:
        case TensorRole::DrafterDFly2:
        case TensorRole::DrafterDSpark:
        case TensorRole::DrafterDSpine:
        case TensorRole::DrafterEagle3:
            if (drafter_role_active(role, options.speculative)) {
                drafter_bytes = sat_add(drafter_bytes, tensor->bytes);
            }
            break;
        case TensorRole::NgramTable:
            if (!options.ngram_table.disabled) {
                ngram_bytes = sat_add(ngram_bytes, tensor->bytes);
            }
            break;
        case TensorRole::LoopAdapter:
            loop_bytes = sat_add(loop_bytes, tensor->bytes);
            break;
        }
    }

    // Place weights onto device vs host according to residency options.
    std::uint64_t device_weights_total = sat_add(text_core_bytes, loop_bytes);
    if (options.embedding_residency == EmbeddingResidency::Host) {
        out.host.pinned_buffer_bytes = sat_add(out.host.pinned_buffer_bytes, token_embedding_bytes);
    } else {
        device_weights_total = sat_add(device_weights_total, token_embedding_bytes);
    }
    if (options.expert_residency == ExpertResidency::Device) {
        device_weights_total = sat_add(device_weights_total, routed_expert_bytes);
    } else if (options.expert_residency == ExpertResidency::Host) {
        const std::uint64_t pinned_experts =
            options.hybrid_experts.host_bytes
                ? std::min(routed_expert_bytes, *options.hybrid_experts.host_bytes)
                : routed_expert_bytes;
        out.host.expert_bytes = pinned_experts;
        if (!options.hybrid_experts.host_bytes) {
            // Without an explicit --expert-host-mib cap, artifact::materialize binds routed
            // experts as PinnedOrFiles and leaves overflow experts in the artifact's files when
            // host RAM or WDDM shared GPU memory is short.
            out.host.elastic_ram_bytes = sat_add(out.host.elastic_ram_bytes, pinned_experts);
            out.host.elastic_pinned_bytes = sat_add(out.host.elastic_pinned_bytes, pinned_experts);
        }
    }

    std::uint64_t vision_device_bytes = 0;
    if (vision_bytes > 0) {
        if (options.vision_residency == VisionResidency::Resident) {
            vision_device_bytes = vision_bytes;
        } else if (options.vision_residency == VisionResidency::Overlay) {
            out.host.pinned_buffer_bytes = sat_add(out.host.pinned_buffer_bytes, vision_bytes);
        } else {
            // VisionResidency::Cpu decodes stored BF16/F16 vision weights to FP32 in host RAM.
            out.host.steady_ram_bytes =
                sat_add(out.host.steady_ram_bytes, sat_add(vision_bytes, vision_bytes));
        }
    }

    if (!options.ngram_table.disabled && !options.ngram_table.path.empty()) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(options.ngram_table.path, ec);
        if (!ec) { ngram_bytes = sz; }
    }

    if (ngram_bytes > 0) {
        if (options.ngram_table.residency == NgramResidency::Ram) {
            out.host.ngram_table_bytes = ngram_bytes;
        } else if (options.ngram_table.residency == NgramResidency::RamHot) {
            const std::uint64_t cap =
                options.ngram_table.ram_budget_bytes.value_or(kDefaultNgramRamHotBytes);
            out.host.ngram_table_bytes = std::min(ngram_bytes, cap);
        } else {
            out.host.ngram_table_bytes = std::min(ngram_bytes, kDefaultNgramDiskCacheBytes);
        }
    }

    // Estimate minimum functional KV cache and recurrent state from family-specific geometry.
    const auto& text_cfg          = directory.components.at("text").config;
    const std::uint64_t sequences = std::max<std::uint64_t>(1, options.max_concurrency);
    const bool has_loop_adapter =
        directory.components.contains("loop") || !options.loop_depth.adapter.empty();
    const bool qwen4_dense = out.architecture == "Qwen4ForCausalLM";
    const bool qwen4_latent_moe =
        text_cfg.is_object() && text_cfg.contains("latent_moe") &&
        !text_cfg.at("latent_moe").is_null();
    const bool qwen4_wide_exact =
        is_qwen4_family(out.architecture) && !options.tensor_parallel && device_count == 1 &&
        options.stage_layers.empty() && !has_loop_adapter &&
        options.expert_residency == ExpertResidency::Device &&
        (qwen4_dense || (!qwen4_latent_moe && has_routed_experts && all_routed_experts_wide_exact));
    FamilyKvAndState family_mem =
        estimate_family_kv_and_state(out.architecture, directory, text_cfg, options,
                                     qwen4_wide_exact, device_vmm_granules, devices_support_vmm,
                                     shares, budget);
    std::uint64_t total_kv_bytes = family_mem.total_kv_bytes;
    std::uint64_t upfront_pinned_kv_bytes =
        family_mem.streaming_upfront ? family_mem.streamed_host_kv_bytes : 0ULL;
    if (options.kv_page_budget_mib != 0 && family_mem.explicit_kv_bytes_by_device.empty()) {
        if (is_qwen35_core(out.architecture)) {
            throw std::invalid_argument(
                "--kv-page-budget pools the KV of the families with a core of their own; "
                "Qwen3.5-family models size their paged KV with --kv-capacity");
        }
        if (out.architecture == "Inkling2ForCausalLM" &&
            (options.kv_cache == KvCacheStorage::Float16 ||
             options.kv_cache == KvCacheStorage::BFloat16 ||
             options.kv_cache == KvCacheStorage::Bf16Packed)) {
            throw std::invalid_argument(
                "Inkling 2: --kv-page-budget requires quantized or sealed KV");
        }
        if (is_sealed_kv(options.kv_cache) && out.architecture != "Inkling2ForCausalLM") {
            throw std::invalid_argument(
                "--kv-page-budget: a sealed KV cache keeps pages of its own (--kv-dtype)");
        }
        if (is_qwen4_family(out.architecture) && (sequences < 2 || device_count != 1)) {
            throw std::invalid_argument(
                "--kv-page-budget: Qwen4/Flash-Next shares its context store among two or more "
                "sequences on one device");
        }
        const std::uint64_t raw_budget = std::uint64_t(options.kv_page_budget_mib) << 20;
        if (is_qwen4_family(out.architecture) && family_mem.qwen4_one_seq_pages > 0 &&
            family_mem.pool_unit_bytes > 0) {
            // Match qwen4_exp_core.cpp: a shared context store allocates (store_pages + 1) physical
            // pages of kPagedKVPageSize positions, and measures per-page bytes from one sequence's
            // store divided by its logical page count.
            const std::uint64_t one        = family_mem.qwen4_one_seq_pages;
            const std::uint64_t stored_one = sat_mul(one + 1ULL, family_mem.pool_unit_bytes);
            const std::uint64_t page       = stored_one / one;
            const std::uint64_t held       = page != 0 ? raw_budget / page : 0ULL;
            if (held < one) {
                throw std::invalid_argument(
                    "--kv-page-budget: one sequence of --max-context positions needs " +
                    format_mib(stored_one) + " of KV pool");
            }
            const std::uint64_t pooled_budget =
                held >= sat_mul(one, sequences)
                    ? family_mem.pooled_kv_bytes
                    : sat_mul(held + 1ULL, family_mem.pool_unit_bytes);
            if (family_mem.streaming_upfront && family_mem.streamed_device_pool_bytes > 0) {
                // When Qwen4 streams KV, --kv-page-budget caps the pinned host context store while
                // device KV keeps the per-sequence streaming pools.
                upfront_pinned_kv_bytes = pooled_budget;
                total_kv_bytes          = sat_mul(sequences, family_mem.streamed_device_pool_bytes);
            } else {
                total_kv_bytes = sat_add(pooled_budget, family_mem.fixed_kv_bytes);
            }
        } else {
            const std::uint64_t page_budget =
                family_mem.pool_unit_bytes > 0
                    ? (raw_budget / family_mem.pool_unit_bytes) * family_mem.pool_unit_bytes
                    : raw_budget;
            if (family_mem.one_seq_pooled_kv_bytes > 0 &&
                page_budget < family_mem.one_seq_pooled_kv_bytes) {
                throw std::invalid_argument(
                    "--kv-page-budget: one sequence of --max-context positions needs " +
                    format_mib(family_mem.one_seq_pooled_kv_bytes) + " of KV pool");
            }
            const std::uint64_t pooled_budget =
                (is_qwen4_family(out.architecture) || out.architecture == "Inkling2ForCausalLM")
                    ? std::min(page_budget, family_mem.pooled_kv_bytes)
                    : page_budget;
            total_kv_bytes = sat_add(pooled_budget, family_mem.fixed_kv_bytes);
        }
    }
    std::uint64_t total_state_bytes =
        sat_add(family_mem.total_state_bytes, family_mem.snapshot_bytes_total);
    if (upfront_pinned_kv_bytes > 0) {
        out.host.pinned_buffer_bytes =
            sat_add(out.host.pinned_buffer_bytes, upfront_pinned_kv_bytes);
    }

    // Expert cache and transfer banks for off-GPU routed experts.
    const bool off_gpu_experts =
        routed_expert_bytes > 0 && options.expert_residency != ExpertResidency::Device;
    std::uint64_t total_expert_cache_bytes = 0;
    if (off_gpu_experts) {
        // Whole-layer MoE delivery (Gemma 4, Flint, Mistral 5, DeepSeek-V4.1, Hy4-Flash, Inkling 2,
        // and native Qwen3.5 MoE) allocates two double-buffered layer banks on each GPU beside any
        // persistent expert cache; Qwen4Exp's ExpertStream needs at least one layer's slots.
        // When multiple distinct routed layers exist (e.g. Mistral 5 Nano's 28 expert layers among
        // 72 sublayers), size from the largest actual layer bank instead of dividing by all layers.
        const std::uint64_t layers =
            std::max<std::uint64_t>(1, json_u64(text_cfg, "num_hidden_layers", 1));
        std::uint64_t max_routed_layer = 0;
        if (routed_bytes_by_layer.size() > 1) {
            for (const auto& [layer_id, bytes] : routed_bytes_by_layer) {
                max_routed_layer = std::max(max_routed_layer, bytes);
            }
        }
        const std::uint64_t one_layer =
            max_routed_layer > 0 ? max_routed_layer : (routed_expert_bytes + layers - 1) / layers;
        const std::uint64_t one_layer_per_device =
            (one_layer + device_count - 1) / device_count;
        const std::uint64_t per_device_bank =
            is_qwen4_family(out.architecture)
                ? std::max(kMinimumExpertBankBytes, one_layer_per_device)
                : std::max(kMinimumExpertBankBytes, sat_mul(2ULL, one_layer_per_device));
        const std::uint64_t transfer_banks = sat_mul(per_device_bank, device_count);
        if (options.expert_cache_bytes) {
            total_expert_cache_bytes = sat_add(*options.expert_cache_bytes, transfer_banks);
        } else if (multi_model_sizing) {
            // Multi-model routing sizes automatic expert caches to minimum functional transfer banks
            // so excess VRAM stays available for other models.
            total_expert_cache_bytes = transfer_banks;
        } else {
            total_expert_cache_bytes = transfer_banks;
        }
        out.host.pinned_buffer_bytes =
            sat_add(out.host.pinned_buffer_bytes, kDefaultExpertPinnedDeliveryBytes);
    }

    // Host KV / context cache sizing.
    if (options.context_cache.enabled) {
        std::uint64_t elastic_kv_cache_bytes = 0;
        std::optional<ContextCacheOptions::HostLimits> qwen35_host_limits;
        if (is_qwen35_core(out.architecture)) {
            if (options.context_cache.host_limits) {
                qwen35_host_limits = options.context_cache.host_limits;
            } else if (!options.context_cache.host_cache_budget_bytes &&
                       !options.context_cache.host_cache_auto &&
                       (options.context_cache.host_state_slots != kDefaultHostStateSlots ||
                        options.context_cache.host_kv_capacity_bytes !=
                            kDefaultHostKvCapacityBytes)) {
                qwen35_host_limits = ContextCacheOptions::HostLimits{
                    options.context_cache.host_state_slots != kDefaultHostStateSlots
                        ? std::optional{options.context_cache.host_state_slots}
                        : std::nullopt,
                    options.context_cache.host_kv_capacity_bytes};
            }
        }
        if (qwen35_host_limits) {
            const std::uint32_t images =
                qwen35_host_limits->images.value_or(kDefaultHostStateSlots);
            if (qwen35_host_limits->kv_bytes == 0 && images == 0) {
                out.host.kv_cache_bytes = 0;
            } else {
                const Qwen35HybridHostSlabGeometry layout =
                    estimate_qwen35_hybrid_host_slab_geometry(directory, text_cfg, options,
                                                              dspine_cfg);
                if (layout.slab_bytes > 0) {
                    const std::uint32_t slabs = models::qwen3_5::detail::hybrid_host_slab_count(
                        layout.slab_bytes, layout.image_slabs, qwen35_host_limits->kv_bytes,
                        images);
                    out.host.kv_cache_bytes =
                        sat_mul(static_cast<std::uint64_t>(slabs),
                                static_cast<std::uint64_t>(layout.slab_bytes));
                } else {
                    out.host.kv_cache_bytes = qwen35_host_limits->kv_bytes;
                }
            }
        } else if (options.context_cache.host_cache_budget_bytes) {
            out.host.kv_cache_bytes = *options.context_cache.host_cache_budget_bytes;
        } else if (options.context_cache.host_cache_auto) {
            if (!options.context_cache.disk_kv_path.empty() ||
                !options.context_cache.hybrid.persistent_file.empty()) {
                out.host.kv_cache_bytes =
                    options.context_cache.host_cache_max_bytes
                        ? std::min<std::uint64_t>(*options.context_cache.host_cache_max_bytes,
                                                  kDefaultHostKvCapacityBytes)
                        : kDefaultHostKvCapacityBytes;
                if (!is_qwen35_core(out.architecture)) {
                    elastic_kv_cache_bytes = out.host.kv_cache_bytes;
                    out.host.elastic_ram_bytes =
                        sat_add(out.host.elastic_ram_bytes, elastic_kv_cache_bytes);
                    out.host.elastic_pinned_bytes =
                        sat_add(out.host.elastic_pinned_bytes, elastic_kv_cache_bytes);
                }
            } else {
                // Under multi-model routing, leave automatic host caches at zero minimum unless an
                // explicit cap is configured so the first model does not consume all host RAM.
                out.host.kv_cache_bytes = 0;
            }
        } else if (options.context_cache.mode == ContextCacheMode::Hybrid) {
            out.host.kv_cache_bytes = kDefaultHybridHostCacheBytes;
            if (!is_qwen35_core(out.architecture)) {
                // Non-Qwen3.5 families use ContextImageStore::pin_reserve, which shrinks an unset
                // default host cache budget to what host RAM and WDDM shared memory allow.
                elastic_kv_cache_bytes = out.host.kv_cache_bytes;
                out.host.elastic_ram_bytes =
                    sat_add(out.host.elastic_ram_bytes, elastic_kv_cache_bytes);
                out.host.elastic_pinned_bytes =
                    sat_add(out.host.elastic_pinned_bytes, elastic_kv_cache_bytes);
            }
        } else {
            out.host.kv_cache_bytes = options.context_cache.host_kv_capacity_bytes;
            if (!is_qwen35_core(out.architecture) &&
                options.context_cache.host_kv_capacity_bytes == kDefaultHostKvCapacityBytes) {
                // Non-Qwen3.5 families default to Legacy mode with kDefaultHostKvCapacityBytes
                // (8 GiB), which ContextImageStore::pin_reserve shrinks to available host RAM.
                elastic_kv_cache_bytes = out.host.kv_cache_bytes;
                out.host.elastic_ram_bytes =
                    sat_add(out.host.elastic_ram_bytes, elastic_kv_cache_bytes);
                out.host.elastic_pinned_bytes =
                    sat_add(out.host.elastic_pinned_bytes, elastic_kv_cache_bytes);
            }
        }
        if (!options.context_cache.hybrid.persistent_file.empty() &&
            !is_qwen35_core(out.architecture) && elastic_kv_cache_bytes > 0) {
            // An existing --prefix-cache-file restores eagerly at load, so router admission
            // reserves up to the file size from the elastic portion of the host KV cache only
            // (never deducting from optional host-expert elasticity).
            std::error_code cache_error;
            const std::uint64_t file_bytes = std::filesystem::file_size(
                options.context_cache.hybrid.persistent_file, cache_error);
            if (!cache_error && file_bytes > 0) {
                const std::uint64_t restored_floor =
                    std::min<std::uint64_t>(file_bytes, elastic_kv_cache_bytes);
                out.host.elastic_ram_bytes =
                    out.host.elastic_ram_bytes > restored_floor
                        ? out.host.elastic_ram_bytes - restored_floor
                        : 0ULL;
                out.host.elastic_pinned_bytes =
                    out.host.elastic_pinned_bytes > restored_floor
                        ? out.host.elastic_pinned_bytes - restored_floor
                        : 0ULL;
            }
        }
    }
    if (options.kv_host_tier.bytes != 0) {
        out.host.kv_cache_bytes = sat_add(out.host.kv_cache_bytes, options.kv_host_tier.bytes);
    }

    const bool graphs_enabled = options.cuda_graph_mode != CudaGraphMode::Off;
    const std::uint64_t graph_bytes =
        graphs_enabled ? (options.cuda_graph_allowance_bytes > 0 ? options.cuda_graph_allowance_bytes
                                                                 : kDefaultCudaGraphEstimateBytes)
                       : 0ULL;

    const auto rebuild_devices = [&](std::uint64_t kv_bytes, std::uint64_t state_bytes) {
        const auto split_weights = split_bytes(device_weights_total, shares);
        const auto& kv_shares =
            family_mem.kv_shares_by_device.size() == device_count ? family_mem.kv_shares_by_device
                                                                  : shares;
        const auto& state_shares =
            family_mem.state_shares_by_device.size() == device_count
                ? family_mem.state_shares_by_device
                : shares;
        const auto split_kv =
            family_mem.explicit_kv_bytes_by_device.size() == device_count
                ? family_mem.explicit_kv_bytes_by_device
                : split_bytes(kv_bytes, kv_shares);
        const auto split_state        = split_bytes(state_bytes, state_shares);
        const auto split_expert_cache = split_bytes(total_expert_cache_bytes, shares);
        out.devices.clear();
        out.devices.reserve(device_count);
        std::uint64_t suspend_state = 0;
        for (std::size_t i = 0; i < device_count; ++i) {
            DeviceMemoryEstimate dev;
            dev.device = target_devices[i];
            if (family_mem.explicit_weights_bytes_by_device.size() == device_count) {
                dev.weights_bytes = family_mem.explicit_weights_bytes_by_device[i];
            } else {
                dev.weights_bytes =
                    i == 0 ? sat_add(split_weights[i], sat_add(drafter_bytes, vision_device_bytes))
                           : split_weights[i];
            }
            dev.kv_cache_bytes        = split_kv[i];
            dev.recurrent_state_bytes = split_state[i];
            dev.workspace_bytes =
                i == 0 ? sat_add(family_mem.workspace_per_device,
                                 family_mem.first_device_extra_workspace_bytes)
                       : family_mem.workspace_per_device;
            dev.cuda_graph_bytes      = graph_bytes;
            dev.expert_cache_bytes    = split_expert_cache[i];
            dev.steady_bytes          = sat_add(
                sat_add(dev.weights_bytes, dev.kv_cache_bytes),
                sat_add(sat_add(dev.recurrent_state_bytes, dev.workspace_bytes),
                        sat_add(dev.cuda_graph_bytes, dev.expert_cache_bytes)));
            dev.transient_peak_bytes =
                i == 0 ? std::min<std::uint64_t>(kDefaultUploadStagingBytes, dev.weights_bytes)
                       : 0ULL;
            dev.peak_bytes = sat_add(dev.steady_bytes, dev.transient_peak_bytes);
            if (out.suspend_supported) {
                if (is_qwen35_core(out.architecture)) {
                    dev.suspend_release_bytes =
                        sat_add(dev.weights_bytes,
                                sat_add(dev.kv_cache_bytes,
                                        sat_add(dev.recurrent_state_bytes, dev.expert_cache_bytes)));
                    dev.suspend_retained_bytes = dev.steady_bytes > dev.suspend_release_bytes
                                                     ? dev.steady_bytes - dev.suspend_release_bytes
                                                     : 0ULL;
                    suspend_state = sat_add(suspend_state,
                                            sat_add(dev.kv_cache_bytes, dev.recurrent_state_bytes));
                    if (options.suspend.weights == SuspendWeightSource::Host) {
                        suspend_state = sat_add(suspend_state, dev.weights_bytes);
                    }
                } else {
                    // Gemma 4 and Qwen4 release the executor and VMM weight arenas on suspend;
                    // prefix state lives in host ContextImageStore, so host snapshot holds only
                    // weights when SuspendWeightSource::Host is selected.
                    dev.suspend_release_bytes  = dev.steady_bytes;
                    dev.suspend_retained_bytes = 0ULL;
                    if (options.suspend.weights == SuspendWeightSource::Host) {
                        suspend_state = sat_add(suspend_state, dev.weights_bytes);
                    }
                }
            } else {
                dev.suspend_release_bytes  = 0;
                dev.suspend_retained_bytes = dev.steady_bytes;
            }
            dev.unload_release_bytes = dev.steady_bytes;
            out.devices.push_back(dev);
        }
        return suspend_state;
    };

    const auto device_budget_exceeded = [&]() -> bool {
        if (!budget) { return false; }
        for (const DeviceMemoryEstimate& dev : out.devices) {
            const auto found = std::find_if(
                budget->devices.begin(), budget->devices.end(),
                [&](const DeviceMemoryCeiling& ceiling) { return ceiling.device == dev.device; });
            if (found != budget->devices.end() && dev.peak_bytes > found->budget_bytes) {
                return true;
            }
        }
        return false;
    };

    std::uint64_t total_suspend_state = rebuild_devices(total_kv_bytes, total_state_bytes);

    // Run Qwen4's fallback sequence against the proposed Engine budget before eviction:
    // 1. Move sequence snapshots to pinned host RAM when both host limits permit.
    // 2. On a single GPU (no tensor or pipeline parallelism), share streamed KV blocks.
    // 3. On a single GPU with multiple sequences, share sparse-attention KV pages.
    if (budget && is_qwen4_family(out.architecture) && device_budget_exceeded()) {
        const std::uint64_t base_pinned = sat_add(
            sat_add(out.host.expert_bytes, out.host.kv_cache_bytes),
            sat_add(out.host.state_cache_bytes, out.host.pinned_buffer_bytes));
        const std::uint64_t base_ram =
            sat_add(base_pinned, sat_add(out.host.steady_ram_bytes, out.host.ngram_table_bytes));
        const std::uint64_t staging =
            device_weights_total > 0
                ? std::min<std::uint64_t>(kDefaultUploadStagingBytes, device_weights_total)
                : 0ULL;
        const HostAdmissionBudget host_check{
            .live_free_ram_bytes = budget->host_ram_bytes,
            .pending_unbacked    = {.ram_bytes    = sat_add(base_ram, staging),
                                    .pinned_bytes = sat_add(base_pinned, staging)},
            .pin_limit_bytes     = budget->host_pinned_bytes,
            .allow_unknown_ram   = !budget->host_ram_bytes.has_value(),
        };
        if (family_mem.snapshot_bytes_total > 0 &&
            assess_host_admission(host_check,
                                  {family_mem.snapshot_bytes_total,
                                   family_mem.snapshot_bytes_total})
                .admitted()) {
            out.host_snapshots = true;
            out.host.pinned_buffer_bytes =
                sat_add(out.host.pinned_buffer_bytes, family_mem.snapshot_bytes_total);
            total_state_bytes   = family_mem.total_state_bytes;
            total_suspend_state = rebuild_devices(total_kv_bytes, total_state_bytes);
        }
        const bool single_device_no_parallel =
            device_count == 1 && !options.tensor_parallel && options.stage_layers.empty();
        // Explicit --kv-page-budget fixes the shared store size and disables automatic sparse KV
        // pooling and automatic switch from resident to streamed KV, but still allows sharing an
        // upfront streamed device pool across sequences on one GPU (qwen4_exp_core.cpp: may_share).
        const bool streaming_eligible =
            !kv_storage_sealed(options.kv_cache) && family_mem.streamed_device_pool_bytes > 0;
        const bool can_share_streamed =
            single_device_no_parallel && sequences > 1 && streaming_eligible &&
            (options.kv_page_budget_mib == 0 || family_mem.streaming_upfront);
        if (can_share_streamed && device_budget_exceeded() &&
            total_kv_bytes > family_mem.streamed_device_pool_bytes) {
            bool host_funded = family_mem.streaming_upfront;
            if (!host_funded) {
                const std::uint64_t cur_pinned = sat_add(
                    sat_add(out.host.expert_bytes, out.host.kv_cache_bytes),
                    sat_add(out.host.state_cache_bytes, out.host.pinned_buffer_bytes));
                const std::uint64_t cur_ram = sat_add(
                    cur_pinned, sat_add(out.host.steady_ram_bytes, out.host.ngram_table_bytes));
                const HostAdmissionBudget stream_host_check{
                    .live_free_ram_bytes = budget->host_ram_bytes,
                    .pending_unbacked    = {.ram_bytes    = sat_add(cur_ram, staging),
                                            .pinned_bytes = sat_add(cur_pinned, staging)},
                    .pin_limit_bytes     = budget->host_pinned_bytes,
                    .allow_unknown_ram   = !budget->host_ram_bytes.has_value(),
                };
                host_funded =
                    assess_host_admission(stream_host_check,
                                          {family_mem.streamed_host_kv_bytes,
                                           family_mem.streamed_host_kv_bytes})
                        .admitted();
                if (host_funded) {
                    out.host.pinned_buffer_bytes =
                        sat_add(out.host.pinned_buffer_bytes, family_mem.streamed_host_kv_bytes);
                }
            }
            if (host_funded) {
                out.shared_streamed_kv = true;
                total_kv_bytes         = family_mem.streamed_device_pool_bytes;
                total_suspend_state    = rebuild_devices(total_kv_bytes, total_state_bytes);
            }
        }
        const std::uint64_t shared_sparse_bytes =
            (family_mem.qwen4_one_seq_pages > 0 && family_mem.pool_unit_bytes > 0)
                ? sat_mul(family_mem.qwen4_one_seq_pages + 1ULL, family_mem.pool_unit_bytes)
                : family_mem.per_seq_kv_bytes;
        if (options.kv_page_budget_mib == 0 && single_device_no_parallel && sequences > 1 &&
            device_budget_exceeded() && shared_sparse_bytes > 0 &&
            total_kv_bytes > shared_sparse_bytes) {
            // Shared sparse-attention KV pool (one sequence plus spare page) charged once per
            // Engine; private state remains per sequence.
            out.shared_sparse_kv = true;
            total_kv_bytes       = std::min(total_kv_bytes, shared_sparse_bytes);
            total_suspend_state  = rebuild_devices(total_kv_bytes, total_state_bytes);
        }
    }

    if (budget && out.resolved_options.memory_budget) {
        out.resolved_options.memory_budget->prefer_host_snapshots     = out.host_snapshots;
        out.resolved_options.memory_budget->prefer_shared_streamed_kv = out.shared_streamed_kv;
        out.resolved_options.memory_budget->prefer_shared_sparse_kv   = out.shared_sparse_kv;
    }

    // Finalize host steady, peak and suspension RAM/pinned footprints.
    if (out.suspend_supported) {
        if (options.suspend.snapshot_memory == SuspendSnapshotMemory::Pinned) {
            out.host.suspend_reserved_bytes       = total_suspend_state;
            out.host.suspend_additional_ram_bytes = 0;
        } else {
            out.host.suspend_reserved_bytes       = 0;
            out.host.suspend_additional_ram_bytes = total_suspend_state;
        }
    }
    const bool ngram_locked =
        options.ngram_table.lock &&
        (options.ngram_table.residency == NgramResidency::Ram ||
         options.ngram_table.residency == NgramResidency::RamHot);
    out.host.steady_pinned_bytes = sat_add(
        sat_add(out.host.expert_bytes, out.host.kv_cache_bytes),
        sat_add(sat_add(out.host.state_cache_bytes, out.host.pinned_buffer_bytes),
                sat_add(out.host.suspend_reserved_bytes,
                        ngram_locked ? out.host.ngram_table_bytes : 0ULL)));
    const std::uint64_t pageable_base = sat_add(
        out.host.steady_ram_bytes, ngram_locked ? 0ULL : out.host.ngram_table_bytes);
    out.host.steady_ram_bytes = sat_add(out.host.steady_pinned_bytes, pageable_base);
    out.host.transient_pinned_bytes =
        device_weights_total > 0
            ? std::min<std::uint64_t>(kDefaultUploadStagingBytes, device_weights_total)
            : 0ULL;
    out.host.transient_ram_bytes = out.host.transient_pinned_bytes;
    out.host.peak_pinned_bytes =
        sat_add(out.host.steady_pinned_bytes, out.host.transient_pinned_bytes);
    out.host.peak_ram_bytes = sat_add(out.host.steady_ram_bytes, out.host.transient_ram_bytes);
    out.host.suspend_retained_pinned_bytes = out.host.steady_pinned_bytes;
    out.host.suspend_retained_ram_bytes =
        sat_add(out.host.steady_ram_bytes, out.host.suspend_additional_ram_bytes);

    out.load_transition = build_load_transition(out.devices, out.host);

    if (budget) {
        std::vector<DeviceAdmissionBudget> device_budgets;
        device_budgets.reserve(budget->devices.size());
        for (const DeviceMemoryCeiling& ceiling : budget->devices) {
            device_budgets.push_back({.device = ceiling.device,
                                      .live_free_bytes = ceiling.budget_bytes});
        }
        std::vector<DeviceMemoryDemand> device_demands;
        device_demands.reserve(out.devices.size());
        for (const DeviceMemoryEstimate& dev : out.devices) {
            device_demands.push_back(
                {.device = dev.device, .additional_peak_bytes = dev.peak_bytes});
        }
        const HostAdmissionBudget host_budget{
            .live_free_ram_bytes = budget->host_ram_bytes,
            .pin_limit_bytes     = budget->host_pinned_bytes,
            .allow_unknown_ram   = !budget->host_ram_bytes.has_value(),
        };
        const HostMemoryFootprint host_demand{
            .ram_bytes = out.host.peak_ram_bytes > out.host.elastic_ram_bytes
                             ? out.host.peak_ram_bytes - out.host.elastic_ram_bytes
                             : 0ULL,
            .pinned_bytes = out.host.peak_pinned_bytes > out.host.elastic_pinned_bytes
                                ? out.host.peak_pinned_bytes - out.host.elastic_pinned_bytes
                                : 0ULL,
        };
        const MemoryAdmissionResult admission =
            assess_memory_admission(device_budgets, host_budget, device_demands, host_demand);
        out.fits = admission.admitted();
        if (!out.fits) {
            std::ostringstream message;
            switch (admission.failure) {
            case MemoryAdmissionFailure::Vram:
                message << "insufficient VRAM on device " << admission.device.value_or(0)
                        << ": requires " << format_mib(admission.required_bytes) << ", "
                        << format_mib(admission.available_bytes) << " available";
                break;
            case MemoryAdmissionFailure::VramUnavailable:
                message << "free VRAM on device " << admission.device.value_or(0)
                        << " is unavailable (requires " << format_mib(admission.required_bytes)
                        << ")";
                break;
            case MemoryAdmissionFailure::Ram:
                message << "insufficient host RAM: requires "
                        << format_mib(admission.required_bytes) << ", "
                        << format_mib(admission.available_bytes) << " available";
                break;
            case MemoryAdmissionFailure::RamUnavailable:
                message << "available host RAM cannot be determined (requires "
                        << format_mib(admission.required_bytes) << ")";
                break;
            case MemoryAdmissionFailure::PinnedMemory:
                message << "insufficient pinnable host memory: requires "
                        << format_mib(admission.required_bytes) << ", "
                        << format_mib(admission.available_bytes) << " available";
                break;
            case MemoryAdmissionFailure::InvalidFootprint:
                message << "invalid host memory footprint estimate";
                break;
            case MemoryAdmissionFailure::None:
                break;
            }
            out.refusal_reason = message.str();
        }
    }

    return out;
}

} // namespace ninfer::runtime
