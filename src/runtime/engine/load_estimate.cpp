#include "runtime/engine/load_estimate.h"

#include "core/paged_kv_storage.h"
#include "core/sealed_kv.h"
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
    DrafterDSpark,
    DrafterDSpine,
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
    if (starts_with(id, "dspark/") || starts_with(id, "dspark.")) {
        return TensorRole::DrafterDSpark;
    }
    if (starts_with(id, "dspine/") || starts_with(id, "dspine.")) {
        return TensorRole::DrafterDSpine;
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
        ends_with(id, "/moe/down") || contains(id, "/moe/gate_up/") ||
        contains(id, "/moe/down/") || ends_with(id, "/experts/w1") ||
        ends_with(id, "/experts/w2") || contains(id, "/experts/w1/") ||
        contains(id, "/experts/w2/") || contains(id, ".experts.") ||
        contains(id, ".routed_experts.") || contains(id, ".latent_experts.") ||
        contains(id, "experts_")) {
        return TensorRole::RoutedExpert;
    }
    if (contains(id, "embed_tokens") || contains(id, "token_embedding")) {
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
    case TensorRole::DrafterDSpark:
        return speculative.backend == SpeculativeBackend::DSpark;
    case TensorRole::DrafterDSpine:
        return speculative.backend == SpeculativeBackend::DSpine;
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
    const std::uint64_t kv_host = sat_add(memory.kv_host_tier_bytes, memory.host_kv_capacity_bytes);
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
    bool streaming_upfront                   = false;
    std::uint64_t workspace_per_device       = kDefaultWorkspaceBytes;
    std::vector<double> kv_shares_by_device;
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

FamilyKvAndState estimate_family_kv_and_state(std::string_view architecture,
                                              const artifact::Json& text_cfg,
                                              const EngineOptions& options,
                                              bool qwen4_wide_exact = false) noexcept {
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
        const auto [full_layers, linear_layers] = count_layer_kinds(text_cfg, layers, 4);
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
        constexpr std::uint64_t kVmmGranule      = 2ULL * kMiB;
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
        for (std::uint64_t r = 0; r < active_ranks; ++r) {
            const std::uint64_t rank_heads = rank_heads_vec[r];
            if (rank_heads == 0) { continue; }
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
                        ((hi + kVmmGranule - 1) / kVmmGranule) - (lo / kVmmGranule);
                    seq_pages = sat_add(seq_pages, pages);
                }
                max_seq_pages_per_layer = std::max(max_seq_pages_per_layer, seq_pages);
            }
            const std::uint64_t rank_min_bytes =
                sat_mul(sat_mul(full_layers, max_seq_pages_per_layer), kVmmGranule);
            // Total pool is split across active ranks by rank_heads / kv_heads; scale up so this
            // rank receives at least rank_min_bytes.
            const std::uint64_t needed_total =
                (sat_mul(rank_min_bytes, kv_heads) + rank_heads - 1) / rank_heads;
            min_total_pool_bytes = std::max(min_total_pool_bytes, needed_total);
        }
        out.one_seq_pooled_kv_bytes = min_total_pool_bytes;
        out.pool_unit_bytes         = sat_mul(active_ranks, kVmmGranule);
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
                                          bool devices_support_vmm) {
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
    bool all_routed_experts_gguf        = true;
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
            if (!starts_with(tensor->format, "gguf_")) { all_routed_experts_gguf = false; }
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
        case TensorRole::DrafterDSpark:
        case TensorRole::DrafterDSpine:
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
        (qwen4_dense || (!qwen4_latent_moe && has_routed_experts && all_routed_experts_gguf));
    FamilyKvAndState family_mem =
        estimate_family_kv_and_state(out.architecture, text_cfg, options, qwen4_wide_exact);
    std::uint64_t total_kv_bytes = family_mem.total_kv_bytes;
    std::uint64_t upfront_pinned_kv_bytes =
        family_mem.streaming_upfront ? family_mem.streamed_host_kv_bytes : 0ULL;
    if (options.kv_page_budget_mib != 0) {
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
        if (options.context_cache.host_cache_budget_bytes) {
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
        const auto split_kv           = split_bytes(kv_bytes, kv_shares);
        const auto split_state        = split_bytes(state_bytes, shares);
        const auto split_expert_cache = split_bytes(total_expert_cache_bytes, shares);
        out.devices.clear();
        out.devices.reserve(device_count);
        std::uint64_t suspend_state = 0;
        for (std::size_t i = 0; i < device_count; ++i) {
            DeviceMemoryEstimate dev;
            dev.device = target_devices[i];
            dev.weights_bytes =
                i == 0 ? sat_add(split_weights[i], sat_add(drafter_bytes, vision_device_bytes))
                       : split_weights[i];
            dev.kv_cache_bytes        = split_kv[i];
            dev.recurrent_state_bytes = split_state[i];
            dev.workspace_bytes       = family_mem.workspace_per_device;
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
