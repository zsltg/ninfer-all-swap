#include "runtime/engine/load_estimate.h"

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
    // - Legacy/synthetic fixtures: .experts., .routed_experts., .latent_experts., experts_
    if (contains(id, "/moe/experts/") || ends_with(id, "/moe/gate_up") ||
        ends_with(id, "/moe/down") || contains(id, "/moe/gate_up/") ||
        contains(id, "/moe/down/") || contains(id, ".experts.") ||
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
        (!snapshot_is_pinned && residency.state == ModelResidency::Suspended)
            ? std::max(residency.host_snapshot_bytes, residency.host_reserved_bytes)
            : 0ULL;
    const std::uint64_t ram_total =
        sat_add(sat_add(pinned_total, host_ngram_bytes), pageable_snapshot);
    return {ram_total, pinned_total};
}

struct FamilyKvAndState {
    std::uint64_t total_kv_bytes         = 0;
    std::uint64_t per_seq_kv_bytes       = 0;
    std::uint64_t total_state_bytes      = 0;
    std::uint64_t snapshot_bytes_total   = 0;
    std::uint64_t streamed_kv_per_seq    = 0;
    std::uint64_t workspace_per_device   = kDefaultWorkspaceBytes;
};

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
                                              const EngineOptions& options) noexcept {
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
        const auto [sparse_layers, gdn_layers] = count_layer_kinds(text_cfg, layers, 4);
        const std::uint64_t kv_per_tok =
            scale_elem(sat_mul(sat_mul(2ULL, sparse_layers), sat_mul(kv_heads, head_dim)));
        out.per_seq_kv_bytes = sat_mul(kv_per_tok, options.max_context);
        out.total_kv_bytes   = sat_mul(kv_per_tok, tokens);
        const std::uint64_t v_heads = json_u64(text_cfg, "linear_num_value_heads", 32);
        const std::uint64_t k_dim   = json_u64(text_cfg, "linear_key_head_dim", 128);
        const std::uint64_t v_dim   = json_u64(text_cfg, "linear_value_head_dim", 128);
        const std::uint64_t gdn_per_seq =
            sat_mul(gdn_layers, sat_mul(sat_mul(v_heads, k_dim), sat_mul(v_dim, 4ULL)));
        out.total_state_bytes = sat_mul(sequences, gdn_per_seq);
        const std::uint64_t kept =
            (options.context_cache.enabled || options.structured_output) ? 2ULL : 1ULL;
        out.snapshot_bytes_total = sat_mul(kept, out.total_state_bytes);
        out.streamed_kv_per_seq  = sparse_layers > 0 ? out.per_seq_kv_bytes / 2ULL : 0ULL;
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
        out.total_kv_bytes    = sat_add(sat_mul(full_per_tok, tokens),
                                        sat_mul(slide_per_tok, slide_tokens));
        out.per_seq_kv_bytes     = sequences > 0 ? out.total_kv_bytes / sequences : out.total_kv_bytes;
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
        out.total_kv_bytes    = sat_mul(per_tok, tokens);
        out.per_seq_kv_bytes  = sequences > 0 ? out.total_kv_bytes / sequences : out.total_kv_bytes;
        out.total_state_bytes = sat_mul(sat_mul(sequences, layers), sat_mul(hidden, 2ULL));
        // Measured workspaces: DeepSeek-V4.1-Flash uses about 1,460 MiB on sm_86; Hy4-Flash keeps a
        // conservative 384 MiB allowance for prefill chunking (2048 -> 1024 -> 512).
        out.workspace_per_device =
            architecture == "DeepseekV41ForCausalLM" ? 1536ULL * kMiB : 384ULL * kMiB;
        return out;
    }

    if (architecture == "Inkling2ForCausalLM") {
        // Inkling 2 runs its core layers three times per token; PerPass keeps KV per visit.
        const std::uint64_t visits =
            options.loop_kv == LoopKvCache::PerPass ? sat_mul(layers, 2ULL) : layers;
        const std::uint64_t kv_per_tok =
            scale_elem(sat_mul(sat_mul(2ULL, visits), sat_mul(kv_heads, head_dim)));
        out.total_kv_bytes   = sat_mul(kv_per_tok, tokens);
        out.per_seq_kv_bytes = sequences > 0 ? out.total_kv_bytes / sequences : out.total_kv_bytes;
        out.total_state_bytes = sat_mul(sat_mul(sequences, visits), sat_mul(hidden, 2ULL));
        // Measured sm_86 workspace is about 1,182 MiB for device experts and 1,974 MiB for off-GPU
        // experts (4096-token prompt spans).
        out.workspace_per_device =
            options.expert_residency == ExpertResidency::Device ? 1280ULL * kMiB : 2048ULL * kMiB;
        return out;
    }

    const std::uint64_t kv_elements = sat_mul(sat_mul(2ULL, layers), sat_mul(kv_heads, head_dim));
    const std::uint64_t kv_per_tok  = scale_elem(kv_elements);
    out.total_kv_bytes              = sat_mul(kv_per_tok, tokens);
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
                       std::optional<ModelSuspendOptions> suspend) {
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
    // host RAM during suspension (including the weight copy when --suspend-weights host is set).
    const bool pre_reserved_pinned = suspend
                                         ? (suspend->snapshot_memory == SuspendSnapshotMemory::Pinned)
                                         : (residency.host_reserved_bytes > 0);
    const bool weights_to_host     = suspend && suspend->weights == SuspendWeightSource::Host;
    const std::uint64_t planned_pageable = sat_add(
        memory.sequence.capacity_bytes, weights_to_host ? total_device_weight_capacity(memory) : 0ULL);
    const std::uint64_t pageable_needed =
        (!residency.enabled || pre_reserved_pinned || residency.state == ModelResidency::Suspended)
            ? 0ULL
            : (residency.host_snapshot_bytes > 0 ? residency.host_snapshot_bytes : planned_pageable);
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
        !snapshot_is_pinned
            ? std::max(residency.host_snapshot_bytes, residency.host_reserved_bytes)
            : 0ULL;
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
    out.architecture      = read_architecture(directory);
    out.suspend_supported = is_qwen35_core(out.architecture) &&
                            resolved_options.suspend.enabled &&
                            !resolved_options.wddm_evictable_budget && devices_support_vmm;
    if (budget) { resolved_options.memory_budget = budget; }
    out.resolved_options = std::move(resolved_options);
    const EngineOptions& options = out.resolved_options;

    std::vector<int> target_devices =
        options.devices.empty() ? std::vector<int>{options.device} : options.devices;
    const std::size_t device_count    = target_devices.size();
    const std::vector<double> shares  = device_shares(options, device_count);
    const bool multi_model_sizing     = budget && budget->multi_model_sizing;

    // Classify each object from v3 parameter bindings and use auxiliaries when present so opaque
    // object ids map accurately to text, routed experts, vision, and drafter components.
    std::vector<std::optional<TensorRole>> object_roles(directory.objects.size());
    if (!directory.bindings.empty()) {
        for (const auto& [name, binding] : directory.bindings) {
            const TensorRole role = classify_tensor(name);
            for (const artifact::Part& part : binding.parts) {
                if (part.object.index < object_roles.size() && !object_roles[part.object.index]) {
                    object_roles[part.object.index] = role;
                }
            }
        }
        for (const auto& [key, use] : directory.uses) {
            const TensorRole role = classify_tensor(use.parameter);
            for (const auto& [aux_name, aux_binding] : use.auxiliaries) {
                for (const artifact::Part& part : aux_binding.parts) {
                    if (part.object.index < object_roles.size() &&
                        !object_roles[part.object.index]) {
                        object_roles[part.object.index] = role;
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
        case TensorRole::RoutedExpert:
            routed_expert_bytes = sat_add(routed_expert_bytes, tensor->bytes);
            break;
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
    const auto& text_cfg           = directory.components.at("text").config;
    const std::uint64_t sequences  = std::max<std::uint64_t>(1, options.max_concurrency);
    FamilyKvAndState family_mem    = estimate_family_kv_and_state(out.architecture, text_cfg, options);
    std::uint64_t total_kv_bytes   = family_mem.total_kv_bytes;
    std::uint64_t total_state_bytes =
        sat_add(family_mem.total_state_bytes, family_mem.snapshot_bytes_total);

    // Expert cache and transfer banks for off-GPU routed experts.
    const bool off_gpu_experts =
        routed_expert_bytes > 0 && options.expert_residency != ExpertResidency::Device;
    std::uint64_t total_expert_cache_bytes = 0;
    if (off_gpu_experts) {
        // Whole-layer MoE delivery (Gemma 4, Flint, DeepSeek-V4.1, Hy4-Flash, Inkling 2, and
        // native Qwen3.5 MoE) allocates two double-buffered layer banks on each GPU beside any
        // persistent expert cache; Qwen4Exp's ExpertStream needs at least one layer's slots.
        const std::uint64_t layers =
            std::max<std::uint64_t>(1, json_u64(text_cfg, "num_hidden_layers", 1));
        const std::uint64_t one_layer = (routed_expert_bytes + layers - 1) / layers;
        const std::uint64_t per_device_bank =
            is_qwen4_family(out.architecture)
                ? std::max(kMinimumExpertBankBytes, one_layer)
                : std::max(kMinimumExpertBankBytes, sat_mul(2ULL, one_layer));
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
                    out.host.elastic_ram_bytes =
                        sat_add(out.host.elastic_ram_bytes, out.host.kv_cache_bytes);
                    out.host.elastic_pinned_bytes =
                        sat_add(out.host.elastic_pinned_bytes, out.host.kv_cache_bytes);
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
                out.host.elastic_ram_bytes =
                    sat_add(out.host.elastic_ram_bytes, out.host.kv_cache_bytes);
                out.host.elastic_pinned_bytes =
                    sat_add(out.host.elastic_pinned_bytes, out.host.kv_cache_bytes);
            }
        } else {
            out.host.kv_cache_bytes = options.context_cache.host_kv_capacity_bytes;
            if (!is_qwen35_core(out.architecture) &&
                options.context_cache.host_kv_capacity_bytes == kDefaultHostKvCapacityBytes) {
                // Non-Qwen3.5 families default to Legacy mode with kDefaultHostKvCapacityBytes
                // (8 GiB), which ContextImageStore::pin_reserve shrinks to available host RAM.
                out.host.elastic_ram_bytes =
                    sat_add(out.host.elastic_ram_bytes, out.host.kv_cache_bytes);
                out.host.elastic_pinned_bytes =
                    sat_add(out.host.elastic_pinned_bytes, out.host.kv_cache_bytes);
            }
        }
        if (!options.context_cache.hybrid.persistent_file.empty() &&
            !is_qwen35_core(out.architecture) && out.host.kv_cache_bytes > 0) {
            // An existing --prefix-cache-file restores eagerly at load, so router admission
            // reserves up to the file size as a non-elastic host cache floor.
            std::error_code cache_error;
            const std::uint64_t file_bytes = std::filesystem::file_size(
                options.context_cache.hybrid.persistent_file, cache_error);
            if (!cache_error && file_bytes > 0) {
                const std::uint64_t restored_floor =
                    std::min<std::uint64_t>(file_bytes, out.host.kv_cache_bytes);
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
        const auto split_weights      = split_bytes(device_weights_total, shares);
        const auto split_kv           = split_bytes(kv_bytes, shares);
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
        if (single_device_no_parallel && sequences > 1 && device_budget_exceeded() &&
            family_mem.streamed_kv_per_seq > 0) {
            const std::uint64_t saved =
                sat_mul(sequences - 1, family_mem.streamed_kv_per_seq);
            out.shared_streamed_kv = true;
            total_kv_bytes         = total_kv_bytes > saved ? total_kv_bytes - saved : 0ULL;
            total_suspend_state    = rebuild_devices(total_kv_bytes, total_state_bytes);
        }
        if (single_device_no_parallel && sequences > 1 && device_budget_exceeded() &&
            family_mem.per_seq_kv_bytes > 0) {
            // Shared sparse-attention KV pool charged once per Engine; private state remains per
            // sequence.
            out.shared_sparse_kv = true;
            total_kv_bytes       = std::min(total_kv_bytes, family_mem.per_seq_kv_bytes);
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
