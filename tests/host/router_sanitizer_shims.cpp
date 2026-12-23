// Minimal CPU-only shims so the standalone router sanitizer script
// (scripts/run-router-sanitizers.sh) can link tests/test_model_registry.cpp and
// tests/test_memory_budget.cpp without the CUDA runtime, spdlog, or FFmpeg.
#include "artifact/reader.h"
#include "ninfer/engine.h"
#include "product/logging/logging.h"
#include "serve/generation_service.h"

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::product {

LogLevel parse_log_level(std::string_view value) {
    if (value == "trace") { return LogLevel::Trace; }
    if (value == "debug") { return LogLevel::Debug; }
    if (value == "info") { return LogLevel::Info; }
    if (value == "warning" || value == "warn") { return LogLevel::Warning; }
    if (value == "error") { return LogLevel::Error; }
    if (value == "critical" || value == "fatal") { return LogLevel::Critical; }
    if (value == "off") { return LogLevel::Off; }
    throw std::invalid_argument("invalid log level: " + std::string(value));
}

} // namespace ninfer::product

namespace ninfer {
namespace {

std::string component_architecture(const artifact::Component& component) {
    const auto& config = component.config;
    if (config.is_object() && config.contains("architectures") &&
        config.at("architectures").is_array() && !config.at("architectures").empty() &&
        config.at("architectures")[0].is_string()) {
        return config.at("architectures")[0].get<std::string>();
    }
    return {};
}

std::string component_string(const artifact::Component& component, const char* key) {
    const auto& config = component.config;
    if (config.is_object() && config.contains(key) && config.at(key).is_string()) {
        return config.at(key).get<std::string>();
    }
    return {};
}

std::string table_digest_of(const artifact::Component& component) {
    std::string digest = component_string(component, "table_sha256");
    if (digest.size() != 64 || digest.find_first_not_of("0123456789abcdef") != std::string::npos) {
        return {};
    }
    return digest;
}

ArtifactTableKind engram_table_kind(const artifact::Component& engram) {
    if (component_string(engram, "model_type") == "hy4_flash_engram" ||
        component_architecture(engram) == "HYV4FlashEngramTable") {
        return ArtifactTableKind::Hy4FlashEngram;
    }
    if (component_string(engram, "model_type") == "deepseek_v41_engram" ||
        component_architecture(engram) == "DeepseekV41EngramTable") {
        return ArtifactTableKind::DeepseekV41Engram;
    }
    return ArtifactTableKind::None;
}

bool is_supported_qwen4_ngram_format(std::string_view format) {
    return format == "gguf_iq4_nl" || format == "gguf_q8_0" || format == "bf16" ||
           format == "nf4_g16_e4m3fn" || format == "fp8_e4m3fn_row_fp16";
}

std::string table_signature_of(const artifact::Component& component, ArtifactTableKind kind) {
    if (kind != ArtifactTableKind::Qwen4Ngram) { return {}; }
    const auto& config = component.config;
    if (!config.is_object()) { return {}; }
    if (!config.contains("architectures") || !config.at("architectures").is_array() ||
        config.at("architectures").size() != 1 ||
        config.at("architectures")[0] != "Qwen4ExpNgramTable" || !config.contains("model_type")) {
        return {};
    }
    if (table_digest_of(component).empty() ||
        !is_supported_qwen4_ngram_format(component_string(component, "format"))) {
        return {};
    }
    static constexpr const char* kKeys[] = {"vocab_size",      "eos_token_id", "ngram_size",
                                            "heads_per_ngram", "row_width",    "rows",
                                            "multipliers",     "head_vocab",   "head_offset"};
    artifact::Json canonical = artifact::Json::object();
    for (const char* key : kKeys) {
        if (!config.contains(key)) { return {}; }
        canonical[key] = config.at(key);
    }
    return canonical.dump();
}

} // namespace

ArtifactInspection Engine::inspect_artifact(const std::filesystem::path& path) {
    const artifact::Reader reader(path);
    const artifact::Directory& d = reader.directory();
    ArtifactInspection out;
    if (!d.components.contains("text")) {
        if (d.components.contains("ngram") && d.bindings.contains("ngram/table")) {
            const artifact::Component& table = d.component("ngram");
            out.kind                         = ArtifactKind::NgramTable;
            out.table_kind                   = ArtifactTableKind::Qwen4Ngram;
            out.architecture                 = component_architecture(table);
            out.embeds_table                 = true;
            out.table_digest                 = table_digest_of(table);
            out.table_format                 = component_string(table, "format");
            out.table_signature              = table_signature_of(table, out.table_kind);
        } else if (d.components.contains("engram") && d.bindings.contains("engram/table")) {
            const artifact::Component& table = d.component("engram");
            const ArtifactTableKind kind     = engram_table_kind(table);
            if (kind == ArtifactTableKind::None) { return out; }
            out.kind                         = ArtifactKind::EngramTable;
            out.table_kind                   = kind;
            out.architecture                 = component_architecture(table);
            out.embeds_table                 = true;
            out.table_digest                 = table_digest_of(table);
            out.table_format                 = component_string(table, "format");
            out.table_signature              = table_signature_of(table, out.table_kind);
        }
        return out;
    }
    out.kind                    = ArtifactKind::TextModel;
    out.architecture            = component_architecture(d.component("text"));
    const char* table_component = nullptr;
    if (d.components.contains("ngram")) {
        out.table_kind  = ArtifactTableKind::Qwen4Ngram;
        table_component = "ngram";
    } else if (d.components.contains("engram")) {
        out.table_kind  = engram_table_kind(d.component("engram"));
        table_component = "engram";
    }
    if (table_component != nullptr) {
        const artifact::Component& table = d.component(table_component);
        out.embeds_table                 = d.bindings.contains(std::string(table_component) + "/table");
        out.table_digest                 = table_digest_of(table);
        out.table_format                 = component_string(table, "format");
        out.table_signature              = table_signature_of(table, out.table_kind);
        out.requires_external_table      = !out.embeds_table && !out.table_digest.empty();
    }
    return out;
}

} // namespace ninfer

namespace ninfer::serve {

ArtifactInspector make_catalog_artifact_inspector() {
    return [](const std::filesystem::path& path) -> std::optional<CatalogArtifactInfo> {
        try {
            const ninfer::ArtifactInspection inspection = ninfer::Engine::inspect_artifact(path);
            if (inspection.kind == ninfer::ArtifactKind::Unknown) { return std::nullopt; }
            CatalogArtifactInfo info;
            info.is_table = inspection.kind == ninfer::ArtifactKind::NgramTable ||
                            inspection.kind == ninfer::ArtifactKind::EngramTable;
            switch (inspection.table_kind) {
            case ninfer::ArtifactTableKind::Qwen4Ngram:
                info.table_family = "qwen4_ngram";
                break;
            case ninfer::ArtifactTableKind::DeepseekV41Engram:
                info.table_family = "deepseek_v41_engram";
                break;
            case ninfer::ArtifactTableKind::Hy4FlashEngram:
                info.table_family = "hy4_flash_engram";
                break;
            case ninfer::ArtifactTableKind::None:
                break;
            }
            info.requires_external_table = inspection.requires_external_table;
            info.embeds_table            = inspection.embeds_table;
            info.table_digest            = inspection.table_digest;
            info.table_format            = inspection.table_format;
            info.table_signature         = inspection.table_signature;
            return info;
        } catch (const std::exception&) { return std::nullopt; }
    };
}

} // namespace ninfer::serve
