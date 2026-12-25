#pragma once

// The models a router-mode server can serve, read from a models directory and a preset file in
// llama.cpp's conventions. Each model carries the layers of serve options it is started with: its
// preset's global section, then its own section, then the router's configuration files and command
// line, each overriding the ones before (product/option_layers.h) -- the command line's precedence
// over presets is llama.cpp's.

#include "product/launch_config/launch_config.h"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::serve {

// What the catalog needs to know about one `.ninfer` file. The serving layer fills it from the
// Engine's artifact inspection, so the catalog (which the portable launcher also links) reads no
// artifact itself.
struct CatalogArtifactInfo {
    // A standalone n-gram or Engram table, which is not a model.
    bool is_table = false;
    // "qwen4_ngram", "deepseek_v41_engram" or "hy4_flash_engram" for a table or a model that
    // names one.
    std::string table_family;
    // The model names a table that it does not store.
    bool requires_external_table = false;
    bool embeds_table            = false;
    std::string table_digest;
    std::string table_format;
    std::string table_signature;
};

// Returns nothing for a file that cannot be read as an artifact.
using ArtifactInspector =
    std::function<std::optional<CatalogArtifactInfo>(const std::filesystem::path&)>;

struct CatalogModel {
    // Public id: the preset section name, or the artifact's stem (or its directory's name) in a
    // models directory.
    std::string id;
    std::vector<std::string> aliases;
    std::filesystem::path artifact;
    // The model's own section asks for --model-suspend, which a family without suspend refuses;
    // asked for in what the models share, it applies to those that have it.
    bool needs_suspend = false;
    // Serve option layers for this model, lowest precedence first, without the program name and
    // artifact path.
    std::vector<product::ArgumentLayer> layers;
    bool load_on_startup = false;
};

// The .ninfer artifacts directly in `directory`, and each subdirectory holding exactly one model.
// With an `inspector`, standalone table artifacts are not models: they never appear in the
// catalog and do not count against a subdirectory's one model.
[[nodiscard]] std::vector<CatalogModel> discover_models(const std::filesystem::path& directory,
                                                         const ArtifactInspector& inspector = {});

// Merges the directory's models with the preset's sections. A preset (product::read_config_file) has
// `[*]` with defaults for every model; any other section is a model: `model` (or `artifact`) is its
// artifact path, `alias` a comma-separated list of further ids, `load-on-startup` a boolean; every
// other key is a serve option without its leading dashes, as in a launch configuration
// (product::append_config_option). A section whose name matches a model found in the models
// directory configures that model and needs no path. Each model's layers are its table, `[*]`, its
// own section, then `shared` (the router's configuration files and command line). Throws
// std::invalid_argument for an unknown or duplicate id, a section without an artifact, or a
// malformed entry.
//
// With an `inspector`, a model that names a table it does not store, and whose layers set neither
// --ngram-table nor --no-ngram-table, gets --ngram-table with the table artifact of the same
// family and digest that lies beside it or in `models_dir`. For Qwen4 n-gram tables only, when no
// exact digest matches across those directories, a unique table across both directories in another
// supported row format with matching hash constants and geometry is used; Engram tables, a
// different-digest table of the same format, malformed descriptors, and ambiguous cross-format
// sets never match. The router's `--model-suspend auto` yields to the `--model-suspend` or
// `--no-model-suspend` of a model's own preset section.
//
// When `models_cache_dir` is set, every model that names neither `--disk-kv-path`,
// `--prefix-cache-file`, `--no-prefix-reuse`, nor a hybrid-only prefix cache option receives
// `--disk-kv-path` and `--disk-kv-restore` (plus `--disk-kv-gib` when
// `models_cache_gib_per_model` is set) as its lowest-precedence cache layer. Explicit
// `--prefix-cache-file` paths must be unique across the catalog.
[[nodiscard]] std::vector<CatalogModel>
build_catalog(const std::optional<std::filesystem::path>& models_dir,
              const std::optional<product::ConfigFile>& preset,
              const std::vector<product::ArgumentLayer>& shared,
              const ArtifactInspector& inspector = {},
              const std::optional<std::filesystem::path>& models_cache_dir = std::nullopt,
              std::optional<std::uint64_t> models_cache_gib_per_model        = std::nullopt);

} // namespace ninfer::serve
