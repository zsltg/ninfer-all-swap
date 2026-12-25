#include "serve/model_catalog.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace ninfer::serve {
namespace {

std::string trim(std::string text) {
    const auto first = std::find_if_not(text.begin(), text.end(),
                                        [](unsigned char c) { return std::isspace(c) != 0; });
    const auto last  = std::find_if_not(text.rbegin(), text.rend(), [](unsigned char c) {
                          return std::isspace(c) != 0;
                       }).base();
    return first < last ? std::string(first, last) : std::string();
}

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

bool is_artifact(const std::filesystem::path& path) {
    return path.extension() == ".ninfer" && std::filesystem::is_regular_file(path);
}

std::vector<std::string> split_aliases(const std::string& value) {
    std::vector<std::string> out;
    std::stringstream stream(value);
    for (std::string item; std::getline(stream, item, ',');) {
        item = trim(item);
        if (!item.empty()) { out.push_back(std::move(item)); }
    }
    return out;
}

// Keys a preset uses that are not serve options.
bool catalog_key(const std::string& key) {
    return key == "model" || key == "artifact" || key == "alias" || key == "load-on-startup" ||
           key == "stop-timeout" || key == "version";
}

bool router_only_preset_key(const std::string& key) {
    return key == "models-max" || key == "models-vram-reserve-mib" ||
           key == "models-ram-reserve-mib" || key == "models-load-concurrency" ||
           key == "models-cache-dir" || key == "models-cache-gib-per-model";
}

bool parse_bool(const std::string& section, const std::string& key, const std::string& value) {
    const std::string word = lower(value);
    if (word == "true" || word == "on" || word == "yes" || word == "1") { return true; }
    if (word == "false" || word == "off" || word == "no" || word == "0") { return false; }
    throw std::invalid_argument("preset [" + section + "]: " + key + " must be a boolean");
}

std::optional<CatalogArtifactInfo> inspect(const ArtifactInspector& inspector,
                                           const std::filesystem::path& path) {
    if (!inspector) { return std::nullopt; }
    try {
        return inspector(path);
    } catch (const std::exception&) { return std::nullopt; }
}

bool is_standalone_table(const ArtifactInspector& inspector, const std::filesystem::path& path) {
    const auto info = inspect(inspector, path);
    return info && info->is_table;
}

// The state of --model-suspend in a list of layers: the last option that names it wins.
enum class SuspendSetting : std::uint8_t { Unset, Auto, Explicit };

bool is_suspend_option(const std::string& argument) {
    return argument == "--model-suspend" || argument == "--no-model-suspend";
}

// True when the argument after `index` is the value of --model-suspend rather than another option.
bool has_suspend_value(const std::vector<std::string>& arguments, std::size_t index) {
    return arguments[index] == "--model-suspend" && index + 1 < arguments.size() &&
           !arguments[index + 1].starts_with('-');
}

SuspendSetting suspend_setting(const std::vector<product::ArgumentLayer>& layers) {
    SuspendSetting setting = SuspendSetting::Unset;
    for (const product::ArgumentLayer& layer : layers) {
        for (std::size_t i = 0; i < layer.arguments.size(); ++i) {
            if (!is_suspend_option(layer.arguments[i])) { continue; }
            if (has_suspend_value(layer.arguments, i)) {
                setting = layer.arguments[i + 1] == "auto" ? SuspendSetting::Auto
                                                          : SuspendSetting::Explicit;
                ++i;
            } else {
                setting = SuspendSetting::Explicit;
            }
        }
    }
    return setting;
}

std::vector<product::ArgumentLayer>
without_suspend_options(std::vector<product::ArgumentLayer> layers) {
    for (product::ArgumentLayer& layer : layers) {
        std::vector<std::string> kept;
        for (std::size_t i = 0; i < layer.arguments.size(); ++i) {
            if (is_suspend_option(layer.arguments[i])) {
                if (has_suspend_value(layer.arguments, i)) { ++i; }
                continue;
            }
            kept.push_back(std::move(layer.arguments[i]));
        }
        layer.arguments = std::move(kept);
    }
    return layers;
}

bool layers_name_ngram_table(const std::vector<product::ArgumentLayer>& layers) {
    for (const product::ArgumentLayer& layer : layers) {
        for (const std::string& argument : layer.arguments) {
            if (argument == "--ngram-table" || argument == "--no-ngram-table") { return true; }
        }
    }
    return false;
}

std::optional<std::string> last_option_value(const std::vector<product::ArgumentLayer>& layers,
                                             std::string_view flag) {
    std::optional<std::string> value;
    for (const product::ArgumentLayer& layer : layers) {
        for (std::size_t i = 0; i < layer.arguments.size(); ++i) {
            if (layer.arguments[i] == flag && i + 1 < layer.arguments.size()) {
                value = layer.arguments[++i];
            }
        }
    }
    return value;
}

bool layers_disable_prefix_reuse(const std::vector<product::ArgumentLayer>& layers) {
    bool disabled = false;
    for (const product::ArgumentLayer& layer : layers) {
        for (const std::string& argument : layer.arguments) {
            if (argument == "--no-prefix-reuse") {
                disabled = true;
            } else if (argument == "--prefix-reuse") {
                disabled = false;
            }
        }
    }
    return disabled;
}

bool layers_name_disk_kv_path(const std::vector<product::ArgumentLayer>& layers) {
    for (const product::ArgumentLayer& layer : layers) {
        for (const std::string& argument : layer.arguments) {
            if (argument == "--disk-kv-path") { return true; }
        }
    }
    return false;
}

bool layers_name_hybrid_only_cache(const std::vector<product::ArgumentLayer>& layers) {
    bool alt_selected = false;
    for (const product::ArgumentLayer& layer : layers) {
        for (const std::string& argument : layer.arguments) {
            if (argument == "--use-alt-prefix-caching") {
                alt_selected = true;
            } else if (argument == "--use-original-prefix-caching") {
                alt_selected = false;
            } else if (argument == "--device-snapshot-slots" ||
                       argument == "--cache-taps-per-request" ||
                       argument == "--cache-tap-ladder" ||
                       argument == "--cache-tap-min-gap") {
                return true;
            }
        }
    }
    return alt_selected;
}

// The .ninfer files directly in `directory`, in path order.
std::vector<std::filesystem::path> artifacts_in(const std::filesystem::path& directory) {
    std::vector<std::filesystem::path> out;
    std::error_code error;
    for (std::filesystem::directory_iterator it(directory, error), end; !error && it != end;
         it.increment(error)) {
        if (is_artifact(it->path())) { out.push_back(it->path()); }
    }
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace

std::vector<CatalogModel> discover_models(const std::filesystem::path& directory,
                                          const ArtifactInspector& inspector) {
    if (!std::filesystem::is_directory(directory)) {
        throw std::invalid_argument("--models-dir is not a directory: " + directory.string());
    }
    std::vector<CatalogModel> out;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (is_artifact(entry.path())) {
            if (is_standalone_table(inspector, entry.path())) { continue; }
            out.push_back({.id = entry.path().stem().string(), .artifact = entry.path()});
            continue;
        }
        if (!entry.is_directory()) { continue; }
        std::vector<std::filesystem::path> artifacts;
        for (const auto& inner : std::filesystem::directory_iterator(entry.path())) {
            if (is_artifact(inner.path()) && !is_standalone_table(inspector, inner.path())) {
                artifacts.push_back(inner.path());
            }
        }
        if (artifacts.size() == 1) {
            out.push_back({.id = entry.path().filename().string(), .artifact = artifacts.front()});
        }
    }
    std::sort(out.begin(), out.end(),
              [](const CatalogModel& a, const CatalogModel& b) { return a.id < b.id; });
    return out;
}

std::vector<CatalogModel>
build_catalog(const std::optional<std::filesystem::path>& models_dir,
              const std::optional<product::ConfigFile>& preset,
              const std::vector<product::ArgumentLayer>& shared,
              const ArtifactInspector& inspector,
              const std::optional<std::filesystem::path>& models_cache_dir,
              std::optional<std::uint64_t> models_cache_gib_per_model) {
    std::vector<CatalogModel> models;
    if (models_dir) { models = discover_models(*models_dir, inspector); }
    product::ArgumentLayer global{.source = "preset [*]", .arguments = {}};
    if (preset) {
        for (const auto& section : preset->sections) {
            if (section.name != "*") { continue; }
            for (const auto& [key, value] : section.entries) {
                if (catalog_key(key)) { continue; }
                if (router_only_preset_key(key)) {
                    throw std::invalid_argument("preset [*]: --" + key +
                                                " applies only to the router command line, not a "
                                                "preset section");
                }
                if (key == "prefix-cache-file") {
                    throw std::invalid_argument(
                        "preset [*]: --prefix-cache-file applies per model in [model] sections, "
                        "not in [*]");
                }
                product::append_config_option(global.arguments, "preset [*]: " + key, key, value);
            }
        }
        for (const auto& section : preset->sections) {
            if (section.name == "*") { continue; }
            auto model = std::find_if(models.begin(), models.end(),
                                      [&](const CatalogModel& m) { return m.id == section.name; });
            if (model == models.end()) {
                models.push_back({.id = section.name});
                model = std::prev(models.end());
            }
            model->layers.push_back({.source = "preset [" + section.name + "]", .arguments = {}});
            for (const auto& [key, value] : section.entries) {
                if (key == "model-suspend") {
                    model->needs_suspend =
                        value != "auto" && parse_bool(section.name, key, value);
                }
                if (key == "model" || key == "artifact") {
                    model->artifact = value;
                } else if (key == "alias") {
                    const auto aliases = split_aliases(value);
                    model->aliases.insert(model->aliases.end(), aliases.begin(), aliases.end());
                } else if (key == "load-on-startup") {
                    model->load_on_startup = parse_bool(section.name, key, value);
                } else if (!catalog_key(key)) {
                    if (router_only_preset_key(key)) {
                        throw std::invalid_argument("preset [" + section.name + "]: --" + key +
                                                    " applies only to router mode, not a per-model "
                                                    "preset section");
                    }
                    product::append_config_option(model->layers.back().arguments,
                                                  "preset [" + section.name + "]: " + key, key,
                                                  value);
                }
            }
            if (model->artifact.empty()) {
                throw std::invalid_argument("preset [" + section.name +
                                            "] names no artifact (model = PATH) and no such model "
                                            "is in --models-dir");
            }
        }
    }
    std::set<std::string> seen;
    std::vector<std::pair<std::filesystem::path, std::string>> seen_prefix_cache_files;
    // Inspections of one build: a table file is read once for every model that could use it.
    std::map<std::string, std::optional<CatalogArtifactInfo>> inspected;
    const auto inspect_cached = [&](const std::filesystem::path& path) {
        const std::string key = path.lexically_normal().string();
        const auto found      = inspected.find(key);
        if (found != inspected.end()) { return found->second; }
        return inspected.emplace(key, inspect(inspector, path)).first->second;
    };
    // A model that names a table it does not store prefers the table artifact of the same family
    // and exact digest (from its own directory first, then the models directory). For Qwen4 n-gram
    // tables only, when no exact digest matches across those directories, it accepts a single
    // compatible table across all searched directories in another supported row format (for example
    // IQ4_NL beside a model naming BF16) with matching hash constants and geometry. Engram tables,
    // same-format wrong-digest tables, malformed descriptors, and ambiguous cross-format sets are
    // never bound automatically.
    const auto bind_ngram_table = [&](CatalogModel& model) {
        if (!inspector || layers_name_ngram_table(model.layers) ||
            !std::filesystem::is_regular_file(model.artifact)) {
            return;
        }
        const auto info = inspect_cached(model.artifact);
        if (!info || info->is_table || !info->requires_external_table || info->embeds_table ||
            info->table_digest.empty()) {
            return;
        }
        std::vector<std::filesystem::path> directories;
        directories.push_back(model.artifact.has_parent_path() ? model.artifact.parent_path()
                                                               : std::filesystem::path("."));
        std::error_code same_error;
        if (models_dir &&
            !(std::filesystem::equivalent(*models_dir, directories.front(), same_error) &&
              !same_error)) {
            directories.push_back(*models_dir);
        }
        auto attach = [&](const std::filesystem::path& candidate) {
            model.layers.insert(model.layers.begin(),
                                product::ArgumentLayer{.source    = "auto ngram-table",
                                                       .arguments = {"--ngram-table",
                                                                     candidate.string()}});
        };
        for (const std::filesystem::path& directory : directories) {
            for (const std::filesystem::path& candidate : artifacts_in(directory)) {
                std::error_code candidate_error;
                if (std::filesystem::equivalent(candidate, model.artifact, candidate_error) &&
                    !candidate_error) {
                    continue;
                }
                const auto other = inspect_cached(candidate);
                if (!other || !other->is_table || other->table_family != info->table_family ||
                    other->table_digest != info->table_digest || info->table_format.empty() ||
                    other->table_format.empty() || other->table_format != info->table_format) {
                    continue;
                }
                if (info->table_family == "qwen4_ngram" &&
                    (info->table_signature.empty() || other->table_signature.empty() ||
                     other->table_signature != info->table_signature)) {
                    continue;
                }
                attach(candidate);
                return;
            }
        }
        if (info->table_family != "qwen4_ngram" || info->table_signature.empty() ||
            info->table_format.empty()) {
            return;
        }
        std::vector<std::filesystem::path> compatible;
        for (const std::filesystem::path& directory : directories) {
            for (const std::filesystem::path& candidate : artifacts_in(directory)) {
                std::error_code candidate_error;
                if (std::filesystem::equivalent(candidate, model.artifact, candidate_error) &&
                    !candidate_error) {
                    continue;
                }
                bool duplicate = false;
                for (const std::filesystem::path& existing : compatible) {
                    std::error_code eq_error;
                    if (std::filesystem::equivalent(existing, candidate, eq_error) && !eq_error) {
                        duplicate = true;
                        break;
                    }
                }
                if (duplicate) { continue; }
                const auto other = inspect_cached(candidate);
                if (!other || !other->is_table || other->table_family != "qwen4_ngram" ||
                    other->table_digest.empty() || other->table_format.empty() ||
                    other->table_format == info->table_format || other->table_signature.empty() ||
                    other->table_signature != info->table_signature) {
                    continue;
                }
                compatible.push_back(candidate);
            }
        }
        if (compatible.size() == 1) { attach(compatible.front()); }
    };
    for (CatalogModel& model : models) {
        for (const std::string& name : [&] {
                 std::vector<std::string> names{model.id};
                 names.insert(names.end(), model.aliases.begin(), model.aliases.end());
                 return names;
             }()) {
            if (!seen.insert(name).second) {
                throw std::invalid_argument("model id or alias '" + name + "' is used twice");
            }
        }
        // Precedence, lowest first: the preset's global section, the model's own section, then the
        // router's configuration files and command line. The router's `--model-suspend auto` is a
        // default: it yields to the model's own explicit setting.
        const bool yield_suspend = suspend_setting(model.layers) == SuspendSetting::Explicit &&
                                   suspend_setting(shared) == SuspendSetting::Auto;
        std::vector<product::ArgumentLayer> layers{global};
        layers.insert(layers.end(), model.layers.begin(), model.layers.end());
        if (yield_suspend) {
            const auto rest = without_suspend_options(shared);
            layers.insert(layers.end(), rest.begin(), rest.end());
        } else {
            layers.insert(layers.end(), shared.begin(), shared.end());
        }
        model.layers = std::move(layers);
        bind_ngram_table(model);
        const std::optional<std::string> pcf =
            last_option_value(model.layers, "--prefix-cache-file");
        if (pcf && !pcf->empty()) {
            const std::filesystem::path normalized =
                std::filesystem::absolute(*pcf).lexically_normal();
            for (const auto& [prev_path, prev_id] : seen_prefix_cache_files) {
                std::error_code same_error;
                const bool same = prev_path == normalized ||
                                  (std::filesystem::equivalent(normalized, prev_path, same_error) &&
                                   !same_error);
                if (same) {
                    throw std::invalid_argument("--prefix-cache-file '" + normalized.string() +
                                                "' is used by both model '" + prev_id +
                                                "' and model '" + model.id + "'");
                }
            }
            seen_prefix_cache_files.emplace_back(normalized, model.id);
        }
        if (models_cache_dir && !layers_name_disk_kv_path(model.layers) &&
            !(pcf && !pcf->empty()) && !layers_disable_prefix_reuse(model.layers) &&
            !layers_name_hybrid_only_cache(model.layers)) {
            std::vector<std::string> cache_args{"--disk-kv-path", models_cache_dir->string(),
                                                "--disk-kv-restore"};
            if (models_cache_gib_per_model) {
                cache_args.emplace_back("--disk-kv-gib");
                cache_args.push_back(std::to_string(*models_cache_gib_per_model));
            }
            model.layers.insert(model.layers.begin(),
                                product::ArgumentLayer{.source    = "--models-cache-dir",
                                                       .arguments = std::move(cache_args)});
        }
    }
    if (models.empty()) {
        throw std::invalid_argument(
            "router mode found no models in --models-dir or --models-preset");
    }
    return models;
}

} // namespace ninfer::serve
