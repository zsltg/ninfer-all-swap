#include "serve/serve_metrics.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>

namespace ninfer::serve {
namespace {

void append(std::string& out, const char* name, const char* type, const char* help, double value) {
    char line[640];
    const double finite = std::isfinite(value) ? value : 0.0;
    std::snprintf(line, sizeof(line), "# HELP %s %s\n# TYPE %s %s\n%s %.17g\n", name, help, name,
                  type, name, finite);
    out += line;
}

double ratio(double numerator, double denominator) {
    return denominator > 0.0 ? numerator / denominator : 0.0;
}

// A labelled family: one HELP/TYPE header, then one sample per label set.
void append_family(std::string& out, const char* name, const char* type, const char* help) {
    out.append("# HELP ").append(name).append(" ").append(help).append("\n");
    out.append("# TYPE ").append(name).append(" ").append(type).append("\n");
}

void append_sample(std::string& out, const char* name, const std::string& labels,
                   std::uint64_t value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%llu", static_cast<unsigned long long>(value));
    out.append(name).append("{").append(labels).append("} ").append(text).append("\n");
}

void append_value(std::string& out, const char* name, const std::string& labels, double value) {
    char text[40];
    std::snprintf(text, sizeof(text), "%.17g", std::isfinite(value) ? value : 0.0);
    out.append(name).append("{").append(labels).append("} ").append(text).append("\n");
}

// Each GPU family's samples, one per device that NVML read the field of; a family no device has
// is left out.
void append_gpus(std::string& out, std::span<const ninfer::GpuReading> gpus) {
    const auto family = [&](const char* name, const char* help, auto field) {
        bool header = false;
        for (const ninfer::GpuReading& gpu : gpus) {
            const auto value = field(gpu);
            if (!value) { continue; }
            if (!header) {
                append_family(out, name, "gauge", help);
                header = true;
            }
            append_value(out, name, "device=\"" + std::to_string(gpu.device) + "\"",
                         static_cast<double>(*value));
        }
    };
    family("ninfer:gpu_utilization_percent",
           "Share of the last sample period in which a kernel ran on the GPU, 0-100 (NVML).",
           [](const ninfer::GpuReading& g) { return g.utilization_percent; });
    family("ninfer:gpu_memory_utilization_percent",
           "Share of the last sample period in which device memory was read or written, 0-100 (NVML).",
           [](const ninfer::GpuReading& g) { return g.memory_utilization_percent; });
    family("ninfer:gpu_memory_used_bytes", "Device memory in use by all processes.",
           [](const ninfer::GpuReading& g) { return g.memory_used_bytes; });
    family("ninfer:gpu_memory_total_bytes", "Device memory the driver reports.",
           [](const ninfer::GpuReading& g) { return g.memory_total_bytes; });
    family("ninfer:gpu_temperature_celsius", "GPU die temperature.",
           [](const ninfer::GpuReading& g) { return g.temperature_celsius; });
    family("ninfer:gpu_power_watts", "Board power draw.",
           [](const ninfer::GpuReading& g) { return g.power_watts; });
    family("ninfer:gpu_power_limit_watts", "Enforced board power limit.",
           [](const ninfer::GpuReading& g) { return g.power_limit_watts; });
    family("ninfer:gpu_sm_clock_mhz", "SM clock.",
           [](const ninfer::GpuReading& g) { return g.sm_clock_mhz; });
    family("ninfer:gpu_memory_clock_mhz", "Memory clock.",
           [](const ninfer::GpuReading& g) { return g.memory_clock_mhz; });
}

// The context cache's Engine counters. Selections count admissions by the source they started
// from: `root` is a miss (a prefill from token zero), every other source a reuse, so the hit rate
// is 1 - root / all. Pressure events are what planning did to inactive owners to make room.
// `paged`: whether the Engine keeps its device KV in pages; `kv_tokens`: the tokens it holds.
void append_context_cache(std::string& out, const ninfer::RuntimeStats& stats, bool paged,
                          double kv_tokens) {
    const char* selections = "ninfer:context_selections_total";
    append_family(out, selections, "counter",
                  "Admissions by the context-cache source they started from; root is a miss.");
    append_sample(out, selections, "source=\"root\"", stats.root_selections);
    append_sample(out, selections, "source=\"private_endpoint\"",
                  stats.private_endpoint_selections);
    append_sample(out, selections, "source=\"private_turn_closure\"",
                  stats.private_turn_closure_selections);
    append_sample(out, selections, "source=\"private_response_replay\"",
                  stats.private_response_replay_selections);
    append_sample(out, selections, "source=\"private_long_anchor\"",
                  stats.private_long_anchor_selections);
    append_sample(out, selections, "source=\"shared_stable_prefix\"",
                  stats.shared_stable_prefix_selections);

    const char* pressure = "ninfer:context_pressure_events_total";
    append_family(out, pressure, "counter",
                  "What pressure planning did to inactive context-cache owners.");
    append_sample(out, pressure, "event=\"private_owner_evicted\"",
                  stats.pressure_private_owners_evicted);
    append_sample(out, pressure, "event=\"private_owner_degraded\"",
                  stats.pressure_private_owners_degraded);
    append_sample(out, pressure, "event=\"shared_owner_evicted\"",
                  stats.pressure_shared_owners_evicted);
    append_sample(out, pressure, "event=\"shared_owner_degraded\"",
                  stats.pressure_shared_owners_degraded);
    append_sample(out, pressure, "event=\"checkpoint_dropped\"",
                  stats.pressure_checkpoints_dropped);

    const char* searches = "ninfer:context_pressure_searches_total";
    append_family(out, searches, "counter", "Pressure planning searches by how they ended.");
    append_sample(out, searches, "result=\"started\"", stats.pressure_searches);
    append_sample(out, searches, "result=\"budget_exhausted\"",
                  stats.pressure_search_budget_exhaustions);
    append_sample(out, searches, "result=\"maximal_fallback\"",
                  stats.pressure_maximal_fallback_selections);

    const char* transfers = "ninfer:context_transfer_bytes_total";
    append_family(out, transfers, "counter",
                  "Context-cache bytes moved between Device and Host, by object and direction.");
    const auto transfer = [&](const char* object, const char* direction, std::uint64_t bytes) {
        append_sample(out, transfers,
                      std::string("object=\"") + object + "\",direction=\"" + direction + "\"",
                      bytes);
    };
    transfer("state", "d2h", stats.state_d2h_bytes);
    transfer("state", "h2d", stats.state_h2d_bytes);
    transfer("main_kv", "d2h", stats.main_kv_d2h_bytes);
    transfer("main_kv", "h2d", stats.main_kv_h2d_bytes);
    transfer("backend_kv", "d2h", stats.backend_kv_d2h_bytes);
    transfer("backend_kv", "h2d", stats.backend_kv_h2d_bytes);
    append(out, "ninfer:context_transfer_seconds_total", "counter",
           "Time admissions waited for context-cache transfers.",
           stats.actual_context_transfer_seconds);
    append(out, "ninfer:context_historical_fork_hits_total", "counter",
           "Admissions that forked a historical checkpoint instead of the latest endpoint.",
           static_cast<double>(stats.historical_fork_hits));

    const char* occupancy = "ninfer:context_occupancy";
    append_family(out, occupancy, "gauge",
                  "Context-cache occupancy by pool: state slots, KV pages and KV tokens on the "
                  "Device, state slots and KV bytes on the Host. An Engine without KV pages has "
                  "only the KV tokens and the Host KV bytes.");
    if (paged) {
        append_sample(out, occupancy, "pool=\"device_state_slots\"",
                      stats.device_state_occupied_slots);
        append_sample(out, occupancy, "pool=\"host_state_slots\"",
                      stats.host_state_occupied_slots);
        append_sample(out, occupancy, "pool=\"device_main_kv_pages\"",
                      stats.device_main_kv_occupied_pages);
        append_sample(out, occupancy, "pool=\"device_backend_kv_pages\"",
                      stats.device_backend_kv_occupied_pages);
    }
    append_value(out, occupancy, "pool=\"device_kv_tokens\"", kv_tokens);
    append_sample(out, occupancy, "pool=\"host_kv_bytes\"",
                  static_cast<std::uint64_t>(stats.host_kv_occupied_bytes));
}

} // namespace

void ServeMetrics::record_done(const GenerationOutcome& outcome) {
    const GenerationMetrics& metrics = outcome.metrics;
    const std::lock_guard lock(mutex_);
    ++requests_total_;
    prefix_cache_hit_tokens_total_ += metrics.prefix_cache_hit_tokens;
    draft_tokens_total_ += metrics.speculative_draft_tokens;
    draft_accepted_tokens_total_ += metrics.speculative_accepted_tokens;
    bad_words_rewinds_total_ += outcome.bad_words.rewinds;
    bad_words_dropped_tokens_total_ += outcome.bad_words.dropped_tokens;
    bad_words_rewind_seconds_total_ += outcome.bad_words.rewind_seconds;
}

void ServeMetrics::record_failure() {
    const std::lock_guard lock(mutex_);
    ++requests_failed_total_;
}

void ServeMetrics::record_rejection() {
    const std::lock_guard lock(mutex_);
    ++requests_rejected_total_;
}

std::string ServeMetrics::render(const LoadCapacity& capacity, const LoadSample& sample,
                                 std::span<const ninfer::GpuReading> gpus,
                                 std::optional<RouterMetrics> router) const {
    const ninfer::RuntimeStats& stats = sample.stats;
    // An Engine without KV pages counts its device KV in tokens.
    const bool paged = capacity.kv_capacity_pages != 0;
    const double page_tokens =
        paged ? static_cast<double>(capacity.kv_capacity_tokens) / capacity.kv_capacity_pages
              : 0.0;
    const double kv_tokens = paged
                                 ? static_cast<double>(stats.device_main_kv_occupied_pages) *
                                       page_tokens
                                 : static_cast<double>(stats.device_kv_occupied_tokens);
    // Tokens and seconds both come from the Engine's per-unit counters, so they cover the same
    // work (in-flight, failed and cancelled requests included) and their ratio is a real rate.
    const auto prompt_tokens    = static_cast<double>(stats.computed_prefill_tokens);
    const auto predicted_tokens = static_cast<double>(stats.committed_decode_tokens);

    const std::lock_guard lock(mutex_);
    std::string out;
    out.reserve(4096);
    append(out, "llamacpp:prompt_tokens_total", "counter",
           "Prompt tokens evaluated by prefill; reused prefix tokens are excluded.", prompt_tokens);
    append(out, "llamacpp:prompt_seconds_total", "counter", "Prefill execution time in seconds.",
           stats.prefill_seconds_total);
    append(out, "llamacpp:tokens_predicted_total", "counter",
           "Tokens committed by decode rounds.", predicted_tokens);
    append(out, "llamacpp:tokens_predicted_seconds_total", "counter",
           "Decode execution time in seconds.", stats.decode_seconds_total);
    append(out, "llamacpp:n_decode_total", "counter", "Decode rounds executed.",
           static_cast<double>(stats.decode_rounds));
    append(out, "llamacpp:n_busy_slots_per_decode", "gauge",
           "Average number of requests per decode round.",
           ratio(static_cast<double>(stats.decode_row_rounds),
                 static_cast<double>(stats.decode_rounds)));
    append(out, "llamacpp:prompt_tokens_seconds", "gauge",
           "Average prefill throughput in tokens/s.",
           ratio(prompt_tokens, stats.prefill_seconds_total));
    append(out, "llamacpp:predicted_tokens_seconds", "gauge",
           "Average generation throughput in tokens/s.",
           ratio(predicted_tokens, stats.decode_seconds_total));
    append(out, "llamacpp:kv_cache_usage_ratio", "gauge",
           "Occupied share of the device KV cache; 1 means full.",
           paged ? ratio(static_cast<double>(stats.device_main_kv_occupied_pages),
                         static_cast<double>(capacity.kv_capacity_pages))
                 : ratio(kv_tokens, static_cast<double>(capacity.kv_capacity_tokens)));
    append(out, "llamacpp:kv_cache_tokens", "gauge", "Tokens held in the device KV cache.",
           kv_tokens);
    append(out, "llamacpp:requests_processing", "gauge", "Requests holding an execution lane.",
           static_cast<double>(stats.running_requests));
    append(out, "llamacpp:requests_deferred", "gauge", "Requests waiting for admission.",
           static_cast<double>(stats.waiting_requests));
    append(out, "ninfer:requests_total", "counter", "Requests completed with an outcome.",
           static_cast<double>(requests_total_));
    append(out, "ninfer:requests_failed_total", "counter",
           "Accepted requests that ended in an error.",
           static_cast<double>(requests_failed_total_));
    append(out, "ninfer:requests_rejected_total", "counter",
           "Generation requests rejected during preparation, one per request_rejected log event "
           "(overload, invalid or oversized prompt or media). Unparseable and oversized HTTP "
           "bodies are not counted; failures after acceptance, including a queue timeout after "
           "submission, count in ninfer:requests_failed_total.",
           static_cast<double>(requests_rejected_total_));
    append(out, "ninfer:requests_admitted", "gauge",
           "Requests holding server ingress capacity, in any phase.",
           static_cast<double>(sample.admitted_requests));
    append(out, "ninfer:prefix_cache_hit_tokens_total", "counter",
           "Prompt tokens of completed requests served from a cached prefix.",
           static_cast<double>(prefix_cache_hit_tokens_total_));
    append(out, "ninfer:reused_prompt_tokens_total", "counter",
           "Prompt tokens restored from the context cache instead of prefilled.",
           static_cast<double>(stats.reused_prompt_tokens));
    append(out, "ninfer:draft_tokens_total", "counter",
           "Speculative draft tokens proposed for completed requests.",
           static_cast<double>(draft_tokens_total_));
    append(out, "ninfer:draft_accepted_tokens_total", "counter",
           "Speculative draft tokens accepted for completed requests.",
           static_cast<double>(draft_accepted_tokens_total_));
    append(out, "ninfer:bad_words_rewinds_total", "counter",
           "Banned-word rewinds of completed requests.",
           static_cast<double>(bad_words_rewinds_total_));
    append(out, "ninfer:bad_words_dropped_tokens_total", "counter",
           "Generated tokens that banned-word rewinds of completed requests dropped.",
           static_cast<double>(bad_words_dropped_tokens_total_));
    append(out, "ninfer:bad_words_rewind_seconds_total", "counter",
           "Delay that banned-word rewinds added to completed requests, in seconds.",
           bad_words_rewind_seconds_total_);
    append(out, "ninfer:context_cache_exhausted_requests_total", "counter",
           "Requests failed because the context cache had no placement for them.",
           static_cast<double>(stats.context_cache_exhausted_requests));
    append(out, "ninfer:engine_recoveries_total", "counter",
           "Host-side worker failures the Engine survived instead of latching unavailable.",
           static_cast<double>(stats.engine_recoveries));
    append(out, "ninfer:uptime_seconds", "gauge", "Seconds since the Engine became ready.",
           sample.uptime_seconds);
    append(out, "ninfer:waiting_cancelled_requests_total", "counter",
           "Requests the client cancelled while they waited for admission.",
           static_cast<double>(stats.waiting_cancelled_requests));
    append(out, "ninfer:waiting_expired_requests_total", "counter",
           "Requests that reached the pending timeout before admission.",
           static_cast<double>(stats.waiting_expired_requests));
    append(out, "ninfer:waiting_abandoned_seconds_total", "counter",
           "Time cancelled and expired requests had waited before they left the queue.",
           stats.waiting_abandoned_seconds);
    append(out, "ninfer:cancelled_prefills_total", "counter",
           "Requests cancelled while their prompt prefilled.",
           static_cast<double>(stats.cancelled_prefills));
    append(out, "ninfer:cancelled_prefill_computed_tokens_total", "counter",
           "Prompt tokens those requests had computed when they were cancelled.",
           static_cast<double>(stats.cancelled_prefill_computed_tokens));
    append(out, "ninfer:cancelled_prefills_salvaged_total", "counter",
           "Cancelled prefills the context cache kept, so a retry resumes where they stopped.",
           static_cast<double>(stats.cancelled_prefills_salvaged));
    append(out, "ninfer:paced_prefill_steps_total", "counter",
           "Prefill steps cut short by --prefill-stall-budget-ms while another stream generated.",
           static_cast<double>(stats.paced_prefill_steps));
    append(out, "ninfer:paced_prefill_deferred_tokens_total", "counter",
           "Prompt tokens those steps left to later steps.",
           static_cast<double>(stats.paced_prefill_deferred_tokens));
    append(out, "ninfer:kv_lease_reclaimed_extensions_total", "counter",
           "Device KV leases extended after retained cache was released for them.",
           static_cast<double>(stats.kv_lease_reclaimed_extensions));
    append(out, "ninfer:kv_lease_cut_requests_total", "counter",
           "Requests whose Device KV lease could not grow, so the answer ended with "
           "finish_reason length before its max_tokens.",
           static_cast<double>(stats.kv_lease_cut_requests));
    append(out, "ninfer:kv_lease_parked_requests_total", "counter",
           "Requests parked because their Device KV lease could not grow: the sequence ended and "
           "the request queued again where it stood.",
           static_cast<double>(stats.kv_lease_parked_requests));
    append(out, "ninfer:parked_requests", "gauge",
           "Parked requests waiting in the queue to resume.",
           static_cast<double>(stats.parked_requests));
    append_context_cache(out, stats, paged, kv_tokens);
    append_gpus(out, gpus);
    if (router) {
        append(out, "ninfer:router_models_loaded", "gauge",
               "Catalog models currently loaded on GPU.",
               static_cast<double>(router->models_loaded));
        append(out, "ninfer:router_models_sleeping", "gauge",
               "Catalog models currently suspended in host memory.",
               static_cast<double>(router->models_sleeping));
        append(out, "ninfer:router_models_loading", "gauge",
               "Catalog models currently loading or waking.",
               static_cast<double>(router->models_loading));
        append(out, "ninfer:router_loads_total", "counter",
               "Cold model loads completed by the router.",
               static_cast<double>(router->loads_total));
        append(out, "ninfer:router_wakes_total", "counter",
               "Suspended model wakes completed by the router.",
               static_cast<double>(router->wakes_total));
        append(out, "ninfer:router_load_failures_total", "counter",
               "Model load or wake attempts that ended in an error.",
               static_cast<double>(router->load_failures_total));
        append(out, "ninfer:router_memory_shortages_total", "counter",
               "Model admissions refused for insufficient VRAM, host RAM, or pinned memory.",
               static_cast<double>(router->memory_shortages_total));
        append(out, "ninfer:router_room_timeouts_total", "counter",
               "Model admissions that timed out waiting for room.",
               static_cast<double>(router->room_timeouts_total));
        append(out, "ninfer:router_suspensions_total", "counter",
               "Model suspensions completed by the router.",
               static_cast<double>(router->suspensions_total));
        append(out, "ninfer:router_evictions_total", "counter",
               "Non-manual model unloads performed by the router.",
               static_cast<double>(router->evictions_total));
        append(out, "ninfer:router_oom_recoveries_total", "counter",
               "Out-of-memory load failures that evicted an idle model and retried.",
               static_cast<double>(router->oom_recoveries_total));
        append(out, "ninfer:router_cancelled_admissions_total", "counter",
               "Admission attempts abandoned by all callers before load or wake commitment.",
               static_cast<double>(router->cancelled_admissions_total));
        append(out, "ninfer:router_pending_loads", "gauge",
               "Models currently waiting for admission.",
               static_cast<double>(router->pending_loads));
        append(out, "ninfer:router_waiting_requests", "gauge",
               "Waiting callers, including callers sharing a load or wake attempt.",
               static_cast<double>(router->waiting_requests));
        if (!router->reserved_vram_bytes.empty()) {
            out += "# HELP ninfer:router_reserved_vram_bytes Outstanding VRAM reservations per GPU.\n";
            out += "# TYPE ninfer:router_reserved_vram_bytes gauge\n";
            for (const auto& [dev, bytes] : router->reserved_vram_bytes) {
                out += "ninfer:router_reserved_vram_bytes{device=\"" + std::to_string(dev) + "\"} " +
                       std::to_string(bytes) + "\n";
            }
        }
        append(out, "ninfer:router_reserved_ram_bytes", "gauge",
               "Total outstanding host RAM reservations, including pinned bytes.",
               static_cast<double>(router->reserved_ram_bytes));
        append(out, "ninfer:router_reserved_pinned_bytes", "gauge",
               "Pinned subset of outstanding host reservations.",
               static_cast<double>(router->reserved_pinned_bytes));

        const auto append_hist = [&](std::string_view name, std::string_view help,
                                     const RouterHistogramSnapshot& h,
                                     std::string_view extra_labels = {}) {
            if (h.bucket_bounds.empty()) { return; }
            out += "# HELP ";
            out += name;
            out += ' ';
            out += help;
            out += '\n';
            out += "# TYPE ";
            out += name;
            out += " histogram\n";
            for (std::size_t i = 0; i < h.bucket_bounds.size(); ++i) {
                out += name;
                out += "_bucket{";
                if (!extra_labels.empty()) {
                    out += extra_labels;
                    out += ',';
                }
                out += "le=\"";
                out += std::to_string(h.bucket_bounds[i]);
                out += "\"} ";
                out += std::to_string(h.bucket_counts[i]);
                out += '\n';
            }
            out += name;
            out += "_bucket{";
            if (!extra_labels.empty()) {
                out += extra_labels;
                out += ',';
            }
            out += "le=\"+Inf\"} ";
            out += std::to_string(h.count);
            out += '\n';
            out += name;
            out += "_sum";
            if (!extra_labels.empty()) {
                out += '{';
                out += extra_labels;
                out += '}';
            }
            out += ' ';
            out += std::to_string(h.sum);
            out += '\n';
            out += name;
            out += "_count";
            if (!extra_labels.empty()) {
                out += '{';
                out += extra_labels;
                out += '}';
            }
            out += ' ';
            out += std::to_string(h.count);
            out += '\n';
        };
        append_hist("ninfer:router_swap_duration_seconds",
                    "Time from the first eviction action until the requested model is ready.",
                    router->swap_duration_seconds);
        append_hist("ninfer:router_admission_wait_seconds",
                    "Admission queue time excluding transition time.",
                    router->admission_wait_seconds);

        const auto append_error_hist_map =
            [&](std::string_view name, std::string_view help,
                const std::map<EstimationErrorKey, RouterHistogramSnapshot>& m) {
                if (m.empty()) { return; }
                out += "# HELP ";
                out += name;
                out += ' ';
                out += help;
                out += '\n';
                out += "# TYPE ";
                out += name;
                out += " histogram\n";
                for (const auto& [key, h] : m) {
                    const std::string labels =
                        "resource=\"" + key.resource + "\",phase=\"" + key.phase + "\"";
                    for (std::size_t i = 0; i < h.bucket_bounds.size(); ++i) {
                        out += name;
                        out += "_bucket{";
                        out += labels;
                        out += ",le=\"";
                        out += std::to_string(h.bucket_bounds[i]);
                        out += "\"} ";
                        out += std::to_string(h.bucket_counts[i]);
                        out += '\n';
                    }
                    out += name;
                    out += "_bucket{";
                    out += labels;
                    out += ",le=\"+Inf\"} ";
                    out += std::to_string(h.count);
                    out += '\n';
                    out += name;
                    out += "_sum{";
                    out += labels;
                    out += "} ";
                    out += std::to_string(h.sum);
                    out += '\n';
                    out += name;
                    out += "_count{";
                    out += labels;
                    out += "} ";
                    out += std::to_string(h.count);
                    out += '\n';
                }
            };
        append_error_hist_map("ninfer:router_estimation_overestimate_bytes",
                              "Positive excess of the predicted peak over the observed peak.",
                              router->estimation_overestimate_bytes);
        append_error_hist_map("ninfer:router_estimation_underestimate_bytes",
                              "Positive excess of the observed peak over the predicted peak.",
                              router->estimation_underestimate_bytes);
    }
    return out;
}

} // namespace ninfer::serve
