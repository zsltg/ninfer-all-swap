#include "serve/model_registry.h"

#include "core/pinned_memory.h"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ninfer::serve {
namespace {

using Clock = std::chrono::steady_clock;

// Events kept for GET /models/sse subscribers that fall behind.
constexpr std::size_t kKeptEvents = 256;
constexpr std::uint64_t kMiB      = std::uint64_t{1} << 20;

[[nodiscard]] std::uint64_t
adjusted_guaranteed_host_peak(std::uint64_t guaranteed,
                              std::optional<std::uint64_t> guaranteed_host_kv,
                              const ninfer::CurrentBackingSnapshot& backing) noexcept {
    if (guaranteed_host_kv && backing.host_kv_capacity_bytes &&
        *backing.host_kv_capacity_bytes < *guaranteed_host_kv) {
        const std::uint64_t dropped = *guaranteed_host_kv - *backing.host_kv_capacity_bytes;
        return guaranteed > dropped ? guaranteed - dropped : 0ULL;
    }
    return guaranteed;
}

std::chrono::milliseconds effective_client_poll(std::chrono::milliseconds configured) noexcept {
    return configured.count() > 0 ? configured : std::chrono::milliseconds(50);
}

RouterHistogramSnapshot make_duration_histogram() {
    RouterHistogramSnapshot h;
    h.bucket_bounds = {0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0};
    h.bucket_counts.assign(h.bucket_bounds.size(), 0);
    return h;
}

RouterHistogramSnapshot make_error_bytes_histogram() {
    RouterHistogramSnapshot h;
    // Include 0 as the first bucket boundary so exact matches and opposite-sign zeros
    // stay separate from small positive estimation errors.
    h.bucket_bounds = {
        0.0,
        static_cast<double>(16ULL * kMiB),
        static_cast<double>(64ULL * kMiB),
        static_cast<double>(256ULL * kMiB),
        static_cast<double>(512ULL * kMiB),
        static_cast<double>(1024ULL * kMiB),
        static_cast<double>(2048ULL * kMiB),
        static_cast<double>(4096ULL * kMiB),
    };
    h.bucket_counts.assign(h.bucket_bounds.size(), 0);
    return h;
}

void observe_histogram(RouterHistogramSnapshot& h, double value) noexcept {
    if (value < 0.0) { value = 0.0; }
    for (std::size_t i = 0; i < h.bucket_bounds.size(); ++i) {
        if (value <= h.bucket_bounds[i]) { ++h.bucket_counts[i]; }
    }
    ++h.count;
    h.sum += value;
}

void record_estimation_error(std::map<EstimationErrorKey, RouterHistogramSnapshot>& over_map,
                             std::map<EstimationErrorKey, RouterHistogramSnapshot>& under_map,
                             const std::string& resource, const std::string& phase,
                             std::uint64_t predicted, std::uint64_t observed) {
    const EstimationErrorKey key{.resource = resource, .phase = phase};
    auto& over  = over_map.try_emplace(key, make_error_bytes_histogram()).first->second;
    auto& under = under_map.try_emplace(key, make_error_bytes_histogram()).first->second;
    if (predicted > observed) {
        observe_histogram(over, static_cast<double>(predicted - observed));
        observe_histogram(under, 0.0);
    } else if (observed > predicted) {
        observe_histogram(over, 0.0);
        observe_histogram(under, static_cast<double>(observed - predicted));
    } else {
        observe_histogram(over, 0.0);
        observe_histogram(under, 0.0);
    }
}

bool poll_cancelled_unlocked(std::unique_lock<std::mutex>& lock, const CancelCheck& is_cancelled) {
    if (!is_cancelled) { return false; }
    lock.unlock();
    bool cancelled = false;
    try {
        cancelled = is_cancelled();
    } catch (...) { cancelled = true; }
    lock.lock();
    return cancelled;
}

std::uint64_t sat_add(std::uint64_t a, std::uint64_t b) noexcept {
    const std::uint64_t max = std::numeric_limits<std::uint64_t>::max();
    return b > max - a ? max : a + b;
}

template <class Options>
std::uint64_t explicit_model_ram_headroom(const Options& options) noexcept {
    return options.context_cache.host_cache_reserve_explicit
               ? static_cast<std::uint64_t>(options.context_cache.host_cache_reserve_bytes)
               : 0ULL;
}

std::string format_mib(std::uint64_t bytes) {
    const std::uint64_t mib = (bytes + kMiB - 1) / kMiB;
    return std::to_string(mib) + " MiB";
}

std::string format_refusal(const std::string& model_id,
                           const ninfer::runtime::MemoryAdmissionResult& result,
                           const std::vector<std::string>& held_blockers) {
    std::ostringstream out;
    out << "cannot admit model '" << model_id << "': ";
    switch (result.failure) {
    case ninfer::runtime::MemoryAdmissionFailure::Vram:
        out << "insufficient VRAM on device " << result.device.value_or(0) << " (requires "
            << format_mib(result.required_bytes) << ", " << format_mib(result.available_bytes)
            << " available)";
        break;
    case ninfer::runtime::MemoryAdmissionFailure::VramUnavailable:
        out << "free VRAM on device " << result.device.value_or(0) << " cannot be determined"
            << " (requires " << format_mib(result.required_bytes) << ")";
        break;
    case ninfer::runtime::MemoryAdmissionFailure::Ram:
        out << "insufficient host RAM (requires " << format_mib(result.required_bytes) << ", "
            << format_mib(result.available_bytes) << " available)";
        break;
    case ninfer::runtime::MemoryAdmissionFailure::RamUnavailable:
        out << "available host RAM cannot be determined (requires "
            << format_mib(result.required_bytes) << ")";
        break;
    case ninfer::runtime::MemoryAdmissionFailure::PinnedMemory:
        out << "insufficient pinnable host memory (requires " << format_mib(result.required_bytes)
            << ", " << format_mib(result.available_bytes) << " available)";
        break;
    case ninfer::runtime::MemoryAdmissionFailure::InvalidFootprint:
        out << "invalid host memory footprint";
        break;
    case ninfer::runtime::MemoryAdmissionFailure::None:
        out << "memory budget check failed";
        break;
    }
    if (!held_blockers.empty()) {
        out << "; manually held sleeping model";
        if (held_blockers.size() > 1) { out << "s"; }
        out << ": ";
        for (std::size_t i = 0; i < held_blockers.size(); ++i) {
            if (i != 0) { out << ", "; }
            out << held_blockers[i];
        }
    }
    return out.str();
}

std::uint64_t sum_device_bytes(const std::vector<ninfer::DeviceMemoryCeiling>& devices) noexcept {
    std::uint64_t total = 0;
    for (const auto& d : devices) { total = sat_add(total, d.budget_bytes); }
    return total;
}

std::uint64_t sum_device_peaks(const std::vector<ninfer::DeviceMemoryEstimate>& devices) noexcept {
    std::uint64_t total = 0;
    for (const auto& d : devices) { total = sat_add(total, d.peak_bytes); }
    return total;
}

std::uint64_t device_bytes_for(const std::vector<ninfer::DeviceMemoryCeiling>& devices,
                               int ordinal) noexcept {
    for (const auto& d : devices) {
        if (d.device == ordinal) { return d.budget_bytes; }
    }
    return 0;
}

} // namespace

const char* model_state_name(ModelState state) noexcept {
    switch (state) {
    case ModelState::Unloaded:
        return "unloaded";
    case ModelState::Loading:
        return "loading";
    case ModelState::Loaded:
        return "loaded";
    case ModelState::Sleeping:
        return "sleeping";
    case ModelState::Unloading:
        return "unloading";
    }
    return "unloaded";
}

const char* model_release_outcome_name(ModelReleaseOutcome outcome) noexcept {
    switch (outcome) {
    case ModelReleaseOutcome::Unloaded:
        return "unloaded";
    case ModelReleaseOutcome::Unloading:
        return "unloading";
    case ModelReleaseOutcome::Sleeping:
        return "sleeping";
    case ModelReleaseOutcome::Held:
        return "held";
    case ModelReleaseOutcome::Busy:
        return "busy";
    case ModelReleaseOutcome::Loading:
        return "loading";
    case ModelReleaseOutcome::NotLoaded:
        return "not_loaded";
    case ModelReleaseOutcome::Failed:
        return "failed";
    }
    return "not_loaded";
}

const char* startup_phase_name(ninfer::StartupPhase phase) noexcept {
    switch (phase) {
    case ninfer::StartupPhase::EngineStartup:
        return "engine_startup";
    case ninfer::StartupPhase::CudaInitialize:
        return "cuda_initialize";
    case ninfer::StartupPhase::ArtifactInspect:
        return "artifact_inspect";
    case ninfer::StartupPhase::TargetPlan:
        return "target_plan";
    case ninfer::StartupPhase::WeightsMaterialize:
        return "weights_materialize";
    case ninfer::StartupPhase::WeightsStagingPin:
        return "weights_staging_pin";
    case ninfer::StartupPhase::TargetFinalize:
        return "target_finalize";
    case ninfer::StartupPhase::FrontendInitialize:
        return "frontend_initialize";
    case ninfer::StartupPhase::ProgramInitialize:
        return "program_initialize";
    case ninfer::StartupPhase::HostStatePin:
        return "host_state_pin";
    case ninfer::StartupPhase::HostKvPin:
        return "host_kv_pin";
    case ninfer::StartupPhase::CudaGraphPrepare:
        return "cuda_graph_prepare";
    case ninfer::StartupPhase::PrefixCacheLoad:
        return "prefix_cache_load";
    case ninfer::StartupPhase::EngineFinalize:
        return "engine_finalize";
    }
    return "engine_startup";
}

ModelRegistry::ModelRegistry(std::vector<ModelDefinition> models, RegistryPolicy policy,
                             ModelServiceFactory factory, bool router,
                             MemoryControllerHooks memory_hooks)
    : policy_(policy), factory_(std::move(factory)), router_(router),
      memory_hooks_(std::move(memory_hooks)) {
    if (models.empty()) { throw std::invalid_argument("a server needs at least one model"); }
    const std::string model = models.front().id;
    for (ModelDefinition& definition : models) {
        if (!router && models_.size() != 0 && definition.copy_of != model) {
            throw std::invalid_argument("single-model mode serves one model and its copies");
        }
        models_.push_back(Slot{.definition = std::move(definition),
                               .progress   = std::make_shared<Slot::ProgressState>()});
    }
    // `--model-suspend auto` becomes a plain on or off by what each model can do on this host.
    for (Slot& slot : models_) {
        ServeOptions& options = slot.definition.options;
        if (options.suspend_mode != ModelSuspendMode::Auto) { continue; }
        bool can_suspend = false;
        if (memory_hooks_.can_suspend) {
            try {
                can_suspend = memory_hooks_.can_suspend(slot.definition);
            } catch (const std::exception&) { can_suspend = false; }
        }
        options.suspend.enabled = can_suspend;
        options.suspend_mode    = can_suspend ? ModelSuspendMode::Enabled : ModelSuspendMode::Disabled;
    }
    for (std::size_t index = 0; index < models_.size(); ++index) {
        const std::string& copied = models_[index].definition.copy_of;
        if (copied.empty()) { continue; }
        const auto first = std::find_if(models_.begin(), models_.end(), [&](const Slot& slot) {
            return slot.definition.id == copied && slot.definition.copy_of.empty();
        });
        if (first == models_.end()) {
            throw std::invalid_argument("no model '" + copied + "' to be a copy of");
        }
        if (first->copies.empty()) {
            first->copies.push_back(static_cast<std::size_t>(first - models_.begin()));
        }
        first->copies.push_back(index);
    }
    swap_duration_hist_  = make_duration_histogram();
    admission_wait_hist_ = make_duration_histogram();
    // A router also watches for models whose Engine failed, which it unloads.
    if (router_ || policy_.sleep_idle.count() > 0 || policy_.unload_idle.count() > 0) {
        idle_thread_ = std::thread([this] { idle_loop(); });
    }
    if (memory_routing_active() && policy_.background_estimate) {
        estimate_thread_ = std::thread([this] { background_estimate_loop(); });
    }
}

ModelRegistry::~ModelRegistry() {
    stop();
    if (estimate_thread_.joinable()) { estimate_thread_.join(); }
    if (idle_thread_.joinable()) { idle_thread_.join(); }
    std::unique_lock lock(mutex_);
    for (Slot& slot : models_) {
        std::unique_ptr<ModelService> service = std::move(slot.service);
        lock.unlock();
        service.reset();
        lock.lock();
    }
}

void ModelRegistry::stop() noexcept {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        {
            std::lock_guard p_lock(progress_channel_.mutex);
            progress_channel_.stopping = true;
        }
    }
    changed_.notify_all();
    progress_channel_.cv.notify_all();
}

bool ModelRegistry::memory_routing_active() const noexcept {
    return router_ && policy_.memory_aware && static_cast<bool>(memory_hooks_.probe) &&
           static_cast<bool>(memory_hooks_.estimator);
}

bool ModelRegistry::concurrent_loading_enabled() const noexcept {
    return memory_routing_active() &&
           (policy_.load_concurrency_auto || policy_.load_concurrency > 1);
}

std::optional<ninfer::EngineMemoryBudget> ModelRegistry::cold_estimate_budget() const {
    if (policy_.models_max == 1) { return std::nullopt; }
    ninfer::EngineMemoryBudget budget;
    budget.multi_model_sizing = true;
    return budget;
}

void ModelRegistry::release_active_load_locked(std::size_t index) {
    std::erase_if(active_loads_,
                  [&](const ActiveLoadReservation& reservation) { return reservation.index == index; });
}

std::vector<int> ModelRegistry::all_tracked_devices_locked() const {
    std::set<int> ordinals;
    for (const Slot& slot : models_) {
        if (slot.state != ModelState::Loaded && slot.state != ModelState::Sleeping) { continue; }
        for (const auto& peak : slot.guaranteed_device_peaks) { ordinals.insert(peak.device); }
    }
    for (const AdmissionEntry& entry : admissions_) {
        for (const auto& d : entry.device_demands) { ordinals.insert(d.device); }
    }
    for (const ActiveLoadReservation& res : active_loads_) {
        for (const auto& [dev, _] : res.peak_device_bytes) { ordinals.insert(dev); }
    }
    if (ordinals.empty()) { ordinals.insert(0); }
    return std::vector<int>(ordinals.begin(), ordinals.end());
}

ModelMemoryReport ModelRegistry::build_memory_report_locked(const Slot& slot) const {
    ModelMemoryReport rep;
    if (slot.last_estimate) {
        rep.populated = true;
        const auto& est = *slot.last_estimate;
        for (const auto& d : est.devices) {
            const std::uint64_t steady = d.steady_bytes > 0 ? d.steady_bytes : d.peak_bytes;
            rep.minimum.devices[d.device]             = steady;
            rep.preferred.devices[d.device]           = steady;
            rep.load_peak.devices[d.device]           = d.peak_bytes;
            rep.suspended_predicted.devices[d.device] = d.suspend_retained_bytes;
        }
        const std::uint64_t min_ram =
            est.host.steady_ram_bytes > est.host.elastic_ram_bytes
                ? est.host.steady_ram_bytes - est.host.elastic_ram_bytes
                : 0ULL;
        const std::uint64_t min_pin =
            est.host.steady_pinned_bytes > est.host.elastic_pinned_bytes
                ? est.host.steady_pinned_bytes - est.host.elastic_pinned_bytes
                : 0ULL;
        rep.minimum.ram_bytes                = min_ram;
        rep.minimum.pinned_bytes             = min_pin;
        rep.preferred.ram_bytes              = est.host.steady_ram_bytes;
        rep.preferred.pinned_bytes           = est.host.steady_pinned_bytes;
        rep.load_peak.ram_bytes              = est.host.peak_ram_bytes;
        rep.load_peak.pinned_bytes           = est.host.peak_pinned_bytes;
        rep.suspended_predicted.ram_bytes    = est.host.suspend_retained_ram_bytes;
        rep.suspended_predicted.pinned_bytes = est.host.suspend_retained_pinned_bytes;
    }
    std::optional<ninfer::CurrentBackingSnapshot> sampled_slot_backing;
    if (slot.service) { sampled_slot_backing = slot.service->current_backing(); }
    if (!slot.guaranteed_device_peaks.empty() || slot.guaranteed_ram_peak > 0 ||
        slot.guaranteed_pinned_peak > 0) {
        rep.populated = true;
        for (const auto& g : slot.guaranteed_device_peaks) {
            rep.guaranteed.devices[g.device] = g.budget_bytes;
        }
        if (sampled_slot_backing) {
            rep.guaranteed.ram_bytes = adjusted_guaranteed_host_peak(
                slot.guaranteed_ram_peak, slot.guaranteed_host_kv_bytes, *sampled_slot_backing);
            rep.guaranteed.pinned_bytes = adjusted_guaranteed_host_peak(
                slot.guaranteed_pinned_peak, slot.guaranteed_host_kv_bytes, *sampled_slot_backing);
        } else {
            rep.guaranteed.ram_bytes    = slot.guaranteed_ram_peak;
            rep.guaranteed.pinned_bytes = slot.guaranteed_pinned_peak;
        }
    }
    if (sampled_slot_backing) {
        rep.populated = true;
        const auto& backing = *sampled_slot_backing;
        for (const auto& d : backing.devices) { rep.effective.devices[d.device] = d.budget_bytes; }
        rep.effective.ram_bytes    = backing.ram_bytes;
        rep.effective.pinned_bytes = backing.pinned_bytes;
        if (slot.state == ModelState::Sleeping) {
            rep.suspended_observed = rep.effective;
            const auto wt          = slot.service->wake_transition();
            for (const auto& d : wt.additional_peak_devices) {
                rep.wake_peak.devices[d.device] = d.budget_bytes;
            }
            rep.wake_peak.ram_bytes    = wt.additional_peak_ram_bytes;
            rep.wake_peak.pinned_bytes = wt.additional_peak_pinned_bytes;
        }
    }
    if (!slot.last_blocked_resource.empty()) {
        rep.populated             = true;
        rep.blocked_resource      = slot.last_blocked_resource;
        rep.blocked_missing_bytes = slot.last_blocked_missing_bytes;
    }
    return rep;
}

void ModelRegistry::refresh_slot_backing_locked(std::size_t index) {
    Slot& slot         = models_[index];
    slot.memory_report = build_memory_report_locked(slot);
}

void ModelRegistry::publish_memory_locked(std::size_t index, std::string error) {
    Slot& slot         = models_[index];
    slot.memory_report = build_memory_report_locked(slot);
    events_.push_back(ModelEvent{.model  = slot.definition.id,
                                 .event  = "model_memory",
                                 .state  = slot.state,
                                 .failed = !error.empty(),
                                 .error  = std::move(error),
                                 .memory = slot.memory_report});
    while (events_.size() > kKeptEvents) {
        events_.pop_front();
        ++first_event_;
    }
    {
        std::lock_guard p_lock(progress_channel_.mutex);
        ++progress_channel_.state_generation;
    }
    changed_.notify_all();
    progress_channel_.cv.notify_all();
}

void ModelRegistry::emit_router_log(std::string_view event, std::string_view model,
                                    std::string_view detail) const noexcept {
    if (!memory_hooks_.on_event) { return; }
    try {
        memory_hooks_.on_event(event, model, detail);
    } catch (...) {}
}

std::optional<std::size_t> ModelRegistry::find_locked(std::string_view model) const {
    if (model.empty()) {
        if (!router_ || models_.size() == 1) { return 0; }
        // The most recently used loaded model serves a request that names none.
        std::optional<std::size_t> best;
        for (std::size_t index = 0; index < models_.size(); ++index) {
            const Slot& slot = models_[index];
            if (slot.state != ModelState::Loaded && slot.state != ModelState::Sleeping) {
                continue;
            }
            if (!best || slot.last_used > models_[*best].last_used) { best = index; }
        }
        return best;
    }
    for (std::size_t index = 0; index < models_.size(); ++index) {
        const ModelDefinition& definition = models_[index].definition;
        if (definition.id == model ||
            std::find(definition.aliases.begin(), definition.aliases.end(), model) !=
                definition.aliases.end()) {
            return index;
        }
    }
    return std::nullopt;
}

std::size_t ModelRegistry::require_locked(std::string_view model) const {
    const auto index = find_locked(model);
    if (!index) {
        if (model.empty()) {
            throw ModelUnknown("the request names no model and none is loaded; set \"model\"");
        }
        throw ModelUnknown("model '" + std::string(model) + "' not found");
    }
    return *index;
}

std::size_t ModelRegistry::copy_locked(std::size_t index,
                                       const std::vector<PrefixMark>& marks) const {
    const std::vector<std::size_t>& slots = models_[index].copies;
    if (slots.empty()) { return index; }
    std::vector<CopyLoad> loads;
    loads.reserve(slots.size());
    for (const std::size_t slot_index : slots) {
        const Slot& slot  = models_[slot_index];
        const bool loaded = slot.state == ModelState::Loaded && !slot.service->failed();
        loads.push_back({.available   = loaded,
                         .running     = slot.requests,
                         .capacity    = std::max(1U, slot.definition.options.max_concurrency),
                         .known_bytes = slot.homes.known_bytes(marks)});
    }
    const std::size_t chosen = choose_copy(loads, marks.empty() ? 0 : marks.back().bytes);
    if (chosen < slots.size()) { return slots[chosen]; }
    // None is loaded: one that is asleep or on its way, the first otherwise.
    for (const std::size_t slot_index : slots) {
        const Slot& slot = models_[slot_index];
        if (slot.state == ModelState::Loading ||
            (slot.state == ModelState::Sleeping && !slot.held)) {
            return slot_index;
        }
    }
    return index;
}

void ModelRegistry::forget_conversations(const Lease& lease) {
    const std::lock_guard lock(mutex_);
    models_[lease.index_].homes.clear();
}

bool ModelRegistry::has_copies(std::string_view model) const {
    std::lock_guard lock(mutex_);
    const auto index = find_locked(model);
    return index && !models_[*index].copies.empty();
}

std::optional<std::string> ModelRegistry::resolve(std::string_view model) const {
    std::lock_guard lock(mutex_);
    const auto index = find_locked(model);
    if (!index) { return std::nullopt; }
    return models_[*index].definition.id;
}

std::size_t ModelRegistry::loaded_count_locked() const {
    return static_cast<std::size_t>(
        std::count_if(models_.begin(), models_.end(), [](const Slot& s) {
            return s.state == ModelState::Loaded || s.state == ModelState::Loading;
        }));
}

void ModelRegistry::publish_locked(std::size_t index) {
    const Slot& slot = models_[index];
    events_.push_back(ModelEvent{.model  = slot.definition.id,
                                 .state  = slot.state,
                                 .failed = slot.failed,
                                 .error  = slot.last_error});
    while (events_.size() > kKeptEvents) {
        events_.pop_front();
        ++first_event_;
    }
    {
        std::lock_guard p_lock(progress_channel_.mutex);
        ++progress_channel_.state_generation;
    }
    changed_.notify_all();
    progress_channel_.cv.notify_all();
}

bool ModelRegistry::begin_unload_locked(std::unique_lock<std::mutex>& lock, std::size_t index) {
    Slot& slot                = models_[index];
    const ModelState previous = slot.state;
    // Close the slot to new observers before waiting for existing readers to release it.
    slot.state = ModelState::Unloading;
    publish_locked(index);
    changed_.wait(lock, [&] { return slot.leases == 0 || stopping_; });
    if (!stopping_) { return true; }
    slot.state = previous;
    publish_locked(index);
    return false;
}

bool ModelRegistry::put_to_sleep_locked(std::unique_lock<std::mutex>& lock, std::size_t index,
                                        bool hold, std::string reason) {
    const auto started = Clock::now();
    if (!begin_unload_locked(lock, index)) { return false; }
    Slot& slot                  = models_[index];
    ModelService* const service = slot.service.get();
    lock.unlock();
    std::exception_ptr failure;
    try {
        service->suspend();
    } catch (...) { failure = std::current_exception(); }
    lock.lock();
    if (failure) {
        // No release took place. Restore the slot before reporting the failure.
        slot.state = ModelState::Loaded;
        publish_locked(index);
        std::rethrow_exception(failure);
    }
    slot.state              = ModelState::Sleeping;
    slot.held               = hold;
    slot.draining           = false;
    slot.last_evict_seconds = std::chrono::duration<double>(Clock::now() - started).count();
    const std::string why   = reason.empty() ? "unspecified" : reason;
    if (!reason.empty()) { slot.last_eviction_reason = std::move(reason); }
    ++suspensions_total_;
    refresh_slot_backing_locked(index);
    publish_locked(index);
    emit_router_log("suspend", slot.definition.id,
                    "reason=" + why + " seconds=" + std::to_string(slot.last_evict_seconds));
    return true;
}

bool ModelRegistry::unload_locked(std::unique_lock<std::mutex>& lock, std::size_t index,
                                  std::string reason, bool hold_after) {
    const auto started      = Clock::now();
    const bool was_sleeping = models_[index].state == ModelState::Sleeping;
    if (!begin_unload_locked(lock, index)) { return false; }
    Slot& slot                            = models_[index];
    std::unique_ptr<ModelService> service = std::move(slot.service);
    lock.unlock();
    if (was_sleeping && service != nullptr) { service->prepare_sleeping_eviction(); }
    // Destroying the service stops its Engine and frees the model's device and host memory.
    service.reset();
    lock.lock();
    slot.homes.clear();
    slot.state              = ModelState::Unloaded;
    slot.draining           = false;
    slot.held               = hold_after;
    slot.pending_unload     = false;
    slot.pending_hold       = false;
    slot.guaranteed_device_peaks.clear();
    slot.guaranteed_ram_peak    = 0;
    slot.guaranteed_pinned_peak = 0;
    slot.guaranteed_host_kv_bytes.reset();
    refresh_slot_backing_locked(index);
    slot.last_evict_seconds     = std::chrono::duration<double>(Clock::now() - started).count();
    const std::string why       = reason.empty() ? "unspecified" : reason;
    if (!reason.empty()) { slot.last_eviction_reason = std::move(reason); }
    if (why != "manual") { ++evictions_total_; }
    publish_locked(index);
    emit_router_log("evict", slot.definition.id,
                    "reason=" + why + (was_sleeping ? " from=sleeping" : " from=loaded") +
                        " seconds=" + std::to_string(slot.last_evict_seconds));
    return true;
}

bool ModelRegistry::host_allows_sleep_locked(std::size_t index) const {
    if (!memory_routing_active()) { return true; }
    const Slot& slot = models_[index];
    if (!slot.service) { return false; }
    const auto sleep_t = slot.service->sleep_transition();
    if (sleep_t.additional_peak_ram_bytes == 0 && sleep_t.additional_peak_pinned_bytes == 0) {
        return true;
    }
    // Sample resident host backing before probing live free RAM, and apply the same pending
    // commitments and maximum model headroom as admission.
    std::uint64_t pending_ram    = 0;
    std::uint64_t pending_pinned = 0;
    std::uint64_t max_ram_headroom =
        explicit_model_ram_headroom(slot.definition.options);
    for (const Slot& other : models_) {
        if (!other.service ||
            (other.state != ModelState::Loaded && other.state != ModelState::Sleeping)) {
            continue;
        }
        const auto backing = other.service->current_backing();
        pending_ram        = sat_add(
            pending_ram, ninfer::runtime::unbacked_commitment_bytes(
                             adjusted_guaranteed_host_peak(other.guaranteed_ram_peak,
                                                           other.guaranteed_host_kv_bytes, backing),
                             backing.ram_bytes));
        pending_pinned = sat_add(
            pending_pinned, ninfer::runtime::unbacked_commitment_bytes(
                                adjusted_guaranteed_host_peak(other.guaranteed_pinned_peak,
                                                              other.guaranteed_host_kv_bytes,
                                                              backing),
                                backing.pinned_bytes));
        max_ram_headroom =
            std::max<std::uint64_t>(max_ram_headroom, explicit_model_ram_headroom(other.definition.options));
    }
    const SystemMemorySample sample = memory_hooks_.probe(all_tracked_devices_locked());
    const std::uint64_t ram_hr      = ninfer::runtime::effective_headroom_bytes(
        policy_.ram_reserve_bytes, ninfer::runtime::kDefaultRouterHostHeadroomBytes,
        max_ram_headroom);
    const ninfer::runtime::HostAdmissionBudget host_budget{
        .live_free_ram_bytes = sample.host_ram_free_bytes,
        .pending_unbacked    = {.ram_bytes    = pending_ram,
                                .pinned_bytes = std::min(pending_pinned, pending_ram)},
        .headroom_bytes      = ram_hr,
        .pin_limit_bytes     = sample.host_pinned_free_bytes,
        .allow_unknown_ram   = false,
    };
    return ninfer::runtime::assess_host_admission(
               host_budget, {.ram_bytes    = sleep_t.additional_peak_ram_bytes,
                             .pinned_bytes = sleep_t.additional_peak_pinned_bytes})
        .admitted();
}

void ModelRegistry::clear_slot_progress(std::size_t index) noexcept {
    if (!models_[index].progress) { return; }
    std::lock_guard p_lock(models_[index].progress->mutex);
    models_[index].progress->current = {};
    models_[index].progress->last_phase.reset();
    models_[index].progress->last_sse_emit = {};
}

ninfer::StartupObserver ModelRegistry::make_progress_observer(
    std::size_t index, std::shared_ptr<std::atomic<bool>> active) {
    const std::string model_id                      = models_[index].definition.id;
    const std::shared_ptr<Slot::ProgressState> prog = models_[index].progress;
    return ninfer::StartupObserver{
        .callback = [this, model_id, prog, active = std::move(active)](
                        const ninfer::StartupEvent& event) {
            if (!active->load(std::memory_order_acquire)) { return; }
            const Clock::time_point now = Clock::now();
            bool emit_sse               = false;
            ModelLoadingProgress snapshot;
            {
                std::lock_guard s_lock(prog->mutex);
                if (!active->load(std::memory_order_acquire)) { return; }
                const bool phase_changed =
                    !prog->last_phase.has_value() || *prog->last_phase != event.phase;
                prog->current.phase = startup_phase_name(event.phase);
                if (event.progress_unit == ninfer::StartupProgressUnit::Bytes) {
                    prog->current.has_counter = true;
                    prog->current.current     = event.current;
                    prog->current.total       = event.total;
                    prog->current.unit        = "bytes";
                } else if (event.status == ninfer::StartupStatus::Begin) {
                    prog->current.has_counter = false;
                    prog->current.current     = 0;
                    prog->current.total       = 0;
                    prog->current.unit.clear();
                }
                if (event.status == ninfer::StartupStatus::Begin || phase_changed) {
                    emit_sse            = true;
                    prog->last_phase    = event.phase;
                    prog->last_sse_emit = now;
                } else if (event.status == ninfer::StartupStatus::Progress &&
                           now - prog->last_sse_emit >= std::chrono::milliseconds(250)) {
                    emit_sse            = true;
                    prog->last_sse_emit = now;
                }
                snapshot = prog->current;
            }
            if (!emit_sse) { return; }
            {
                std::lock_guard c_lock(progress_channel_.mutex);
                if (progress_channel_.stopping) { return; }
                progress_channel_.events.push_back(ModelEvent{.model    = model_id,
                                                              .event    = "model_progress",
                                                              .state    = ModelState::Loading,
                                                              .progress = std::move(snapshot)});
                while (progress_channel_.events.size() > kKeptEvents) {
                    progress_channel_.events.pop_front();
                    ++progress_channel_.first_seq;
                }
            }
            progress_channel_.cv.notify_all();
        }};
}

void ModelRegistry::abort_waiters_for_slot_locked(std::size_t index, bool sleep_mode, bool hold,
                                                  bool clear_all_drains) {
    if (drain_reservation_ && (clear_all_drains || drain_reservation_->owner == index)) {
        for (const std::size_t victim : drain_reservation_->victims) {
            if (models_[victim].draining) {
                models_[victim].draining = false;
                publish_locked(victim);
            }
        }
        drain_reservation_.reset();
    }
    if (clear_all_drains) {
        for (std::size_t i = 0; i < models_.size(); ++i) {
            if (models_[i].draining) {
                models_[i].draining = false;
                publish_locked(i);
            }
        }
    }
    Slot& slot = models_[index];
    if (!slot.load_attempt) { return; }
    slot.load_attempt->abort_for_release = true;
    slot.load_attempt->failure_kind      = LoadFailureKind::NotLoaded;
    slot.load_attempt->failure =
        "model '" + slot.definition.id + "' release was requested";
    if (slot.state == ModelState::Loading) {
        slot.pending_unload = true;
        if (sleep_mode && hold) { slot.pending_hold = true; }
    } else {
        if (router_) {
            std::erase_if(admissions_,
                          [&](const AdmissionEntry& e) { return e.index == index; });
        }
        release_active_load_locked(index);
        if (eviction_owner_ != index) { slot.load_attempt.reset(); }
    }
    changed_.notify_all();
}

ModelReleaseResult ModelRegistry::release_slot_nonblocking_locked(std::unique_lock<std::mutex>& lock,
                                                                  std::size_t index, bool sleep_mode,
                                                                  bool hold) {
    Slot& slot              = models_[index];
    const std::string model = slot.definition.id;
    if (slot.state == ModelState::Loading) {
        abort_waiters_for_slot_locked(index, sleep_mode, hold, false);
        slot.pending_unload = true;
        if (sleep_mode && hold) { slot.pending_hold = true; }
        return {.model = model, .outcome = ModelReleaseOutcome::Loading};
    }
    if (slot.load_attempt) { abort_waiters_for_slot_locked(index, sleep_mode, hold, false); }
    if (slot.state == ModelState::Unloading) {
        return {.model = model, .outcome = ModelReleaseOutcome::Unloading};
    }
    if (slot.state == ModelState::Unloaded) {
        if (sleep_mode) {
            if (hold && !slot.held) {
                slot.held = true;
                publish_locked(index);
            }
            if (slot.held) { return {.model = model, .outcome = ModelReleaseOutcome::Held}; }
        }
        return {.model = model, .outcome = ModelReleaseOutcome::NotLoaded};
    }
    if (slot.state == ModelState::Sleeping) {
        if (sleep_mode) {
            if (hold && !slot.held) {
                slot.held = true;
                publish_locked(index);
            }
            return {.model   = model,
                    .outcome = slot.held ? ModelReleaseOutcome::Held : ModelReleaseOutcome::Sleeping};
        }
        if (slot.requests != 0 || slot.leases != 0) {
            return {.model = model, .outcome = ModelReleaseOutcome::Busy};
        }
        try {
            if (!unload_locked(lock, index, "manual", false)) {
                return {.model   = model,
                        .outcome = ModelReleaseOutcome::Failed,
                        .error   = "the server is stopping"};
            }
            return {.model = model, .outcome = ModelReleaseOutcome::Unloaded};
        } catch (const std::exception& error) {
            return {.model = model, .outcome = ModelReleaseOutcome::Failed, .error = error.what()};
        }
    }
    // ModelState::Loaded
    if (slot.requests != 0 || slot.leases != 0) {
        return {.model = model, .outcome = ModelReleaseOutcome::Busy};
    }
    if (sleep_mode) {
        const bool try_suspend = slot.service->suspendable() && host_allows_sleep_locked(index);
        if (try_suspend) {
            try {
                if (!put_to_sleep_locked(lock, index, hold, "manual")) {
                    return {.model   = model,
                            .outcome = ModelReleaseOutcome::Failed,
                            .error   = "the server is stopping"};
                }
                return {.model   = model,
                        .outcome = hold ? ModelReleaseOutcome::Held : ModelReleaseOutcome::Sleeping};
            } catch (const ModelBusy&) {
                return {.model = model, .outcome = ModelReleaseOutcome::Busy};
            } catch (const ninfer::RequestError& error) {
                if (error.kind() == ninfer::RequestErrorKind::Overloaded) {
                    return {.model = model, .outcome = ModelReleaseOutcome::Busy};
                }
            } catch (const std::exception&) {
                // Fall back to unloading below so VRAM is freed.
            }
        }
        Slot& after = models_[index];
        if (after.state == ModelState::Loading) {
            return {.model = model, .outcome = ModelReleaseOutcome::Loading};
        }
        if (after.state == ModelState::Unloading) {
            return {.model = model, .outcome = ModelReleaseOutcome::Unloading};
        }
        if (after.state == ModelState::Unloaded) {
            return {.model   = model,
                    .outcome = after.held ? ModelReleaseOutcome::Held
                                          : ModelReleaseOutcome::Unloaded};
        }
        if (after.requests != 0 || after.leases != 0) {
            return {.model = model, .outcome = ModelReleaseOutcome::Busy};
        }
        try {
            if (!unload_locked(lock, index, "manual", hold)) {
                return {.model   = model,
                        .outcome = ModelReleaseOutcome::Failed,
                        .error   = "the server is stopping"};
            }
            return {.model   = model,
                    .outcome = hold ? ModelReleaseOutcome::Held : ModelReleaseOutcome::Unloaded};
        } catch (const std::exception& error) {
            return {.model = model, .outcome = ModelReleaseOutcome::Failed, .error = error.what()};
        }
    }
    try {
        if (!unload_locked(lock, index, "manual", false)) {
            return {.model   = model,
                    .outcome = ModelReleaseOutcome::Failed,
                    .error   = "the server is stopping"};
        }
        return {.model = model, .outcome = ModelReleaseOutcome::Unloaded};
    } catch (const std::exception& error) {
        return {.model = model, .outcome = ModelReleaseOutcome::Failed, .error = error.what()};
    }
}

BulkReleaseReport ModelRegistry::release_all(bool sleep_mode, bool hold) {
    std::unique_lock lock(mutex_);
    struct BulkGuard {
        ModelRegistry& reg;
        explicit BulkGuard(ModelRegistry& r) noexcept : reg(r) { ++reg.bulk_release_active_; }
        ~BulkGuard() noexcept {
            if (reg.bulk_release_active_ > 0) { --reg.bulk_release_active_; }
            reg.changed_.notify_all();
        }
    } bulk_guard(*this);

    if (stopping_) {
        BulkReleaseReport report;
        for (const Slot& slot : models_) {
            if (!slot.definition.copy_of.empty()) { continue; }
            report.results.push_back({.model   = slot.definition.id,
                                      .outcome = ModelReleaseOutcome::Failed,
                                      .error   = "the server is stopping"});
        }
        report.complete   = false;
        report.any_failed = !report.results.empty();
        return report;
    }

    for (std::size_t i = 0; i < models_.size(); ++i) {
        abort_waiters_for_slot_locked(i, sleep_mode, hold, i == 0);
    }

    BulkReleaseReport report;
    for (std::size_t i = 0; i < models_.size(); ++i) {
        if (!models_[i].definition.copy_of.empty()) { continue; }
        ModelReleaseResult result = release_slot_nonblocking_locked(lock, i, sleep_mode, hold);
        if (result.outcome == ModelReleaseOutcome::Failed) { report.any_failed = true; }
        if (result.outcome == ModelReleaseOutcome::Busy ||
            result.outcome == ModelReleaseOutcome::Loading ||
            result.outcome == ModelReleaseOutcome::Unloading) {
            report.any_pending = true;
        }
        report.results.push_back(std::move(result));
    }
    report.complete = !report.any_failed && !report.any_pending;
    return report;
}

std::optional<ninfer::EngineMemoryBudget> ModelRegistry::make_room_locked(
    std::unique_lock<std::mutex>& lock, std::size_t keep,
    const std::shared_ptr<LoadAttempt>& attempt, Clock::time_point deadline,
    const CancelCheck& is_cancelled, std::optional<Clock::time_point>* first_evict_at) {
    Clock::time_point switch_at = Clock::now() + policy_.switch_after;
    const auto check_aborted = [&] {
        if (stopping_) { throw ModelLoadFailed("the server is stopping"); }
        if (bulk_release_active_ > 0 || (attempt && attempt->abort_for_release) ||
            models_[keep].pending_unload) {
            const std::string msg =
                attempt && !attempt->failure.empty()
                    ? attempt->failure
                    : "model '" + models_[keep].definition.id + "' release was requested";
            throw ModelNotLoaded(msg);
        }
    };
    const auto wait_for_room = [&](Clock::time_point wake) {
        const Clock::time_point step_wake =
            is_cancelled ? std::min(wake, Clock::now() + effective_client_poll(policy_.client_poll))
                         : wake;
        const auto status = changed_.wait_until(lock, step_wake);
        check_aborted();
        if (is_cancelled && poll_cancelled_unlocked(lock, is_cancelled)) {
            throw ModelAdmissionCancelled("admission cancelled for model '" +
                                          models_[keep].definition.id + "'");
        }
        return status;
    };
    struct DrainGuard {
        ModelRegistry& registry;
        std::size_t owner;
        std::vector<std::size_t> victims;
        ~DrainGuard() {
            for (const std::size_t idx : victims) {
                if (registry.models_[idx].draining) {
                    registry.models_[idx].draining = false;
                    registry.publish_locked(idx);
                }
            }
            if (registry.drain_reservation_ && registry.drain_reservation_->owner == owner) {
                registry.drain_reservation_.reset();
                registry.changed_.notify_all();
            }
        }
    } drained{*this, keep, {}};

    const bool mem_mode = memory_routing_active();

    // Helper: extract demands for any queued admission entry.
    const auto find_admission = [&](std::size_t idx) -> const AdmissionEntry* {
        for (const AdmissionEntry& e : admissions_) {
            if (e.index == idx) { return &e; }
        }
        return nullptr;
    };

    struct ConsistentMemorySnapshot {
        SystemMemorySample system;
        std::map<std::size_t, ninfer::CurrentBackingSnapshot> backings;
        std::set<std::size_t> unstable_slots;
    };

    // Sample resident and waking Engine backing consistently with live free memory.
    // Retries up to 3 times if any Engine reports an in-flight allocation/release or
    // epoch change across the probe. On continued churn, zeroes that Engine's backing
    // (charging its full guaranteed peak) and marks it unstable so admission treats
    // the resulting uncertainty as temporary.
    const auto sample_consistent = [&](const std::vector<int>& devices) -> ConsistentMemorySnapshot {
        constexpr int kMaxSampleAttempts = 3;
        ConsistentMemorySnapshot snap;
        std::vector<std::size_t> tracked;
        tracked.reserve(models_.size());
        for (std::size_t i = 0; i < models_.size(); ++i) {
            const Slot& slot = models_[i];
            if (!slot.service) { continue; }
            const bool resident =
                slot.state == ModelState::Loaded || slot.state == ModelState::Sleeping;
            const bool waking_active = std::any_of(
                active_loads_.begin(), active_loads_.end(),
                [i](const ActiveLoadReservation& r) { return r.index == i && r.waking; });
            if (resident || waking_active) { tracked.push_back(i); }
        }

        for (int attempt = 0; attempt < kMaxSampleAttempts; ++attempt) {
            snap.backings.clear();
            snap.unstable_slots.clear();
            std::map<std::size_t, ninfer::BackingEpoch> before_epochs;
            for (const std::size_t idx : tracked) {
                before_epochs[idx] = models_[idx].service->backing_epoch();
                snap.backings[idx] = models_[idx].service->current_backing();
            }
            snap.system = memory_hooks_.probe(devices);
            for (const std::size_t idx : tracked) {
                const ninfer::BackingEpoch before = before_epochs[idx];
                const ninfer::BackingEpoch after  = models_[idx].service->backing_epoch();
                if (before.in_flight != 0 || after.in_flight != 0 || after.epoch != before.epoch) {
                    snap.unstable_slots.insert(idx);
                }
            }
            if (snap.unstable_slots.empty()) { return snap; }
        }
        // Continued churn after 3 attempts: charge full guarantee (backing = 0) for unstable slots.
        for (const std::size_t idx : snap.unstable_slots) { snap.backings[idx] = {}; }
        return snap;
    };

    // Build live per-device and host budgets (subtracting global headroom once, unbacked
    // commitments of resident models, and another waiter's drain reservation if active).
    // When `cached_sample` is non-null, reuses one consistent snapshot across all waiters in the pass.
    const auto sample_budgets = [&](std::size_t candidate_index,
                                    const AdmissionEntry& entry,
                                    std::vector<ninfer::runtime::DeviceAdmissionBudget>& dev_out,
                                    ninfer::runtime::HostAdmissionBudget& host_out,
                                    std::optional<ConsistentMemorySnapshot>& cached_sample) {
        const std::vector<int> devices = all_tracked_devices_locked();
        if (!cached_sample) { cached_sample = sample_consistent(devices); }
        const ConsistentMemorySnapshot& snap = *cached_sample;
        const SystemMemorySample& sample     = snap.system;

        std::map<int, std::uint64_t> pending_dev;
        std::map<int, std::uint64_t> max_dev_headroom;
        std::uint64_t pending_ram      = 0;
        std::uint64_t pending_pinned   = 0;
        std::uint64_t max_ram_headroom = entry.model_ram_headroom;

        for (const auto& d : entry.device_demands) {
            max_dev_headroom[d.device] =
                std::max(max_dev_headroom[d.device], entry.model_vram_headroom);
        }

        const auto sampled_backing = [&](std::size_t idx) -> ninfer::CurrentBackingSnapshot {
            if (const auto it = snap.backings.find(idx); it != snap.backings.end()) {
                return it->second;
            }
            return {};
        };

        for (std::size_t i = 0; i < models_.size(); ++i) {
            const Slot& slot = models_[i];
            if (!slot.service ||
                (slot.state != ModelState::Loaded && slot.state != ModelState::Sleeping)) {
                continue;
            }
            const auto backing = sampled_backing(i);
            for (const auto& peak : slot.guaranteed_device_peaks) {
                const std::uint64_t backed = device_bytes_for(backing.devices, peak.device);
                if (slot.state == ModelState::Loaded) {
                    pending_dev[peak.device] =
                        sat_add(pending_dev[peak.device],
                                ninfer::runtime::unbacked_commitment_bytes(peak.budget_bytes,
                                                                           backed));
                }
                const std::uint64_t model_hr =
                    slot.definition.options.kv_capacity.mode == ninfer::KvCapacityMode::Automatic
                        ? slot.definition.options.kv_capacity.automatic_headroom_bytes
                        : 0ULL;
                max_dev_headroom[peak.device] =
                    std::max(max_dev_headroom[peak.device], model_hr);
            }
            pending_ram = sat_add(
                pending_ram, ninfer::runtime::unbacked_commitment_bytes(
                                 adjusted_guaranteed_host_peak(slot.guaranteed_ram_peak,
                                                               slot.guaranteed_host_kv_bytes,
                                                               backing),
                                 backing.ram_bytes));
            pending_pinned = sat_add(
                pending_pinned, ninfer::runtime::unbacked_commitment_bytes(
                                    adjusted_guaranteed_host_peak(slot.guaranteed_pinned_peak,
                                                                  slot.guaranteed_host_kv_bytes,
                                                                  backing),
                                    backing.pinned_bytes));
            max_ram_headroom = std::max<std::uint64_t>(
                max_ram_headroom, explicit_model_ram_headroom(slot.definition.options));
        }

        // Deduct outstanding in-flight load/wake reservations. For waking models with an existing
        // service, deduct only the part of the target peak not yet reflected in live backing.
        for (const ActiveLoadReservation& res : active_loads_) {
            if (res.index == candidate_index) { continue; }
            const Slot& active_slot = models_[res.index];
            if (res.waking && active_slot.service != nullptr) {
                const auto backing = sampled_backing(res.index);
                for (const auto& [dev, peak] : res.peak_device_bytes) {
                    const std::uint64_t backed = device_bytes_for(backing.devices, dev);
                    pending_dev[dev] = sat_add(
                        pending_dev[dev],
                        ninfer::runtime::unbacked_commitment_bytes(peak, backed));
                    max_dev_headroom[dev] =
                        std::max(max_dev_headroom[dev], res.model_vram_headroom);
                }
                pending_ram = sat_add(
                    pending_ram,
                    ninfer::runtime::unbacked_commitment_bytes(res.peak_ram_bytes,
                                                               backing.ram_bytes));
                pending_pinned = sat_add(
                    pending_pinned,
                    ninfer::runtime::unbacked_commitment_bytes(res.peak_pinned_bytes,
                                                               backing.pinned_bytes));
            } else {
                for (const auto& [dev, peak] : res.peak_device_bytes) {
                    pending_dev[dev]      = sat_add(pending_dev[dev], peak);
                    max_dev_headroom[dev] =
                        std::max(max_dev_headroom[dev], res.model_vram_headroom);
                }
                pending_ram    = sat_add(pending_ram, res.peak_ram_bytes);
                pending_pinned = sat_add(pending_pinned, res.peak_pinned_bytes);
            }
            max_ram_headroom = std::max(max_ram_headroom, res.model_ram_headroom);
        }

        // Subtract an active blocked waiter's reservation when evaluating a DIFFERENT waiter.
        if (drain_reservation_ && drain_reservation_->owner != candidate_index) {
            for (const auto& [dev, bytes] : drain_reservation_->reserved_device_bytes) {
                pending_dev[dev] = sat_add(pending_dev[dev], bytes);
            }
            pending_ram = sat_add(pending_ram, drain_reservation_->reserved_ram_bytes);
            pending_pinned = sat_add(pending_pinned, drain_reservation_->reserved_pinned_bytes);
        }

        dev_out.clear();
        dev_out.reserve(devices.size());
        for (const int dev : devices) {
            std::optional<std::uint64_t> free_bytes;
            if (const auto found = sample.device_free_bytes.find(dev);
                found != sample.device_free_bytes.end()) {
                free_bytes = found->second;
            }
            const std::uint64_t hr = ninfer::runtime::effective_headroom_bytes(
                policy_.vram_reserve_bytes, ninfer::runtime::kDefaultRouterDeviceHeadroomBytes,
                max_dev_headroom[dev]);
            dev_out.push_back({.device                 = dev,
                               .live_free_bytes        = free_bytes,
                               .pending_unbacked_bytes = pending_dev[dev],
                               .headroom_bytes         = hr});
        }

        const std::uint64_t ram_hr = ninfer::runtime::effective_headroom_bytes(
            policy_.ram_reserve_bytes, ninfer::runtime::kDefaultRouterHostHeadroomBytes,
            max_ram_headroom);
        host_out = {.live_free_ram_bytes = sample.host_ram_free_bytes,
                    .pending_unbacked    = {.ram_bytes    = pending_ram,
                                            .pinned_bytes = std::min(pending_pinned, pending_ram)},
                    .headroom_bytes      = ram_hr,
                    .pin_limit_bytes     = sample.host_pinned_free_bytes,
                    .allow_unknown_ram   = false};
    };

    const auto count_allows = [&]() -> bool {
        return policy_.models_max == 0 || loaded_count_locked() < policy_.models_max;
    };

    const auto build_reservation = [&](const AdmissionEntry& entry) -> ActiveLoadReservation {
        ActiveLoadReservation res;
        res.index               = entry.index;
        res.waking              = entry.waking;
        res.model_vram_headroom = entry.model_vram_headroom;
        res.model_ram_headroom  = entry.model_ram_headroom;
        const Slot& slot        = models_[entry.index];
        if (entry.waking && slot.service != nullptr) {
            const auto base = slot.service->current_backing();
            for (const auto& d : entry.device_demands) {
                res.peak_device_bytes[d.device] =
                    sat_add(device_bytes_for(base.devices, d.device), d.additional_peak_bytes);
            }
            res.peak_ram_bytes = std::max(
                adjusted_guaranteed_host_peak(slot.guaranteed_ram_peak,
                                              slot.guaranteed_host_kv_bytes, base),
                sat_add(base.ram_bytes, entry.host_demand.ram_bytes));
            res.peak_pinned_bytes = std::max(
                adjusted_guaranteed_host_peak(slot.guaranteed_pinned_peak,
                                              slot.guaranteed_host_kv_bytes, base),
                sat_add(base.pinned_bytes, entry.host_demand.pinned_bytes));
        } else {
            for (const auto& d : entry.device_demands) {
                res.peak_device_bytes[d.device] = d.additional_peak_bytes;
            }
            res.peak_ram_bytes    = entry.host_demand.ram_bytes;
            res.peak_pinned_bytes = entry.host_demand.pinned_bytes;
        }
        return res;
    };

    const auto concurrency_allows = [&](const AdmissionEntry& entry) -> bool {
        if (eviction_owner_.has_value()) { return false; }
        if (std::any_of(models_.begin(), models_.end(), [](const Slot& slot) {
                return slot.state == ModelState::Unloading;
            })) {
            return false;
        }
        if (active_loads_.empty()) { return true; }
        if (!concurrent_loading_enabled()) { return false; }
        if (!policy_.load_concurrency_auto) {
            return active_loads_.size() < policy_.load_concurrency;
        }
        // In auto mode, overlap loads only across disjoint target GPUs so shared-GPU loads stay
        // sequential until measured safe for that device.
        for (const ActiveLoadReservation& active : active_loads_) {
            for (const auto& d : entry.device_demands) {
                if (d.additional_peak_bytes == 0) { continue; }
                if (const auto it = active.peak_device_bytes.find(d.device);
                    it != active.peak_device_bytes.end() && it->second > 0) {
                    return false;
                }
            }
        }
        return true;
    };

    // Check if an entry currently fits (count + memory).
    const auto entry_fits_now =
        [&](const AdmissionEntry& entry,
            std::vector<ninfer::runtime::DeviceAdmissionBudget>& dev_budgets,
            ninfer::runtime::HostAdmissionBudget& host_budget,
            ninfer::runtime::MemoryAdmissionResult& out_res,
            std::optional<ConsistentMemorySnapshot>& cached_sample) -> bool {
        sample_budgets(entry.index, entry, dev_budgets, host_budget, cached_sample);
        out_res = ninfer::runtime::assess_memory_admission(dev_budgets, host_budget,
                                                           entry.device_demands, entry.host_demand);
        return count_allows() && out_res.admitted();
    };

    for (;;) {
        check_aborted();
        if (is_cancelled && poll_cancelled_unlocked(lock, is_cancelled)) {
            throw ModelAdmissionCancelled("admission cancelled for model '" +
                                          models_[keep].definition.id + "'");
        }

        const bool any_unloading =
            eviction_owner_.has_value() ||
            std::any_of(models_.begin(), models_.end(),
                        [](const Slot& slot) { return slot.state == ModelState::Unloading; });
        const bool any_loading =
            !active_loads_.empty() ||
            std::any_of(models_.begin(), models_.end(),
                        [](const Slot& slot) { return slot.state == ModelState::Loading; });
        const bool any_transition = any_unloading || any_loading;

        if (!mem_mode) {
            // Count-only legacy mode: strict FIFO queue + single-transition serialization.
            if (router_ && (admissions_.front().index != keep || any_transition)) {
                if (wait_for_room(deadline) == std::cv_status::timeout &&
                    Clock::now() >= deadline) {
                    throw ModelRoomTimeout("timed out waiting for room to load model '" +
                                           models_[keep].definition.id + "'");
                }
                continue;
            }
            if (count_allows()) {
                if (router_) { active_loads_.push_back(ActiveLoadReservation{.index = keep}); }
                return std::nullopt;
            }
            std::optional<std::size_t> victim;
            for (std::size_t index = 0; index < models_.size(); ++index) {
                const Slot& slot = models_[index];
                if (index == keep || slot.state != ModelState::Loaded || slot.requests != 0) {
                    continue;
                }
                if (!victim || slot.last_used < models_[*victim].last_used) { victim = index; }
            }
            if (victim) {
                const auto start = Clock::now();
                if (first_evict_at && !first_evict_at->has_value()) { *first_evict_at = start; }
                eviction_owner_  = keep;
                bool ok          = true;
                if (models_[*victim].service->suspendable()) {
                    bool fallback_to_unload = false;
                    try {
                        ok = put_to_sleep_locked(lock, *victim, false, "count_limit");
                    } catch (const ModelBusy&) {
                        eviction_owner_.reset();
                        changed_.notify_all();
                        const auto retry =
                            std::min(deadline, Clock::now() + std::chrono::milliseconds(50));
                        changed_.wait_until(lock, retry);
                        check_aborted();
                        if (Clock::now() >= deadline) {
                            throw ModelRoomTimeout(
                                "timed out waiting for room to load model '" +
                                models_[keep].definition.id + "'");
                        }
                        continue;
                    } catch (const ninfer::RequestError& error) {
                        eviction_owner_.reset();
                        changed_.notify_all();
                        if (error.kind() == ninfer::RequestErrorKind::Overloaded) {
                            const auto retry =
                                std::min(deadline, Clock::now() + std::chrono::milliseconds(50));
                            changed_.wait_until(lock, retry);
                            check_aborted();
                            if (Clock::now() >= deadline) {
                                throw ModelRoomTimeout(
                                    "timed out waiting for room to load model '" +
                                    models_[keep].definition.id + "'");
                            }
                            continue;
                        }
                        fallback_to_unload = true;
                        eviction_owner_    = keep;
                    } catch (...) { fallback_to_unload = true; }
                    if (fallback_to_unload && models_[*victim].state == ModelState::Loaded &&
                        models_[*victim].requests == 0) {
                        ok = unload_locked(lock, *victim, "count_limit");
                    }
                } else {
                    ok = unload_locked(lock, *victim, "count_limit");
                }
                eviction_owner_.reset();
                changed_.notify_all();
                if (!ok) { throw ModelLoadFailed("the server is stopping"); }
                check_aborted();
                const auto elapsed = Clock::now() - start;
                deadline += elapsed;
                switch_at += elapsed;
                continue;
            }
            const Clock::time_point now = Clock::now();
            Clock::time_point wake      = deadline;
            if (policy_.switch_after.count() > 0 && drained.victims.empty()) {
                if (now >= switch_at) {
                    std::optional<std::size_t> busy;
                    Clock::time_point held_until = deadline;
                    for (std::size_t index = 0; index < models_.size(); ++index) {
                        const Slot& slot = models_[index];
                        if (index == keep || slot.state != ModelState::Loaded) { continue; }
                        const Clock::time_point free_at = slot.loaded_at + policy_.hold_min;
                        if (free_at > now) {
                            held_until = std::min(held_until, free_at);
                            continue;
                        }
                        if (!busy || slot.last_used < models_[*busy].last_used) { busy = index; }
                    }
                    if (busy) {
                        models_[*busy].draining = true;
                        drained.victims.push_back(*busy);
                        publish_locked(*busy);
                        continue;
                    }
                    wake = held_until;
                } else {
                    wake = std::min(deadline, switch_at);
                }
            }
            if (wait_for_room(wake) == std::cv_status::timeout &&
                Clock::now() >= deadline) {
                throw ModelRoomTimeout("timed out waiting for room to load model '" +
                                       models_[keep].definition.id + "'");
            }
            continue;
        }

        // ---- Memory-aware admission path ----
        if (any_unloading || (any_loading && !concurrent_loading_enabled())) {
            if (wait_for_room(deadline) == std::cv_status::timeout &&
                Clock::now() >= deadline) {
                throw ModelRoomTimeout("timed out waiting for room to load model '" +
                                       models_[keep].definition.id + "'");
            }
            continue;
        }

        AdmissionEntry* const self = [&]() -> AdmissionEntry* {
            for (AdmissionEntry& e : admissions_) {
                if (e.index == keep) { return &e; }
            }
            return nullptr;
        }();
        if (self == nullptr) { throw ModelLoadFailed("admission entry disappeared"); }

        // Evaluate self against live budgets (including outstanding active_loads_ reservations).
        // Reuse one consistent snapshot across self and all earlier waiters in this pass.
        std::optional<ConsistentMemorySnapshot> pass_sample;
        std::vector<ninfer::runtime::DeviceAdmissionBudget> self_dev_budgets;
        ninfer::runtime::HostAdmissionBudget self_host_budget;
        ninfer::runtime::MemoryAdmissionResult self_result;
        const bool self_can_overlap = concurrency_allows(*self);
        bool self_fits =
            (self_can_overlap || active_loads_.empty()) &&
            entry_fits_now(*self, self_dev_budgets, self_host_budget, self_result, pass_sample);

        // Immediately refuse if a required memory probe is unavailable.
        if (self_result.failure == ninfer::runtime::MemoryAdmissionFailure::VramUnavailable ||
            self_result.failure == ninfer::runtime::MemoryAdmissionFailure::RamUnavailable ||
            self_result.failure == ninfer::runtime::MemoryAdmissionFailure::InvalidFootprint) {
            throw ModelInsufficientMemory(
                format_refusal(models_[keep].definition.id, self_result, {}));
        }

        // Before evicting any resident model, evaluate lossless placement fallbacks (for example
        // Qwen4 host snapshots, shared streamed KV, or shared sparse KV) against the currently
        // available budget.
        if (!self_fits && !self->waking &&
            self_result.failure == ninfer::runtime::MemoryAdmissionFailure::Vram &&
            (self_can_overlap || active_loads_.empty()) &&
            (!pass_sample || pass_sample->unstable_slots.empty())) {
            const auto candidate_budget = ninfer::runtime::build_engine_memory_budget(
                self_dev_budgets, self_host_budget, policy_.models_max != 1);
            auto alt_est = memory_hooks_.estimator(models_[keep].definition, candidate_budget);
            peak_observations_.apply(alt_est);
            if (alt_est.fits && (alt_est.host_snapshots || alt_est.shared_streamed_kv ||
                                 alt_est.shared_sparse_kv)) {
                std::vector<ninfer::runtime::DeviceMemoryDemand> alt_devs;
                alt_devs.reserve(alt_est.devices.size());
                for (const auto& d : alt_est.devices) {
                    alt_devs.push_back({.device = d.device, .additional_peak_bytes = d.peak_bytes});
                }
                const ninfer::runtime::HostMemoryFootprint alt_host{
                    .ram_bytes    = alt_est.host.peak_ram_bytes,
                    .pinned_bytes = alt_est.host.peak_pinned_bytes,
                };
                const ninfer::runtime::HostMemoryFootprint alt_min_host{
                    .ram_bytes = alt_est.host.peak_ram_bytes > alt_est.host.elastic_ram_bytes
                                     ? alt_est.host.peak_ram_bytes - alt_est.host.elastic_ram_bytes
                                     : 0ULL,
                    .pinned_bytes =
                        alt_est.host.peak_pinned_bytes > alt_est.host.elastic_pinned_bytes
                            ? alt_est.host.peak_pinned_bytes - alt_est.host.elastic_pinned_bytes
                            : 0ULL,
                };
                const auto alt_res = ninfer::runtime::assess_memory_admission(
                    self_dev_budgets, self_host_budget, alt_devs, alt_host);
                if (alt_res.admitted()) {
                    self->device_demands            = std::move(alt_devs);
                    self->host_demand               = alt_host;
                    self->min_host_demand           = alt_min_host;
                    self->prefer_host_snapshots     = alt_est.host_snapshots;
                    self->prefer_shared_streamed_kv = alt_est.shared_streamed_kv;
                    self->prefer_shared_sparse_kv   = alt_est.shared_sparse_kv;
                    self_result                     = alt_res;
                    self_fits                       = count_allows();
                }
            }
        }

        // If any resident Engine's backing churned across all 3 sample attempts and prevented a
        // fit, treat that uncertainty as temporary: resample briefly before declaring a permanent
        // shortage or evicting a model solely because of the conservative charge.
        if (!self_fits && pass_sample && !pass_sample->unstable_slots.empty()) {
            const auto retry_at = std::min(deadline, Clock::now() + std::chrono::milliseconds(10));
            if (changed_.wait_until(lock, retry_at) == std::cv_status::timeout &&
                Clock::now() >= deadline) {
                check_aborted();
                throw ModelRoomTimeout("timed out waiting for stable memory sample to load model '" +
                                       models_[keep].definition.id + "'");
            }
            check_aborted();
            continue;
        }

        // Impossible-fit check BEFORE evicting any model: only evaluate when no other loads are in
        // flight, so an in-flight load's partial live allocation is never mistaken for permanent
        // unavailability.
        if (!self_fits && active_loads_.empty()) {
            std::vector<ninfer::runtime::DeviceAdmissionBudget> max_dev = self_dev_budgets;
            ninfer::runtime::HostAdmissionBudget max_host               = self_host_budget;
            // Remove another waiter's drain reservation for the theoretical capacity ceiling.
            if (drain_reservation_ && drain_reservation_->owner != keep) {
                for (auto& d : max_dev) {
                    if (const auto it = drain_reservation_->reserved_device_bytes.find(d.device);
                        it != drain_reservation_->reserved_device_bytes.end()) {
                        d.pending_unbacked_bytes =
                            d.pending_unbacked_bytes > it->second
                                ? d.pending_unbacked_bytes - it->second
                                : 0ULL;
                    }
                }
                max_host.pending_unbacked.ram_bytes =
                    max_host.pending_unbacked.ram_bytes > drain_reservation_->reserved_ram_bytes
                        ? max_host.pending_unbacked.ram_bytes -
                              drain_reservation_->reserved_ram_bytes
                        : 0ULL;
                max_host.pending_unbacked.pinned_bytes =
                    max_host.pending_unbacked.pinned_bytes >
                            drain_reservation_->reserved_pinned_bytes
                        ? max_host.pending_unbacked.pinned_bytes -
                              drain_reservation_->reserved_pinned_bytes
                        : 0ULL;
            }
            std::vector<std::string> held_blockers;
            std::map<int, std::uint64_t> remaining_dev_hr;
            std::uint64_t remaining_ram_hr = self->model_ram_headroom;
            for (const auto& d : self->device_demands) {
                remaining_dev_hr[d.device] =
                    std::max(remaining_dev_hr[d.device], self->model_vram_headroom);
            }
            for (std::size_t i = 0; i < models_.size(); ++i) {
                if (i == keep) { continue; }
                const Slot& slot = models_[i];
                if (!slot.service ||
                    (slot.state != ModelState::Loaded && slot.state != ModelState::Sleeping)) {
                    continue;
                }
                if (slot.state == ModelState::Sleeping && slot.held) {
                    held_blockers.push_back(slot.definition.id);
                    remaining_ram_hr = std::max(remaining_ram_hr,
                                                explicit_model_ram_headroom(slot.definition.options));
                    const std::uint64_t m_hr =
                        slot.definition.options.kv_capacity.mode == ninfer::KvCapacityMode::Automatic
                            ? slot.definition.options.kv_capacity.automatic_headroom_bytes
                            : 0ULL;
                    for (const auto& peak : slot.guaranteed_device_peaks) {
                        remaining_dev_hr[peak.device] =
                            std::max(remaining_dev_hr[peak.device], m_hr);
                    }
                    continue;
                }
                const auto u = slot.service->unload_transition();
                for (auto& d : max_dev) {
                    const std::uint64_t rel = device_bytes_for(u.released_devices, d.device);
                    if (d.live_free_bytes) { *d.live_free_bytes = sat_add(*d.live_free_bytes, rel); }
                }
                if (max_host.live_free_ram_bytes) {
                    *max_host.live_free_ram_bytes =
                        sat_add(*max_host.live_free_ram_bytes, u.released_ram_bytes);
                }
                if (max_host.pin_limit_bytes) {
                    *max_host.pin_limit_bytes =
                        sat_add(*max_host.pin_limit_bytes, u.released_pinned_bytes);
                }
                // Also credit unbacked commitment of eligible victims. Device commitments are
                // charged only for Loaded slots in sample_budgets, so credit them only for Loaded.
                const auto backing = slot.service->current_backing();
                if (slot.state == ModelState::Loaded) {
                    for (const auto& peak : slot.guaranteed_device_peaks) {
                        const std::uint64_t unb = ninfer::runtime::unbacked_commitment_bytes(
                            peak.budget_bytes, device_bytes_for(backing.devices, peak.device));
                        for (auto& d : max_dev) {
                            if (d.device == peak.device) {
                                d.pending_unbacked_bytes =
                                    d.pending_unbacked_bytes > unb ? d.pending_unbacked_bytes - unb
                                                                   : 0ULL;
                            }
                        }
                    }
                }
                const std::uint64_t unb_ram = ninfer::runtime::unbacked_commitment_bytes(
                    adjusted_guaranteed_host_peak(slot.guaranteed_ram_peak,
                                                  slot.guaranteed_host_kv_bytes, backing),
                    backing.ram_bytes);
                const std::uint64_t unb_pin = ninfer::runtime::unbacked_commitment_bytes(
                    adjusted_guaranteed_host_peak(slot.guaranteed_pinned_peak,
                                                  slot.guaranteed_host_kv_bytes, backing),
                    backing.pinned_bytes);
                max_host.pending_unbacked.ram_bytes =
                    max_host.pending_unbacked.ram_bytes > unb_ram
                        ? max_host.pending_unbacked.ram_bytes - unb_ram
                        : 0ULL;
                max_host.pending_unbacked.pinned_bytes =
                    max_host.pending_unbacked.pinned_bytes > unb_pin
                        ? max_host.pending_unbacked.pinned_bytes - unb_pin
                        : 0ULL;
            }
            // Recalculate effective headroom for only the models that would remain after eviction.
            for (auto& d : max_dev) {
                const auto it             = remaining_dev_hr.find(d.device);
                const std::uint64_t m_hr  = it != remaining_dev_hr.end() ? it->second : 0ULL;
                d.headroom_bytes          = ninfer::runtime::effective_headroom_bytes(
                    policy_.vram_reserve_bytes, ninfer::runtime::kDefaultRouterDeviceHeadroomBytes,
                    m_hr);
            }
            max_host.headroom_bytes = ninfer::runtime::effective_headroom_bytes(
                policy_.ram_reserve_bytes, ninfer::runtime::kDefaultRouterHostHeadroomBytes,
                remaining_ram_hr);
            const auto ceiling_res = ninfer::runtime::assess_memory_admission(
                max_dev, max_host, self->device_demands, self->min_host_demand);
            if (!ceiling_res.admitted()) {
                models_[keep].last_blocked_resource =
                    ceiling_res.failure == ninfer::runtime::MemoryAdmissionFailure::Vram
                        ? "vram"
                    : ceiling_res.failure == ninfer::runtime::MemoryAdmissionFailure::PinnedMemory
                        ? "pinned_memory"
                        : "ram";
                models_[keep].last_blocked_missing_bytes =
                    ceiling_res.required_bytes > ceiling_res.available_bytes
                        ? ceiling_res.required_bytes - ceiling_res.available_bytes
                        : 0ULL;
                publish_memory_locked(keep);
                throw ModelInsufficientMemory(
                    format_refusal(models_[keep].definition.id, ceiling_res, held_blockers));
            }
        }

        // Oldest-feasible scheduling: find the earliest waiter in admissions_ that can run now
        // alongside active_loads_ and fits within remaining budgets.
        std::optional<std::size_t> oldest_feasible;
        for (const AdmissionEntry& candidate : admissions_) {
            if (candidate.index == keep) {
                if (self_can_overlap && self_fits) { oldest_feasible = keep; }
                break;
            }
            if (!concurrency_allows(candidate)) { continue; }
            std::vector<ninfer::runtime::DeviceAdmissionBudget> cand_dev;
            ninfer::runtime::HostAdmissionBudget cand_host;
            ninfer::runtime::MemoryAdmissionResult cand_res;
            if (entry_fits_now(candidate, cand_dev, cand_host, cand_res, pass_sample)) {
                oldest_feasible = candidate.index;
                break;
            }
        }

        if (oldest_feasible == keep) {
            active_loads_.push_back(build_reservation(*self));
            const bool multi_model = policy_.models_max != 1;
            auto resolved = ninfer::runtime::build_engine_memory_budget(
                self_dev_budgets, self_host_budget, multi_model);
            if (!policy_.load_concurrency_auto && policy_.load_concurrency > 1) {
                for (auto& ceiling : resolved.devices) {
                    const auto it = std::find_if(
                        self->device_demands.begin(), self->device_demands.end(),
                        [&](const auto& d) { return d.device == ceiling.device; });
                    if (it != self->device_demands.end()) {
                        ceiling.budget_bytes =
                            std::min(ceiling.budget_bytes, it->additional_peak_bytes);
                    }
                }
            }
            resolved.prefer_host_snapshots     = self->prefer_host_snapshots;
            resolved.prefer_shared_streamed_kv = self->prefer_shared_streamed_kv;
            resolved.prefer_shared_sparse_kv   = self->prefer_shared_sparse_kv;
            return resolved;
        }

        // Wait if an earlier waiter is feasible, if in-flight loads must settle before evictions,
        // or if we are not the oldest waiter.
        if (oldest_feasible.has_value() || !active_loads_.empty() ||
            admissions_.front().index != keep) {
            if (oldest_feasible.has_value()) { changed_.notify_all(); }
            if (wait_for_room(deadline) == std::cv_status::timeout &&
                Clock::now() >= deadline) {
                throw ModelRoomTimeout("timed out waiting for room to load model '" +
                                       models_[keep].definition.id + "'");
            }
            continue;
        }

        // We are admissions_.front() and need to reclaim resources. Compute exact deficits.
        std::map<int, std::uint64_t> dev_deficits;
        for (const auto& demand : self->device_demands) {
            const auto it = std::find_if(
                self_dev_budgets.begin(), self_dev_budgets.end(),
                [&](const auto& b) { return b.device == demand.device; });
            const std::uint64_t usable =
                it != self_dev_budgets.end()
                    ? ninfer::runtime::usable_device_bytes(*it).value_or(0ULL)
                    : 0ULL;
            if (demand.additional_peak_bytes > usable) {
                dev_deficits[demand.device] = demand.additional_peak_bytes - usable;
            }
        }
        const std::uint64_t usable_ram =
            ninfer::runtime::usable_host_ram_bytes(self_host_budget).value_or(0ULL);
        const std::uint64_t ram_deficit =
            self->host_demand.ram_bytes > usable_ram ? self->host_demand.ram_bytes - usable_ram : 0;
        const auto usable_pin = ninfer::runtime::usable_host_pinned_bytes(self_host_budget);
        const std::uint64_t pin_deficit =
            (usable_pin && self->host_demand.pinned_bytes > *usable_pin)
                ? self->host_demand.pinned_bytes - *usable_pin
                : 0ULL;
        const bool count_deficit = !count_allows();

        const auto reduces_deficit = [&](std::size_t idx, bool unloaded) -> bool {
            const Slot& slot = models_[idx];
            if (!slot.service) { return false; }
            if (slot.state == ModelState::Loaded && count_deficit) { return true; }
            const auto trans =
                unloaded ? slot.service->unload_transition() : slot.service->sleep_transition();
            for (const auto& [dev, def] : dev_deficits) {
                if (def > 0 && device_bytes_for(trans.released_devices, dev) > 0) { return true; }
            }
            if (unloaded) {
                if (ram_deficit > 0 && trans.released_ram_bytes > 0) { return true; }
                if (pin_deficit > 0 && trans.released_pinned_bytes > 0) { return true; }
                // Unloading a model that carries a larger explicit reserve than the router reserve
                // also reduces the effective headroom on that resource.
                if (ram_deficit > 0 &&
                    explicit_model_ram_headroom(slot.definition.options) >=
                        self_host_budget.headroom_bytes &&
                    self_host_budget.headroom_bytes >
                        ninfer::runtime::effective_headroom_bytes(
                            policy_.ram_reserve_bytes,
                            ninfer::runtime::kDefaultRouterHostHeadroomBytes,
                            self->model_ram_headroom)) {
                    return true;
                }
                const std::uint64_t slot_dev_hr =
                    slot.definition.options.kv_capacity.mode == ninfer::KvCapacityMode::Automatic
                        ? slot.definition.options.kv_capacity.automatic_headroom_bytes
                        : 0ULL;
                if (slot_dev_hr > 0) {
                    const std::uint64_t self_dev_floor =
                        ninfer::runtime::effective_headroom_bytes(
                            policy_.vram_reserve_bytes,
                            ninfer::runtime::kDefaultRouterDeviceHeadroomBytes,
                            self->model_vram_headroom);
                    for (const auto& [dev, def] : dev_deficits) {
                        if (def == 0) { continue; }
                        const bool on_dev = std::any_of(
                            slot.guaranteed_device_peaks.begin(),
                            slot.guaranteed_device_peaks.end(),
                            [dev](const auto& p) { return p.device == dev; });
                        if (!on_dev) { continue; }
                        const auto b_it = std::find_if(
                            self_dev_budgets.begin(), self_dev_budgets.end(),
                            [dev](const auto& b) { return b.device == dev; });
                        if (b_it != self_dev_budgets.end() &&
                            slot_dev_hr >= b_it->headroom_bytes &&
                            b_it->headroom_bytes > self_dev_floor) {
                            return true;
                        }
                    }
                }
            }
            return false;
        };

        const auto primary_reason = [&]() -> std::string {
            if (!dev_deficits.empty()) { return "vram"; }
            if (pin_deficit > 0) { return "pinned_memory"; }
            if (ram_deficit > 0) { return "ram"; }
            return "count_limit";
        };

        // 1. Unload eligible sleeping models first in LRU order whenever they reduce a current
        // deficit (RAM, pinned RAM, or retained GPU bytes / device reserve). An older waiter may
        // reclaim a sleeping model with a newer queued wake that does not yet hold an active_loads_
        // reservation; the reclaimed sleeper will repeat cold estimation when its turn arrives.
        std::optional<std::size_t> victim;
        bool force_unload_sleeper = false;
        if (ram_deficit > 0 || pin_deficit > 0 || !dev_deficits.empty()) {
            for (std::size_t i = 0; i < models_.size(); ++i) {
                const Slot& slot = models_[i];
                if (i == keep || slot.state != ModelState::Sleeping || slot.held ||
                    slot.requests != 0) {
                    continue;
                }
                const bool has_active_res = std::any_of(
                    active_loads_.begin(), active_loads_.end(),
                    [i](const ActiveLoadReservation& r) { return r.index == i; });
                if (has_active_res) { continue; }
                if (slot.load_attempt != nullptr) {
                    const AdmissionEntry* queued = find_admission(i);
                    if (queued != nullptr && queued->seq <= self->seq) { continue; }
                }
                if (!reduces_deficit(i, true)) { continue; }
                if (!victim || slot.last_used < models_[*victim].last_used) {
                    victim               = i;
                    force_unload_sleeper = true;
                }
            }
        }

        // 2. Otherwise pick the strict-LRU idle Loaded model that reduces a current deficit.
        if (!victim) {
            for (std::size_t i = 0; i < models_.size(); ++i) {
                const Slot& slot = models_[i];
                if (i == keep || slot.state != ModelState::Loaded || slot.requests != 0) {
                    continue;
                }
                if (!reduces_deficit(i, true)) { continue; }
                if (!victim || slot.last_used < models_[*victim].last_used) { victim = i; }
            }
        }

        if (victim) {
            const auto start      = Clock::now();
            if (first_evict_at && !first_evict_at->has_value()) { *first_evict_at = start; }
            const std::string why = primary_reason();
            eviction_owner_       = keep;
            bool ok               = true;
            if (force_unload_sleeper) {
                ok = unload_locked(lock, *victim, why);
            } else {
                // Phase 3 rule: suspend only if suspendable, host RAM + pin limits can hold both
                // the snapshot transition and the incoming load, and suspending actually reduces
                // the deficit without forcing an immediate unload of the same victim on the next
                // pass; otherwise unload directly.
                bool should_suspend = false;
                if (models_[*victim].service->suspendable() && ram_deficit == 0 &&
                    pin_deficit == 0) {
                    const auto sleep_t = models_[*victim].service->sleep_transition();
                    const ninfer::runtime::HostMemoryFootprint combined{
                        .ram_bytes = sat_add(self->host_demand.ram_bytes,
                                             sleep_t.additional_peak_ram_bytes),
                        .pinned_bytes = sat_add(self->host_demand.pinned_bytes,
                                                sleep_t.additional_peak_pinned_bytes)};
                    bool sleep_helps = dev_deficits.empty();
                    bool needs_full_unload = false;
                    if (!dev_deficits.empty()) {
                        const auto unload_t = models_[*victim].service->unload_transition();
                        for (const auto& [dev, def] : dev_deficits) {
                            if (def == 0) { continue; }
                            const std::uint64_t sleep_rel =
                                device_bytes_for(sleep_t.released_devices, dev);
                            if (sleep_rel > 0) { sleep_helps = true; }
                            const std::uint64_t unload_rel =
                                device_bytes_for(unload_t.released_devices, dev);
                            if (sleep_rel < def && unload_rel >= def) {
                                // Check whether any other idle victim can cover the remaining
                                // deficit after sleep; if not, unloading directly avoids a
                                // redundant suspend followed by an immediate unload.
                                bool other_covers = false;
                                for (std::size_t j = 0; j < models_.size(); ++j) {
                                    if (j == keep || j == *victim) { continue; }
                                    const Slot& o = models_[j];
                                    if ((o.state == ModelState::Loaded ||
                                         (o.state == ModelState::Sleeping && !o.held)) &&
                                        o.requests == 0 && o.service &&
                                        device_bytes_for(o.service->unload_transition().released_devices,
                                                         dev) > 0) {
                                        other_covers = true;
                                        break;
                                    }
                                }
                                if (!other_covers) { needs_full_unload = true; }
                            }
                        }
                    }
                    should_suspend = sleep_helps && !needs_full_unload &&
                        ninfer::runtime::assess_host_admission(self_host_budget, combined)
                            .admitted();
                }
                if (should_suspend) {
                    bool fallback_to_unload = false;
                    try {
                        ok = put_to_sleep_locked(lock, *victim, false, why);
                    } catch (const ModelBusy&) {
                        eviction_owner_.reset();
                        changed_.notify_all();
                        const auto retry =
                            std::min(deadline, Clock::now() + std::chrono::milliseconds(50));
                        changed_.wait_until(lock, retry);
                        check_aborted();
                        if (Clock::now() >= deadline) {
                            throw ModelRoomTimeout(
                                "timed out waiting for room to load model '" +
                                models_[keep].definition.id + "'");
                        }
                        continue;
                    } catch (const ninfer::RequestError& error) {
                        eviction_owner_.reset();
                        changed_.notify_all();
                        if (error.kind() == ninfer::RequestErrorKind::Overloaded) {
                            const auto retry =
                                std::min(deadline, Clock::now() + std::chrono::milliseconds(50));
                            changed_.wait_until(lock, retry);
                            check_aborted();
                            if (Clock::now() >= deadline) {
                                throw ModelRoomTimeout(
                                    "timed out waiting for room to load model '" +
                                    models_[keep].definition.id + "'");
                            }
                            continue;
                        }
                        fallback_to_unload = true;
                        eviction_owner_    = keep;
                    } catch (...) { fallback_to_unload = true; }
                    if (fallback_to_unload && models_[*victim].state == ModelState::Loaded &&
                        models_[*victim].requests == 0) {
                        ok = unload_locked(lock, *victim, why);
                    }
                } else {
                    ok = unload_locked(lock, *victim, why);
                }
            }
            eviction_owner_.reset();
            changed_.notify_all();
            if (!ok) { throw ModelLoadFailed("the server is stopping"); }
            const auto elapsed = Clock::now() - start;
            deadline += elapsed;
            switch_at += elapsed;
            continue;
        }

        // 2b. No idle victim covers a remaining elastic RAM or pinned deficit: if no other loaded
        // or sleeping model can release host RAM or pinned memory (for example the router is empty)
        // and the non-elastic minimum floor fits, admit now with the reservation clamped to what
        // the host actually has available. The Engine spills overflow PinnedOrFiles experts to disk
        // and shrinks unset ContextImageStore caches automatically.
        if (!victim && dev_deficits.empty() && !count_deficit &&
            (ram_deficit > 0 || pin_deficit > 0)) {
            bool has_other_host_releaser = false;
            for (std::size_t i = 0; i < models_.size(); ++i) {
                if (i == keep) { continue; }
                const Slot& slot = models_[i];
                if (!slot.service ||
                    (slot.state != ModelState::Loaded && slot.state != ModelState::Sleeping)) {
                    continue;
                }
                if (slot.state == ModelState::Sleeping && slot.held) { continue; }
                if (startup_protected_.contains(i)) { continue; }
                const auto u = slot.service->unload_transition();
                if ((ram_deficit > 0 && u.released_ram_bytes > 0) ||
                    (pin_deficit > 0 && u.released_pinned_bytes > 0)) {
                    has_other_host_releaser = true;
                    break;
                }
            }
            if (!has_other_host_releaser && self_can_overlap) {
                const auto elastic_res = ninfer::runtime::assess_memory_admission(
                    self_dev_budgets, self_host_budget, self->device_demands,
                    self->min_host_demand);
                if (elastic_res.admitted()) {
                    ActiveLoadReservation clamped = build_reservation(*self);
                    clamped.peak_ram_bytes =
                        std::min(clamped.peak_ram_bytes, usable_ram);
                    const std::uint64_t pin_cap =
                        usable_pin ? std::min(*usable_pin, usable_ram) : usable_ram;
                    clamped.peak_pinned_bytes =
                        std::min(clamped.peak_pinned_bytes, pin_cap);
                    active_loads_.push_back(std::move(clamped));
                    const bool multi_model = policy_.models_max != 1;
                    auto resolved = ninfer::runtime::build_engine_memory_budget(
                        self_dev_budgets, self_host_budget, multi_model);
                    if (!policy_.load_concurrency_auto && policy_.load_concurrency > 1) {
                        for (auto& ceiling : resolved.devices) {
                            const auto it = std::find_if(
                                self->device_demands.begin(), self->device_demands.end(),
                                [&](const auto& d) { return d.device == ceiling.device; });
                            if (it != self->device_demands.end()) {
                                ceiling.budget_bytes =
                                    std::min(ceiling.budget_bytes, it->additional_peak_bytes);
                            }
                        }
                    }
                    return resolved;
                }
            }
        }

        // 3. No idle victim covers the remaining deficit: after switch_after, reserve existing
        // free headroom + drain the smallest eligible LRU prefix of busy models that covers it.
        // Re-enter while we own drain_reservation_ so staggered hold_min expirations can mark
        // additional busy victims after an earlier victim drains and unloads.
        const Clock::time_point now = Clock::now();
        Clock::time_point wake      = deadline;
        if (policy_.switch_after.count() > 0 &&
            (!drain_reservation_ || drain_reservation_->owner == keep)) {
            if (drain_reservation_ && drain_reservation_->owner == keep) {
                std::erase_if(drain_reservation_->victims, [&](std::size_t idx) {
                    return models_[idx].state != ModelState::Loaded;
                });
            }
            if (now >= switch_at) {
                std::vector<std::size_t> candidates;
                Clock::time_point held_until = deadline;
                for (std::size_t i = 0; i < models_.size(); ++i) {
                    const Slot& slot = models_[i];
                    if (i == keep || slot.state != ModelState::Loaded || slot.draining) {
                        continue;
                    }
                    if (!reduces_deficit(i, true)) { continue; }
                    const Clock::time_point free_at = slot.loaded_at + policy_.hold_min;
                    if (free_at > now) {
                        held_until = std::min(held_until, free_at);
                        continue;
                    }
                    candidates.push_back(i);
                }
                std::sort(candidates.begin(), candidates.end(), [&](std::size_t a, std::size_t b) {
                    return models_[a].last_used < models_[b].last_used;
                });
                if (!candidates.empty()) {
                    std::map<int, std::uint64_t> rem_dev = dev_deficits;
                    std::uint64_t rem_ram                = ram_deficit;
                    std::uint64_t rem_pin                = pin_deficit;
                    bool rem_count                       = count_deficit;

                    // Account for any already-draining victims owned by this reservation.
                    DrainReservation res =
                        (drain_reservation_ && drain_reservation_->owner == keep)
                            ? *drain_reservation_
                            : DrainReservation{};
                    res.owner = keep;
                    for (const auto& d : self->device_demands) {
                        res.reserved_device_bytes[d.device] = d.additional_peak_bytes;
                    }
                    res.reserved_ram_bytes    = self->host_demand.ram_bytes;
                    res.reserved_pinned_bytes = self->host_demand.pinned_bytes;
                    for (const std::size_t existing : res.victims) {
                        if (models_[existing].state != ModelState::Loaded ||
                            !models_[existing].service) {
                            continue;
                        }
                        const auto u = models_[existing].service->unload_transition();
                        rem_count    = false;
                        for (auto& [dev, def] : rem_dev) {
                            const std::uint64_t rel = device_bytes_for(u.released_devices, dev);
                            def                     = def > rel ? def - rel : 0ULL;
                        }
                        rem_ram = rem_ram > u.released_ram_bytes ? rem_ram - u.released_ram_bytes
                                                                 : 0ULL;
                        rem_pin = rem_pin > u.released_pinned_bytes
                                      ? rem_pin - u.released_pinned_bytes
                                      : 0ULL;
                    }

                    bool added_victim = false;
                    for (const std::size_t idx : candidates) {
                        const bool all_covered_before =
                            !rem_count && rem_ram == 0 && rem_pin == 0 &&
                            std::all_of(rem_dev.begin(), rem_dev.end(),
                                        [](const auto& kv) { return kv.second == 0; });
                        if (all_covered_before) { break; }
                        const auto u = models_[idx].service->unload_transition();
                        bool useful  = rem_count;
                        for (auto& [dev, def] : rem_dev) {
                            const std::uint64_t rel = device_bytes_for(u.released_devices, dev);
                            if (def > 0 && rel > 0) {
                                useful = true;
                                def    = def > rel ? def - rel : 0ULL;
                            }
                        }
                        if (rem_ram > 0 && u.released_ram_bytes > 0) {
                            useful  = true;
                            rem_ram = rem_ram > u.released_ram_bytes
                                          ? rem_ram - u.released_ram_bytes
                                          : 0ULL;
                        }
                        if (rem_pin > 0 && u.released_pinned_bytes > 0) {
                            useful  = true;
                            rem_pin = rem_pin > u.released_pinned_bytes
                                          ? rem_pin - u.released_pinned_bytes
                                          : 0ULL;
                        }
                        if (useful) {
                            added_victim          = true;
                            rem_count             = false;
                            models_[idx].draining = true;
                            res.victims.push_back(idx);
                            drained.victims.push_back(idx);
                            publish_locked(idx);
                        }
                    }
                    if (added_victim) {
                        drain_reservation_ = std::move(res);
                        continue;
                    }
                }
                wake = held_until;
            } else {
                wake = std::min(deadline, switch_at);
            }
        }
        if (wait_for_room(wake) == std::cv_status::timeout &&
            Clock::now() >= deadline) {
            throw ModelRoomTimeout("timed out waiting for room to load model '" +
                                   models_[keep].definition.id + "'");
        }
    }
}

void ModelRegistry::make_loaded_locked(std::unique_lock<std::mutex>& lock, std::size_t index,
                                       bool respect_hold, const CancelCheck& is_cancelled) {
    Clock::time_point deadline       = Clock::now() + policy_.room_timeout;
    const Clock::time_point queued_at = Clock::now();
    int oom_retries                  = 0;
    std::uint64_t attempt_seq        = 0;
    std::shared_ptr<LoadAttempt> owned_attempt;
    for (;;) {
        Slot& slot = models_[index];
        if (stopping_) { throw ModelLoadFailed("the server is stopping"); }
        if (is_cancelled && poll_cancelled_unlocked(lock, is_cancelled)) {
            throw ModelAdmissionCancelled("admission cancelled for model '" +
                                          models_[index].definition.id + "'");
        }
        if (bulk_release_active_ > 0) {
            throw ModelNotLoaded("a bulk model release is in progress");
        }
        if (slot.pending_unload) {
            throw ModelNotLoaded("model '" + slot.definition.id + "' is unloading");
        }
        if (slot.state == ModelState::Loaded) { return; }
        if (respect_hold && slot.held &&
            (slot.state == ModelState::Sleeping || slot.state == ModelState::Unloaded)) {
            throw ModelNotLoaded(slot.state == ModelState::Sleeping
                                     ? "model '" + slot.definition.id + "' is suspended"
                                     : "model '" + slot.definition.id + "' is unloaded and held");
        }
        if (slot.load_attempt && slot.load_attempt != owned_attempt) {
            const std::shared_ptr<LoadAttempt> attempt = slot.load_attempt;
            ++attempt->waiters;
            ++attempt->interested;
            bool took_over = false;
            for (;;) {
                if (slot.load_attempt != attempt || attempt->abort_for_release || stopping_) {
                    break;
                }
                if (attempt->owner_transferred) {
                    attempt->owner_transferred = false;
                    owned_attempt              = attempt;
                    if (attempt->deadline != Clock::time_point{}) { deadline = attempt->deadline; }
                    took_over = true;
                    break;
                }
                if (is_cancelled) {
                    changed_.wait_for(lock, effective_client_poll(policy_.client_poll));
                    if (slot.load_attempt == attempt && !stopping_ &&
                        !attempt->abort_for_release && !attempt->owner_transferred &&
                        poll_cancelled_unlocked(lock, is_cancelled)) {
                        --attempt->waiters;
                        if (attempt->interested > 0) { --attempt->interested; }
                        changed_.notify_all();
                        throw ModelAdmissionCancelled("admission cancelled for model '" +
                                                      slot.definition.id + "'");
                    }
                } else {
                    changed_.wait(lock, [&] {
                        return slot.load_attempt != attempt || attempt->owner_transferred ||
                               attempt->abort_for_release || stopping_;
                    });
                }
            }
            --attempt->waiters;
            if (took_over) {
                // Inherit the existing admission sequence if one is still queued.
                for (const AdmissionEntry& e : admissions_) {
                    if (e.index == index) {
                        attempt_seq = e.seq;
                        break;
                    }
                }
                continue;
            }
            if (attempt->interested > 0) { --attempt->interested; }
            if (stopping_) { throw ModelLoadFailed("the server is stopping"); }
            if (attempt->failure_kind == LoadFailureKind::NotLoaded || attempt->abort_for_release) {
                throw ModelNotLoaded(attempt->failure.empty()
                                         ? "model '" + slot.definition.id + "' release was requested"
                                         : attempt->failure);
            }
            if (attempt->failure_kind == LoadFailureKind::InsufficientMemory) {
                throw ModelInsufficientMemory(attempt->failure);
            }
            if (attempt->failure_kind == LoadFailureKind::RoomTimeout) {
                throw ModelRoomTimeout(attempt->failure);
            }
            if (attempt->failure_kind == LoadFailureKind::LoadFailed || !attempt->failure.empty()) {
                throw ModelLoadFailed(attempt->failure);
            }
            continue;
        }
        if (slot.state == ModelState::Unloading) {
            const auto step_wake =
                is_cancelled
                    ? std::min(deadline, Clock::now() + effective_client_poll(policy_.client_poll))
                    : deadline;
            if (changed_.wait_until(lock, step_wake) == std::cv_status::timeout &&
                Clock::now() >= deadline) {
                throw ModelRoomTimeout("model '" + slot.definition.id + "' did not become ready");
            }
            continue;
        }

        const ModelDefinition definition = slot.definition;
        const bool waking_initial        = slot.state == ModelState::Sleeping;
        std::optional<ninfer::LoadMemoryEstimate> cold_estimate;
        std::optional<ninfer::TransitionMemoryEstimate> wake_transition;

        if (memory_routing_active()) {
            if (waking_initial && slot.service) {
                wake_transition = slot.service->wake_transition();
            } else {
                // Reuse a cached background estimate when its input key still matches; live
                // free memory is always sampled fresh at admission.
                const std::string cache_key = compute_estimate_cache_key(definition);
                if (slot.last_estimate && slot.estimate_cache_key == cache_key) {
                    cold_estimate = slot.last_estimate;
                    peak_observations_.apply(*cold_estimate);
                } else {
                // Run Engine::estimate_load outside ModelRegistry::mutex_ because it reads
                // artifact metadata from disk.
                lock.unlock();
                ninfer::LoadMemoryEstimate est;
                std::exception_ptr est_error;
                try {
                    est = memory_hooks_.estimator(definition, cold_estimate_budget());
                } catch (...) { est_error = std::current_exception(); }
                lock.lock();
                if (est_error) {
                    std::string detail = "unknown error";
                    try {
                        std::rethrow_exception(est_error);
                    } catch (const std::exception& error) {
                        detail = error.what();
                    } catch (...) {}
                    if (owned_attempt) {
                        owned_attempt->failure_kind = LoadFailureKind::LoadFailed;
                        owned_attempt->failure =
                            "model '" + definition.id + "' failed to load: " + detail;
                        models_[index].load_attempt.reset();
                    }
                    models_[index].failed     = true;
                    models_[index].last_error = detail;
                    publish_locked(index);
                    publish_memory_locked(index, detail);
                    throw ModelLoadFailed("model '" + definition.id + "' failed to load: " +
                                          detail);
                }
                // Recheck slot state after reacquiring mutex_.
                if (stopping_) {
                    if (owned_attempt) {
                        owned_attempt->failure_kind = LoadFailureKind::LoadFailed;
                        owned_attempt->failure      = "the server is stopping";
                        models_[index].load_attempt.reset();
                        publish_locked(index);
                    }
                    throw ModelLoadFailed("the server is stopping");
                }
                if (bulk_release_active_ > 0 || models_[index].pending_unload ||
                    (owned_attempt && owned_attempt->abort_for_release)) {
                    const std::string msg =
                        owned_attempt && !owned_attempt->failure.empty()
                            ? owned_attempt->failure
                            : "model '" + definition.id + "' release was requested";
                    if (owned_attempt) {
                        owned_attempt->failure_kind = LoadFailureKind::NotLoaded;
                        owned_attempt->failure      = msg;
                        if (owned_attempt->interested > 0) { --owned_attempt->interested; }
                        if (models_[index].load_attempt == owned_attempt) {
                            models_[index].load_attempt.reset();
                        }
                        changed_.notify_all();
                    }
                    throw ModelNotLoaded(msg);
                }
                if (models_[index].state == ModelState::Loaded) { return; }
                if (respect_hold && models_[index].held &&
                    (models_[index].state == ModelState::Sleeping ||
                     models_[index].state == ModelState::Unloaded)) {
                    const std::string msg =
                        models_[index].state == ModelState::Sleeping
                            ? "model '" + definition.id + "' is suspended"
                            : "model '" + definition.id + "' is unloaded and held";
                    if (owned_attempt) {
                        owned_attempt->failure_kind = LoadFailureKind::NotLoaded;
                        owned_attempt->failure      = msg;
                        if (owned_attempt->interested > 0) { --owned_attempt->interested; }
                        if (models_[index].load_attempt == owned_attempt) {
                            models_[index].load_attempt.reset();
                        }
                        changed_.notify_all();
                    }
                    throw ModelNotLoaded(msg);
                }
                if ((models_[index].load_attempt &&
                     models_[index].load_attempt != owned_attempt) ||
                    models_[index].state == ModelState::Unloading ||
                    models_[index].state == ModelState::Sleeping) {
                    continue;
                }
                peak_observations_.apply(est);
                cold_estimate                     = std::move(est);
                models_[index].last_estimate      = cold_estimate;
                models_[index].estimate_cache_key = cache_key;
                models_[index].failed_estimate_cache_key.clear();
                models_[index].last_blocked_resource.clear();
                models_[index].last_blocked_missing_bytes = 0;
                publish_memory_locked(index);
                }
            }
        }

        AdmissionEntry entry;
        entry.index  = index;
        entry.waking = waking_initial;
        if (cold_estimate) {
            for (const auto& d : cold_estimate->devices) {
                entry.device_demands.push_back(
                    {.device = d.device, .additional_peak_bytes = d.peak_bytes});
            }
            entry.host_demand = {.ram_bytes    = cold_estimate->host.peak_ram_bytes,
                                 .pinned_bytes = cold_estimate->host.peak_pinned_bytes};
            entry.min_host_demand = {
                .ram_bytes =
                    cold_estimate->host.peak_ram_bytes > cold_estimate->host.elastic_ram_bytes
                        ? cold_estimate->host.peak_ram_bytes - cold_estimate->host.elastic_ram_bytes
                        : 0ULL,
                .pinned_bytes =
                    cold_estimate->host.peak_pinned_bytes > cold_estimate->host.elastic_pinned_bytes
                        ? cold_estimate->host.peak_pinned_bytes -
                              cold_estimate->host.elastic_pinned_bytes
                        : 0ULL};
            if (cold_estimate->resolved_options.kv_capacity.mode ==
                ninfer::KvCapacityMode::Automatic) {
                entry.model_vram_headroom =
                    cold_estimate->resolved_options.kv_capacity.automatic_headroom_bytes;
            }
            entry.model_ram_headroom = explicit_model_ram_headroom(cold_estimate->resolved_options);
        } else if (wake_transition) {
            // Reserve the larger of restoration bytes and the full unbacked guaranteed steady
            // footprint on each device so waking a model with future growth never over-commits.
            std::map<int, std::uint64_t> wake_dev;
            for (const auto& d : wake_transition->additional_peak_devices) {
                wake_dev[d.device] = std::max(wake_dev[d.device], d.budget_bytes);
            }
            if (models_[index].service) {
                const auto backing = models_[index].service->current_backing();
                for (const auto& peak : models_[index].guaranteed_device_peaks) {
                    const std::uint64_t backed = device_bytes_for(backing.devices, peak.device);
                    const std::uint64_t needed =
                        ninfer::runtime::unbacked_commitment_bytes(peak.budget_bytes, backed);
                    wake_dev[peak.device] = std::max(wake_dev[peak.device], needed);
                }
            }
            for (const auto& [dev, bytes] : wake_dev) {
                entry.device_demands.push_back({.device = dev, .additional_peak_bytes = bytes});
            }
            entry.host_demand = {
                .ram_bytes    = wake_transition->additional_peak_ram_bytes,
                .pinned_bytes = wake_transition->additional_peak_pinned_bytes};
            entry.min_host_demand    = entry.host_demand;
            entry.model_ram_headroom = explicit_model_ram_headroom(definition.options);
        }

        const bool new_attempt = !owned_attempt;
        const auto attempt     = owned_attempt ? owned_attempt : std::make_shared<LoadAttempt>();
        if (new_attempt) {
            attempt->interested = 1;
            attempt->deadline   = deadline;
        }
        owned_attempt = attempt;
        if (attempt_seq == 0) { attempt_seq = next_admission_seq_++; }
        entry.seq = attempt_seq;
        if (router_) {
            const bool already_queued = std::any_of(
                admissions_.begin(), admissions_.end(),
                [index](const AdmissionEntry& e) { return e.index == index; });
            if (!already_queued) { admissions_.push_back(entry); }
        }
        models_[index].load_attempt = attempt;

        const auto erase_admission = [&] {
            if (!router_) { return; }
            std::erase_if(admissions_,
                          [&](const AdmissionEntry& e) { return e.index == index; });
        };

        std::optional<Clock::time_point> first_evict_at;
        std::optional<ninfer::EngineMemoryBudget> admitted_budget;
        try {
            admitted_budget =
                make_room_locked(lock, index, attempt, deadline, is_cancelled, &first_evict_at);
        } catch (const ModelAdmissionCancelled&) {
            if (attempt->interested > 0) { --attempt->interested; }
            if (attempt->interested > 0) {
                // Transfer ownership to another waiting caller without losing queue order.
                attempt->owner_transferred = true;
                changed_.notify_all();
            } else {
                erase_admission();
                release_active_load_locked(index);
                if (eviction_owner_ == index) { eviction_owner_.reset(); }
                attempt->cancelled = true;
                ++cancelled_admissions_total_;
                if (models_[index].load_attempt == attempt) {
                    models_[index].load_attempt.reset();
                }
                changed_.notify_all();
                emit_router_log("admission_cancelled", definition.id, "caller_disconnected");
            }
            throw;
        } catch (const ModelNotLoaded& error) {
            erase_admission();
            release_active_load_locked(index);
            if (eviction_owner_ == index) { eviction_owner_.reset(); }
            if (attempt->interested > 0) { --attempt->interested; }
            attempt->failure_kind = LoadFailureKind::NotLoaded;
            attempt->failure      = error.what();
            models_[index].pending_unload = false;
            models_[index].pending_hold   = false;
            if (models_[index].load_attempt == attempt) { models_[index].load_attempt.reset(); }
            changed_.notify_all();
            throw;
        } catch (const ModelInsufficientMemory& error) {
            erase_admission();
            release_active_load_locked(index);
            if (eviction_owner_ == index) { eviction_owner_.reset(); }
            ++memory_shortages_total_;
            attempt->failure_kind = LoadFailureKind::InsufficientMemory;
            attempt->failure      = error.what();
            models_[index].load_attempt.reset();
            changed_.notify_all();
            emit_router_log("memory_shortage", definition.id, error.what());
            throw;
        } catch (const ModelRoomTimeout& error) {
            erase_admission();
            release_active_load_locked(index);
            if (eviction_owner_ == index) { eviction_owner_.reset(); }
            ++room_timeouts_total_;
            attempt->failure_kind = LoadFailureKind::RoomTimeout;
            attempt->failure      = error.what();
            models_[index].load_attempt.reset();
            changed_.notify_all();
            emit_router_log("room_timeout", definition.id, error.what());
            throw;
        } catch (const std::exception& error) {
            erase_admission();
            release_active_load_locked(index);
            if (eviction_owner_ == index) { eviction_owner_.reset(); }
            ++load_failures_total_;
            attempt->failure_kind = LoadFailureKind::LoadFailed;
            attempt->failure      = error.what();
            models_[index].load_attempt.reset();
            changed_.notify_all();
            emit_router_log("load_failed", definition.id, error.what());
            throw;
        } catch (...) {
            erase_admission();
            release_active_load_locked(index);
            if (eviction_owner_ == index) { eviction_owner_.reset(); }
            ++load_failures_total_;
            attempt->failure_kind = LoadFailureKind::LoadFailed;
            attempt->failure      = "admission failed";
            models_[index].load_attempt.reset();
            changed_.notify_all();
            emit_router_log("load_failed", definition.id, "admission failed");
            throw;
        }
        erase_admission();

        // If a queued wake's sleeping service was unloaded while waiting, discard the wake
        // reservation and repeat cold estimation + admission under the same LoadAttempt.
        if (waking_initial &&
            (models_[index].state != ModelState::Sleeping || !models_[index].service)) {
            release_active_load_locked(index);
            continue;
        }

        const bool waking    = models_[index].state == ModelState::Sleeping;
        models_[index].state = ModelState::Loading;
        models_[index].last_blocked_resource.clear();
        models_[index].last_blocked_missing_bytes = 0;
        const auto admitted_at = Clock::now();
        const double wait_secs = std::chrono::duration<double>(
            (first_evict_at ? *first_evict_at : admitted_at) - queued_at).count();
        observe_histogram(admission_wait_hist_, wait_secs);
        publish_locked(index);
        const std::uint64_t est_vram_log =
            cold_estimate ? sum_device_peaks(cold_estimate->devices)
                          : (wake_transition ? sum_device_bytes(wake_transition->additional_peak_devices) : 0ULL);
        const std::uint64_t est_ram_log =
            cold_estimate ? cold_estimate->host.peak_ram_bytes
                          : (wake_transition ? wake_transition->target_ram_bytes : 0ULL);
        emit_router_log(waking ? "wake_admitted" : "load_admitted", definition.id,
                        "estimated_vram=" + format_mib(est_vram_log) +
                            " estimated_ram=" + format_mib(est_ram_log));
        ModelService* const sleeping = waking ? models_[index].service.get() : nullptr;

        ModelDefinition factory_def = definition;
        if (admitted_budget) { factory_def.options.memory_budget = admitted_budget; }

        clear_slot_progress(index);
        auto progress_active = std::make_shared<std::atomic<bool>>(true);
        ninfer::StartupObserver progress_observer =
            waking ? ninfer::StartupObserver{}
                   : make_progress_observer(index, progress_active);

        const auto load_started = Clock::now();
        lock.unlock();
        std::unique_ptr<ModelService> created;
        std::exception_ptr failure;
        try {
            if (sleeping != nullptr) {
                sleeping->resume();
            } else {
                created = factory_(factory_def, std::move(progress_observer));
            }
        } catch (...) { failure = std::current_exception(); }
        progress_active->store(false, std::memory_order_release);
        clear_slot_progress(index);
        lock.lock();

        release_active_load_locked(index);
        Slot& done = models_[index];

        if (failure) {
            if (done.pending_unload || bulk_release_active_ > 0 || attempt->abort_for_release) {
                done.pending_unload = false;
                done.pending_hold   = false;
                done.state          = waking ? ModelState::Sleeping : ModelState::Unloaded;
                if (done.load_attempt == attempt) { done.load_attempt.reset(); }
                attempt->failure_kind = LoadFailureKind::NotLoaded;
                if (attempt->failure.empty()) {
                    attempt->failure = "model '" + definition.id + "' release was requested";
                }
                if (attempt->interested > 0) { --attempt->interested; }
                publish_locked(index);
                changed_.notify_all();
                throw ModelNotLoaded(attempt->failure);
            }
            // Check for external OOM pressure: evict one idle model that releases the failed
            // resource and retry once.
            bool oom_retry    = false;
            bool is_host_oom  = false;
            if (memory_routing_active() && memory_hooks_.is_oom_failure && oom_retries < 1) {
                try {
                    std::rethrow_exception(failure);
                } catch (const std::exception& error) {
                    if (memory_hooks_.is_oom_failure(error)) {
                        is_host_oom =
                            dynamic_cast<const ninfer::HostMemoryExhausted*>(&error) != nullptr ||
                            dynamic_cast<const std::bad_alloc*>(&error) != nullptr;
                        oom_retry = true;
                    }
                } catch (...) {}
            }
            const auto oom_victim_releases = [&](std::size_t i) -> bool {
                const Slot& other = models_[i];
                if (!other.service) { return false; }
                const auto u = other.service->unload_transition();
                if (is_host_oom) {
                    return u.released_ram_bytes > 0 || u.released_pinned_bytes > 0;
                }
                if (cold_estimate) {
                    for (const auto& d : cold_estimate->devices) {
                        if (device_bytes_for(u.released_devices, d.device) > 0) { return true; }
                    }
                    return false;
                }
                if (wake_transition) {
                    for (const auto& d : wake_transition->additional_peak_devices) {
                        if (device_bytes_for(u.released_devices, d.device) > 0) { return true; }
                    }
                    return false;
                }
                return !u.released_devices.empty();
            };
            done.state = waking ? ModelState::Sleeping : ModelState::Unloaded;
            if (oom_retry) {
                // Wait (bounded by deadline) for any concurrent loads or evictions to settle.
                changed_.wait_until(lock, deadline, [&] {
                    return stopping_ || (active_loads_.empty() && !eviction_owner_.has_value());
                });
                std::optional<std::size_t> victim;
                if (!stopping_ && active_loads_.empty() && !eviction_owner_.has_value()) {
                    for (std::size_t i = 0; i < models_.size(); ++i) {
                        if (i == index) { continue; }
                        const Slot& other = models_[i];
                        bool sleeping_reclaimable =
                            other.state == ModelState::Sleeping && !other.held;
                        if (sleeping_reclaimable && other.load_attempt != nullptr) {
                            const auto q_it = std::find_if(
                                admissions_.begin(), admissions_.end(),
                                [i](const AdmissionEntry& e) { return e.index == i; });
                            if (q_it != admissions_.end() && q_it->seq <= attempt_seq) {
                                sleeping_reclaimable = false;
                            }
                        }
                        if ((other.state == ModelState::Loaded || sleeping_reclaimable) &&
                            other.requests == 0 && oom_victim_releases(i)) {
                            if (!victim || other.last_used < models_[*victim].last_used) {
                                victim = i;
                            }
                        }
                    }
                }
                if (victim) {
                    ++oom_retries;
                    ++oom_recoveries_total_;
                    emit_router_log("oom_recovery", definition.id,
                                    "evicting=" + models_[*victim].definition.id);
                    eviction_owner_ = index;
                    (void)unload_locked(lock, *victim, "oom_recovery");
                    eviction_owner_.reset();
                    // Keep done.load_attempt intact so joined waiters stay bound to this single
                    // load attempt across the one retry instead of spawning extra OOM retries.
                    publish_locked(index);
                    continue;
                }
            }
            done.load_attempt.reset();
            done.pending_unload = false;
            done.pending_hold   = false;
            done.failed         = true;
            ++load_failures_total_;
            try {
                std::rethrow_exception(failure);
            } catch (const std::exception& error) {
                done.last_error = error.what();
            } catch (...) { done.last_error = "unknown error"; }
            attempt->failure_kind = LoadFailureKind::LoadFailed;
            attempt->failure      = "model '" + definition.id + "' failed to load: " + done.last_error;
            publish_locked(index);
            emit_router_log("load_failed", definition.id, done.last_error);
            throw ModelLoadFailed(attempt->failure);
        }

        if (done.pending_unload) {
            // Unload requested while loading: transition directly Loading -> Unloading -> Unloaded
            // without ever becoming Loaded or running a request.
            std::unique_ptr<ModelService> to_destroy =
                created ? std::move(created) : std::move(done.service);
            const bool hold_after = done.pending_hold;
            done.pending_unload   = false;
            done.pending_hold     = false;
            done.load_attempt.reset();
            done.state            = ModelState::Unloading;
            attempt->failure_kind = LoadFailureKind::NotLoaded;
            attempt->failure      = "model '" + definition.id + "' was unloaded while loading";
            if (attempt->interested > 0) { --attempt->interested; }
            publish_locked(index);
            lock.unlock();
            if (waking && to_destroy != nullptr) { to_destroy->prepare_sleeping_eviction(); }
            to_destroy.reset();
            lock.lock();
            Slot& unloaded = models_[index];
            unloaded.homes.clear();
            unloaded.state  = ModelState::Unloaded;
            unloaded.held   = hold_after;
            unloaded.failed = false;
            unloaded.last_error.clear();
            unloaded.draining = false;
            unloaded.guaranteed_device_peaks.clear();
            unloaded.guaranteed_ram_peak    = 0;
            unloaded.guaranteed_pinned_peak = 0;
            unloaded.guaranteed_host_kv_bytes.reset();
            refresh_slot_backing_locked(index);
            publish_locked(index);
            changed_.notify_all();
            throw ModelNotLoaded(attempt->failure);
        }

        done.load_attempt.reset();
        if (created) { done.service = std::move(created); }
        done.state             = ModelState::Loaded;
        done.failed            = false;
        done.last_error.clear();
        done.last_used         = done.loaded_at = Clock::now();
        done.last_load_seconds = std::chrono::duration<double>(done.loaded_at - load_started).count();
        if (waking) {
            ++wakes_total_;
        } else {
            ++loads_total_;
        }
        refresh_slot_backing_locked(index);

        if (cold_estimate) {
            done.guaranteed_device_peaks.clear();
            for (const auto& d : cold_estimate->devices) {
                // After load completes, one-time upload staging is released; retain the
                // guaranteed steady footprint (weights, KV, state, workspace, graphs, banks).
                const std::uint64_t steady = d.steady_bytes > 0 ? d.steady_bytes : d.peak_bytes;
                done.guaranteed_device_peaks.push_back({.device = d.device, .budget_bytes = steady});
            }
            const std::uint64_t steady_ram = cold_estimate->host.steady_ram_bytes > 0
                                                 ? cold_estimate->host.steady_ram_bytes
                                                 : cold_estimate->host.peak_ram_bytes;
            const std::uint64_t steady_pin = cold_estimate->host.steady_pinned_bytes > 0
                                                 ? cold_estimate->host.steady_pinned_bytes
                                                 : cold_estimate->host.peak_pinned_bytes;
            const std::uint64_t min_ram =
                steady_ram > cold_estimate->host.elastic_ram_bytes
                    ? steady_ram - cold_estimate->host.elastic_ram_bytes
                    : 0ULL;
            const std::uint64_t min_pinned =
                steady_pin > cold_estimate->host.elastic_pinned_bytes
                    ? steady_pin - cold_estimate->host.elastic_pinned_bytes
                    : 0ULL;
            done.guaranteed_ram_peak    = steady_ram;
            done.guaranteed_pinned_peak = steady_pin;
            done.guaranteed_host_kv_bytes.reset();
            if (done.service) {
                const auto backing            = done.service->current_backing();
                done.guaranteed_host_kv_bytes = backing.host_kv_capacity_bytes;
                const std::uint64_t committed_ram =
                    sat_add(backing.ram_bytes, backing.pending_host_kv_bytes);
                const std::uint64_t committed_pinned =
                    sat_add(backing.pinned_bytes, backing.pending_host_kv_bytes);
                if (cold_estimate->host.elastic_ram_bytes > 0) {
                    done.guaranteed_ram_peak = std::max(committed_ram, min_ram);
                }
                if (cold_estimate->host.elastic_pinned_bytes > 0) {
                    done.guaranteed_pinned_peak = std::max(committed_pinned, min_pinned);
                }
                ninfer::runtime::PeakObservation obs;
                for (const auto& d : backing.devices) { obs.device_peak_bytes[d.device] = d.budget_bytes; }
                obs.host_ram_peak_bytes    = committed_ram;
                obs.host_pinned_peak_bytes = committed_pinned;
                peak_observations_.record(ninfer::runtime::make_peak_observation_key(*cold_estimate),
                                          obs);
                const std::string phase = waking ? "wake" : "load";
                record_estimation_error(estimation_over_hist_, estimation_under_hist_, "vram",
                                        phase, sum_device_peaks(cold_estimate->devices),
                                        sum_device_bytes(backing.devices));
                record_estimation_error(estimation_over_hist_, estimation_under_hist_, "ram",
                                        phase, cold_estimate->host.peak_ram_bytes, committed_ram);
                record_estimation_error(estimation_over_hist_, estimation_under_hist_, "pinned",
                                        phase, cold_estimate->host.peak_pinned_bytes,
                                        committed_pinned);
            }
        }
        if (first_evict_at) {
            observe_histogram(swap_duration_hist_,
                              std::chrono::duration<double>(Clock::now() - *first_evict_at).count());
        }
        if (attempt->interested > 0) { --attempt->interested; }
        publish_locked(index);
        if (memory_routing_active()) { publish_memory_locked(index); }
        const auto log_backing = done.service ? done.service->current_backing()
                                              : ninfer::CurrentBackingSnapshot{};
        emit_router_log(waking ? "wake_complete" : "load_complete", definition.id,
                        "seconds=" + std::to_string(done.last_load_seconds) +
                            " measured_vram=" + format_mib(sum_device_bytes(log_backing.devices)) +
                            " measured_ram=" + format_mib(log_backing.ram_bytes));
        return;
    }
}

ModelRegistry::Lease ModelRegistry::acquire(std::string_view model, std::optional<bool> autoload,
                                            const std::vector<PrefixMark>& marks,
                                            CancelCheck is_cancelled) {
    std::unique_lock lock(mutex_);
    const std::size_t index                = copy_locked(require_locked(model), marks);
    const Clock::time_point drain_deadline = Clock::now() + policy_.room_timeout;
    for (;;) {
        Slot& slot = models_[index];
        if (stopping_) { throw ModelLoadFailed("the server is stopping"); }
        if (is_cancelled && poll_cancelled_unlocked(lock, is_cancelled)) {
            throw ModelAdmissionCancelled("admission cancelled for model '" +
                                          slot.definition.id + "'");
        }
        if (bulk_release_active_ > 0) {
            throw ModelNotLoaded("a bulk model release is in progress");
        }
        if (slot.pending_unload) {
            throw ModelNotLoaded("model '" + slot.definition.id + "' is unloading");
        }
        if (slot.held &&
            (slot.state == ModelState::Sleeping || slot.state == ModelState::Unloaded)) {
            throw ModelNotLoaded(slot.state == ModelState::Sleeping
                                     ? "model '" + slot.definition.id + "' is suspended"
                                     : "model '" + slot.definition.id + "' is unloaded and held");
        }
        if (slot.state == ModelState::Loaded && slot.draining) {
            // It makes way for a waiting model first, then loads again for this request.
            const auto step_wake =
                is_cancelled
                    ? std::min(drain_deadline,
                               Clock::now() + effective_client_poll(policy_.client_poll))
                    : drain_deadline;
            if (changed_.wait_until(lock, step_wake) == std::cv_status::timeout &&
                Clock::now() >= drain_deadline) {
                throw ModelRoomTimeout("model '" + slot.definition.id +
                                       "' is making way for another model");
            }
            continue;
        }
        if (slot.state != ModelState::Loaded) {
            if (!autoload.value_or(policy_.autoload)) {
                throw ModelNotLoaded("model '" + slot.definition.id + "' is " +
                                     model_state_name(slot.state) + " and autoload is off");
            }
            make_loaded_locked(lock, index, true, is_cancelled);
            continue;
        }
        ++slot.leases;
        ++slot.requests;
        slot.last_used = Clock::now();
        slot.homes.record(marks);
        return Lease(*this, index, true);
    }
}

void ModelRegistry::release(std::size_t index, bool use) noexcept {
    {
        std::lock_guard lock(mutex_);
        Slot& slot = models_[index];
        if (slot.leases != 0) { --slot.leases; }
        if (use) {
            if (slot.requests != 0) { --slot.requests; }
            slot.last_used = Clock::now();
        }
    }
    changed_.notify_all();
}

std::optional<ModelRegistry::Lease> ModelRegistry::observe(std::string_view model) {
    std::lock_guard lock(mutex_);
    const std::size_t index = require_locked(model);
    Slot& slot              = models_[index];
    if (slot.state != ModelState::Loaded && slot.state != ModelState::Sleeping) {
        return std::nullopt;
    }
    ++slot.leases;
    return Lease(*this, index, false);
}

void ModelRegistry::load(std::string_view model) {
    std::unique_lock lock(mutex_);
    const std::size_t index = require_locked(model);
    if (bulk_release_active_ > 0) {
        throw ModelNotLoaded("a bulk model release is in progress");
    }
    models_[index].held     = false;
    make_loaded_locked(lock, index);
}

void ModelRegistry::unload(std::string_view model) {
    std::unique_lock lock(mutex_);
    const std::size_t index = require_locked(model);
    for (;;) {
        Slot& slot = models_[index];
        if (stopping_) { throw ModelLoadFailed("the server is stopping"); }
        if (slot.load_attempt || slot.state == ModelState::Unloading || slot.requests != 0) {
            changed_.wait(lock);
            continue;
        }
        if (slot.state == ModelState::Unloaded) { return; }
        if (!unload_locked(lock, index, "manual")) {
            throw ModelLoadFailed("the server is stopping");
        }
        return;
    }
}

ModelReleaseResult ModelRegistry::try_unload(std::string_view model) {
    std::unique_lock lock(mutex_);
    const std::size_t index = require_locked(model);
    if (stopping_) {
        return {.model   = models_[index].definition.id,
                .outcome = ModelReleaseOutcome::Failed,
                .error   = "the server is stopping"};
    }
    return release_slot_nonblocking_locked(lock, index, false, false);
}

void ModelRegistry::sleep(std::string_view model, bool hold, bool wait) {
    std::unique_lock lock(mutex_);
    const std::size_t index = require_locked(model);
    for (;;) {
        Slot& slot = models_[index];
        if (stopping_) { throw ModelLoadFailed("the server is stopping"); }
        if (!slot.load_attempt &&
            (slot.state == ModelState::Sleeping || slot.state == ModelState::Unloaded)) {
            slot.held = hold;
            publish_locked(index);
            return;
        }
        if (slot.state != ModelState::Loaded || slot.requests != 0 || (!wait && slot.leases)) {
            if (!wait) { throw ModelBusy("model '" + slot.definition.id + "' is in use"); }
            changed_.wait(lock);
            continue;
        }
        if (slot.service->suspendable() && host_allows_sleep_locked(index)) {
            try {
                if (!put_to_sleep_locked(lock, index, hold, "manual")) {
                    throw ModelLoadFailed("the server is stopping");
                }
                return;
            } catch (const ModelBusy&) {
                throw;
            } catch (const ninfer::RequestError& error) {
                if (error.kind() == ninfer::RequestErrorKind::Overloaded) {
                    throw ModelBusy(error.what());
                }
            } catch (const ModelLoadFailed&) {
                throw;
            } catch (const std::exception&) {
                // Fall back to unloading below so VRAM is freed.
            }
            Slot& after = models_[index];
            if (after.state == ModelState::Unloaded) { return; }
            if (after.state != ModelState::Loaded || after.requests != 0 ||
                (!wait && after.leases)) {
                if (!wait) { throw ModelBusy("model '" + after.definition.id + "' is in use"); }
                changed_.wait(lock);
                continue;
            }
        }
        if (!unload_locked(lock, index, "manual", hold)) {
            throw ModelLoadFailed("the server is stopping");
        }
        return;
    }
}

BulkReleaseReport ModelRegistry::unload_all() { return release_all(false, false); }

BulkReleaseReport ModelRegistry::sleep_all(bool hold) { return release_all(true, hold); }

ModelStatusSnapshot ModelRegistry::snapshot_locked(const Slot& slot) const {
    std::optional<ModelLoadingProgress> loading_progress;
    if (slot.state == ModelState::Loading && slot.progress) {
        std::lock_guard p_lock(slot.progress->mutex);
        if (!slot.progress->current.phase.empty()) { loading_progress = slot.progress->current; }
    }
    return ModelStatusSnapshot{.id                   = slot.definition.id,
                               .aliases              = slot.definition.aliases,
                               .state                = slot.state,
                               .arguments            = slot.definition.arguments,
                               .failed               = slot.failed,
                               .last_error           = slot.last_error,
                               .leases               = slot.leases,
                               .load_waiters         = slot.load_attempt ? slot.load_attempt->waiters : 0,
                               .waiting_for_room     = slot.load_attempt && slot.state != ModelState::Loading,
                               .last_used            = slot.last_used,
                               .held                 = slot.held,
                               .draining             = slot.draining,
                               .copy_of              = slot.definition.copy_of,
                               .memory               = build_memory_report_locked(slot),
                               .loading_progress     = std::move(loading_progress),
                               .last_load_seconds    = slot.last_load_seconds,
                               .last_evict_seconds   = slot.last_evict_seconds,
                               .last_eviction_reason = slot.last_eviction_reason,
                               .max_context          = slot.definition.options.max_context};
}

std::vector<ModelStatusSnapshot> ModelRegistry::status() const {
    std::lock_guard lock(mutex_);
    std::vector<ModelStatusSnapshot> out;
    out.reserve(models_.size());
    for (const Slot& slot : models_) { out.push_back(snapshot_locked(slot)); }
    return out;
}

std::optional<ModelStatusSnapshot> ModelRegistry::status(std::string_view model) const {
    std::lock_guard lock(mutex_);
    const auto index = find_locked(model);
    if (!index) { return std::nullopt; }
    return snapshot_locked(models_[*index]);
}

RouterMetricsSnapshot ModelRegistry::metrics() const {
    std::lock_guard lock(mutex_);
    RouterMetricsSnapshot out;
    out.loads_total                = loads_total_;
    out.wakes_total                = wakes_total_;
    out.load_failures_total        = load_failures_total_;
    out.memory_shortages_total     = memory_shortages_total_;
    out.room_timeouts_total        = room_timeouts_total_;
    out.suspensions_total          = suspensions_total_;
    out.evictions_total            = evictions_total_;
    out.oom_recoveries_total       = oom_recoveries_total_;
    out.cancelled_admissions_total = cancelled_admissions_total_;
    out.pending_loads              = admissions_.size();
    for (const Slot& slot : models_) {
        if (slot.state == ModelState::Loaded) {
            ++out.models_loaded;
        } else if (slot.state == ModelState::Sleeping) {
            ++out.models_sleeping;
        } else if (slot.state == ModelState::Loading) {
            ++out.models_loading;
        }
        if (slot.load_attempt) { out.waiting_requests += slot.load_attempt->interested; }
    }
    for (const ActiveLoadReservation& res : active_loads_) {
        for (const auto& [dev, bytes] : res.peak_device_bytes) {
            out.reserved_vram_bytes[dev] = sat_add(out.reserved_vram_bytes[dev], bytes);
        }
        out.reserved_ram_bytes    = sat_add(out.reserved_ram_bytes, res.peak_ram_bytes);
        out.reserved_pinned_bytes = sat_add(out.reserved_pinned_bytes, res.peak_pinned_bytes);
    }
    if (drain_reservation_) {
        for (const auto& [dev, bytes] : drain_reservation_->reserved_device_bytes) {
            out.reserved_vram_bytes[dev] = sat_add(out.reserved_vram_bytes[dev], bytes);
        }
        out.reserved_ram_bytes =
            sat_add(out.reserved_ram_bytes, drain_reservation_->reserved_ram_bytes);
        out.reserved_pinned_bytes =
            sat_add(out.reserved_pinned_bytes, drain_reservation_->reserved_pinned_bytes);
    }
    out.swap_duration_seconds          = swap_duration_hist_;
    out.admission_wait_seconds         = admission_wait_hist_;
    out.estimation_overestimate_bytes  = estimation_over_hist_;
    out.estimation_underestimate_bytes = estimation_under_hist_;
    return out;
}

AdmissionPlanPreview ModelRegistry::plan(std::string_view model) const {
    struct PureVictimSnapshot {
        std::size_t index = 0;
        std::string id;
        ModelState state  = ModelState::Unloaded;
        bool held         = false;
        bool busy         = false;
        bool suspendable  = false;
        Clock::time_point last_used{};
        ninfer::TransitionMemoryEstimate sleep_trans;
        ninfer::TransitionMemoryEstimate unload_trans;
        std::vector<ninfer::DeviceMemoryCeiling> guaranteed_device_peaks;
        std::uint64_t guaranteed_ram_peak    = 0;
        std::uint64_t guaranteed_pinned_peak = 0;
        ninfer::CurrentBackingSnapshot backing;
        std::uint64_t model_dev_hr = 0;
        std::uint64_t model_ram_hr = 0;
    };

    std::size_t target_index = 0;
    ModelDefinition target_def;
    ModelState target_state = ModelState::Unloaded;
    bool target_waking      = false;
    std::optional<ninfer::TransitionMemoryEstimate> wake_trans;
    std::optional<ninfer::LoadMemoryEstimate> cached_est;
    std::string cached_key;
    std::vector<ninfer::DeviceMemoryCeiling> target_guaranteed_devs;
    ninfer::CurrentBackingSnapshot target_backing;
    {
        std::lock_guard lock(mutex_);
        target_index = require_locked(model);
        const Slot& s = models_[target_index];
        target_def    = s.definition;
        target_state  = s.state;
        target_waking = (s.state == ModelState::Sleeping && s.service != nullptr);
        if (target_waking) {
            wake_trans             = s.service->wake_transition();
            target_guaranteed_devs = s.guaranteed_device_peaks;
            target_backing         = s.service->current_backing();
        } else {
            cached_est = s.last_estimate;
            cached_key = s.estimate_cache_key;
        }
    }

    AdmissionPlanPreview preview;
    preview.model = target_def.id;

    if (target_state == ModelState::Loaded) {
        preview.fits           = true;
        preview.already_loaded = true;
        return preview;
    }

    // Estimate outside the registry lock when no cached estimate matches.
    std::optional<ninfer::LoadMemoryEstimate> cold_est;
    if (!target_waking && memory_routing_active()) {
        const std::string key = compute_estimate_cache_key(target_def);
        if (cached_est && cached_key == key) {
            cold_est = *cached_est;
        } else {
            cold_est = memory_hooks_.estimator(target_def, cold_estimate_budget());
        }
    }

    // Capture an immutable snapshot of all slots, budgets, and candidate demands under mutex_.
    std::vector<ninfer::runtime::DeviceMemoryDemand> dev_demands;
    ninfer::runtime::HostMemoryFootprint host_demand;
    std::uint64_t self_dev_hr = 0;
    std::uint64_t self_ram_hr = 0;
    std::vector<int> devices;
    std::vector<PureVictimSnapshot> victims;
    std::size_t loaded_count = 0;
    SystemMemorySample sample;

    {
        std::lock_guard lock(mutex_);
        if (cold_est) {
            peak_observations_.apply(*cold_est);
            for (const auto& d : cold_est->devices) {
                dev_demands.push_back({.device = d.device, .additional_peak_bytes = d.peak_bytes});
            }
            host_demand = {.ram_bytes    = cold_est->host.peak_ram_bytes,
                           .pinned_bytes = cold_est->host.peak_pinned_bytes};
            if (cold_est->resolved_options.kv_capacity.mode == ninfer::KvCapacityMode::Automatic) {
                self_dev_hr = cold_est->resolved_options.kv_capacity.automatic_headroom_bytes;
            }
            self_ram_hr = explicit_model_ram_headroom(cold_est->resolved_options);
        } else if (wake_trans) {
            std::map<int, std::uint64_t> wake_dev;
            for (const auto& d : wake_trans->additional_peak_devices) {
                wake_dev[d.device] = std::max(wake_dev[d.device], d.budget_bytes);
            }
            for (const auto& peak : target_guaranteed_devs) {
                const std::uint64_t backed = device_bytes_for(target_backing.devices, peak.device);
                wake_dev[peak.device]      = std::max(
                    wake_dev[peak.device],
                    ninfer::runtime::unbacked_commitment_bytes(peak.budget_bytes, backed));
            }
            for (const auto& [dev, bytes] : wake_dev) {
                dev_demands.push_back({.device = dev, .additional_peak_bytes = bytes});
            }
            host_demand = {.ram_bytes    = wake_trans->additional_peak_ram_bytes,
                           .pinned_bytes = wake_trans->additional_peak_pinned_bytes};
            self_ram_hr = explicit_model_ram_headroom(target_def.options);
        }

        std::set<int> dev_set;
        for (const int d : all_tracked_devices_locked()) { dev_set.insert(d); }
        for (const auto& d : dev_demands) { dev_set.insert(d.device); }
        devices.assign(dev_set.begin(), dev_set.end());

        loaded_count = loaded_count_locked();
        for (std::size_t i = 0; i < models_.size(); ++i) {
            const Slot& slot = models_[i];
            if (!slot.service ||
                (slot.state != ModelState::Loaded && slot.state != ModelState::Sleeping)) {
                continue;
            }
            PureVictimSnapshot v;
            v.index                   = i;
            v.id                      = slot.definition.id;
            v.state                   = slot.state;
            v.held                    = slot.held;
            v.busy                    = slot.requests != 0;
            v.suspendable             = slot.service->suspendable();
            v.last_used               = slot.last_used;
            v.sleep_trans             = slot.service->sleep_transition();
            v.unload_trans            = slot.service->unload_transition();
            v.guaranteed_device_peaks = slot.guaranteed_device_peaks;
            v.backing                 = slot.service->current_backing();
            v.guaranteed_ram_peak     = adjusted_guaranteed_host_peak(
                slot.guaranteed_ram_peak, slot.guaranteed_host_kv_bytes, v.backing);
            v.guaranteed_pinned_peak = adjusted_guaranteed_host_peak(
                slot.guaranteed_pinned_peak, slot.guaranteed_host_kv_bytes, v.backing);
            v.model_dev_hr =
                slot.definition.options.kv_capacity.mode == ninfer::KvCapacityMode::Automatic
                    ? slot.definition.options.kv_capacity.automatic_headroom_bytes
                    : 0ULL;
            v.model_ram_hr = explicit_model_ram_headroom(slot.definition.options);
            victims.push_back(std::move(v));
        }

        if (memory_routing_active()) { sample = memory_hooks_.probe(devices); }
    }

    // Legacy count-only mode preview.
    if (!memory_routing_active()) {
        if (policy_.models_max == 0 || loaded_count < policy_.models_max) {
            preview.fits = true;
            return preview;
        }
        // Pick LRU loaded victim.
        const PureVictimSnapshot* lru = nullptr;
        for (const auto& v : victims) {
            if (v.index == target_index || v.state != ModelState::Loaded) { continue; }
            if (!lru || v.last_used < lru->last_used) { lru = &v; }
        }
        if (lru != nullptr) {
            preview.fits              = true;
            preview.requires_eviction = true;
            preview.actions.push_back(
                {.model  = lru->id,
                 .action = lru->busy ? "drain" : (lru->suspendable ? "suspend" : "unload")});
        }
        return preview;
    }

    // Pure read-only simulation of admission and victim selection.
    std::set<std::size_t> removed;
    std::set<std::size_t> suspended_sim;
    std::map<int, std::optional<std::uint64_t>> sim_free_dev = sample.device_free_bytes;
    std::optional<std::uint64_t> sim_free_ram                = sample.host_ram_free_bytes;
    std::optional<std::uint64_t> sim_free_pin                = sample.host_pinned_free_bytes;
    std::size_t sim_loaded                                   = loaded_count;

    const auto evaluate = [&](std::vector<ninfer::runtime::DeviceAdmissionBudget>& dev_b,
                              ninfer::runtime::HostAdmissionBudget& host_b)
        -> ninfer::runtime::MemoryAdmissionResult {
        std::map<int, std::uint64_t> pending_dev;
        std::map<int, std::uint64_t> max_dev_hr;
        std::uint64_t pending_ram = 0;
        std::uint64_t pending_pin = 0;
        std::uint64_t max_ram_hr  = self_ram_hr;
        for (const auto& d : dev_demands) {
            max_dev_hr[d.device] = std::max(max_dev_hr[d.device], self_dev_hr);
        }
        for (const auto& v : victims) {
            if (removed.count(v.index)) { continue; }
            const bool is_loaded =
                v.state == ModelState::Loaded && !suspended_sim.count(v.index);
            for (const auto& peak : v.guaranteed_device_peaks) {
                if (is_loaded) {
                    const std::uint64_t backed = device_bytes_for(v.backing.devices, peak.device);
                    pending_dev[peak.device]   = sat_add(
                        pending_dev[peak.device],
                        ninfer::runtime::unbacked_commitment_bytes(peak.budget_bytes, backed));
                }
                max_dev_hr[peak.device] = std::max(max_dev_hr[peak.device], v.model_dev_hr);
            }
            if (!suspended_sim.count(v.index)) {
                pending_ram = sat_add(
                    pending_ram,
                    ninfer::runtime::unbacked_commitment_bytes(v.guaranteed_ram_peak,
                                                               v.backing.ram_bytes));
                pending_pin = sat_add(
                    pending_pin,
                    ninfer::runtime::unbacked_commitment_bytes(v.guaranteed_pinned_peak,
                                                               v.backing.pinned_bytes));
            }
            max_ram_hr = std::max(max_ram_hr, v.model_ram_hr);
        }
        dev_b.clear();
        for (const int dev : devices) {
            std::optional<std::uint64_t> free_b;
            if (const auto it = sim_free_dev.find(dev); it != sim_free_dev.end()) {
                free_b = it->second;
            }
            dev_b.push_back(
                {.device                 = dev,
                 .live_free_bytes        = free_b,
                 .pending_unbacked_bytes = pending_dev[dev],
                 .headroom_bytes         = ninfer::runtime::effective_headroom_bytes(
                     policy_.vram_reserve_bytes,
                     ninfer::runtime::kDefaultRouterDeviceHeadroomBytes, max_dev_hr[dev])});
        }
        host_b = {.live_free_ram_bytes = sim_free_ram,
                  .pending_unbacked    = {.ram_bytes    = pending_ram,
                                          .pinned_bytes = std::min(pending_pin, pending_ram)},
                  .headroom_bytes      = ninfer::runtime::effective_headroom_bytes(
                      policy_.ram_reserve_bytes,
                      ninfer::runtime::kDefaultRouterHostHeadroomBytes, max_ram_hr),
                  .pin_limit_bytes     = sim_free_pin,
                  .allow_unknown_ram   = false};
        return ninfer::runtime::assess_memory_admission(dev_b, host_b, dev_demands, host_demand);
    };

    std::vector<ninfer::runtime::DeviceAdmissionBudget> dev_b;
    ninfer::runtime::HostAdmissionBudget host_b;
    ninfer::runtime::MemoryAdmissionResult res = evaluate(dev_b, host_b);

    while (!res.admitted() || (policy_.models_max != 0 && sim_loaded >= policy_.models_max)) {
        // Compute deficits.
        std::map<int, std::uint64_t> dev_deficits;
        for (const auto& d : dev_demands) {
            const auto it = std::find_if(dev_b.begin(), dev_b.end(),
                                         [&](const auto& b) { return b.device == d.device; });
            const std::uint64_t usable =
                it != dev_b.end() ? ninfer::runtime::usable_device_bytes(*it).value_or(0ULL) : 0ULL;
            if (d.additional_peak_bytes > usable) {
                dev_deficits[d.device] = d.additional_peak_bytes - usable;
            }
        }
        const std::uint64_t usable_ram =
            ninfer::runtime::usable_host_ram_bytes(host_b).value_or(0ULL);
        const std::uint64_t ram_def =
            host_demand.ram_bytes > usable_ram ? host_demand.ram_bytes - usable_ram : 0ULL;
        const auto usable_pin = ninfer::runtime::usable_host_pinned_bytes(host_b);
        const std::uint64_t pin_def =
            (usable_pin && host_demand.pinned_bytes > *usable_pin)
                ? host_demand.pinned_bytes - *usable_pin
                : 0ULL;
        const bool count_def = policy_.models_max != 0 && sim_loaded >= policy_.models_max;

        const auto v_reduces = [&](const PureVictimSnapshot& v) -> bool {
            if (v.state == ModelState::Loaded && !suspended_sim.count(v.index) && count_def) {
                return true;
            }
            for (const auto& [dev, def] : dev_deficits) {
                if (def > 0 && device_bytes_for(v.unload_trans.released_devices, dev) > 0) {
                    return true;
                }
            }
            if (ram_def > 0 && v.unload_trans.released_ram_bytes > 0) { return true; }
            if (pin_def > 0 && v.unload_trans.released_pinned_bytes > 0) { return true; }
            if (ram_def > 0 && v.model_ram_hr >= host_b.headroom_bytes &&
                host_b.headroom_bytes >
                    ninfer::runtime::effective_headroom_bytes(
                        policy_.ram_reserve_bytes,
                        ninfer::runtime::kDefaultRouterHostHeadroomBytes, self_ram_hr)) {
                return true;
            }
            const std::uint64_t self_dev_floor = ninfer::runtime::effective_headroom_bytes(
                policy_.vram_reserve_bytes, ninfer::runtime::kDefaultRouterDeviceHeadroomBytes,
                self_dev_hr);
            if (v.model_dev_hr > 0) {
                for (const auto& [dev, def] : dev_deficits) {
                    if (def == 0) { continue; }
                    const auto b_it = std::find_if(dev_b.begin(), dev_b.end(),
                                                   [dev](const auto& b) { return b.device == dev; });
                    if (b_it != dev_b.end() && v.model_dev_hr >= b_it->headroom_bytes &&
                        b_it->headroom_bytes > self_dev_floor) {
                        return true;
                    }
                }
            }
            return false;
        };

        // Pick LRU eligible sleeping victim first, then LRU idle loaded, then LRU busy loaded.
        const PureVictimSnapshot* chosen = nullptr;
        for (int pass = 0; pass < 3 && chosen == nullptr; ++pass) {
            for (const auto& v : victims) {
                if (v.index == target_index || removed.count(v.index)) { continue; }
                const bool is_sleeping =
                    v.state == ModelState::Sleeping || suspended_sim.count(v.index) > 0;
                if (pass == 0 && (!is_sleeping || v.held || v.busy)) { continue; }
                if (pass == 1 && (is_sleeping || v.busy)) { continue; }
                if (pass == 2 && (is_sleeping || !v.busy)) { continue; }
                if (!v_reduces(v)) { continue; }
                if (!chosen || v.last_used < chosen->last_used) { chosen = &v; }
            }
        }
        if (chosen == nullptr) { break; }

        const bool is_sleeping =
            chosen->state == ModelState::Sleeping || suspended_sim.count(chosen->index) > 0;
        bool do_suspend = false;
        if (!is_sleeping && chosen->suspendable && ram_def == 0 && pin_def == 0) {
            const ninfer::runtime::HostMemoryFootprint combined_host{
                .ram_bytes = sat_add(host_demand.ram_bytes,
                                     chosen->sleep_trans.additional_peak_ram_bytes),
                .pinned_bytes = sat_add(host_demand.pinned_bytes,
                                        chosen->sleep_trans.additional_peak_pinned_bytes)};
            if (ninfer::runtime::assess_host_admission(host_b, combined_host).admitted()) {
                do_suspend = true;
            }
        }

        preview.requires_eviction = true;
        if (do_suspend) {
            preview.actions.push_back(
                {.model = chosen->id, .action = chosen->busy ? "drain" : "suspend"});
            suspended_sim.insert(chosen->index);
            if (sim_loaded > 0) { --sim_loaded; }
            for (const auto& r : chosen->sleep_trans.released_devices) {
                if (sim_free_dev[r.device].has_value()) {
                    *sim_free_dev[r.device] = sat_add(*sim_free_dev[r.device], r.budget_bytes);
                }
            }
            if (sim_free_ram.has_value()) {
                *sim_free_ram = *sim_free_ram > chosen->sleep_trans.additional_peak_ram_bytes
                                    ? *sim_free_ram - chosen->sleep_trans.additional_peak_ram_bytes
                                    : 0ULL;
            }
            if (sim_free_pin.has_value()) {
                *sim_free_pin =
                    *sim_free_pin > chosen->sleep_trans.additional_peak_pinned_bytes
                        ? *sim_free_pin - chosen->sleep_trans.additional_peak_pinned_bytes
                        : 0ULL;
            }
        } else {
            preview.actions.push_back(
                {.model = chosen->id, .action = chosen->busy ? "drain" : "unload"});
            removed.insert(chosen->index);
            if (!is_sleeping && sim_loaded > 0) { --sim_loaded; }
            for (const auto& r : chosen->unload_trans.released_devices) {
                if (sim_free_dev[r.device].has_value()) {
                    *sim_free_dev[r.device] = sat_add(*sim_free_dev[r.device], r.budget_bytes);
                }
            }
            if (sim_free_ram.has_value()) {
                *sim_free_ram = sat_add(*sim_free_ram, chosen->unload_trans.released_ram_bytes);
            }
            if (sim_free_pin.has_value()) {
                *sim_free_pin = sat_add(*sim_free_pin, chosen->unload_trans.released_pinned_bytes);
            }
        }
        res = evaluate(dev_b, host_b);
    }

    preview.fits = res.admitted() && (policy_.models_max == 0 || sim_loaded < policy_.models_max);
    for (const auto& b : dev_b) {
        const std::uint64_t usable = ninfer::runtime::usable_device_bytes(b).value_or(0ULL);
        const auto d_it = std::find_if(dev_demands.begin(), dev_demands.end(),
                                       [&](const auto& d) { return d.device == b.device; });
        const std::uint64_t need = d_it != dev_demands.end() ? d_it->additional_peak_bytes : 0ULL;
        preview.remaining_vram_bytes[b.device] = usable > need ? usable - need : 0ULL;
    }
    if (const auto u_ram = ninfer::runtime::usable_host_ram_bytes(host_b)) {
        preview.remaining_ram_bytes =
            *u_ram > host_demand.ram_bytes ? *u_ram - host_demand.ram_bytes : 0ULL;
    }
    if (const auto u_pin = ninfer::runtime::usable_host_pinned_bytes(host_b)) {
        preview.remaining_pinned_bytes =
            *u_pin > host_demand.pinned_bytes ? *u_pin - host_demand.pinned_bytes : 0ULL;
    }
    if (!preview.fits) {
        preview.blocked_resource =
            res.failure == ninfer::runtime::MemoryAdmissionFailure::Vram          ? "vram"
            : res.failure == ninfer::runtime::MemoryAdmissionFailure::PinnedMemory ? "pinned_memory"
                                                                                   : "ram";
        preview.blocked_missing_bytes =
            res.required_bytes > res.available_bytes ? res.required_bytes - res.available_bytes : 0ULL;
    }
    return preview;
}

std::uint64_t ModelRegistry::events(std::uint64_t cursor, std::chrono::milliseconds wait,
                                    std::vector<ModelEvent>& out) {
    std::unique_lock lock(mutex_);
    const auto next = [&] { return first_event_ + events_.size(); };
    if (cursor == 0) { cursor = next(); }
    if (cursor >= next() && !stopping_) {
        changed_.wait_for(lock, wait, [&] { return stopping_ || cursor < next(); });
    }
    if (cursor < first_event_) { cursor = first_event_; }
    for (std::uint64_t position = cursor; position < next(); ++position) {
        out.push_back(events_[static_cast<std::size_t>(position - first_event_)]);
    }
    return next();
}

void ModelRegistry::events(EventCursor& cursor, std::chrono::milliseconds wait,
                           std::vector<ModelEvent>& out) {
    const auto drain = [&](std::uint64_t& seen_state_gen, bool& stopping_now) -> bool {
        const std::size_t before = out.size();
        {
            std::lock_guard lock(mutex_);
            stopping_now                    = stopping_;
            const std::uint64_t next_state  = first_event_ + events_.size();
            if (cursor.state == 0) { cursor.state = next_state; }
            if (cursor.state < first_event_) { cursor.state = first_event_; }
            for (std::uint64_t pos = cursor.state; pos < next_state; ++pos) {
                out.push_back(events_[static_cast<std::size_t>(pos - first_event_)]);
            }
            cursor.state = next_state;
            {
                std::lock_guard p_lock(progress_channel_.mutex);
                seen_state_gen = progress_channel_.state_generation;
            }
        }
        {
            std::lock_guard p_lock(progress_channel_.mutex);
            stopping_now                 = stopping_now || progress_channel_.stopping;
            const std::uint64_t next_prog =
                progress_channel_.first_seq + progress_channel_.events.size();
            if (cursor.progress == 0) { cursor.progress = next_prog; }
            if (cursor.progress < progress_channel_.first_seq) {
                cursor.progress = progress_channel_.first_seq;
            }
            for (std::uint64_t pos = cursor.progress; pos < next_prog; ++pos) {
                out.push_back(progress_channel_.events[static_cast<std::size_t>(
                    pos - progress_channel_.first_seq)]);
            }
            cursor.progress = next_prog;
        }
        return out.size() > before;
    };

    std::uint64_t seen_state_gen = 0;
    bool stopping_now            = false;
    if (drain(seen_state_gen, stopping_now) || stopping_now || wait.count() <= 0) { return; }
    {
        std::unique_lock p_lock(progress_channel_.mutex);
        progress_channel_.cv.wait_for(p_lock, wait, [&] {
            return progress_channel_.stopping ||
                   progress_channel_.state_generation != seen_state_gen ||
                   cursor.progress < progress_channel_.first_seq + progress_channel_.events.size();
        });
    }
    (void)drain(seen_state_gen, stopping_now);
}

void ModelRegistry::for_each_service(
    const std::function<void(const std::string&, GenerationService&)>& visit) {
    std::vector<Lease> observed;
    {
        std::lock_guard lock(mutex_);
        observed.reserve(models_.size());
        for (std::size_t index = 0; index < models_.size(); ++index) {
            Slot& slot = models_[index];
            if (slot.service &&
                (slot.state == ModelState::Loaded || slot.state == ModelState::Sleeping)) {
                ++slot.leases;
                observed.push_back(Lease(*this, index, false));
            }
        }
    }
    for (Lease& lease : observed) {
        visit(lease.instance(), lease.service());
        lease = {};
    }
}

void ModelRegistry::load_startup_models() {
    std::vector<std::pair<std::size_t, ModelDefinition>> startup;
    {
        std::lock_guard lock(mutex_);
        for (std::size_t i = 0; i < models_.size(); ++i) {
            const Slot& slot = models_[i];
            if (!router_ || slot.definition.load_on_startup) {
                startup.push_back({i, slot.definition});
            }
        }
    }
    if (!router_) {
        // Load each copy by its exact id. A request can route to another copy.
        for (const auto& [_, def] : startup) { load(def.id); }
        return;
    }
    if (policy_.models_max != 0 && startup.size() > policy_.models_max) {
        throw ModelInsufficientMemory("the preset requests " + std::to_string(startup.size()) +
                                      " startup models but --models-max permits only " +
                                      std::to_string(policy_.models_max));
    }
    // Pre-check that the whole startup group fits together before loading the first model.
    if (memory_routing_active() && !startup.empty()) {
        struct StartupItem {
            std::map<int, std::uint64_t> steady_dev;
            std::map<int, std::uint64_t> peak_dev;
            std::set<int> gpu_set;
            std::uint64_t steady_ram = 0;
            std::uint64_t peak_ram   = 0;
            std::uint64_t steady_pin = 0;
            std::uint64_t peak_pin   = 0;
        };
        std::vector<StartupItem> items;
        items.reserve(startup.size());
        std::map<int, std::uint64_t> max_dev_model_hr;
        std::uint64_t max_ram_model_hr = 0;
        std::set<int> all_devs;

        for (const auto& [_, def] : startup) {
            auto est = memory_hooks_.estimator(def, cold_estimate_budget());
            peak_observations_.apply(est);
            const std::uint64_t model_dev_hr =
                def.options.kv_capacity.mode == ninfer::KvCapacityMode::Automatic
                    ? def.options.kv_capacity.automatic_headroom_bytes
                    : 0ULL;
            max_ram_model_hr =
                std::max<std::uint64_t>(max_ram_model_hr, explicit_model_ram_headroom(def.options));
            StartupItem item;
            for (const auto& d : est.devices) {
                all_devs.insert(d.device);
                max_dev_model_hr[d.device] = std::max(max_dev_model_hr[d.device], model_dev_hr);
                const std::uint64_t steady = d.steady_bytes > 0 ? d.steady_bytes : d.peak_bytes;
                item.steady_dev[d.device]  = steady;
                item.peak_dev[d.device]    = std::max(steady, d.peak_bytes);
                if (item.peak_dev[d.device] > 0) { item.gpu_set.insert(d.device); }
            }
            const std::uint64_t min_peak_ram =
                est.host.peak_ram_bytes > est.host.elastic_ram_bytes
                    ? est.host.peak_ram_bytes - est.host.elastic_ram_bytes
                    : 0ULL;
            const std::uint64_t raw_steady_ram = est.host.steady_ram_bytes > 0
                                                     ? est.host.steady_ram_bytes
                                                     : est.host.peak_ram_bytes;
            const std::uint64_t min_steady_ram =
                raw_steady_ram > est.host.elastic_ram_bytes
                    ? raw_steady_ram - est.host.elastic_ram_bytes
                    : 0ULL;
            const std::uint64_t min_peak_pin =
                est.host.peak_pinned_bytes > est.host.elastic_pinned_bytes
                    ? est.host.peak_pinned_bytes - est.host.elastic_pinned_bytes
                    : 0ULL;
            const std::uint64_t raw_steady_pin = est.host.steady_pinned_bytes > 0
                                                     ? est.host.steady_pinned_bytes
                                                     : est.host.peak_pinned_bytes;
            const std::uint64_t min_steady_pin =
                raw_steady_pin > est.host.elastic_pinned_bytes
                    ? raw_steady_pin - est.host.elastic_pinned_bytes
                    : 0ULL;
            item.steady_ram = min_steady_ram;
            item.peak_ram   = std::max(min_steady_ram, min_peak_ram);
            item.steady_pin = min_steady_pin;
            item.peak_pin   = std::max(min_steady_pin, min_peak_pin);
            items.push_back(std::move(item));
        }

        std::uint64_t peak_ram    = 0;
        std::uint64_t peak_pinned = 0;
        std::map<int, std::uint64_t> peak_dev;

        if (!concurrent_loading_enabled()) {
            // Sequential startup in preset order: peak at step i is earlier models' steady bytes
            // plus model i's load peak.
            std::map<int, std::uint64_t> accum_dev;
            std::uint64_t accum_ram = 0;
            std::uint64_t accum_pin = 0;
            for (const StartupItem& item : items) {
                for (const int dev : all_devs) {
                    const auto p_it = item.peak_dev.find(dev);
                    const auto s_it = item.steady_dev.find(dev);
                    const std::uint64_t p = p_it != item.peak_dev.end() ? p_it->second : 0ULL;
                    const std::uint64_t s = s_it != item.steady_dev.end() ? s_it->second : 0ULL;
                    peak_dev[dev] = std::max(peak_dev[dev], sat_add(accum_dev[dev], p));
                    accum_dev[dev] = sat_add(accum_dev[dev], s);
                }
                peak_ram    = std::max(peak_ram, sat_add(accum_ram, item.peak_ram));
                peak_pinned = std::max(peak_pinned, sat_add(accum_pin, item.peak_pin));
                accum_ram   = sat_add(accum_ram, item.steady_ram);
                accum_pin   = sat_add(accum_pin, item.steady_pin);
            }
        } else {
            std::map<int, std::uint64_t> steady_dev;
            std::map<int, std::vector<std::uint64_t>> dev_transients;
            std::uint64_t steady_ram    = 0;
            std::uint64_t steady_pinned = 0;
            std::vector<std::uint64_t> ram_transients;
            std::vector<std::uint64_t> pin_transients;
            for (const StartupItem& item : items) {
                for (const auto& [dev, s] : item.steady_dev) {
                    steady_dev[dev] = sat_add(steady_dev[dev], s);
                    const std::uint64_t p = item.peak_dev.at(dev);
                    dev_transients[dev].push_back(p > s ? p - s : 0ULL);
                }
                steady_ram    = sat_add(steady_ram, item.steady_ram);
                steady_pinned = sat_add(steady_pinned, item.steady_pin);
                ram_transients.push_back(
                    item.peak_ram > item.steady_ram ? item.peak_ram - item.steady_ram : 0ULL);
                pin_transients.push_back(
                    item.peak_pin > item.steady_pin ? item.peak_pin - item.steady_pin : 0ULL);
            }
            const auto sum_top_k = [](std::vector<std::uint64_t> vals, std::size_t k) {
                std::sort(vals.begin(), vals.end(), std::greater<std::uint64_t>());
                std::uint64_t total = 0;
                for (std::size_t i = 0; i < std::min(k, vals.size()); ++i) {
                    total = sat_add(total, vals[i]);
                }
                return total;
            };
            if (policy_.load_concurrency_auto) {
                // Auto mode only overlaps models with pairwise disjoint GPU sets. Find the maximum
                // simultaneous host transient sum over any pairwise-disjoint subset.
                const auto max_disjoint_transient =
                    [&](const std::vector<std::uint64_t>& trans) -> std::uint64_t {
                    std::uint64_t best = 0;
                    const std::size_t n = items.size();
                    std::set<int> used_gpus;
                    const auto dfs = [&](auto& self_dfs, std::size_t idx, std::uint64_t cur) -> void {
                        if (cur > best) { best = cur; }
                        if (idx == n) { return; }
                        // Branch 1: skip idx.
                        self_dfs(self_dfs, idx + 1, cur);
                        // Branch 2: include idx if its GPUs are disjoint from used_gpus.
                        if (trans[idx] == 0) { return; }
                        for (const int g : items[idx].gpu_set) {
                            if (used_gpus.count(g)) { return; }
                        }
                        for (const int g : items[idx].gpu_set) { used_gpus.insert(g); }
                        self_dfs(self_dfs, idx + 1, sat_add(cur, trans[idx]));
                        for (const int g : items[idx].gpu_set) { used_gpus.erase(g); }
                    };
                    if (n <= 20) {
                        dfs(dfs, 0, 0);
                    } else {
                        // Conservative fallback for very large startup groups.
                        best = sum_top_k(trans, std::max<std::size_t>(1, all_devs.size()));
                    }
                    return best;
                };
                peak_ram    = sat_add(steady_ram, max_disjoint_transient(ram_transients));
                peak_pinned = sat_add(steady_pinned, max_disjoint_transient(pin_transients));
                for (const int dev : all_devs) {
                    peak_dev[dev] = sat_add(steady_dev[dev], sum_top_k(dev_transients[dev], 1));
                }
            } else {
                const std::size_t k = std::min<std::size_t>(policy_.load_concurrency, items.size());
                peak_ram            = sat_add(steady_ram, sum_top_k(ram_transients, k));
                peak_pinned         = sat_add(steady_pinned, sum_top_k(pin_transients, k));
                for (const int dev : all_devs) {
                    peak_dev[dev] = sat_add(steady_dev[dev], sum_top_k(dev_transients[dev], k));
                }
            }
        }
        const std::vector<int> dev_list(all_devs.begin(), all_devs.end());
        const SystemMemorySample sample = memory_hooks_.probe(dev_list);
        std::vector<ninfer::runtime::DeviceAdmissionBudget> dev_budgets;
        std::vector<ninfer::runtime::DeviceMemoryDemand> dev_demands;
        for (const int dev : dev_list) {
            std::optional<std::uint64_t> free_bytes;
            if (const auto it = sample.device_free_bytes.find(dev);
                it != sample.device_free_bytes.end()) {
                free_bytes = it->second;
            }
            const std::uint64_t dev_hr = ninfer::runtime::effective_headroom_bytes(
                policy_.vram_reserve_bytes, ninfer::runtime::kDefaultRouterDeviceHeadroomBytes,
                max_dev_model_hr[dev]);
            dev_budgets.push_back({.device = dev, .live_free_bytes = free_bytes, .headroom_bytes = dev_hr});
            dev_demands.push_back({.device = dev, .additional_peak_bytes = peak_dev[dev]});
        }
        const std::uint64_t ram_hr = ninfer::runtime::effective_headroom_bytes(
            policy_.ram_reserve_bytes, ninfer::runtime::kDefaultRouterHostHeadroomBytes,
            max_ram_model_hr);
        const ninfer::runtime::HostAdmissionBudget host_budget{
            .live_free_ram_bytes = sample.host_ram_free_bytes,
            .headroom_bytes      = ram_hr,
            .pin_limit_bytes     = sample.host_pinned_free_bytes,
            .allow_unknown_ram   = false,
        };
        const auto check = ninfer::runtime::assess_memory_admission(
            dev_budgets, host_budget, dev_demands, {peak_ram, peak_pinned});
        if (!check.admitted()) {
            throw ModelInsufficientMemory(format_refusal("startup group", check, {}));
        }
    }

    // Protect startup group members from blocking each other's elastic host admission while
    // startup holds their request leases until the whole group finishes loading.
    struct StartupProtectionGuard {
        ModelRegistry& reg;
        explicit StartupProtectionGuard(ModelRegistry& r,
                                        const std::vector<std::pair<std::size_t, ModelDefinition>>& s)
            : reg(r) {
            std::lock_guard lock(reg.mutex_);
            for (const auto& [idx, _] : s) { reg.startup_protected_.insert(idx); }
        }
        ~StartupProtectionGuard() {
            std::lock_guard lock(reg.mutex_);
            reg.startup_protected_.clear();
        }
    } startup_guard(*this, startup);

    // Keep earlier models out of idle expiry until the last warmup finishes.
    std::vector<Lease> group;
    group.reserve(startup.size());
    const auto cleanup_group = [&] {
        std::vector<std::string> loaded;
        loaded.reserve(group.size());
        for (const Lease& lease : group) {
            if (lease) { loaded.push_back(lease.instance()); }
        }
        group.clear();
        for (const std::string& id : loaded) {
            try {
                unload(id);
            } catch (...) {}
        }
    };
    if (concurrent_loading_enabled() && startup.size() > 1) {
        group.resize(startup.size());
        std::vector<std::exception_ptr> errors(startup.size());
        std::vector<std::thread> workers;
        workers.reserve(startup.size());
        for (std::size_t i = 0; i < startup.size(); ++i) {
            workers.emplace_back([&, i] {
                try {
                    group[i] = acquire(startup[i].second.id, true);
                } catch (...) { errors[i] = std::current_exception(); }
            });
        }
        for (std::thread& worker : workers) { worker.join(); }
        for (const std::exception_ptr& error : errors) {
            if (error) {
                cleanup_group();
                std::rethrow_exception(error);
            }
        }
        return;
    }
    try {
        for (const auto& [_, def] : startup) { group.push_back(acquire(def.id, true)); }
    } catch (...) {
        cleanup_group();
        throw;
    }
}

void ModelRegistry::idle_loop() {
    std::unique_lock lock(mutex_);
    while (!stopping_) {
        changed_.wait_for(lock, std::chrono::seconds(1));
        if (stopping_) { break; }
        const Clock::time_point now = Clock::now();
        for (std::size_t index = 0; index < models_.size(); ++index) {
            Slot& slot = models_[index];
            if (bulk_release_active_ > 0 || slot.requests != 0 || slot.load_attempt ||
                !active_loads_.empty() || eviction_owner_.has_value() ||
                drain_reservation_.has_value()) {
                continue;
            }
            const auto idle = now - slot.last_used;
            try {
                if (router_ && slot.state == ModelState::Loaded && slot.service->failed()) {
                    slot.failed = true;
                    slot.last_error =
                        "the model's Engine failed; it loads again on the next request";
                    eviction_owner_ = index;
                    (void)unload_locked(lock, index, "engine_failed");
                    eviction_owner_.reset();
                    changed_.notify_all();
                } else if ((slot.state == ModelState::Loaded ||
                            (slot.state == ModelState::Sleeping && !slot.held)) &&
                           policy_.unload_idle.count() > 0 && idle >= policy_.unload_idle) {
                    // An expired unload timer takes priority over sleep_idle so a denied sleep
                    // under tight RAM never blocks idle unloading (while preserving manual holds).
                    eviction_owner_ = index;
                    (void)unload_locked(lock, index, "idle");
                    eviction_owner_.reset();
                    changed_.notify_all();
                } else if (slot.state == ModelState::Loaded && policy_.sleep_idle.count() > 0 &&
                           idle >= policy_.sleep_idle) {
                    if (slot.service->suspendable()) {
                        if (host_allows_sleep_locked(index)) {
                            eviction_owner_ = index;
                            (void)put_to_sleep_locked(lock, index, false, "idle");
                            eviction_owner_.reset();
                            changed_.notify_all();
                        }
                    } else {
                        eviction_owner_ = index;
                        (void)unload_locked(lock, index, "idle", false);
                        eviction_owner_.reset();
                        changed_.notify_all();
                    }
                }
            } catch (...) {
                eviction_owner_.reset();
                changed_.notify_all();
                // A busy model stays as it is; the next pass looks again.
            }
        }
    }
}

ModelRegistry::Lease::Lease(ModelRegistry& owner, std::size_t index, bool use) noexcept
    : owner_(&owner), index_(index), use_(use) {}

ModelRegistry::Lease::~Lease() {
    if (owner_ != nullptr) { owner_->release(index_, use_); }
}

ModelRegistry::Lease::Lease(Lease&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), index_(other.index_), use_(other.use_) {}

ModelRegistry::Lease& ModelRegistry::Lease::operator=(Lease&& other) noexcept {
    if (this != &other) {
        if (owner_ != nullptr) { owner_->release(index_, use_); }
        owner_ = std::exchange(other.owner_, nullptr);
        index_ = other.index_;
        use_   = other.use_;
    }
    return *this;
}

GenerationService& ModelRegistry::Lease::service() const {
    if (owner_ == nullptr) { throw std::logic_error("empty model lease"); }
    // The lease keeps the slot loaded, so its service lives as long as the lease does.
    return owner_->models_[index_].service->service();
}

const std::string& ModelRegistry::Lease::model() const {
    if (owner_ == nullptr) { throw std::logic_error("empty model lease"); }
    const ModelDefinition& definition = owner_->models_[index_].definition;
    return definition.copy_of.empty() ? definition.id : definition.copy_of;
}

const std::string& ModelRegistry::Lease::instance() const {
    if (owner_ == nullptr) { throw std::logic_error("empty model lease"); }
    return owner_->models_[index_].definition.id;
}

std::string ModelRegistry::compute_estimate_cache_key(const ModelDefinition& def) {
    std::ostringstream key;
    const auto add_file = [&](const std::filesystem::path& p) {
        if (p.empty()) { return; }
        std::error_code ec;
        const auto canon = std::filesystem::weakly_canonical(p, ec);
        key << (ec ? p.string() : canon.string()) << '|';
        const auto sz = std::filesystem::file_size(p, ec);
        key << (ec ? 0ULL : static_cast<std::uint64_t>(sz)) << '|';
        const auto mtime = std::filesystem::last_write_time(p, ec);
        key << (ec ? 0LL : static_cast<long long>(mtime.time_since_epoch().count())) << ';';
    };
    add_file(def.options.artifact_path);
    add_file(def.options.ngram_table.path);
    add_file(def.options.context_cache.hybrid.persistent_file);
    add_file(def.options.loop_depth.adapter);
    add_file(def.options.speculative.draft_model);
    key << "dev=" << def.options.device << ";ctx=" << def.options.max_context
        << ";conc=" << def.options.max_concurrency
        << ";exp=" << static_cast<int>(def.options.expert_residency)
        << ";susp=" << (def.options.suspend.enabled ? 1 : 0) << ':'
        << static_cast<int>(def.options.suspend.weights) << ':'
        << static_cast<int>(def.options.suspend.snapshot_memory)
        << ";kv=" << static_cast<int>(def.options.kv_capacity.mode) << ':'
        << def.options.kv_capacity.automatic_headroom_bytes
        << ";hres=" << explicit_model_ram_headroom(def.options);
    return key.str();
}

void ModelRegistry::background_estimate_loop() {
    std::unique_lock lock(mutex_);
    for (;;) {
        if (stopping_) { return; }
        const auto foreground_busy = [&] {
            if (!startup_protected_.empty() || !admissions_.empty() || !active_loads_.empty() ||
                eviction_owner_.has_value()) {
                return true;
            }
            for (const Slot& s : models_) {
                if (s.state == ModelState::Loading || s.state == ModelState::Unloading ||
                    s.requests > 0) {
                    return true;
                }
            }
            return false;
        };
        if (foreground_busy()) {
            changed_.wait_for(lock, std::chrono::milliseconds(50));
            continue;
        }
        std::optional<std::size_t> target;
        std::string target_key;
        for (std::size_t i = 0; i < models_.size(); ++i) {
            const Slot& s = models_[i];
            if (!s.definition.copy_of.empty()) { continue; }
            const std::string k = compute_estimate_cache_key(s.definition);
            const bool cached_ok     = s.last_estimate && s.estimate_cache_key == k;
            const bool cached_failed = s.failed_estimate_cache_key == k;
            if (!cached_ok && !cached_failed) {
                target     = i;
                target_key = k;
                break;
            }
        }
        if (!target) {
            changed_.wait(lock, [&] { return stopping_; });
            return;
        }
        const ModelDefinition def = models_[*target].definition;
        lock.unlock();
        std::optional<ninfer::LoadMemoryEstimate> est;
        std::string error_text;
        try {
            est = memory_hooks_.estimator(def, cold_estimate_budget());
        } catch (const std::exception& err) {
            error_text = err.what();
        } catch (...) { error_text = "background estimation failed"; }
        lock.lock();
        if (stopping_) { return; }
        Slot& slot = models_[*target];
        if (compute_estimate_cache_key(slot.definition) != target_key) { continue; }
        if (est) {
            if (!slot.last_estimate || slot.estimate_cache_key != target_key) {
                peak_observations_.apply(*est);
                slot.last_estimate      = std::move(*est);
                slot.estimate_cache_key = target_key;
                slot.failed_estimate_cache_key.clear();
                publish_memory_locked(*target);
            }
        } else {
            // Record the failed key separately from last_estimate / estimate_cache_key so the
            // worker does not spin on a broken artifact while foreground load and plan() never
            // reuse a stale estimate for the failed inputs.
            slot.failed_estimate_cache_key = target_key;
            publish_memory_locked(*target, error_text);
        }
    }
}

} // namespace ninfer::serve
