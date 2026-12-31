#pragma once

// The models one server serves and their lifecycle: unloaded, loading, loaded (resident), sleeping
// (suspended: the Engine and its host caches are kept, its device memory is given back), and
// unloading. A request leases a loaded model for as long as it runs; a model with leases is never
// put to sleep or unloaded under it.
//
// The router queues one load or wake per model. The least recently used model without requests
// makes room for the first waiter when the router reaches `models_max`. Observers do not affect
// that choice. They finish before the model goes to sleep or unloads.
// When every loaded model has requests, a request that has waited `switch_after` for room drains the
// least recently used of those loaded at least `hold_min`: it takes no new requests (they wait as
// for a model that is not loaded), finishes the ones it runs, and then makes way. So a model under
// constant load does not keep the others out for the whole room timeout.
// Idle models go to sleep after `sleep_idle` and are unloaded after `unload_idle`. In router mode a
// model whose Engine failed Engine-wide is unloaded once its requests are gone, so the next request
// for it loads it again.
//
// A server of one model may run several copies of it on devices of their own (--copies): further
// definitions that name the first as `copy_of`. A request for the model then runs on the copy that
// choose_copy picks: the one that read the most of its conversation, unless it is busier than that
// saves.

#include "ninfer/startup.h"
#include "runtime/engine/load_estimate.h"
#include "runtime/engine/memory_budget.h"
#include "runtime/engine/peak_observations.h"
#include "serve/conversation_homes.h"
#include "serve/generation_service.h"
#include "serve/model_memory_report.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

namespace ninfer::serve {

enum class ModelState : std::uint8_t {
    Unloaded,
    Loading,
    Loaded,
    Sleeping,
    Unloading,
};

[[nodiscard]] const char* model_state_name(ModelState state) noexcept;

enum class ModelReleaseOutcome : std::uint8_t {
    Unloaded,
    Unloading,
    Sleeping,
    Held,
    Busy,
    Loading,
    NotLoaded,
    Failed,
};

[[nodiscard]] const char* model_release_outcome_name(ModelReleaseOutcome outcome) noexcept;
[[nodiscard]] const char* startup_phase_name(ninfer::StartupPhase phase) noexcept;

struct ModelReleaseResult {
    std::string model;
    ModelReleaseOutcome outcome = ModelReleaseOutcome::NotLoaded;
    std::string error;
};

struct BulkReleaseReport {
    std::vector<ModelReleaseResult> results;
    bool complete    = true;
    bool any_failed  = false;
    bool any_pending = false;
};

struct ModelDefinition {
    std::string id;
    std::vector<std::string> aliases;
    ServeOptions options;
    // The serve arguments the model was configured with, reported by GET /models.
    std::vector<std::string> arguments;
    bool load_on_startup = false;
    // The id of the model this is a further copy of; empty for a model of its own.
    std::string copy_of;
};

struct ModelStatusSnapshot {
    std::string id;
    std::vector<std::string> aliases;
    ModelState state = ModelState::Unloaded;
    std::vector<std::string> arguments;
    // The last load or wake failed; cleared by the next success.
    bool failed = false;
    std::string last_error;
    std::uint32_t leases = 0;
    // Callers that joined a queued or active load or wake.
    std::uint32_t load_waiters = 0;
    bool waiting_for_room = false;
    std::chrono::steady_clock::time_point last_used{};
    bool held = false;
    // Takes no new requests until it has made way for a waiting model.
    bool draining = false;
    std::string copy_of;
    // Memory observability (populated when memory-aware routing or live Engine stats apply).
    ModelMemoryReport memory;
    std::optional<ModelLoadingProgress> loading_progress;
    double last_load_seconds             = 0.0;
    double last_evict_seconds            = 0.0;
    std::string last_eviction_reason;
    // --max-context, which a load takes as it is.
    std::uint32_t max_context = 0;
};

struct RegistryPolicy {
    // Loaded models at once; zero means unbounded (used with memory_aware = true for auto).
    std::uint32_t models_max = 1;
    // When true, admit and evict models from estimated and live GPU VRAM and host RAM budgets.
    bool memory_aware = false;
    // Global router reserves (unset uses Engine defaults: 1 GiB per GPU, 3 GiB host RAM).
    std::optional<std::uint64_t> vram_reserve_bytes;
    std::optional<std::uint64_t> ram_reserve_bytes;
    // Maximum simultaneous model loads or wakes in memory-aware router mode (1 = sequential,
    // 0 with load_concurrency_auto = true overlaps loads targeting disjoint GPUs).
    std::uint32_t load_concurrency = 1;
    bool load_concurrency_auto     = false;
    bool autoload            = true;
    // Zero disables each idle transition.
    std::chrono::seconds sleep_idle{0};
    std::chrono::seconds unload_idle{0};
    // How long a request waits for a busy model to make room before it fails.
    std::chrono::seconds room_timeout{600};
    // How often a waiting request looks whether its client is still there.
    std::chrono::milliseconds client_poll{500};
    // How long a request waits for room before it drains a busy model; zero never drains one.
    std::chrono::seconds switch_after{30};
    // A model loaded or woken less than this long ago is not drained.
    std::chrono::seconds hold_min{60};
    // Optional single background worker that estimates catalog artifact metadata when idle.
    bool background_estimate = false;
};

// Live (or simulated, in tests) system free memory sample used by memory-aware routing.
struct SystemMemorySample {
    // Effective free VRAM per GPU ordinal (already clamped to Windows/WSL local budget).
    // Empty optional value means free VRAM on that GPU could not be determined.
    std::map<int, std::optional<std::uint64_t>> device_free_bytes;
    std::optional<std::uint64_t> host_ram_free_bytes;
    std::optional<std::uint64_t> host_pinned_free_bytes;
    bool os_vram_budget_unavailable = false;
};

struct RouterMetricsSnapshot {
    std::uint64_t loads_total                = 0;
    std::uint64_t wakes_total                = 0;
    std::uint64_t load_failures_total        = 0;
    std::uint64_t memory_shortages_total     = 0;
    std::uint64_t room_timeouts_total        = 0;
    std::uint64_t suspensions_total          = 0;
    std::uint64_t evictions_total            = 0;
    std::uint64_t oom_recoveries_total       = 0;
    std::uint64_t cancelled_admissions_total = 0;
    std::uint64_t models_loaded              = 0;
    std::uint64_t models_sleeping            = 0;
    std::uint64_t models_loading             = 0;
    std::uint64_t pending_loads              = 0;
    std::uint64_t waiting_requests           = 0;
    std::map<int, std::uint64_t> reserved_vram_bytes;
    std::uint64_t reserved_ram_bytes         = 0;
    std::uint64_t reserved_pinned_bytes      = 0;
    RouterHistogramSnapshot swap_duration_seconds;
    RouterHistogramSnapshot admission_wait_seconds;
    std::map<EstimationErrorKey, RouterHistogramSnapshot> estimation_overestimate_bytes;
    std::map<EstimationErrorKey, RouterHistogramSnapshot> estimation_underestimate_bytes;
};

struct AdmissionPlanAction {
    std::string model;
    std::string action; // "suspend", "unload", or "drain"
};

struct AdmissionPlanPreview {
    std::string model;
    bool fits              = false;
    bool already_loaded    = false;
    bool requires_eviction = false;
    std::vector<AdmissionPlanAction> actions;
    std::map<int, std::uint64_t> remaining_vram_bytes;
    std::optional<std::uint64_t> remaining_ram_bytes;
    std::optional<std::uint64_t> remaining_pinned_bytes;
    std::string blocked_resource;
    std::uint64_t blocked_missing_bytes = 0;
    std::string note =
        "Preview only; concurrent requests may change memory availability before an actual load.";
};

using CancelCheck = std::function<bool()>;

using MemoryProbe = std::function<SystemMemorySample(const std::vector<int>& devices)>;
using LoadEstimator = std::function<ninfer::LoadMemoryEstimate(
    const ModelDefinition& definition, std::optional<ninfer::EngineMemoryBudget> budget)>;
using RouterLogObserver = std::function<void(std::string_view event, std::string_view model,
                                             std::string_view detail)>;

struct MemoryControllerHooks {
    MemoryProbe probe;
    LoadEstimator estimator;
    // Optional callback deciding whether an exception thrown by load/resume is an external
    // memory allocation failure eligible for re-measurement and retry.
    std::function<bool(const std::exception&)> is_oom_failure;
    // Optional: whether a model started with `--model-suspend auto` can suspend on this host
    // (family, CUDA virtual memory on every device, no WDDM evictable budget). Without it, auto
    // resolves to no suspension.
    std::function<bool(const ModelDefinition&)> can_suspend;
    // Optional operational log observer for router admission, eviction, shortage, and recovery
    // transitions.
    RouterLogObserver on_event;
};

// Production memory probe, Engine::estimate_load callback, and CUDA/host OOM classifier for
// router mode. Implemented in generation_service.cpp so test targets can build ModelRegistry
// without CUDA runtime symbols.
[[nodiscard]] MemoryControllerHooks make_router_memory_hooks();

// A service the registry starts for a model, and how it is driven. Production builds a
// GenerationService and warms it up; tests substitute a fake.
class ModelService {
public:
    virtual ~ModelService()                            = default;
    [[nodiscard]] virtual GenerationService& service() = 0;
    [[nodiscard]] virtual bool suspendable() const     = 0;
    // Throws ModelBusy while the model still settles a request; any other failure lasts.
    virtual void suspend() = 0;
    virtual void resume()  = 0;

    // The model's Engine failed Engine-wide and never recovers: only a reload serves it again.
    [[nodiscard]] virtual bool failed() const { return false; }

    // Memory-aware routing hooks (overridden by EngineModelService and simulated test services).
    [[nodiscard]] virtual ninfer::CurrentBackingSnapshot current_backing() const { return {}; }
    [[nodiscard]] virtual ninfer::BackingEpoch backing_epoch() const noexcept { return {}; }
    [[nodiscard]] virtual ninfer::TransitionMemoryEstimate sleep_transition() const { return {}; }
    [[nodiscard]] virtual ninfer::TransitionMemoryEstimate wake_transition() const { return {}; }
    [[nodiscard]] virtual ninfer::TransitionMemoryEstimate unload_transition() const { return {}; }
    // When true before destruction of a sleeping model, prevents EngineCore from resuming on GPU
    // to persist caches (Phase 3).
    virtual void prepare_sleeping_eviction() {}
};

class ModelServiceFactory {
public:
    using SimpleFn   = std::function<std::unique_ptr<ModelService>(const ModelDefinition&)>;
    using ObservedFn = std::function<std::unique_ptr<ModelService>(const ModelDefinition&,
                                                                   ninfer::StartupObserver)>;

    ModelServiceFactory() = default;
    ModelServiceFactory(std::nullptr_t) noexcept {}

    template <
        class Fn,
        std::enable_if_t<
            !std::is_same_v<std::decay_t<Fn>, ModelServiceFactory> &&
                std::is_invocable_r_v<std::unique_ptr<ModelService>, Fn&, const ModelDefinition&,
                                      ninfer::StartupObserver>,
            int> = 0>
    ModelServiceFactory(Fn&& fn) : observed_(std::forward<Fn>(fn)) {}

    template <
        class Fn,
        std::enable_if_t<
            !std::is_same_v<std::decay_t<Fn>, ModelServiceFactory> &&
                !std::is_invocable_r_v<std::unique_ptr<ModelService>, Fn&, const ModelDefinition&,
                                       ninfer::StartupObserver> &&
                std::is_invocable_r_v<std::unique_ptr<ModelService>, Fn&, const ModelDefinition&>,
            int> = 0>
    ModelServiceFactory(Fn&& fn) : simple_(std::forward<Fn>(fn)) {}

    [[nodiscard]] explicit operator bool() const noexcept {
        return static_cast<bool>(observed_) || static_cast<bool>(simple_);
    }

    std::unique_ptr<ModelService> operator()(const ModelDefinition& definition,
                                             ninfer::StartupObserver observer = {}) const {
        if (observed_) { return observed_(definition, std::move(observer)); }
        return simple_(definition);
    }

private:
    SimpleFn simple_;
    ObservedFn observed_;
};

struct ModelBusy : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The production service: one Engine behind a GenerationService. Sleep is the Engine's suspend,
// which needs the model started with --model-suspend.
class EngineModelService final : public ModelService {
public:
    explicit EngineModelService(std::unique_ptr<GenerationService> service)
        : service_(std::move(service)) {}

    [[nodiscard]] GenerationService& service() override { return *service_; }

    [[nodiscard]] bool suspendable() const override {
        return service_->engine_options().suspend.enabled;
    }

    void suspend() override {
        try {
            (void)service_->suspend(true);
        } catch (const ninfer::RequestError& error) {
            if (error.kind() == ninfer::RequestErrorKind::Overloaded) {
                throw ModelBusy(error.what());
            }
            throw;
        }
    }

    void resume() override { (void)service_->resume(); }

    [[nodiscard]] bool failed() const override { return service_->has_failed(); }

    [[nodiscard]] ninfer::CurrentBackingSnapshot current_backing() const override {
        return service_->current_backing();
    }

    [[nodiscard]] ninfer::BackingEpoch backing_epoch() const noexcept override {
        return service_->backing_epoch();
    }

    [[nodiscard]] ninfer::TransitionMemoryEstimate sleep_transition() const override {
        const auto mem          = service_->memory_summary();
        const auto res          = service_->residency();
        const auto& arch        = service_->load_summary().architecture;
        const bool qwen35_core  = arch == "Qwen3_5ForCausalLM" || arch == "Qwen3_5MoeForCausalLM";
        const std::optional<std::uint64_t> seq_snapshot =
            qwen35_core ? std::nullopt
                        : std::optional<std::uint64_t>{res.pending_state_snapshot_bytes};
        return ninfer::runtime::build_sleep_transition(
            mem, res, service_->load_summary().pinned_weight_bytes,
            mem.host_ngram_bytes, service_->options().suspend, seq_snapshot);
    }

    [[nodiscard]] ninfer::TransitionMemoryEstimate wake_transition() const override {
        const auto mem = service_->memory_summary();
        return ninfer::runtime::build_wake_transition(
            mem, service_->residency(), service_->load_summary().pinned_weight_bytes,
            mem.host_ngram_bytes, service_->options().suspend);
    }

    [[nodiscard]] ninfer::TransitionMemoryEstimate unload_transition() const override {
        const auto mem = service_->memory_summary();
        return ninfer::runtime::build_unload_transition(
            mem, service_->residency(), service_->load_summary().pinned_weight_bytes,
            mem.host_ngram_bytes, service_->options().suspend);
    }

    void prepare_sleeping_eviction() override { service_->stop_for_eviction(); }

private:
    std::unique_ptr<GenerationService> service_;
};

// One status, memory, or loading progress event, for GET /models/sse.
struct ModelEvent {
    std::string model;
    std::string event = "model_status";
    ModelState state  = ModelState::Unloaded;
    bool failed       = false;
    std::string error;
    std::optional<ModelMemoryReport> memory;
    std::optional<ModelLoadingProgress> progress;
};

class ModelRegistry {
public:
    // Told of a model that could not go to sleep, and why.
    // `router` is router mode (several models, GET /models lists them all); single-model mode has
    // exactly one model and its copies, loaded at startup and never unloaded by policy.
    ModelRegistry(std::vector<ModelDefinition> models, RegistryPolicy policy,
                  ModelServiceFactory factory, bool router,
                  MemoryControllerHooks memory_hooks = {});
    ~ModelRegistry();

    ModelRegistry(const ModelRegistry&)            = delete;
    ModelRegistry& operator=(const ModelRegistry&) = delete;

    class Lease {
    public:
        Lease() noexcept = default;
        ~Lease();
        Lease(Lease&& other) noexcept;
        Lease& operator=(Lease&& other) noexcept;
        Lease(const Lease&)            = delete;
        Lease& operator=(const Lease&) = delete;

        [[nodiscard]] GenerationService& service() const;
        // The model's id as requests name it: a copy's is the id of the model it copies.
        [[nodiscard]] const std::string& model() const;
        // The id of this Engine: the model's, or the copy's own.
        [[nodiscard]] const std::string& instance() const;

        [[nodiscard]] explicit operator bool() const noexcept { return owner_ != nullptr; }

    private:
        friend class ModelRegistry;
        Lease(ModelRegistry& owner, std::size_t index, bool use) noexcept;
        ModelRegistry* owner_ = nullptr;
        std::size_t index_    = 0;
        // A request's lease counts as use of the model; an observer's does not, so polling a
        // model's state never keeps it from going idle.
        bool use_ = true;
    };

    // Resolves `model` (an id or alias; empty names the default model) and returns it loaded and
    // leased, loading or waking it -- and making room -- when `autoload` allows. Throws
    // ModelUnknown for a name that matches nothing, ModelNotLoaded when it is not loaded and may
    // not be, and ModelLoadFailed when loading or waking fails, for every request that waited for
    // that load. Of a model with copies, `marks` (conversation_marks) picks the copy; a copy named
    // by its own id is taken as it is. `is_cancelled` ends the wait for a model with
    // ModelAdmissionCancelled once it returns true: it is asked every RegistryPolicy::client_poll.
    Lease acquire(std::string_view model, std::optional<bool> autoload = std::nullopt,
                  const std::vector<PrefixMark>& marks = {}, CancelCheck is_cancelled = {});
    // Forgets which conversations the leased Engine read, after its context cache was cleared.
    void forget_conversations(const Lease& lease);
    // Whether requests for `model` choose between copies, and so whether acquire needs marks.
    [[nodiscard]] bool has_copies(std::string_view model) const;

    // A loaded or sleeping model leased without waking it, to read its state (statistics, slots,
    // residency); nullopt when it is not loaded. Throws ModelUnknown for an unknown name.
    [[nodiscard]] std::optional<Lease> observe(std::string_view model);

    // Explicit lifecycle (POST /models/load, /models/unload). Load wakes a sleeping model. Unload
    // waits for the model's leases to end. try_unload releases an idle model without waiting on
    // active requests or a load or unload already in flight.
    void load(std::string_view model);
    void unload(std::string_view model);
    [[nodiscard]] ModelReleaseResult try_unload(std::string_view model);
    // Puts a loaded model to sleep, or unloads it when suspension is unsupported, unaffordable in
    // host RAM, or fails. A held model refuses request-driven loads until load() loads or wakes it.
    // Without `wait` a model in use refuses with ModelBusy instead of waiting for its requests.
    void sleep(std::string_view model, bool hold = false, bool wait = true);
    // Releases every catalog model without waiting behind active requests or in-flight loads.
    [[nodiscard]] BulkReleaseReport unload_all();
    [[nodiscard]] BulkReleaseReport sleep_all(bool hold = false);

    [[nodiscard]] std::vector<ModelStatusSnapshot> status() const;
    [[nodiscard]] std::optional<ModelStatusSnapshot> status(std::string_view model) const;
    [[nodiscard]] RouterMetricsSnapshot metrics() const;
    // Read-only admission preview for `model` (POST /models/plan). Never reserves memory,
    // drains requests, evicts a model, or loads weights.
    [[nodiscard]] AdmissionPlanPreview plan(std::string_view model) const;
    // The id `model` resolves to, or nullopt.
    [[nodiscard]] std::optional<std::string> resolve(std::string_view model) const;

    [[nodiscard]] std::size_t size() const noexcept { return models_.size(); }

    [[nodiscard]] bool router() const noexcept { return router_; }

    [[nodiscard]] const RegistryPolicy& policy() const noexcept { return policy_; }

    struct EventCursor {
        std::uint64_t state    = 0;
        std::uint64_t progress = 0;
    };

    // Events since `cursor` (an opaque position; 0 starts from the oldest kept), waiting up to
    // `wait` for one when there is none. Returns the new cursor.
    std::uint64_t events(std::uint64_t cursor, std::chrono::milliseconds wait,
                         std::vector<ModelEvent>& out);
    // Events on both the state/memory channel and the separate rate-limited progress channel.
    void events(EventCursor& cursor, std::chrono::milliseconds wait,
                std::vector<ModelEvent>& out);

    // Every loaded or sleeping model's service, for operations that address all of them (stop).
    void for_each_service(const std::function<void(const std::string&, GenerationService&)>& visit);

    // Loads every model marked load_on_startup (in single-model mode, the model).
    void load_startup_models();
    void stop() noexcept;

private:
    enum class LoadFailureKind : std::uint8_t {
        None,
        LoadFailed,
        InsufficientMemory,
        RoomTimeout,
        NotLoaded,
    };

    struct LoadAttempt {
        std::uint32_t waiters        = 0;
        std::uint32_t interested     = 0;
        bool owner_transferred       = false;
        bool cancelled               = false;
        bool abort_for_release       = false;
        std::chrono::steady_clock::time_point deadline{};
        LoadFailureKind failure_kind = LoadFailureKind::None;
        std::string failure;
    };

    struct AdmissionEntry {
        std::size_t index              = 0;
        std::uint64_t seq              = 0;
        bool waking                    = false;
        bool prefer_host_snapshots     = false;
        bool prefer_shared_streamed_kv = false;
        bool prefer_shared_sparse_kv   = false;
        std::vector<ninfer::runtime::DeviceMemoryDemand> device_demands;
        ninfer::runtime::HostMemoryFootprint host_demand;
        ninfer::runtime::HostMemoryFootprint min_host_demand;
        std::uint64_t model_vram_headroom = 0;
        std::uint64_t model_ram_headroom  = 0;
    };

    struct DrainReservation {
        std::size_t owner = 0;
        std::vector<std::size_t> victims;
        std::map<int, std::uint64_t> reserved_device_bytes;
        std::uint64_t reserved_ram_bytes    = 0;
        std::uint64_t reserved_pinned_bytes = 0;
    };

    struct ActiveLoadReservation {
        std::size_t index                 = 0;
        bool waking                       = false;
        std::map<int, std::uint64_t> peak_device_bytes;
        std::uint64_t peak_ram_bytes      = 0;
        std::uint64_t peak_pinned_bytes   = 0;
        std::uint64_t model_vram_headroom = 0;
        std::uint64_t model_ram_headroom  = 0;
    };

    struct Slot {
        ModelDefinition definition;
        ModelState state = ModelState::Unloaded;
        std::unique_ptr<ModelService> service;
        // Waiters keep this result after the slot becomes retryable.
        std::shared_ptr<LoadAttempt> load_attempt;
        std::uint32_t leases = 0;
        // The leases that are requests' (Lease::use_).
        std::uint32_t requests = 0;
        std::chrono::steady_clock::time_point last_used{};
        // When it last became Loaded (load or wake), for RegistryPolicy::hold_min.
        std::chrono::steady_clock::time_point loaded_at{};
        bool failed = false;
        std::string last_error;
        bool held           = false;
        bool draining       = false;
        bool pending_unload = false;
        bool pending_hold   = false;
        // Live startup phase and byte counters while state == Loading (own mutex, never mutex_).
        struct ProgressState {
            mutable std::mutex mutex;
            ModelLoadingProgress current;
            std::optional<ninfer::StartupPhase> last_phase;
            std::chrono::steady_clock::time_point last_sse_emit{};
        };
        std::shared_ptr<ProgressState> progress;
        // A model with copies: their slots, this one's first. Empty for every other model.
        std::vector<std::size_t> copies;
        ConversationHomes homes;
        // Memory-aware tracking for this slot.
        std::optional<ninfer::LoadMemoryEstimate> last_estimate;
        std::string estimate_cache_key;
        std::string failed_estimate_cache_key;
        std::vector<ninfer::DeviceMemoryCeiling> guaranteed_device_peaks;
        std::uint64_t guaranteed_ram_peak    = 0;
        std::uint64_t guaranteed_pinned_peak = 0;
        std::optional<std::uint64_t> guaranteed_host_kv_bytes;
        ModelMemoryReport memory_report;
        std::string last_blocked_resource;
        std::uint64_t last_blocked_missing_bytes = 0;
        double last_load_seconds                 = 0.0;
        double last_evict_seconds                = 0.0;
        std::string last_eviction_reason;
    };

    [[nodiscard]] ModelStatusSnapshot snapshot_locked(const Slot& slot) const;
    [[nodiscard]] ModelMemoryReport build_memory_report_locked(const Slot& slot) const;
    void publish_memory_locked(std::size_t index, std::string error = {});
    [[nodiscard]] std::optional<std::size_t> find_locked(std::string_view model) const;
    [[nodiscard]] std::size_t require_locked(std::string_view model) const;
    // The copy of the model in slot `index` that a request with `marks` runs on.
    [[nodiscard]] std::size_t copy_locked(std::size_t index,
                                          const std::vector<PrefixMark>& marks) const;
    // Brings `index` to Loaded, releasing the lock while the service loads or wakes.
    void make_loaded_locked(std::unique_lock<std::mutex>& lock, std::size_t index,
                            bool respect_hold = false, const CancelCheck& is_cancelled = {});
    // Frees room for `keep`, waiting for idle models and draining busy ones after
    // RegistryPolicy::switch_after. Returns the resolved EngineMemoryBudget when memory-aware
    // routing admitted the load; throws ModelInsufficientMemory or ModelRoomTimeout on refusal.
    std::optional<ninfer::EngineMemoryBudget>
    make_room_locked(std::unique_lock<std::mutex>& lock, std::size_t keep,
                     const std::shared_ptr<LoadAttempt>& attempt,
                     std::chrono::steady_clock::time_point deadline,
                     const CancelCheck& is_cancelled = {},
                     std::optional<std::chrono::steady_clock::time_point>* first_evict_at = nullptr);
    bool begin_unload_locked(std::unique_lock<std::mutex>& lock, std::size_t index);
    bool put_to_sleep_locked(std::unique_lock<std::mutex>& lock, std::size_t index,
                             bool hold = false, std::string reason = {});
    bool unload_locked(std::unique_lock<std::mutex>& lock, std::size_t index,
                       std::string reason = {}, bool hold_after = false);
    [[nodiscard]] bool host_allows_sleep_locked(std::size_t index) const;
    void abort_waiters_for_slot_locked(std::size_t index, bool sleep_mode, bool hold,
                                       bool clear_all_drains);
    [[nodiscard]] ModelReleaseResult release_slot_nonblocking_locked(
        std::unique_lock<std::mutex>& lock, std::size_t index, bool sleep_mode, bool hold);
    [[nodiscard]] BulkReleaseReport release_all(bool sleep_mode, bool hold);
    void clear_slot_progress(std::size_t index) noexcept;
    [[nodiscard]] ninfer::StartupObserver make_progress_observer(
        std::size_t index, std::shared_ptr<std::atomic<bool>> active);
    void publish_locked(std::size_t index);
    void release(std::size_t index, bool use) noexcept;
    void idle_loop();
    void background_estimate_loop();
    [[nodiscard]] static std::string compute_estimate_cache_key(const ModelDefinition& def);
    [[nodiscard]] std::size_t loaded_count_locked() const;
    [[nodiscard]] bool memory_routing_active() const noexcept;
    [[nodiscard]] bool concurrent_loading_enabled() const noexcept;
    [[nodiscard]] std::optional<ninfer::EngineMemoryBudget> cold_estimate_budget() const;
    void release_active_load_locked(std::size_t index);
    [[nodiscard]] std::vector<int> all_tracked_devices_locked() const;
    void refresh_slot_backing_locked(std::size_t index);
    void emit_router_log(std::string_view event, std::string_view model,
                         std::string_view detail) const noexcept;

    const RegistryPolicy policy_;
    const ModelServiceFactory factory_;
    const bool router_;
    const MemoryControllerHooks memory_hooks_;
    ninfer::runtime::PeakObservationCache peak_observations_;
    std::vector<Slot> models_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<ModelEvent> events_;
    std::uint64_t first_event_         = 1;
    std::uint32_t bulk_release_active_ = 0;
    bool stopping_                     = false;
    // Separate progress SSE queue so progress updates never evict state transitions from events_.
    struct ProgressChannel {
        std::mutex mutex;
        std::condition_variable cv;
        std::deque<ModelEvent> events;
        std::uint64_t first_seq        = 1;
        std::uint64_t state_generation = 0;
        bool stopping                  = false;
    };
    ProgressChannel progress_channel_;
    // One entry per router model awaiting admission.
    std::deque<AdmissionEntry> admissions_;
    // In-flight model loads or wakes with their reserved peak device and host footprints.
    std::vector<ActiveLoadReservation> active_loads_;
    // Single eviction permit held while choosing and executing an eviction transition so two
    // operations never select the same victim.
    std::optional<std::size_t> eviction_owner_;
    // Active drain reservation owned by at most one blocked waiter at a time.
    std::optional<DrainReservation> drain_reservation_;
    // Startup group indices protected from eviction/elastic-blocking while load_startup_models runs.
    std::set<std::size_t> startup_protected_;
    std::uint64_t next_admission_seq_     = 1;
    std::uint64_t loads_total_            = 0;
    std::uint64_t wakes_total_            = 0;
    std::uint64_t load_failures_total_    = 0;
    std::uint64_t memory_shortages_total_ = 0;
    std::uint64_t room_timeouts_total_    = 0;
    std::uint64_t suspensions_total_      = 0;
    std::uint64_t evictions_total_        = 0;
    std::uint64_t oom_recoveries_total_       = 0;
    std::uint64_t cancelled_admissions_total_ = 0;
    RouterHistogramSnapshot swap_duration_hist_;
    RouterHistogramSnapshot admission_wait_hist_;
    std::map<EstimationErrorKey, RouterHistogramSnapshot> estimation_over_hist_;
    std::map<EstimationErrorKey, RouterHistogramSnapshot> estimation_under_hist_;
    std::thread idle_thread_;
    std::thread estimate_thread_;
};

struct ModelAdmissionCancelled : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ModelUnknown : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

struct ModelNotLoaded : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ModelInsufficientMemory : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ModelRoomTimeout : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ModelLoadFailed : std::runtime_error {
    using std::runtime_error::runtime_error;
};

} // namespace ninfer::serve
