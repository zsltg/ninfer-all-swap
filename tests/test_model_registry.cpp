// The router's model lifecycle and catalog, without an Engine: a fake service records what the
// registry asks of it. Covered: resolving ids and aliases, autoload, making room under models_max
// by putting the least recently used idle model to sleep (or unloading it when it cannot sleep),
// waking a sleeping model, leases holding a model in place, a busy model making way for a waiting
// one after the switch delay and not before its hold time, idle sleep, explicit load/unload/sleep,
// a failed load answering all that waited for it, a client that leaves, a sleep that fails for
// good, the event stream, the preset/models-directory catalog with its option precedence and the
// n-gram tables beside the models, and the choice
// between a model's copies: a conversation returns to the copy that read it, new ones spread out,
// and a busy or failed copy is passed over.

#include "artifact/framing.h"
#include "models/dspine/config.h"
#include "ninfer/engine.h"
#include "product/launch_config/launch_config.h"
#include "serve/generation_service.h"
#include "serve/model_catalog.h"
#include "serve/model_registry.h"
#include "serve/serve_options.h"

#include <atomic>
#include <chrono>
#include <future>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer::serve;

int failures = 0;

void expect(bool condition, const std::string& label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

struct Journal {
    mutable std::mutex mutex;
    std::vector<std::string> calls;
    std::map<std::string, int> alive;
    // Read by the registry's idle thread: entries exist before a service is loaded.
    std::map<std::string, std::atomic<bool>> failing;
    void record(std::string call) {
        std::lock_guard lock(mutex);
        calls.push_back(std::move(call));
    }

    void adjust_alive(const std::string& id, int delta) {
        std::lock_guard lock(mutex);
        alive[id] += delta;
    }

    int alive_count(const std::string& id) const {
        std::lock_guard lock(mutex);
        const auto found = alive.find(id);
        return found == alive.end() ? 0 : found->second;
    }

    std::vector<std::string> snapshot_calls() const {
        std::lock_guard lock(mutex);
        return calls;
    }

    // The models whose suspend fails: as busy this many times, or for good when negative.
    std::map<std::string, int> sleepless;
};

struct Gate {
    std::promise<void> entered;
    std::promise<void> release;
    std::atomic<int> calls{0};

    void wait_once() {
        if (++calls != 1) { return; }
        entered.set_value();
        release.get_future().wait();
    }
};

struct FirstAttemptGate {
    std::promise<void> entered;
    std::promise<void> release;
    std::atomic<int> calls{0};

    void fail_first() {
        if (++calls != 1) { return; }
        entered.set_value();
        release.get_future().wait();
        throw std::runtime_error("controlled load failure");
    }
};

struct FakeHooks {
    FirstAttemptGate* resume_gate = nullptr;
    Gate* suspend_gate            = nullptr;
    Gate* resume_block            = nullptr;
    std::function<void()> on_suspend;
};

class FakeService final : public ModelService {
public:
    FakeService(std::string id, bool suspendable, Journal& journal,
                FirstAttemptGate* resume_gate = nullptr, FakeHooks hooks = {})
        : id_(std::move(id)), suspendable_(suspendable), journal_(journal),
          hooks_(std::move(hooks)) {
        if (resume_gate != nullptr) { hooks_.resume_gate = resume_gate; }
        journal_.record("load " + id_);
        journal_.adjust_alive(id_, 1);
    }

    ~FakeService() override {
        journal_.record("unload " + id_);
        journal_.adjust_alive(id_, -1);
    }

    GenerationService& service() override { throw std::logic_error("fake service"); }

    bool suspendable() const override { return suspendable_; }

    void suspend() override {
        if (const auto found = journal_.sleepless.find(id_); found != journal_.sleepless.end()) {
            if (found->second < 0) { throw std::runtime_error("no memory for the snapshot"); }
            if (found->second-- > 0) { throw ModelBusy("still settling"); }
        }
        journal_.record("sleep " + id_);
        if (hooks_.suspend_gate != nullptr) { hooks_.suspend_gate->wait_once(); }
        if (hooks_.on_suspend) { hooks_.on_suspend(); }
    }

    void resume() override {
        journal_.record("wake " + id_);
        if (hooks_.resume_block != nullptr) { hooks_.resume_block->wait_once(); }
        if (hooks_.resume_gate != nullptr) { hooks_.resume_gate->fail_first(); }
    }

    bool failed() const override {
        const auto found = journal_.failing.find(id_);
        return found != journal_.failing.end() && found->second.load();
    }

private:
    std::string id_;
    bool suspendable_;
    Journal& journal_;
    FakeHooks hooks_;
};

ModelDefinition model(std::string id, std::vector<std::string> aliases = {}) {
    ModelDefinition out;
    out.id      = std::move(id);
    out.aliases = std::move(aliases);
    return out;
}

ModelServiceFactory factory(Journal& journal, std::vector<std::string> non_suspendable = {}) {
    return [&journal, non_suspendable](const ModelDefinition& definition) {
        const bool can_sleep = std::find(non_suspendable.begin(), non_suspendable.end(),
                                         definition.id) == non_suspendable.end();
        return std::make_unique<FakeService>(definition.id, can_sleep, journal);
    };
}

ModelState state_of(const ModelRegistry& registry, const std::string& id) {
    return registry.status(id)->state;
}

void startup_group() {
    auto a = model("a");
    auto b = model("b");
    a.load_on_startup = b.load_on_startup = true;
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 1;
    {
        ModelRegistry registry({a, b}, policy, factory(journal), true);
        bool refused = false;
        try {
            registry.load_startup_models();
        } catch (const ModelInsufficientMemory&) { refused = true; }
        expect(refused && journal.snapshot_calls().empty(),
               "an impossible startup group fails before loading any model");
    }
    {
        Journal partial_journal;
        RegistryPolicy partial_policy;
        partial_policy.models_max = 2;
        ModelRegistry registry(
            {a, b}, partial_policy,
            [&](const ModelDefinition& definition) {
                if (definition.id == "b") {
                    throw std::runtime_error("second startup model failed");
                }
                return std::make_unique<FakeService>(definition.id, true, partial_journal);
            },
            true);
        bool failed = false;
        try {
            registry.load_startup_models();
        } catch (const ModelLoadFailed&) { failed = true; }
        expect(failed && state_of(registry, "a") == ModelState::Unloaded &&
                   partial_journal.alive_count("a") == 0,
               "a startup failure unloads models that already loaded");
    }
    policy.models_max = 2;
    policy.autoload  = false;
    ModelRegistry registry({a, model("lazy"), b}, policy, factory(journal), true);
    registry.load_startup_models();
    expect(state_of(registry, "a") == ModelState::Loaded &&
               state_of(registry, "b") == ModelState::Loaded &&
               state_of(registry, "lazy") == ModelState::Unloaded,
           "startup keeps every requested model resident with autoload disabled");
}

void lifecycle_under_one_slot() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 1;
    ModelRegistry registry({model("a", {"alpha"}), model("b"), model("c")}, policy,
                           factory(journal, {"c"}), true);
    expect(state_of(registry, "a") == ModelState::Unloaded, "nothing loads before it is asked");
    {
        auto lease = registry.acquire("alpha");
        expect(lease.model() == "a", "an alias resolves to its model");
        expect(state_of(registry, "a") == ModelState::Loaded, "acquire loads");
    }
    {
        auto lease = registry.acquire("b");
        expect(state_of(registry, "a") == ModelState::Sleeping, "the idle model sleeps for room");
        expect(state_of(registry, "b") == ModelState::Loaded, "the new model loads");
    }
    {
        auto lease = registry.acquire("a");
        expect(state_of(registry, "a") == ModelState::Loaded, "a sleeping model wakes");
        expect(state_of(registry, "b") == ModelState::Sleeping, "the other one sleeps");
    }
    {
        auto lease = registry.acquire("c");
        expect(state_of(registry, "a") == ModelState::Sleeping, "room again by sleep");
    }
    {
        auto lease = registry.acquire("b");
        expect(state_of(registry, "c") == ModelState::Unloaded,
               "a model that cannot sleep is unloaded for room");
        expect(journal.alive_count("c") == 0, "its service is gone");
    }
    const std::vector<std::string> expected{"load a",  "sleep a", "load b",   "sleep b", "wake a",
                                            "sleep a", "load c",  "unload c", "wake b"};
    expect(journal.snapshot_calls() == expected,
           "the registry asked for exactly these transitions");
    bool unknown = false;
    try {
        (void)registry.acquire("nope");
    } catch (const ModelUnknown&) { unknown = true; }
    expect(unknown, "an unknown model is refused");
    bool not_loaded = false;
    try {
        (void)registry.acquire("c", false);
    } catch (const ModelNotLoaded&) { not_loaded = true; }
    expect(not_loaded, "autoload off refuses a model that is not loaded");
}

void leases_hold_models() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max   = 1;
    policy.room_timeout = std::chrono::seconds(5);
    ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
    auto held = std::make_unique<ModelRegistry::Lease>(registry.acquire("a"));
    std::atomic<bool> loaded_b{false};
    std::thread other([&] {
        auto lease = registry.acquire("b");
        loaded_b   = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    expect(!loaded_b, "a leased model is not displaced");
    held.reset();
    other.join();
    expect(loaded_b && state_of(registry, "a") == ModelState::Sleeping,
           "the waiting request proceeds once the lease ends");
}

bool wait_for(const std::function<bool()>& done, std::chrono::milliseconds limit) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!done() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return done();
}

void failed_load_answers_its_waiters() {
    std::atomic<int> loads{0};
    std::atomic<bool> broken{true};
    Journal journal;
    const ModelServiceFactory slow = [&](const ModelDefinition& definition) {
        ++loads;
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        if (broken) { throw std::runtime_error("out of memory"); }
        return std::make_unique<FakeService>(definition.id, true, journal);
    };
    ModelRegistry registry({model("a")}, RegistryPolicy{}, slow, true);
    std::atomic<int> refused{0};
    std::vector<std::thread> requests;
    for (int request = 0; request < 4; ++request) {
        requests.emplace_back([&] {
            try {
                (void)registry.acquire("a");
            } catch (const ModelLoadFailed& error) {
                refused += std::string(error.what()).find("out of memory") != std::string::npos;
            }
        });
    }
    for (std::thread& request : requests) { request.join(); }
    expect(refused == 4 && loads == 1, "one failed load answers every request that waited for it");
    broken = false;
    { auto lease = registry.acquire("a"); }
    expect(loads == 2 && state_of(registry, "a") == ModelState::Loaded,
           "the next request loads the model again");
}

void a_client_that_leaves_stops_waiting() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max   = 1;
    policy.switch_after = std::chrono::seconds(1);
    policy.hold_min     = std::chrono::seconds(0);
    policy.client_poll  = std::chrono::milliseconds(50);
    ModelRegistry registry({model("a"), model("b"), model("c")}, policy, factory(journal), true);
    auto running = std::make_unique<ModelRegistry::Lease>(registry.acquire("a"));
    std::atomic<bool> gone{false}, cancelled{false};
    std::thread waiting([&] {
        try {
            (void)registry.acquire("b", std::nullopt, {}, [&] { return gone.load(); });
        } catch (const ModelAdmissionCancelled&) { cancelled = true; }
    });
    expect(wait_for([&] { return registry.status("a")->draining; }, std::chrono::seconds(5)),
           "the waiting request drains the busy model");
    gone = true;
    waiting.join();
    expect(cancelled && !registry.status("a")->draining && state_of(registry, "b") == ModelState::Unloaded,
           "a client that left gives the drained model back and loads nothing");
    running.reset();
    { auto lease = registry.acquire("c"); }
    expect(state_of(registry, "c") == ModelState::Loaded, "the room is free for the next request");

    // Verify RegistryPolicy::client_poll controls the polling interval (distinct from 50 ms).
    {
        RegistryPolicy slow_poll;
        slow_poll.models_max   = 1;
        slow_poll.switch_after = std::chrono::seconds(0);
        slow_poll.client_poll  = std::chrono::milliseconds(200);
        ModelRegistry poll_registry({model("a"), model("b")}, slow_poll, factory(journal), true);
        auto hold = std::make_unique<ModelRegistry::Lease>(poll_registry.acquire("a"));
        std::vector<std::chrono::steady_clock::time_point> poll_times;
        bool slow_cancelled = false;
        std::thread waiter([&] {
            try {
                (void)poll_registry.acquire("b", std::nullopt, {}, [&] {
                    poll_times.push_back(std::chrono::steady_clock::now());
                    // acquire() and make_loaded_locked() each check once before entering the
                    // timed room wait; wait through two timed polls (calls 3 and 4) so the gap
                    // between them measures RegistryPolicy::client_poll.
                    return poll_times.size() >= 4;
                });
            } catch (const ModelAdmissionCancelled&) { slow_cancelled = true; }
        });
        waiter.join();
        expect(slow_cancelled && poll_times.size() >= 4,
               "client_poll cancels after timed polls");
        const auto gap = std::chrono::duration_cast<std::chrono::milliseconds>(
            poll_times[3] - poll_times[2]);
        expect(gap >= std::chrono::milliseconds(150),
               "client_poll controls the disconnect polling interval");
    }

    // Verify a request waiting on an Unloading model cancels on client_poll while an observer
    // still holds the model.
    {
        RegistryPolicy unload_poll;
        unload_poll.models_max   = 1;
        unload_poll.room_timeout = std::chrono::seconds(3);
        unload_poll.client_poll  = std::chrono::milliseconds(50);
        ModelRegistry unload_registry({model("a"), model("b")}, unload_poll, factory(journal),
                                      true);
        { auto lease = unload_registry.acquire("a"); }
        auto observer = unload_registry.observe("a");
        expect(observer.has_value(), "observer holds model a");
        std::thread evictor([&] { auto lease = unload_registry.acquire("b"); });
        expect(wait_for([&] { return state_of(unload_registry, "a") == ModelState::Unloading; },
                        std::chrono::seconds(5)),
               "evicting a enters Unloading while observer holds it");
        std::atomic<int> polls{0};
        std::atomic<bool> gone{false};
        std::atomic<bool> waiter_done{false};
        bool unload_cancelled = false;
        std::thread waiter([&] {
            try {
                (void)unload_registry.acquire("a", std::nullopt, {}, [&] {
                    const bool cancelled = gone.load();
                    ++polls;
                    return cancelled;
                });
            } catch (const ModelAdmissionCancelled&) { unload_cancelled = true; }
            waiter_done = true;
        });
        expect(wait_for([&] { return polls.load() >= 2; }, std::chrono::seconds(5)),
               "waiter completes initial cancellation checks before unload wait");
        gone = true;
        const bool cancelled_while_held =
            wait_for([&] { return waiter_done.load(); }, std::chrono::milliseconds(1000));
        observer.reset();
        waiter.join();
        evictor.join();
        expect(cancelled_while_held && unload_cancelled && polls.load() >= 3,
               "disconnected request waiting on Unloading model cancels before observer releases");
    }
}

void sleep_that_fails() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 1;
    {
        journal.sleepless["a"] = 2;
        ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
        { auto lease = registry.acquire("a"); }
        { auto lease = registry.acquire("b"); }
        expect(state_of(registry, "a") == ModelState::Sleeping,
               "a model that still settles a request is asked again");
    }
    {
        journal.sleepless["a"] = -1;
        ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
        { auto lease = registry.acquire("a"); }
        const auto asked = std::chrono::steady_clock::now();
        { auto lease = registry.acquire("b"); }
        expect(state_of(registry, "a") == ModelState::Unloaded &&
                   std::chrono::steady_clock::now() - asked < std::chrono::seconds(2),
               "a model that cannot sleep for good is unloaded for room");
    }
}

void idle_unload_leaves_held_models() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max  = 2;
    policy.unload_idle = std::chrono::seconds(1);
    ModelRegistry registry({model("held"), model("asleep")}, policy, factory(journal), true);
    registry.load("held");
    registry.load("asleep");
    registry.sleep("held", true);
    registry.sleep("asleep");
    expect(wait_for([&] { return state_of(registry, "asleep") == ModelState::Unloaded; },
                    std::chrono::seconds(5)),
           "an idle sleeping model is unloaded");
    expect(state_of(registry, "held") == ModelState::Sleeping,
           "a model put to sleep to stay there is not");
}

void busy_model_makes_way() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max   = 1;
    policy.room_timeout = std::chrono::seconds(20);
    policy.switch_after = std::chrono::seconds(1);
    policy.hold_min     = std::chrono::seconds(0);
    ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
    auto running = std::make_unique<ModelRegistry::Lease>(registry.acquire("a"));
    std::atomic<bool> served_b{false}, served_a{false};
    std::thread waiting([&] {
        auto lease = registry.acquire("b");
        served_b   = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    expect(!registry.status("a")->draining, "a busy model keeps taking requests before the delay");
    expect(wait_for([&] { return registry.status("a")->draining; }, std::chrono::seconds(5)),
           "after the delay the busy model drains");
    std::thread late([&] {
        auto lease = registry.acquire("a");
        served_a   = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    expect(!served_a, "a draining model takes no new request");
    expect(!served_b && state_of(registry, "a") == ModelState::Loaded,
           "the running request keeps its model until it ends");
    running.reset();
    waiting.join();
    late.join();
    expect(served_b && served_a, "the waiting model is served, then the drained one again");
    const std::vector<std::string> expected{"load a", "sleep a", "load b", "sleep b", "wake a"};
    expect(journal.snapshot_calls() == expected,
           "the room a drained model leaves goes to the waiting model");
    expect(!registry.status("a")->draining, "a woken model takes requests again");
}

void queued_callers_share_timeout() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 1;
    policy.switch_after = std::chrono::seconds(0);
    policy.room_timeout = std::chrono::seconds(2);
    ModelRegistry registry({model("a"), model("b", {"alias"})}, policy, factory(journal), true);
    auto active = registry.acquire("a");
    const auto request = [&](const char* id) {
        try {
            (void)registry.acquire(id);
        } catch (const ModelRoomTimeout& error) { return std::string(error.what()); }
        return std::string{};
    };
    auto leader = std::async(std::launch::async, request, "b");
    expect(wait_for([&] { return registry.status("b")->waiting_for_room; },
                    std::chrono::seconds(1)), "the first request waits for room");
    auto follower = std::async(std::launch::async, request, "alias");
    expect(wait_for([&] { return registry.status("b")->load_waiters == 1; },
                    std::chrono::seconds(1)), "an alias joins the queued attempt");
    const auto error = leader.get();
    expect(!error.empty() && follower.get() == error, "both callers see the same room timeout");
    const auto status = registry.status("b");
    expect(!status->waiting_for_room && !status->failed && status->load_waiters == 0,
           "a room timeout clears the queue without marking a load failure");
    active = {};
    registry.load("b");
    expect(state_of(registry, "b") == ModelState::Loaded, "a later request can take the slot");
}

void another_slot_frees_during_drain() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 2;
    policy.switch_after = std::chrono::seconds(1);
    policy.hold_min = std::chrono::seconds(0);
    policy.room_timeout = std::chrono::seconds(6);
    ModelRegistry registry({model("a"), model("b"), model("c")}, policy, factory(journal), true);
    auto a = registry.acquire("a");
    auto b = registry.acquire("b");
    auto next = std::async(std::launch::async, [&] { return registry.acquire("c"); });
    expect(wait_for([&] { return registry.status("a")->draining; }, std::chrono::seconds(4)),
           "the oldest busy model drains first");
    b = {};
    auto c = next.get();
    expect(!registry.status("a")->draining && state_of(registry, "b") == ModelState::Sleeping,
           "a different victim releases the drain on the still busy model");
}

void hold_and_switch_off() {
    {
        Journal journal;
        RegistryPolicy policy;
        policy.models_max   = 1;
        policy.room_timeout = std::chrono::seconds(20);
        policy.switch_after = std::chrono::seconds(1);
        policy.hold_min     = std::chrono::seconds(3);
        ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
        auto running = std::make_unique<ModelRegistry::Lease>(registry.acquire("a"));
        const auto loaded = std::chrono::steady_clock::now();
        std::thread waiting([&] { auto lease = registry.acquire("b"); });
        expect(wait_for([&] { return registry.status("a")->draining; }, std::chrono::seconds(6)),
               "a held model drains once its hold time has passed");
        expect(std::chrono::steady_clock::now() - loaded >= std::chrono::milliseconds(2900),
               "not before its hold time");
        running.reset();
        waiting.join();
    }
    {
        Journal journal;
        RegistryPolicy policy;
        policy.models_max   = 1;
        policy.room_timeout = std::chrono::seconds(2);
        policy.switch_after = std::chrono::seconds(0);
        ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
        auto running = registry.acquire("a");
        bool refused = false;
        try {
            (void)registry.acquire("b");
        } catch (const ModelRoomTimeout&) { refused = true; }
        expect(refused && !registry.status("a")->draining,
               "with switching off a busy model never drains and the request times out");
    }
}

void idle_sleep_and_events() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 2;
    policy.sleep_idle = std::chrono::seconds(1);
    ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
    std::vector<ModelEvent> events;
    std::uint64_t cursor = registry.events(0, std::chrono::milliseconds(0), events);
    { auto lease = registry.acquire("a"); }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (state_of(registry, "a") != ModelState::Sleeping &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    expect(state_of(registry, "a") == ModelState::Sleeping, "an idle model goes to sleep");
    cursor = registry.events(cursor, std::chrono::milliseconds(0), events);
    std::vector<std::string> states;
    for (const ModelEvent& event : events) { states.push_back(model_state_name(event.state)); }
    const std::vector<std::string> expected{"loading", "loaded", "unloading", "sleeping"};
    expect(states == expected, "the event stream reports every transition in order");
    registry.unload("a");
    expect(state_of(registry, "a") == ModelState::Unloaded && journal.alive_count("a") == 0,
           "unload destroys a sleeping model");
    registry.load("b");
    registry.sleep("b");
    expect(state_of(registry, "b") == ModelState::Sleeping, "an explicit sleep");
    registry.load("b");
    expect(state_of(registry, "b") == ModelState::Loaded, "an explicit load wakes it");
}

void idle_expiry_respects_manual_hold() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 2;
    policy.unload_idle = std::chrono::seconds(1);
    ModelRegistry registry({model("held"), model("ordinary")}, policy, factory(journal), true);
    registry.load("held");
    registry.sleep("held", true);
    registry.load("ordinary");
    registry.sleep("ordinary");
    // Both models pass the same idle deadline. The later one proves the sweep ran.
    expect(wait_for([&] { return state_of(registry, "ordinary") == ModelState::Unloaded; },
                    std::chrono::seconds(5)),
           "idle expiry unloads an ordinary sleeper");
    expect(state_of(registry, "held") == ModelState::Sleeping && registry.status("held")->held,
           "idle expiry preserves a manually held sleeper");
    bool refused = false;
    try {
        (void)registry.acquire("held");
    } catch (const ModelNotLoaded&) { refused = true; }
    expect(refused, "requests cannot bypass a manual hold after idle expiry");
    registry.load("held");
    expect(state_of(registry, "held") == ModelState::Loaded && !registry.status("held")->held,
           "an explicit load releases the hold");
}

void observing_is_not_use() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 1;
    policy.sleep_idle = std::chrono::seconds(1);
    ModelRegistry registry({model("a")}, policy, factory(journal), true);
    { auto lease = registry.acquire("a"); }
    // A monitor polling the model (GET /props, /metrics) must not keep it awake.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (state_of(registry, "a") != ModelState::Sleeping &&
           std::chrono::steady_clock::now() < deadline) {
        { auto observed = registry.observe("a"); }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    expect(state_of(registry, "a") == ModelState::Sleeping,
           "an observed but otherwise idle model goes to sleep");
}

void failed_model_reloads() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max    = 1;
    journal.failing["a"] = false;
    ModelRegistry registry({model("a")}, policy, factory(journal), true);
    { auto lease = registry.acquire("a"); }
    journal.failing["a"] = true;
    const auto deadline  = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (state_of(registry, "a") != ModelState::Unloaded &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    const auto status = registry.status("a");
    expect(status->state == ModelState::Unloaded && status->failed &&
               journal.alive_count("a") == 0,
           "a router unloads a model whose Engine failed and reports the failure");
    journal.failing["a"] = false;
    { auto lease = registry.acquire("a"); }
    expect(state_of(registry, "a") == ModelState::Loaded && !registry.status("a")->failed,
           "the next request loads the failed model again");
}

void waiting_requests_share_load_failure(bool waking) {
    Journal journal;
    FirstAttemptGate gate;
    std::atomic<int> factory_calls{0};
    RegistryPolicy policy;
    ModelRegistry registry(
        {model("a")}, policy,
        [&](const ModelDefinition& definition) {
            ++factory_calls;
            if (!waking) { gate.fail_first(); }
            return std::make_unique<FakeService>(definition.id, true, journal,
                                                 waking ? &gate : nullptr);
        },
        true);
    if (waking) {
        registry.load("a");
        registry.sleep("a");
    }

    const auto request = [&](std::string& error) {
        try {
            auto lease = registry.acquire("a");
        } catch (const std::exception& failure) { error = failure.what(); }
    };
    std::string first_error;
    std::thread first([&] { request(first_error); });
    expect(gate.entered.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready,
           waking ? "the fake wake reached its failure gate" :
                    "the fake cold load reached its failure gate");

    std::string second_error;
    std::thread second([&] { request(second_error); });
    expect(wait_for([&] { return registry.status("a")->load_waiters == 1; }, std::chrono::seconds(5)),
           "the second request joined the active load or wake");
    gate.release.set_value();
    first.join();
    second.join();

    expect(!first_error.empty() && first_error == second_error &&
               first_error.find("controlled load failure") != std::string::npos,
           waking ? "requests waiting on one wake share its failure" :
                    "requests waiting on one cold load share its failure");
    expect(gate.calls == 1,
           "a request already waiting does not start an automatic retry");
    {
        auto retry = registry.acquire("a");
        expect(state_of(registry, "a") == ModelState::Loaded,
               "a later independent request retries the failed operation");
    }
    expect(gate.calls == 2,
           "the later independent request starts exactly one new operation");
    if (!waking) {
        expect(factory_calls == 2, "the cold load factory runs once per operation");
    }
}

void observer_drains_before_eviction() {
    Journal journal;
    Gate suspend_gate;
    RegistryPolicy policy;
    policy.models_max   = 1;
    policy.room_timeout = std::chrono::seconds(5);
    ModelRegistry registry(
        {model("a"), model("b")}, policy,
        [&](const ModelDefinition& definition) {
            FakeHooks hooks;
            if (definition.id == "a") { hooks.suspend_gate = &suspend_gate; }
            return std::make_unique<FakeService>(definition.id, true, journal, nullptr, hooks);
        },
        true);
    registry.load("a");
    auto observed = registry.observe("a");
    expect(observed.has_value(), "an observer leases a loaded model");

    auto next = std::async(std::launch::async, [&] { return registry.acquire("b"); });
    expect(wait_for([&] { return state_of(registry, "a") == ModelState::Unloading; },
                    std::chrono::seconds(2)),
           "eviction marks the victim Unloading before waiting for observers");
    expect(!registry.observe("a").has_value(),
           "new observers are refused once eviction begins");
    expect(suspend_gate.calls.load() == 0,
           "suspend waits until existing observer leases end");

    observed.reset();
    expect(suspend_gate.entered.get_future().wait_for(std::chrono::seconds(2)) ==
               std::future_status::ready,
           "suspend starts once the last observer releases its lease");
    bool visited_unloading = false;
    registry.for_each_service([&](const std::string& id, GenerationService&) {
        if (id == "a") { visited_unloading = true; }
    });
    expect(!visited_unloading, "for_each_service skips a model that is unloading");
    suspend_gate.release.set_value();

    auto lease_b = next.get();
    expect(state_of(registry, "a") == ModelState::Sleeping &&
               state_of(registry, "b") == ModelState::Loaded,
           "eviction finishes and admits the waiting model after the observer ends");
}

void loads_serialize_under_multiple_slots() {
    Journal journal;
    Gate load_a;
    std::atomic<int> active_loads{0};
    std::atomic<int> max_concurrent_loads{0};
    RegistryPolicy policy;
    policy.models_max   = 2;
    policy.room_timeout = std::chrono::seconds(5);
    ModelRegistry registry(
        {model("a"), model("b"), model("c")}, policy,
        [&](const ModelDefinition& definition) {
            const int active = ++active_loads;
            int prev         = max_concurrent_loads.load();
            while (active > prev && !max_concurrent_loads.compare_exchange_weak(prev, active)) {}
            if (definition.id == "a") { load_a.wait_once(); }
            auto service = std::make_unique<FakeService>(definition.id, true, journal);
            --active_loads;
            return service;
        },
        true);

    auto first = std::async(std::launch::async, [&] { return registry.acquire("a"); });
    expect(load_a.entered.get_future().wait_for(std::chrono::seconds(2)) ==
               std::future_status::ready,
           "the first cold load started");
    auto second = std::async(std::launch::async, [&] { return registry.acquire("b"); });
    expect(wait_for([&] { return registry.status("b")->waiting_for_room; },
                    std::chrono::seconds(2)),
           "the second cold load waits in the admission queue while the first loads");
    expect(max_concurrent_loads.load() == 1,
           "only one cold load runs at a time even when models_max > 1");
    load_a.release.set_value();

    auto lease_a = first.get();
    auto lease_b = second.get();
    expect(state_of(registry, "a") == ModelState::Loaded &&
               state_of(registry, "b") == ModelState::Loaded &&
               max_concurrent_loads.load() == 1,
           "both models load sequentially and remain resident together");
}

void suspend_failure_falls_back_to_unload() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max   = 1;
    policy.room_timeout = std::chrono::seconds(5);
    ModelRegistry registry(
        {model("a"), model("b")}, policy,
        [&](const ModelDefinition& definition) {
            FakeHooks hooks;
            if (definition.id == "a") {
                hooks.on_suspend = [] { throw std::runtime_error("host RAM exhausted"); };
            }
            return std::make_unique<FakeService>(definition.id, true, journal, nullptr, hooks);
        },
        true);
    registry.load("a");
    const auto started = std::chrono::steady_clock::now();
    auto lease_b       = registry.acquire("b");
    const auto elapsed = std::chrono::steady_clock::now() - started;
    expect(state_of(registry, "a") == ModelState::Unloaded && journal.alive_count("a") == 0 &&
               state_of(registry, "b") == ModelState::Loaded,
           "a non-transient suspend failure falls back to unloading the idle victim");
    expect(elapsed < std::chrono::seconds(2),
           "suspend fallback does not spin until room_timeout");
}

void eviction_time_excluded_from_room_timeout() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max   = 1;
    policy.room_timeout = std::chrono::seconds(1);
    ModelRegistry registry(
        {model("a"), model("b")}, policy,
        [&](const ModelDefinition& definition) {
            FakeHooks hooks;
            if (definition.id == "a") {
                hooks.on_suspend = [] {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
                };
            }
            return std::make_unique<FakeService>(definition.id, true, journal, nullptr, hooks);
        },
        true);
    registry.load("a");
    auto lease_b = registry.acquire("b");
    expect(state_of(registry, "a") == ModelState::Sleeping &&
               state_of(registry, "b") == ModelState::Loaded,
           "eviction duration does not count against room_timeout");
}

void stop_aborts_sleep_and_unload_waiting_for_observer() {
    {
        Journal journal;
        ModelRegistry registry({model("a")}, RegistryPolicy{}, factory(journal), true);
        registry.load("a");
        auto observed = registry.observe("a");
        auto sleeping = std::async(std::launch::async, [&] {
            try {
                registry.sleep("a", true, true);
                return false;
            } catch (const ModelLoadFailed&) { return true; }
        });
        expect(wait_for([&] { return state_of(registry, "a") == ModelState::Unloading; },
                        std::chrono::seconds(2)),
               "sleep enters Unloading while waiting for an observer");
        registry.stop();
        expect(sleeping.get(), "stop aborts a pending sleep with ModelLoadFailed");
        const auto status = registry.status("a");
        expect(status->state == ModelState::Loaded && !status->held,
               "an aborted sleep restores Loaded without setting held");
        observed.reset();
    }
    {
        Journal journal;
        ModelRegistry registry({model("a")}, RegistryPolicy{}, factory(journal), true);
        registry.load("a");
        auto observed  = registry.observe("a");
        auto unloading = std::async(std::launch::async, [&] {
            try {
                registry.unload("a");
                return false;
            } catch (const ModelLoadFailed&) { return true; }
        });
        expect(wait_for([&] { return state_of(registry, "a") == ModelState::Unloading; },
                        std::chrono::seconds(2)),
               "unload enters Unloading while waiting for an observer");
        registry.stop();
        expect(unloading.get(), "stop aborts a pending unload with ModelLoadFailed");
        expect(state_of(registry, "a") == ModelState::Loaded,
               "an aborted unload restores Loaded");
        observed.reset();
    }
}

void acquire_respects_manual_hold_during_suspend() {
    Journal journal;
    Gate suspend_gate;
    ModelRegistry registry(
        {model("a")}, RegistryPolicy{},
        [&](const ModelDefinition& definition) {
            FakeHooks hooks;
            hooks.suspend_gate = &suspend_gate;
            return std::make_unique<FakeService>(definition.id, true, journal, nullptr, hooks);
        },
        true);
    registry.load("a");
    auto hold_a = std::async(std::launch::async, [&] { registry.sleep("a", true, true); });
    expect(suspend_gate.entered.get_future().wait_for(std::chrono::seconds(2)) ==
               std::future_status::ready,
           "manual held sleep entered suspend");
    auto late_a = std::async(std::launch::async, [&] {
        try {
            (void)registry.acquire("a");
            return false;
        } catch (const ModelNotLoaded&) { return true; }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    suspend_gate.release.set_value();
    hold_a.get();
    expect(late_a.get(), "a request waiting during a held suspend respects the manual hold");
    expect(state_of(registry, "a") == ModelState::Sleeping && registry.status("a")->held,
           "the manually held sleeper stays asleep");
}

void single_model_mode() {
    Journal journal;
    ModelRegistry registry({model("only")}, RegistryPolicy{}, factory(journal), false);
    registry.load_startup_models();
    expect(state_of(registry, "only") == ModelState::Loaded, "single mode loads its model");
    auto lease = registry.acquire("");
    expect(lease.model() == "only", "a request naming no model gets the one model");
}

GenerationRequest chat(const std::vector<std::string>& turns) {
    GenerationRequest out;
    for (std::size_t index = 0; index < turns.size(); ++index) {
        ChatTurn turn;
        turn.role = index % 2 == 0 ? ninfer::ChatRole::User : ninfer::ChatRole::Assistant;
        turn.content.push_back({.kind = ContentKind::Text, .text = turns[index]});
        // Clients drop it from later requests, so it must not tell two requests apart.
        if (turn.role == ninfer::ChatRole::Assistant && index + 2 >= turns.size()) {
            turn.reasoning_content = "thinking";
        }
        out.messages.push_back(std::move(turn));
    }
    return out;
}

ModelDefinition copy(std::string id, std::string of, std::uint32_t lanes) {
    ModelDefinition out         = model(std::move(id));
    out.copy_of                 = std::move(of);
    out.options.max_concurrency = lanes;
    return out;
}

void copies_of_one_model() {
    Journal journal;
    for (const char* id : {"m", "m@2"}) { journal.failing[id] = false; }
    RegistryPolicy policy;
    policy.models_max = 0;
    ModelRegistry registry({copy("m", "", 2), copy("m@2", "m", 2)}, policy, factory(journal),
                           false);
    registry.load_startup_models();
    expect(state_of(registry, "m") == ModelState::Loaded &&
               state_of(registry, "m@2") == ModelState::Loaded,
           "every copy loads at startup");
    expect(registry.has_copies("m") && registry.has_copies("") && !registry.has_copies("m@2"),
           "requests for the model choose, a copy named by its id does not");

    const std::string document(100000, 'd');
    const auto first_turn  = conversation_marks(chat({document + "one"}));
    const auto second_turn = conversation_marks(chat({document + "one", "answer", "next"}));
    const auto third_turn =
        conversation_marks(chat({document + "one", "answer", "next", "answer 2", "and then"}));
    {
        auto a = registry.acquire("m", std::nullopt, first_turn);
        expect(a.model() == "m" && a.instance() == "m", "the first copy takes the first request");
        auto b = registry.acquire("", std::nullopt, conversation_marks(chat({"hello"})));
        expect(b.model() == "m" && b.instance() == "m@2",
               "a second conversation goes to the idle copy, under the model's name");
    }
    {
        auto other = registry.acquire("m", std::nullopt, conversation_marks(chat({"hi"})));
        expect(other.instance() == "m", "an idle server's first copy takes a new conversation");
        auto next = registry.acquire("m", std::nullopt, second_turn);
        expect(next.instance() == "m", "the next turn returns to the copy that read it");
        auto after = registry.acquire("m", std::nullopt, third_turn);
        expect(after.instance() == "m@2",
               "waiting for a lane costs more than reading 100 KB again");
    }
    {
        auto again = registry.acquire("m", std::nullopt, third_turn);
        expect(again.instance() == "m@2", "the copy that read the most of it serves");
    }
    journal.failing["m@2"] = true;
    {
        auto next = registry.acquire("m", std::nullopt, third_turn);
        expect(next.instance() == "m", "a copy whose Engine failed takes no request");
        auto named = registry.acquire("m@2");
        expect(named.instance() == "m@2", "a copy answers to its own id");
    }
    bool refused = false;
    try {
        ModelRegistry wrong({model("a"), model("b")}, policy, factory(journal), false);
    } catch (const std::invalid_argument&) { refused = true; }
    expect(refused, "a single-model server takes copies of its model only");
}

void conversation_prefixes() {
    const auto shorter = conversation_marks(chat({"a", "b", "c"}));
    const auto longer  = conversation_marks(chat({"a", "b", "c", "d", "e"}));
    expect(shorter.size() == 3 && longer.size() == 5 &&
               std::equal(shorter.begin(), shorter.end(), longer.begin()),
           "a longer conversation starts with the marks of the shorter one");
    expect(conversation_marks(chat({"ab"})) != conversation_marks(chat({"a", "b"})),
           "a message's end is part of its mark");
    GenerationRequest raw;
    raw.raw_prompt   = std::vector<RawPromptPiece>{{.text = std::string(10000, 'x')}};
    const auto marks = conversation_marks(raw);
    expect(marks.size() == 3 && marks[0].bytes == 4096 && marks.back().bytes == 10000,
           "a raw prompt has a mark every 4 KiB and at its end");
    ConversationHomes homes(2);
    homes.record(shorter);
    expect(homes.known_bytes(longer) == 3 && homes.known_bytes({shorter[0]}) == 0,
           "the marks are bounded and the oldest goes first");
}

void catalog() {
    const auto preset = ninfer::product::parse_config_text(R"(
version = 1
; shared by every model
[*]
max-context = 8192
model-suspend = true

[small]
model = /models/small.ninfer
alias = s, tiny
kv-capacity = 4096
load-on-startup = true

[big]
artifact = "/models/big.ninfer"
model-suspend = false
device-profile = off
)");
    const std::vector<ninfer::product::ArgumentLayer> router{
        {.source = "command line", .arguments = {"--kv-capacity", "16384"}}};
    const auto models = build_catalog(std::nullopt, preset, router);
    expect(models.size() == 2, "two models from the preset");
    const CatalogModel& small = models[0].id == "small" ? models[0] : models[1];
    const CatalogModel& big   = models[0].id == "small" ? models[1] : models[0];
    expect(small.artifact == "/models/small.ninfer" && small.load_on_startup,
           "path and startup flag");
    expect(small.aliases == std::vector<std::string>({"s", "tiny"}), "aliases");
    // Layers, lowest precedence first: the global section, the model's section, the router's own.
    expect(small.layers.size() == 3 && small.layers[0].source == "preset [*]" &&
               small.layers[1].source == "preset [small]" &&
               small.layers[2].source == "command line",
           "global, then model, then command line, so the command line wins");
    expect(small.layers[0].arguments ==
               std::vector<std::string>({"--max-context", "8192", "--model-suspend"}),
           "the global section's options; `version` is not an option");
    expect(small.layers[1].arguments == std::vector<std::string>({"--kv-capacity", "4096"}),
           "the model's own options, without its catalog keys");
    expect(big.artifact == "/models/big.ninfer", "quoted path");
    // `false` turns a switch off; any other word, `off` included, is the option's value.
    expect(big.layers[1].arguments ==
               std::vector<std::string>({"--no-model-suspend", "--device-profile", "off"}),
           "false is --no-KEY and off is a value");
    bool duplicate = false;
    try {
        (void)build_catalog(std::nullopt,
                            ninfer::product::parse_config_text(
                                "[a]\nmodel=/x.ninfer\nalias=b\n[b]\nmodel=/y.ninfer\n"),
                            {});
    } catch (const std::invalid_argument&) { duplicate = true; }
    expect(duplicate, "an alias may not repeat another model's id");

    const auto directory = std::filesystem::temp_directory_path() / "ninfer_catalog_test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory / "nested");
    std::ofstream(directory / "flat.ninfer") << "x";
    std::ofstream(directory / "nested" / "weights.ninfer") << "x";
    std::ofstream(directory / "readme.txt") << "x";
    const auto found = discover_models(directory);
    expect(found.size() == 2 && found[0].id == "flat" && found[1].id == "nested",
           "a models directory yields its artifacts and single-artifact subdirectories");

    // Tables lie beside the models that name them: "nested" wants d2, "flat" a table that is not
    // there, "two" holds two models.
    for (const char* name : {"nested/table-d1.ninfer", "nested/table-d2.ninfer", "table-d3.ninfer",
                             "two/x.ninfer", "two/y.ninfer", "two/table-d4.ninfer"}) {
        std::filesystem::create_directories((directory / name).parent_path());
        std::ofstream(directory / name) << "x";
    }
    const ArtifactInspector inspector =
        [](const std::filesystem::path& path) -> std::optional<CatalogArtifactInfo> {
        const std::string stem = path.stem().string();
        if (stem.starts_with("table-")) {
            return CatalogArtifactInfo{.is_table     = true,
                                       .table_family = "qwen4_ngram",
                                       .table_digest = stem.substr(6)};
        }
        if (stem == "weights") {
            return CatalogArtifactInfo{.table_family            = "qwen4_ngram",
                                       .requires_external_table = true,
                                       .table_digest            = "d2"};
        }
        if (stem == "flat") {
            return CatalogArtifactInfo{.table_family            = "qwen4_ngram",
                                       .requires_external_table = true,
                                       .table_digest            = "d9"};
        }
        return std::nullopt;
    };
    const auto told = discover_models(directory, inspector);
    expect(told.size() == 2 && told[0].id == "flat" && told[1].id == "nested",
           "tables are excluded from discovered models");
    const auto served = build_catalog(
        directory,
        ninfer::product::parse_config_text("[*]\nmodel-suspend=true\n"
                                           "[flat]\nmodel-suspend=auto\n"
                                           "[nested]\nmodel-suspend=true\n"),
        router, inspector);
    expect(served.size() == 2 && !served[0].needs_suspend && served[1].needs_suspend,
           "router-wide or auto model-suspend does not set needs_suspend, while a model's own "
           "section model-suspend=true does");
    // Without per-model model-suspend, router-wide --model-suspend still leaves needs_suspend false.
    const std::vector<ninfer::product::ArgumentLayer> router_suspend = {
        {.source = "command line", .arguments = {"--model-suspend"}}};
    const auto served_cli = build_catalog(directory, std::nullopt, router_suspend, inspector);
    expect(served_cli.size() == 2 && !served_cli[0].needs_suspend && !served_cli[1].needs_suspend,
           "router command-line --model-suspend does not set needs_suspend");
    std::filesystem::remove_all(directory);
}

// ---- Simulated memory harness for memory-aware router tests ----

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

struct SimModelSpec {
    int device                        = 0;
    std::uint64_t vram_bytes          = 0; // guaranteed peak VRAM
    std::uint64_t initial_vram_bytes  = 0; // if > 0 and < vram_bytes, starts partially backed (KV grows later)
    std::uint64_t ram_bytes           = 0;
    std::uint64_t pinned_bytes        = 0;
    bool suspendable                  = true;
    bool fail_suspend                 = false;
    std::uint64_t snapshot_bytes            = 0; // pageable snapshot bytes allocated on suspend
    std::uint64_t sleep_retained_vram_bytes = 0; // workspace/graph VRAM retained while sleeping
    std::uint64_t transient_vram_bytes      = 0;
    std::uint64_t transient_ram_bytes       = 0;
    std::chrono::milliseconds unload_delay{0};
};

struct SimMemory {
    mutable std::mutex mutex;
    std::map<int, std::uint64_t> free_vram;
    std::uint64_t free_ram    = 0;
    std::optional<std::uint64_t> free_pinned;
    int sleeping_evictions    = 0;

    void take_vram(int dev, std::uint64_t bytes) {
        std::lock_guard lock(mutex);
        free_vram[dev] = free_vram[dev] > bytes ? free_vram[dev] - bytes : 0ULL;
    }

    void give_vram(int dev, std::uint64_t bytes) {
        std::lock_guard lock(mutex);
        free_vram[dev] += bytes;
    }

    void take_host(std::uint64_t ram, std::uint64_t pinned) {
        std::lock_guard lock(mutex);
        free_ram = free_ram > ram ? free_ram - ram : 0ULL;
        if (free_pinned) { *free_pinned = *free_pinned > pinned ? *free_pinned - pinned : 0ULL; }
    }

    void give_host(std::uint64_t ram, std::uint64_t pinned) {
        std::lock_guard lock(mutex);
        free_ram += ram;
        if (free_pinned) { *free_pinned += pinned; }
    }

    SystemMemorySample probe(const std::vector<int>& devices) const {
        std::lock_guard lock(mutex);
        SystemMemorySample out;
        for (const int dev : devices) {
            const auto it = free_vram.find(dev);
            if (it != free_vram.end()) { out.device_free_bytes[dev] = it->second; }
        }
        out.host_ram_free_bytes    = free_ram;
        out.host_pinned_free_bytes = free_pinned;
        return out;
    }
};

class SimService final : public ModelService {
public:
    SimService(std::string id, SimModelSpec spec, SimMemory& mem, Journal& journal)
        : id_(std::move(id)), spec_(spec), mem_(mem), journal_(journal),
          backed_vram_(spec_.initial_vram_bytes > 0 ? spec_.initial_vram_bytes : spec_.vram_bytes) {
        mem_.take_vram(spec_.device, backed_vram_);
        mem_.take_host(spec_.ram_bytes, spec_.pinned_bytes);
        journal_.record("load " + id_);
        journal_.adjust_alive(id_, 1);
    }

    ~SimService() override {
        if (spec_.unload_delay.count() > 0) { std::this_thread::sleep_for(spec_.unload_delay); }
        mem_.give_vram(spec_.device,
                       sleeping_ ? spec_.sleep_retained_vram_bytes : backed_vram_);
        mem_.give_host(spec_.ram_bytes + (sleeping_ ? spec_.snapshot_bytes : 0ULL),
                       spec_.pinned_bytes);
        journal_.record("unload " + id_);
        journal_.adjust_alive(id_, -1);
    }

    GenerationService& service() override { throw std::logic_error("sim service"); }
    bool suspendable() const override { return spec_.suspendable; }

    void suspend() override {
        if (sleeping_) { return; }
        if (spec_.fail_suspend) { throw std::runtime_error("simulated suspend failure"); }
        const std::uint64_t released =
            backed_vram_ > spec_.sleep_retained_vram_bytes
                ? backed_vram_ - spec_.sleep_retained_vram_bytes
                : 0ULL;
        mem_.take_host(spec_.snapshot_bytes, 0);
        mem_.give_vram(spec_.device, released);
        sleeping_ = true;
        journal_.record("sleep " + id_);
    }

    void resume() override {
        if (!sleeping_) { return; }
        const std::uint64_t needed =
            backed_vram_ > spec_.sleep_retained_vram_bytes
                ? backed_vram_ - spec_.sleep_retained_vram_bytes
                : 0ULL;
        mem_.take_vram(spec_.device, needed);
        mem_.give_host(spec_.snapshot_bytes, 0);
        sleeping_ = false;
        journal_.record("wake " + id_);
    }

    void prepare_sleeping_eviction() override {
        std::lock_guard lock(mem_.mutex);
        ++mem_.sleeping_evictions;
    }

    ninfer::CurrentBackingSnapshot current_backing() const override {
        return {.devices      = {{.device       = spec_.device,
                                  .budget_bytes = sleeping_ ? spec_.sleep_retained_vram_bytes
                                                            : backed_vram_}},
                .ram_bytes    = spec_.ram_bytes + (sleeping_ ? spec_.snapshot_bytes : 0ULL),
                .pinned_bytes = spec_.pinned_bytes};
    }

    ninfer::TransitionMemoryEstimate sleep_transition() const override {
        const std::uint64_t released =
            backed_vram_ > spec_.sleep_retained_vram_bytes
                ? backed_vram_ - spec_.sleep_retained_vram_bytes
                : 0ULL;
        ninfer::TransitionMemoryEstimate t;
        t.released_devices           = {{.device = spec_.device, .budget_bytes = released}};
        t.additional_peak_ram_bytes  = spec_.snapshot_bytes;
        t.target_ram_bytes           = spec_.ram_bytes + spec_.snapshot_bytes;
        t.source_ram_bytes           = spec_.ram_bytes;
        t.source_pinned_bytes        = spec_.pinned_bytes;
        t.target_pinned_bytes        = spec_.pinned_bytes;
        return t;
    }

    ninfer::TransitionMemoryEstimate wake_transition() const override {
        const std::uint64_t needed =
            backed_vram_ > spec_.sleep_retained_vram_bytes
                ? backed_vram_ - spec_.sleep_retained_vram_bytes
                : 0ULL;
        ninfer::TransitionMemoryEstimate t;
        t.additional_peak_devices = {{.device = spec_.device, .budget_bytes = needed}};
        t.source_ram_bytes        = spec_.ram_bytes + spec_.snapshot_bytes;
        t.released_ram_bytes      = spec_.snapshot_bytes;
        t.target_ram_bytes        = spec_.ram_bytes;
        t.source_pinned_bytes     = spec_.pinned_bytes;
        t.target_pinned_bytes     = spec_.pinned_bytes;
        return t;
    }

    ninfer::TransitionMemoryEstimate unload_transition() const override {
        ninfer::TransitionMemoryEstimate t;
        t.released_devices      = {{.device       = spec_.device,
                                    .budget_bytes = sleeping_ ? spec_.sleep_retained_vram_bytes
                                                              : backed_vram_}};
        t.released_ram_bytes    = spec_.ram_bytes + (sleeping_ ? spec_.snapshot_bytes : 0ULL);
        t.released_pinned_bytes = spec_.pinned_bytes;
        return t;
    }

private:
    std::string id_;
    SimModelSpec spec_;
    SimMemory& mem_;
    Journal& journal_;
    std::uint64_t backed_vram_ = 0;
    bool sleeping_             = false;
};

LoadEstimator sim_estimator(const std::map<std::string, SimModelSpec>& specs) {
    return [specs](const ModelDefinition& def, std::optional<ninfer::EngineMemoryBudget>) {
        const SimModelSpec& s = specs.at(def.id);
        ninfer::LoadMemoryEstimate est;
        est.architecture                   = "Qwen3_5ForCausalLM";
        est.resolved_options.artifact_path = "/models/" + def.id + ".ninfer";
        est.resolved_options.device        = s.device;
        est.suspend_supported = s.suspendable;
        est.devices.push_back({.device                = s.device,
                               .steady_bytes          = s.vram_bytes,
                               .transient_peak_bytes  = s.transient_vram_bytes,
                               .peak_bytes            = s.vram_bytes + s.transient_vram_bytes,
                               .suspend_release_bytes = s.suspendable ? s.vram_bytes : 0ULL,
                               .unload_release_bytes  = s.vram_bytes});
        est.host.steady_ram_bytes             = s.ram_bytes;
        est.host.steady_pinned_bytes          = s.pinned_bytes;
        est.host.transient_ram_bytes          = s.transient_ram_bytes;
        est.host.peak_ram_bytes               = s.ram_bytes + s.transient_ram_bytes;
        est.host.peak_pinned_bytes            = s.pinned_bytes;
        est.host.suspend_additional_ram_bytes = s.snapshot_bytes;
        est.load_transition = ninfer::runtime::build_load_transition(est.devices, est.host);
        return est;
    };
}

void memory_co_residency_and_lru_eviction() {
    Journal journal;
    SimMemory mem;
    mem.free_vram[0] = 15 * kGiB; // minus 1 GiB reserve = 14 GiB usable
    mem.free_ram     = 20 * kGiB; // minus 3 GiB reserve = 17 GiB usable
    const std::map<std::string, SimModelSpec> specs{
        {"a", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = true, .snapshot_bytes = 4 * kGiB}},
        {"b", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = true, .snapshot_bytes = 4 * kGiB}},
        {"c", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = true, .snapshot_bytes = 4 * kGiB}},
    };
    RegistryPolicy policy;
    policy.models_max   = 0;
    policy.memory_aware = true;
    ModelRegistry registry(
        {model("a"), model("b"), model("c")}, policy,
        [&](const ModelDefinition& def) {
            return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
        },
        true,
        {.probe = [&](const auto& devs) { return mem.probe(devs); },
         .estimator = sim_estimator(specs)});

    expect(mem.free_vram[0] == 15 * kGiB, "no VRAM is allocated before the first request");
    {
        auto lease_a = std::make_unique<ModelRegistry::Lease>(registry.acquire("a"));
        auto lease_b = std::make_unique<ModelRegistry::Lease>(registry.acquire("b"));
        expect(state_of(registry, "a") == ModelState::Loaded &&
                   state_of(registry, "b") == ModelState::Loaded,
               "two models that fit co-reside in VRAM simultaneously");
        lease_a.reset();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        lease_b.reset();
    }
    // Now request C: 14 GiB usable, A+B use 12 GiB -> C (6 GiB) needs 4 GiB freed.
    // A is LRU (loaded first, both released), RAM has plenty -> A suspends, B stays loaded!
    {
        auto lease_c = registry.acquire("c");
        expect(state_of(registry, "a") == ModelState::Sleeping &&
                   state_of(registry, "b") == ModelState::Loaded &&
                   state_of(registry, "c") == ModelState::Loaded,
               "LRU idle model suspends when VRAM is short and RAM has room");
        expect(registry.status("a")->last_eviction_reason == "vram",
               "eviction reason records vram");
    }
}

void memory_multi_victim_and_ram_shortage_unloads_sleepers_first() {
    Journal journal;
    SimMemory mem;
    mem.free_vram[0] = 13 * kGiB; // 12 GiB usable
    mem.free_ram     = 11 * kGiB; // 8 GiB usable
    const std::map<std::string, SimModelSpec> specs{
        {"s1", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = true, .snapshot_bytes = 3 * kGiB}},
        {"s2", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = true, .snapshot_bytes = 3 * kGiB}},
        {"big", {.device = 0, .vram_bytes = 10 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = false}},
        {"ram_heavy", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 6 * kGiB, .suspendable = false}},
    };
    RegistryPolicy policy;
    policy.models_max   = 0;
    policy.memory_aware = true;
    ModelRegistry registry(
        {model("s1"), model("s2"), model("big"), model("ram_heavy")}, policy,
        [&](const ModelDefinition& def) {
            return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
        },
        true,
        {.probe = [&](const auto& devs) { return mem.probe(devs); },
         .estimator = sim_estimator(specs)});

    { auto l1 = registry.acquire("s1"); }
    { auto l2 = registry.acquire("s2"); }
    // Request big (10 GiB VRAM, 2 GiB RAM): needs BOTH s1 and s2 freed from VRAM.
    // s1 suspends (uses 3 GiB snapshot -> 4 GiB RAM left; big needs 2 GiB RAM -> fits).
    // s2 cannot suspend without leaving RAM short for big -> s2 unloads!
    {
        auto lb = registry.acquire("big");
        expect(state_of(registry, "big") == ModelState::Loaded &&
                   state_of(registry, "s1") == ModelState::Sleeping &&
                   state_of(registry, "s2") == ModelState::Unloaded,
               "multi-victim eviction suspends when RAM holds snapshot + load, then unloads");
    }
    // Now request ram_heavy (2 GiB VRAM, 6 GiB RAM). Free RAM is only 2 GiB usable.
    // Sleeping s1 holds 4 GiB RAM -> router unloads sleeping s1 first (calling
    // prepare_sleeping_eviction) and also frees big for VRAM/RAM!
    {
        auto lr = registry.acquire("ram_heavy");
        expect(state_of(registry, "ram_heavy") == ModelState::Loaded &&
                   state_of(registry, "s1") == ModelState::Unloaded && mem.sleeping_evictions == 1,
               "RAM shortage unloads eligible sleeping models with sleeping-eviction teardown");
    }
}

void memory_oversized_and_held_sleeper_diagnostics() {
    Journal journal;
    SimMemory mem;
    mem.free_vram[0] = 11 * kGiB; // 10 GiB usable
    mem.free_ram     = 11 * kGiB; // 8 GiB usable
    const std::map<std::string, SimModelSpec> specs{
        {"small", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = true, .snapshot_bytes = 4 * kGiB}},
        {"huge", {.device = 0, .vram_bytes = 12 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
        {"needs_ram", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 5 * kGiB, .suspendable = false}},
    };
    RegistryPolicy policy;
    policy.models_max   = 0;
    policy.memory_aware = true;
    ModelRegistry registry(
        {model("small"), model("huge"), model("needs_ram")}, policy,
        [&](const ModelDefinition& def) {
            return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
        },
        true,
        {.probe = [&](const auto& devs) { return mem.probe(devs); },
         .estimator = sim_estimator(specs)});

    registry.load("small");
    bool refused_huge = false;
    try {
        (void)registry.acquire("huge");
    } catch (const ModelInsufficientMemory&) { refused_huge = true; }
    expect(refused_huge && state_of(registry, "small") == ModelState::Loaded &&
               !registry.status("huge")->failed,
           "oversized model refuses before evicting resident models without marking failed");

    // Hold small asleep (consumes 6 GiB RAM; only 2 GiB usable RAM remains).
    registry.sleep("small", true, true);
    std::string held_msg;
    try {
        (void)registry.acquire("needs_ram");
    } catch (const ModelInsufficientMemory& err) { held_msg = err.what(); }
    expect(held_msg.find("small") != std::string::npos &&
               state_of(registry, "small") == ModelState::Sleeping &&
               registry.status("small")->held,
           "refusal caused by a manually held sleeper names the held model and preserves it");
}

void memory_split_gpu_skips_unrelated_victims_and_oldest_feasible() {
    Journal journal;
    SimMemory mem;
    mem.free_vram[0] = 11 * kGiB; // 10 GiB usable on GPU 0
    mem.free_vram[1] = 11 * kGiB; // 10 GiB usable on GPU 1
    mem.free_ram     = 32 * kGiB;
    mem.free_pinned  = 16 * kGiB;
    const std::map<std::string, SimModelSpec> specs{
        {"gpu0_a", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
        {"gpu1_b", {.device = 1, .vram_bytes = 8 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
        {"gpu1_c", {.device = 1, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
        {"gpu0_big", {.device = 0, .vram_bytes = 8 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
        {"gpu0_small", {.device = 0, .vram_bytes = 3 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
    };
    RegistryPolicy policy;
    policy.models_max   = 0;
    policy.memory_aware = true;
    policy.switch_after = std::chrono::seconds(2);
    policy.hold_min     = std::chrono::seconds(0);
    policy.room_timeout = std::chrono::seconds(6);
    ModelRegistry registry(
        {model("gpu0_a"), model("gpu1_b"), model("gpu1_c"), model("gpu0_big"),
         model("gpu0_small")},
        policy,
        [&](const ModelDefinition& def) {
            return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
        },
        true,
        {.probe = [&](const auto& devs) { return mem.probe(devs); },
         .estimator = sim_estimator(specs)});

    // Load gpu0_a (older) then gpu1_b (newer). Request gpu1_c -> must evict gpu1_b, NOT gpu0_a!
    { auto la = registry.acquire("gpu0_a"); }
    { auto lb = registry.acquire("gpu1_b"); }
    {
        auto lc = registry.acquire("gpu1_c");
        expect(state_of(registry, "gpu0_a") == ModelState::Loaded &&
                   state_of(registry, "gpu1_b") == ModelState::Unloaded &&
                   state_of(registry, "gpu1_c") == ModelState::Loaded,
               "GPU 1 shortage evicts GPU 1 victim and skips older unrelated GPU 0 model");
    }

    // Oldest-feasible: keep gpu0_a busy (6 GiB used, 4 GiB usable left).
    // Queue gpu0_big (needs 8 GiB, blocked), then request gpu0_small (needs 3 GiB, fits now!).
    auto busy_a = std::make_unique<ModelRegistry::Lease>(registry.acquire("gpu0_a"));
    auto big_wait = std::async(std::launch::async, [&] { return registry.acquire("gpu0_big"); });
    expect(wait_for([&] { return registry.status("gpu0_big")->waiting_for_room; },
                    std::chrono::seconds(2)),
           "large model waits while busy gpu0_a holds VRAM");
    {
        auto small_lease = registry.acquire("gpu0_small");
        expect(state_of(registry, "gpu0_small") == ModelState::Loaded &&
                   state_of(registry, "gpu0_a") == ModelState::Loaded,
               "a smaller feasible waiter loads into unreserved headroom while a larger one waits");
    }
    busy_a.reset();
    auto big_lease = big_wait.get();
    expect(state_of(registry, "gpu0_big") == ModelState::Loaded,
           "the older blocked waiter proceeds once its drain victims finish");
}

void memory_oom_retry_and_startup_group_budget() {
    Journal journal;
    SimMemory mem;
    mem.free_vram[0] = 11 * kGiB; // 10 GiB usable
    mem.free_ram     = 16 * kGiB;
    const std::map<std::string, SimModelSpec> specs{
        {"a", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
        {"b", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
    };
    // Startup group budget check: a + b (12 GiB) > 10 GiB usable -> fails before loading any!
    {
        auto ma = model("a");
        auto mb = model("b");
        ma.load_on_startup = mb.load_on_startup = true;
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        ModelRegistry reg(
            {ma, mb}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});
        bool refused = false;
        try {
            reg.load_startup_models();
        } catch (const ModelInsufficientMemory&) { refused = true; }
        expect(refused && journal.snapshot_calls().empty(),
               "startup group exceeding VRAM budget fails before loading any model");
    }
    // External OOM retry: b fails first attempt with OOM while idle a is resident -> evicts a and retries.
    {
        SimMemory oom_mem;
        oom_mem.free_vram[0] = 15 * kGiB;
        oom_mem.free_ram     = 16 * kGiB;
        std::atomic<int> b_attempts{0};
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        ModelRegistry reg(
            {model("a"), model("b")}, policy,
            [&](const ModelDefinition& def) {
                if (def.id == "b" && ++b_attempts == 1) {
                    throw std::runtime_error("simulated external OOM");
                }
                return std::make_unique<SimService>(def.id, specs.at(def.id), oom_mem, journal);
            },
            true,
            {.probe          = [&](const auto& devs) { return oom_mem.probe(devs); },
             .estimator      = sim_estimator(specs),
             .is_oom_failure = [](const std::exception& err) {
                 return std::string(err.what()).find("OOM") != std::string::npos;
             }});
        { auto la = reg.acquire("a"); }
        auto lb = reg.acquire("b");
        expect(b_attempts.load() == 2 && state_of(reg, "a") == ModelState::Unloaded &&
                   state_of(reg, "b") == ModelState::Loaded,
               "external OOM evicts an eligible idle model and retries cleanly");
    }
}

void memory_simultaneous_loads_failed_retry_and_repeated_cycles() {
    Journal journal;
    SimMemory mem;
    mem.free_vram[0] = 15 * kGiB; // 14 GiB usable
    mem.free_ram     = 20 * kGiB; // 17 GiB usable
    mem.free_pinned  = 16 * kGiB;
    const std::map<std::string, SimModelSpec> specs{
        {"a", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .pinned_bytes = 1 * kGiB, .suspendable = false}},
        {"b", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .pinned_bytes = 1 * kGiB, .suspendable = false}},
        {"c", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .pinned_bytes = 1 * kGiB, .suspendable = false}},
        {"flaky", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB, .pinned_bytes = 0, .suspendable = false}},
    };
    std::atomic<int> active_loads{0};
    std::atomic<int> max_concurrent_loads{0};
    std::atomic<int> flaky_attempts{0};

    RegistryPolicy policy;
    policy.models_max   = 0;
    policy.memory_aware = true;
    ModelRegistry registry(
        {model("a"), model("b"), model("c"), model("flaky")}, policy,
        [&](const ModelDefinition& def) {
            const int cur = ++active_loads;
            int prev      = max_concurrent_loads.load();
            while (cur > prev && !max_concurrent_loads.compare_exchange_weak(prev, cur)) {}
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            --active_loads;
            if (def.id == "flaky" && ++flaky_attempts == 1) {
                throw std::runtime_error("transient load failure");
            }
            return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
        },
        true,
        {.probe = [&](const auto& devs) { return mem.probe(devs); },
         .estimator = sim_estimator(specs)});

    // Simultaneous cold loads of A and B run one at a time without duplicate allocations.
    auto fa = std::async(std::launch::async, [&] { return registry.acquire("a"); });
    auto fb = std::async(std::launch::async, [&] { return registry.acquire("b"); });
    auto la = fa.get();
    auto lb = fb.get();
    expect(max_concurrent_loads.load() == 1 && state_of(registry, "a") == ModelState::Loaded &&
               state_of(registry, "b") == ModelState::Loaded,
           "simultaneous cold loads in memory-aware mode serialize cleanly");
    const std::size_t calls_after_ab = journal.snapshot_calls().size();
    { auto la2 = registry.acquire("a"); }
    expect(journal.snapshot_calls().size() == calls_after_ab,
           "requesting a resident model twice reuses the first load");
    la = {};
    lb = {};

    // Repeated load and eviction cycles stay bounded with zero simulated leak.
    for (int cycle = 0; cycle < 12; ++cycle) {
        const char* id = (cycle % 3 == 0) ? "a" : (cycle % 3 == 1 ? "b" : "c");
        auto lease     = registry.acquire(id);
        expect(state_of(registry, id) == ModelState::Loaded, "cycled model loads");
    }
    registry.unload("a");
    registry.unload("b");
    registry.unload("c");
    expect(mem.free_vram[0] == 15 * kGiB && mem.free_ram == 20 * kGiB &&
               *mem.free_pinned == 16 * kGiB,
           "repeated load and eviction cycles return VRAM, RAM, and pinned memory cleanly");

    // Failed load releases reservations and allows a later retry to succeed.
    bool failed_once = false;
    try {
        (void)registry.acquire("flaky");
    } catch (const ModelLoadFailed&) { failed_once = true; }
    expect(failed_once && registry.status("flaky")->failed &&
               state_of(registry, "flaky") == ModelState::Unloaded,
           "failed cold load marks slot failed and stays unloaded");
    {
        auto retry = registry.acquire("flaky");
        expect(state_of(registry, "flaky") == ModelState::Loaded &&
                   !registry.status("flaky")->failed,
               "later retry after failed load succeeds and clears failure flag");
    }
}

void memory_unbacked_kv_growth_and_pinned_only_shortage() {
    // 1. Unbacked KV growth: Model A guarantees 8 GiB peak but backs only 4 GiB initially.
    // Free VRAM is 13 GiB (12 GiB usable). After A loads, live free is 9 GiB (8 GiB usable),
    // MINUS A's 4 GiB unbacked KV growth commitment = only 4 GiB usable left!
    // Model B (6 GiB) MUST evict A instead of stealing A's KV growth room; Model C (4 GiB) fits!
    {
        Journal journal;
        SimMemory mem;
        mem.free_vram[0] = 13 * kGiB; // 12 GiB usable
        mem.free_ram     = 20 * kGiB;
        const std::map<std::string, SimModelSpec> specs{
            {"a", {.device = 0, .vram_bytes = 8 * kGiB, .initial_vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
            {"c", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
            {"b", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        ModelRegistry reg(
            {model("a"), model("c"), model("b")}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        { auto la = reg.acquire("a"); }
        // C (4 GiB) fits beside A's 8 GiB guaranteed peak (4 + 8 == 12 GiB usable).
        {
            auto lc = reg.acquire("c");
            expect(state_of(reg, "a") == ModelState::Loaded &&
                       state_of(reg, "c") == ModelState::Loaded,
                   "second model fits within remaining VRAM after accounting for unbacked KV growth");
            // Simulate A growing KV by its remaining 4 GiB: stays >= 1 GiB reserve!
            mem.take_vram(0, 4 * kGiB);
            expect(mem.free_vram[0] >= 1 * kGiB,
                   "A grows to its full guaranteed KV peak without breaching VRAM reserve");
            mem.give_vram(0, 4 * kGiB);
        }
        reg.unload("c");
        // B (6 GiB) exceeds 4 GiB usable left after A's unbacked commitment -> must evict A!
        {
            auto lb = reg.acquire("b");
            expect(state_of(reg, "a") == ModelState::Unloaded &&
                       state_of(reg, "b") == ModelState::Loaded,
                   "router does not steal a resident model's unbacked KV growth commitment");
        }
    }

    // 2. Pinned-RAM-only exhaustion: plenty of VRAM and pageable RAM, tight pinned limit.
    // non_pinned is older (LRU), pinned_a is newer; pinned_b needs pinned RAM -> must evict
    // pinned_a (reason pinned_memory) and skip non_pinned!
    {
        Journal journal;
        SimMemory mem;
        mem.free_vram[0] = 32 * kGiB;
        mem.free_ram     = 64 * kGiB;
        mem.free_pinned  = 8 * kGiB;
        const std::map<std::string, SimModelSpec> specs{
            {"non_pinned", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 2 * kGiB, .pinned_bytes = 0, .suspendable = false}},
            {"pinned_a", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 6 * kGiB, .pinned_bytes = 6 * kGiB, .suspendable = false}},
            {"pinned_b", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 6 * kGiB, .pinned_bytes = 6 * kGiB, .suspendable = false}},
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        ModelRegistry reg(
            {model("non_pinned"), model("pinned_a"), model("pinned_b")}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        { auto l0 = reg.acquire("non_pinned"); }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        { auto l1 = reg.acquire("pinned_a"); }
        {
            auto l2 = reg.acquire("pinned_b");
            expect(state_of(reg, "non_pinned") == ModelState::Loaded &&
                       state_of(reg, "pinned_a") == ModelState::Unloaded &&
                       state_of(reg, "pinned_b") == ModelState::Loaded &&
                       reg.status("pinned_a")->last_eviction_reason == "pinned_memory",
                   "pinned-only shortage evicts pinned victim and skips older non-pinned model");
        }
    }
}

void memory_multi_victim_drain_polling_timeout_and_failed_sleep() {
    // 1. Multi-victim drain reservation + competing smaller waiter + continuous polling.
    {
        Journal journal;
        SimMemory mem;
        mem.free_vram[0] = 13 * kGiB; // 12 GiB usable
        mem.free_ram     = 32 * kGiB;
        const std::map<std::string, SimModelSpec> specs{
            {"a", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
            {"b", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
            {"small", {.device = 0, .vram_bytes = 3 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
            {"big", {.device = 0, .vram_bytes = 10 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        policy.switch_after = std::chrono::seconds(1);
        policy.hold_min     = std::chrono::seconds(0);
        policy.room_timeout = std::chrono::seconds(6);
        ModelRegistry reg(
            {model("a"), model("b"), model("small"), model("big")}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        auto lease_a = std::make_unique<ModelRegistry::Lease>(reg.acquire("a"));
        auto lease_b = std::make_unique<ModelRegistry::Lease>(reg.acquire("b"));

        std::atomic<bool> stop_polling{false};
        std::thread poller([&] {
            while (!stop_polling.load(std::memory_order_relaxed)) {
                (void)reg.status();
                (void)reg.observe("a");
                (void)reg.observe("b");
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });

        auto big_wait = std::async(std::launch::async, [&] { return reg.acquire("big"); });
        // Wait until switch_after expires and BOTH a and b enter draining with reservation active.
        expect(wait_for([&] { return reg.status("a")->draining && reg.status("b")->draining; },
                        std::chrono::seconds(3)),
               "blocked waiter drains both busy victims needed to cover its VRAM deficit");

        // Now start a competing small request (3 GiB): because big holds a drain reservation for
        // its 10 GiB demand, small MUST NOT steal the 4 GiB headroom and starve big!
        auto small_wait = std::async(std::launch::async, [&] { return reg.acquire("small"); });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        expect(state_of(reg, "small") != ModelState::Loaded,
               "drain reservation prevents a competing smaller waiter from starving the draining owner");

        lease_a.reset();
        lease_b.reset();
        auto big_lease = big_wait.get();
        expect(state_of(reg, "big") == ModelState::Loaded,
               "draining owner loads once its busy victims finish");
        big_lease = {};
        auto small_lease = small_wait.get();
        expect(state_of(reg, "small") == ModelState::Loaded,
               "competing waiter succeeds after draining owner releases its reservation");

        stop_polling.store(true, std::memory_order_relaxed);
        poller.join();
    }

    // 2. Eviction time excluded from room_timeout + failed sleep fallback in memory-aware mode.
    {
        Journal journal;
        SimMemory mem;
        mem.free_vram[0] = 11 * kGiB; // 10 GiB usable
        mem.free_ram     = 32 * kGiB;
        const std::map<std::string, SimModelSpec> specs{
            {"s1", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = true, .fail_suspend = true, .snapshot_bytes = 2 * kGiB, .unload_delay = std::chrono::milliseconds(700)}},
            {"s2", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false, .unload_delay = std::chrono::milliseconds(700)}},
            {"big", {.device = 0, .vram_bytes = 9 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        policy.room_timeout = std::chrono::seconds(1); // shorter than 2 * 700ms eviction chain!
        ModelRegistry reg(
            {model("s1"), model("s2"), model("big")}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        { auto l1 = reg.acquire("s1"); }
        { auto l2 = reg.acquire("s2"); }
        auto lb = reg.acquire("big");
        expect(state_of(reg, "big") == ModelState::Loaded &&
                   state_of(reg, "s1") == ModelState::Unloaded &&
                   state_of(reg, "s2") == ModelState::Unloaded,
               "failed sleep falls back to unload and long multi-victim eviction chain is excluded from room_timeout");
    }

    // 3. Estimator configuration error (e.g. unsupported --model-suspend family) wraps cleanly as
    // ModelLoadFailed and records slot failure instead of leaking an unhandled exception.
    {
        Journal journal;
        SimMemory mem;
        mem.free_vram[0] = 16 * kGiB;
        mem.free_ram     = 32 * kGiB;
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        ModelRegistry reg(
            {model("unsupported")}, policy,
            [&](const ModelDefinition&) -> std::unique_ptr<ModelService> {
                throw std::logic_error("factory must not run when estimator rejects options");
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = [](const ModelDefinition&, std::optional<ninfer::EngineMemoryBudget>)
                 -> ninfer::LoadMemoryEstimate {
                 throw std::invalid_argument(
                     "--model-suspend applies to Qwen3_5ForCausalLM and Qwen3_5MoeForCausalLM "
                     "artifacts");
             }});
        std::string message;
        try {
            (void)reg.acquire("unsupported");
        } catch (const ModelLoadFailed& error) { message = error.what(); }
        expect(message.find("--model-suspend") != std::string::npos &&
                   reg.status("unsupported")->failed &&
                   reg.status("unsupported")->last_error.find("--model-suspend") !=
                       std::string::npos,
               "estimator option errors wrap as ModelLoadFailed and record last_error");
    }
}

void memory_concurrent_loading_coordination() {
    // 1. Fixed N=2 concurrent loading: A and B fit together and overlap while resident C remains
    // immediately acquirable without waiting on either load.
    {
        Journal journal;
        SimMemory mem;
        mem.free_vram[0] = 20 * kGiB; // 19 GiB usable
        mem.free_ram     = 32 * kGiB;
        const std::map<std::string, SimModelSpec> specs{
            {"c", {.device = 0, .vram_bytes = 3 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
            {"a", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = false}},
            {"b", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = false}},
        };
        std::mutex barrier_mu;
        std::condition_variable barrier_cv;
        int in_flight            = 0;
        int max_concurrent_loads = 0;
        bool release_ab          = false;

        RegistryPolicy policy;
        policy.models_max       = 0;
        policy.memory_aware     = true;
        policy.load_concurrency = 2;
        ModelRegistry reg(
            {model("c"), model("a"), model("b")}, policy,
            [&](const ModelDefinition& def) {
                if (def.id == "a" || def.id == "b") {
                    std::unique_lock lk(barrier_mu);
                    ++in_flight;
                    max_concurrent_loads = std::max(max_concurrent_loads, in_flight);
                    barrier_cv.notify_all();
                    barrier_cv.wait_for(lk, std::chrono::seconds(3), [&] { return release_ab; });
                    --in_flight;
                }
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        // Pre-load C so we can check resident inference independence during concurrent loads.
        { auto lc0 = reg.acquire("c"); }

        auto fa = std::async(std::launch::async, [&] { return reg.acquire("a"); });
        auto fb = std::async(std::launch::async, [&] { return reg.acquire("b"); });
        {
            std::unique_lock lk(barrier_mu);
            expect(barrier_cv.wait_for(lk, std::chrono::seconds(3),
                                       [&] { return in_flight == 2; }),
                   "load_concurrency=2 admits both A and B simultaneously when reservations fit");
        }
        // Resident C acquires immediately while both A and B are loading!
        {
            const auto t0 = std::chrono::steady_clock::now();
            auto lc       = reg.acquire("c");
            const auto dt = std::chrono::steady_clock::now() - t0;
            expect(lc.model() == "c" && dt < std::chrono::milliseconds(500),
                   "resident model acquisition does not block behind concurrent loads");
        }
        {
            std::lock_guard lk(barrier_mu);
            release_ab = true;
        }
        barrier_cv.notify_all();
        auto la = fa.get();
        auto lb = fb.get();
        expect(max_concurrent_loads == 2 && state_of(reg, "a") == ModelState::Loaded &&
                   state_of(reg, "b") == ModelState::Loaded &&
                   state_of(reg, "c") == ModelState::Loaded,
               "concurrent loads complete cleanly alongside resident model");
    }

    // 2. Reservation accuracy under tight VRAM and tight RAM: A and B each fit alone, NOT together.
    // Even with load_concurrency=2, reservation accounting forces safe serialization (max == 1).
    {
        Journal journal;
        SimMemory mem;
        mem.free_vram[0] = 11 * kGiB; // 10 GiB usable: 6 + 6 = 12 > 10!
        mem.free_ram     = 32 * kGiB;
        const std::map<std::string, SimModelSpec> specs{
            {"a", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
            {"b", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
        };
        std::atomic<int> in_flight{0};
        std::atomic<int> max_concurrent{0};

        RegistryPolicy policy;
        policy.models_max       = 0;
        policy.memory_aware     = true;
        policy.load_concurrency = 2;
        ModelRegistry reg(
            {model("a"), model("b")}, policy,
            [&](const ModelDefinition& def) {
                const int cur = in_flight.fetch_add(1) + 1;
                int prev      = max_concurrent.load();
                while (cur > prev && !max_concurrent.compare_exchange_weak(prev, cur)) {}
                std::this_thread::sleep_for(std::chrono::milliseconds(80));
                auto svc = std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
                in_flight.fetch_sub(1);
                return svc;
            },
            true,
            {.probe = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        auto fa = std::async(std::launch::async, [&] {
            auto lease = reg.acquire("a");
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            return lease.model();
        });
        auto fb = std::async(std::launch::async, [&] {
            auto lease = reg.acquire("b");
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            return lease.model();
        });
        expect(fa.get() == "a" && fb.get() == "b" && max_concurrent.load() == 1,
               "tight VRAM reservation serializes A and B safely instead of overcommitting");
        expect(mem.free_vram[0] >= 1 * kGiB,
               "serialized fallback preserves VRAM reserve throughout");
    }

    // 3. Auto concurrency: overlaps loads on disjoint GPUs (GPU 0 + GPU 1) and stays sequential on
    // a shared GPU (GPU 0 + GPU 0). Also covers parallel startup group loading on disjoint GPUs.
    {
        Journal journal;
        SimMemory mem;
        mem.free_vram[0] = 16 * kGiB;
        mem.free_vram[1] = 16 * kGiB;
        mem.free_ram     = 32 * kGiB;
        const std::map<std::string, SimModelSpec> specs{
            {"a0", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = false}},
            {"b0", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = false}},
            {"a1", {.device = 1, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = false}},
        };
        std::atomic<int> in_flight{0};
        std::atomic<int> max_concurrent{0};

        ModelDefinition d_a0 = model("a0");
        d_a0.load_on_startup = true;
        ModelDefinition d_a1 = model("a1");
        d_a1.load_on_startup = true;

        RegistryPolicy policy;
        policy.models_max            = 0;
        policy.memory_aware          = true;
        policy.load_concurrency      = 0;
        policy.load_concurrency_auto = true;
        ModelRegistry reg(
            {d_a0, model("b0"), d_a1}, policy,
            [&](const ModelDefinition& def) {
                const int cur = in_flight.fetch_add(1) + 1;
                int prev      = max_concurrent.load();
                while (cur > prev && !max_concurrent.compare_exchange_weak(prev, cur)) {}
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                auto svc = std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
                in_flight.fetch_sub(1);
                return svc;
            },
            true,
            {.probe = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        // Startup group loads a0 (GPU 0) and a1 (GPU 1) concurrently under auto mode.
        reg.load_startup_models();
        expect(max_concurrent.load() == 2 && state_of(reg, "a0") == ModelState::Loaded &&
                   state_of(reg, "a1") == ModelState::Loaded,
               "auto load concurrency overlaps disjoint-GPU startup loads");

        reg.unload("a0");
        reg.unload("a1");
        max_concurrent.store(0);

        // Two models targeting the same GPU 0 stay sequential under auto mode.
        auto f_a0 = std::async(std::launch::async, [&] { return reg.acquire("a0"); });
        auto f_b0 = std::async(std::launch::async, [&] { return reg.acquire("b0"); });
        auto l_a0 = f_a0.get();
        auto l_b0 = f_b0.get();
        expect(max_concurrent.load() == 1 && state_of(reg, "a0") == ModelState::Loaded &&
                   state_of(reg, "b0") == ModelState::Loaded,
               "auto load concurrency keeps shared-GPU loads sequential");
    }

    // 4. Failure isolation during concurrent load: A fails while B loads concurrently; B finishes
    // unaffected, A releases its reservation cleanly, and A succeeds on retry.
    {
        Journal journal;
        SimMemory mem;
        mem.free_vram[0] = 16 * kGiB;
        mem.free_ram     = 32 * kGiB;
        const std::map<std::string, SimModelSpec> specs{
            {"fail_once", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = false}},
            {"ok_peer", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = false}},
        };
        std::mutex barrier_mu;
        std::condition_variable barrier_cv;
        int entered              = 0;
        std::atomic<int> fail_ct{0};

        RegistryPolicy policy;
        policy.models_max       = 0;
        policy.memory_aware     = true;
        policy.load_concurrency = 2;
        ModelRegistry reg(
            {model("fail_once"), model("ok_peer")}, policy,
            [&](const ModelDefinition& def) {
                {
                    std::unique_lock lk(barrier_mu);
                    ++entered;
                    barrier_cv.notify_all();
                    if (entered < 2) {
                        barrier_cv.wait_for(lk, std::chrono::seconds(2),
                                            [&] { return entered >= 2; });
                    }
                }
                if (def.id == "fail_once" && fail_ct.fetch_add(1) == 0) {
                    throw std::runtime_error("injected concurrent load failure");
                }
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        auto f_fail = std::async(std::launch::async, [&] {
            try {
                (void)reg.acquire("fail_once");
                return false;
            } catch (const ModelLoadFailed&) { return true; }
        });
        auto f_ok = std::async(std::launch::async, [&] { return reg.acquire("ok_peer"); });

        expect(f_fail.get(), "failing concurrent load throws ModelLoadFailed");
        auto l_ok = f_ok.get();
        expect(state_of(reg, "ok_peer") == ModelState::Loaded &&
                   state_of(reg, "fail_once") == ModelState::Unloaded &&
                   reg.status("fail_once")->failed,
               "concurrent failure stays isolated from healthy peer load");
        auto l_retry = reg.acquire("fail_once");
        expect(state_of(reg, "fail_once") == ModelState::Loaded &&
                   !reg.status("fail_once")->failed,
               "retry after concurrent failure succeeds with reservation released");
    }

    // 5. Concurrent wake on GPU 0 and cold load on GPU 1 under auto mode.
    {
        Journal journal;
        SimMemory mem;
        mem.free_vram[0] = 16 * kGiB;
        mem.free_vram[1] = 16 * kGiB;
        mem.free_ram     = 32 * kGiB;
        const std::map<std::string, SimModelSpec> specs{
            {"sleeper", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = true, .snapshot_bytes = 1 * kGiB}},
            {"cold_gpu1", {.device = 1, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = false}},
        };

        RegistryPolicy policy;
        policy.models_max            = 0;
        policy.memory_aware          = true;
        policy.load_concurrency      = 0;
        policy.load_concurrency_auto = true;
        ModelRegistry reg(
            {model("sleeper"), model("cold_gpu1")}, policy,
            [&](const ModelDefinition& def) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        { auto l = reg.acquire("sleeper"); }
        reg.sleep("sleeper", false, true);
        expect(state_of(reg, "sleeper") == ModelState::Sleeping, "sleeper enters sleep state");

        auto f_wake = std::async(std::launch::async, [&] { return reg.acquire("sleeper"); });
        auto f_cold = std::async(std::launch::async, [&] { return reg.acquire("cold_gpu1"); });
        auto l_wake = f_wake.get();
        auto l_cold = f_cold.get();
        expect(state_of(reg, "sleeper") == ModelState::Loaded &&
                   state_of(reg, "cold_gpu1") == ModelState::Loaded,
               "concurrent wake on GPU 0 and cold load on GPU 1 both succeed cleanly");
    }

    // 6. Router operational log events and Prometheus metrics snapshot counters.
    {
        Journal journal;
        SimMemory mem;
        mem.free_vram[0] = 11 * kGiB; // 10 GiB usable
        mem.free_ram     = 32 * kGiB;
        const std::map<std::string, SimModelSpec> specs{
            {"m1", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = true, .snapshot_bytes = 1 * kGiB}},
            {"m2", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = false}},
            {"huge", {.device = 0, .vram_bytes = 14 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = false}},
        };
        std::mutex ev_mu;
        std::vector<std::string> ev_names;
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        ModelRegistry reg(
            {model("m1"), model("m2"), model("huge")}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs),
             .on_event  = [&](std::string_view ev, std::string_view, std::string_view) {
                 std::lock_guard lk(ev_mu);
                 ev_names.emplace_back(ev);
             }});

        { auto l1 = reg.acquire("m1"); }
        // m2 triggers VRAM suspend of m1.
        { auto l2 = reg.acquire("m2"); }
        // Waking m1 unloads non-suspendable m2 and wakes m1.
        { auto l1w = reg.acquire("m1"); }
        // huge triggers memory_shortage refusal.
        bool refused = false;
        try {
            (void)reg.acquire("huge");
        } catch (const ModelInsufficientMemory&) { refused = true; }
        expect(refused, "oversized model triggers ModelInsufficientMemory");

        const RouterMetricsSnapshot m = reg.metrics();
        expect(m.loads_total == 2 && m.wakes_total == 1 && m.suspensions_total == 1 &&
                   m.evictions_total == 1 && m.memory_shortages_total == 1 &&
                   m.models_loaded == 1 && m.models_sleeping == 0 && m.models_loading == 0,
               "router metrics snapshot tracks loads, wakes, suspensions, evictions, and shortages");
        auto has_event = [&](std::string_view name) {
            return std::find(ev_names.begin(), ev_names.end(), name) != ev_names.end();
        };
        expect(has_event("load_admitted") && has_event("load_complete") && has_event("suspend") &&
                   has_event("evict") && has_event("wake_admitted") && has_event("wake_complete") &&
                   has_event("memory_shortage"),
               "router log observer receives all lifecycle and shortage events");
    }

    // 7. Elastic host RAM / WDDM pin admission: evict idle models first, then admit on the
    // non-elastic floor when the host has less RAM than full nominal expert + cache size.
    {
        Journal journal;
        SimMemory mem;
        mem.free_vram[0] = 11 * kGiB; // 10 GiB usable
        mem.free_ram     = 10 * kGiB; // 7 GiB usable after 3 GiB default RAM reserve
        mem.free_pinned  = 6 * kGiB;
        const std::map<std::string, SimModelSpec> specs{
            {"qwen4", {.device = 0, .vram_bytes = 5 * kGiB, .ram_bytes = 5 * kGiB, .pinned_bytes = 5 * kGiB, .suspendable = false}},
            {"gemma4", {.device = 0, .vram_bytes = 5 * kGiB, .ram_bytes = 5 * kGiB, .pinned_bytes = 5 * kGiB, .suspendable = false}},
            {"rigid", {.device = 0, .vram_bytes = 5 * kGiB, .ram_bytes = 21 * kGiB, .pinned_bytes = 21 * kGiB, .suspendable = false}},
        };
        auto elastic_estimator = [&](const ModelDefinition& def,
                                     std::optional<ninfer::EngineMemoryBudget>) {
            ninfer::LoadMemoryEstimate est = sim_estimator(specs)(def, std::nullopt);
            if (def.id == "qwen4" || def.id == "gemma4") {
                est.host.steady_ram_bytes     = 21 * kGiB;
                est.host.steady_pinned_bytes  = 21 * kGiB;
                est.host.peak_ram_bytes       = 21 * kGiB;
                est.host.peak_pinned_bytes    = 21 * kGiB;
                est.host.elastic_ram_bytes    = 20 * kGiB + 512 * kMiB;
                est.host.elastic_pinned_bytes = 20 * kGiB + 512 * kMiB;
                est.load_transition           = ninfer::runtime::build_load_transition(est.devices, est.host);
            }
            return est;
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        ModelRegistry reg(
            {model("qwen4"), model("gemma4"), model("rigid")}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = elastic_estimator});

        // Empty router admits qwen4 on its elastic floor despite 21 GiB nominal vs 7 GiB free RAM.
        { auto lq = reg.acquire("qwen4"); }
        // Switching to gemma4 evicts idle qwen4 first, then admits gemma4 cleanly.
        { auto lg = reg.acquire("gemma4"); }
        const RouterMetricsSnapshot m = reg.metrics();
        expect(m.loads_total == 2 && m.evictions_total == 1 && m.models_loaded == 1,
               "elastic host admission loads into tight RAM and evicts idle models before switching");
        // A non-elastic 21 GiB model still refuses with ModelInsufficientMemory.
        bool refused_rigid = false;
        try {
            (void)reg.acquire("rigid");
        } catch (const ModelInsufficientMemory&) { refused_rigid = true; }
        expect(refused_rigid, "non-elastic oversized RAM demand still refuses with ModelInsufficientMemory");
    }
}

void review_followup_regressions() {
    // 1. A sleeping model that retains GPU workspace/graph VRAM must be unloaded when a VRAM
    // deficit requires its retained bytes, instead of stalling until room_timeout.
    {
        SimMemory mem;
        mem.free_vram[0] = 11 * kGiB; // 10 GiB usable after 1 GiB reserve
        mem.free_ram     = 64 * kGiB;
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"sleeper",
             {.device                    = 0,
              .vram_bytes                = 6 * kGiB,
              .ram_bytes                 = 1 * kGiB,
              .suspendable               = true,
              .snapshot_bytes            = 2 * kGiB,
              .sleep_retained_vram_bytes = 2 * kGiB}},
            {"large", {.device = 0, .vram_bytes = 9 * kGiB, .ram_bytes = 1 * kGiB}},
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        policy.room_timeout = std::chrono::seconds(2);
        ModelRegistry reg(
            {model("sleeper"), model("large")}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        { auto l = reg.acquire("sleeper"); }
        // Put sleeper to sleep explicitly, then request "large" (9 GiB) which needs the 2 GiB
        // retained by the sleeper in addition to the 8 GiB usable VRAM.
        reg.sleep("sleeper", false, false);
        { auto l = reg.acquire("large"); }
        expect(mem.sleeping_evictions == 1,
               "sleeping model with retained VRAM is unloaded for device deficit");
        expect(reg.metrics().models_loaded == 1 && reg.metrics().models_sleeping == 0,
               "large model loads cleanly after unloading sleeper for VRAM");

        // When sleeper is Loaded and suspending it alone cannot cover the deficit with no other
        // idle victim, unload directly instead of suspending then immediately unloading (Opus #10).
        reg.unload("large");
        { auto l = reg.acquire("sleeper"); }
        const std::uint64_t suspends_before = reg.metrics().suspensions_total;
        { auto l = reg.acquire("large"); }
        expect(reg.metrics().suspensions_total == suspends_before,
               "victim is unloaded directly when suspend alone cannot cover VRAM deficit");
    }

    // 2. Startup group with transient upload staging (peak > steady): both models pass pre-check
    // and load sequentially without draining the first startup model.
    {
        SimMemory mem;
        mem.free_vram[0] = 14 * kGiB; // 13 GiB usable after 1 GiB reserve
        mem.free_ram     = 64 * kGiB;
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"s1", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB}},
            {"s2", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB}},
        };
        const auto transient_est = [&](const ModelDefinition& def,
                                       const std::optional<ninfer::EngineMemoryBudget>&) {
            ninfer::LoadMemoryEstimate est = sim_estimator(specs)(def, std::nullopt);
            est.devices[0].steady_bytes    = 6 * kGiB;
            est.devices[0].peak_bytes      = 7 * kGiB; // +1 GiB transient upload staging
            est.load_transition = ninfer::runtime::build_load_transition(est.devices, est.host);
            return est;
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        ModelDefinition s1 = model("s1");
        ModelDefinition s2 = model("s2");
        s1.load_on_startup = true;
        s2.load_on_startup = true;
        ModelRegistry reg(
            {std::move(s1), std::move(s2)}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = transient_est});

        reg.load_startup_models();
        expect(reg.metrics().models_loaded == 2 && reg.metrics().evictions_total == 0,
               "startup group with transient staging loads both models without draining");
    }

    // 3. Preset sections reject router-only memory flags in build_catalog.
    {
        const std::filesystem::path dir =
            std::filesystem::temp_directory_path() / "ninfer_catalog_router_flag_reject";
        std::filesystem::create_directories(dir);
        const std::filesystem::path preset_path = dir / "bad.ini";
        {
            std::ofstream out(preset_path);
            out << "[m1]\nmodel = /models/m1.ninfer\nmodels-vram-reserve-mib = 2048\n";
        }
        bool threw = false;
        try {
            const auto cfg = ninfer::product::read_config_file(preset_path);
            (void)build_catalog(std::nullopt, cfg, {});
        } catch (const std::invalid_argument&) { threw = true; }
        std::filesystem::remove_all(dir);
        expect(threw, "per-model preset section rejects models-vram-reserve-mib");

        std::filesystem::create_directories(dir);
        {
            std::ofstream out(preset_path);
            out << "[m1]\nmodel = /models/m1.ninfer\nmodels-max = 2\n";
        }
        bool threw_max = false;
        try {
            const auto cfg = ninfer::product::read_config_file(preset_path);
            (void)build_catalog(std::nullopt, cfg, {});
        } catch (const std::invalid_argument&) { threw_max = true; }
        std::filesystem::remove_all(dir);
        expect(threw_max, "per-model preset section rejects models-max");
    }

    // 4. OOM recovery retries at most once even when multiple idle models remain.
    {
        SimMemory mem;
        mem.free_vram[0] = 24 * kGiB;
        mem.free_ram     = 64 * kGiB;
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"idle1", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 1 * kGiB}},
            {"idle2", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 1 * kGiB}},
            {"oom",   {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 1 * kGiB}},
        };
        int oom_attempts = 0;
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        ModelRegistry reg(
            {model("idle1"), model("idle2"), model("oom")}, policy,
            [&](const ModelDefinition& def) {
                if (def.id == "oom") {
                    ++oom_attempts;
                    throw std::runtime_error("simulated device OOM");
                }
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe          = [&](const auto& devs) { return mem.probe(devs); },
             .estimator      = sim_estimator(specs),
             .is_oom_failure = [](const std::exception&) { return true; }});

        { auto l1 = reg.acquire("idle1"); }
        { auto l2 = reg.acquire("idle2"); }
        bool failed = false;
        try {
            (void)reg.acquire("oom");
        } catch (const ModelLoadFailed&) { failed = true; }
        expect(failed && oom_attempts == 2 && reg.metrics().oom_recoveries_total == 1,
               "OOM recovery evicts one victim and retries once");
    }

    // 5. Idle suspension respects the maximum host headroom across all resident models.
    {
        SimMemory mem;
        mem.free_vram[0] = 24 * kGiB;
        mem.free_ram     = 9 * kGiB; // After both load (1+1 GiB), 7 GiB free
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"sleeper",
             {.device         = 0,
              .vram_bytes     = 4 * kGiB,
              .ram_bytes      = 1 * kGiB,
              .suspendable    = true,
              .snapshot_bytes = 2 * kGiB}},
            {"high_hr", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB}},
        };
        ModelDefinition sleeper_def = model("sleeper");
        ModelDefinition high_hr_def = model("high_hr");
        high_hr_def.options.context_cache.host_cache_reserve_bytes    = 6 * kGiB;
        high_hr_def.options.context_cache.host_cache_reserve_explicit = true;
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        policy.sleep_idle   = std::chrono::seconds(1);
        ModelRegistry reg(
            {std::move(sleeper_def), std::move(high_hr_def)}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        auto keep_high_hr = reg.acquire("high_hr");
        { auto l = reg.acquire("sleeper"); }
        // With 7 GiB free and high_hr's 6 GiB headroom, only 1 GiB is usable: sleeper's 2 GiB
        // pageable snapshot must NOT be taken by idle_loop.
        std::this_thread::sleep_for(std::chrono::milliseconds(1600));
        expect(reg.metrics().models_sleeping == 0 && reg.metrics().models_loaded == 2,
               "idle suspension respects another resident model's larger host RAM headroom");
    }

    // 6. Impossible-fit check must NOT credit a sleeping model's unbacked device peak against
    // another loaded model's real unbacked device commitment (Opus #1).
    {
        SimMemory mem;
        mem.free_vram[0] = 21 * kGiB; // 20 GiB usable after 1 GiB reserve
        mem.free_ram     = 64 * kGiB;
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"sleeper",
             {.device                    = 0,
              .vram_bytes                = 12 * kGiB,
              .ram_bytes                 = 1 * kGiB,
              .suspendable               = true,
              .snapshot_bytes            = 2 * kGiB,
              .sleep_retained_vram_bytes = 1 * kGiB}},
            {"busy_unbacked",
             {.device             = 0,
              .vram_bytes         = 8 * kGiB,
              .initial_vram_bytes = 2 * kGiB, // 6 GiB unbacked device commitment
              .ram_bytes          = 1 * kGiB}},
            {"too_big", {.device = 0, .vram_bytes = 21 * kGiB, .ram_bytes = 1 * kGiB}},
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        policy.room_timeout = std::chrono::seconds(2);
        ModelRegistry reg(
            {model("sleeper"), model("busy_unbacked"), model("too_big")}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        { auto l = reg.acquire("sleeper"); }
        reg.sleep("sleeper", false, false);
        auto keep_busy = reg.acquire("busy_unbacked");
        // Free VRAM is 18 GiB; unloading sleeper + busy_unbacked yields 20 GiB usable, so 21 GiB
        // cannot fit. Before the fix, sleeper's 11 GiB unbacked device peak was erroneously
        // subtracted from pending_dev.
        bool refused = false;
        try {
            (void)reg.acquire("too_big");
        } catch (const ModelInsufficientMemory&) { refused = true; }
        expect(refused && reg.metrics().evictions_total == 0,
               "oversized model refuses immediately without crediting sleeper device peaks");
    }

    // 7. Concurrent requests for the same OOM-failing model share one LoadAttempt across the
    // single retry and trigger at most one OOM eviction (Opus #4).
    {
        SimMemory mem;
        mem.free_vram[0] = 24 * kGiB;
        mem.free_ram     = 64 * kGiB;
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"idle1", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 1 * kGiB}},
            {"idle2", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 1 * kGiB}},
            {"oom_shared", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 1 * kGiB}},
        };
        std::atomic<int> oom_attempts{0};
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        ModelRegistry reg(
            {model("idle1"), model("idle2"), model("oom_shared")}, policy,
            [&](const ModelDefinition& def) {
                if (def.id == "oom_shared") {
                    ++oom_attempts;
                    std::this_thread::sleep_for(std::chrono::milliseconds(150));
                    throw std::runtime_error("simulated device OOM");
                }
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe          = [&](const auto& devs) { return mem.probe(devs); },
             .estimator      = sim_estimator(specs),
             .is_oom_failure = [](const std::exception&) { return true; }});

        { auto l1 = reg.acquire("idle1"); }
        { auto l2 = reg.acquire("idle2"); }
        std::atomic<int> failures_seen{0};
        auto worker = [&] {
            try {
                (void)reg.acquire("oom_shared");
            } catch (const ModelLoadFailed&) { ++failures_seen; }
        };
        std::thread t1(worker);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        std::thread t2(worker);
        t1.join();
        t2.join();
        expect(failures_seen == 2 && oom_attempts == 2 && reg.metrics().oom_recoveries_total == 1,
               "concurrent waiters share one OOM retry without spawning extra OOM evictions");
    }

    // 8. Astra #2: Wake reserves max(restoration, guaranteed_steady - current_backing) so a waking
    // model with unbacked future growth cannot over-commit VRAM beside a busy model.
    {
        SimMemory mem;
        mem.free_vram[0] = 11 * kGiB; // 10 GiB usable after 1 GiB reserve
        mem.free_ram     = 64 * kGiB;
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"a",
             {.device             = 0,
              .vram_bytes         = 9 * kGiB,
              .initial_vram_bytes = 1 * kGiB, // 8 GiB unbacked future growth
              .ram_bytes          = 1 * kGiB,
              .suspendable        = true,
              .snapshot_bytes     = 1 * kGiB}},
            {"b", {.device = 0, .vram_bytes = 5 * kGiB, .ram_bytes = 1 * kGiB}},
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        policy.room_timeout = std::chrono::seconds(1);
        ModelRegistry reg(
            {model("a"), model("b")}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        { auto la = reg.acquire("a"); }
        reg.sleep("a", false, false);
        auto keep_b = reg.acquire("b"); // 5 GiB busy; 5 GiB usable remains, A guarantees 9 GiB
        bool timed_out = false;
        try {
            (void)reg.acquire("a");
        } catch (const ModelRoomTimeout&) { timed_out = true; }
        expect(timed_out, "waking A with 9 GiB guarantee waits while B holds 5 GiB on 10 GiB GPU");
    }

    // 9. Astra #7: Startup group with elastic host memory B loads cleanly alongside startup model A.
    {
        SimMemory mem;
        mem.free_vram[0] = 24 * kGiB;
        mem.free_ram     = 10 * kGiB; // 7 GiB usable after 3 GiB reserve
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"sa", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 1 * kGiB}},
            {"sb", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 1 * kGiB}},
        };
        const auto elastic_est = [&](const ModelDefinition& def,
                                     const std::optional<ninfer::EngineMemoryBudget>&) {
            ninfer::LoadMemoryEstimate est = sim_estimator(specs)(def, std::nullopt);
            if (def.id == "sb") {
                est.host.steady_ram_bytes     = 7 * kGiB;
                est.host.peak_ram_bytes       = 7 * kGiB;
                est.host.elastic_ram_bytes    = 6 * kGiB;
                est.load_transition           = ninfer::runtime::build_load_transition(est.devices, est.host);
            }
            return est;
        };
        ModelDefinition sa = model("sa");
        ModelDefinition sb = model("sb");
        sa.load_on_startup = true;
        sb.load_on_startup = true;
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        policy.room_timeout = std::chrono::seconds(2);
        ModelRegistry reg(
            {std::move(sa), std::move(sb)}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = elastic_est});

        reg.load_startup_models();
        expect(reg.metrics().models_loaded == 2,
               "elastic startup model B does not deadlock waiting for startup model A");
    }

    // 10. Astra #8: --models-load-concurrency auto startup pre-check serializes same-GPU peaks.
    {
        SimMemory mem;
        mem.free_vram[0] = 11 * kGiB; // 10 GiB usable after 1 GiB reserve
        mem.free_ram     = 64 * kGiB;
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"c1", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB}},
            {"c2", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB}},
        };
        const auto est_fn = [&](const ModelDefinition& def,
                                const std::optional<ninfer::EngineMemoryBudget>&) {
            ninfer::LoadMemoryEstimate est = sim_estimator(specs)(def, std::nullopt);
            est.devices[0].steady_bytes    = 4 * kGiB;
            est.devices[0].peak_bytes      = 5 * kGiB + 512 * kMiB; // 9.5 GiB sequential, 11 GiB parallel
            est.load_transition = ninfer::runtime::build_load_transition(est.devices, est.host);
            return est;
        };
        ModelDefinition c1 = model("c1");
        ModelDefinition c2 = model("c2");
        c1.load_on_startup = true;
        c2.load_on_startup = true;
        RegistryPolicy policy;
        policy.models_max            = 0;
        policy.memory_aware          = true;
        policy.load_concurrency_auto = true;
        ModelRegistry reg(
            {std::move(c1), std::move(c2)}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe = [&](const auto& devs) { return mem.probe(devs); }, .estimator = est_fn});

        reg.load_startup_models();
        expect(reg.metrics().models_loaded == 2,
               "auto concurrency startup pre-check serializes same-GPU transient peaks");
    }

    // 11. Astra #9 & #10: Impossible-fit recalculates headroom when an evicted model carried a
    // larger explicit reserve, and --models-ram-reserve-mib 512 is not overridden by default 3 GiB.
    {
        SimMemory mem;
        mem.free_vram[0] = 24 * kGiB;
        mem.free_ram     = 10 * kGiB;
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"big_hr", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 1 * kGiB}},
            {"normal", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 4 * kGiB}},
        };
        ModelDefinition big_hr = model("big_hr");
        big_hr.options.context_cache.host_cache_reserve_bytes    = 8 * kGiB;
        big_hr.options.context_cache.host_cache_reserve_explicit = true;
        ModelDefinition normal = model("normal");
        RegistryPolicy policy;
        policy.models_max        = 0;
        policy.memory_aware      = true;
        policy.ram_reserve_bytes = 512 * kMiB; // smaller than default 3 GiB
        ModelRegistry reg(
            {std::move(big_hr), std::move(normal)}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        { auto l1 = reg.acquire("big_hr"); }
        // Evicting big_hr removes its 8 GiB explicit headroom; normal (4 GiB) fits under 512 MiB
        // router reserve on 10 GiB RAM.
        { auto l2 = reg.acquire("normal"); }
        expect(reg.metrics().models_loaded == 1 && reg.metrics().evictions_total == 1,
               "impossible-fit drops evicted model headroom and respects 512 MiB router RAM reserve");
    }

    // 12. Astra #12: Denied idle suspension still allows expired unload_idle to unload the model.
    {
        SimMemory mem;
        mem.free_vram[0] = 24 * kGiB;
        mem.free_ram     = 9 * kGiB; // 6 GiB usable after 3 GiB reserve; snapshot needs 8 GiB
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"big_snap",
             {.device         = 0,
              .vram_bytes     = 4 * kGiB,
              .ram_bytes      = 1 * kGiB,
              .suspendable    = true,
              .snapshot_bytes = 8 * kGiB}},
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        policy.sleep_idle   = std::chrono::seconds(1);
        policy.unload_idle  = std::chrono::seconds(2);
        ModelRegistry reg(
            {model("big_snap")}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        { auto l = reg.acquire("big_snap"); }
        std::this_thread::sleep_for(std::chrono::milliseconds(3200));
        expect(reg.metrics().models_loaded == 0 && reg.metrics().models_sleeping == 0 &&
                   reg.metrics().evictions_total == 1,
               "denied idle suspension still lets expired unload_idle unload the model");
    }

    // 13. P0.2: Budgeted Qwen4 lossless fallback (host snapshots) is selected before evicting
    // an idle resident model, and prefer_host_snapshots is propagated into EngineMemoryBudget.
    {
        SimMemory mem;
        mem.free_vram[0] = 20 * kGiB; // 19 GiB usable after 1 GiB reserve
        mem.free_ram     = 32 * kGiB;
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"resident", {.device = 0, .vram_bytes = 10 * kGiB, .ram_bytes = 2 * kGiB}},
            {"qwen4", {.device = 0, .vram_bytes = 10 * kGiB, .ram_bytes = 2 * kGiB}},
        };
        bool saw_prefer_host_snapshots = false;
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        ModelRegistry reg(
            {model("resident"), model("qwen4")}, policy,
            [&](const ModelDefinition& def) {
                if (def.id == "qwen4" && def.options.memory_budget &&
                    def.options.memory_budget->prefer_host_snapshots) {
                    saw_prefer_host_snapshots = true;
                    SimModelSpec adjusted     = specs.at("qwen4");
                    adjusted.vram_bytes       = 8 * kGiB;
                    adjusted.ram_bytes        = 4 * kGiB;
                    return std::make_unique<SimService>(def.id, adjusted, mem, journal);
                }
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = [&](const ModelDefinition& def,
                              const std::optional<ninfer::EngineMemoryBudget>& budget) {
                 auto est = sim_estimator(specs)(def, budget);
                 if (def.id == "qwen4" && budget && !budget->devices.empty() &&
                     budget->devices[0].budget_bytes < 10 * kGiB &&
                     budget->devices[0].budget_bytes >= 8 * kGiB) {
                     est.host_snapshots           = true;
                     est.devices[0].steady_bytes  = 8 * kGiB;
                     est.devices[0].peak_bytes    = 8 * kGiB;
                     est.host.steady_ram_bytes    = 4 * kGiB;
                     est.host.peak_ram_bytes      = 4 * kGiB;
                     est.host.steady_pinned_bytes = 4 * kGiB;
                     est.host.peak_pinned_bytes   = 4 * kGiB;
                     est.fits                     = true;
                 }
                 return est;
             }});

        { auto l = reg.acquire("resident"); }
        { auto l = reg.acquire("qwen4"); }
        expect(saw_prefer_host_snapshots,
               "budgeted Qwen4 host_snapshots fallback propagated to Engine construction");
        expect(reg.metrics().models_loaded == 2 && reg.metrics().evictions_total == 0,
               "budgeted Qwen4 fallback avoided evicting idle resident model");
    }

    // 14. P0.5 Row 6: Order-aware sequential startup peaks. A and B each retain 4 GiB with
    // peaks 7 GiB and 5 GiB. [A, B] fits in 9 GiB usable; [B, A] requires 11 GiB.
    {
        const std::map<std::string, SimModelSpec> specs{
            {"a", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB, .transient_vram_bytes = 3 * kGiB}},
            {"b", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB, .transient_vram_bytes = 1 * kGiB}},
        };
        auto make_startup = [](const std::string& id) {
            ModelDefinition d = model(id);
            d.load_on_startup = true;
            return d;
        };
        // [A, B] in 10 GiB free (9 GiB usable after 1 GiB reserve) -> fits!
        {
            SimMemory mem;
            mem.free_vram[0] = 10 * kGiB;
            mem.free_ram     = 32 * kGiB;
            Journal journal;
            RegistryPolicy policy;
            policy.models_max   = 0;
            policy.memory_aware = true;
            ModelRegistry reg(
                {make_startup("a"), make_startup("b")}, policy,
                [&](const ModelDefinition& def) {
                    return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
                },
                true,
                {.probe     = [&](const auto& devs) { return mem.probe(devs); },
                 .estimator = sim_estimator(specs)});
            reg.load_startup_models();
            expect(reg.metrics().models_loaded == 2,
                   "sequential startup [A, B] fits in 9 GiB usable VRAM");
        }
        // [B, A] in 10 GiB free (9 GiB usable) -> requires 11 GiB -> refused before loading!
        {
            SimMemory mem;
            mem.free_vram[0] = 10 * kGiB;
            mem.free_ram     = 32 * kGiB;
            Journal journal;
            RegistryPolicy policy;
            policy.models_max   = 0;
            policy.memory_aware = true;
            ModelRegistry reg(
                {make_startup("b"), make_startup("a")}, policy,
                [&](const ModelDefinition& def) {
                    return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
                },
                true,
                {.probe     = [&](const auto& devs) { return mem.probe(devs); },
                 .estimator = sim_estimator(specs)});
            bool threw = false;
            try {
                reg.load_startup_models();
            } catch (const ModelInsufficientMemory&) { threw = true; }
            expect(threw && reg.metrics().models_loaded == 0,
                   "sequential startup [B, A] refused at 9 GiB usable VRAM without loading");
        }
    }

    // 15. P0.5 Row 7: Auto-concurrency startup on one GPU serializes host transients (6 GiB),
    // while separate GPUs can overlap host transients (requires 8 GiB).
    {
        auto make_startup = [](const std::string& id) {
            ModelDefinition d = model(id);
            d.load_on_startup = true;
            return d;
        };
        // Both on GPU 0: steady 2+2=4 GiB, single transient +2 GiB = 6 GiB usable (9 GiB free).
        {
            SimMemory mem;
            mem.free_vram[0] = 24 * kGiB;
            mem.free_ram     = 9 * kGiB; // 6 GiB usable after 3 GiB reserve
            Journal journal;
            const std::map<std::string, SimModelSpec> specs{
                {"m1", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB, .transient_ram_bytes = 2 * kGiB}},
                {"m2", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB, .transient_ram_bytes = 2 * kGiB}},
            };
            RegistryPolicy policy;
            policy.models_max            = 0;
            policy.memory_aware          = true;
            policy.load_concurrency_auto = true;
            ModelRegistry reg(
                {make_startup("m1"), make_startup("m2")}, policy,
                [&](const ModelDefinition& def) {
                    return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
                },
                true,
                {.probe     = [&](const auto& devs) { return mem.probe(devs); },
                 .estimator = sim_estimator(specs)});
            reg.load_startup_models();
            expect(reg.metrics().models_loaded == 2,
                   "auto-concurrency startup on one GPU fits in 6 GiB usable RAM");
        }
        // Separate GPUs (0 and 1): both transients can overlap -> needs 8 GiB usable -> refused at 6 GiB!
        {
            SimMemory mem;
            mem.free_vram[0] = 24 * kGiB;
            mem.free_vram[1] = 24 * kGiB;
            mem.free_ram     = 9 * kGiB; // 6 GiB usable
            Journal journal;
            const std::map<std::string, SimModelSpec> specs{
                {"m1", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB, .transient_ram_bytes = 2 * kGiB}},
                {"m2", {.device = 1, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB, .transient_ram_bytes = 2 * kGiB}},
            };
            RegistryPolicy policy;
            policy.models_max            = 0;
            policy.memory_aware          = true;
            policy.load_concurrency_auto = true;
            ModelRegistry reg(
                {make_startup("m1"), make_startup("m2")}, policy,
                [&](const ModelDefinition& def) {
                    return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
                },
                true,
                {.probe     = [&](const auto& devs) { return mem.probe(devs); },
                 .estimator = sim_estimator(specs)});
            bool threw = false;
            try {
                reg.load_startup_models();
            } catch (const ModelInsufficientMemory&) { threw = true; }
            expect(threw && reg.metrics().models_loaded == 0,
                   "auto-concurrency startup on separate GPUs reserves overlapping host transients");
        }
    }

    // 16. P0.4 Row 8: Sleeping model retains 0 VRAM bytes but keeps an 8 GiB automatic GPU
    // reserve. With 11 GiB free, unloading eligible A lets B use 4 GiB under the 1 GiB default
    // reserve; with a manual hold on A, B is refused without disturbing A.
    {
        auto run_case = [](bool hold_a) {
            SimMemory mem;
            mem.free_vram[0] = 11 * kGiB;
            mem.free_ram     = 32 * kGiB;
            Journal journal;
            const std::map<std::string, SimModelSpec> specs{
                {"a", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = true, .snapshot_bytes = 1 * kGiB}},
                {"b", {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 1 * kGiB}},
            };
            ModelDefinition def_a = model("a");
            def_a.options.kv_capacity.mode                     = ninfer::KvCapacityMode::Automatic;
            def_a.options.kv_capacity.automatic_headroom_bytes = 8 * kGiB;
            ModelDefinition def_b = model("b");
            RegistryPolicy policy;
            policy.models_max   = 0;
            policy.memory_aware = true;
            ModelRegistry reg(
                {def_a, def_b}, policy,
                [&](const ModelDefinition& def) {
                    return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
                },
                true,
                {.probe     = [&](const auto& devs) { return mem.probe(devs); },
                 .estimator = sim_estimator(specs)});

            { auto l = reg.acquire("a"); }
            reg.sleep("a", hold_a);
            if (!hold_a) {
                auto lb = reg.acquire("b");
                expect(reg.metrics().models_loaded == 1 && reg.metrics().models_sleeping == 0,
                       "unloading sleeper that holds only an 8 GiB GPU reserve admits B");
            } else {
                bool threw = false;
                try {
                    auto lb = reg.acquire("b");
                } catch (const ModelInsufficientMemory&) { threw = true; }
                expect(threw && reg.metrics().models_sleeping == 1 &&
                           reg.metrics().models_loaded == 0,
                       "held sleeper with 8 GiB GPU reserve refuses B without disturbing A");
            }
        };
        run_case(false);
        run_case(true);
    }

    // 17. P1.1: Cancel abandoned wait before eviction preserves A and clears drain/reservations;
    // owner disconnect with a second waiting caller transfers ownership and loads B cleanly.
    {
        SimMemory mem;
        mem.free_vram[0] = 10 * kGiB; // 9 GiB usable -> A (6 GiB) and B (6 GiB) cannot coexist
        mem.free_ram     = 32 * kGiB;
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"a", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
            {"b", {.device = 0, .vram_bytes = 6 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        policy.switch_after = std::chrono::seconds(2);
        policy.hold_min     = std::chrono::seconds(0);
        policy.room_timeout = std::chrono::seconds(5);
        ModelRegistry reg(
            {model("a"), model("b")}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        // Case A: Single waiter for B disconnects while A is busy -> A remains loaded, 0 evictions.
        {
            auto lease_a = reg.acquire("a");
            std::atomic<bool> cancel_b{false};
            bool b_cancelled = false;
            std::thread tb([&] {
                try {
                    auto lb = reg.acquire("b", std::nullopt, {}, [&] { return cancel_b.load(); });
                } catch (const ModelAdmissionCancelled&) { b_cancelled = true; }
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            cancel_b.store(true);
            tb.join();
            expect(b_cancelled && reg.metrics().cancelled_admissions_total == 1 &&
                       reg.metrics().evictions_total == 0 && reg.metrics().pending_loads == 0 &&
                       reg.metrics().waiting_requests == 0,
                   "abandoned wait before eviction cancels cleanly without disturbing A");
        }

        // Case B: Two waiters for B; first caller disconnects -> second caller takes over and loads B.
        {
            auto lease_a = std::make_unique<ModelRegistry::Lease>(reg.acquire("a"));
            std::atomic<bool> cancel_b1{false};
            bool b1_cancelled = false;
            bool b2_loaded    = false;
            std::thread tb1([&] {
                try {
                    auto lb = reg.acquire("b", std::nullopt, {}, [&] { return cancel_b1.load(); });
                } catch (const ModelAdmissionCancelled&) { b1_cancelled = true; }
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
            std::thread tb2([&] {
                auto lb   = reg.acquire("b");
                b2_loaded = static_cast<bool>(lb);
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
            cancel_b1.store(true);
            tb1.join();
            // Release A so B's second caller can evict A and load B.
            lease_a.reset();
            tb2.join();
            expect(b1_cancelled && b2_loaded &&
                       reg.metrics().cancelled_admissions_total == 1 &&
                       reg.metrics().models_loaded == 1 &&
                       reg.status("b")->state == ModelState::Loaded,
                   "owner disconnect transfers admission to remaining caller without cancelling attempt");
        }
    }

    // 18. P1.3 & P1.2: Optional background catalog estimator populates structured memory report
    // and emits model_memory SSE events without loading weights.
    {
        SimMemory mem;
        mem.free_vram[0] = 24 * kGiB;
        mem.free_ram     = 32 * kGiB;
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"bg_model", {.device = 0, .vram_bytes = 5 * kGiB, .ram_bytes = 2 * kGiB}},
        };
        RegistryPolicy policy;
        policy.models_max          = 0;
        policy.memory_aware        = true;
        policy.background_estimate = true;
        ModelRegistry reg(
            {model("bg_model")}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        bool got_memory = false;
        for (int i = 0; i < 40; ++i) {
            const auto st = reg.status("bg_model");
            if (st && st->memory.populated &&
                st->memory.preferred.devices.count(0) &&
                st->memory.preferred.devices.at(0) == 5 * kGiB) {
                got_memory = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        expect(got_memory && reg.metrics().models_loaded == 0,
               "background catalog estimator populates structured memory report without loading");
    }

    // 19. P2.1: Read-only plan() previews suspend/unload actions without mutating state,
    // and matches actual live admission victim selection.
    {
        SimMemory mem;
        mem.free_vram[0] = 20 * kGiB; // 19 GiB usable
        mem.free_ram     = 32 * kGiB;
        Journal journal;
        const std::map<std::string, SimModelSpec> specs{
            {"qwen", {.device = 0, .vram_bytes = 12 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = true, .snapshot_bytes = 2 * kGiB}},
            {"gemma", {.device = 0, .vram_bytes = 14 * kGiB, .ram_bytes = 2 * kGiB, .suspendable = false}},
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        ModelRegistry reg(
            {model("qwen"), model("gemma")}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        { auto l = reg.acquire("qwen"); }
        const AdmissionPlanPreview p = reg.plan("gemma");
        expect(p.fits && p.requires_eviction && p.actions.size() == 1 &&
                   p.actions[0].model == "qwen" && p.actions[0].action == "suspend" &&
                   p.remaining_vram_bytes.at(0) == 5 * kGiB,
               "plan() predicts suspending qwen to admit gemma with 5 GiB VRAM remaining");
        expect(reg.status("qwen")->state == ModelState::Loaded &&
                   reg.metrics().evictions_total == 0 && reg.metrics().suspensions_total == 0,
               "plan() is strictly read-only and never mutates model state");

        // Now perform the actual load and confirm equivalence.
        { auto lg = reg.acquire("gemma"); }
        expect(reg.status("qwen")->state == ModelState::Sleeping &&
                   reg.status("gemma")->state == ModelState::Loaded,
               "live admission executes the same suspend action predicted by plan()");
    }
}

void write_minimal_v3_artifact(const std::filesystem::path& path,
                               const nlohmann::json& component_configs,
                               const nlohmann::json& bindings) {
    std::filesystem::create_directories(path.parent_path());
    constexpr std::uint64_t kPayloadBytes = 256;
    nlohmann::json components             = nlohmann::json::object();
    for (const auto& [name, cfg] : component_configs.items()) {
        components[name] = {{"config", cfg}};
    }
    const nlohmann::json objects = nlohmann::json::array({{
        {"id", "table"},
        {"kind", "tensor"},
        {"shape", {1, 256}},
        {"format", "gguf_iq4_nl"},
        {"layout", "gguf_blocks_v1"},
        {"offset", 0},
        {"bytes", kPayloadBytes},
    }});
    const nlohmann::json root = {
        {"components", std::move(components)},
        {"objects", objects},
        {"bindings", bindings},
        {"uses", nlohmann::json::array()},
        {"files", nlohmann::json::array({{{"path", nullptr}, {"payload_bytes", kPayloadBytes}}})}};
    const std::string text = root.dump();
    std::vector<char> header(ninfer::artifact::kHeaderBytes, 0);
    for (std::size_t i = 0; i < 8; ++i) {
        header[i] = static_cast<char>(ninfer::artifact::kEntryMagic[i]);
    }
    for (unsigned i = 0; i < 8; ++i) {
        header[8 + i] = static_cast<char>((text.size() >> (8 * i)) & 255);
    }
    header[16]                 = 0x5a;
    const std::size_t position = header.size() + text.size();
    const std::size_t aligned =
        (position + ninfer::artifact::kPayloadAlignment - 1) /
        ninfer::artifact::kPayloadAlignment * ninfer::artifact::kPayloadAlignment;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    const std::vector<char> pad(aligned - position + kPayloadBytes, 0);
    out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
}

void g1_catalog_tables_and_auto_suspend() {
    const std::filesystem::path root =
        std::filesystem::temp_directory_path() / "ninfer_test_g1_catalog";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);

    const std::string qwen_digest(64, 'a');
    const std::string wrong_digest(64, 'b');
    const std::string ds_digest(64, 'c');
    const std::string hy_digest(64, 'd');

    const auto qwen_dir        = root / "qwen4";
    const auto qwen_model      = qwen_dir / "qwen4.ninfer";
    const auto qwen_table      = qwen_dir / "qwen4-table.ninfer";
    const auto root_qwen_table = root / "qwen4-root-table.ninfer";
    const auto wrong_table     = qwen_dir / "wrong-table.ninfer";
    const auto embedded_model  = root / "embedded.ninfer";
    const auto ds_dir          = root / "ds";
    const auto ds_model        = ds_dir / "ds.ninfer";
    const auto ds_table        = root / "ds-engram.ninfer";
    const auto hy_model        = root / "hy4.ninfer";
    const auto hy_table        = root / "hy4-engram.ninfer";
    const auto qwen35_model    = root / "qwen35.ninfer";

    const auto qwen_ngram_cfg = [&](const std::string& fmt, const std::string& digest,
                                    int row_width = 2048) {
        return nlohmann::json{{"architectures", {"Qwen4ExpNgramTable"}},
                              {"model_type", "qwen4_exp_ngram"},
                              {"vocab_size", 151936},
                              {"eos_token_id", 151645},
                              {"ngram_size", 3},
                              {"heads_per_ngram", 2},
                              {"row_width", row_width},
                              {"rows", 1024},
                              {"multipliers", {11, 23}},
                              {"head_vocab", {512, 512}},
                              {"head_offset", {0, 512}},
                              {"format", fmt},
                              {"table_sha256", digest}};
    };
    write_minimal_v3_artifact(
        qwen_model,
        {{"text", {{"architectures", {"Qwen4ExpForCausalLM"}}}},
         {"ngram", qwen_ngram_cfg("gguf_iq4_nl", qwen_digest)}},
        nlohmann::json::object());
    write_minimal_v3_artifact(
        qwen_table, {{"ngram", qwen_ngram_cfg("gguf_iq4_nl", qwen_digest)}},
        {{"ngram/table", {{"object", "table"}}}});
    write_minimal_v3_artifact(
        root_qwen_table, {{"ngram", qwen_ngram_cfg("gguf_iq4_nl", qwen_digest)}},
        {{"ngram/table", {{"object", "table"}}}});
    write_minimal_v3_artifact(
        wrong_table, {{"ngram", qwen_ngram_cfg("gguf_iq4_nl", wrong_digest)}},
        {{"ngram/table", {{"object", "table"}}}});
    write_minimal_v3_artifact(
        embedded_model,
        {{"text", {{"architectures", {"Qwen4ExpForCausalLM"}}}},
         {"ngram", qwen_ngram_cfg("gguf_iq4_nl", qwen_digest)}},
        {{"ngram/table", {{"object", "table"}}}});
    write_minimal_v3_artifact(
        ds_model,
        {{"text", {{"architectures", {"DeepseekV41ForCausalLM"}}}},
         {"engram",
          {{"architectures", {"DeepseekV41EngramTable"}},
           {"model_type", "deepseek_v41_engram"},
           {"format", "gguf_iq4_nl"},
           {"table_sha256", ds_digest}}}},
        nlohmann::json::object());
    write_minimal_v3_artifact(
        ds_table,
        {{"engram",
          {{"architectures", {"DeepseekV41EngramTable"}},
           {"model_type", "deepseek_v41_engram"},
           {"format", "gguf_iq4_nl"},
           {"table_sha256", ds_digest}}}},
        {{"engram/table", {{"object", "table"}}}});
    write_minimal_v3_artifact(
        hy_model,
        {{"text", {{"architectures", {"Hy4FlashForCausalLM"}}}},
         {"engram",
          {{"architectures", {"HYV4FlashEngramTable"}},
           {"model_type", "hy4_flash_engram"},
           {"format", "gguf_q4_0"},
           {"table_sha256", hy_digest}}}},
        nlohmann::json::object());
    write_minimal_v3_artifact(
        hy_table,
        {{"engram",
          {{"architectures", {"HYV4FlashEngramTable"}},
           {"model_type", "hy4_flash_engram"},
           {"format", "gguf_q4_0"},
           {"table_sha256", hy_digest}}}},
        {{"engram/table", {{"object", "table"}}}});
    write_minimal_v3_artifact(
        qwen35_model,
        {{"text", {{"architectures", {"Qwen3_5MoeForCausalLM"}}}}},
        nlohmann::json::object());

    // 1. Engine::inspect_artifact distinguishes runnable models, embedded vs external tables, and
    //    all three standalone table families cleanly.
    {
        const auto iq = ninfer::Engine::inspect_artifact(qwen_model);
        const auto it = ninfer::Engine::inspect_artifact(qwen_table);
        const auto ie = ninfer::Engine::inspect_artifact(embedded_model);
        const auto id = ninfer::Engine::inspect_artifact(ds_table);
        const auto ih = ninfer::Engine::inspect_artifact(hy_table);
        expect(iq.kind == ninfer::ArtifactKind::TextModel &&
                   iq.table_kind == ninfer::ArtifactTableKind::Qwen4Ngram &&
                   iq.requires_external_table && !iq.embeds_table && iq.table_digest == qwen_digest,
               "Engine::inspect_artifact reports Qwen4 model needing external table");
        expect(it.kind == ninfer::ArtifactKind::NgramTable &&
                   it.table_kind == ninfer::ArtifactTableKind::Qwen4Ngram && it.embeds_table,
               "Engine::inspect_artifact classifies standalone Qwen4 n-gram table");
        expect(ie.kind == ninfer::ArtifactKind::TextModel && !ie.requires_external_table &&
                   ie.embeds_table,
               "Engine::inspect_artifact recognizes embedded n-gram table");
        expect(id.kind == ninfer::ArtifactKind::EngramTable &&
                   id.table_kind == ninfer::ArtifactTableKind::DeepseekV41Engram,
               "Engine::inspect_artifact classifies DeepSeek-V4.1 Engram table");
        expect(ih.kind == ninfer::ArtifactKind::EngramTable &&
                   ih.table_kind == ninfer::ArtifactTableKind::Hy4FlashEngram,
               "Engine::inspect_artifact distinguishes Hy4-Flash Engram table from DeepSeek");
    }

    // 2. Standalone table filtering and digest-only auto-binding in discover_models / build_catalog.
    const auto inspector = make_catalog_artifact_inspector();
    {
        const auto discovered = discover_models(root, inspector);
        std::vector<std::string> ids;
        for (const auto& m : discovered) { ids.push_back(m.id); }
        expect(ids == std::vector<std::string>{"ds", "embedded", "hy4", "qwen35", "qwen4"},
               "discover_models excludes standalone n-gram and Engram tables");

        const auto catalog = build_catalog(root, std::nullopt, {}, inspector);
        auto find_cat = [&](const std::string& id) -> const CatalogModel& {
            for (const auto& m : catalog) {
                if (m.id == id) { return m; }
            }
            throw std::runtime_error("missing catalog model: " + id);
        };
        const auto parse_cat = [&](const CatalogModel& m) {
            return parse_serve_options(ninfer::product::CommandLine{
                .program = "ninfer-serve", .artifact = m.artifact.string(), .layers = m.layers});
        };
        const ServeOptions qwen_opts = parse_cat(find_cat("qwen4"));
        const ServeOptions ds_opts   = parse_cat(find_cat("ds"));
        const ServeOptions hy_opts   = parse_cat(find_cat("hy4"));
        const ServeOptions emb_opts  = parse_cat(find_cat("embedded"));
        expect(qwen_opts.ngram_table.path == qwen_table,
               "auto-binding prefers table in model subdir over --models-dir root");
        expect(ds_opts.ngram_table.path == ds_table && hy_opts.ngram_table.path == hy_table,
               "auto-binding finds matching Engram tables in --models-dir root");
        expect(emb_opts.ngram_table.path.empty(),
               "embedded table model does not bind an external table");
        expect(std::find(qwen_opts.effective_arguments.begin(), qwen_opts.effective_arguments.end(),
                         qwen_table.string()) != qwen_opts.effective_arguments.end(),
               "bound table path appears in effective arguments reported by GET /models");

        // Wrong digest never matches even when only a mismatched table exists.
        const auto isolated_dir = root / "isolated_mismatch";
        const auto iso_model    = isolated_dir / "iso.ninfer";
        const auto iso_wrong    = isolated_dir / "wrong.ninfer";
        write_minimal_v3_artifact(
            iso_model,
            {{"text", {{"architectures", {"Qwen4ExpForCausalLM"}}}},
             {"ngram",
              {{"architectures", {"Qwen4ExpNgramTable"}},
               {"format", "gguf_iq4_nl"},
               {"table_sha256", qwen_digest}}}},
            nlohmann::json::object());
        write_minimal_v3_artifact(
            iso_wrong,
            {{"ngram",
              {{"architectures", {"Qwen4ExpNgramTable"}},
               {"format", "gguf_iq4_nl"},
               {"table_sha256", wrong_digest}}}},
            {{"ngram/table", {{"object", "table"}}}});
        const auto iso_cat = build_catalog(isolated_dir, std::nullopt, {}, inspector);
        expect(parse_cat(iso_cat.front()).ngram_table.path.empty(),
               "wrong-digest table in same directory is never auto-bound");

        // Cross-format fallback: a unique table in another row format (for example IQ4_NL beside a
        // model naming BF16) binds when its family, hash constants, and geometry match; exact
        // digest still wins when present, same-format wrong-digest and mismatched geometry are
        // rejected, and multiple cross-format candidates remain unbound.
        const auto xfmt_dir    = root / "cross_format";
        const auto xfmt_model  = xfmt_dir / "qwen4.ninfer";
        const auto xfmt_iq4    = xfmt_dir / "table_iq4.ninfer";
        const auto xfmt_q8     = xfmt_dir / "table_q8.ninfer";
        const auto xfmt_bf16   = xfmt_dir / "table_bf16.ninfer";
        const auto xfmt_other  = xfmt_dir / "table_other_geom.ninfer";
        const std::string q8_digest(64, '5');
        write_minimal_v3_artifact(
            xfmt_model,
            {{"text", {{"architectures", {"Qwen4ExpForCausalLM"}}}},
             {"ngram", qwen_ngram_cfg("bf16", qwen_digest)}},
            nlohmann::json::object());
        write_minimal_v3_artifact(xfmt_iq4, {{"ngram", qwen_ngram_cfg("gguf_iq4_nl", wrong_digest)}},
                                  {{"ngram/table", {{"object", "table"}}}});
        write_minimal_v3_artifact(xfmt_other,
                                  {{"ngram", qwen_ngram_cfg("gguf_iq4_nl", q8_digest, 4096)}},
                                  {{"ngram/table", {{"object", "table"}}}});
        expect(parse_cat(build_catalog(xfmt_dir, std::nullopt, {}, inspector).front())
                       .ngram_table.path == xfmt_iq4,
               "unique cross-format table with matching geometry auto-binds");

        // Adding a second compatible cross-format table makes fallback ambiguous.
        write_minimal_v3_artifact(xfmt_q8, {{"ngram", qwen_ngram_cfg("gguf_q8_0", q8_digest)}},
                                  {{"ngram/table", {{"object", "table"}}}});
        expect(parse_cat(build_catalog(xfmt_dir, std::nullopt, {}, inspector).front())
                   .ngram_table.path.empty(),
               "ambiguous cross-format tables do not auto-bind");

        // Exact digest match still wins even when multiple cross-format tables exist.
        write_minimal_v3_artifact(xfmt_bf16, {{"ngram", qwen_ngram_cfg("bf16", qwen_digest)}},
                                  {{"ngram/table", {{"object", "table"}}}});
        expect(parse_cat(build_catalog(xfmt_dir, std::nullopt, {}, inspector).front())
                       .ngram_table.path == xfmt_bf16,
               "exact digest table takes precedence over cross-format candidates");

        // Same-format wrong-digest table is still rejected even with matching geometry.
        const auto samefmt_dir = root / "same_format_wrong_digest";
        write_minimal_v3_artifact(
            samefmt_dir / "qwen4.ninfer",
            {{"text", {{"architectures", {"Qwen4ExpForCausalLM"}}}},
             {"ngram", qwen_ngram_cfg("bf16", qwen_digest)}},
            nlohmann::json::object());
        write_minimal_v3_artifact(samefmt_dir / "wrong_bf16.ninfer",
                                  {{"ngram", qwen_ngram_cfg("bf16", wrong_digest)}},
                                  {{"ngram/table", {{"object", "table"}}}});
        expect(parse_cat(build_catalog(samefmt_dir, std::nullopt, {}, inspector).front())
                   .ngram_table.path.empty(),
               "same-format wrong-digest table is rejected even with matching geometry");

        // Cross-directory uniqueness: a fallback beside the model plus another compatible table in
        // --models-dir root is ambiguous and stays unbound; an exact match in root still wins over
        // a fallback beside the model.
        const auto xdir_root  = root / "cross_dir_fallback";
        const auto xdir_sub   = xdir_root / "qwen4";
        const auto xdir_model = xdir_sub / "model.ninfer";
        const auto xdir_iq4   = xdir_sub / "table_iq4.ninfer";
        const auto xdir_q8    = xdir_root / "table_q8.ninfer";
        const auto xdir_bf16  = xdir_root / "table_bf16.ninfer";
        write_minimal_v3_artifact(
            xdir_model,
            {{"text", {{"architectures", {"Qwen4ExpForCausalLM"}}}},
             {"ngram", qwen_ngram_cfg("bf16", qwen_digest)}},
            nlohmann::json::object());
        write_minimal_v3_artifact(xdir_iq4, {{"ngram", qwen_ngram_cfg("gguf_iq4_nl", wrong_digest)}},
                                  {{"ngram/table", {{"object", "table"}}}});
        write_minimal_v3_artifact(xdir_q8, {{"ngram", qwen_ngram_cfg("gguf_q8_0", q8_digest)}},
                                  {{"ngram/table", {{"object", "table"}}}});
        expect(parse_cat(build_catalog(xdir_root, std::nullopt, {}, inspector).front())
                   .ngram_table.path.empty(),
               "cross-directory cross-format candidates are ambiguous and stay unbound");
        write_minimal_v3_artifact(xdir_bf16, {{"ngram", qwen_ngram_cfg("bf16", qwen_digest)}},
                                  {{"ngram/table", {{"object", "table"}}}});
        expect(parse_cat(build_catalog(xdir_root, std::nullopt, {}, inspector).front())
                       .ngram_table.path == xdir_bf16,
               "exact digest match in --models-dir root wins over fallback beside model");

        // Engram loaders require exact digest and format: Hy4-Flash cross-format table never binds.
        const auto hy_xfmt_dir = root / "hy4_cross_format";
        write_minimal_v3_artifact(
            hy_xfmt_dir / "hy4.ninfer",
            {{"text", {{"architectures", {"Hy4FlashForCausalLM"}}}},
             {"engram",
              {{"architectures", {"HYV4FlashEngramTable"}},
               {"model_type", "hy4_flash_engram"},
               {"rows", 1024},
               {"row_width", 256},
               {"format", "gguf_q4_0"},
               {"table_sha256", hy_digest}}}},
            nlohmann::json::object());
        write_minimal_v3_artifact(
            hy_xfmt_dir / "hy4_q8.ninfer",
            {{"engram",
              {{"architectures", {"HYV4FlashEngramTable"}},
               {"model_type", "hy4_flash_engram"},
               {"rows", 1024},
               {"row_width", 256},
               {"format", "gguf_q8_0"},
               {"table_sha256", wrong_digest}}}},
            {{"engram/table", {{"object", "table"}}}});
        expect(parse_cat(build_catalog(hy_xfmt_dir, std::nullopt, {}, inspector).front())
                   .ngram_table.path.empty(),
               "Hy4-Flash Engram never uses cross-format fallback");

        // Malformed or unsupported-format table descriptors are ignored rather than displacing a
        // valid cross-format Qwen4 table.
        const auto badmeta_dir = root / "bad_table_metadata";
        const auto badmeta_iq4 = badmeta_dir / "valid_iq4.ninfer";
        write_minimal_v3_artifact(
            badmeta_dir / "qwen4.ninfer",
            {{"text", {{"architectures", {"Qwen4ExpForCausalLM"}}}},
             {"ngram", qwen_ngram_cfg("bf16", qwen_digest)}},
            nlohmann::json::object());
        write_minimal_v3_artifact(badmeta_iq4,
                                  {{"ngram", qwen_ngram_cfg("gguf_iq4_nl", wrong_digest)}},
                                  {{"ngram/table", {{"object", "table"}}}});
        write_minimal_v3_artifact(badmeta_dir / "unknown_fmt.ninfer",
                                  {{"ngram", qwen_ngram_cfg("unknown_fmt", q8_digest)}},
                                  {{"ngram/table", {{"object", "table"}}}});
        write_minimal_v3_artifact(badmeta_dir / "bad_digest.ninfer",
                                  {{"ngram", qwen_ngram_cfg("gguf_q8_0", "not-a-sha256")}},
                                  {{"ngram/table", {{"object", "table"}}}});
        nlohmann::json missing_fmt = qwen_ngram_cfg("bf16", qwen_digest);
        missing_fmt.erase("format");
        write_minimal_v3_artifact(badmeta_dir / "missing_fmt_same_digest.ninfer",
                                  {{"ngram", missing_fmt}},
                                  {{"ngram/table", {{"object", "table"}}}});
        nlohmann::json missing_arch = qwen_ngram_cfg("gguf_q8_0", q8_digest);
        missing_arch.erase("architectures");
        write_minimal_v3_artifact(badmeta_dir / "missing_arch.ninfer",
                                  {{"ngram", missing_arch}},
                                  {{"ngram/table", {{"object", "table"}}}});
        nlohmann::json exact_no_arch = qwen_ngram_cfg("bf16", qwen_digest);
        exact_no_arch.erase("architectures");
        write_minimal_v3_artifact(badmeta_dir / "exact_no_arch.ninfer",
                                  {{"ngram", exact_no_arch}},
                                  {{"ngram/table", {{"object", "table"}}}});
        expect(parse_cat(build_catalog(badmeta_dir, std::nullopt, {}, inspector).front())
                       .ngram_table.path == badmeta_iq4,
               "malformed, missing-format, or missing-arch table does not displace valid IQ4_NL "
               "fallback");

        // --no-ngram-table and explicit --ngram-table opt out of auto-binding.
        const auto no_tbl_cat = build_catalog(
            root, std::nullopt, {{.source = "cli", .arguments = {"--no-ngram-table"}}}, inspector);
        expect(parse_cat([&]() -> const CatalogModel& {
                   for (const auto& m : no_tbl_cat) {
                       if (m.id == "qwen4") { return m; }
                   }
                   throw std::runtime_error("missing qwen4");
               }())
                   .ngram_table.path.empty(),
               "--no-ngram-table prevents automatic table binding");

        // Preset explicit artifact path also runs auto-binding.
        const std::filesystem::path preset_ini = root / "explicit.ini";
        {
            std::ofstream out(preset_ini);
            out << "[custom]\nmodel = " << qwen_model.string() << "\n";
        }
        const auto preset_cfg = ninfer::product::read_config_file(preset_ini);
        const auto preset_cat = build_catalog(std::nullopt, preset_cfg, {}, inspector);
        expect(parse_cat(preset_cat.front()).ngram_table.path == qwen_table,
               "explicit preset artifact path also auto-binds sibling table");
    }

    // 3. Mixed-family --model-suspend auto precedence and capability resolution.
    {
        const std::filesystem::path preset_ini = root / "suspend.ini";
        {
            std::ofstream out(preset_ini);
            out << "[*]\nmodel-suspend = auto\n"
                << "[qwen35]\nmodel = " << qwen35_model.string() << "\n"
                << "[qwen4_default]\nmodel = " << qwen_model.string() << "\n"
                << "[qwen35_off]\nmodel = " << qwen35_model.string() << "\nmodel-suspend = false\n"
                << "[qwen4_strict]\nmodel = " << qwen_model.string() << "\nmodel-suspend = true\n";
        }
        const auto cfg = ninfer::product::read_config_file(preset_ini);
        const auto cat = build_catalog(
            std::nullopt, cfg, {{.source = "cli", .arguments = {"--model-suspend", "auto"}}},
            inspector);
        std::vector<ModelDefinition> defs;
        for (const auto& m : cat) {
            ServeOptions opts = parse_serve_options(ninfer::product::CommandLine{
                .program = "ninfer-serve", .artifact = m.artifact.string(), .layers = m.layers});
            std::vector<std::string> args = opts.effective_arguments;
            defs.push_back({.id = m.id, .options = std::move(opts), .arguments = std::move(args)});
        }
        Journal journal;
        MemoryControllerHooks hooks;
        hooks.can_suspend = [&](const ModelDefinition& d) {
            return std::filesystem::path(d.options.artifact_path).filename() == "qwen35.ninfer";
        };
        ModelRegistry reg(defs, RegistryPolicy{}, factory(journal), true, hooks);
        expect(reg.status("qwen35")->arguments.empty() == false, "arguments preserved");
        // Verify resolved options directly via FakeService inspect or load behavior:
        bool qwen35_enabled       = false;
        bool qwen4_default_off    = false;
        bool qwen35_off_disabled  = false;
        bool qwen4_strict_enabled = false;
        for (const auto& d : defs) {
            const bool resolved =
                d.options.suspend_mode == ModelSuspendMode::Auto ? hooks.can_suspend(d)
                                                                 : d.options.suspend.enabled;
            if (d.id == "qwen35") { qwen35_enabled = resolved; }
            if (d.id == "qwen4_default") { qwen4_default_off = !resolved; }
            if (d.id == "qwen35_off") { qwen35_off_disabled = !resolved; }
            if (d.id == "qwen4_strict") { qwen4_strict_enabled = resolved; }
        }
        expect(qwen35_enabled && qwen4_default_off && qwen35_off_disabled && qwen4_strict_enabled,
               "--model-suspend auto yields to [model] false/true and downgrades unsupported "
               "families while keeping explicit model-suspend = true strict");

        // Also verify ModelRegistry itself disables auto-suspend on non-suspendable and keeps
        // explicit model-suspend = true enabled.
        std::map<std::string, bool> seen_suspend_enabled;
        ModelRegistry reg_check(
            defs, RegistryPolicy{},
            [&](const ModelDefinition& d) {
                seen_suspend_enabled[d.id] = d.options.suspend.enabled;
                return std::make_unique<FakeService>(d.id, d.options.suspend.enabled, journal);
            },
            true, hooks);
        reg_check.load("qwen35");
        reg_check.load("qwen4_default");
        reg_check.load("qwen35_off");
        reg_check.load("qwen4_strict");
        expect(seen_suspend_enabled["qwen35"] && !seen_suspend_enabled["qwen4_default"] &&
                   !seen_suspend_enabled["qwen35_off"] && seen_suspend_enabled["qwen4_strict"],
               "ModelRegistry resolves Auto via can_suspend while leaving explicit [model] "
               "settings untouched");
    }

    std::filesystem::remove_all(root);
}

void g1_held_unloaded_bulk_release_and_progress() {
    // 1. Held-unloaded state, non-holding --sleep-idle-seconds fallback, and manual sleep fallback.
    {
        Journal journal;
        SimMemory mem;
        mem.free_vram[0] = 24 * kGiB;
        mem.free_ram     = 10 * kGiB;
        const std::map<std::string, SimModelSpec> specs{
            {"nonsusp", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
            {"ramtight", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = true, .snapshot_bytes = 8 * kGiB}},
            {"throws", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = true, .snapshot_bytes = 1 * kGiB}},
            {"other", {.device = 0, .vram_bytes = 2 * kGiB, .ram_bytes = 1 * kGiB, .suspendable = false}},
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        policy.sleep_idle   = std::chrono::seconds(1);
        ModelRegistry reg(
            {model("nonsusp"), model("ramtight"), model("throws"), model("other")}, policy,
            [&](const ModelDefinition& def) {
                if (def.id == "throws") {
                    FakeHooks hooks;
                    hooks.on_suspend = [] { throw std::runtime_error("suspend boom"); };
                    return std::unique_ptr<ModelService>(
                        std::make_unique<FakeService>(def.id, true, journal, nullptr, hooks));
                }
                return std::unique_ptr<ModelService>(
                    std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal));
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        { auto l = reg.acquire("nonsusp"); }
        // Wait for --sleep-idle-seconds to unload non-suspendable model without holding.
        expect(wait_for([&] { return state_of(reg, "nonsusp") == ModelState::Unloaded; },
                        std::chrono::seconds(3)),
               "--sleep-idle-seconds unloads non-suspendable model");
        expect(!reg.status("nonsusp")->held,
               "idle sleep unload of non-suspendable model does not hold it");
        {
            auto reloaded = reg.acquire("nonsusp");
            expect(state_of(reg, "nonsusp") == ModelState::Loaded,
                   "request reloads non-held model after idle sleep unload");
        }

        // Manual sleep with hold=true on non-suspendable unloads and holds; acquire refuses with
        // ModelNotLoaded; load() clears hold; held-unloaded does not block other models.
        reg.sleep("nonsusp", /*hold=*/true, /*wait=*/false);
        expect(state_of(reg, "nonsusp") == ModelState::Unloaded && reg.status("nonsusp")->held,
               "manual held sleep on non-suspendable unloads and sets held");
        bool blocked_acquire = false;
        try {
            (void)reg.acquire("nonsusp");
        } catch (const ModelNotLoaded&) { blocked_acquire = true; }
        expect(blocked_acquire, "held-unloaded refuses automatic request reload");
        { auto l = reg.acquire("other"); }
        expect(state_of(reg, "other") == ModelState::Loaded,
               "held-unloaded does not block memory admission of other models");
        reg.load("nonsusp");
        expect(state_of(reg, "nonsusp") == ModelState::Loaded && !reg.status("nonsusp")->held,
               "explicit load clears held-unloaded and loads model");

        // Manual sleep fallback when host RAM denies sleep and when Engine::suspend throws.
        reg.load("ramtight");
        reg.sleep("ramtight", /*hold=*/true, /*wait=*/false);
        expect(state_of(reg, "ramtight") == ModelState::Unloaded && reg.status("ramtight")->held,
               "manual sleep falls back to unload-and-hold when host RAM denies suspend");
        reg.load("throws");
        reg.sleep("throws", /*hold=*/false, /*wait=*/false);
        expect(state_of(reg, "throws") == ModelState::Unloaded && !reg.status("throws")->held,
               "manual sleep falls back to unload when suspend throws");
    }

    // 2. Non-waiting try_unload (unloading vs unloaded), delayed-factory pending_unload, waiter
    //    cancellation with drain reservation release, bulk sleep_all preserving holds, and bulk
    //    admission barrier.
    {
        Journal journal;
        std::promise<void> destroy_entered;
        std::promise<void> destroy_release;
        struct SlowDestroyService final : public ModelService {
            std::promise<void>& entered;
            std::shared_future<void> release;
            SlowDestroyService(std::promise<void>& e, std::shared_future<void> r)
                : entered(e), release(std::move(r)) {}
            ~SlowDestroyService() override {
                entered.set_value();
                release.wait();
            }
            GenerationService& service() override { throw std::logic_error("fake"); }
            bool suspendable() const override { return false; }
            void suspend() override {}
            void resume() override {}
        };
        std::shared_future<void> destroy_future = destroy_release.get_future().share();
        std::promise<void> factory_entered;
        std::promise<void> factory_release;
        std::shared_future<void> factory_future = factory_release.get_future().share();
        std::atomic<int> delayed_requests{0};

        RegistryPolicy policy;
        policy.models_max   = 1;
        policy.switch_after = std::chrono::seconds(0);
        ModelRegistry reg(
            {model("slow_unload"), model("delayed_load"), model("busy_one"), model("already_held")},
            policy,
            [&](const ModelDefinition& def) -> std::unique_ptr<ModelService> {
                if (def.id == "slow_unload") {
                    return std::make_unique<SlowDestroyService>(destroy_entered, destroy_future);
                }
                if (def.id == "delayed_load") {
                    factory_entered.set_value();
                    factory_future.wait();
                    return std::make_unique<FakeService>(def.id, false, journal);
                }
                return std::make_unique<FakeService>(def.id, false, journal);
            },
            true);

        reg.load("slow_unload");
        auto t_unload = std::async(std::launch::async, [&] { return reg.try_unload("slow_unload"); });
        expect(destroy_entered.get_future().wait_for(std::chrono::seconds(2)) ==
                   std::future_status::ready,
               "try_unload entered service teardown");
        const auto mid_unload = reg.try_unload("slow_unload");
        expect(mid_unload.outcome == ModelReleaseOutcome::Unloading,
               "concurrent try_unload reports unloading while teardown runs");
        destroy_release.set_value();
        expect(t_unload.get().outcome == ModelReleaseOutcome::Unloaded,
               "try_unload reports unloaded only after Engine destruction finishes");

        // Pre-hold already_held and test sleep_all(hold=false) preserves existing hold.
        reg.sleep("already_held", /*hold=*/true, /*wait=*/false);
        expect(reg.status("already_held")->held, "already_held starts held");

        // Delayed factory: start loading delayed_load, run bulk unload_all while it loads.
        std::atomic<bool> caller_saw_not_loaded{false};
        auto load_thread = std::thread([&] {
            try {
                auto lease = reg.acquire("delayed_load");
                ++delayed_requests;
            } catch (const ModelNotLoaded&) { caller_saw_not_loaded = true; }
        });
        expect(factory_entered.get_future().wait_for(std::chrono::seconds(2)) ==
                   std::future_status::ready,
               "delayed_load entered factory");
        const BulkReleaseReport bulk = reg.unload_all();
        bool saw_loading             = false;
        for (const auto& r : bulk.results) {
            if (r.model == "delayed_load" && r.outcome == ModelReleaseOutcome::Loading) {
                saw_loading = true;
            }
        }
        expect(saw_loading && !bulk.complete && bulk.any_pending,
               "unload_all reports loading for in-flight factory");

        // While pending_unload is set, a new acquire is rejected with ModelNotLoaded.
        bool rejected_pending = false;
        try {
            (void)reg.acquire("delayed_load");
        } catch (const ModelNotLoaded&) { rejected_pending = true; }
        expect(rejected_pending, "acquire rejects pending_unload slot immediately");

        // Release factory: must transition Loading -> Unloading -> Unloaded without running a request.
        factory_release.set_value();
        load_thread.join();
        expect(caller_saw_not_loaded.load() && delayed_requests.load() == 0 &&
                   state_of(reg, "delayed_load") == ModelState::Unloaded,
               "pending_unload transitions directly to unloaded and never runs a request");

        // sleep_all(hold=false) preserves existing hold on already_held.
        reg.load("busy_one");
        const BulkReleaseReport sleep_rep = reg.sleep_all(/*hold=*/false);
        bool preserved_hold               = false;
        for (const auto& r : sleep_rep.results) {
            if (r.model == "already_held" && r.outcome == ModelReleaseOutcome::Held) {
                preserved_hold = true;
            }
        }
        expect(preserved_hold && reg.status("already_held")->held,
               "sleep_all with auto_resume=true preserves existing holds");
    }

    // 3. Bulk barrier + queued waiter drain reservation cancellation.
    {
        Journal journal;
        SimMemory mem;
        mem.free_vram[0] = 5 * kGiB; // minus 1 GiB reserve = 4 GiB usable
        mem.free_ram     = 32 * kGiB;
        const std::map<std::string, SimModelSpec> specs{
            {"busy", {.device = 0, .vram_bytes = 3 * kGiB, .ram_bytes = 1 * kGiB}},
            {"waiter", {.device = 0, .vram_bytes = 3 * kGiB, .ram_bytes = 1 * kGiB}},
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        policy.switch_after = std::chrono::seconds(1);
        policy.hold_min     = std::chrono::seconds(0);
        ModelRegistry reg(
            {model("busy"), model("waiter")}, policy,
            [&](const ModelDefinition& def) {
                return std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = sim_estimator(specs)});

        auto busy_lease = reg.acquire("busy");
        std::atomic<bool> waiter_aborted{false};
        std::thread waiter_thread([&] {
            try {
                (void)reg.acquire("waiter");
            } catch (const ModelNotLoaded&) { waiter_aborted = true; }
        });
        expect(wait_for([&] { return reg.status("busy")->draining; }, std::chrono::seconds(3)),
               "waiter started draining busy model");
        const BulkReleaseReport rep = reg.unload_all();
        waiter_thread.join();
        expect(waiter_aborted.load() && !reg.status("busy")->draining &&
                   rep.any_pending,
               "bulk unload_all aborts queued waiter, clears drain reservation, and reports busy");
    }

    // 3b. Bulk admission barrier rejects concurrent acquire while bulk release runs.
    {
        std::promise<void> destroy_entered;
        std::promise<void> destroy_release;
        struct BarrierSlowService final : public ModelService {
            std::promise<void>& entered;
            std::promise<void>& release;
            BarrierSlowService(std::promise<void>& e, std::promise<void>& r)
                : entered(e), release(r) {}
            ~BarrierSlowService() override {
                entered.set_value();
                release.get_future().wait();
            }
            GenerationService& service() override { throw std::logic_error("fake"); }
            bool suspendable() const override { return false; }
            void suspend() override {}
            void resume() override {}
        };
        Journal journal;
        ModelRegistry reg(
            {model("slow"), model("idle")}, RegistryPolicy{},
            [&](const ModelDefinition& def) -> std::unique_ptr<ModelService> {
                if (def.id == "slow") {
                    return std::make_unique<BarrierSlowService>(destroy_entered, destroy_release);
                }
                return std::make_unique<FakeService>(def.id, false, journal);
            },
            true);
        reg.load("slow");
        auto bulk_fut = std::async(std::launch::async, [&] { return reg.unload_all(); });
        expect(destroy_entered.get_future().wait_for(std::chrono::seconds(2)) ==
                   std::future_status::ready,
               "bulk unload_all entered service teardown");
        bool barrier_rejected = false;
        try {
            (void)reg.acquire("idle");
        } catch (const ModelNotLoaded&) { barrier_rejected = true; }
        destroy_release.set_value();
        expect(bulk_fut.get().complete && barrier_rejected,
               "bulk admission barrier rejects concurrent acquire with ModelNotLoaded");
    }

    // 4. Live load progress: updates from loader thread while another thread observes, rate-limited
    //    SSE EventCursor without evicting 256 state transitions, and cleared on failure.
    {
        Journal journal;
        std::promise<void> loader_started;
        std::promise<void> loader_proceed;
        std::shared_future<void> proceed_future = loader_proceed.get_future().share();
        std::atomic<bool> fail_load{false};

        ModelRegistry reg(
            {model("prog"), model("other")}, RegistryPolicy{},
            [&](const ModelDefinition& def, ninfer::StartupObserver observer)
                -> std::unique_ptr<ModelService> {
                if (def.id == "prog") {
                    observer.callback({.phase         = ninfer::StartupPhase::WeightsMaterialize,
                                       .status        = ninfer::StartupStatus::Begin,
                                       .progress_unit = ninfer::StartupProgressUnit::Bytes,
                                       .current       = 100,
                                       .total         = 1000});
                    observer.callback({.phase         = ninfer::StartupPhase::WeightsMaterialize,
                                       .status        = ninfer::StartupStatus::Progress,
                                       .progress_unit = ninfer::StartupProgressUnit::Bytes,
                                       .current       = 250,
                                       .total         = 1000});
                    // Rapid progress within 250ms should update status() without flooding SSE.
                    observer.callback({.phase         = ninfer::StartupPhase::WeightsMaterialize,
                                       .status        = ninfer::StartupStatus::Progress,
                                       .progress_unit = ninfer::StartupProgressUnit::Bytes,
                                       .current       = 500,
                                       .total         = 1000});
                    loader_started.set_value();
                    proceed_future.wait();
                    if (fail_load.load()) { throw std::runtime_error("load failed"); }
                }
                return std::make_unique<FakeService>(def.id, false, journal);
            },
            true);

        ModelRegistry::EventCursor cursor;
        std::vector<ModelEvent> init_events;
        reg.events(cursor, std::chrono::milliseconds(0), init_events);

        std::thread loader([&] {
            try {
                reg.load("prog");
            } catch (...) {}
        });
        expect(loader_started.get_future().wait_for(std::chrono::seconds(2)) ==
                   std::future_status::ready,
               "prog loader emitted initial progress");

        const auto snap = reg.status("prog");
        expect(snap && snap->state == ModelState::Loading && snap->loading_progress &&
                   snap->loading_progress->phase == "weights_materialize" &&
                   snap->loading_progress->has_counter && snap->loading_progress->current == 500 &&
                   snap->loading_progress->total == 1000 &&
                   snap->loading_progress->unit == "bytes",
               "status().loading_progress reflects latest counter while loading");

        loader_proceed.set_value();
        loader.join();

        const auto done_snap = reg.status("prog");
        expect(done_snap && done_snap->state == ModelState::Loaded && !done_snap->loading_progress,
               "loading_progress clears on load completion");

        std::vector<ModelEvent> evs;
        reg.events(cursor, std::chrono::milliseconds(0), evs);
        int progress_evs = 0;
        int loaded_evs   = 0;
        for (const ModelEvent& e : evs) {
            if (e.event == "model_progress") { ++progress_evs; }
            if (e.event == "model_status" && e.state == ModelState::Loaded) { ++loaded_evs; }
        }
        expect(progress_evs == 1 && loaded_evs == 1,
               "SSE EventCursor rate-limits rapid progress within 250ms while keeping state events");

        // Verify failure clears loading_progress.
        reg.unload("prog");
        fail_load = true;
        std::promise<void> loader2_started;
        std::promise<void> loader2_proceed;
        std::shared_future<void> proceed2 = loader2_proceed.get_future().share();
        ModelRegistry reg2(
            {model("prog")}, RegistryPolicy{},
            [&](const ModelDefinition&, ninfer::StartupObserver observer)
                -> std::unique_ptr<ModelService> {
                observer.callback({.phase  = ninfer::StartupPhase::TargetPlan,
                                   .status = ninfer::StartupStatus::Begin});
                loader2_started.set_value();
                proceed2.wait();
                throw std::runtime_error("boom");
            },
            true);
        std::thread l2([&] {
            try {
                reg2.load("prog");
            } catch (...) {}
        });
        loader2_started.get_future().wait();
        expect(reg2.status("prog")->loading_progress &&
                   reg2.status("prog")->loading_progress->phase == "target_plan" &&
                   !reg2.status("prog")->loading_progress->has_counter,
               "phase without byte counter omits counter");
        loader2_proceed.set_value();
        l2.join();
        expect(!reg2.status("prog")->loading_progress && reg2.status("prog")->failed,
               "loading_progress clears on load failure");

        // Verify > 256 progress events never evict prior state transitions from the state deque.
        std::promise<void> flood_done;
        std::promise<void> flood_release;
        std::shared_future<void> flood_rel = flood_release.get_future().share();
        ModelRegistry reg3(
            {model("flood"), model("idle")}, RegistryPolicy{},
            [&](const ModelDefinition& def, ninfer::StartupObserver observer)
                -> std::unique_ptr<ModelService> {
                if (def.id == "flood") {
                    for (int i = 0; i < 300; ++i) {
                        observer.callback({.phase  = (i % 2 == 0)
                                                         ? ninfer::StartupPhase::TargetPlan
                                                         : ninfer::StartupPhase::WeightsMaterialize,
                                           .status = ninfer::StartupStatus::Begin});
                    }
                    flood_done.set_value();
                    flood_rel.wait();
                }
                return std::make_unique<FakeService>(def.id, false, journal);
            },
            true);
        ModelRegistry::EventCursor flood_cursor;
        std::vector<ModelEvent> dummy;
        reg3.events(flood_cursor, std::chrono::milliseconds(0), dummy);
        reg3.load("idle");
        std::thread flood_t([&] { reg3.load("flood"); });
        flood_done.get_future().wait();
        flood_release.set_value();
        flood_t.join();
        std::vector<ModelEvent> flooded;
        reg3.events(flood_cursor, std::chrono::milliseconds(0), flooded);
        bool saw_idle_loaded = false;
        int prog_count       = 0;
        for (const ModelEvent& e : flooded) {
            if (e.model == "idle" && e.event == "model_status" && e.state == ModelState::Loaded) {
                saw_idle_loaded = true;
            }
            if (e.event == "model_progress") { ++prog_count; }
        }
        expect(saw_idle_loaded && prog_count > 0 && prog_count <= 256,
               "300 progress phase transitions do not evict state transitions from state deque");
    }
}

void g2_models_cache_dir_and_prefix_cache_rules() {
    const std::filesystem::path root =
        std::filesystem::temp_directory_path() / "ninfer_test_g2_catalog";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const auto cache_root = root / "kv-cache";

    // 1. Preset rejects router-only models-cache-dir / models-cache-gib-per-model and global
    //    [*] prefix-cache-file.
    for (const char* bad_ini : {
             "[*]\nmodels-cache-dir = /tmp/c\n[m]\nmodel = /models/m.ninfer\n",
             "[*]\nmodels-cache-gib-per-model = 16\n[m]\nmodel = /models/m.ninfer\n",
             "[m]\nmodel = /models/m.ninfer\nmodels-cache-dir = /tmp/c\n",
             "[m]\nmodel = /models/m.ninfer\nmodels-cache-gib-per-model = 16\n",
             "[*]\nprefix-cache-file = /tmp/shared.cache\n[m]\nmodel = /models/m.ninfer\n",
         }) {
        bool rejected = false;
        try {
            (void)build_catalog(std::nullopt, ninfer::product::parse_config_text(bad_ini), {});
        } catch (const std::invalid_argument&) { rejected = true; }
        expect(rejected, "build_catalog must reject preset G2 router-only or global cache keys");
    }

    // 2. Duplicate normalized --prefix-cache-file across two models names both model ids.
    {
        const std::string dup_ini =
            "[alpha]\nmodel = /models/a.ninfer\nprefix-cache-file = sub/../dup.cache\n"
            "[beta]\nmodel = /models/b.ninfer\nprefix-cache-file = dup.cache\n";
        bool dup_rejected = false;
        try {
            (void)build_catalog(std::nullopt, ninfer::product::parse_config_text(dup_ini), {});
        } catch (const std::invalid_argument& err) {
            const std::string msg = err.what();
            dup_rejected          = msg.find("alpha") != std::string::npos &&
                           msg.find("beta") != std::string::npos;
        }
        expect(dup_rejected,
               "duplicate normalized --prefix-cache-file must fail and name both model ids");
    }

    // 3. --models-cache-dir injects --disk-kv-path and --disk-kv-restore (+ optional
    //    --disk-kv-gib), skips models opting out, and respects per-model overrides.
    {
        const auto cache_a   = (root / "custom-disk").lexically_normal();
        const auto pcf_dir   = root / "pcf";
        std::filesystem::create_directories(pcf_dir);
        const auto pcf_b     = (pcf_dir / "b.cache").lexically_normal();
        const std::string ini =
            "[plain]\nmodel = /models/plain.ninfer\n"
            "[over]\nmodel = /models/over.ninfer\ndisk-kv-gib = 12\nno-disk-kv-restore = true\n"
            "[custom_disk]\nmodel = /models/cd.ninfer\ndisk-kv-path = " +
            cache_a.string() +
            "\n"
            "[custom_pcf]\nmodel = /models/cp.ninfer\nprefix-cache-file = " +
            pcf_b.string() +
            "\n"
            "[no_reuse]\nmodel = /models/nr.ninfer\nprefix-reuse = false\n"
            "[hybrid_alt]\nmodel = /models/ha.ninfer\ndevice-snapshot-slots = 4\n";

        const auto catalog = build_catalog(
            std::nullopt, ninfer::product::parse_config_text(ini), {}, {}, cache_root, 32ULL);
        auto parse_entry = [&](const std::string& id) {
            for (const auto& m : catalog) {
                if (m.id == id) {
                    return parse_serve_options(ninfer::product::CommandLine{
                        .program = "ninfer-serve", .artifact = m.artifact.string(), .layers = m.layers});
                }
            }
            throw std::runtime_error("missing catalog entry: " + id);
        };

        const ServeOptions plain = parse_entry("plain");
        expect(plain.context_cache.disk_kv_path == cache_root &&
                   plain.context_cache.disk_kv_restore &&
                   plain.context_cache.disk_kv_capacity_bytes == (32ULL << 30U) &&
                   std::find(plain.effective_arguments.begin(), plain.effective_arguments.end(),
                             "--disk-kv-restore") != plain.effective_arguments.end(),
               "plain catalog model receives --disk-kv-path, --disk-kv-restore, and --disk-kv-gib");

        const ServeOptions over = parse_entry("over");
        expect(over.context_cache.disk_kv_path == cache_root &&
                   !over.context_cache.disk_kv_restore &&
                   over.context_cache.disk_kv_capacity_bytes == (12ULL << 30U),
               "per-model [over] section overrides --disk-kv-gib and --no-disk-kv-restore");

        const ServeOptions custom_disk = parse_entry("custom_disk");
        expect(custom_disk.context_cache.disk_kv_path == cache_a &&
                   !custom_disk.context_cache.disk_kv_restore,
               "explicit --disk-kv-path model skips --models-cache-dir injection");

        const ServeOptions custom_pcf = parse_entry("custom_pcf");
        expect(custom_pcf.context_cache.disk_kv_path.empty() &&
                   custom_pcf.context_cache.hybrid.persistent_file == pcf_b,
               "explicit --prefix-cache-file model skips --models-cache-dir injection");

        const ServeOptions no_reuse = parse_entry("no_reuse");
        expect(no_reuse.context_cache.disk_kv_path.empty() && !no_reuse.allow_prefix_reuse,
               "--no-prefix-reuse model skips --models-cache-dir injection");

        const ServeOptions hybrid_alt = parse_entry("hybrid_alt");
        expect(hybrid_alt.context_cache.disk_kv_path.empty() &&
                   hybrid_alt.context_cache.mode == ninfer::ContextCacheMode::Hybrid,
               "hybrid-only cache model skips --models-cache-dir injection");
    }

    // Review #6 & #8: estimate cache key tracks --prefix-cache-file creation, growth, and removal
    // while keeping plan() read-only. Seed and refresh stored estimates via load/unload so every
    // transition verifies cache hits when unchanged and invalidation when the file changes.
    {
        const std::filesystem::path pcache = root / "dynamic.pcache";
        int estimator_calls                = 0;
        std::uint64_t last_estimated_ram   = 0;
        ModelDefinition def                = model("pcache-model");
        def.options.artifact_path          = (root / "dummy.ninfer").string();
        { std::ofstream(def.options.artifact_path) << "x"; }
        def.options.context_cache.hybrid.persistent_file = pcache;

        SimMemory mem;
        mem.free_vram[0] = 24 * kGiB;
        mem.free_ram     = 32 * kGiB;
        Journal journal;
        const auto current_ram_for_pcache = [&]() -> std::uint64_t {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(pcache, ec);
            if (ec) { return 2 * kGiB; }
            if (sz <= 1024) { return 4 * kGiB; }
            return 7 * kGiB;
        };
        RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        ModelRegistry reg(
            {std::move(def)}, policy,
            [&](const ModelDefinition& d) {
                SimModelSpec spec{
                    .device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = current_ram_for_pcache()};
                return std::make_unique<SimService>(d.id, spec, mem, journal);
            },
            true,
            {.probe     = [&](const auto& devs) { return mem.probe(devs); },
             .estimator = [&](const ModelDefinition& d,
                              std::optional<ninfer::EngineMemoryBudget> budget) {
                 ++estimator_calls;
                 last_estimated_ram = current_ram_for_pcache();
                 const std::map<std::string, SimModelSpec> dyn_specs{
                     {"pcache-model",
                      {.device     = 0,
                       .vram_bytes = 4 * kGiB,
                       .ram_bytes  = last_estimated_ram}},
                 };
                 return sim_estimator(dyn_specs)(d, std::move(budget));
             }});

        // Seed the cached estimate via load + unload (absent pcache -> 2 GiB RAM).
        { auto lease = reg.acquire("pcache-model"); }
        reg.unload("pcache-model");
        const int seeded_calls = estimator_calls;
        expect(seeded_calls >= 1, "load seeds estimate cache for absent --prefix-cache-file");

        const AdmissionPlanPreview p_absent = reg.plan("pcache-model");
        expect(estimator_calls == seeded_calls && p_absent.fits &&
                   p_absent.remaining_ram_bytes.has_value() &&
                   *p_absent.remaining_ram_bytes == (32 * kGiB - 3 * kGiB - 2 * kGiB),
               "unchanged absent --prefix-cache-file hits cached estimate in plan()");

        // Creating the file invalidates the cached estimate and reflects 4 GiB RAM.
        { std::ofstream(pcache, std::ios::binary) << std::string(1024, 'a'); }
        const AdmissionPlanPreview p_created = reg.plan("pcache-model");
        expect(estimator_calls == seeded_calls + 1 && p_created.fits &&
                   p_created.remaining_ram_bytes.has_value() &&
                   *p_created.remaining_ram_bytes == (32 * kGiB - 3 * kGiB - 4 * kGiB),
               "creating --prefix-cache-file invalidates cached estimate in plan()");

        // Refresh stored estimate for the 1 KiB file, then grow it to 4 KiB (7 GiB RAM).
        { auto lease = reg.acquire("pcache-model"); }
        reg.unload("pcache-model");
        const int after_create_calls = estimator_calls;
        const AdmissionPlanPreview p_created_hit = reg.plan("pcache-model");
        expect(estimator_calls == after_create_calls && p_created_hit.fits &&
                   *p_created_hit.remaining_ram_bytes == (32 * kGiB - 3 * kGiB - 4 * kGiB),
               "unchanged 1 KiB --prefix-cache-file hits refreshed estimate cache");

        { std::ofstream(pcache, std::ios::binary | std::ios::trunc) << std::string(4096, 'b'); }
        const AdmissionPlanPreview p_grown = reg.plan("pcache-model");
        expect(estimator_calls == after_create_calls + 1 && p_grown.fits &&
                   p_grown.remaining_ram_bytes.has_value() &&
                   *p_grown.remaining_ram_bytes == (32 * kGiB - 3 * kGiB - 7 * kGiB),
               "growing --prefix-cache-file invalidates cached estimate (not just existence)");

        // Refresh stored estimate for the 4 KiB file, then remove it (back to 2 GiB RAM).
        { auto lease = reg.acquire("pcache-model"); }
        reg.unload("pcache-model");
        const int after_grow_calls = estimator_calls;
        std::filesystem::remove(pcache);
        const AdmissionPlanPreview p_removed = reg.plan("pcache-model");
        expect(estimator_calls == after_grow_calls + 1 && p_removed.fits &&
                   last_estimated_ram == 2 * kGiB,
               "removing --prefix-cache-file invalidates cached estimate in plan()");
    }

    std::filesystem::remove_all(root);
}

} // namespace

int main() {
    try {
        startup_group();
        lifecycle_under_one_slot();
        leases_hold_models();
        busy_model_makes_way();
        another_slot_frees_during_drain();
        queued_callers_share_timeout();
        hold_and_switch_off();
        idle_sleep_and_events();
        idle_expiry_respects_manual_hold();
        observing_is_not_use();
        failed_model_reloads();
        waiting_requests_share_load_failure(false);
        waiting_requests_share_load_failure(true);
        failed_load_answers_its_waiters();
        a_client_that_leaves_stops_waiting();
        sleep_that_fails();
        idle_unload_leaves_held_models();
        observer_drains_before_eviction();
        loads_serialize_under_multiple_slots();
        suspend_failure_falls_back_to_unload();
        eviction_time_excluded_from_room_timeout();
        stop_aborts_sleep_and_unload_waiting_for_observer();
        acquire_respects_manual_hold_during_suspend();
        single_model_mode();
        copies_of_one_model();
        conversation_prefixes();
        catalog();
        memory_co_residency_and_lru_eviction();
        memory_multi_victim_and_ram_shortage_unloads_sleepers_first();
        memory_oversized_and_held_sleeper_diagnostics();
        memory_split_gpu_skips_unrelated_victims_and_oldest_feasible();
        memory_oom_retry_and_startup_group_budget();
        memory_simultaneous_loads_failed_retry_and_repeated_cycles();
        memory_unbacked_kv_growth_and_pinned_only_shortage();
        memory_multi_victim_drain_polling_timeout_and_failed_sleep();
        memory_concurrent_loading_coordination();
        review_followup_regressions();
        g1_catalog_tables_and_auto_suspend();
        g1_held_unloaded_bulk_release_and_progress();
        g2_models_cache_dir_and_prefix_cache_rules();

        // Follow-up review: explicit --models-load-concurrency > 1 caps each overlapping load's
        // device budget to its own reservation, and multi-model cold estimates pass
        // multi_model_sizing = true to the estimator.
        {
            Journal journal;
            SimMemory mem;
            mem.free_vram[0] = 20 * kGiB;
            mem.free_ram     = 48 * kGiB;
            mem.free_pinned  = 48 * kGiB;
            const std::map<std::string, SimModelSpec> specs{
                {"m1", {.device = 0, .vram_bytes = 8 * kGiB, .ram_bytes = 2 * kGiB, .pinned_bytes = 1 * kGiB}},
                {"m2", {.device = 0, .vram_bytes = 8 * kGiB, .ram_bytes = 2 * kGiB, .pinned_bytes = 1 * kGiB}},
            };
            std::atomic<bool> saw_multi_model_cold_estimate{false};
            std::atomic<std::uint64_t> m1_admitted_vram_cap{0};
            std::atomic<std::uint64_t> m2_admitted_vram_cap{0};
            std::mutex gate_mu;
            std::condition_variable gate_cv;
            int active_in_factory         = 0;
            int max_concurrent_in_factory = 0;
            std::atomic<bool> both_overlapped{true};
            RegistryPolicy policy;
            policy.models_max            = 0;
            policy.memory_aware          = true;
            policy.load_concurrency      = 2;
            policy.load_concurrency_auto = false;
            ModelRegistry reg(
                {model("m1"), model("m2")}, policy,
                [&](const ModelDefinition& def) {
                    if (def.options.memory_budget && !def.options.memory_budget->devices.empty()) {
                        const std::uint64_t cap = def.options.memory_budget->devices[0].budget_bytes;
                        if (def.id == "m1") { m1_admitted_vram_cap.store(cap); }
                        if (def.id == "m2") { m2_admitted_vram_cap.store(cap); }
                    }
                    {
                        std::unique_lock lk(gate_mu);
                        ++active_in_factory;
                        max_concurrent_in_factory =
                            std::max(max_concurrent_in_factory, active_in_factory);
                        gate_cv.notify_all();
                        const bool synced = gate_cv.wait_for(
                            lk, std::chrono::seconds(2),
                            [&] { return max_concurrent_in_factory >= 2; });
                        if (!synced) { both_overlapped.store(false); }
                    }
                    auto svc = std::make_unique<SimService>(def.id, specs.at(def.id), mem, journal);
                    {
                        std::lock_guard lk(gate_mu);
                        --active_in_factory;
                    }
                    return svc;
                },
                true,
                {.probe     = [&](const auto& devs) { return mem.probe(devs); },
                 .estimator = [&](const ModelDefinition& def,
                                  const std::optional<ninfer::EngineMemoryBudget>& budget) {
                     if (budget && budget->multi_model_sizing && budget->devices.empty()) {
                         saw_multi_model_cold_estimate.store(true);
                     }
                     return sim_estimator(specs)(def, budget);
                 }});
            std::thread t1([&] { auto l = reg.acquire("m1"); });
            std::thread t2([&] { auto l = reg.acquire("m2"); });
            t1.join();
            t2.join();
            expect(saw_multi_model_cold_estimate.load(),
                   "multi-model cold estimate passes multi_model_sizing = true to estimator");
            expect(both_overlapped.load() && max_concurrent_in_factory >= 2 &&
                       active_in_factory == 0 && m1_admitted_vram_cap.load() == 8 * kGiB &&
                       m2_admitted_vram_cap.load() == 8 * kGiB,
                   "overlapping explicit concurrent loads cap each device budget to its own reservation");
        }

        // Lazy host KV pinning: unpinned pending_host_kv_bytes stay in guaranteed peaks so a
        // competing load cannot double-count the unpinned portion of an elastic host KV budget.
        // Once the lazy cache pins the remaining pages and OS free RAM drops by the same amount,
        // a peer model that fits in the remaining RAM must load without evicting the first model.
        {
            struct LazyState {
                std::mutex mu;
                ninfer::CurrentBackingSnapshot backing;
                void set(ninfer::CurrentBackingSnapshot b) {
                    std::lock_guard lock(mu);
                    backing = std::move(b);
                }
                ninfer::CurrentBackingSnapshot get() {
                    std::lock_guard lock(mu);
                    return backing;
                }
            };
            struct LazyPinService final : public ModelService {
                std::shared_ptr<LazyState> state;
                explicit LazyPinService(std::shared_ptr<LazyState> s) : state(std::move(s)) {}
                GenerationService& service() override { throw std::logic_error("fake"); }
                bool suspendable() const override { return false; }
                void suspend() override {}
                void resume() override {}
                ninfer::CurrentBackingSnapshot current_backing() const override {
                    return state->get();
                }
                ninfer::TransitionMemoryEstimate unload_transition() const override {
                    const auto b = state->get();
                    ninfer::TransitionMemoryEstimate u;
                    u.source_devices        = b.devices;
                    u.released_devices      = b.devices;
                    u.source_ram_bytes      = b.ram_bytes;
                    u.released_ram_bytes    = b.ram_bytes;
                    u.source_pinned_bytes   = b.pinned_bytes;
                    u.released_pinned_bytes = b.pinned_bytes;
                    return u;
                }
            };
            Journal journal;
            SimMemory mem;
            // 24 GiB VRAM, 16 GiB RAM total:
            //   - "lazy" commits 8 GiB RAM (2 GiB pinned now, 6 GiB pending) and 4 GiB VRAM.
            //   - After background pinning completes, OS free RAM drops from 14 GiB to 8 GiB.
            //   - With default 4 GiB router host reserve, "peer" needs 4 GiB RAM (fits exactly
            //     only when pending_host_kv_bytes drops from 6 GiB to 0).
            mem.free_vram[0] = 24 * kGiB;
            mem.free_ram     = 16 * kGiB;
            auto lazy_state  = std::make_shared<LazyState>();
            RegistryPolicy policy;
            policy.models_max   = 0;
            policy.memory_aware = true;
            ModelRegistry reg(
                {model("lazy"), model("peer")}, policy,
                [&](const ModelDefinition& def) {
                    if (def.id == "lazy") {
                        mem.free_vram[0] -= 4 * kGiB;
                        mem.free_ram -= 2 * kGiB;
                        ninfer::CurrentBackingSnapshot b;
                        b.devices                = {{.device = 0, .budget_bytes = 4 * kGiB}};
                        b.ram_bytes              = 2 * kGiB;
                        b.pinned_bytes           = 2 * kGiB;
                        b.pending_host_kv_bytes  = 6 * kGiB;
                        b.host_kv_capacity_bytes = 8 * kGiB;
                        lazy_state->set(std::move(b));
                        return std::make_unique<LazyPinService>(lazy_state);
                    }
                    mem.free_vram[0] -= 4 * kGiB;
                    mem.free_ram -= 4 * kGiB;
                    auto peer_state = std::make_shared<LazyState>();
                    ninfer::CurrentBackingSnapshot b;
                    b.devices      = {{.device = 0, .budget_bytes = 4 * kGiB}};
                    b.ram_bytes    = 4 * kGiB;
                    b.pinned_bytes = 4 * kGiB;
                    peer_state->set(std::move(b));
                    return std::make_unique<LazyPinService>(std::move(peer_state));
                },
                true,
                {.probe     = [&](const auto& devs) { return mem.probe(devs); },
                 .estimator = [&](const ModelDefinition& def,
                                  const std::optional<ninfer::EngineMemoryBudget>&) {
                     ninfer::LoadMemoryEstimate est;
                     est.fits = true;
                     est.devices.push_back({.device               = 0,
                                            .steady_bytes         = 4 * kGiB,
                                            .peak_bytes           = 4 * kGiB,
                                            .unload_release_bytes = 4 * kGiB});
                     if (def.id == "lazy") {
                         est.host.steady_ram_bytes     = 8 * kGiB;
                         est.host.peak_ram_bytes       = 8 * kGiB;
                         est.host.elastic_ram_bytes    = 6 * kGiB;
                         est.host.steady_pinned_bytes  = 8 * kGiB;
                         est.host.peak_pinned_bytes    = 8 * kGiB;
                         est.host.elastic_pinned_bytes = 6 * kGiB;
                     } else {
                         est.host.steady_ram_bytes    = 4 * kGiB;
                         est.host.peak_ram_bytes      = 4 * kGiB;
                         est.host.steady_pinned_bytes = 4 * kGiB;
                         est.host.peak_pinned_bytes   = 4 * kGiB;
                     }
                     est.load_transition =
                         ninfer::runtime::build_load_transition(est.devices, est.host);
                     return est;
                 }});
            {
                auto lazy_lease = reg.acquire("lazy");
                const auto st   = reg.status("lazy");
                expect(st && st->memory.guaranteed.ram_bytes == 8 * kGiB &&
                           st->memory.guaranteed.pinned_bytes == 8 * kGiB &&
                           st->memory.effective.ram_bytes == 2 * kGiB &&
                           st->memory.effective.pinned_bytes == 2 * kGiB,
                       "pending_host_kv_bytes stays reserved in guaranteed host RAM and pinned "
                       "peaks");

                // Background pinning finishes: 6 GiB more pinned, OS free RAM drops by 6 GiB.
                mem.free_ram -= 6 * kGiB;
                ninfer::CurrentBackingSnapshot grown;
                grown.devices                = {{.device = 0, .budget_bytes = 4 * kGiB}};
                grown.ram_bytes              = 8 * kGiB;
                grown.pinned_bytes           = 8 * kGiB;
                grown.pending_host_kv_bytes  = 0;
                grown.host_kv_capacity_bytes = 8 * kGiB;
                lazy_state->set(std::move(grown));
            }
            auto peer_lease = reg.acquire("peer");
            const auto st_lazy_after = reg.status("lazy");
            const auto st_peer_after = reg.status("peer");
            expect(st_lazy_after && st_lazy_after->state == ModelState::Loaded &&
                       st_peer_after && st_peer_after->state == ModelState::Loaded,
                   "peer model fits without evicting lazy model after 2 GiB to 8 GiB pin growth");
        }

        // Permanent cache shrinkage: when host KV cache permanently lowers its budget after a
        // refusal, the router releases the dropped portion from the guaranteed RAM and pinned
        // peaks so a competing load that fits in the freed space is admitted in both preview and
        // actual load without evicting the first model.
        {
            struct ShrinkState {
                std::mutex mu;
                ninfer::CurrentBackingSnapshot backing;
                void set(ninfer::CurrentBackingSnapshot b) {
                    std::lock_guard lock(mu);
                    backing = std::move(b);
                }
                ninfer::CurrentBackingSnapshot get() {
                    std::lock_guard lock(mu);
                    return backing;
                }
            };
            struct ShrinkService final : public ModelService {
                std::shared_ptr<ShrinkState> state;
                explicit ShrinkService(std::shared_ptr<ShrinkState> s) : state(std::move(s)) {}
                GenerationService& service() override { throw std::logic_error("fake"); }
                bool suspendable() const override { return false; }
                void suspend() override {}
                void resume() override {}
                ninfer::CurrentBackingSnapshot current_backing() const override {
                    return state->get();
                }
                ninfer::TransitionMemoryEstimate unload_transition() const override {
                    const auto b = state->get();
                    ninfer::TransitionMemoryEstimate u;
                    u.source_devices        = b.devices;
                    u.released_devices      = b.devices;
                    u.source_ram_bytes      = b.ram_bytes;
                    u.released_ram_bytes    = b.ram_bytes;
                    u.source_pinned_bytes   = b.pinned_bytes;
                    u.released_pinned_bytes = b.pinned_bytes;
                    return u;
                }
            };
            Journal journal;
            SimMemory mem;
            // 24 GiB VRAM, 16 GiB RAM total:
            //   - "shrink" guarantees 9 GiB (1 GiB non-cache + 8 GiB host KV budget), initially
            //     backing 3 GiB (1 GiB non-cache + 2 GiB cache) and leaving 6 GiB pending.
            //     OS free RAM drops from 16 GiB to 13 GiB.
            //   - Host refuses further pins: host_kv_capacity_bytes permanently shrinks to 2 GiB
            //     and pending_host_kv_bytes becomes 0. OS free RAM stays 13 GiB.
            //   - With default 4 GiB router host reserve, "fit" needs 9 GiB RAM/pinned (exact fit
            //     in 13 - 4 = 9 GiB only when the dropped 6 GiB guarantee is released).
            mem.free_vram[0] = 24 * kGiB;
            mem.free_ram     = 16 * kGiB;
            auto shrink_state = std::make_shared<ShrinkState>();
            RegistryPolicy policy;
            policy.models_max   = 0;
            policy.memory_aware = true;
            ModelRegistry reg(
                {model("shrink"), model("fit")}, policy,
                [&](const ModelDefinition& def) {
                    if (def.id == "shrink") {
                        mem.free_vram[0] -= 4 * kGiB;
                        mem.free_ram -= 3 * kGiB;
                        ninfer::CurrentBackingSnapshot b;
                        b.devices                = {{.device = 0, .budget_bytes = 4 * kGiB}};
                        b.ram_bytes              = 3 * kGiB;
                        b.pinned_bytes           = 3 * kGiB;
                        b.pending_host_kv_bytes  = 6 * kGiB;
                        b.host_kv_capacity_bytes = 8 * kGiB;
                        shrink_state->set(std::move(b));
                        return std::make_unique<ShrinkService>(shrink_state);
                    }
                    mem.free_vram[0] -= 4 * kGiB;
                    mem.free_ram -= 9 * kGiB;
                    auto fit_state = std::make_shared<ShrinkState>();
                    ninfer::CurrentBackingSnapshot b;
                    b.devices      = {{.device = 0, .budget_bytes = 4 * kGiB}};
                    b.ram_bytes    = 9 * kGiB;
                    b.pinned_bytes = 9 * kGiB;
                    fit_state->set(std::move(b));
                    return std::make_unique<ShrinkService>(std::move(fit_state));
                },
                true,
                {.probe     = [&](const auto& devs) { return mem.probe(devs); },
                 .estimator = [&](const ModelDefinition& def,
                                  const std::optional<ninfer::EngineMemoryBudget>&) {
                     ninfer::LoadMemoryEstimate est;
                     est.fits = true;
                     est.devices.push_back({.device               = 0,
                                            .steady_bytes         = 4 * kGiB,
                                            .peak_bytes           = 4 * kGiB,
                                            .unload_release_bytes = 4 * kGiB});
                     if (def.id == "shrink") {
                         est.host.steady_ram_bytes     = 9 * kGiB;
                         est.host.peak_ram_bytes       = 9 * kGiB;
                         est.host.elastic_ram_bytes    = 6 * kGiB;
                         est.host.steady_pinned_bytes  = 9 * kGiB;
                         est.host.peak_pinned_bytes    = 9 * kGiB;
                         est.host.elastic_pinned_bytes = 6 * kGiB;
                     } else {
                         est.host.steady_ram_bytes    = 9 * kGiB;
                         est.host.peak_ram_bytes      = 9 * kGiB;
                         est.host.steady_pinned_bytes = 9 * kGiB;
                         est.host.peak_pinned_bytes   = 9 * kGiB;
                     }
                     est.load_transition =
                         ninfer::runtime::build_load_transition(est.devices, est.host);
                     return est;
                 }});
            {
                auto shrink_lease = reg.acquire("shrink");
                const auto st_before = reg.status("shrink");
                expect(st_before && st_before->memory.guaranteed.ram_bytes == 9 * kGiB &&
                           st_before->memory.guaranteed.pinned_bytes == 9 * kGiB,
                       "shrink model starts with 9 GiB guaranteed host RAM and pinned peaks");

                // Host refuses more pages: cache budget permanently drops from 8 GiB to 2 GiB.
                ninfer::CurrentBackingSnapshot shrunk;
                shrunk.devices                = {{.device = 0, .budget_bytes = 4 * kGiB}};
                shrunk.ram_bytes              = 3 * kGiB;
                shrunk.pinned_bytes           = 3 * kGiB;
                shrunk.pending_host_kv_bytes  = 0;
                shrunk.host_kv_capacity_bytes = 2 * kGiB;
                shrink_state->set(std::move(shrunk));
            }
            const auto preview = reg.plan("fit");
            expect(preview.fits && !preview.requires_eviction,
                   "plan preview admits exact-fit peer after permanent cache shrinkage");
            const auto st_shrunk = reg.status("shrink");
            expect(st_shrunk && st_shrunk->memory.guaranteed.ram_bytes == 3 * kGiB &&
                       st_shrunk->memory.guaranteed.pinned_bytes == 3 * kGiB,
                   "status reports shrunk guaranteed host RAM and pinned peaks (3 GiB)");
            auto fit_lease = reg.acquire("fit");
            const auto st_s_after = reg.status("shrink");
            const auto st_f_after = reg.status("fit");
            expect(st_s_after && st_s_after->state == ModelState::Loaded &&
                       st_f_after && st_f_after->state == ModelState::Loaded,
                   "exact-fit peer loads without evicting shrink model after cache shrinkage");
        }

        // Follow-up review: estimate cache key must track --loop-adapter and --draft-model
        // changes between unload and reload, and missing external drafter files must fail
        // estimation before evicting a resident model (and never reuse a stale estimate after a
        // background estimation failure).
        {
            const std::filesystem::path root =
                std::filesystem::temp_directory_path() / "ninfer_test_external_cache_key";
            std::filesystem::remove_all(root);
            std::filesystem::create_directories(root);

            for (const bool test_loop_adapter : {true, false}) {
                const std::string tag = test_loop_adapter ? "loop-adapter" : "draft-model";
                const std::filesystem::path main_art = root / (tag + "-main.ninfer");
                const std::filesystem::path ext_file = root / (tag + "-ext.ninfer");
                { std::ofstream(main_art) << "main"; }
                { std::ofstream(ext_file, std::ios::binary) << std::string(512, '1'); }

                ModelDefinition def   = model("ext-model");
                def.options.artifact_path = main_art.string();
                if (test_loop_adapter) {
                    def.options.loop_depth.adapter = ext_file;
                } else {
                    def.options.speculative.backend     = ninfer::SpeculativeBackend::DSpine;
                    def.options.speculative.draft_model = ext_file.string();
                }

                ModelDefinition peer = model("peer");
                peer.options.artifact_path = main_art.string();

                SimMemory mem;
                mem.free_vram[0] = 24 * kGiB;
                mem.free_ram     = 14 * kGiB; // Usable host RAM after 3 GiB reserve = 11 GiB.
                Journal journal;
                std::atomic<int> ext_estimator_calls{0};

                const auto ram_for_ext = [&]() -> std::uint64_t {
                    std::error_code ec;
                    const auto sz = std::filesystem::file_size(ext_file, ec);
                    if (ec) { throw std::runtime_error("missing external file: " + ext_file.string()); }
                    return sz <= 1024 ? 4 * kGiB : 9 * kGiB;
                };

                RegistryPolicy policy;
                policy.models_max   = 0;
                policy.memory_aware = true;
                ModelRegistry reg(
                    {def, peer}, policy,
                    [&](const ModelDefinition& d) {
                        const std::uint64_t ram =
                            d.id == "peer" ? 5 * kGiB : ram_for_ext();
                        return std::make_unique<SimService>(
                            d.id, SimModelSpec{.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = ram},
                            mem, journal);
                    },
                    /*router_mode=*/true,
                    {.probe     = [&](const auto& devs) { return mem.probe(devs); },
                     .estimator = [&](const ModelDefinition& d,
                                      std::optional<ninfer::EngineMemoryBudget> budget) {
                         if (d.id == "ext-model") { ext_estimator_calls.fetch_add(1); }
                         const std::uint64_t ram =
                             d.id == "peer" ? 5 * kGiB : ram_for_ext();
                         const std::map<std::string, SimModelSpec> specs{
                             {d.id, {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = ram}},
                         };
                         return sim_estimator(specs)(d, std::move(budget));
                     }});

                // Seed cached estimate with small external file (4 GiB RAM), then unload.
                { auto l = reg.acquire("ext-model"); }
                reg.unload("ext-model");
                const int seeded_calls = ext_estimator_calls.load();
                expect(seeded_calls >= 1, "initial load seeds estimate cache");

                // Load peer (5 GiB RAM). Remaining usable RAM = 11 - 5 = 6 GiB.
                { auto l = reg.acquire("peer"); }

                // Unchanged external file hits cached estimate (4 GiB <= 6 GiB -> no eviction).
                const auto p_hit = reg.plan("ext-model");
                expect(ext_estimator_calls.load() == seeded_calls && p_hit.fits &&
                           !p_hit.requires_eviction,
                       "unchanged external file hits cached estimate and fits beside peer");

                // Replace external file with a larger one (9 GiB RAM > 6 GiB remaining).
                // Must invalidate cached estimate and change BOTH plan() and live admission
                // (requiring eviction of peer).
                { std::ofstream(ext_file, std::ios::binary | std::ios::trunc) << std::string(4096, '3'); }
                const auto p_replaced = reg.plan("ext-model");
                expect(ext_estimator_calls.load() == seeded_calls + 1 && p_replaced.fits &&
                           p_replaced.requires_eviction,
                       "replacing external file invalidates cache and requires peer eviction in plan()");

                { auto l = reg.acquire("ext-model"); }
                const auto st_peer_after = reg.status("peer");
                const auto st_ext_after  = reg.status("ext-model");
                expect(st_peer_after && st_peer_after->state == ModelState::Unloaded &&
                           st_ext_after && st_ext_after->state == ModelState::Loaded,
                       "replacing external file changes live admission decision and evicts peer");
                reg.unload("ext-model");
            }

            // Background failure key isolation & invalid/missing external DSpine drafter:
            // enable policy.background_estimate so the worker thread actually runs, gate the
            // worker before it scans dspine-model, verify it records one background failure and
            // skips the failed key on subsequent scans without overwriting the old estimate key,
            // verify foreground acquire() retries and fails (leaving resident loaded) for both
            // invalid-config and missing drafter files, and verify restoring a valid drafter
            // allows retry and loads dspine-model.
            {
                const std::filesystem::path main_art   = root / "dspine-main.ninfer";
                const std::filesystem::path dspine_art = root / "dspine-drafter.ninfer";
                { std::ofstream(main_art) << "main"; }
                const nlohmann::json valid_dspine_cfg = {
                    {"architectures", nlohmann::json::array({"DSpineDraftModel"})},
                    {"model_type", "qwen3"},
                    {"hidden_size", 5120},
                    {"intermediate_size", 17408},
                    {"num_hidden_layers", 5},
                    {"num_attention_heads", 32},
                    {"num_key_value_heads", 8},
                    {"head_dim", 128},
                    {"max_position_embeddings", 32768},
                    {"vocab_size", 151936},
                    {"num_target_layers", 64},
                    {"block_size", 16},
                    {"sliding_window", 8192},
                    {"rms_norm_eps", 1e-6},
                    {"rope_parameters", {{"rope_theta", 1e7}}},
                    {"layer_types",
                     nlohmann::json::array({"sliding_attention", "sliding_attention",
                                            "sliding_attention", "sliding_attention",
                                            "sliding_attention"})},
                    {"dspine_config",
                     {{"target_layer_ids", nlohmann::json::array({0, 15, 31, 47, 63})},
                      {"mask_token_id", 0},
                      {"code_size", 256},
                      {"rank", 64},
                      {"head_top_k", 16},
                      {"bridge_eps", 1e-6}}},
                };
                write_minimal_v3_artifact(dspine_art, {{"dspine", valid_dspine_cfg}},
                                          nlohmann::json::object());

                ModelDefinition resident = model("resident");
                resident.options.artifact_path = main_art.string();

                ModelDefinition dspine_def = model("dspine-model");
                dspine_def.options.artifact_path           = main_art.string();
                dspine_def.options.speculative.backend     = ninfer::SpeculativeBackend::DSpine;
                dspine_def.options.speculative.draft_model = dspine_art.string();

                SimMemory mem;
                mem.free_vram[0] = 24 * kGiB;
                mem.free_ram     = 32 * kGiB;
                Journal journal;
                std::mutex gate_mu;
                std::condition_variable gate_cv;
                bool bg_entered_resident = false;
                bool allow_bg_continue   = false;
                const std::thread::id main_tid = std::this_thread::get_id();
                std::atomic<int> dspine_bg_failures{0};
                std::atomic<int> dspine_fg_failures{0};

                RegistryPolicy policy;
                policy.models_max          = 0;
                policy.memory_aware        = true;
                policy.background_estimate = true;
                ModelRegistry reg(
                    {resident, dspine_def}, policy,
                    [&](const ModelDefinition& d) {
                        return std::make_unique<SimService>(
                            d.id,
                            SimModelSpec{.device      = 0,
                                         .vram_bytes  = 16 * kGiB,
                                         .ram_bytes   = 4 * kGiB,
                                         .suspendable = false},
                            mem, journal);
                    },
                    /*router_mode=*/true,
                    {.probe     = [&](const auto& devs) { return mem.probe(devs); },
                     .estimator = [&](const ModelDefinition& d,
                                      std::optional<ninfer::EngineMemoryBudget> budget) {
                         const bool is_bg = std::this_thread::get_id() != main_tid;
                         if (is_bg && d.id == "resident") {
                             std::unique_lock lk(gate_mu);
                             bg_entered_resident = true;
                             gate_cv.notify_all();
                             gate_cv.wait(lk, [&] { return allow_bg_continue; });
                         }
                         if (d.id == "dspine-model") {
                             try {
                                 (void)ninfer::models::dspine::read_config(dspine_art);
                             } catch (...) {
                                 if (is_bg) {
                                     dspine_bg_failures.fetch_add(1);
                                     gate_cv.notify_all();
                                 } else {
                                     dspine_fg_failures.fetch_add(1);
                                 }
                                 throw;
                             }
                         }
                         const std::map<std::string, SimModelSpec> specs{
                             {d.id,
                              {.device      = 0,
                               .vram_bytes  = 16 * kGiB,
                               .ram_bytes   = 4 * kGiB,
                               .suspendable = false}},
                         };
                         return sim_estimator(specs)(d, std::move(budget));
                     }});
                // Release the paused background worker on every exit (including setup exceptions)
                // before `reg`'s destructor joins the worker thread.
                struct BgGateRelease {
                    std::mutex& mu;
                    std::condition_variable& cv;
                    bool& allow;
                    ~BgGateRelease() {
                        {
                            std::lock_guard lk(mu);
                            allow = true;
                        }
                        cv.notify_all();
                    }
                } release_bg_gate{gate_mu, gate_cv, allow_bg_continue};

                // Wait until the background worker starts scanning resident (parked before
                // dspine-model).
                {
                    std::unique_lock lk(gate_mu);
                    const bool started = gate_cv.wait_for(
                        lk, std::chrono::seconds(2), [&] { return bg_entered_resident; });
                    expect(started, "background estimate worker must start when enabled");
                }

                // Seed a valid estimate for dspine-model (K1), unload it, then load resident.
                { auto l = reg.acquire("dspine-model"); }
                reg.unload("dspine-model");
                { auto l = reg.acquire("resident"); }

                // Replace the standalone DSpine file with a readable file whose config is invalid
                // (missing architecture), then release the background worker so it scans
                // dspine-model on the new key (K2) and records one background failure.
                write_minimal_v3_artifact(
                    dspine_art,
                    {{"dspine", {{"num_hidden_layers", 5}, {"sliding_window", 8192}}}},
                    nlohmann::json::object());
                {
                    std::lock_guard lk(gate_mu);
                    allow_bg_continue = true;
                }
                gate_cv.notify_all();

                {
                    std::unique_lock lk(gate_mu);
                    const bool got_bg_fail = gate_cv.wait_for(
                        lk, std::chrono::seconds(2),
                        [&] { return dspine_bg_failures.load() >= 1; });
                    expect(got_bg_fail && dspine_bg_failures.load() == 1,
                           "background worker must record exactly one failure on invalid drafter");
                }
                // Give the worker time to run another scan pass; it must skip the failed key.
                std::this_thread::sleep_for(std::chrono::milliseconds(80));
                expect(dspine_bg_failures.load() == 1,
                       "background worker must skip the failed key without spinning");

                // Foreground acquire() must NOT reuse the stale K1 estimate; it must retry
                // estimation, fail, and leave resident loaded.
                bool invalid_failed = false;
                try {
                    auto l = reg.acquire("dspine-model");
                } catch (const ModelLoadFailed&) { invalid_failed = true; }
                expect(invalid_failed && dspine_fg_failures.load() == 1,
                       "invalid DSpine drafter must fail foreground retry without reusing stale estimate");
                const auto st_res_invalid = reg.status("resident");
                expect(st_res_invalid && st_res_invalid->state == ModelState::Loaded,
                       "resident model must stay loaded when competing DSpine drafter is invalid");

                // Deleting the file completely also fails foreground retry and preserves resident.
                std::filesystem::remove(dspine_art);
                bool missing_failed = false;
                try {
                    auto l = reg.acquire("dspine-model");
                } catch (const ModelLoadFailed&) { missing_failed = true; }
                expect(missing_failed && dspine_fg_failures.load() == 2,
                       "missing DSpine drafter must fail foreground load");
                const auto st_res_missing = reg.status("resident");
                expect(st_res_missing && st_res_missing->state == ModelState::Loaded,
                       "resident model must stay loaded when competing DSpine drafter is missing");

                // Restoring a valid standalone DSpine file changes the key and allows retry.
                write_minimal_v3_artifact(dspine_art, {{"dspine", valid_dspine_cfg}},
                                          nlohmann::json::object());
                { auto l = reg.acquire("dspine-model"); }
                const auto st_dspine = reg.status("dspine-model");
                const auto st_res2   = reg.status("resident");
                expect(st_dspine && st_dspine->state == ModelState::Loaded &&
                           st_res2 && st_res2->state == ModelState::Unloaded,
                       "restoring valid DSpine drafter file allows retry and loads model");
            }

            // Verify that a setup exception while the background worker is paused unwinds cleanly
            // via the scope guard without deadlocking ~ModelRegistry().
            {
                const std::filesystem::path main_art = root / "unwind-main.ninfer";
                { std::ofstream(main_art) << "main"; }
                ModelDefinition m = model("unwind-model");
                m.options.artifact_path = main_art.string();

                SimMemory mem;
                mem.free_vram[0] = 24 * kGiB;
                mem.free_ram     = 32 * kGiB;
                Journal journal;
                std::mutex gate_mu;
                std::condition_variable gate_cv;
                bool bg_entered    = false;
                bool allow_bg_exit = false;
                const std::thread::id main_tid = std::this_thread::get_id();

                RegistryPolicy policy;
                policy.models_max          = 0;
                policy.memory_aware        = true;
                policy.background_estimate = true;

                bool caught_setup_error = false;
                try {
                    ModelRegistry reg(
                        {m}, policy,
                        [&](const ModelDefinition& d) {
                            return std::make_unique<SimService>(
                                d.id,
                                SimModelSpec{.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB},
                                mem, journal);
                        },
                        /*router_mode=*/true,
                        {.probe     = [&](const auto& devs) { return mem.probe(devs); },
                         .estimator = [&](const ModelDefinition& d,
                                          std::optional<ninfer::EngineMemoryBudget> budget) {
                             if (std::this_thread::get_id() != main_tid) {
                                 std::unique_lock lk(gate_mu);
                                 bg_entered = true;
                                 gate_cv.notify_all();
                                 gate_cv.wait(lk, [&] { return allow_bg_exit; });
                             }
                             const std::map<std::string, SimModelSpec> specs{
                                 {d.id, {.device = 0, .vram_bytes = 4 * kGiB, .ram_bytes = 2 * kGiB}},
                             };
                             return sim_estimator(specs)(d, std::move(budget));
                         }});
                    struct BgGateRelease {
                        std::mutex& mu;
                        std::condition_variable& cv;
                        bool& allow;
                        ~BgGateRelease() {
                            {
                                std::lock_guard lk(mu);
                                allow = true;
                            }
                            cv.notify_all();
                        }
                    } release_gate{gate_mu, gate_cv, allow_bg_exit};

                    {
                        std::unique_lock lk(gate_mu);
                        const bool started = gate_cv.wait_for(
                            lk, std::chrono::seconds(2), [&] { return bg_entered; });
                        expect(started, "background worker must reach gate before forced setup throw");
                    }
                    throw std::runtime_error("forced setup failure");
                } catch (const std::runtime_error& e) {
                    caught_setup_error =
                        std::string_view(e.what()) == "forced setup failure";
                }
                expect(caught_setup_error,
                       "setup exception while background worker is paused must unwind without hanging");
            }

            std::filesystem::remove_all(root);
        }
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " expectation(s) failed\n";
        return 1;
    }
    std::cout << "model registry: ok\n";
    return 0;
}
