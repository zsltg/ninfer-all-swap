#include "runtime/engine/load_estimate.h"
#include "serve/http_server.h"

#include <nlohmann/json.hpp>
#include <spdlog/logger.h>

#include <chrono>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using Json = nlohmann::json;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    int failures = 0;
    using ninfer::serve::api_route_pattern;
    using ninfer::serve::canonical_api_path;

    // An Anthropic SDK given a base URL ending in /v1 adds one more /v1; only that one is removed.
    failures += check(canonical_api_path("/v1/v1/messages") == "/v1/messages" &&
                          canonical_api_path("/v1/v1/models/qwen") == "/v1/models/qwen",
                      "a doubled /v1 prefix must name the /v1 endpoint");
    failures += check(canonical_api_path("/v1/messages") == "/v1/messages" &&
                          canonical_api_path("/v1/v1/v1/messages") == "/v1/v1/messages" &&
                          canonical_api_path("/v1/v1") == "/v1/v1" &&
                          canonical_api_path("/health") == "/health",
                      "only a single doubled /v1 prefix may be removed");

    // Errors on a doubled path keep the envelope and request-id header of the endpoint it names.
    ninfer::serve::ServeOptions options;
    httplib::Request missing_messages;
    missing_messages.path = "/v1/v1/messages/missing";
    httplib::Response missing_response;
    missing_response.status = 404;
    const auto missing_result =
        ninfer::serve::handle_unrendered_http_error(options, missing_messages, missing_response);
    failures += check(missing_result == httplib::Server::HandlerResponse::Handled &&
                          !missing_response.body.empty() &&
                          Json::parse(missing_response.body).at("type") == "error" &&
                          missing_response.has_header("request-id") &&
                          !missing_response.has_header("x-request-id"),
                      "a doubled Anthropic path must keep the Anthropic error envelope");
    httplib::Request oversized_responses;
    oversized_responses.path = "/v1/v1/responses";
    httplib::Response oversized_response;
    oversized_response.status = 413;
    const auto oversized_result = ninfer::serve::handle_unrendered_http_error(
        options, oversized_responses, oversized_response);
    failures += check(oversized_result == httplib::Server::HandlerResponse::Handled &&
                          Json::parse(oversized_response.body).at("error").at("code") ==
                              "request_too_large" &&
                          oversized_response.has_header("x-request-id"),
                      "a doubled OpenAI path must keep the OpenAI error envelope");

    // POST /shutdown is an API route: the engine key applies to it when configured, on top of
    // its own --admin-token.
    httplib::Request shutdown_request;
    shutdown_request.method = "POST";
    shutdown_request.path   = "/shutdown";
    failures += check(ninfer::serve::requires_api_key("secret", false, shutdown_request) &&
                          ninfer::serve::requires_api_key("secret", true, shutdown_request),
                      "POST /shutdown must retain API-key checks with and without WebUI");
    failures += check(!ninfer::serve::requires_api_key("", false, shutdown_request),
                      "without a configured key nothing requires one");
    // Route patterns reach the handler under either prefix and keep the endpoint's own captures.
    httplib::Server server;
    server.Post(api_route_pattern("/messages"),
                [](const httplib::Request&, httplib::Response& res) {
                    res.set_content("messages", "text/plain");
                });
    server.Get(api_route_pattern(R"(/models/(.+))"),
               [](const httplib::Request& req, httplib::Response& res) {
                   const std::string id = req.matches.size() > 1 ? req.matches[1].str() : "";
                   res.set_content(id, "text/plain");
               });
    const int port = server.bind_to_any_port("127.0.0.1");
    failures += check(port > 0, "test server could not bind a loopback port");
    if (port > 0) {
        std::thread listener([&server] { server.listen_after_bind(); });
        server.wait_until_ready();
        httplib::Client client("127.0.0.1", port);
        const auto post_status = [&client](const char* path) {
            const httplib::Result result = client.Post(path, "{}", "application/json");
            return result ? result->status : -1;
        };
        failures += check(post_status("/v1/messages") == 200 &&
                              post_status("/v1/v1/messages") == 200,
                          "the messages route must answer under /v1 and /v1/v1");
        failures += check(post_status("/messages") == 404 &&
                              post_status("/v1/v1/v1/messages") == 404 &&
                              post_status("/v2/v1/messages") == 404,
                          "only the /v1 and single doubled /v1 prefixes may reach a route");
        const httplib::Result model = client.Get("/v1/v1/models/qwen3.8-27b");
        failures += check(model && model->status == 200 && model->body == "qwen3.8-27b",
                          "a doubled prefix must not shift the route's capture groups");
        server.stop();
        listener.join();
    }

    // Live HttpServer + memory-aware ModelRegistry integration test: verifies HTTP 503
    // (model_insufficient_memory and model_room_timeout), HTTP 500 on actual load failures on
    // /models/load and /v1/models/{id}/resume, OpenAI and Anthropic error envelopes, and
    // GET /models failure-flag semantics.
    {
        constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
        struct Spec {
            std::uint64_t vram = 0;
            std::uint64_t ram  = 0;
            bool fail_load     = false;
        };
        const std::map<std::string, Spec> specs{
            {"huge", {.vram = 12 * kGiB, .ram = 1 * kGiB}},
            {"broken", {.vram = 2 * kGiB, .ram = 1 * kGiB, .fail_load = true}},
            {"busy", {.vram = 5 * kGiB, .ram = 1 * kGiB}},
            {"waiter", {.vram = 5 * kGiB, .ram = 1 * kGiB}},
        };
        std::uint64_t free_vram = 9 * kGiB; // 8 GiB usable after 1 GiB reserve
        std::uint64_t free_ram  = 16 * kGiB;

        class StubService final : public ninfer::serve::ModelService {
        public:
            StubService(std::uint64_t vram, std::uint64_t ram, std::uint64_t& fv, std::uint64_t& fr)
                : vram_(vram), ram_(ram), fv_(fv), fr_(fr) {
                fv_ -= vram_;
                fr_ -= ram_;
            }
            ~StubService() override {
                fv_ += vram_;
                fr_ += ram_;
            }
            ninfer::serve::GenerationService& service() override {
                throw std::logic_error("stub service");
            }
            bool suspendable() const override { return false; }
            void suspend() override {}
            void resume() override {}
            bool failed() const override { return false; }
            ninfer::CurrentBackingSnapshot current_backing() const override {
                return {.devices = {{.device = 0, .budget_bytes = vram_}}, .ram_bytes = ram_};
            }
            ninfer::TransitionMemoryEstimate unload_transition() const override {
                ninfer::TransitionMemoryEstimate t;
                t.released_devices   = {{.device = 0, .budget_bytes = vram_}};
                t.released_ram_bytes = ram_;
                return t;
            }

        private:
            std::uint64_t vram_;
            std::uint64_t ram_;
            std::uint64_t& fv_;
            std::uint64_t& fr_;
        };

        auto make_def = [](const std::string& id) {
            ninfer::serve::ModelDefinition def;
            def.id                    = id;
            def.options.artifact_path = "/models/" + id + ".ninfer";
            return def;
        };
        ninfer::serve::RegistryPolicy policy;
        policy.models_max   = 0;
        policy.memory_aware = true;
        policy.room_timeout = std::chrono::seconds(1);
        policy.switch_after = std::chrono::seconds(0);

        ninfer::serve::ModelRegistry registry(
            {make_def("huge"), make_def("broken"), make_def("busy"), make_def("waiter")}, policy,
            [&](const ninfer::serve::ModelDefinition& def) -> std::unique_ptr<ninfer::serve::ModelService> {
                const Spec& s = specs.at(def.id);
                if (s.fail_load) { throw std::runtime_error("simulated disk read failure"); }
                return std::make_unique<StubService>(s.vram, s.ram, free_vram, free_ram);
            },
            true,
            {.probe = [&](const std::vector<int>&) {
                 ninfer::serve::SystemMemorySample sample;
                 sample.device_free_bytes[0] = free_vram;
                 sample.host_ram_free_bytes  = free_ram;
                 return sample;
             },
             .estimator = [&](const ninfer::serve::ModelDefinition& def,
                              std::optional<ninfer::EngineMemoryBudget>) {
                 const Spec& s = specs.at(def.id);
                 ninfer::LoadMemoryEstimate est;
                 est.architecture                   = "Qwen3_5ForCausalLM";
                 est.resolved_options.artifact_path = def.options.artifact_path;
                 est.resolved_options.device        = 0;
                 est.devices.push_back({.device               = 0,
                                        .steady_bytes         = s.vram,
                                        .peak_bytes           = s.vram,
                                        .unload_release_bytes = s.vram});
                 est.host.steady_ram_bytes = s.ram;
                 est.host.peak_ram_bytes   = s.ram;
                 est.load_transition =
                     ninfer::runtime::build_load_transition(est.devices, est.host);
                 return est;
             }});

        ninfer::serve::ServeOptions http_opts;
        http_opts.host       = "127.0.0.1";
        http_opts.models_dir = "/models";
        auto logger          = std::make_shared<spdlog::logger>("http_routes_test");
        std::unique_ptr<ninfer::serve::HttpServer> http_server;
        int bound_port = 0;
        for (int candidate = 39210; candidate < 39260; ++candidate) {
            http_opts.port = candidate;
            auto trial     = std::make_unique<ninfer::serve::HttpServer>(http_opts, logger);
            if (trial->bind()) {
                bound_port  = candidate;
                http_server = std::move(trial);
                break;
            }
        }
        failures += check(http_server != nullptr && bound_port > 0,
                          "HttpServer could not bind a test loopback port");
        if (http_server != nullptr) {
            http_server->attach(registry);
            std::thread serve_thread([&] { (void)http_server->listen(); });
            std::this_thread::sleep_for(std::chrono::milliseconds(50));

            httplib::Client client("127.0.0.1", bound_port);
            client.set_read_timeout(5, 0);

            // 1. Oversized model on POST /models/load -> 503 model_insufficient_memory.
            const auto load_huge =
                client.Post("/models/load", R"({"model":"huge"})", "application/json");
            failures += check(load_huge && load_huge->status == 503 &&
                                  Json::parse(load_huge->body).at("error").at("code") ==
                                      "model_insufficient_memory",
                              "POST /models/load for oversized model must return 503 "
                              "model_insufficient_memory");

            // 2. Oversized model on POST /v1/models/huge/resume -> 503 model_insufficient_memory.
            const auto resume_huge = client.Post("/v1/models/huge/resume", "{}", "application/json");
            failures += check(resume_huge && resume_huge->status == 503 &&
                                  Json::parse(resume_huge->body).at("error").at("code") ==
                                      "model_insufficient_memory",
                              "POST /v1/models/{id}/resume for oversized model must return 503 "
                              "model_insufficient_memory");

            // 3. Oversized model on OpenAI /v1/chat/completions -> 503 model_insufficient_memory.
            const auto chat_huge = client.Post(
                "/v1/chat/completions",
                R"({"model":"huge","messages":[{"role":"user","content":"hi"}]})",
                "application/json");
            failures += check(chat_huge && chat_huge->status == 503 &&
                                  Json::parse(chat_huge->body).at("error").at("code") ==
                                      "model_insufficient_memory",
                              "POST /v1/chat/completions for oversized model must return 503 "
                              "model_insufficient_memory");

            // 4. Oversized model on Anthropic /v1/messages -> 503 Anthropic error envelope.
            const auto msg_huge = client.Post(
                "/v1/messages",
                R"({"model":"huge","max_tokens":16,"messages":[{"role":"user","content":"hi"}]})",
                "application/json");
            failures += check(msg_huge && msg_huge->status == 503 &&
                                  Json::parse(msg_huge->body).at("type") == "error" &&
                                  Json::parse(msg_huge->body).at("error").at("type") == "api_error",
                              "POST /v1/messages for oversized model must return 503 in Anthropic "
                              "error envelope");

            // 5. Real load failure on POST /models/load -> 500 model_load_failed;
            //    POST /v1/models/{id}/resume -> 500 model_residency_error;
            //    POST /v1/chat/completions -> 503 model_load_failed.
            const auto load_broken =
                client.Post("/models/load", R"({"model":"broken"})", "application/json");
            failures += check(load_broken && load_broken->status == 500 &&
                                  Json::parse(load_broken->body).at("error").at("code") ==
                                      "model_load_failed",
                              "POST /models/load failure must preserve HTTP 500 model_load_failed");
            const auto resume_broken =
                client.Post("/v1/models/broken/resume", "{}", "application/json");
            failures += check(resume_broken && resume_broken->status == 500 &&
                                  Json::parse(resume_broken->body).at("error").at("code") ==
                                      "model_residency_error",
                              "POST /v1/models/{id}/resume failure must preserve HTTP 500 "
                              "model_residency_error");
            const auto chat_broken = client.Post(
                "/v1/chat/completions",
                R"({"model":"broken","messages":[{"role":"user","content":"hi"}]})",
                "application/json");
            failures += check(chat_broken && chat_broken->status == 503 &&
                                  Json::parse(chat_broken->body).at("error").at("code") ==
                                      "model_load_failed",
                              "POST /v1/chat/completions load failure must return 503 "
                              "model_load_failed");

            // 6. GET /models shows huge as not failed and broken as failed with error text.
            const auto models_res = client.Get("/models");
            bool huge_not_failed  = false;
            bool broken_failed    = false;
            if (models_res && models_res->status == 200) {
                const Json models_json = Json::parse(models_res->body);
                for (const auto& entry : models_json.at("data")) {
                    if (entry.at("id") == "huge") {
                        const auto& mem = entry.at("status").at("memory");
                        huge_not_failed =
                            !entry.at("status").contains("failed") &&
                            entry.at("status").at("value") == "unloaded" &&
                            mem.at("load_peak").at("devices").at("0") == (12 * kGiB) &&
                            mem.at("blocked").at("resource") == "vram" &&
                            mem.at("blocked").at("missing_bytes").get<std::uint64_t>() > 0;
                    }
                    if (entry.at("id") == "broken") {
                        broken_failed = entry.at("status").value("failed", false) &&
                                        !entry.at("status").value("error", std::string()).empty();
                    }
                }
            }
            failures += check(huge_not_failed && broken_failed,
                              "GET /models must distinguish admission refusal from load failure");

            // 7. Room timeout while busy model holds VRAM -> 503 model_room_timeout.
            {
                auto busy_lease = registry.acquire("busy");
                const auto load_timeout =
                    client.Post("/models/load", R"({"model":"waiter"})", "application/json");
                failures += check(load_timeout && load_timeout->status == 503 &&
                                      Json::parse(load_timeout->body).at("error").at("code") ==
                                          "model_room_timeout",
                                  "POST /models/load timeout must return 503 model_room_timeout");
                const auto chat_timeout = client.Post(
                    "/v1/chat/completions",
                    R"({"model":"waiter","messages":[{"role":"user","content":"hi"}]})",
                    "application/json");
                failures += check(chat_timeout && chat_timeout->status == 503 &&
                                      Json::parse(chat_timeout->body).at("error").at("code") ==
                                          "model_room_timeout",
                                  "POST /v1/chat/completions timeout must return 503 "
                                  "model_room_timeout");
            }
            registry.unload("busy");

            // 8. POST /models/plan returns read-only preview without mutating model state.
            {
                const auto plan_huge =
                    client.Post("/models/plan", R"({"model":"huge"})", "application/json");
                bool plan_huge_ok = false;
                if (plan_huge && plan_huge->status == 200) {
                    const Json pj = Json::parse(plan_huge->body);
                    plan_huge_ok  = pj.at("model") == "huge" && !pj.at("fits").get<bool>() &&
                                   pj.at("blocked").at("resource") == "vram";
                }
                failures += check(plan_huge_ok,
                                  "POST /models/plan reports blocked resource for oversized model");

                const auto plan_waiter =
                    client.Post("/models/plan", R"({"model":"waiter"})", "application/json");
                bool plan_waiter_ok = false;
                if (plan_waiter && plan_waiter->status == 200) {
                    const Json pj  = Json::parse(plan_waiter->body);
                    plan_waiter_ok = pj.at("model") == "waiter" && pj.at("fits").get<bool>() &&
                                     !pj.at("requires_eviction").get<bool>() &&
                                     registry.metrics().models_loaded == 0;
                }
                failures += check(plan_waiter_ok,
                                  "POST /models/plan fits without loading or mutating state");
            }

            http_server->stop();
            serve_thread.join();
        }
    }

    if (failures == 0) { std::cout << "http routes tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
