#include "runtime/engine/load_estimate.h"
#include "runtime/engine/memory_budget.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::runtime;

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

int failures = 0;

void expect(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

artifact::Directory make_directory(const std::string& architecture,
                                   std::uint64_t text_bytes,
                                   std::uint64_t expert_bytes = 0,
                                   std::uint64_t vision_bytes = 0,
                                   std::uint64_t mtp_bytes    = 0,
                                   std::uint64_t ngram_bytes  = 0) {
    artifact::Directory dir;
    artifact::Component text;
    text.config = artifact::Json{
        {"architectures", artifact::Json::array({architecture})},
        {"num_hidden_layers", 32},
        {"num_key_value_heads", 4},
        {"head_dim", 128},
        {"hidden_size", 2048},
    };
    dir.components.emplace("text", std::move(text));

    auto add_tensor = [&](std::string id, std::uint64_t bytes) {
        if (bytes == 0) { return; }
        dir.objects.push_back(artifact::TensorObject{.id = std::move(id), .bytes = bytes});
    };
    add_tensor("model.layers.0.self_attn.q_proj.weight", text_bytes);
    add_tensor("model.layers.0.mlp.experts.0.gate_proj.weight", expert_bytes);
    add_tensor("vision.blocks.0.attn.qkv.weight", vision_bytes);
    add_tensor("mtp.layers.0.self_attn.q_proj.weight", mtp_bytes);
    add_tensor("ngram.table.weight", ngram_bytes);
    return dir;
}

void test_windows_vram_and_headroom_rules() {
    // Windows / WSL local video memory cap.
    expect(effective_device_free_bytes(16 * kGiB, 10 * kGiB, 4 * kGiB) == 6 * kGiB,
           "local video memory remainder caps CUDA free bytes");
    expect(effective_device_free_bytes(4 * kGiB, 10 * kGiB, 4 * kGiB) == 4 * kGiB,
           "smaller CUDA free bytes wins over larger OS local budget");
    expect(effective_device_free_bytes(8 * kGiB, 4 * kGiB, 6 * kGiB) == 0,
           "negative OS local budget remainder clamps to zero");
    expect(effective_device_free_bytes(8 * kGiB, std::nullopt, std::nullopt) == 8 * kGiB,
           "unavailable OS local budget falls back to CUDA free bytes");

    // Global headroom applied once across participating models.
    expect(effective_headroom_bytes(std::nullopt, kDefaultRouterDeviceHeadroomBytes, 0) == kGiB,
           "unset router VRAM reserve uses 1 GiB Engine default");
    expect(effective_headroom_bytes(2 * kGiB, kDefaultRouterDeviceHeadroomBytes, 512 * kMiB) ==
               2 * kGiB,
           "explicit router reserve overrides smaller model headroom");
    expect(effective_headroom_bytes(2 * kGiB, kDefaultRouterDeviceHeadroomBytes, 3 * kGiB) ==
               3 * kGiB,
           "larger participating model headroom acts as floor applied once");

    // Unbacked commitment delta.
    expect(unbacked_commitment_bytes(10 * kGiB, 7 * kGiB) == 3 * kGiB,
           "unbacked commitment charges guaranteed peak minus current backing");
    expect(unbacked_commitment_bytes(10 * kGiB, 12 * kGiB) == 0,
           "backing above nominal peak clamps unbacked commitment to zero");
}

void test_multi_gpu_and_host_admission() {
    const std::vector<DeviceAdmissionBudget> devices{
        {.device = 0,
         .live_free_bytes = 12 * kGiB,
         .pending_unbacked_bytes = 1 * kGiB,
         .headroom_bytes = 1 * kGiB},
        {.device = 1,
         .live_free_bytes = 8 * kGiB,
         .pending_unbacked_bytes = 1 * kGiB,
         .headroom_bytes = 1 * kGiB},
    };
    const HostAdmissionBudget host{
        .live_free_ram_bytes = 20 * kGiB,
        .pending_unbacked    = {.ram_bytes = 2 * kGiB, .pinned_bytes = 1 * kGiB},
        .headroom_bytes      = 3 * kGiB,
        .pin_limit_bytes     = 10 * kGiB,
    };

    // Exact boundary fit on both GPUs and host.
    const std::vector<DeviceMemoryDemand> exact_devs{
        {.device = 0, .additional_peak_bytes = 10 * kGiB},
        {.device = 1, .additional_peak_bytes = 6 * kGiB},
    };
    auto result = assess_memory_admission(devices, host, exact_devs,
                                          {.ram_bytes = 15 * kGiB, .pinned_bytes = 9 * kGiB});
    expect(result.admitted(), "exact boundary fit across two GPUs, RAM and pin limit is admitted");

    // One byte over on GPU 1 reports GPU 1 VRAM shortage.
    auto over_gpu1 = exact_devs;
    over_gpu1[1].additional_peak_bytes += 1;
    result = assess_memory_admission(devices, host, over_gpu1,
                                     {.ram_bytes = 1 * kGiB, .pinned_bytes = 0});
    expect(result.failure == MemoryAdmissionFailure::Vram && result.device == 1 &&
               result.available_bytes == 6 * kGiB && result.required_bytes == 6 * kGiB + 1,
           "one byte over GPU 1 reports GPU 1 as the limiting device");

    // Missing probe for GPU 2 refuses with VramUnavailable.
    const std::vector<DeviceMemoryDemand> missing_gpu{
        {.device = 2, .additional_peak_bytes = 1 * kGiB},
    };
    result = assess_memory_admission(devices, host, missing_gpu, {});
    expect(result.failure == MemoryAdmissionFailure::VramUnavailable && result.device == 2,
           "a target GPU without a live probe refuses with VramUnavailable");

    // Pin limit exhausted while total RAM still has room.
    result = assess_memory_admission(devices, host, exact_devs,
                                     {.ram_bytes = 10 * kGiB, .pinned_bytes = 9 * kGiB + 1});
    expect(result.failure == MemoryAdmissionFailure::PinnedMemory &&
               result.available_bytes == 9 * kGiB && result.required_bytes == 9 * kGiB + 1,
           "exceeding pin limit while RAM fits reports PinnedMemory");

    // EngineMemoryBudget reflects headroom and pending commitments once.
    const EngineMemoryBudget engine_budget = build_engine_memory_budget(devices, host, true);
    expect(engine_budget.multi_model_sizing && engine_budget.host_ram_bytes == 15 * kGiB &&
               engine_budget.host_pinned_bytes == 9 * kGiB && engine_budget.devices.size() == 2 &&
               engine_budget.devices[0].budget_bytes == 10 * kGiB &&
               engine_budget.devices[1].budget_bytes == 6 * kGiB,
           "build_engine_memory_budget produces net usable ceilings once");
}

void test_artifact_estimation_and_budget_fit() {
    const auto dir = make_directory("Qwen3_5MoeForCausalLM",
                                    /*text_bytes=*/4 * kGiB,
                                    /*expert_bytes=*/8 * kGiB,
                                    /*vision_bytes=*/1 * kGiB,
                                    /*mtp_bytes=*/512 * kMiB,
                                    /*ngram_bytes=*/2 * kGiB);

    EngineOptions options;
    options.device                        = 0;
    options.max_context                   = 4096;
    options.max_concurrency               = 1;
    options.expert_residency              = ExpertResidency::Host;
    options.expert_cache_bytes            = 1 * kGiB;
    options.enable_vision                 = true;
    options.vision_residency              = VisionResidency::Overlay;
    options.speculative.backend           = SpeculativeBackend::Mtp;
    options.ngram_table.residency         = NgramResidency::Ram;
    options.context_cache.host_cache_auto = true;
    options.suspend.enabled               = true;
    options.suspend.snapshot_memory       = SuspendSnapshotMemory::Pinned;

    EngineMemoryBudget generous;
    generous.host_ram_bytes     = 32 * kGiB;
    generous.host_pinned_bytes  = 24 * kGiB;
    generous.devices            = {{.device = 0, .budget_bytes = 16 * kGiB}};
    generous.multi_model_sizing = true;

    const LoadMemoryEstimate ok = estimate_artifact_load(options, dir, generous);
    expect(ok.architecture == "Qwen3_5MoeForCausalLM" && ok.suspend_supported && ok.fits,
           "Qwen3.5 MoE with pinned suspend and host experts fits generous budget");
    expect(ok.devices.size() == 1 && ok.devices[0].weights_bytes == 4 * kGiB + 512 * kMiB,
           "device weights include text core plus active MTP drafter, excluding overlay vision");
    expect(ok.host.expert_bytes == 8 * kGiB && ok.host.ngram_table_bytes == 2 * kGiB &&
               ok.host.kv_cache_bytes == 0 && ok.host.suspend_reserved_bytes > 0 &&
               ok.host.suspend_additional_ram_bytes == 0,
           "host estimate accounts for pinned experts, RAM n-gram table, pinned suspend reserve and zero auto host cache minimum");
    expect(ok.resolved_options.memory_budget.has_value() &&
               ok.resolved_options.memory_budget->multi_model_sizing,
           "estimate attaches the supplied EngineMemoryBudget onto resolved_options");

    // Tight VRAM budget fails fit check while still returning the resolved plan and requirements.
    EngineMemoryBudget tight = generous;
    tight.devices            = {{.device = 0, .budget_bytes = 2 * kGiB}};
    const LoadMemoryEstimate refused = estimate_artifact_load(options, dir, tight);
    expect(!refused.fits && refused.refusal_reason.find("VRAM") != std::string::npos &&
               refused.refusal_reason.find("device 0") != std::string::npos &&
               !refused.devices.empty() && refused.devices[0].peak_bytes > 2 * kGiB,
           "oversized model returns fits == false with VRAM diagnostic and minimum requirements");

    // Non-Qwen3.5 families report suspend_supported == false and split across multiple GPUs.
    const auto hy4_dir = make_directory("HYV4FlashForCausalLM", 6 * kGiB, 10 * kGiB);
    EngineOptions hy4_opts;
    hy4_opts.devices          = {0, 1};
    hy4_opts.tensor_split     = {2.0, 1.0};
    hy4_opts.expert_residency = ExpertResidency::Disk;
    hy4_opts.suspend.enabled  = true;
    const LoadMemoryEstimate hy4 = estimate_artifact_load(hy4_opts, hy4_dir);
    expect(!hy4.suspend_supported && hy4.devices.size() == 2 &&
               hy4.devices[0].weights_bytes == 4 * kGiB &&
               hy4.devices[1].weights_bytes == 2 * kGiB && hy4.host.expert_bytes == 0,
           "Hy4-Flash splits weights by tensor_split, keeps disk experts off host RAM and disables suspend");
}

void test_live_transition_estimates() {
    MemorySummary mem;
    mem.device                     = 0;
    mem.weights.capacity_bytes     = 8 * kGiB;
    mem.sequence.capacity_bytes    = 2 * kGiB;
    mem.workspace.capacity_bytes   = 512 * kMiB;
    mem.host_cache_budget_bytes    = 1 * kGiB;

    // Case 1: pre-reserved pinned snapshot (host_reserved_bytes > 0).
    ResidencyStatus pinned_res;
    pinned_res.enabled                 = true;
    pinned_res.state                   = ModelResidency::Resident;
    pinned_res.releasable_device_bytes = 10 * kGiB;
    pinned_res.host_reserved_bytes     = 2 * kGiB;

    const auto pinned_sleep = build_sleep_transition(mem, pinned_res);
    expect(pinned_sleep.additional_peak_ram_bytes == 0 &&
               pinned_sleep.additional_peak_pinned_bytes == 0 &&
               pinned_sleep.released_devices[0].budget_bytes == 10 * kGiB &&
               pinned_sleep.source_ram_bytes == 3 * kGiB &&
               pinned_sleep.target_ram_bytes == 3 * kGiB,
           "pinned suspend requires zero additional host RAM and releases GPU bytes");

    pinned_res.state               = ModelResidency::Suspended;
    pinned_res.host_snapshot_bytes = 2 * kGiB;
    const auto pinned_wake = build_wake_transition(mem, pinned_res);
    expect(pinned_wake.additional_peak_ram_bytes == 0 && pinned_wake.released_ram_bytes == 0 &&
               pinned_wake.additional_peak_devices[0].budget_bytes == 10 * kGiB,
           "pinned wake does not charge the snapshot twice and keeps pinned reservation");

    // Case 2: pageable snapshot (host_reserved_bytes == 0).
    ResidencyStatus pageable_res;
    pageable_res.enabled                 = true;
    pageable_res.state                   = ModelResidency::Resident;
    pageable_res.releasable_device_bytes = 10 * kGiB;
    pageable_res.host_snapshot_bytes     = 2 * kGiB;

    const auto pageable_sleep = build_sleep_transition(mem, pageable_res);
    expect(pageable_sleep.additional_peak_ram_bytes == 2 * kGiB &&
               pageable_sleep.additional_peak_pinned_bytes == 0 &&
               pageable_sleep.source_ram_bytes == 1 * kGiB &&
               pageable_sleep.target_ram_bytes == 3 * kGiB,
           "pageable suspend charges newly allocated pageable host RAM");

    pageable_res.state = ModelResidency::Suspended;
    const auto pageable_wake = build_wake_transition(mem, pageable_res);
    expect(pageable_wake.source_ram_bytes == 3 * kGiB &&
               pageable_wake.additional_peak_ram_bytes == 0 &&
               pageable_wake.released_ram_bytes == 2 * kGiB &&
               pageable_wake.target_ram_bytes == 1 * kGiB,
           "pageable wake does not double-charge snapshot and credits release on completion");

    const auto sleeping_unload = build_unload_transition(mem, pageable_res);
    expect(sleeping_unload.source_devices[0].budget_bytes == 512 * kMiB &&
               sleeping_unload.released_devices[0].budget_bytes == 512 * kMiB &&
               sleeping_unload.released_ram_bytes == 3 * kGiB &&
               sleeping_unload.released_pinned_bytes == 1 * kGiB,
           "unloading a sleeper credits only retained GPU bytes plus all Engine host memory");
}

} // namespace

void test_qwen4_fallback_sequence() {
    const auto q4_dir = make_directory("Qwen4ExpForCausalLM",
                                       /*text_bytes=*/4 * kGiB,
                                       /*expert_bytes=*/6 * kGiB);
    EngineOptions opts;
    opts.device                = 0;
    opts.max_context           = 65536;
    opts.max_concurrency       = 4;
    opts.expert_residency      = ExpertResidency::Host;
    opts.context_cache.enabled = true;
    opts.context_cache.host_cache_auto = true;

    // 1. Generous GPU budget keeps snapshots on device without sharing.
    EngineMemoryBudget generous;
    generous.host_ram_bytes     = 32 * kGiB;
    generous.host_pinned_bytes  = 24 * kGiB;
    generous.devices            = {{.device = 0, .budget_bytes = 24 * kGiB}};
    generous.multi_model_sizing = true;
    const LoadMemoryEstimate direct = estimate_artifact_load(opts, q4_dir, generous);
    expect(direct.fits && !direct.host_snapshots && !direct.shared_streamed_kv &&
               !direct.shared_sparse_kv,
           "Qwen4 keeps snapshots and KV unshared when GPU budget is generous");

    // 2. Tighter GPU budget moves snapshots to pinned host RAM first.
    EngineMemoryBudget snap_tight = generous;
    snap_tight.devices = {{.device = 0, .budget_bytes = direct.devices[0].peak_bytes - 1}};
    const LoadMemoryEstimate host_snap = estimate_artifact_load(opts, q4_dir, snap_tight);
    expect(host_snap.host_snapshots && host_snap.fits &&
               host_snap.host.pinned_buffer_bytes > direct.host.pinned_buffer_bytes,
           "Qwen4 moves snapshots to pinned host RAM before evicting");

    // 3. Even tighter GPU budget shares streamed and sparse KV pools on a single GPU.
    EngineMemoryBudget pool_tight = generous;
    pool_tight.devices = {{.device = 0, .budget_bytes = host_snap.devices[0].peak_bytes - 512 * kMiB}};
    const LoadMemoryEstimate shared = estimate_artifact_load(opts, q4_dir, pool_tight);
    expect(shared.host_snapshots && shared.shared_streamed_kv &&
               shared.devices[0].kv_cache_bytes < host_snap.devices[0].kv_cache_bytes,
           "Qwen4 shares streamed and sparse KV pools when GPU budget remains short");

    // 4. Tensor parallelism disables KV pool sharing.
    EngineOptions tp_opts = opts;
    tp_opts.devices         = {0, 1};
    tp_opts.tensor_parallel = true;
    EngineMemoryBudget tp_tight = generous;
    tp_tight.devices            = {{.device = 0, .budget_bytes = 3 * kGiB},
                                   {.device = 1, .budget_bytes = 3 * kGiB}};
    const LoadMemoryEstimate tp_est = estimate_artifact_load(tp_opts, q4_dir, tp_tight);
    expect(!tp_est.shared_streamed_kv && !tp_est.shared_sparse_kv,
           "Qwen4 keeps unshared KV pools under tensor parallelism");
}

void test_exact_limit_and_one_byte_below() {
    // Headroom applies once: max(global, model) = 2 GiB VRAM, 3 GiB RAM.
    const std::uint64_t hr_vram = effective_headroom_bytes(
        std::optional<std::uint64_t>{1 * kGiB}, kDefaultRouterDeviceHeadroomBytes, 2 * kGiB);
    const std::uint64_t hr_ram = effective_headroom_bytes(
        std::nullopt, kDefaultRouterHostHeadroomBytes, 1 * kGiB);
    expect(hr_vram == 2 * kGiB && hr_ram == 3 * kGiB,
           "headroom applies once using max(global, model)");

    const std::vector<DeviceMemoryDemand> dev_demand{{.device = 0, .additional_peak_bytes = 6 * kGiB}};
    const HostMemoryFootprint host_demand{.ram_bytes = 4 * kGiB, .pinned_bytes = 2 * kGiB};

    // Exact boundary: 8 GiB free VRAM (6 + 2), 7 GiB free RAM (4 + 3), 2 GiB pin limit.
    const std::vector<DeviceAdmissionBudget> exact_dev{
        {.device = 0, .live_free_bytes = 8 * kGiB, .pending_unbacked_bytes = 0, .headroom_bytes = hr_vram}};
    const HostAdmissionBudget exact_host{
        .live_free_ram_bytes = 7 * kGiB,
        .headroom_bytes      = hr_ram,
        .pin_limit_bytes     = 2 * kGiB,
        .allow_unknown_ram   = false};
    expect(assess_memory_admission(exact_dev, exact_host, dev_demand, host_demand).admitted(),
           "exact VRAM, RAM, and pinned boundary must be admitted");

    // One byte below VRAM limit.
    auto vram_short = exact_dev;
    *vram_short[0].live_free_bytes -= 1;
    expect(assess_memory_admission(vram_short, exact_host, dev_demand, host_demand).failure ==
               MemoryAdmissionFailure::Vram,
           "one byte below VRAM limit must fail with Vram");

    // One byte below RAM limit.
    auto ram_short = exact_host;
    *ram_short.live_free_ram_bytes -= 1;
    expect(assess_memory_admission(exact_dev, ram_short, dev_demand, host_demand).failure ==
               MemoryAdmissionFailure::Ram,
           "one byte below RAM limit must fail with Ram");

    // One byte below pinned limit.
    auto pin_short = exact_host;
    *pin_short.pin_limit_bytes -= 1;
    expect(assess_memory_admission(exact_dev, pin_short, dev_demand, host_demand).failure ==
               MemoryAdmissionFailure::PinnedMemory,
           "one byte below pinned limit must fail with PinnedMemory");

    // Explicit vs automatic pool fit boundary on an artifact estimate.
    const auto dir = make_directory("Qwen3_5ForCausalLM", 4 * kGiB, 0);
    EngineOptions auto_opts;
    auto_opts.device      = 0;
    auto_opts.kv_capacity = KvCapacityPolicy::automatic(1 * kGiB);
    const LoadMemoryEstimate auto_est = estimate_artifact_load(auto_opts, dir);
    EngineMemoryBudget exact_budget;
    exact_budget.host_ram_bytes     = auto_est.host.peak_ram_bytes;
    exact_budget.devices            = {{.device = 0, .budget_bytes = auto_est.devices[0].peak_bytes}};
    exact_budget.multi_model_sizing = true;
    expect(estimate_artifact_load(auto_opts, dir, exact_budget).fits,
           "automatic pool fits at exact peak byte budget");
    exact_budget.devices[0].budget_bytes -= 1;
    expect(!estimate_artifact_load(auto_opts, dir, exact_budget).fits,
           "automatic pool refuses one byte below peak budget");
}

void test_v3_bindings_routed_expert_and_component_classification() {
    // Real v3 artifacts map slash-separated parameter names in Directory::bindings onto opaque
    // TensorObject entries. Verify both Qwen4Exp (/moe/experts/*) and Gemma 4 (/moe/gate_up,
    // /moe/down) place routed experts off GPU under Host/Disk residency and exclude inactive
    // mtp/ and vision/ components.
    auto make_bound_dir = [](std::string_view arch, std::string_view expert_binding_name) {
        artifact::Directory dir;
        artifact::Component text;
        text.config = artifact::Json{{"architectures", artifact::Json::array({std::string(arch)})},
                                     {"num_hidden_layers", 24},
                                     {"num_key_value_heads", 4},
                                     {"head_dim", 128},
                                     {"hidden_size", 2048}};
        dir.components.emplace("text", std::move(text));

        auto add_bound = [&](std::string obj_id, std::string binding_name, std::uint64_t bytes) {
            const std::size_t idx = dir.objects.size();
            artifact::TensorObject t;
            t.id    = std::move(obj_id);
            t.bytes = bytes;
            dir.objects.push_back(t);
            artifact::Binding b;
            b.whole_object = true;
            b.parts.push_back(artifact::Part{.object = artifact::ObjectHandle{idx}, .begin = 0, .end = bytes});
            dir.bindings.emplace(std::move(binding_name), std::move(b));
        };

        add_bound("obj_0", "text/layers/0/attn/q_proj", 3 * kGiB);
        add_bound("obj_1", std::string(expert_binding_name), 12 * kGiB);
        add_bound("obj_2", "mtp/layers/0/moe/experts/0/gate", 1 * kGiB);
        add_bound("obj_3", "vision/patch_embedding", 1 * kGiB);
        return dir;
    };

    for (const auto& [arch, expert_name] : std::vector<std::pair<std::string_view, std::string_view>>{
             {"Qwen4ExpForCausalLM", "text/layers/0/moe/experts/0/gate"},
             {"Gemma4ForCausalLM", "text/layers/0/moe/gate_up"},
             {"DeepseekV41ForCausalLM", "text/layers/0/moe/gate_up"},
             {"Inkling2ForCausalLM", "text/layers/0/moe/gate_up"}}) {
        const auto dir = make_bound_dir(arch, expert_name);
        EngineOptions opts;
        opts.device              = 0;
        opts.expert_residency    = ExpertResidency::Host;
        opts.expert_cache_bytes  = 1 * kGiB;
        opts.speculative.backend = SpeculativeBackend::None;
        opts.enable_vision       = false;
        const LoadMemoryEstimate host_est = estimate_artifact_load(opts, dir);
        expect(host_est.devices[0].weights_bytes == 3 * kGiB,
               "v3 slash bindings keep only active text core weights on GPU under host experts");
        expect(host_est.host.expert_bytes == 12 * kGiB,
               "v3 slash bindings move routed experts to pinned host RAM");
        if (arch == "Gemma4ForCausalLM") {
            expect(host_est.devices[0].workspace_bytes == 1 * kGiB &&
                       host_est.devices[0].expert_cache_bytes == 2 * kGiB,
                   "Gemma 4 accounts for its 1 GiB workspace and two double-buffered layer banks");
        } else if (arch == "DeepseekV41ForCausalLM") {
            expect(host_est.devices[0].workspace_bytes == 1536 * kMiB &&
                       host_est.devices[0].expert_cache_bytes == 2 * kGiB,
                   "DeepSeek-V4.1 accounts for its 1536 MiB workspace and two layer banks");
        } else if (arch == "Inkling2ForCausalLM") {
            expect(host_est.devices[0].workspace_bytes == 2 * kGiB &&
                       host_est.devices[0].expert_cache_bytes == 2 * kGiB,
                   "Inkling 2 off-GPU residency accounts for its 2 GiB workspace and two layer banks");
            EngineOptions dev_opts    = opts;
            dev_opts.expert_residency = ExpertResidency::Device;
            const LoadMemoryEstimate dev_est = estimate_artifact_load(dev_opts, dir);
            expect(dev_est.devices[0].workspace_bytes == 1280 * kMiB,
                   "Inkling 2 device residency accounts for its 1280 MiB workspace");
        }

        opts.expert_residency = ExpertResidency::Disk;
        const LoadMemoryEstimate disk_est = estimate_artifact_load(opts, dir);
        expect(disk_est.devices[0].weights_bytes == 3 * kGiB && disk_est.host.expert_bytes == 0,
               "v3 slash bindings keep disk experts out of both GPU VRAM and pinned host RAM");
    }

    // Elastic host experts (unset --expert-host-mib) and unset ContextImageStore host prefix
    // caches shrink under tight host RAM / WDDM pin limits without refusing startup, while
    // explicit caps stay non-elastic.
    {
        const auto q4 = make_bound_dir("Qwen4ExpForCausalLM", "text/layers/0/moe/experts/0/gate");
        EngineOptions opts;
        opts.device                = 0;
        opts.expert_residency      = ExpertResidency::Host;
        opts.context_cache.enabled = true;
        opts.context_cache.mode    = ContextCacheMode::Hybrid;
        EngineMemoryBudget tight_host;
        tight_host.devices            = {{.device = 0, .budget_bytes = 10 * kGiB}};
        tight_host.host_ram_bytes     = 7 * kGiB;
        tight_host.host_pinned_bytes  = 6 * kGiB;
        tight_host.multi_model_sizing = true;

        const LoadMemoryEstimate elastic = estimate_artifact_load(opts, q4, tight_host);
        expect(elastic.host.elastic_ram_bytes ==
                       elastic.host.expert_bytes + elastic.host.kv_cache_bytes &&
                   elastic.host.elastic_pinned_bytes == elastic.host.elastic_ram_bytes &&
                   elastic.fits,
               "unset host-expert cap and default ContextImageStore cache are elastic and fit tight RAM");
        expect(elastic.devices[0].expert_cache_bytes == 512 * kMiB,
               "Qwen4Exp off-GPU bank reserves at least one layer of routed experts (12 GiB / 24 layers)");

        EngineOptions strict_opts                         = opts;
        strict_opts.hybrid_experts.host_bytes             = 10 * kGiB;
        strict_opts.context_cache.host_cache_budget_bytes = 2 * kGiB;
        const LoadMemoryEstimate strict = estimate_artifact_load(strict_opts, q4, tight_host);
        expect(strict.host.elastic_ram_bytes == 0 && !strict.fits,
               "explicit --expert-host-mib and --host-cache-mib stay non-elastic and refuse tight RAM");
    }

    // Astra #5: --suspend-weights host --suspend-snapshot pageable counts weights + state before
    // first suspend and reports pageable snapshot RAM (not pinned) after suspend.
    {
        MemorySummary mem;
        mem.device                  = 0;
        mem.weights.capacity_bytes  = 10 * kGiB;
        mem.sequence.capacity_bytes = 2 * kGiB;
        ResidencyStatus before_sleep;
        before_sleep.enabled                 = true;
        before_sleep.state                   = ModelResidency::Resident;
        before_sleep.releasable_device_bytes = 12 * kGiB;
        ModelSuspendOptions pageable_host_weights;
        pageable_host_weights.enabled         = true;
        pageable_host_weights.snapshot_memory = SuspendSnapshotMemory::Pageable;
        pageable_host_weights.weights         = SuspendWeightSource::Host;

        const TransitionMemoryEstimate sleep_t =
            build_sleep_transition(mem, before_sleep, 0, 0, pageable_host_weights);
        expect(sleep_t.additional_peak_ram_bytes == 12 * kGiB &&
                   sleep_t.additional_peak_pinned_bytes == 0,
               "pageable host-weights suspend estimates state plus weights as pageable RAM");

        ResidencyStatus after_sleep     = before_sleep;
        after_sleep.state               = ModelResidency::Suspended;
        after_sleep.host_snapshot_bytes = 11 * kGiB;
        after_sleep.host_reserved_bytes = 12 * kGiB; // DeviceSnapshot reports pageable capacity here
        const TransitionMemoryEstimate unload_t =
            build_unload_transition(mem, after_sleep, 0, 0, pageable_host_weights);
        const TransitionMemoryEstimate wake_t =
            build_wake_transition(mem, after_sleep, 0, 0, pageable_host_weights);
        expect(unload_t.source_pinned_bytes == 0 && unload_t.source_ram_bytes == 12 * kGiB &&
                   unload_t.released_pinned_bytes == 0,
               "suspended pageable snapshot is not misclassified as pinned memory");
        expect(wake_t.released_ram_bytes == 12 * kGiB && wake_t.released_pinned_bytes == 0,
               "wake of pageable snapshot releases pageable RAM");
    }

    // Non-Qwen3.5 families default to Legacy mode with 8 GiB host_kv_capacity_bytes, which
    // ContextImageStore::pin_reserve shrinks dynamically; it must be marked elastic so a 6 GiB
    // host RAM budget still admits the model.
    {
        artifact::Directory dir;
        dir.components["text"].config = {
            {"architectures", nlohmann::json::array({"Qwen4ExpForCausalLM"})},
            {"num_hidden_layers", 4},
            {"hidden_size", 2048},
            {"num_key_value_heads", 2},
            {"head_dim", 128},
        };
        EngineOptions opts;
        opts.device                  = 0;
        opts.max_context             = 4096;
        opts.max_concurrency         = 1;
        opts.context_cache.enabled   = true;
        opts.context_cache.mode      = ContextCacheMode::Legacy;
        opts.expert_residency        = ExpertResidency::Host;

        EngineMemoryBudget budget;
        budget.devices        = {{.device = 0, .budget_bytes = 16 * kGiB}};
        budget.host_ram_bytes = 6 * kGiB;

        const LoadMemoryEstimate est = estimate_artifact_load(opts, dir, budget);
        expect(est.host.elastic_ram_bytes >= kDefaultHostKvCapacityBytes &&
                   est.host.elastic_pinned_bytes >= kDefaultHostKvCapacityBytes && est.fits,
               "non-Qwen3.5 Legacy default host KV cache is elastic and fits in 6 GiB RAM");
    }

    // suspend_supported requires a Qwen3.5-core architecture, suspend.enabled, no WDDM evictable
    // budget, and VMM support on all target devices.
    {
        const artifact::Directory qwen = make_directory("Qwen3_5MoeForCausalLM", 2 * kGiB);
        EngineOptions opts;
        opts.device          = 0;
        opts.suspend.enabled = true;

        expect(estimate_artifact_load(opts, qwen).suspend_supported,
               "Qwen3.5 suspend_supported is true when enabled with VMM and no WDDM budget");
        expect(!estimate_artifact_load(opts, qwen, std::nullopt, /*devices_support_vmm=*/false)
                    .suspend_supported,
               "suspend_supported is false when devices lack CUDA VMM");

        EngineOptions wddm_opts        = opts;
        wddm_opts.wddm_evictable_budget = true;
        expect(!estimate_artifact_load(wddm_opts, qwen).suspend_supported,
               "suspend_supported is false with --wddm-evictable-budget");
    }

    // G2: host_cache_auto + disk_kv_path reports non-zero elastic host KV cache capped at
    // min(host_cache_max_bytes, 8 GiB), and an existing --prefix-cache-file reserves a
    // non-elastic floor for restored prefix images.
    {
        artifact::Directory q4_dir;
        q4_dir.components["text"].config = {
            {"architectures", nlohmann::json::array({"Qwen4ExpForCausalLM"})},
            {"num_hidden_layers", 4},
            {"hidden_size", 2048},
            {"num_key_value_heads", 2},
            {"head_dim", 128},
        };
        EngineOptions opts;
        opts.device                        = 0;
        opts.max_context                   = 4096;
        opts.max_concurrency               = 1;
        opts.context_cache.enabled         = true;
        opts.context_cache.mode            = ContextCacheMode::Legacy;
        opts.context_cache.host_cache_auto = true;
        opts.context_cache.disk_kv_path    = "/tmp/models-cache-test";

        const LoadMemoryEstimate uncapped = estimate_artifact_load(opts, q4_dir);
        expect(uncapped.host.kv_cache_bytes == kDefaultHostKvCapacityBytes &&
                   uncapped.host.elastic_ram_bytes >= kDefaultHostKvCapacityBytes &&
                   uncapped.host.elastic_pinned_bytes >= kDefaultHostKvCapacityBytes,
               "disk-backed host_cache_auto reports 8 GiB elastic host KV cache");

        opts.context_cache.host_cache_max_bytes = 2 * kGiB;
        const LoadMemoryEstimate capped         = estimate_artifact_load(opts, q4_dir);
        expect(capped.host.kv_cache_bytes == 2 * kGiB &&
                   capped.host.elastic_ram_bytes >= 2 * kGiB,
               "disk-backed host_cache_auto respects host_cache_max_bytes");

        const std::filesystem::path cache_file =
            std::filesystem::temp_directory_path() / "ninfer-g2-budget-prefix.cache";
        {
            std::ofstream out(cache_file, std::ios::binary | std::ios::trunc);
            const std::vector<char> payload(512 * kMiB, 0);
            out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        }
        EngineOptions file_opts                        = opts;
        file_opts.context_cache.disk_kv_path.clear();
        file_opts.context_cache.hybrid.persistent_file = cache_file;
        const LoadMemoryEstimate with_file             = estimate_artifact_load(file_opts, q4_dir);
        std::filesystem::remove(cache_file);
        expect(with_file.host.kv_cache_bytes == 2 * kGiB &&
                   with_file.host.elastic_ram_bytes == (2 * kGiB - 512 * kMiB) &&
                   with_file.host.elastic_pinned_bytes == (2 * kGiB - 512 * kMiB),
               "existing --prefix-cache-file reserves non-elastic host RAM for restored images");
    }
}

int main() {
    test_windows_vram_and_headroom_rules();
    test_multi_gpu_and_host_admission();
    test_artifact_estimation_and_budget_fit();
    test_qwen4_fallback_sequence();
    test_live_transition_estimates();
    test_exact_limit_and_one_byte_below();
    test_v3_bindings_routed_expert_and_component_classification();
    if (failures == 0) { std::cout << "memory budget and load estimate tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
