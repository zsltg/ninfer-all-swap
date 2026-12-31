#include "artifact/framing.h"
#include "models/mistral5/stage_plan.h"
#include "models/qwen3_5/program/prefix/hybrid_host_slab.h"
#include "runtime/contract/draft_round.h"
#include "runtime/engine/load_estimate.h"
#include "runtime/engine/memory_budget.h"

#include <array>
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

    // 5. Review #19: --kv-resident all (0) disables streamed KV sharing; auto and positive
    // resident counts share only excess multi-sequence KV and always retain >= 1 full sequence.
    const std::uint64_t one_seq_kv = 1024 * kMiB; // 8 sparse layers * 2 * 4 heads * 128 * 2 * 65536
    {
        EngineOptions all_opts         = opts;
        all_opts.expert_residency      = ExpertResidency::Device;
        all_opts.kv_cache              = KvCacheStorage::Float16;
        all_opts.kv_capacity           = KvCapacityPolicy::explicit_capacity(65536);
        all_opts.kv_resident_positions = 0U; // --kv-resident all

        const LoadMemoryEstimate all_snap =
            estimate_artifact_load(all_opts, q4_dir, generous);
        EngineMemoryBudget below_one_seq = generous;
        below_one_seq.devices = {{.device       = 0,
                                  .budget_bytes = all_snap.devices[0].peak_bytes -
                                                  (3 * one_seq_kv) - 512 * kMiB}};
        const LoadMemoryEstimate all_tight =
            estimate_artifact_load(all_opts, q4_dir, below_one_seq);
        const std::uint64_t shared_one_seq_kv = one_seq_kv + 1 * kMiB; // 1,024 pages + 1 spare page
        expect(!all_tight.shared_streamed_kv && all_tight.shared_sparse_kv &&
                   all_tight.devices[0].kv_cache_bytes == shared_one_seq_kv && !all_tight.fits,
               "Qwen4 --kv-resident all never enables shared_streamed_kv or drops below 1 seq KV");

        EngineOptions pos_opts         = all_opts;
        pos_opts.kv_resident_positions = 49152U; // 768 MiB device pool, 4,096 MiB pinned host KV
        const LoadMemoryEstimate pos_direct = estimate_artifact_load(pos_opts, q4_dir, generous);
        expect(pos_direct.host.pinned_buffer_bytes >= 4 * one_seq_kv &&
                   pos_direct.devices[0].kv_cache_bytes == 4 * (768 * kMiB),
               "Qwen4 explicit --kv-resident 49152 charges full pinned host KV planes up front");

        EngineMemoryBudget pos_tight = generous;
        pos_tight.devices = {{.device = 0, .budget_bytes = pos_direct.devices[0].peak_bytes - 512 * kMiB}};
        const LoadMemoryEstimate pos_est = estimate_artifact_load(pos_opts, q4_dir, pos_tight);
        expect(pos_est.shared_streamed_kv && pos_est.devices[0].kv_cache_bytes == 768 * kMiB &&
                   pos_est.host.pinned_buffer_bytes >= 4 * one_seq_kv,
               "Qwen4 positive --kv-resident shares 768 MiB device pool while funding 4 GiB host KV");

        // Review #20: tight 512 MiB pinned limit rejects explicit streaming and blocks auto
        // switch to streaming (falling through to shared_sparse_kv instead).
        EngineMemoryBudget pin_tight = pos_tight;
        pin_tight.host_pinned_bytes  = 512 * kMiB;
        const LoadMemoryEstimate pos_pin_fail = estimate_artifact_load(pos_opts, q4_dir, pin_tight);
        expect(!pos_pin_fail.fits, "Qwen4 explicit streaming refuses 512 MiB pinned limit");

        EngineOptions auto_opts         = all_opts;
        auto_opts.kv_resident_positions = std::nullopt; // --kv-resident auto
        auto_opts.context_cache.enabled = false;
        const LoadMemoryEstimate auto_direct = estimate_artifact_load(auto_opts, q4_dir, generous);
        EngineMemoryBudget auto_pin_tight    = generous;
        auto_pin_tight.host_pinned_bytes     = 512 * kMiB;
        auto_pin_tight.devices = {{.device       = 0,
                                   .budget_bytes = auto_direct.devices[0].peak_bytes - 512 * kMiB}};
        const LoadMemoryEstimate auto_no_stream =
            estimate_artifact_load(auto_opts, q4_dir, auto_pin_tight);
        expect(!auto_no_stream.shared_streamed_kv && auto_no_stream.shared_sparse_kv &&
                   auto_no_stream.devices[0].kv_cache_bytes == shared_one_seq_kv,
               "Qwen4 auto streaming does not engage under 512 MiB pinned limit; uses shared_sparse_kv");

        // Review #21: --kv-resident 65535 rounds to 65,536 (>= max_context), disabling streaming
        // so tight VRAM selects shared_sparse_kv rather than claiming 48 KiB of streamed savings.
        EngineOptions near_max_opts         = auto_opts;
        near_max_opts.kv_resident_positions = 65535U;
        const LoadMemoryEstimate near_direct =
            estimate_artifact_load(near_max_opts, q4_dir, generous);
        EngineMemoryBudget near_tight = generous;
        near_tight.devices = {{.device       = 0,
                               .budget_bytes = near_direct.devices[0].peak_bytes - 48 * 1024}};
        const LoadMemoryEstimate near_est =
            estimate_artifact_load(near_max_opts, q4_dir, near_tight);
        expect(!near_est.shared_streamed_kv &&
                   (near_est.host_snapshots || near_est.shared_sparse_kv),
               "Qwen4 --kv-resident 65535 disables streaming after 4-token block rounding");

        // Review #22 & #25: explicit --kv-page-budget with upfront streaming caps the pinned host
        // store (accounting for the +1 spare physical page) while keeping separate streamed device
        // pools. At 1,024 logical pages of 1 MiB, 1,024 MiB throws while 1,025 MiB succeeds.
        EngineOptions paged_stream_opts         = pos_opts;
        paged_stream_opts.kv_page_budget_mib    = 2048;
        paged_stream_opts.context_cache.enabled = false;
        const LoadMemoryEstimate paged_stream_ok =
            estimate_artifact_load(paged_stream_opts, q4_dir, generous);
        expect(paged_stream_ok.fits &&
                   paged_stream_ok.host.pinned_buffer_bytes == 2047 * kMiB &&
                   paged_stream_ok.devices[0].kv_cache_bytes == 4 * (768 * kMiB),
               "Qwen4 --kv-resident 49152 --kv-page-budget 2048 charges 2,047 MiB pinned and 3 GiB device pools");
        EngineMemoryBudget paged_pin_tight = generous;
        paged_pin_tight.host_pinned_bytes  = 512 * kMiB;
        const LoadMemoryEstimate paged_stream_fail =
            estimate_artifact_load(paged_stream_opts, q4_dir, paged_pin_tight);
        expect(!paged_stream_fail.fits,
               "Qwen4 --kv-resident 49152 --kv-page-budget 2048 refuses 512 MiB pinned limit");

        // Review #25: 1,024 MiB fails (spare page makes one sequence 1,025 MiB); 1,025 MiB fits,
        // both with streaming enabled and disabled.
        for (const bool stream_on : {true, false}) {
            EngineOptions min_budget_opts         = all_opts;
            min_budget_opts.context_cache.enabled = false;
            min_budget_opts.kv_resident_positions = stream_on ? 49152U : 0U;
            min_budget_opts.kv_page_budget_mib    = 1024;
            bool threw_1024                       = false;
            try {
                (void)estimate_artifact_load(min_budget_opts, q4_dir, generous);
            } catch (const std::invalid_argument&) { threw_1024 = true; }
            expect(threw_1024, "Qwen4 --kv-page-budget 1024 fails because shared store needs spare page");

            min_budget_opts.kv_page_budget_mib = 1025;
            const LoadMemoryEstimate ok_1025 =
                estimate_artifact_load(min_budget_opts, q4_dir, generous);
            expect(ok_1025.fits, "Qwen4 --kv-page-budget 1025 fits with spare page included");
            if (stream_on) {
                expect(ok_1025.host.pinned_buffer_bytes == 1025 * kMiB &&
                           ok_1025.devices[0].kv_cache_bytes == 4 * (768 * kMiB),
                       "Qwen4 streamed --kv-page-budget 1025 charges 1,025 MiB pinned and device pools");
            } else {
                expect(ok_1025.devices[0].kv_cache_bytes == 1025 * kMiB &&
                           ok_1025.host.pinned_buffer_bytes == 0,
                       "Qwen4 unstreamed --kv-page-budget 1025 charges 1,025 MiB device KV");
            }
        }

        // Review #23, #24, #26: effective query width, MTP KV storage, and two-step slot decision.
        const auto dense_q4_dir =
            make_directory("Qwen4ForCausalLM", /*text_bytes=*/4 * kGiB, /*expert_bytes=*/0);
        EngineOptions dense_opts;
        dense_opts.device                = 0;
        dense_opts.max_concurrency       = 1;
        dense_opts.max_context           = 16384;
        dense_opts.kv_cache              = KvCacheStorage::Float16;
        dense_opts.kv_resident_positions = 4096U;
        const std::uint64_t dense_16k_kv = 256 * kMiB;
        const LoadMemoryEstimate dense_16k =
            estimate_artifact_load(dense_opts, dense_q4_dir, generous);
        expect(dense_16k.devices[0].kv_cache_bytes == dense_16k_kv &&
                   dense_16k.host.pinned_buffer_bytes == 0,
               "dense Qwen4 at 16,384 context disables streaming because width 8 needs 16,416 positions");

        EngineOptions dense_20k_opts     = dense_opts;
        dense_20k_opts.max_context       = 20480;
        const std::uint64_t min_pool_8   = 4104ULL * 4ULL * (16ULL * 1024ULL); // 16,416 * 16 KiB
        const std::uint64_t dense_20k_kv = 20480ULL * (16ULL * 1024ULL);
        const LoadMemoryEstimate dense_20k =
            estimate_artifact_load(dense_20k_opts, dense_q4_dir, generous);
        expect(dense_20k.devices[0].kv_cache_bytes == min_pool_8 &&
                   dense_20k.host.pinned_buffer_bytes == dense_20k_kv,
               "dense Qwen4 at 20,480 context enables streaming with 4,104-slot minimum pool");

        // Review #24: MTP adds a 9th sparse-attention KV state (2 KiB/tok -> +32 MiB at 16k,
        // +40 MiB at 20k, +32.0625 MiB in the 4,104-slot device pool).
        const std::uint64_t mtp_16k_kv    = 16384ULL * (18ULL * 1024ULL);
        const std::uint64_t mtp_20k_kv    = 20480ULL * (18ULL * 1024ULL); // 360 MiB
        const std::uint64_t mtp_min_pool8 = 4104ULL * 4ULL * (18ULL * 1024ULL);
        EngineOptions mtp7_opts;
        mtp7_opts.device                   = 0;
        mtp7_opts.max_concurrency          = 1;
        mtp7_opts.max_context              = 16384;
        mtp7_opts.expert_residency         = ExpertResidency::Host;
        mtp7_opts.kv_cache                 = KvCacheStorage::Float16;
        mtp7_opts.kv_resident_positions    = 4096U;
        mtp7_opts.speculative.backend      = SpeculativeBackend::Mtp;
        mtp7_opts.speculative.draft_tokens = 7;
        const LoadMemoryEstimate mtp7_16k = estimate_artifact_load(mtp7_opts, q4_dir, generous);
        expect(mtp7_16k.devices[0].kv_cache_bytes == mtp_16k_kv &&
                   mtp7_16k.devices[0].kv_cache_bytes > dense_16k.devices[0].kv_cache_bytes &&
                   mtp7_16k.host.pinned_buffer_bytes < mtp_16k_kv,
               "Qwen4 host-expert 7-draft MTP at 16,384 context disables streaming and includes MTP KV");

        EngineOptions mtp7_20k_opts = mtp7_opts;
        mtp7_20k_opts.max_context   = 20480;
        const LoadMemoryEstimate mtp7_20k = estimate_artifact_load(mtp7_20k_opts, q4_dir, generous);
        expect(mtp7_20k.devices[0].kv_cache_bytes == mtp_min_pool8 &&
                   mtp7_20k.devices[0].kv_cache_bytes > dense_20k.devices[0].kv_cache_bytes &&
                   mtp7_20k.host.pinned_buffer_bytes >= mtp_20k_kv,
               "Qwen4 host-expert 7-draft MTP at 20,480 context includes MTP KV in pool and pinned store");

        // Review #26: dense Qwen4 with 15 MTP drafts checks verify_width=16 first (32,832 positions)
        // and disables streaming at 20,480 tokens, whereas 7 MTP drafts (verify_width=8) streams.
        EngineOptions dense_mtp7_20k                  = dense_20k_opts;
        dense_mtp7_20k.speculative.backend            = SpeculativeBackend::Mtp;
        dense_mtp7_20k.speculative.draft_tokens       = 7;
        const LoadMemoryEstimate dense_mtp7_est =
            estimate_artifact_load(dense_mtp7_20k, dense_q4_dir, generous);
        expect(dense_mtp7_est.devices[0].kv_cache_bytes == mtp_min_pool8 &&
                   dense_mtp7_est.host.pinned_buffer_bytes == mtp_20k_kv,
               "dense Qwen4 with 7 MTP drafts streams at 20,480 tokens");

        EngineOptions dense_mtp15_20k            = dense_mtp7_20k;
        dense_mtp15_20k.speculative.draft_tokens = 15;
        const LoadMemoryEstimate dense_mtp15_est =
            estimate_artifact_load(dense_mtp15_20k, dense_q4_dir, generous);
        expect(dense_mtp15_est.devices[0].kv_cache_bytes == mtp_20k_kv &&
                   dense_mtp15_est.host.pinned_buffer_bytes == 0,
               "dense Qwen4 with 15 MTP drafts disables streaming at 20,480 tokens (verify_width=16)");

        // Review #27: DMTP allocates the same MTP KV state as MTP (11 sparse states for 40 layers
        // with 10 sparse layers -> 440 MiB pinned at 20,480 positions, refused at 420 MiB pin limit).
        {
            artifact::Directory q4_40_dir;
            q4_40_dir.components["text"].config = {
                {"architectures", nlohmann::json::array({"Qwen4ForCausalLM"})},
                {"num_hidden_layers", 40},
                {"full_attention_interval", 4},
                {"hidden_size", 2560},
                {"num_key_value_heads", 2},
                {"head_dim", 256},
            };
            EngineMemoryBudget pin_420 = generous;
            pin_420.host_pinned_bytes  = 420 * kMiB;
            for (const SpeculativeBackend backend :
                 {SpeculativeBackend::Mtp, SpeculativeBackend::DMtp}) {
                EngineOptions o;
                o.device                   = 0;
                o.max_concurrency          = 1;
                o.max_context              = 20480;
                o.kv_cache                 = KvCacheStorage::Float16;
                o.kv_resident_positions    = 4096U;
                o.speculative.backend      = backend;
                o.speculative.draft_tokens = 7;
                const LoadMemoryEstimate est = estimate_artifact_load(o, q4_40_dir, pin_420);
                expect(!est.fits && est.host.pinned_buffer_bytes == 440 * kMiB &&
                           est.devices[0].kv_cache_bytes == 4104ULL * 4ULL * (22ULL * 1024ULL),
                       "Qwen4 MTP and DMTP both include MTP KV state and reject 420 MiB pin limit");
            }
        }

        // Review #28: Qwen4 INT8 KV includes the 4 FP16 scales per 256-dim vector (528 bytes/head),
        // so 1,025 physical pages of 64 tokens across 8 sparse layers * 2 heads need 528.515625 MiB:
        // 528 MiB fails and 529 MiB succeeds with streaming both on and off.
        {
            artifact::Directory q4_d256_dir;
            q4_d256_dir.components["text"].config = {
                {"architectures", nlohmann::json::array({"Qwen4ExpForCausalLM"})},
                {"num_hidden_layers", 32},
                {"full_attention_interval", 4},
                {"hidden_size", 2048},
                {"num_key_value_heads", 2},
                {"head_dim", 256},
            };
            const std::uint64_t expected_int8_store = 1025ULL * 64ULL * 8ULL * 2ULL * 528ULL;
            for (const bool stream_on : {true, false}) {
                EngineOptions int8_opts;
                int8_opts.device                = 0;
                int8_opts.max_concurrency       = 4;
                int8_opts.max_context           = 65536;
                int8_opts.expert_residency      = ExpertResidency::Device;
                int8_opts.kv_cache              = KvCacheStorage::Int8Group64;
                int8_opts.kv_resident_positions = stream_on ? 49152U : 0U;
                int8_opts.kv_page_budget_mib    = 528;
                bool threw_528                  = false;
                try {
                    (void)estimate_artifact_load(int8_opts, q4_d256_dir, generous);
                } catch (const std::invalid_argument&) { threw_528 = true; }
                expect(threw_528,
                       "Qwen4 INT8 --kv-page-budget 528 fails once INT8 scale planes are counted");

                int8_opts.kv_page_budget_mib = 529;
                const LoadMemoryEstimate ok_529 =
                    estimate_artifact_load(int8_opts, q4_d256_dir, generous);
                expect(ok_529.fits, "Qwen4 INT8 --kv-page-budget 529 fits");
                if (stream_on) {
                    expect(ok_529.host.pinned_buffer_bytes == expected_int8_store,
                           "Qwen4 streamed INT8 --kv-page-budget 529 charges physical store with scales");
                } else {
                    expect(ok_529.devices[0].kv_cache_bytes == expected_int8_store,
                           "Qwen4 unstreamed INT8 --kv-page-budget 529 charges physical store with scales");
                }
            }

            // Review #29: Qwen4 packed BF16 (bf16p) uses 384 data + 8 side bytes per 256-dim vector
            // (784 bytes/head), so 1,025 physical pages need 784.765625 MiB: 784 MiB fails and
            // 785 MiB succeeds with streaming both on and off.
            const std::uint64_t expected_bf16p_store = 1025ULL * 64ULL * 8ULL * 2ULL * 784ULL;
            for (const bool stream_on : {true, false}) {
                EngineOptions bf16p_opts;
                bf16p_opts.device                = 0;
                bf16p_opts.max_concurrency       = 4;
                bf16p_opts.max_context           = 65536;
                bf16p_opts.expert_residency      = ExpertResidency::Device;
                bf16p_opts.kv_cache              = KvCacheStorage::Bf16Packed;
                bf16p_opts.kv_resident_positions = stream_on ? 49152U : 0U;
                bf16p_opts.kv_page_budget_mib    = 784;
                bool threw_784                   = false;
                try {
                    (void)estimate_artifact_load(bf16p_opts, q4_d256_dir, generous);
                } catch (const std::invalid_argument&) { threw_784 = true; }
                expect(threw_784,
                       "Qwen4 bf16p --kv-page-budget 784 fails against physical 784-byte/head layout");

                bf16p_opts.kv_page_budget_mib = 785;
                const LoadMemoryEstimate ok_785 =
                    estimate_artifact_load(bf16p_opts, q4_d256_dir, generous);
                expect(ok_785.fits, "Qwen4 bf16p --kv-page-budget 785 fits");
                if (stream_on) {
                    expect(ok_785.host.pinned_buffer_bytes == expected_bf16p_store,
                           "Qwen4 streamed bf16p --kv-page-budget 785 charges physical 784.77 MiB store");
                } else {
                    expect(ok_785.devices[0].kv_cache_bytes == expected_bf16p_store,
                           "Qwen4 unstreamed bf16p --kv-page-budget 785 charges physical 784.77 MiB store");
                }
            }
        }

        // G3: Gemma 4 and Qwen4 support native VMM suspend (releasing all device steady bytes and
        // snapping device weights to host RAM only under SuspendWeightSource::Host).
        for (const std::string_view arch :
             {std::string_view("Gemma4ForCausalLM"), std::string_view("Qwen4ExpForCausalLM"),
              std::string_view("Qwen4ForCausalLM")}) {
            const auto dir =
                make_directory(std::string(arch), /*text_bytes=*/4 * kGiB, /*expert_bytes=*/0);
            EngineOptions susp_opts;
            susp_opts.device               = 0;
            susp_opts.max_concurrency      = 1;
            susp_opts.max_context          = 8192;
            susp_opts.suspend.enabled      = true;
            susp_opts.suspend.weights      = SuspendWeightSource::Host;
            susp_opts.suspend.snapshot_memory = SuspendSnapshotMemory::Pageable;
            const LoadMemoryEstimate host_susp = estimate_artifact_load(susp_opts, dir, generous);
            expect(host_susp.suspend_supported &&
                       host_susp.devices[0].suspend_release_bytes ==
                           host_susp.devices[0].steady_bytes &&
                       host_susp.devices[0].suspend_retained_bytes == 0 &&
                       host_susp.host.suspend_additional_ram_bytes == 4 * kGiB &&
                       host_susp.host.suspend_reserved_bytes == 0,
                   "Gemma 4 / Qwen4 host-weight suspend releases full GPU steady bytes and budgets weight copy");

            susp_opts.suspend.weights = SuspendWeightSource::Artifact;
            const LoadMemoryEstimate art_susp = estimate_artifact_load(susp_opts, dir, generous);
            expect(art_susp.suspend_supported &&
                       art_susp.devices[0].suspend_release_bytes ==
                           art_susp.devices[0].steady_bytes &&
                       art_susp.host.suspend_additional_ram_bytes == 0,
                   "Gemma 4 / Qwen4 artifact-weight suspend requires zero additional host RAM");

            // Review P2 #7: live sleep transition matches load estimate for Gemma 4 / Qwen4
            // (0 sequence snapshot bytes), while Qwen3.5 keeps sequence.capacity_bytes.
            MemorySummary live_mem;
            live_mem.device                  = 0;
            live_mem.weights.capacity_bytes  = 4 * kGiB;
            live_mem.sequence.capacity_bytes = 8 * kGiB;
            ResidencyStatus live_res;
            live_res.enabled                 = true;
            live_res.state                   = ModelResidency::Resident;
            live_res.releasable_device_bytes = 12 * kGiB;

            ModelSuspendOptions art_mode;
            art_mode.enabled         = true;
            art_mode.weights         = SuspendWeightSource::Artifact;
            art_mode.snapshot_memory = SuspendSnapshotMemory::Pageable;
            const auto own_art_sleep = build_sleep_transition(live_mem, live_res, 0, 0, art_mode, 0ULL);
            const auto q35_art_sleep = build_sleep_transition(live_mem, live_res, 0, 0, art_mode);
            expect(own_art_sleep.additional_peak_ram_bytes == 0 &&
                       own_art_sleep.additional_peak_ram_bytes ==
                           art_susp.host.suspend_additional_ram_bytes &&
                       q35_art_sleep.additional_peak_ram_bytes == 8 * kGiB,
                   "live sleep transition omits sequence copy for Gemma 4 / Qwen4 artifact suspend and keeps it for Qwen3.5");

            ModelSuspendOptions host_mode = art_mode;
            host_mode.weights             = SuspendWeightSource::Host;
            const auto own_host_sleep = build_sleep_transition(live_mem, live_res, 0, 0, host_mode, 0ULL);
            const auto q35_host_sleep = build_sleep_transition(live_mem, live_res, 0, 0, host_mode);
            expect(own_host_sleep.additional_peak_ram_bytes == 4 * kGiB &&
                       own_host_sleep.additional_peak_ram_bytes ==
                           host_susp.host.suspend_additional_ram_bytes &&
                       q35_host_sleep.additional_peak_ram_bytes == 12 * kGiB,
                   "live sleep transition charges only weights for Gemma 4 / Qwen4 host suspend and weights+sequence for Qwen3.5");

            // Populated retained-slot buffers (256 MiB pageable) must be charged on sleep and
            // tracked through sleeping wake and unload for both weight sources and memory modes.
            const std::uint64_t slot_buf = 256 * kMiB;
            for (const SuspendWeightSource ws :
                 {SuspendWeightSource::Artifact, SuspendWeightSource::Host}) {
                const std::uint64_t w_bytes = ws == SuspendWeightSource::Host ? 4 * kGiB : 0ULL;
                ModelSuspendOptions pg_mode;
                pg_mode.enabled         = true;
                pg_mode.weights         = ws;
                pg_mode.snapshot_memory = SuspendSnapshotMemory::Pageable;
                const auto pg_sleep =
                    build_sleep_transition(live_mem, live_res, 0, 0, pg_mode, slot_buf);
                expect(pg_sleep.additional_peak_ram_bytes == w_bytes + slot_buf,
                       "pageable sleep transition includes retained-slot buffer bytes");

                ModelSuspendOptions pin_mode = pg_mode;
                pin_mode.snapshot_memory     = SuspendSnapshotMemory::Pinned;
                ResidencyStatus pin_res      = live_res;
                pin_res.host_reserved_bytes  = w_bytes;
                const auto pin_sleep =
                    build_sleep_transition(live_mem, pin_res, 0, 0, pin_mode, slot_buf);
                expect(pin_sleep.additional_peak_ram_bytes == slot_buf &&
                           pin_sleep.additional_peak_pinned_bytes == 0,
                       "pinned-weight sleep transition still budgets pageable retained-slot bytes");

                ResidencyStatus sleeping_pin     = pin_res;
                sleeping_pin.state               = ModelResidency::Suspended;
                sleeping_pin.host_snapshot_bytes = w_bytes + slot_buf;
                const auto pin_wake = build_wake_transition(live_mem, sleeping_pin, 0, 0, pin_mode);
                const auto pin_unload =
                    build_unload_transition(live_mem, sleeping_pin, 0, 0, pin_mode);
                expect(pin_wake.source_ram_bytes == w_bytes + slot_buf &&
                           pin_wake.source_pinned_bytes == w_bytes &&
                           pin_wake.released_ram_bytes == slot_buf &&
                           pin_wake.target_ram_bytes == w_bytes &&
                           pin_unload.source_ram_bytes == w_bytes + slot_buf &&
                           pin_unload.released_ram_bytes == w_bytes + slot_buf &&
                           pin_unload.released_pinned_bytes == w_bytes,
                       "pinned-weight sleeping wake and unload track pageable slot bytes separately from pinned reservation");
            }
        }
    }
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
        opts.context_cache.mode      = ContextCacheMode::Images;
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
        opts.context_cache.mode            = ContextCacheMode::Images;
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

    // Review #1: Mistral 5 routed experts (text/layers/N/experts/w1, w2) move off GPU with
    // --expert-residency host|disk while shared_experts/* stays GPU-resident and transfer banks
    // are counted.
    {
        artifact::Directory m5_dir;
        m5_dir.components["text"].config = {
            {"architectures", nlohmann::json::array({"Mistral5ForCausalLM"})},
            {"num_hidden_layers", 4},
            {"hidden_size", 2048},
            {"num_key_value_heads", 4},
            {"head_dim", 128},
        };
        auto add_binding = [&](const std::string& name, std::uint64_t bytes) {
            const std::size_t obj_idx = m5_dir.objects.size();
            m5_dir.objects.push_back(artifact::TensorObject{.id = name + "_obj", .bytes = bytes});
            artifact::Binding b;
            b.parts.push_back(artifact::Part{.object = obj_idx});
            m5_dir.bindings[name] = std::move(b);
        };
        add_binding("text/layers/0/shared_experts/w1/weight", 256 * kMiB);
        add_binding("text/layers/0/shared_experts/w2/weight", 256 * kMiB);
        add_binding("text/layers/0/experts/w1", 4 * kGiB);
        add_binding("text/layers/0/experts/w2", 4 * kGiB);

        EngineOptions base;
        base.device          = 0;
        base.max_context     = 4096;
        base.max_concurrency = 1;

        EngineOptions dev_opts    = base;
        dev_opts.expert_residency = ExpertResidency::Device;
        const LoadMemoryEstimate dev_est = estimate_artifact_load(dev_opts, m5_dir);

        EngineOptions host_opts    = base;
        host_opts.expert_residency = ExpertResidency::Host;
        const LoadMemoryEstimate host_est = estimate_artifact_load(host_opts, m5_dir);

        EngineOptions disk_opts    = base;
        disk_opts.expert_residency = ExpertResidency::Disk;
        const LoadMemoryEstimate disk_est = estimate_artifact_load(disk_opts, m5_dir);

        expect(dev_est.devices[0].weights_bytes == (512 * kMiB + 8 * kGiB),
               "Mistral 5 Device residency puts shared and routed experts on GPU");
        expect(host_est.devices[0].weights_bytes == 512 * kMiB &&
                   host_est.host.expert_bytes == 8 * kGiB &&
                   host_est.devices[0].expert_cache_bytes > 0,
               "Mistral 5 Host residency keeps shared experts on GPU, experts in host RAM, and "
               "counts transfer banks");
        expect(disk_est.devices[0].weights_bytes == 512 * kMiB &&
                   disk_est.host.expert_bytes == 0 &&
                   disk_est.devices[0].expert_cache_bytes > 0,
               "Mistral 5 Disk residency keeps shared experts on GPU, 0 host experts, and counts "
               "transfer banks");
    }

    // Review #2: --kv-page-budget works for Gemma 4, refuses sealed KV outside Inkling 2, and
    // enforces Qwen4's two-sequence single-device limits.
    {
        artifact::Directory g4_dir;
        g4_dir.components["text"].config = {
            {"architectures", nlohmann::json::array({"Gemma4ForCausalLM"})},
            {"num_hidden_layers", 30},
            {"full_attention_interval", 6},
            {"sliding_window", 1024},
            {"hidden_size", 2048},
            {"num_key_value_heads", 4},
            {"head_dim", 256},
        };
        EngineOptions opts;
        opts.device             = 0;
        opts.max_context        = 8192;
        opts.max_concurrency    = 4;
        opts.kv_cache           = KvCacheStorage::Float16;
        opts.kv_page_budget_mib = 512;
        const LoadMemoryEstimate g4_pooled = estimate_artifact_load(opts, g4_dir);
        expect(g4_pooled.devices[0].kv_cache_bytes > 512 * kMiB,
               "Gemma 4 --kv-page-budget counts the pool plus sliding-window rings outside it");

        EngineOptions sealed_opts = opts;
        sealed_opts.kv_cache      = KvCacheStorage::SealedK4V4;
        bool sealed_rejected      = false;
        try {
            (void)estimate_artifact_load(sealed_opts, g4_dir);
        } catch (const std::invalid_argument&) { sealed_rejected = true; }
        expect(sealed_rejected, "Gemma 4 rejects --kv-page-budget with sealed KV format");

        artifact::Directory q4_dir;
        q4_dir.components["text"].config = {
            {"architectures", nlohmann::json::array({"Qwen4ExpForCausalLM"})},
            {"num_hidden_layers", 16},
            {"full_attention_interval", 4},
            {"hidden_size", 2048},
            {"num_key_value_heads", 2},
            {"head_dim", 128},
        };
        EngineOptions q4_one_seq;
        q4_one_seq.device             = 0;
        q4_one_seq.max_context        = 4096;
        q4_one_seq.max_concurrency    = 1;
        q4_one_seq.kv_page_budget_mib = 256;
        bool q4_one_seq_rejected      = false;
        try {
            (void)estimate_artifact_load(q4_one_seq, q4_dir);
        } catch (const std::invalid_argument&) { q4_one_seq_rejected = true; }
        expect(q4_one_seq_rejected, "Qwen4 rejects --kv-page-budget with fewer than 2 sequences");

        EngineOptions q4_two_dev  = q4_one_seq;
        q4_two_dev.max_concurrency = 2;
        q4_two_dev.devices         = {0, 1};
        bool q4_two_dev_rejected   = false;
        try {
            (void)estimate_artifact_load(q4_two_dev, q4_dir);
        } catch (const std::invalid_argument&) { q4_two_dev_rejected = true; }
        expect(q4_two_dev_rejected, "Qwen4 rejects --kv-page-budget on multiple devices");

        EngineOptions q4_ok  = q4_one_seq;
        q4_ok.max_concurrency = 2;
        const LoadMemoryEstimate q4_pooled = estimate_artifact_load(q4_ok, q4_dir);
        expect(q4_pooled.devices[0].kv_cache_bytes > 0,
               "Qwen4 accepts --kv-page-budget with 2+ sequences on one device");
    }

    // Review #3: Muse Glimmer sizes 13 full-attention layers for full context and 39 sliding
    // layers as fixed F16 rings (doubled with checkpoints).
    {
        artifact::Directory muse_dir;
        muse_dir.components["text"].config = {
            {"architectures", nlohmann::json::array({"MuseGlimmerForCausalLM"})},
            {"num_hidden_layers", 52},
            {"full_attention_interval", 4},
            {"sliding_window", 2048},
            {"hidden_size", 4096},
            {"num_key_value_heads", 2},
            {"head_dim", 128},
        };
        EngineOptions o32;
        o32.device                = 0;
        o32.max_context           = 32768;
        o32.max_concurrency       = 1;
        o32.kv_cache              = KvCacheStorage::Float16;
        o32.context_cache.enabled = false;

        EngineOptions o64 = o32;
        o64.max_context   = 65536;

        const LoadMemoryEstimate e32 = estimate_artifact_load(o32, muse_dir);
        const LoadMemoryEstimate e64 = estimate_artifact_load(o64, muse_dir);
        expect(e64.devices[0].kv_cache_bytes - e32.devices[0].kv_cache_bytes == 416 * kMiB,
               "Muse Glimmer 32K -> 64K F16 delta is 416 MiB (13 full layers, fixed rings)");

        EngineOptions o32_int8 = o32;
        o32_int8.kv_cache      = KvCacheStorage::Int8Group64;
        const LoadMemoryEstimate e32_int8 = estimate_artifact_load(o32_int8, muse_dir);
        EngineOptions o32_ckpt = o32_int8;
        o32_ckpt.context_cache.enabled = true;
        const LoadMemoryEstimate e32_ckpt = estimate_artifact_load(o32_ckpt, muse_dir);
        expect(e32_int8.devices[0].kv_cache_bytes < e32.devices[0].kv_cache_bytes &&
                   e32_ckpt.devices[0].kv_cache_bytes > e32_int8.devices[0].kv_cache_bytes,
               "Muse Glimmer quantized full layers shrink while F16 rings double with checkpoints");
    }

    // Review #7: Fixed --host-cache-mib does not deduct prefix-file restore floor from movable
    // host-expert elasticity, whereas an automatic host cache does raise the minimum.
    {
        artifact::Directory moe_dir;
        moe_dir.components["text"].config = {
            {"architectures", nlohmann::json::array({"Gemma4ForCausalLM"})},
            {"num_hidden_layers", 4},
            {"hidden_size", 2048},
            {"num_key_value_heads", 2},
            {"head_dim", 128},
        };
        const std::size_t exp_idx = moe_dir.objects.size();
        moe_dir.objects.push_back(artifact::TensorObject{.id = "exp_obj", .bytes = 8 * kGiB});
        artifact::Binding exp_bind;
        exp_bind.parts.push_back(artifact::Part{.object = exp_idx});
        moe_dir.bindings["text/layers/0/moe/gate_up"] = std::move(exp_bind);

        const std::filesystem::path cache_file =
            std::filesystem::temp_directory_path() / "ninfer-review7-fixed-vs-auto.cache";
        {
            std::ofstream out(cache_file, std::ios::binary | std::ios::trunc);
            const std::vector<char> payload(256 * kMiB, 0);
            out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        }

        EngineOptions fixed_opts;
        fixed_opts.device                                = 0;
        fixed_opts.max_context                           = 4096;
        fixed_opts.max_concurrency                       = 1;
        fixed_opts.expert_residency                      = ExpertResidency::Host;
        fixed_opts.context_cache.enabled                 = true;
        fixed_opts.context_cache.mode                    = ContextCacheMode::Images;
        fixed_opts.context_cache.host_cache_budget_bytes = 4 * kGiB;
        fixed_opts.context_cache.hybrid.persistent_file  = cache_file;

        const LoadMemoryEstimate fixed_est = estimate_artifact_load(fixed_opts, moe_dir);
        expect(fixed_est.host.elastic_ram_bytes == 8 * kGiB &&
                   fixed_est.host.elastic_pinned_bytes == 8 * kGiB,
               "fixed --host-cache-mib leaves 8 GiB host-expert elasticity intact");

        EngineOptions auto_opts                        = fixed_opts;
        auto_opts.context_cache.host_cache_budget_bytes = std::nullopt;
        auto_opts.context_cache.host_cache_auto        = true;
        auto_opts.context_cache.host_cache_max_bytes   = 4 * kGiB;
        const LoadMemoryEstimate auto_est              = estimate_artifact_load(auto_opts, moe_dir);
        std::filesystem::remove(cache_file);

        expect(auto_est.host.elastic_ram_bytes == (8 * kGiB + 4 * kGiB - 256 * kMiB) &&
                   auto_est.host.elastic_pinned_bytes == (8 * kGiB + 4 * kGiB - 256 * kMiB),
               "automatic host cache deducts prefix-file floor only from cache elasticity");
    }

    // Review #9, #13, #14: Inkling 2 reads sliding_window_size and nested loop config, sizes 40
    // window rings at 1,056 positions each, uses exact kv_row.h row sizes (140 B/head rk4v4,
    // 264 B/head mxfp8) and round_up(max_context + 1, 256) position rounding, rejects F16, and
    // caps oversized budgets at separate-cache size.
    {
        artifact::Directory ink_dir;
        nlohmann::json layer_types = nlohmann::json::array();
        for (int i = 0; i < 24; ++i) {
            layer_types.push_back((i % 6 == 5) ? "full_attention" : "sliding_attention");
        }
        ink_dir.components["text"].config = {
            {"architectures", nlohmann::json::array({"Inkling2ForCausalLM"})},
            {"num_hidden_layers", 24},
            {"layer_types", layer_types},
            {"sliding_window_size", 1024},
            {"loop", {{"core_start", 6}, {"core_end", 18}, {"num_passes", 3}, {"gate_rank", 16}}},
            {"hidden_size", 2048},
            {"num_key_value_heads", 8},
            {"head_dim", 128},
        };
        EngineOptions opts;
        opts.device                = 0;
        opts.max_context           = 131072;
        opts.max_concurrency       = 8;
        opts.context_cache.enabled = true;
        opts.kv_cache              = KvCacheStorage::RotatedLloyd4KeyInt4Value;

        // 40 window visits * 8 sequences * 2 checkpoint copies * 1,056 slots * 4,096 B/pos
        // = 2,768,240,640 bytes (2,640 MiB).
        const std::uint64_t expected_rings = 40ULL * 8ULL * 2ULL * 1056ULL * 4096ULL;

        opts.kv_page_budget_mib = 1122;
        bool rk4v4_1122_rejected = false;
        try {
            (void)estimate_artifact_load(opts, ink_dir);
        } catch (const std::invalid_argument&) { rk4v4_1122_rejected = true; }
        expect(rk4v4_1122_rejected, "Inkling 2 rk4v4 rejects 1,122 MiB (needs 1,122.1875 MiB)");

        opts.kv_page_budget_mib = 1123;
        const LoadMemoryEstimate rk4v4_1123 = estimate_artifact_load(opts, ink_dir);
        expect(rk4v4_1123.devices[0].kv_cache_bytes > expected_rings + 1122 * kMiB,
               "Inkling 2 rk4v4 accepts 1,123 MiB and includes 1,056-slot sliding-window rings");

        opts.kv_page_budget_mib = 1152;
        const LoadMemoryEstimate rk4v4_1152 = estimate_artifact_load(opts, ink_dir);
        expect(rk4v4_1152.devices[0].kv_cache_bytes > expected_rings + 1151 * kMiB,
               "Inkling 2 accepts documented 1,152 MiB rk4v4 pool");

        EngineOptions mxfp8_opts   = opts;
        mxfp8_opts.kv_cache        = KvCacheStorage::Mxfp8;
        mxfp8_opts.kv_page_budget_mib = 2116;
        bool mxfp8_2116_rejected   = false;
        try {
            (void)estimate_artifact_load(mxfp8_opts, ink_dir);
        } catch (const std::invalid_argument&) { mxfp8_2116_rejected = true; }
        expect(mxfp8_2116_rejected, "Inkling 2 MXFP8 rejects 2,116 MiB (needs 2,116.125 MiB)");

        mxfp8_opts.kv_page_budget_mib = 2117;
        const LoadMemoryEstimate mxfp8_2117 = estimate_artifact_load(mxfp8_opts, ink_dir);
        expect(mxfp8_2117.devices[0].kv_cache_bytes > expected_rings + 2116 * kMiB,
               "Inkling 2 MXFP8 accepts 2,117 MiB");

        // Review #16: sealed sk4v4 uses 142 B/head (needs 1,138.21875 MiB) plus edge stores outside
        // the page pool.
        EngineOptions sk4v4_opts      = opts;
        sk4v4_opts.kv_cache           = KvCacheStorage::SealedK4V4;
        sk4v4_opts.kv_page_budget_mib = 1138;
        bool sk4v4_1138_rejected      = false;
        try {
            (void)estimate_artifact_load(sk4v4_opts, ink_dir);
        } catch (const std::invalid_argument&) { sk4v4_1138_rejected = true; }
        expect(sk4v4_1138_rejected, "Inkling 2 sk4v4 rejects 1,138 MiB (needs 1,138.21875 MiB)");

        sk4v4_opts.kv_page_budget_mib = 1139;
        const LoadMemoryEstimate sk4v4_1139 = estimate_artifact_load(sk4v4_opts, ink_dir);
        expect(sk4v4_1139.devices[0].kv_cache_bytes > expected_rings + 1138 * kMiB,
               "Inkling 2 sk4v4 accepts 1,139 MiB and counts edge stores outside the pool");

        EngineOptions f16_opts = opts;
        f16_opts.kv_cache      = KvCacheStorage::Float16;
        bool f16_rejected      = false;
        try {
            (void)estimate_artifact_load(f16_opts, ink_dir);
        } catch (const std::invalid_argument&) { f16_rejected = true; }
        expect(f16_rejected, "Inkling 2 rejects unquantized F16 KV with --kv-page-budget");

        EngineOptions unpooled_opts      = opts;
        unpooled_opts.kv_page_budget_mib = 0;
        const LoadMemoryEstimate sep_est = estimate_artifact_load(unpooled_opts, ink_dir);
        EngineOptions huge_pool          = opts;
        huge_pool.kv_page_budget_mib     = 16384;
        const LoadMemoryEstimate cap_est = estimate_artifact_load(huge_pool, ink_dir);
        expect(cap_est.devices[0].kv_cache_bytes == sep_est.devices[0].kv_cache_bytes,
               "Inkling 2 caps --kv-page-budget at separate-cache capacity");
    }

    // Review #10: Qwen4 with an explicit --kv-page-budget does not shrink the pool through
    // shared_streamed_kv or shared_sparse_kv fallbacks when streaming is off.
    {
        artifact::Directory q4_dir;
        q4_dir.components["text"].config = {
            {"architectures", nlohmann::json::array({"Qwen4ExpForCausalLM"})},
            {"num_hidden_layers", 16},
            {"full_attention_interval", 4},
            {"hidden_size", 2048},
            {"num_key_value_heads", 2},
            {"head_dim", 128},
        };
        EngineOptions opts;
        opts.device             = 0;
        opts.max_context        = 65536;
        opts.max_concurrency    = 8;
        opts.kv_cache           = KvCacheStorage::Float16;
        opts.kv_capacity        = KvCapacityPolicy::automatic();
        opts.kv_page_budget_mib = 512;
        opts.expert_residency   = ExpertResidency::Device;

        const LoadMemoryEstimate unbudgeted = estimate_artifact_load(opts, q4_dir);
        EngineMemoryBudget tight;
        tight.devices.push_back(
            {.device = 0, .budget_bytes = unbudgeted.devices[0].peak_bytes - 512 * kMiB});
        const LoadMemoryEstimate bounded = estimate_artifact_load(opts, q4_dir, tight);
        expect(!bounded.shared_streamed_kv && !bounded.shared_sparse_kv &&
                   bounded.devices[0].kv_cache_bytes == unbudgeted.devices[0].kv_cache_bytes &&
                   !bounded.fits,
               "Qwen4 explicit --kv-page-budget cannot be shrunk to zero by automatic fallbacks");
    }

    // Review #11: Mistral 5 Nano (28 expert layers of 72) and Flash (36 of 92) size off-GPU
    // transfer banks from the largest actual layer bank, not total_routed / num_hidden_layers.
    {
        auto check_mistral_banks = [&](const char* label, std::uint64_t total_layers,
                                       std::uint64_t expert_layers, std::uint64_t bank_bytes) {
            artifact::Directory dir;
            dir.components["text"].config = {
                {"architectures", nlohmann::json::array({"Mistral5ForCausalLM"})},
                {"num_hidden_layers", total_layers},
                {"hidden_size", 4096},
                {"num_key_value_heads", 4},
                {"head_dim", 128},
            };
            const std::uint64_t half_bank = bank_bytes / 2;
            for (std::uint64_t i = 0; i < expert_layers; ++i) {
                for (const char* suffix : {"/experts/w1", "/experts/w2"}) {
                    const std::string name =
                        "text/layers/" + std::to_string(i * 2) + suffix;
                    const std::size_t idx = dir.objects.size();
                    dir.objects.push_back(
                        artifact::TensorObject{.id = name + "_obj", .bytes = half_bank});
                    artifact::Binding b;
                    b.parts.push_back(artifact::Part{.object = idx});
                    dir.bindings[name] = std::move(b);
                }
            }
            for (ExpertResidency res : {ExpertResidency::Host, ExpertResidency::Disk}) {
                EngineOptions opts;
                opts.device           = 0;
                opts.max_context      = 4096;
                opts.max_concurrency  = 1;
                opts.expert_residency = res;
                const LoadMemoryEstimate est = estimate_artifact_load(opts, dir);
                expect(est.devices[0].expert_cache_bytes == 2 * bank_bytes, label);
            }
        };
        check_mistral_banks("Mistral 5 Nano off-GPU transfer bank uses full 1,632 MiB layer bank",
                            72, 28, 1632 * kMiB);
        check_mistral_banks("Mistral 5 Flash off-GPU transfer bank uses full layer bank", 92, 36,
                            2048 * kMiB);
    }

    // Review #12: Muse Glimmer applies 2 MiB KvPagePool per-row rounding (884 MiB for 65,536 F16
    // tokens across 13 full layers) and only doubles rings when context_cache is enabled.
    {
        artifact::Directory muse_dir;
        muse_dir.components["text"].config = {
            {"architectures", nlohmann::json::array({"MuseGlimmerForCausalLM"})},
            {"num_hidden_layers", 52},
            {"full_attention_interval", 4},
            {"sliding_window", 2048},
            {"hidden_size", 4096},
            {"num_key_value_heads", 2},
            {"head_dim", 128},
        };
        EngineOptions opts;
        opts.device             = 0;
        opts.max_context        = 65536;
        opts.max_concurrency    = 8;
        opts.kv_cache           = KvCacheStorage::Float16;
        opts.kv_page_budget_mib = 882;
        bool rejected_882       = false;
        try {
            (void)estimate_artifact_load(opts, muse_dir);
        } catch (const std::invalid_argument&) { rejected_882 = true; }
        expect(rejected_882, "Muse Glimmer rejects 882 MiB pool (needs 884 MiB with 2 MiB pages)");

        opts.kv_page_budget_mib = 884;
        const LoadMemoryEstimate ok_884 = estimate_artifact_load(opts, muse_dir);
        expect(ok_884.devices[0].kv_cache_bytes > 884 * kMiB,
               "Muse Glimmer accepts 884 MiB pool with 2 MiB page rounding");

        // Review #15: INT8 separate code + scale areas need 520 MiB on 1 GPU, and 2-GPU F16
        // (1 head per GPU) needs 936 MiB total (468 MiB per GPU).
        EngineOptions int8_opts;
        int8_opts.device             = 0;
        int8_opts.max_context        = 65536;
        int8_opts.max_concurrency    = 1;
        int8_opts.kv_cache           = KvCacheStorage::Int8Group64;
        int8_opts.kv_page_budget_mib = 518;
        bool int8_518_rejected       = false;
        try {
            (void)estimate_artifact_load(int8_opts, muse_dir);
        } catch (const std::invalid_argument&) { int8_518_rejected = true; }
        expect(int8_518_rejected, "Muse Glimmer INT8 rejects 518 MiB (needs 520 MiB with scales)");

        int8_opts.kv_page_budget_mib = 520;
        const LoadMemoryEstimate ok_520 = estimate_artifact_load(int8_opts, muse_dir);
        expect(ok_520.devices[0].kv_cache_bytes > 520 * kMiB,
               "Muse Glimmer INT8 accepts 520 MiB pool");

        EngineOptions two_gpu        = opts;
        two_gpu.devices              = {0, 1};
        two_gpu.kv_page_budget_mib   = 934;
        bool two_gpu_934_rejected    = false;
        try {
            (void)estimate_artifact_load(two_gpu, muse_dir);
        } catch (const std::invalid_argument&) { two_gpu_934_rejected = true; }
        expect(two_gpu_934_rejected,
               "Muse Glimmer 2-GPU F16 rejects 934 MiB (needs 936 MiB = 468 MiB/GPU)");

        two_gpu.kv_page_budget_mib = 936;
        const LoadMemoryEstimate ok_936 = estimate_artifact_load(two_gpu, muse_dir);
        expect(ok_936.devices.size() == 2 && ok_936.devices[0].kv_cache_bytes > 468 * kMiB,
               "Muse Glimmer 2-GPU F16 accepts 936 MiB pool");

        // Review #17: Uneven --tensor-split (0.75 / 0.25) still assigns equal KV bytes to each of
        // the two KV-head GPUs, and a 3rd GPU past kv_heads=2 receives 0 KV bytes.
        EngineOptions uneven_two = two_gpu;
        uneven_two.max_concurrency = 1;
        uneven_two.tensor_split    = {0.75, 0.25};
        const LoadMemoryEstimate uneven_est = estimate_artifact_load(uneven_two, muse_dir);
        expect(uneven_est.devices.size() == 2 &&
                   uneven_est.devices[0].kv_cache_bytes == uneven_est.devices[1].kv_cache_bytes &&
                   uneven_est.devices[1].kv_cache_bytes > 468 * kMiB,
               "Muse Glimmer uneven tensor-split still assigns KV by actual per-rank KV heads");

        EngineOptions three_gpu    = uneven_two;
        three_gpu.devices          = {0, 1, 2};
        three_gpu.tensor_split     = {0.5, 0.3, 0.2};
        const LoadMemoryEstimate three_est = estimate_artifact_load(three_gpu, muse_dir);
        expect(three_est.devices.size() == 3 &&
                   three_est.devices[0].kv_cache_bytes == three_est.devices[1].kv_cache_bytes &&
                   three_est.devices[2].kv_cache_bytes == 0,
               "Muse Glimmer 3rd GPU past kv_heads=2 receives 0 KV bytes");

        // Review #18: Muse sums area pages per sequence before taking the max across sequences
        // (4 INT8 sequences at 68,608 tokens need 22 pages * 13 layers * 2 MiB = 572 MiB).
        EngineOptions seq4_int8;
        seq4_int8.device             = 0;
        seq4_int8.max_context        = 68608;
        seq4_int8.max_concurrency    = 4;
        seq4_int8.kv_cache           = KvCacheStorage::Int8Group64;
        seq4_int8.kv_page_budget_mib = 570;
        bool seq4_570_rejected       = false;
        try {
            (void)estimate_artifact_load(seq4_int8, muse_dir);
        } catch (const std::invalid_argument&) { seq4_570_rejected = true; }
        expect(seq4_570_rejected, "Muse Glimmer 4-seq INT8 at 68,608 tokens rejects 570 MiB");

        seq4_int8.kv_page_budget_mib = 572;
        const LoadMemoryEstimate ok_572 = estimate_artifact_load(seq4_int8, muse_dir);
        expect(ok_572.devices[0].kv_cache_bytes > 572 * kMiB,
               "Muse Glimmer 4-seq INT8 at 68,608 tokens accepts 572 MiB");

        EngineOptions no_cache_struct;
        no_cache_struct.device                = 0;
        no_cache_struct.max_context           = 4096;
        no_cache_struct.max_concurrency       = 1;
        no_cache_struct.kv_cache              = KvCacheStorage::Float16;
        no_cache_struct.context_cache.enabled = false;
        no_cache_struct.structured_output     = true;
        EngineOptions no_cache_plain          = no_cache_struct;
        no_cache_plain.structured_output      = false;
        EngineOptions with_cache              = no_cache_plain;
        with_cache.context_cache.enabled      = true;

        const LoadMemoryEstimate e_plain  = estimate_artifact_load(no_cache_plain, muse_dir);
        const LoadMemoryEstimate e_struct = estimate_artifact_load(no_cache_struct, muse_dir);
        const LoadMemoryEstimate e_cache  = estimate_artifact_load(with_cache, muse_dir);
        expect(e_struct.devices[0].kv_cache_bytes == e_plain.devices[0].kv_cache_bytes &&
                   e_cache.devices[0].kv_cache_bytes > e_plain.devices[0].kv_cache_bytes,
               "Muse Glimmer doubles rings only when context_cache is enabled, not for "
               "--no-prefix-reuse --structured-output");
    }
}

void test_clamp_rank_free_bytes() {
    // Without a budget, measured per-rank free VRAM stays unchanged.
    const std::vector<std::uint64_t> raw_free = {20 * kGiB, 20 * kGiB};
    const std::vector<int> two_gpus           = {0, 1};
    const auto unclamped = clamp_rank_free_bytes(raw_free, two_gpus, std::nullopt);
    expect(unclamped == raw_free, "clamp_rank_free_bytes preserves raw free bytes without budget");

    // A pending 4 GiB reservation on GPU 1 lowers its router ceiling to 16 GiB while GPU 0 keeps
    // 20 GiB. Both initial and retry expert splits must see at most 16 GiB on GPU 1.
    EngineMemoryBudget budget;
    budget.devices = {{.device = 0, .budget_bytes = 22 * kGiB},
                      {.device = 1, .budget_bytes = 16 * kGiB}};
    const auto clamped = clamp_rank_free_bytes(raw_free, two_gpus, budget);
    expect(clamped.size() == 2 && clamped[0] == 20 * kGiB && clamped[1] == 16 * kGiB,
           "clamp_rank_free_bytes clamps GPU 1 to router budget without raising GPU 0");

    // Two ranks on the same CUDA device divide that device's ceiling evenly.
    const std::vector<std::uint64_t> shared_raw = {10 * kGiB, 10 * kGiB};
    const std::vector<int> shared_devs          = {1, 1};
    const auto shared_clamped = clamp_rank_free_bytes(shared_raw, shared_devs, budget);
    expect(shared_clamped.size() == 2 && shared_clamped[0] == 8 * kGiB &&
               shared_clamped[1] == 8 * kGiB,
           "clamp_rank_free_bytes divides a shared device ceiling across ranks");
}

void test_upstream_merge_load_estimates() {
    auto add_tensor = [](artifact::Directory& dir, std::string id, std::string format,
                         std::uint64_t bytes) {
        artifact::TensorObject obj;
        obj.id     = id;
        obj.format = std::move(format);
        obj.bytes  = bytes;
        dir.objects.push_back(obj);
    };

    // DFly2, Eagle3, split /moe/gate + /moe/up, and tok_embeddings classification.
    {
        artifact::Directory dir;
        artifact::Component text;
        text.config = artifact::Json{
            {"architectures", artifact::Json::array({"Hy4FlashForCausalLM"})},
            {"num_hidden_layers", 4},
            {"num_key_value_heads", 4},
            {"num_attention_heads", 8},
            {"head_dim", 128},
            {"hidden_size", 2048},
        };
        dir.components["text"] = text;
        add_tensor(dir, "text/tok_embeddings/weight", "bf16", 200 * kMiB);
        add_tensor(dir, "text/layers/0/self_attn/q", "bf16", 100 * kMiB);
        add_tensor(dir, "text/layers/0/moe/gate", "bf16", 300 * kMiB);
        add_tensor(dir, "text/layers/0/moe/up", "bf16", 300 * kMiB);
        add_tensor(dir, "dfly2/head", "bf16", 150 * kMiB);
        add_tensor(dir, "eagle3/head", "bf16", 120 * kMiB);

        EngineOptions base;
        base.device              = 0;
        base.max_context         = 2048;
        base.max_concurrency     = 1;
        base.embedding_residency = EmbeddingResidency::Host;
        base.expert_residency    = ExpertResidency::Host;
        base.speculative.backend = SpeculativeBackend::None;

        const LoadMemoryEstimate off = estimate_artifact_load(base, dir);
        expect(off.devices[0].weights_bytes == 100 * kMiB,
               "off-mode excludes dfly2/eagle3, moves tok_embeddings and /moe/gate|/moe/up off GPU");
        expect(off.host.expert_bytes == 600 * kMiB,
               "/moe/gate and /moe/up count as routed experts under host residency");

        EngineOptions with_dfly2         = base;
        with_dfly2.speculative.backend   = SpeculativeBackend::DFly2;
        const LoadMemoryEstimate dfly2   = estimate_artifact_load(with_dfly2, dir);
        expect(dfly2.devices[0].weights_bytes == 250 * kMiB,
               "DFly2 drafter weights are charged when SpeculativeBackend::DFly2 is active");

        EngineOptions with_eagle3        = base;
        with_eagle3.speculative.backend  = SpeculativeBackend::Eagle3;
        const LoadMemoryEstimate eagle3  = estimate_artifact_load(with_eagle3, dir);
        expect(eagle3.devices[0].weights_bytes == 220 * kMiB,
               "Eagle3 drafter weights are charged when SpeculativeBackend::Eagle3 is active");
    }

    // Qwen3.5 --kv-recall adds page index bytes to device state estimate.
    {
        artifact::Directory dir;
        artifact::Component text;
        text.config = artifact::Json{
            {"architectures", artifact::Json::array({"Qwen3_5ForCausalLM"})},
            {"num_hidden_layers", 8},
            {"full_attention_interval", 4},
            {"num_key_value_heads", 4},
            {"num_attention_heads", 8},
            {"head_dim", 256},
            {"hidden_size", 2048},
        };
        dir.components["text"] = text;
        add_tensor(dir, "text/layers/0/self_attn/q", "bf16", 64 * kMiB);

        EngineOptions no_recall;
        no_recall.device          = 0;
        no_recall.max_context     = 8192;
        no_recall.max_concurrency = 1;
        EngineOptions with_recall = no_recall;
        with_recall.kv_recall.tokens = 4096;

        const LoadMemoryEstimate e_off = estimate_artifact_load(no_recall, dir);
        const LoadMemoryEstimate e_on  = estimate_artifact_load(with_recall, dir);
        expect(e_on.devices[0].recurrent_state_bytes > e_off.devices[0].recurrent_state_bytes,
               "Qwen3.5 --kv-recall charges page index memory on device");
    }

    // Mistral5ForCausalLM Nano and Flash: actual config field names, 2 MiB VMM KV pool rounding,
    // exact workspace bytes, and draft-width-dependent verification trail state counts.
    {
        auto make_mistral = [&](const char* pattern, std::uint64_t dim, std::uint64_t latent,
                                std::uint64_t width, std::uint64_t v_heads) {
            artifact::Directory dir;
            artifact::Component text;
            text.config = artifact::Json{
                {"architectures", artifact::Json::array({"Mistral5ForCausalLM"})},
                {"hybrid_layer_pattern", pattern},
                {"n_layers", std::string_view(pattern).size()},
                {"dim", dim},
                {"moe", artifact::Json{{"expert_latent_dim", latent},
                                       {"expert_hidden_dim", width},
                                       {"num_experts_per_tok", 10}}},
                {"gdp", artifact::Json{{"n_v_heads", v_heads},
                                       {"qk_head_dim", 128},
                                       {"v_head_dim", 64},
                                       {"conv_kernel_size", 4},
                                       {"num_householder", 3}}},
            };
            dir.components["text"] = text;
            add_tensor(dir, "text/layers/0/q", "bf16", 64 * kMiB);
            return dir;
        };
        const auto nano_dir = make_mistral(
            "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
            3072, 768, 4096, 24);
        const auto flash_dir = make_mistral(
            "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
            5632, 1536, 7168, 40);

        EngineOptions base;
        base.device          = 0;
        base.max_context     = 2048;
        base.max_concurrency = 1;
        base.kv_cache        = KvCacheStorage::Fp8E4M3Row256;

        const LoadMemoryEstimate nano = estimate_artifact_load(base, nano_dir);
        expect(nano.devices[0].kv_cache_bytes == 8ULL * 2048ULL * 656ULL,
               "Mistral 5 Nano sizes KV from its 8 '*' attention layers and FP8 row bytes");
        expect(nano.devices[0].workspace_bytes == 1313865728ULL,
               "Mistral 5 Nano workspace matches kLeastWorkspace using moe.expert_latent_dim");

        const LoadMemoryEstimate flash = estimate_artifact_load(base, flash_dir);
        const std::uint64_t expected_flash_ws =
            (1ULL << 30) + 2048ULL * (3ULL * 5632ULL + 1536ULL + 10ULL * (7168ULL + 1536ULL)) * 2ULL;
        expect(flash.devices[0].workspace_bytes == expected_flash_ws,
               "Mistral 5 Flash workspace matches kLeastWorkspace using moe.expert_latent_dim");

        // KV pool rounds down to 2 MiB VMM granules: 11 MiB -> 10 MiB (too small), 12 MiB fits.
        bool threw_11 = false;
        try {
            EngineOptions budget11      = base;
            budget11.kv_page_budget_mib = 11;
            (void)estimate_artifact_load(budget11, nano_dir);
        } catch (const std::invalid_argument&) { threw_11 = true; }
        expect(threw_11, "Mistral 5 Nano rejects 11 MiB KV page budget under 2 MiB VMM rounding");

        EngineOptions budget12      = base;
        budget12.kv_page_budget_mib = 12;
        const LoadMemoryEstimate e12 = estimate_artifact_load(budget12, nano_dir);
        expect(e12.devices[0].kv_cache_bytes == 12ULL * kMiB,
               "Mistral 5 Nano accepts 12 MiB KV page budget under 2 MiB VMM rounding");

        // Verification trail rows scale with draft width and shared_rows.
        EngineOptions lookup1                  = base;
        lookup1.speculative.lookup_ngram        = 8;
        lookup1.speculative.lookup_draft_tokens = 1;
        EngineOptions lookup14                 = lookup1;
        lookup14.speculative.lookup_draft_tokens = 14;
        const auto s0  = nano.devices[0].recurrent_state_bytes;
        const auto s1  = estimate_artifact_load(lookup1, nano_dir).devices[0].recurrent_state_bytes;
        const auto s14 = estimate_artifact_load(lookup14, nano_dir).devices[0].recurrent_state_bytes;
        expect(s0 > 0 && s1 > s0 && s14 > s1,
               "Mistral 5 recurrent state increases with lookup draft width");
        expect(s1 * 3 == s0 * 4 && s14 * 3 == s0 * 17,
               "Mistral 5 1-slot state copies match 3 (base), 4 (1 draft), and 17 (14 drafts)");

        EngineOptions two_dev              = base;
        two_dev.max_concurrency            = 2;
        two_dev.expert_residency           = ExpertResidency::Device;
        two_dev.speculative.backend        = SpeculativeBackend::Mtp;
        two_dev.speculative.draft_tokens   = 2;
        EngineOptions two_host             = two_dev;
        two_host.expert_residency          = ExpertResidency::Host;
        const auto d2 = estimate_artifact_load(two_dev, nano_dir).devices[0].recurrent_state_bytes;
        const auto h2 = estimate_artifact_load(two_host, nano_dir).devices[0].recurrent_state_bytes;
        expect(d2 == h2,
               "Mistral 5 2-slot draft=2 trail matches shared_rows floor on device and host");

        // Multi-GPU KV pool ownership and custom VMM allocation units.
        EngineOptions pp2      = base;
        pp2.devices            = {0, 1};
        pp2.tensor_parallel    = false;
        pp2.kv_page_budget_mib = 12;
        const LoadMemoryEstimate pp2_est =
            estimate_artifact_load(pp2, nano_dir, std::nullopt, true, {2 * kMiB, 2 * kMiB});
        expect(pp2_est.devices.size() == 2 && pp2_est.devices[0].kv_cache_bytes == 12 * kMiB &&
                   pp2_est.devices[1].kv_cache_bytes == 12 * kMiB,
               "Mistral 5 pipeline allocates the full 12 MiB KV pool on both GPUs");

        EngineOptions tp2      = base;
        tp2.devices            = {0, 1};
        tp2.tensor_parallel    = true;
        tp2.kv_page_budget_mib = 12;
        const LoadMemoryEstimate tp2_est =
            estimate_artifact_load(tp2, nano_dir, std::nullopt, true, {2 * kMiB, 2 * kMiB});
        expect(tp2_est.devices.size() == 2 && tp2_est.devices[0].kv_cache_bytes == 12 * kMiB &&
                   tp2_est.devices[1].kv_cache_bytes == 0 &&
                   tp2_est.devices[1].recurrent_state_bytes == 0,
               "Mistral 5 tensor parallelism allocates KV pool and recurrent state only on GPU 0");

        // Non-2-MiB VMM allocation unit (4 MiB): 11 MiB rounds down to 8 MiB (< 12 MiB) and fails,
        // 12 MiB fits, and 14 MiB rounds down to 12 MiB.
        bool threw_4m_11 = false;
        try {
            EngineOptions b11      = base;
            b11.kv_page_budget_mib = 11;
            (void)estimate_artifact_load(b11, nano_dir, std::nullopt, true, {4 * kMiB});
        } catch (const std::invalid_argument&) { threw_4m_11 = true; }
        expect(threw_4m_11, "Mistral 5 Nano rejects 11 MiB KV pool with a 4 MiB allocation unit");

        EngineOptions b12      = base;
        b12.kv_page_budget_mib = 12;
        const LoadMemoryEstimate est_4m_12 =
            estimate_artifact_load(b12, nano_dir, std::nullopt, true, {4 * kMiB});
        expect(est_4m_12.devices[0].kv_cache_bytes == 12 * kMiB,
               "Mistral 5 Nano accepts 12 MiB KV pool with a 4 MiB allocation unit");

        EngineOptions b14      = base;
        b14.kv_page_budget_mib = 14;
        const LoadMemoryEstimate est_4m_14 =
            estimate_artifact_load(b14, nano_dir, std::nullopt, true, {4 * kMiB});
        expect(est_4m_14.devices[0].kv_cache_bytes == 12 * kMiB,
               "Mistral 5 Nano rounds 14 MiB KV pool down to 12 MiB with a 4 MiB allocation unit");

        bool threw_sealed = false;
        try {
            EngineOptions sealed      = base;
            sealed.kv_cache           = KvCacheStorage::SealedK4V4;
            sealed.kv_page_budget_mib = 12;
            (void)estimate_artifact_load(sealed, nano_dir);
        } catch (const std::invalid_argument&) { threw_sealed = true; }
        expect(threw_sealed, "Mistral 5 Nano rejects --kv-page-budget with sealed KV");

        // Automatic pipeline sizing with --kv-page-budget chooses an uneven split when only an
        // uneven split fits both stages' pools (Nano, 1792 pos, FP8, 2 MTP drafts, 6 MiB pool).
        {
            EngineOptions pp_uneven               = base;
            pp_uneven.devices                     = {0, 1};
            pp_uneven.tensor_parallel             = false;
            pp_uneven.max_context                 = 1792;
            pp_uneven.speculative.backend         = SpeculativeBackend::Mtp;
            pp_uneven.speculative.draft_tokens    = 2;
            pp_uneven.kv_page_budget_mib          = 6;
            const LoadMemoryEstimate auto_uneven = estimate_artifact_load(
                pp_uneven, nano_dir, std::nullopt, true, {2 * kMiB, 2 * kMiB});
            expect(auto_uneven.devices.size() == 2 &&
                       auto_uneven.devices[0].kv_cache_bytes == 6 * kMiB &&
                       auto_uneven.devices[1].kv_cache_bytes == 6 * kMiB,
                   "Mistral 5 automatic pipeline sizing picks an uneven split that fits 6 MiB/GPU");

            bool threw_even22 = false;
            try {
                EngineOptions pp_even = pp_uneven;
                pp_even.stage_layers  = {22, 22};
                (void)estimate_artifact_load(pp_even, nano_dir, std::nullopt, true,
                                             {2 * kMiB, 2 * kMiB});
            } catch (const std::invalid_argument&) { threw_even22 = true; }
            expect(threw_even22, "Mistral 5 explicit 22/22 split rejects 6 MiB/GPU pool");

            EngineOptions pp_19_25 = pp_uneven;
            pp_19_25.stage_layers  = {19, 25};
            const LoadMemoryEstimate explicit_uneven = estimate_artifact_load(
                pp_19_25, nano_dir, std::nullopt, true, {2 * kMiB, 2 * kMiB});
            expect(explicit_uneven.devices[0].kv_cache_bytes == 6 * kMiB &&
                       explicit_uneven.devices[1].kv_cache_bytes == 6 * kMiB,
                   "Mistral 5 explicit 19/25 split accepts 6 MiB/GPU pool");

            bool threw_4mib = false;
            try {
                EngineOptions pp_too_small    = pp_uneven;
                pp_too_small.kv_page_budget_mib = 4;
                (void)estimate_artifact_load(pp_too_small, nano_dir, std::nullopt, true,
                                             {2 * kMiB, 2 * kMiB});
            } catch (const std::invalid_argument&) { threw_4mib = true; }
            expect(threw_4mib,
                   "Mistral 5 automatic pipeline sizing rejects 4 MiB/GPU when no split fits");

            // Per-stage weights follow the selected uneven boundary, and a budget 1 byte short on
            // GPU 1 must be rejected.
            auto make_bound_nano = [&](bool opaque_ids) {
                artifact::Directory dir = nano_dir;
                dir.objects.clear();
                dir.bindings.clear();
                const std::string_view pat =
                    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
                std::size_t next_id = 0;
                auto bind_tensor = [&](const std::string& param, std::uint64_t bytes) {
                    artifact::TensorObject obj;
                    obj.id     = opaque_ids ? ("obj" + std::to_string(next_id++)) : param;
                    obj.format = "bf16";
                    obj.bytes  = bytes;
                    const std::size_t idx = dir.objects.size();
                    dir.objects.push_back(std::move(obj));
                    artifact::Binding b;
                    b.parts.push_back(artifact::Part{.object = artifact::ObjectHandle{idx}});
                    dir.bindings[param] = std::move(b);
                };
                bind_tensor("text/tok_embeddings/weight", 128 * kMiB);
                bind_tensor("text/output/weight", 128 * kMiB);
                bind_tensor("mtp/layers/0/gate/weight", 64 * kMiB);
                for (std::size_t i = 0; i < pat.size(); ++i) {
                    if (pat[i] == 'E') { continue; }
                    bind_tensor("text/layers/" + std::to_string(i) + "/q", 128 * kMiB);
                }
                return dir;
            };

            const auto weighted_nano = make_bound_nano(false);
            const LoadMemoryEstimate w_est = estimate_artifact_load(
                pp_uneven, weighted_nano, std::nullopt, true, {2 * kMiB, 2 * kMiB});
            expect(w_est.devices.size() == 2 &&
                       w_est.devices[0].weights_bytes == (19ULL * 128 + 320) * kMiB &&
                       w_est.devices[1].weights_bytes == (25ULL * 128) * kMiB,
                   "Mistral 5 uneven pipeline sums per-stage block weights and rank-0 fixed "
                   "weights on their actual GPUs");

            EngineMemoryBudget exact_budget;
            exact_budget.devices = {
                {.device = 0, .budget_bytes = w_est.devices[0].peak_bytes + 4 * kGiB},
                {.device = 1, .budget_bytes = w_est.devices[1].peak_bytes},
            };
            const LoadMemoryEstimate fits_exact = estimate_artifact_load(
                pp_uneven, weighted_nano, exact_budget, true, {2 * kMiB, 2 * kMiB});
            expect(fits_exact.fits,
                   "Mistral 5 uneven pipeline fits when GPU 1 meets its exact 25-block peak");

            EngineMemoryBudget short_budget = exact_budget;
            short_budget.devices[1].budget_bytes -= 1;
            const LoadMemoryEstimate fails_short = estimate_artifact_load(
                pp_uneven, weighted_nano, short_budget, true, {2 * kMiB, 2 * kMiB});
            expect(!fails_short.fits,
                   "Mistral 5 uneven pipeline rejects a GPU 1 budget one byte short of its peak");

            // Opaque object IDs with identical bindings produce identical stage placement and
            // per-device estimates (12 MiB pools, 5 GiB and 10 GiB GPU budgets).
            const auto opaque_nano = make_bound_nano(true);
            EngineOptions pp_asym  = pp_uneven;
            pp_asym.kv_page_budget_mib = 12;
            EngineMemoryBudget asym_budget;
            asym_budget.devices = {
                {.device = 0, .budget_bytes = 5 * kGiB},
                {.device = 1, .budget_bytes = 10 * kGiB},
            };
            const LoadMemoryEstimate named_est = estimate_artifact_load(
                pp_asym, weighted_nano, asym_budget, true, {2 * kMiB, 2 * kMiB});
            const LoadMemoryEstimate opaque_est = estimate_artifact_load(
                pp_asym, opaque_nano, asym_budget, true, {2 * kMiB, 2 * kMiB});
            expect(named_est.devices.size() == 2 && opaque_est.devices.size() == 2 &&
                       named_est.devices[0].weights_bytes == opaque_est.devices[0].weights_bytes &&
                       named_est.devices[1].weights_bytes == opaque_est.devices[1].weights_bytes &&
                       named_est.devices[0].kv_cache_bytes == opaque_est.devices[0].kv_cache_bytes &&
                       named_est.devices[1].kv_cache_bytes == opaque_est.devices[1].kv_cache_bytes &&
                       named_est.devices[0].recurrent_state_bytes ==
                           opaque_est.devices[0].recurrent_state_bytes &&
                       named_est.devices[1].recurrent_state_bytes ==
                           opaque_est.devices[1].recurrent_state_bytes &&
                       named_est.devices[0].peak_bytes == opaque_est.devices[0].peak_bytes &&
                       named_est.devices[1].peak_bytes == opaque_est.devices[1].peak_bytes &&
                       named_est.devices[0].weights_bytes < named_est.devices[1].weights_bytes,
                   "Mistral 5 automatic pipeline placement and estimates are invariant to opaque "
                   "tensor object IDs");

            // Loader vs estimator stage-boundary parity across 5..12 GiB on GPU 0 (GPU 1 = 10 GiB)
            // with 1 lookup draft and no MTP (4 state copies, not 18).
            {
                EngineOptions pp_lookup               = base;
                pp_lookup.devices                     = {0, 1};
                pp_lookup.tensor_parallel             = false;
                pp_lookup.max_context                 = 1792;
                pp_lookup.speculative.backend         = SpeculativeBackend::None;
                pp_lookup.speculative.lookup_ngram    = 8;
                pp_lookup.speculative.lookup_draft_tokens = 1;
                pp_lookup.kv_page_budget_mib          = 12;

                const std::string_view pat =
                    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
                const std::uint64_t state_stride =
                    24ULL * 128ULL * 64ULL * 4ULL +
                    3ULL * ((1ULL + 3ULL) * 24ULL * 128ULL + 3ULL * 24ULL * 64ULL) * 2ULL;
                const std::uint64_t trail_rows =
                    ninfer::runtime::mistral5_verification_trail_rows(1U, 1U, 0U);
                const std::uint64_t loader_states = 1ULL * 2ULL + 1ULL + trail_rows; // 4
                const auto held_no_mtp = [](std::string_view name) {
                    return name.starts_with("text/") && !name.ends_with("/experts/w1") &&
                           !name.ends_with("/experts/w2");
                };
                const auto loader_costs = ninfer::models::mistral5::build_mistral5_stage_costs(
                    weighted_nano, pat, held_no_mtp, false, 0ULL, loader_states * state_stride);
                const std::uint64_t least_ws = 1313865728ULL;
                const std::uint64_t stage_ws =
                    (1ULL << 30) + 4ULL * (least_ws - (1ULL << 30)) + 2ULL * 8192ULL * 3ULL * 3072ULL * 4ULL;
                const std::array<std::uint64_t, 2> workspaces = {stage_ws, least_ws};
                ninfer::models::mistral5::StagePoolConstraint pool_c;
                pool_c.kv_page_budget_bytes = 12 * kMiB;
                pool_c.attention_row_bytes  = 656ULL;
                pool_c.mtp_row_bytes        = 0ULL;
                pool_c.max_context          = 1792ULL;
                pool_c.granules             = {2 * kMiB, 2 * kMiB};

                for (std::uint64_t g0_gib = 5; g0_gib <= 12; ++g0_gib) {
                    EngineMemoryBudget b;
                    b.devices = {
                        {.device = 0, .budget_bytes = g0_gib * kGiB},
                        {.device = 1, .budget_bytes = 10 * kGiB},
                    };
                    const LoadMemoryEstimate est = estimate_artifact_load(
                        pp_lookup, weighted_nano, b, true, {2 * kMiB, 2 * kMiB});
                    const std::array<std::uint64_t, 2> free_b = {g0_gib * kGiB, 10 * kGiB};
                    const auto loader_plan = ninfer::models::mistral5::plan_mistral5_stages(
                        pat, loader_costs.layers, loader_costs.first_weight_bytes, 12 * kMiB,
                        workspaces, free_b, pool_c);
                    expect(loader_plan.has_value(), "loader planner finds a split for 5..12 GiB");
                    std::uint64_t expected_w0 = loader_costs.first_weight_bytes;
                    std::uint64_t expected_w1 = 0;
                    for (std::size_t idx = 0; idx < loader_costs.layers.size(); ++idx) {
                        if (idx < loader_plan->stage_layers(0)) {
                            expected_w0 += loader_costs.layers[idx].weight_bytes;
                        } else {
                            expected_w1 += loader_costs.layers[idx].weight_bytes;
                        }
                    }
                    expect(est.devices[0].weights_bytes == expected_w0 &&
                               est.devices[1].weights_bytes == expected_w1,
                           "Mistral 5 admission weights match loader stage placement for 1 lookup "
                           "draft across 5..12 GiB GPU 0 budgets");
                }
            }

            // Proposal head selection: requires a full-domain proposal declaration on the text
            // component; --full-draft-head (ProposalHead::Full) omits proposal/head weights on GPU
            // 0, and omitting the proposal declaration also skips proposal/head under Auto.
            {
                artifact::Directory with_prop_undeclared = weighted_nano;
                artifact::TensorObject prop_obj;
                prop_obj.id     = "proposal/head";
                prop_obj.format = "bf16";
                prop_obj.bytes  = 432 * kMiB;
                const std::size_t prop_idx = with_prop_undeclared.objects.size();
                with_prop_undeclared.objects.push_back(std::move(prop_obj));
                artifact::Binding prop_bind;
                prop_bind.parts.push_back(artifact::Part{.object = artifact::ObjectHandle{prop_idx}});
                with_prop_undeclared.bindings["proposal/head"] = std::move(prop_bind);

                artifact::Directory with_prop_declared = with_prop_undeclared;
                with_prop_declared.components["text"].proposal =
                    artifact::Proposal{.indexed = false, .rows = 0};

                EngineOptions pp_prop_auto = pp_19_25;
                pp_prop_auto.speculative.proposal_head = ProposalHead::Auto;
                EngineOptions pp_prop_full = pp_19_25;
                pp_prop_full.speculative.proposal_head = ProposalHead::Full;

                const LoadMemoryEstimate est_decl_auto = estimate_artifact_load(
                    pp_prop_auto, with_prop_declared, std::nullopt, true, {2 * kMiB, 2 * kMiB});
                const LoadMemoryEstimate est_decl_full = estimate_artifact_load(
                    pp_prop_full, with_prop_declared, std::nullopt, true, {2 * kMiB, 2 * kMiB});
                expect(est_decl_auto.devices[0].weights_bytes ==
                           est_decl_full.devices[0].weights_bytes + 432 * kMiB &&
                           est_decl_auto.devices[1].weights_bytes ==
                               est_decl_full.devices[1].weights_bytes,
                       "Mistral 5 pipeline includes declared proposal/head under Auto and omits "
                       "it under ProposalHead::Full");

                const LoadMemoryEstimate est_undecl_auto = estimate_artifact_load(
                    pp_prop_auto, with_prop_undeclared, std::nullopt, true, {2 * kMiB, 2 * kMiB});
                expect(est_undecl_auto.devices[0].weights_bytes ==
                           est_decl_full.devices[0].weights_bytes &&
                           est_undecl_auto.devices[1].weights_bytes ==
                               est_decl_full.devices[1].weights_bytes,
                       "Mistral 5 pipeline omits undeclared proposal/head even under Auto");
            }

            // Vision buffers (resident and streamed) are included in rank-0 fixed cost when
            // selecting the automatic pipeline stage boundary, matching the loader.
            {
                artifact::Directory with_vis = weighted_nano;
                auto bind_vis = [&](const std::string& param, std::uint64_t bytes) {
                    artifact::TensorObject obj;
                    obj.id     = param;
                    obj.format = "bf16";
                    obj.bytes  = bytes;
                    const std::size_t idx = with_vis.objects.size();
                    with_vis.objects.push_back(std::move(obj));
                    artifact::Binding b;
                    b.parts.push_back(artifact::Part{.object = artifact::ObjectHandle{idx}});
                    with_vis.bindings[param] = std::move(b);
                };
                bind_vis("vision/vision_encoder/transformer/layers/0/q", 64 * kMiB);
                bind_vis("vision/vision_encoder/transformer/layers/1/q", 64 * kMiB);

                const std::string_view pat =
                    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
                const std::uint64_t state_stride =
                    24ULL * 128ULL * 64ULL * 4ULL +
                    3ULL * ((1ULL + 3ULL) * 24ULL * 128ULL + 3ULL * 24ULL * 64ULL) * 2ULL;
                const std::uint64_t loader_states = 4ULL;
                const std::uint64_t least_ws      = 1313865728ULL;
                const std::uint64_t stage_ws =
                    (1ULL << 30) + 4ULL * (least_ws - (1ULL << 30)) +
                    2ULL * 8192ULL * 3ULL * 3072ULL * 4ULL;
                const std::array<std::uint64_t, 2> workspaces = {stage_ws, least_ws};
                ninfer::models::mistral5::StagePoolConstraint pool_c;
                pool_c.kv_page_budget_bytes = 12 * kMiB;
                pool_c.attention_row_bytes  = 656ULL;
                pool_c.mtp_row_bytes        = 0ULL;
                pool_c.max_context          = 1792ULL;
                pool_c.granules             = {2 * kMiB, 2 * kMiB};

                for (const bool streamed : {false, true}) {
                    EngineOptions pp_vis               = base;
                    pp_vis.devices                     = {0, 1};
                    pp_vis.tensor_parallel             = false;
                    pp_vis.max_context                 = 1792;
                    pp_vis.enable_vision               = true;
                    pp_vis.vision_residency =
                        streamed ? VisionResidency::Overlay : VisionResidency::Resident;
                    pp_vis.speculative.backend             = SpeculativeBackend::None;
                    pp_vis.speculative.lookup_ngram        = 8;
                    pp_vis.speculative.lookup_draft_tokens = 1;
                    pp_vis.kv_page_budget_mib              = 12;

                    const auto held_vis = [&](std::string_view name) {
                        if (name.starts_with("vision/")) {
                            return !(streamed &&
                                     name.starts_with("vision/vision_encoder/transformer/layers/"));
                        }
                        return name.starts_with("text/") && !name.ends_with("/experts/w1") &&
                               !name.ends_with("/experts/w2");
                    };
                    const auto loader_costs = ninfer::models::mistral5::build_mistral5_stage_costs(
                        with_vis, pat, held_vis, false, 0ULL, loader_states * state_stride);
                    const std::uint64_t vis_buf =
                        ninfer::models::mistral5::mistral5_vision_buffer_bytes(
                            with_vis, true, streamed, false, 1792U, 1792U, 0U, 1U, 3072ULL);

                    for (const std::uint64_t g0_gib : {6ULL, 7ULL, 8ULL, 10ULL, 11ULL}) {
                        EngineMemoryBudget b;
                        b.devices = {
                            {.device = 0, .budget_bytes = g0_gib * kGiB},
                            {.device = 1, .budget_bytes = 10 * kGiB},
                        };
                        const LoadMemoryEstimate est = estimate_artifact_load(
                            pp_vis, with_vis, b, true, {2 * kMiB, 2 * kMiB});
                        const std::array<std::uint64_t, 2> free_b = {g0_gib * kGiB, 10 * kGiB};
                        const auto loader_plan = ninfer::models::mistral5::plan_mistral5_stages(
                            pat, loader_costs.layers, loader_costs.first_weight_bytes + vis_buf,
                            12 * kMiB, workspaces, free_b, pool_c);
                        expect(loader_plan.has_value(),
                               "loader planner finds a split with vision buffers");
                        std::uint64_t expected_w0 = loader_costs.first_weight_bytes;
                        std::uint64_t expected_w1 = 0;
                        for (std::size_t idx = 0; idx < loader_costs.layers.size(); ++idx) {
                            if (idx < loader_plan->stage_layers(0)) {
                                expected_w0 += loader_costs.layers[idx].weight_bytes;
                            } else {
                                expected_w1 += loader_costs.layers[idx].weight_bytes;
                            }
                        }
                        expect(est.devices[0].weights_bytes == expected_w0 &&
                                   est.devices[1].weights_bytes == expected_w1,
                               "Mistral 5 admission matches loader stage boundary with resident "
                               "and streamed vision buffers");
                    }
                }

                // Fixed 19/25 split: GPU 0 steady and peak totals must include vision buffers
                // (234.5 MiB for resident, 362.5 MiB for streamed) and reject 1 byte short.
                EngineOptions pp_vis_fixed               = base;
                pp_vis_fixed.devices                     = {0, 1};
                pp_vis_fixed.tensor_parallel             = false;
                pp_vis_fixed.stage_layers                = {19, 25};
                pp_vis_fixed.max_context                 = 1792;
                pp_vis_fixed.cuda_graph_mode             = CudaGraphMode::Off;
                pp_vis_fixed.speculative.backend         = SpeculativeBackend::None;
                pp_vis_fixed.speculative.lookup_ngram    = 8;
                pp_vis_fixed.speculative.lookup_draft_tokens = 1;
                pp_vis_fixed.kv_page_budget_mib          = 12;

                EngineOptions pp_vis_off      = pp_vis_fixed;
                pp_vis_off.enable_vision      = false;
                EngineOptions pp_vis_res      = pp_vis_fixed;
                pp_vis_res.enable_vision      = true;
                pp_vis_res.vision_residency   = VisionResidency::Resident;
                EngineOptions pp_vis_stream   = pp_vis_fixed;
                pp_vis_stream.enable_vision   = true;
                pp_vis_stream.vision_residency = VisionResidency::Overlay;

                const LoadMemoryEstimate est_off = estimate_artifact_load(
                    pp_vis_off, with_vis, std::nullopt, true, {2 * kMiB, 2 * kMiB});
                const LoadMemoryEstimate est_res = estimate_artifact_load(
                    pp_vis_res, with_vis, std::nullopt, true, {2 * kMiB, 2 * kMiB});
                const LoadMemoryEstimate est_str = estimate_artifact_load(
                    pp_vis_stream, with_vis, std::nullopt, true, {2 * kMiB, 2 * kMiB});

                const std::uint64_t expected_res_buf =
                    (224ULL * kMiB) + (1792ULL * 3072ULL * 2ULL); // 234.5 MiB
                const std::uint64_t expected_str_buf =
                    expected_res_buf + (128ULL * kMiB); // 362.5 MiB
                expect(est_res.devices[0].peak_bytes ==
                           est_off.devices[0].peak_bytes + 128 * kMiB + expected_res_buf &&
                           est_res.devices[0].steady_bytes ==
                               est_off.devices[0].steady_bytes + 128 * kMiB + expected_res_buf,
                       "Mistral 5 resident vision adds weights + 234.5 MiB buffers to GPU 0 "
                       "steady and peak");
                expect(est_str.devices[0].peak_bytes ==
                           est_off.devices[0].peak_bytes + expected_str_buf &&
                           est_str.devices[0].steady_bytes ==
                               est_off.devices[0].steady_bytes + expected_str_buf,
                       "Mistral 5 streamed vision adds 362.5 MiB buffers+window to GPU 0 steady "
                       "and peak");

                for (const auto& [opts, ref_est] :
                     std::array<std::pair<EngineOptions, LoadMemoryEstimate>, 2>{
                         {{pp_vis_res, est_res}, {pp_vis_stream, est_str}}}) {
                    EngineMemoryBudget ok_b;
                    ok_b.devices = {
                        {.device = 0, .budget_bytes = ref_est.devices[0].peak_bytes},
                        {.device = 1, .budget_bytes = ref_est.devices[1].peak_bytes + 4 * kGiB},
                    };
                    expect(estimate_artifact_load(opts, with_vis, ok_b, true, {2 * kMiB, 2 * kMiB})
                               .fits,
                           "Mistral 5 vision fixed split fits at exact GPU 0 peak");
                    EngineMemoryBudget short_b = ok_b;
                    short_b.devices[0].budget_bytes -= 1;
                    expect(!estimate_artifact_load(opts, with_vis, short_b, true,
                                                   {2 * kMiB, 2 * kMiB})
                                .fits,
                           "Mistral 5 vision fixed split rejects GPU 0 budget 1 byte short");
                }

                // Vision + MTP adds prompt_chunk * hidden * 2 bytes (image_input) to GPU 0
                // workspace, scaling down when --prefill-chunk is smaller than max_context.
                for (const std::uint32_t chunk_opt : {0U, 512U}) {
                    const std::uint64_t eff_chunk = chunk_opt ? chunk_opt : 1792U;
                    const std::uint64_t img_in    = eff_chunk * 3072ULL * 2ULL;

                    EngineOptions mtp_base             = pp_vis_fixed;
                    mtp_base.prefill_chunk             = chunk_opt;
                    mtp_base.speculative.backend       = SpeculativeBackend::Mtp;
                    mtp_base.speculative.draft_tokens  = 2;
                    mtp_base.speculative.lookup_ngram  = 0;
                    mtp_base.speculative.lookup_draft_tokens = 0;

                    EngineOptions mtp_off      = mtp_base;
                    mtp_off.enable_vision      = false;
                    EngineOptions mtp_res      = mtp_base;
                    mtp_res.enable_vision      = true;
                    mtp_res.vision_residency   = VisionResidency::Resident;
                    EngineOptions mtp_str      = mtp_base;
                    mtp_str.enable_vision      = true;
                    mtp_str.vision_residency   = VisionResidency::Overlay;

                    const LoadMemoryEstimate e_off = estimate_artifact_load(
                        mtp_off, with_vis, std::nullopt, true, {2 * kMiB, 2 * kMiB});
                    const LoadMemoryEstimate e_res = estimate_artifact_load(
                        mtp_res, with_vis, std::nullopt, true, {2 * kMiB, 2 * kMiB});
                    const LoadMemoryEstimate e_str = estimate_artifact_load(
                        mtp_str, with_vis, std::nullopt, true, {2 * kMiB, 2 * kMiB});

                    expect(e_res.devices[0].workspace_bytes ==
                               e_off.devices[0].workspace_bytes + expected_res_buf + img_in &&
                               e_res.devices[0].peak_bytes ==
                                   e_off.devices[0].peak_bytes + 128 * kMiB + expected_res_buf +
                                       img_in,
                           "Mistral 5 resident vision + MTP includes prompt-chunk image_input on "
                           "GPU 0");
                    expect(e_str.devices[0].workspace_bytes ==
                               e_off.devices[0].workspace_bytes + expected_str_buf + img_in &&
                               e_str.devices[0].peak_bytes ==
                                   e_off.devices[0].peak_bytes + expected_str_buf + img_in,
                           "Mistral 5 streamed vision + MTP includes prompt-chunk image_input on "
                           "GPU 0");
                }
            }

            // Multi-model sizing with host experts and no KV page pool: unset expert_cache_bytes
            // resolves to explicit 0 so both produce identical per-device estimates.
            {
                EngineOptions pp_auto_cache               = base;
                pp_auto_cache.devices                     = {0, 1};
                pp_auto_cache.tensor_parallel             = false;
                pp_auto_cache.max_context                 = 131072;
                pp_auto_cache.max_concurrency             = 4;
                pp_auto_cache.expert_residency            = ExpertResidency::Host;
                pp_auto_cache.speculative.backend         = SpeculativeBackend::None;
                pp_auto_cache.speculative.lookup_ngram    = 8;
                pp_auto_cache.speculative.lookup_draft_tokens = 1;
                pp_auto_cache.kv_page_budget_mib          = 0;

                EngineOptions pp_zero_cache      = pp_auto_cache;
                pp_zero_cache.expert_cache_bytes = 0ULL;

                EngineMemoryBudget mm_budget;
                mm_budget.multi_model_sizing = true;
                mm_budget.devices = {
                    {.device = 0, .budget_bytes = 5 * kGiB},
                    {.device = 1, .budget_bytes = 10 * kGiB},
                };
                const LoadMemoryEstimate est_auto_cache = estimate_artifact_load(
                    pp_auto_cache, weighted_nano, mm_budget, true, {2 * kMiB, 2 * kMiB});
                const LoadMemoryEstimate est_zero_cache = estimate_artifact_load(
                    pp_zero_cache, weighted_nano, mm_budget, true, {2 * kMiB, 2 * kMiB});
                expect(est_auto_cache.devices.size() == 2 && est_zero_cache.devices.size() == 2 &&
                           est_auto_cache.devices[0].weights_bytes ==
                               est_zero_cache.devices[0].weights_bytes &&
                           est_auto_cache.devices[1].weights_bytes ==
                               est_zero_cache.devices[1].weights_bytes &&
                           est_auto_cache.devices[0].kv_cache_bytes ==
                               est_zero_cache.devices[0].kv_cache_bytes &&
                           est_auto_cache.devices[1].kv_cache_bytes ==
                               est_zero_cache.devices[1].kv_cache_bytes &&
                           est_auto_cache.devices[0].recurrent_state_bytes ==
                               est_zero_cache.devices[0].recurrent_state_bytes &&
                           est_auto_cache.devices[1].recurrent_state_bytes ==
                               est_zero_cache.devices[1].recurrent_state_bytes &&
                           est_auto_cache.devices[0].peak_bytes ==
                               est_zero_cache.devices[0].peak_bytes &&
                           est_auto_cache.devices[1].peak_bytes ==
                               est_zero_cache.devices[1].peak_bytes,
                       "Mistral 5 unset expert_cache_bytes matches explicit 0 under multi-model "
                       "sizing");
            }
        }

        // Mixed VMM across GPUs ({2 MiB, 0}): GPU 1 lacking VMM must NOT block tensor-parallel
        // --kv-page-budget (where only GPU 0 owns a pool), but MUST block pipeline mode.
        {
            const LoadMemoryEstimate tp_mixed = estimate_artifact_load(
                tp2, nano_dir, std::nullopt, false, {2 * kMiB, 0});
            expect(tp_mixed.devices.size() == 2 &&
                       tp_mixed.devices[0].kv_cache_bytes == 12 * kMiB &&
                       tp_mixed.devices[1].kv_cache_bytes == 0,
                   "Mistral 5 tensor parallelism allows --kv-page-budget when only GPU 0 has VMM");

            bool threw_pp_mixed = false;
            try {
                (void)estimate_artifact_load(pp2, nano_dir, std::nullopt, false, {2 * kMiB, 0});
            } catch (const std::invalid_argument&) { threw_pp_mixed = true; }
            expect(threw_pp_mixed,
                   "Mistral 5 pipeline rejects --kv-page-budget when GPU 1 lacks VMM");

            bool threw_tp_gpu0_no_vmm = false;
            try {
                (void)estimate_artifact_load(tp2, nano_dir, std::nullopt, false, {0, 2 * kMiB});
            } catch (const std::invalid_argument&) { threw_tp_gpu0_no_vmm = true; }
            expect(threw_tp_gpu0_no_vmm,
                   "Mistral 5 tensor parallelism rejects --kv-page-budget when GPU 0 lacks VMM");
        }
    }

    // Qwen4 STQ experts qualify for wide_columns_exact like GGUF experts.
    {
        auto make_qwen4_with_format = [&](const std::string& format) {
            artifact::Directory dir;
            artifact::Component text;
            text.config = artifact::Json{
                {"architectures", artifact::Json::array({"Qwen4ExpForCausalLM"})},
                {"num_hidden_layers", 4},
                {"full_attention_interval", 4},
                {"num_key_value_heads", 2},
                {"num_attention_heads", 16},
                {"head_dim", 128},
                {"hidden_size", 2048},
            };
            dir.components["text"] = text;
            add_tensor(dir, "text/layers/0/moe/experts/0/gate_up", format, 512 * kMiB);
            return dir;
        };
        EngineOptions opts;
        opts.device                = 0;
        opts.max_context           = 16384;
        opts.max_concurrency       = 1;
        opts.expert_residency      = ExpertResidency::Device;
        opts.kv_resident_positions = 8192;
        const LoadMemoryEstimate bf16_est =
            estimate_artifact_load(opts, make_qwen4_with_format("bf16"));
        const LoadMemoryEstimate stq_est =
            estimate_artifact_load(opts, make_qwen4_with_format("stq3_row_bf16"));
        expect(bf16_est.host.pinned_buffer_bytes > 0 && stq_est.host.pinned_buffer_bytes == 0,
               "STQ Qwen4 experts stay eligible for streamed KV wide_columns_exact");
    }

    // Partial lazy pinning: build_unload_transition counts host_kv_pinned_bytes when present.
    {
        MemorySummary mem;
        mem.device                 = 0;
        mem.host_kv_capacity_bytes = 8 * kGiB;
        mem.host_kv_pinned_bytes   = 2 * kGiB;
        ResidencyStatus res;
        const auto unload = build_unload_transition(mem, res, 0, 0, std::nullopt);
        expect(unload.source_ram_bytes == 2 * kGiB && unload.source_pinned_bytes == 2 * kGiB,
               "build_unload_transition uses actually pinned host_kv_pinned_bytes");
    }

    // Split Qwen3.5 host cache limits (host_limits): use the hybrid slab calculation for zero
    // capacity, KV limits above 8 GiB, and mixed limits with partial slabs, checking exact fits
    // and 1-byte shortages for RAM and pinned memory separately on both dense and MoE Qwen3.5.
    {
        for (const char* arch : {"Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM"}) {
            // 32 layers with full_attention_interval=4 -> 8 full + 24 linear layers.
            // Full KV slab: 8 * 2 * (256 * 64 * 2 * 4) = 2 MiB exact.
            // State image: 24 * (1536 * 3 * 2 + 128 * 128 * 8 * 4) + 2048 * 2 ~= 12.22 MiB
            // -> 7 slabs of 2 MiB each (matching test_context_cache_defaults.cpp).
            artifact::Directory dir;
            artifact::Component text;
            text.config = artifact::Json{
                {"architectures", artifact::Json::array({arch})},
                {"num_hidden_layers", 32},
                {"full_attention_interval", 4},
                {"num_key_value_heads", 4},
                {"num_attention_heads", 16},
                {"head_dim", 256},
                {"hidden_size", 2048},
                {"linear_num_value_heads", 8},
                {"linear_num_key_heads", 4},
                {"linear_key_head_dim", 128},
                {"linear_value_head_dim", 128},
                {"linear_conv_kernel_dim", 4},
            };
            dir.components["text"] = text;
            add_tensor(dir, "text/layers/0/self_attn/q_proj", "bf16", 512 * kMiB);

            EngineOptions base;
            base.device                = 0;
            base.max_context           = 4096;
            base.max_concurrency       = 1;
            base.context_cache.enabled = true;
            base.context_cache.mode    = ContextCacheMode::Hybrid;

            auto check_fit_and_one_byte_short = [&](const EngineOptions& opts,
                                                    std::uint64_t expected_kv,
                                                    const char* label) {
                const LoadMemoryEstimate probe = estimate_artifact_load(opts, dir);
                expect(probe.host.kv_cache_bytes == expected_kv, label);

                EngineMemoryBudget exact_ram;
                exact_ram.devices        = {{.device = 0, .budget_bytes = 16 * kGiB}};
                exact_ram.host_ram_bytes = probe.host.peak_ram_bytes;
                expect(estimate_artifact_load(opts, dir, exact_ram).fits,
                       (std::string(label) + " exact RAM fits").c_str());

                if (probe.host.peak_ram_bytes > 0) {
                    EngineMemoryBudget short_ram = exact_ram;
                    short_ram.host_ram_bytes     = probe.host.peak_ram_bytes - 1ULL;
                    expect(!estimate_artifact_load(opts, dir, short_ram).fits,
                           (std::string(label) + " 1-byte short RAM rejected").c_str());
                }

                EngineMemoryBudget exact_pin;
                exact_pin.devices           = {{.device = 0, .budget_bytes = 16 * kGiB}};
                exact_pin.host_pinned_bytes = probe.host.peak_pinned_bytes;
                expect(estimate_artifact_load(opts, dir, exact_pin).fits,
                       (std::string(label) + " exact pinned fits").c_str());

                if (probe.host.peak_pinned_bytes > 0) {
                    EngineMemoryBudget short_pin = exact_pin;
                    short_pin.host_pinned_bytes  = probe.host.peak_pinned_bytes - 1ULL;
                    expect(!estimate_artifact_load(opts, dir, short_pin).fits,
                           (std::string(label) + " 1-byte short pinned rejected").c_str());
                }
            };

            // 1) Zero capacity: --host-state-slots 0 --host-kv-mib 0 -> 0 bytes (not 8 GiB).
            EngineOptions zero_opts          = base;
            zero_opts.context_cache.host_limits = ContextCacheOptions::HostLimits{0U, 0ULL};
            check_fit_and_one_byte_short(zero_opts, 0ULL,
                                         "Qwen3.5 split host limits (0 images, 0 KV) -> 0 bytes");

            // 2) KV limit above 8 GiB: --host-state-slots 0 --host-kv-mib 16384 -> 16 GiB.
            EngineOptions big_kv_opts = base;
            big_kv_opts.context_cache.host_limits =
                ContextCacheOptions::HostLimits{0U, 16ULL * kGiB};
            check_fit_and_one_byte_short(big_kv_opts, 16ULL * kGiB,
                                         "Qwen3.5 split host limits (0 images, 16 GiB KV)");

            // 3) Mixed limit with partial slab: 3 images * 7 slabs + floor(5 MiB / 2 MiB) = 23
            // slabs = 46 MiB.
            EngineOptions mixed_opts = base;
            mixed_opts.context_cache.host_limits =
                ContextCacheOptions::HostLimits{3U, 5ULL * kMiB};
            check_fit_and_one_byte_short(mixed_opts, 46ULL * kMiB,
                                         "Qwen3.5 split host limits (3 images, 5 MiB KV -> 46 MiB)");
        }
    }

    // Looped Qwen3.5 visit counts (embedded and external adapters, 1 vs 3 passes, pass overrides)
    // and drafter local K/V state (DFlash2 exact & padded windows, DSpine ring capacity).
    {
        auto write_minimal_v3 = [](const std::filesystem::path& path,
                                   const artifact::Json& component_configs) {
            std::filesystem::create_directories(path.parent_path());
            constexpr std::uint64_t kPayloadBytes = 256;
            artifact::Json components             = artifact::Json::object();
            for (const auto& [name, cfg] : component_configs.items()) {
                components[name] = {{"config", cfg}};
            }
            const artifact::Json objects = artifact::Json::array({{
                {"id", "w"},
                {"kind", "tensor"},
                {"shape", {1, 128}},
                {"format", "bf16"},
                {"layout", "row_major"},
                {"offset", 0},
                {"bytes", kPayloadBytes},
            }});
            const artifact::Json root = {
                {"components", std::move(components)},
                {"objects", objects},
                {"bindings", artifact::Json::object()},
                {"uses", artifact::Json::array()},
                {"files",
                 artifact::Json::array({{{"path", nullptr}, {"payload_bytes", kPayloadBytes}}})}};
            const std::string text = root.dump();
            std::vector<char> header(artifact::kHeaderBytes, 0);
            for (std::size_t i = 0; i < 8; ++i) {
                header[i] = static_cast<char>(artifact::kEntryMagic[i]);
            }
            for (unsigned i = 0; i < 8; ++i) {
                header[8 + i] = static_cast<char>((text.size() >> (8 * i)) & 255);
            }
            header[16]                 = 0x5a;
            const std::size_t position = header.size() + text.size();
            const std::size_t aligned =
                (position + artifact::kPayloadAlignment - 1) / artifact::kPayloadAlignment *
                artifact::kPayloadAlignment;
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out.write(header.data(), static_cast<std::streamsize>(header.size()));
            out.write(text.data(), static_cast<std::streamsize>(text.size()));
            const std::vector<char> pad(aligned - position + kPayloadBytes, 0);
            out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
        };

        auto make_64layer_qwen35 = [&]() {
            artifact::Directory dir;
            artifact::Component text;
            text.config = artifact::Json{
                {"architectures", artifact::Json::array({"Qwen3_5ForCausalLM"})},
                {"num_hidden_layers", 64},
                {"full_attention_interval", 4},
                {"num_key_value_heads", 4},
                {"num_attention_heads", 32},
                {"head_dim", 256},
                {"hidden_size", 5120},
                {"linear_num_key_heads", 16},
                {"linear_num_value_heads", 48},
                {"linear_key_head_dim", 128},
                {"linear_value_head_dim", 128},
                {"linear_conv_kernel_dim", 4},
            };
            dir.components["text"] = text;
            add_tensor(dir, "text/layers/0/self_attn/q_proj", "bf16", 512 * kMiB);
            return dir;
        };

        auto check_exact_and_short = [&](const artifact::Directory& dir, const EngineOptions& opts,
                                         std::uint64_t expected_kv, const char* label) {
            const LoadMemoryEstimate probe = estimate_artifact_load(opts, dir);
            expect(probe.host.kv_cache_bytes == expected_kv, label);

            EngineMemoryBudget exact_ram;
            exact_ram.devices        = {{.device = 0, .budget_bytes = 24 * kGiB}};
            exact_ram.host_ram_bytes = probe.host.peak_ram_bytes;
            expect(estimate_artifact_load(opts, dir, exact_ram).fits,
                   (std::string(label) + " exact RAM fits").c_str());
            EngineMemoryBudget short_ram = exact_ram;
            short_ram.host_ram_bytes     = probe.host.peak_ram_bytes - 1ULL;
            expect(!estimate_artifact_load(opts, dir, short_ram).fits,
                   (std::string(label) + " 1-byte short RAM rejected").c_str());

            EngineMemoryBudget exact_pin;
            exact_pin.devices           = {{.device = 0, .budget_bytes = 24 * kGiB}};
            exact_pin.host_pinned_bytes = probe.host.peak_pinned_bytes;
            expect(estimate_artifact_load(opts, dir, exact_pin).fits,
                   (std::string(label) + " exact pinned fits").c_str());
            EngineMemoryBudget short_pin = exact_pin;
            short_pin.host_pinned_bytes  = probe.host.peak_pinned_bytes - 1ULL;
            expect(!estimate_artifact_load(opts, dir, short_pin).fits,
                   (std::string(label) + " 1-byte short pinned rejected").c_str());
        };

        EngineOptions split3;
        split3.device                    = 0;
        split3.max_context               = 4096;
        split3.max_concurrency           = 1;
        split3.context_cache.enabled     = true;
        split3.context_cache.mode        = ContextCacheMode::Hybrid;
        split3.context_cache.host_limits = ContextCacheOptions::HostLimits{3U, 0ULL};

        // Base 64-layer model: 16 full layers -> 4 MiB slab, 48 linear -> 37 slabs/image -> 444 MiB.
        const artifact::Directory base_dir = make_64layer_qwen35();
        check_exact_and_short(base_dir, split3, 444ULL * kMiB,
                              "64-layer Qwen3.5 base (3 images, 0 KV) -> 444 MiB");

        // Embedded loop adapter: 3 passes over layers 24..39 -> 24 full (6 MiB slab), 72 linear
        // (37 slabs/image) -> 3 * 37 * 6 MiB = 666 MiB.
        artifact::Directory emb_loop_dir = make_64layer_qwen35();
        emb_loop_dir.components["loop"].config = artifact::Json{
            {"core_layers", artifact::Json::array({24, 40})},
            {"passes", 3},
        };
        check_exact_and_short(emb_loop_dir, split3, 666ULL * kMiB,
                              "embedded 3-pass loop adapter -> 666 MiB");

        // Pass override down to 1 pass -> 444 MiB.
        EngineOptions override_1 = split3;
        override_1.loop_depth.passes = 1;
        check_exact_and_short(emb_loop_dir, override_1, 444ULL * kMiB,
                              "embedded loop adapter overridden to 1 pass -> 444 MiB");

        // Embedded 1-pass adapter overridden up to 3 passes -> 666 MiB.
        artifact::Directory emb_loop1_dir = make_64layer_qwen35();
        emb_loop1_dir.components["loop"].config = artifact::Json{
            {"core_layers", artifact::Json::array({24, 40})},
            {"passes", 1},
        };
        EngineOptions override_3 = split3;
        override_3.loop_depth.passes = 3;
        check_exact_and_short(emb_loop1_dir, override_3, 666ULL * kMiB,
                              "embedded 1-pass adapter overridden to 3 passes -> 666 MiB");

        // External --loop-adapter file with 3 passes and 1-pass override.
        const std::filesystem::path tmp_root =
            std::filesystem::temp_directory_path() / "ninfer_test_loop_and_dspine";
        std::filesystem::remove_all(tmp_root);
        const std::filesystem::path ext_loop = tmp_root / "loop_adapter.ninfer";
        write_minimal_v3(ext_loop,
                         {{"loop",
                           {{"core_layers", artifact::Json::array({24, 40})}, {"passes", 3}}}});
        EngineOptions ext_loop_opts    = split3;
        ext_loop_opts.loop_depth.adapter = ext_loop;
        check_exact_and_short(base_dir, ext_loop_opts, 666ULL * kMiB,
                              "external 3-pass --loop-adapter -> 666 MiB");
        ext_loop_opts.loop_depth.passes = 1;
        check_exact_and_short(base_dir, ext_loop_opts, 444ULL * kMiB,
                              "external --loop-adapter overridden to 1 pass -> 444 MiB");

        // 5 local DFlash2 layers, window 1024, 8 heads dim 128 -> +20 MiB/image -> 42 slabs -> 504 MiB.
        auto make_dflash2_dir = [&](std::uint32_t window) {
            artifact::Directory d = make_64layer_qwen35();
            d.components["dflash2"].config = artifact::Json{
                {"num_hidden_layers", 5},
                {"num_key_value_heads", 8},
                {"head_dim", 128},
                {"sliding_window", window},
                {"layer_types",
                 artifact::Json::array({"sliding_attention", "sliding_attention",
                                        "sliding_attention", "sliding_attention",
                                        "sliding_attention"})},
            };
            return d;
        };
        EngineOptions dflash2_opts            = split3;
        dflash2_opts.speculative.backend      = SpeculativeBackend::DFlash2;
        dflash2_opts.speculative.draft_tokens = 16;
        check_exact_and_short(make_dflash2_dir(1024), dflash2_opts, 504ULL * kMiB,
                              "5 local DFlash2 layers (window 1024) -> 504 MiB");
        // Window needing 128-position padding: 1000 -> 1024 (504 MiB), 1025 -> 1152 (516 MiB).
        check_exact_and_short(make_dflash2_dir(1000), dflash2_opts, 504ULL * kMiB,
                              "5 local DFlash2 layers (window 1000 padded to 1024) -> 504 MiB");
        check_exact_and_short(make_dflash2_dir(1025), dflash2_opts, 516ULL * kMiB,
                              "5 local DFlash2 layers (window 1025 padded to 1152) -> 516 MiB");

        // DSpine standalone drafter: valid config matching models::dspine::read_config (sliding_window
        // 8192, block_size 16, 5 layers, 8 KV heads dim 128, target hidden 5120 / 64 layers).
        // At max_context=2000 -> ring_capacity=2048 (+40 MiB/image -> 47 slabs -> 564 MiB).
        // At max_context=4000 -> ring_capacity=4096 (+80 MiB/image -> 57 slabs -> 684 MiB).
        const std::filesystem::path ext_dspine = tmp_root / "dspine_drafter.ninfer";
        const artifact::Json valid_dspine_cfg  = {
            {"architectures", artifact::Json::array({"DSpineDraftModel"})},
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
             artifact::Json::array({"sliding_attention", "sliding_attention",
                                    "sliding_attention", "sliding_attention",
                                    "sliding_attention"})},
            {"dspine_config",
             {{"target_layer_ids", artifact::Json::array({0, 15, 31, 47, 63})},
              {"mask_token_id", 0},
              {"code_size", 256},
              {"rank", 64},
              {"head_top_k", 16},
              {"bridge_eps", 1e-6}}},
        };
        write_minimal_v3(ext_dspine, {{"dspine", valid_dspine_cfg}});
        EngineOptions dspine_opts           = split3;
        dspine_opts.speculative.backend     = SpeculativeBackend::DSpine;
        dspine_opts.speculative.draft_model = ext_dspine.string();
        dspine_opts.max_context             = 2000;
        check_exact_and_short(base_dir, dspine_opts, 564ULL * kMiB,
                              "DSpine external drafter (max_context 2000 -> ring 2048) -> 564 MiB");
        dspine_opts.max_context = 4000;
        check_exact_and_short(base_dir, dspine_opts, 684ULL * kMiB,
                              "DSpine external drafter (max_context 4000 -> ring 4096) -> 684 MiB");

        // Readable standalone DSpine file with an invalid configuration (missing architecture /
        // malformed schema) must be rejected by the estimator just as the loader rejects it.
        const std::filesystem::path bad_dspine = tmp_root / "dspine_invalid.ninfer";
        write_minimal_v3(bad_dspine, {{"dspine",
                                       {{"num_hidden_layers", 5},
                                        {"num_key_value_heads", 8},
                                        {"head_dim", 128},
                                        {"sliding_window", 8192},
                                        {"block_size", 16}}}});
        EngineOptions bad_dspine_opts           = dspine_opts;
        bad_dspine_opts.speculative.draft_model = bad_dspine.string();
        bool invalid_dspine_threw               = false;
        try {
            (void)estimate_artifact_load(bad_dspine_opts, base_dir);
        } catch (const std::exception&) { invalid_dspine_threw = true; }
        expect(invalid_dspine_threw,
               "readable DSpine file with invalid configuration must be rejected");

        // Missing external DSpine drafter must propagate a read error even if the target artifact
        // contains an embedded 'dspine' object (the loader always reads --draft-model).
        std::filesystem::remove(ext_dspine);
        artifact::Directory target_with_empty_dspine = base_dir;
        target_with_empty_dspine.components["dspine"].config = artifact::Json::object();
        bool missing_dspine_embedded_threw                   = false;
        try {
            (void)estimate_artifact_load(dspine_opts, target_with_empty_dspine);
        } catch (const std::exception&) { missing_dspine_embedded_threw = true; }
        expect(missing_dspine_embedded_threw,
               "missing external DSpine drafter must throw even when target has embedded dspine");

        bool missing_dspine_split_threw = false;
        try {
            (void)estimate_artifact_load(dspine_opts, base_dir);
        } catch (const std::exception&) { missing_dspine_split_threw = true; }
        expect(missing_dspine_split_threw,
               "missing external DSpine drafter must throw with split host limits");

        EngineOptions dspine_default_cache            = dspine_opts;
        dspine_default_cache.context_cache.host_limits.reset();
        bool missing_dspine_default_threw = false;
        try {
            (void)estimate_artifact_load(dspine_default_cache, base_dir);
        } catch (const std::exception&) { missing_dspine_default_threw = true; }
        expect(missing_dspine_default_threw,
               "missing external DSpine drafter must throw even with default host cache");

        // Missing external --loop-adapter must also propagate a read error.
        std::filesystem::remove(ext_loop);
        bool missing_loop_threw = false;
        try {
            (void)estimate_artifact_load(ext_loop_opts, base_dir);
        } catch (const std::exception&) { missing_loop_threw = true; }
        expect(missing_loop_threw, "missing external --loop-adapter must throw");

        // Inkling 2 DSpine validation uses visit count (48 visits for 24 stored layers with 12
        // core layers x 3 passes), independent of loop_kv mode; 48-visit drafter is accepted and
        // 24-layer drafter is rejected.
        {
            artifact::Directory inkling_dir;
            inkling_dir.components["text"].config = artifact::Json{
                {"architectures", artifact::Json::array({"Inkling2ForCausalLM"})},
                {"num_hidden_layers", 24},
                {"hidden_size", 2304},
                {"vocab_size", 201024},
                {"num_key_value_heads", 4},
                {"num_attention_heads", 16},
                {"head_dim", 128},
                {"loop",
                 {{"core_start", 6}, {"core_end", 18}, {"num_passes", 3}}},
            };
            add_tensor(inkling_dir, "text/layers/0/self_attn/q_proj", "bf16", 256 * kMiB);

            auto make_inkling_dspine = [&](std::uint32_t target_layers) {
                artifact::Json cfg = valid_dspine_cfg;
                cfg["hidden_size"]       = 2304;
                cfg["vocab_size"]        = 201024;
                cfg["num_target_layers"] = target_layers;
                cfg["dspine_config"]["target_layer_ids"] =
                    artifact::Json::array({0, 5, 11, 17, target_layers - 1});
                return cfg;
            };
            const std::filesystem::path ink_48 = tmp_root / "inkling_dspine_48.ninfer";
            const std::filesystem::path ink_24 = tmp_root / "inkling_dspine_24.ninfer";
            write_minimal_v3(ink_48, {{"dspine", make_inkling_dspine(48)}});
            write_minimal_v3(ink_24, {{"dspine", make_inkling_dspine(24)}});

            for (const LoopKvCache lkv : {LoopKvCache::PerPass, LoopKvCache::LastFull}) {
                EngineOptions ok_opts;
                ok_opts.device                  = 0;
                ok_opts.max_context             = 4096;
                ok_opts.max_concurrency         = 1;
                ok_opts.loop_kv                 = lkv;
                ok_opts.speculative.backend     = SpeculativeBackend::DSpine;
                ok_opts.speculative.draft_model = ink_48.string();
                const LoadMemoryEstimate ok_est = estimate_artifact_load(ok_opts, inkling_dir);
                expect(ok_est.architecture == "Inkling2ForCausalLM",
                       "Inkling 2 accepts 48-visit DSpine drafter");

                EngineOptions bad_opts           = ok_opts;
                bad_opts.speculative.draft_model = ink_24.string();
                bool rejected_24                 = false;
                try {
                    (void)estimate_artifact_load(bad_opts, inkling_dir);
                } catch (const std::invalid_argument&) { rejected_24 = true; }
                expect(rejected_24, "Inkling 2 rejects 24-layer DSpine drafter (needs 48 visits)");
            }
        }

        std::filesystem::remove_all(tmp_root);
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
    test_clamp_rank_free_bytes();
    test_upstream_merge_load_estimates();
    if (failures == 0) { std::cout << "memory budget and load estimate tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
