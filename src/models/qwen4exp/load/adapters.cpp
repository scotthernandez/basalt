// src/models/qwen4exp/load/adapters.cpp - the adapters of --adapter: read before any weight moves, so that a file the model
// cannot take, or a start that cannot serve one, is refused at once.
#include "context.hpp"

#include "basalt/adapter/cuts.hpp"
#include "../cli/kv_batch.hpp"
#include "basalt/core/cuda_cc.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/adapters.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"

namespace basalt::models::qwen4exp::generate {

int read_adapters(const Options& o, bool split_same, bool tensor, bool multi_gpu, core::ModelGeometry& g, basalt::adapter::Bank& bank) {
    if (o.adapters.empty()) return 0;
    // requests of several adapters run side by side in batch windows
    const char* off = tensor ? "--gpu-mode tensor does not take adapters"
                      : !cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident) ? "this --kv has no batch windows (fp16 in VRAM, int8, k8v5 and nvfp4 have)"
                                                                            : cli::batch_slots_off_reason(o.serve, o.batch, split_same, multi_gpu, o.kv, (int) o.kv_resident);
    if (off != nullptr) {
        basalt::log::error("basalt generate", "--adapter: %s", off);
        return 2;
    }
    std::string err;
    if (!bank.read(adapter_places(g), o.adapters, err)) {
        basalt::log::error("basalt generate", "--adapter: %s", err.c_str());
        return 2;
    }
    if (bank.experts()) {
        const auto& lay = kernels::cpu::expert_layout();
        const char* why = o.peer_devices.size() > 1 ? "factors for routed experts run on at most two cards in peer mode" : nullptr;
        for (const auto& f : lay.fmt)
            if (!lay.native || kernels::cpu::exl3_supported(f.gu_type) || kernels::cpu::stq_pair_supported(f.gu_type))
                why = "this file's experts are in a format that takes no factors for routed experts";
        for (const int d : o.peer_devices) {   // the kernels are this build's architecture's only
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess || !core::cuda_cc_is_ours(major, minor))
                why = "the peer card is of an older architecture, which takes no factors for routed experts";
        }
        if (why != nullptr) {
            basalt::log::error("basalt generate", "--adapter: %s", why);
            return 2;
        }
    }
    basalt::prefill::Prefill::set_adapted_experts(bank.experts());
    g.adapters = &bank;
    g.adapter_rank = std::max(1, bank.max_rank());
    return 0;
}

bool adapters_placed(const Context& context, std::string& err) {
    const basalt::adapter::Bank* bank = context.adapters;
    if (bank == nullptr) return true;
    const int64_t layers = context.g->n_layers;
    // The decode cut: the main card's layers, then each stage's, in layer order. The prompt cut tiles the same
    // layers over the main card and the prompt stages (pstages run last-card-first, so walk them backwards).
    // upload_for_cuts places each layer's factors on the card that runs it, the embedding on card 0 and the head
    // on the last card, and verifies the placement; the peer's experts run on the peer card alone.
    std::vector<basalt::adapter::CardRange> decode{{0, 0, *context.multi_gpu ? (*context.split_at)[0] : layers}};
    for (const auto& st : *context.stages) decode.push_back({st->dev, st->lb, st->le});
    if (!bank->upload_for_cuts(decode, layers, err)) return false;
    if (!context.pstages->empty()) {
        std::vector<basalt::adapter::CardRange> prompt{{0, 0, (*context.pstages).back()->lo}};
        for (auto it = context.pstages->rbegin(); it != context.pstages->rend(); ++it)
            prompt.push_back({(*it)->dev, (*it)->lo, (*it)->hi});
        if (!bank->upload_for_cuts(prompt, layers, err)) return false;
    }
    if (context.peer->valid() && !bank->upload_for_cuts({{context.peer->device(), 0, layers}}, layers, err)) return false;
    return true;
}

}  // namespace basalt::models::qwen4exp::generate
