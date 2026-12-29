// src/adapter/bank.cpp - see include/basalt/adapter/bank.hpp.
#include "basalt/adapter/bank.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "steps.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>

namespace basalt::adapter {

Bank::~Bank() {
    for (auto& [device, card] : cards_) {
        const core::OnDevice on(device);
        for (void* p : card.owned) cudaFree(p);
    }
}

bool Bank::read(Places places, const std::vector<Named>& named, std::string& err) {
    places_ = std::move(places);
    ranks_.assign(places_.list.size(), 0);
    biased_.assign(places_.list.size(), false);
    for (const Named& n : named) {
        Adapter a;
        if (!adapter::read(n.files, places_, std::numeric_limits<uint64_t>::max(), a, err)) return false;
        a.decode_only = n.decode_only;
        if (a.decode_only) {
            if (!validate_decode_only(a, places_, n.name, err)) return false;
            a.id = basalt::adapter::decode_only_id(a.id);
        }
        for (const Factors& f : a.at) {
            ranks_[(size_t) f.place] = std::max(ranks_[(size_t) f.place], f.rank);
            if (!f.bias.empty()) biased_[(size_t) f.place] = true;
            if (places_.list[(size_t) f.place].experts > 0) experts_ = true;
            else max_rank_ = std::max(max_rank_, f.rank);
        }
        names_.push_back(n.name);
        adapters_.push_back(std::move(a));
    }
    return true;
}

bool Bank::upload(std::string& err) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { err = "adapters: no current device"; return false; }
    Card& card = cards_[device];
    if (card.table != nullptr) return true;
    card.rows.assign(adapters_.size() * places_.list.size(), {});
    card.dims.resize(places_.list.size());
    for (size_t i = 0; i < places_.list.size(); ++i) card.dims[i] = {places_.list[i].in, places_.list[i].out};
    return place(card, device, false, 0, std::numeric_limits<int64_t>::max(), 0, 1, err);
}

bool Bank::upload_experts(int64_t first, int64_t last, std::string& err) {
    if (!experts_) return true;
    if (!upload(err)) return false;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { err = "adapters: no current device"; return false; }
    return place(cards_[device], device, true, first, last, 0, 1, err);
}

bool Bank::upload_for_cuts(const std::vector<CardRange>& cuts, int64_t n_layers, std::string& err) {
    if (adapters_.empty()) return true;
    if (!validate_cuts(cuts, n_layers, err)) return false;
    const int cards = (int) cuts.size();
    for (int c = 0; c < cards; ++c) {
        const CardRange& cut = cuts[(size_t) c];
        const core::OnDevice on(cut.device);
        Card& card = cards_[cut.device];
        if (card.rows.size() != adapters_.size() * places_.list.size())
            card.rows.assign(adapters_.size() * places_.list.size(), {});
        if (card.dims.size() != places_.list.size()) {
            card.dims.resize(places_.list.size());
            for (size_t i = 0; i < places_.list.size(); ++i) card.dims[i] = {places_.list[i].in, places_.list[i].out};
        }
        if (!place(card, cut.device, false, cut.first, cut.last, c, cards, err)) return false;
        if (experts_ && !place(card, cut.device, true, cut.first, cut.last, c, cards, err)) return false;
        if (!holds_on(cut.device, cut.first, cut.last, experts_, c, cards, err)) return false;
    }
    return true;
}

bool Bank::upload_for_tensor(const std::vector<int>& devices, const std::vector<TensorRole>& roles, std::string& err) {
    if (adapters_.empty()) return true;
    if (devices.empty()) {
        err = "adapters: a tensor group of 0 ranks";
        return false;
    }
    if (roles.size() != places_.list.size()) {
        err = "adapters: tensor role count does not match model places";
        return false;
    }
    if (experts_) {
        err = "adapters: routed experts are not tensor-sharded";
        return false;
    }
    const int ranks = (int) devices.size();
    for (int r = 0; r < ranks; ++r) {
        const int dev = devices[(size_t) r];
        const core::OnDevice on(dev);
        Card& card = cards_[dev];
        if (card.rows.size() != adapters_.size() * places_.list.size())
            card.rows.assign(adapters_.size() * places_.list.size(), {});
        if (!place_tensor(card, dev, r, ranks, roles, err)) return false;
        if (!holds_on_tensor(dev, r, ranks, roles, err)) return false;
    }
    return true;
}

void Bank::clear_cards() {
    for (auto& [device, card] : cards_) {
        const core::OnDevice on(device);
        for (void* p : card.owned) cudaFree(p);
    }
    cards_.clear();
}

bool Bank::place(Card& card, int device, bool experts, int64_t first, int64_t last, int card_index, int cards,
                 std::string& err) {
    const size_t P = places_.list.size();
    const auto fail = [&](cudaError_t e) {
        (void) cudaGetLastError();
        err = "adapters: their factors do not fit CUDA" + std::to_string(device) + " (" + cudaGetErrorString(e) + ")";
        return false;
    };
    struct Pending {
        size_t slot = 0;
        const Factors* f = nullptr;
        size_t off_a = 0, off_b = 0, off_bias = 0;
    };
    struct Seg {
        size_t off = 0;
        const void* src = nullptr;
        size_t len = 0;
    };
    std::vector<Pending> todo;
    std::vector<Seg> segs;
    size_t slab_bytes = 0;
    uint64_t bytes = 0;
    const auto add_seg = [&](const void* src, size_t len, size_t& off) -> bool {
        if (len > std::numeric_limits<size_t>::max() - (size_t) detail::kSlabAlign) return false;
        const size_t step = (size_t) detail::slab_aligned((uint64_t) len);
        if (step > std::numeric_limits<size_t>::max() - slab_bytes) return false;
        off = slab_bytes;
        slab_bytes += step;
        segs.push_back({off, src, len});
        return true;
    };
    for (size_t a = 0; a < adapters_.size(); ++a)
        for (const Factors& f : adapters_[a].at) {
            const Place& at = places_.list[(size_t) f.place];
            const size_t slot = a * P + (size_t) f.place;
            const kernels::adapter::Factors& row = card.rows[slot];
            const bool in_cut = experts ? (at.layer >= first && at.layer < last)
                                        : place_on_card(at, card_index, cards, first, last);
            if ((at.experts > 0) != experts || !in_cut || row.rank != 0 || row.bias != nullptr)
                continue;
            Pending p{slot, &f, 0, 0, 0};
            if (f.rank > 0 && (!add_seg(f.a.data(), f.a.size(), p.off_a) || !add_seg(f.b.data(), f.b.size(), p.off_b))) {
                err = "adapters: factor slab size overflow";
                return false;
            }
            if (!f.bias.empty() && !add_seg(f.bias.data(), f.bias.size() * sizeof(float), p.off_bias)) {
                err = "adapters: factor slab size overflow";
                return false;
            }
            bytes += f.a.size() + f.b.size() + f.bias.size() * sizeof(float);
            todo.push_back(p);
        }
    std::vector<kernels::adapter::Factors> next_rows = card.rows;
    card.owned.reserve(card.owned.size() + 2);
    void* slab_raw = nullptr;
    kernels::adapter::Factors* new_table = nullptr;
    const auto rollback = [&](cudaError_t e) {
        if (new_table != nullptr) cudaFree(new_table);
        if (slab_raw != nullptr) cudaFree(slab_raw);
        return fail(e);
    };
    if (slab_bytes > 0) {
        if (const cudaError_t e = cudaMalloc(&slab_raw, slab_bytes); e != cudaSuccess) return rollback(e);
        auto* slab = static_cast<uint8_t*>(slab_raw);
        // coalesce small/medium tensors into bounded host chunks (one transfer for typical dense banks,
        // without duplicating multi-GiB routed-expert tables in host RAM)
        constexpr size_t kStage = 32u << 20;
        std::vector<uint8_t> stage;
        bool direct_only = false;
        size_t i = 0;
        while (i < segs.size()) {
            if (direct_only || segs[i].len > kStage) {
                if (const cudaError_t e = core::device_copy(slab + segs[i].off, segs[i].src, segs[i].len, cudaMemcpyHostToDevice);
                    e != cudaSuccess)
                    return rollback(e);
                ++i;
                continue;
            }
            const size_t base = segs[i].off;
            size_t j = i;
            while (j < segs.size() && segs[j].off - base + segs[j].len <= kStage) ++j;
            const size_t span = segs[j - 1].off - base + segs[j - 1].len;
            if (j == i + 1) {
                if (const cudaError_t e = core::device_copy(slab + base, segs[i].src, span, cudaMemcpyHostToDevice); e != cudaSuccess)
                    return rollback(e);
                i = j;
                continue;
            }
            if (stage.empty()) {
                try {
                    stage.resize(std::min(kStage, slab_bytes));
                } catch (const std::bad_alloc&) {
                    stage.clear();
                    stage.shrink_to_fit();
                    direct_only = true;
                    continue;
                }
            }
            size_t prev_end = 0;
            for (size_t k = i; k < j; ++k) {
                const size_t rel = segs[k].off - base;
                if (rel > prev_end) std::memset(stage.data() + prev_end, 0, rel - prev_end);
                std::memcpy(stage.data() + rel, segs[k].src, segs[k].len);
                prev_end = rel + segs[k].len;
            }
            if (const cudaError_t e = core::device_copy(slab + base, stage.data(), span, cudaMemcpyHostToDevice); e != cudaSuccess)
                return rollback(e);
            i = j;
        }
    }
    if (slab_raw != nullptr) {
        const auto* slab = static_cast<const uint8_t*>(slab_raw);
        for (const Pending& p : todo) {
            kernels::adapter::Factors& row = next_rows[p.slot];
            if (p.f->rank > 0) {
                row.a = slab + p.off_a;
                row.b = slab + p.off_b;
            }
            if (!p.f->bias.empty()) row.bias = reinterpret_cast<const float*>(slab + p.off_bias);
            row.scale = p.f->scale;
            row.rank = p.f->rank;
            row.type = p.f->type;
        }
    }
    const size_t table = next_rows.size() * sizeof next_rows[0];
    if (card.table == nullptr) {
        if (const cudaError_t e = cudaMalloc(&new_table, table); e != cudaSuccess) return rollback(e);
        if (const cudaError_t e = core::device_copy(new_table, next_rows.data(), table, cudaMemcpyHostToDevice); e != cudaSuccess)
            return rollback(e);
    } else if (const cudaError_t e = core::device_copy(card.table, next_rows.data(), table, cudaMemcpyHostToDevice); e != cudaSuccess) {
        return rollback(e);
    }
    if (slab_raw != nullptr) card.owned.push_back(slab_raw);
    if (new_table != nullptr) {
        card.owned.push_back(new_table);
        card.table = new_table;
    }
    card.rows = std::move(next_rows);
    if (bytes > 0)
        log::info("basalt adapter", "CUDA%d holds %.1f MiB of %sfactors for %zu adapter%s", device, (double) bytes / 1048576.0,
                  experts ? "routed experts' " : "", adapters_.size(), adapters_.size() == 1 ? "" : "s");
    return true;
}

bool Bank::place_tensor(Card& card, int device, int rank, int ranks, const std::vector<TensorRole>& roles,
                        std::string& err) {
    const size_t P = places_.list.size();
    card.dims.assign(P, {0, 0});
    std::vector<TensorShard> shards(P);
    for (size_t p = 0; p < P; ++p) {
        if (!tensor_shard(places_.list[p], roles[p], rank, ranks, shards[p], err)) return false;
        if (shards[p].present) card.dims[p] = {(int) shards[p].a_in, (int) shards[p].b_out};
    }
    const auto fail = [&](cudaError_t e) {
        (void) cudaGetLastError();
        err = "adapters: their factors do not fit CUDA" + std::to_string(device) + " (" + cudaGetErrorString(e) + ")";
        return false;
    };
    struct Pending {
        size_t slot = 0;
        const Factors* f = nullptr;
        bool has_bias = false;
        size_t off_a = 0, off_b = 0, off_bias = 0;
    };
    struct Seg {
        size_t off = 0;
        const void* src = nullptr;
        size_t len = 0;
    };
    // Keep sliced host factor buffers alive until after all H2D device_copy calls complete.
    std::vector<std::vector<uint8_t>> owned_host;
    std::vector<Pending> todo;
    std::vector<Seg> segs;
    size_t slab_bytes = 0;
    uint64_t bytes = 0;
    const auto add_seg = [&](const void* src, size_t len, size_t& off) -> bool {
        if (len > std::numeric_limits<size_t>::max() - (size_t) detail::kSlabAlign) return false;
        const size_t step = (size_t) detail::slab_aligned((uint64_t) len);
        if (step > std::numeric_limits<size_t>::max() - slab_bytes) return false;
        off = slab_bytes;
        slab_bytes += step;
        segs.push_back({off, src, len});
        return true;
    };
    for (size_t a = 0; a < adapters_.size(); ++a) {
        for (const Factors& f : adapters_[a].at) {
            const Place& at = places_.list[(size_t) f.place];
            const TensorShard& s = shards[(size_t) f.place];
            const size_t slot = a * P + (size_t) f.place;
            const kernels::adapter::Factors& row = card.rows[slot];
            if (!s.present || row.rank != 0 || row.bias != nullptr) continue;
            const bool has_bias = !f.bias.empty() && s.bias;
            if (f.rank == 0 && !has_bias) continue;
            Pending p{slot, &f, has_bias, 0, 0, 0};
            if (f.rank > 0) {
                const size_t unit = (size_t) detail::size_of(f.type);
                const void* src_a = f.a.data();
                const size_t len_a = (size_t) f.rank * (size_t) s.a_in * unit;
                if (s.a_in != at.in || s.a_offset != 0) {
                    auto& buf = owned_host.emplace_back(len_a);
                    const size_t row_src = (size_t) at.in * unit;
                    const size_t row_dst = (size_t) s.a_in * unit;
                    const size_t col_off = (size_t) s.a_offset * unit;
                    for (int k = 0; k < f.rank; ++k)
                        std::memcpy(buf.data() + (size_t) k * row_dst, f.a.data() + (size_t) k * row_src + col_off, row_dst);
                    src_a = buf.data();
                }
                const void* src_b = f.b.data();
                const size_t len_b = (size_t) f.rank * (size_t) s.b_out * unit;
                if (s.b_out != at.out || s.b_offset != 0) {
                    auto& buf = owned_host.emplace_back(len_b);
                    const size_t row_src = (size_t) at.out * unit;
                    const size_t row_dst = (size_t) s.b_out * unit;
                    const size_t col_off = (size_t) s.b_offset * unit;
                    for (int k = 0; k < f.rank; ++k)
                        std::memcpy(buf.data() + (size_t) k * row_dst, f.b.data() + (size_t) k * row_src + col_off, row_dst);
                    src_b = buf.data();
                }
                if (!add_seg(src_a, len_a, p.off_a) || !add_seg(src_b, len_b, p.off_b)) {
                    err = "adapters: factor slab size overflow";
                    return false;
                }
                bytes += len_a + len_b;
            }
            if (has_bias) {
                const size_t len_bias = (size_t) s.bias_out * sizeof(float);
                if (!add_seg(f.bias.data() + s.bias_offset, len_bias, p.off_bias)) {
                    err = "adapters: factor slab size overflow";
                    return false;
                }
                bytes += len_bias;
            }
            todo.push_back(p);
        }
    }
    std::vector<kernels::adapter::Factors> next_rows = card.rows;
    card.owned.reserve(card.owned.size() + 2);
    void* slab_raw = nullptr;
    kernels::adapter::Factors* new_table = nullptr;
    const auto rollback = [&](cudaError_t e) {
        if (new_table != nullptr) cudaFree(new_table);
        if (slab_raw != nullptr) cudaFree(slab_raw);
        return fail(e);
    };
    if (slab_bytes > 0) {
        if (const cudaError_t e = cudaMalloc(&slab_raw, slab_bytes); e != cudaSuccess) return rollback(e);
        auto* slab = static_cast<uint8_t*>(slab_raw);
        constexpr size_t kStage = 32u << 20;
        std::vector<uint8_t> stage;
        bool direct_only = false;
        size_t i = 0;
        while (i < segs.size()) {
            if (direct_only || segs[i].len > kStage) {
                if (const cudaError_t e = core::device_copy(slab + segs[i].off, segs[i].src, segs[i].len, cudaMemcpyHostToDevice);
                    e != cudaSuccess)
                    return rollback(e);
                ++i;
                continue;
            }
            const size_t base = segs[i].off;
            size_t j = i;
            while (j < segs.size() && segs[j].off - base + segs[j].len <= kStage) ++j;
            const size_t span = segs[j - 1].off - base + segs[j - 1].len;
            if (j == i + 1) {
                if (const cudaError_t e = core::device_copy(slab + base, segs[i].src, span, cudaMemcpyHostToDevice); e != cudaSuccess)
                    return rollback(e);
                i = j;
                continue;
            }
            if (stage.empty()) {
                try {
                    stage.resize(std::min(kStage, slab_bytes));
                } catch (const std::bad_alloc&) {
                    stage.clear();
                    stage.shrink_to_fit();
                    direct_only = true;
                    continue;
                }
            }
            size_t prev_end = 0;
            for (size_t k = i; k < j; ++k) {
                const size_t rel = segs[k].off - base;
                if (rel > prev_end) std::memset(stage.data() + prev_end, 0, rel - prev_end);
                std::memcpy(stage.data() + rel, segs[k].src, segs[k].len);
                prev_end = rel + segs[k].len;
            }
            if (const cudaError_t e = core::device_copy(slab + base, stage.data(), span, cudaMemcpyHostToDevice); e != cudaSuccess)
                return rollback(e);
            i = j;
        }
    }
    if (slab_raw != nullptr) {
        const auto* slab = static_cast<const uint8_t*>(slab_raw);
        for (const Pending& p : todo) {
            kernels::adapter::Factors& row = next_rows[p.slot];
            if (p.f->rank > 0) {
                row.a = slab + p.off_a;
                row.b = slab + p.off_b;
            }
            if (p.has_bias) row.bias = reinterpret_cast<const float*>(slab + p.off_bias);
            row.scale = p.f->scale;
            row.rank = p.f->rank;
            row.type = p.f->type;
        }
    }
    const size_t table = next_rows.size() * sizeof next_rows[0];
    if (card.table == nullptr) {
        if (const cudaError_t e = cudaMalloc(&new_table, table); e != cudaSuccess) return rollback(e);
        if (const cudaError_t e = core::device_copy(new_table, next_rows.data(), table, cudaMemcpyHostToDevice); e != cudaSuccess)
            return rollback(e);
    } else if (const cudaError_t e = core::device_copy(card.table, next_rows.data(), table, cudaMemcpyHostToDevice); e != cudaSuccess) {
        return rollback(e);
    }
    if (slab_raw != nullptr) card.owned.push_back(slab_raw);
    if (new_table != nullptr) {
        card.owned.push_back(new_table);
        card.table = new_table;
    }
    card.rows = std::move(next_rows);
    if (bytes > 0)
        log::info("basalt adapter", "CUDA%d holds %.1f MiB of factors for %zu adapter%s", device, (double) bytes / 1048576.0,
                  adapters_.size(), adapters_.size() == 1 ? "" : "s");
    return true;
}

int Bank::find(const std::string& name) const {
    for (size_t i = 0; i < names_.size(); ++i)
        if (names_[i] == name) return (int) i;
    return name.empty() ? kBase : kUnknown;
}

int Bank::by_id(uint64_t id) const {
    if (id == 0) return kBase;
    for (size_t i = 0; i < adapters_.size(); ++i)
        if (adapters_[i].id == id) return (int) i;
    return kUnknown;
}

bool Bank::holds(int64_t first, int64_t last, bool experts, std::string& err) const {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { err = "adapters: no current device"; return false; }
    return holds_on(device, first, last, experts, 0, 1, err);
}

bool Bank::holds_for_cuts(const std::vector<CardRange>& cuts, int64_t n_layers, bool experts, std::string& err) const {
    if (adapters_.empty()) return true;
    if (!validate_cuts(cuts, n_layers, err)) return false;
    const int cards = (int) cuts.size();
    for (int c = 0; c < cards; ++c) {
        const CardRange& cut = cuts[(size_t) c];
        if (!holds_on(cut.device, cut.first, cut.last, experts, c, cards, err)) return false;
    }
    return true;
}

bool Bank::holds_for_tensor(const std::vector<int>& devices, const std::vector<TensorRole>& roles, std::string& err) const {
    if (adapters_.empty()) return true;
    if (devices.empty()) {
        err = "adapters: a tensor group of 0 ranks";
        return false;
    }
    if (roles.size() != places_.list.size()) {
        err = "adapters: tensor role count does not match model places";
        return false;
    }
    const int ranks = (int) devices.size();
    for (int r = 0; r < ranks; ++r)
        if (!holds_on_tensor(devices[(size_t) r], r, ranks, roles, err)) return false;
    return true;
}

bool Bank::holds_on_tensor(int device, int rank, int ranks, const std::vector<TensorRole>& roles,
                           std::string& err) const {
    const auto it = cards_.find(device);
    for (size_t a = 0; a < adapters_.size(); ++a) {
        for (const Factors& f : adapters_[a].at) {
            const Place& at = places_.list[(size_t) f.place];
            TensorShard s;
            if (!tensor_shard(at, roles[(size_t) f.place], rank, ranks, s, err)) return false;
            if (!s.present) continue;
            const bool exp_bias = !f.bias.empty() && s.bias;
            if (f.rank == 0 && !exp_bias) continue;
            const bool there = it != cards_.end() && it->second.table != nullptr;
            const kernels::adapter::Factors row = there ? it->second.rows[a * places_.list.size() + (size_t) f.place]
                                                        : kernels::adapter::Factors{};
            if (row.rank == f.rank && (row.bias != nullptr) == exp_bias) continue;
            err = "adapters: CUDA" + std::to_string(device) + " runs " +
                  (at.layer < 0 ? std::string("the embedding or the head") : "layer " + std::to_string(at.layer)) +
                  " without the factors of adapter " + (names_[a].empty() ? "the model starts with" : names_[a]);
            return false;
        }
    }
    return true;
}

bool Bank::holds_on(int device, int64_t first, int64_t last, bool experts, int card_index, int cards,
                    std::string& err) const {
    const auto it = cards_.find(device);
    for (size_t a = 0; a < adapters_.size(); ++a)
        for (const Factors& f : adapters_[a].at) {
            const Place& at = places_.list[(size_t) f.place];
            if ((at.experts > 0 && !experts) || !place_on_card(at, card_index, cards, first, last)) continue;
            const bool there = it != cards_.end() && it->second.table != nullptr;
            const kernels::adapter::Factors row = there ? it->second.rows[a * places_.list.size() + (size_t) f.place] : kernels::adapter::Factors{};
            if (row.rank == f.rank && (row.bias != nullptr) == !f.bias.empty()) continue;
            err = "adapters: CUDA" + std::to_string(device) + " runs " + (at.layer < 0 ? std::string("the embedding or the head") : "layer " + std::to_string(at.layer)) +
                  " without the factors of adapter " + (names_[a].empty() ? "the model starts with" : names_[a]);
            return false;
        }
    return true;
}

const kernels::adapter::Factors* Bank::slots(int place, int device) const {
    const auto it = cards_.find(device);
    if (it == cards_.end() || it->second.table == nullptr) throw std::logic_error("adapters: CUDA" + std::to_string(device) + " holds no factors");
    return it->second.table + place;
}

kernels::adapter::Factors Bank::on_card(int place, int adapter, int device) const {
    (void) slots(place, device);
    const kernels::adapter::Factors row = cards_.at(device).rows[(size_t) adapter * places_.list.size() + (size_t) place];
    if (row.rank == 0) throw std::logic_error("adapters: CUDA" + std::to_string(device) + " lacks the factors of a routed expert's layer");
    return row;
}

int Bank::in_dim(int place, int device) const {
    const auto it = cards_.find(device);
    if (it == cards_.end() || it->second.table == nullptr)
        throw std::logic_error("adapters: CUDA" + std::to_string(device) + " holds no factors");
    return it->second.dims[(size_t) place].in;
}

int Bank::out_dim(int place, int device) const {
    const auto it = cards_.find(device);
    if (it == cards_.end() || it->second.table == nullptr)
        throw std::logic_error("adapters: CUDA" + std::to_string(device) + " holds no factors");
    return it->second.dims[(size_t) place].out;
}

const Factors* Bank::host(int place, int adapter) const {
    if (adapter < 0) return nullptr;
    for (const Factors& f : adapters_[(size_t) adapter].at)
        if (f.place == place) return &f;
    return nullptr;
}

}  // namespace basalt::adapter
