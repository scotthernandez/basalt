// include/basalt/adapter/tensor.hpp - how a place's low-rank factors are held by each rank of a tensor-parallel group.
//
// Pure host logic, no device: a model says how each place is split, and the bank uploads and the planner price only the
// part each rank holds. Column-parallel places keep A whole and shard B's outputs; row-parallel places shard A's inputs
// and keep B whole, so each rank adds its partial product before the base all-reduce. A row-parallel bias is added by
// rank 0 only, or the all-reduce would count it once per rank.
#pragma once

#include "basalt/adapter/adapter.hpp"

#include <cstdint>
#include <string>

namespace basalt::adapter {

/// How a place's projection is split across tensor-parallel ranks.
enum class TensorRole {
    Replicated,   ///< every rank holds the whole place (residual stream, or an embedding/head copied to every rank)
    Column,       ///< output split: every rank holds A whole and its output shard of B
    Row,          ///< input split: each rank holds its input shard of A and B whole
    FirstRank,    ///< only rank 0 holds the place (an embedding or head kept on the main card)
};

/// The part of one place's factors `rank` holds. A is [rank][in] and B is [rank][out]; `a_offset` and `b_offset` are
/// the first input column of A and the first output row of B this rank holds. `bias` says whether this rank adds the
/// place's bias (if it has one), and `bias_out`/`bias_offset` are its slice.
struct TensorShard {
    bool present = false;
    int64_t a_in = 0, a_offset = 0;
    int64_t b_out = 0, b_offset = 0;
    bool bias = false;
    int64_t bias_out = 0, bias_offset = 0;
};

/// The part of `place` that `rank` of `ranks` holds under `role`. False with a line naming the place and what is wrong
/// when the role does not fit the place or the dimensions do not divide across the ranks.
inline bool tensor_shard(const Place& place, TensorRole role, int rank, int ranks, TensorShard& out, std::string& err) {
    out = {};
    if (ranks <= 0) {
        err = "adapters: a tensor group of " + std::to_string(ranks) + " ranks";
        return false;
    }
    if (rank < 0 || rank >= ranks) {
        err = "adapters: rank " + std::to_string(rank) + " of " + std::to_string(ranks);
        return false;
    }
    if (place.in < 0 || place.out < 0) {
        err = "adapters: a place with negative width";
        return false;
    }
    if (place.experts > 0) {
        err = "adapters: routed experts are not tensor-sharded";
        return false;
    }
    if (place.kind == Place::Kind::Embedding && role != TensorRole::FirstRank && role != TensorRole::Replicated) {
        err = "adapters: an embedding is first-rank or replicated, not column or row";
        return false;
    }
    if (place.kind == Place::Kind::Residual && role != TensorRole::Replicated) {
        err = "adapters: a residual stream is replicated, not column or row";
        return false;
    }
    if (role == TensorRole::FirstRank && rank != 0) return true;
    if (role == TensorRole::FirstRank || role == TensorRole::Replicated) {
        out.present = true;
        out.a_in = place.in;
        out.b_out = place.out;
        out.bias = true;
        out.bias_out = place.out;
        return true;
    }
    if (role == TensorRole::Column) {
        if (place.out % ranks != 0) {
            err = "adapters: a column-parallel place of " + std::to_string(place.out) + " outputs does not divide by " +
                  std::to_string(ranks) + " ranks";
            return false;
        }
        out.present = true;
        out.a_in = place.in;
        out.b_out = place.out / ranks;
        out.b_offset = (int64_t) rank * out.b_out;
        out.bias = true;
        out.bias_out = out.b_out;
        out.bias_offset = out.b_offset;
        return true;
    }
    if (place.in % ranks != 0) {
        err = "adapters: a row-parallel place of " + std::to_string(place.in) + " inputs does not divide by " +
              std::to_string(ranks) + " ranks";
        return false;
    }
    out.present = true;
    out.a_in = place.in / ranks;
    out.a_offset = (int64_t) rank * out.a_in;
    out.b_out = place.out;
    out.bias = rank == 0;
    out.bias_out = rank == 0 ? place.out : 0;
    return true;
}

}  // namespace basalt::adapter
