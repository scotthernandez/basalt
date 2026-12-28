// tests/adapter/tensor_shard_test.cpp - a place's factors across tensor-parallel ranks: column places shard B's
// outputs, row places shard A's inputs and keep B whole, replicated places stay whole, and a first-rank place is only
// on rank 0. No device: the bank's upload and the planner's accounting follow this helper.
#include "basalt/adapter/tensor.hpp"

#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace basalt::adapter;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    failures += ok ? 0 : 1;
}

Place product(int in, int out) {
    Place p;
    p.kind = Place::Kind::Product;
    p.in = in;
    p.out = out;
    return p;
}

Place embedding(int in, int out) {
    Place p;
    p.kind = Place::Kind::Embedding;
    p.in = in;
    p.out = out;
    return p;
}

Place residual(int width) {
    Place p;
    p.kind = Place::Kind::Residual;
    p.in = p.out = width;
    return p;
}

bool shard(const Place& p, TensorRole role, int rank, int ranks, TensorShard& out) {
    std::string err;
    return tensor_shard(p, role, rank, ranks, out, err);
}

}  // namespace

int main() {
    // -- column-parallel: A whole, B's outputs split, bias split with B
    {
        const Place p = product(8, 12);
        TensorShard r0, r1;
        check(shard(p, TensorRole::Column, 0, 2, r0) && shard(p, TensorRole::Column, 1, 2, r1),
              "column: two ranks hold their output shards");
        check(r0.present && r0.a_in == 8 && r0.a_offset == 0 && r0.b_out == 6 && r0.b_offset == 0,
              "column rank 0: A whole, first half of B");
        check(r1.present && r1.a_in == 8 && r1.a_offset == 0 && r1.b_out == 6 && r1.b_offset == 6,
              "column rank 1: A whole, second half of B");
        check(r0.bias && r0.bias_out == 6 && r0.bias_offset == 0 && r1.bias && r1.bias_out == 6 && r1.bias_offset == 6,
              "column: bias follows the output shard");
    }

    // -- row-parallel: A's inputs split, B whole, bias only on rank 0
    {
        const Place p = product(12, 8);
        TensorShard r0, r1;
        check(shard(p, TensorRole::Row, 0, 2, r0) && shard(p, TensorRole::Row, 1, 2, r1),
              "row: two ranks hold their input shards");
        check(r0.present && r0.a_in == 6 && r0.a_offset == 0 && r0.b_out == 8 && r0.b_offset == 0,
              "row rank 0: first half of A, B whole");
        check(r1.present && r1.a_in == 6 && r1.a_offset == 6 && r1.b_out == 8 && r1.b_offset == 0,
              "row rank 1: second half of A, B whole");
        check(r0.bias && r0.bias_out == 8 && r0.bias_offset == 0 && !r1.bias && r1.bias_out == 0,
              "row: bias added by rank 0 only");
    }

    // -- replicated and first-rank places
    {
        const Place p = residual(16);
        TensorShard r0, r1;
        check(shard(p, TensorRole::Replicated, 0, 2, r0) && shard(p, TensorRole::Replicated, 1, 2, r1),
              "replicated: every rank holds the place");
        check(r0.present && r0.a_in == 16 && r0.b_out == 16 && r0.bias && r0.bias_out == 16 &&
                  r1.present && r1.a_in == 16 && r1.b_out == 16 && r1.bias && r1.bias_out == 16,
              "replicated: full A, B and bias on both ranks");
    }
    {
        const Place p = embedding(100, 16);
        TensorShard r0, r1;
        check(shard(p, TensorRole::FirstRank, 0, 2, r0) && shard(p, TensorRole::FirstRank, 1, 2, r1),
              "first-rank: rank 0 holds the embedding, rank 1 does not");
        check(r0.present && r0.a_in == 100 && r0.b_out == 16 && r0.bias && r0.bias_out == 16,
              "first-rank rank 0: full embedding factors");
        check(!r1.present && r1.a_in == 0 && r1.b_out == 0 && !r1.bias, "first-rank rank 1: nothing");
    }

    // -- one rank: column and row are both whole, bias on the only rank
    {
        const Place p = product(12, 8);
        TensorShard c, r;
        check(shard(p, TensorRole::Column, 0, 1, c) && c.present && c.a_in == 12 && c.b_out == 8 && c.bias,
              "one rank: column keeps the whole place");
        check(shard(p, TensorRole::Row, 0, 1, r) && r.present && r.a_in == 12 && r.b_out == 8 && r.bias,
              "one rank: row keeps the whole place");
    }

    // -- refusals
    {
        TensorShard s;
        std::string err;
        const Place p = product(12, 8);
        check(!tensor_shard(p, TensorRole::Column, 0, 0, s, err), "refuse a tensor group of zero ranks");
        check(!tensor_shard(p, TensorRole::Column, -1, 2, s, err), "refuse a negative rank");
        check(!tensor_shard(p, TensorRole::Column, 2, 2, s, err), "refuse a rank past the group");
        check(!tensor_shard(product(8, 13), TensorRole::Column, 0, 2, s, err),
              "refuse a column place whose outputs do not divide");
        check(!tensor_shard(product(13, 8), TensorRole::Row, 0, 2, s, err),
              "refuse a row place whose inputs do not divide");
        Place e = product(8, 8);
        e.experts = 4;
        check(!tensor_shard(e, TensorRole::Column, 0, 2, s, err), "refuse routed experts");
        check(!tensor_shard(product(-1, 8), TensorRole::Column, 0, 2, s, err), "refuse a negative width");
        check(!tensor_shard(embedding(100, 16), TensorRole::Column, 0, 2, s, err),
              "refuse a column embedding");
        check(!tensor_shard(residual(16), TensorRole::Row, 0, 2, s, err), "refuse a row residual stream");
    }

    // -- fuzz: shards tile each split dimension exactly once, and bias is added exactly once where the all-reduce
    // would otherwise multiply it
    {
        std::mt19937_64 rng(20261228);
        bool column_tiles = true, row_tiles = true, column_bias_tiles = true, row_bias_once = true;
        bool replicated_whole = true, first_rank_only = true;
        for (int iter = 0; iter < 2000; ++iter) {
            const int ranks = 1 + (int) (rng() % 4);
            const int in = ranks * (1 + (int) (rng() % 64));
            const int out = ranks * (1 + (int) (rng() % 64));
            const Place p = product(in, out);
            std::vector<int64_t> a_cover((size_t) in, 0), b_cover((size_t) out, 0), bias_cover((size_t) out, 0);
            int row_bias_ranks = 0;
            for (int r = 0; r < ranks; ++r) {
                TensorShard c, w;
                if (!shard(p, TensorRole::Column, r, ranks, c) || !shard(p, TensorRole::Row, r, ranks, w)) {
                    column_tiles = row_tiles = false;
                    continue;
                }
                if (c.a_in != in || c.a_offset != 0) column_tiles = false;
                for (int64_t i = 0; i < c.b_out; ++i)
                    if (c.b_offset + i < 0 || c.b_offset + i >= out) column_tiles = false;
                    else ++b_cover[(size_t) (c.b_offset + i)];
                if (c.bias) {
                    for (int64_t i = 0; i < c.bias_out; ++i)
                        if (c.bias_offset + i < 0 || c.bias_offset + i >= out) column_bias_tiles = false;
                        else ++bias_cover[(size_t) (c.bias_offset + i)];
                }
                if (w.b_out != out || w.b_offset != 0) row_tiles = false;
                for (int64_t i = 0; i < w.a_in; ++i)
                    if (w.a_offset + i < 0 || w.a_offset + i >= in) row_tiles = false;
                    else ++a_cover[(size_t) (w.a_offset + i)];
                if (w.bias) ++row_bias_ranks;
            }
            for (int64_t n : a_cover) if (n != 1) row_tiles = false;
            for (int64_t n : b_cover) if (n != 1) column_tiles = false;
            for (int64_t n : bias_cover) if (n != 1) column_bias_tiles = false;
            if (row_bias_ranks != 1) row_bias_once = false;

            const Place rep = residual(in);
            const Place first = embedding(in, out);
            for (int r = 0; r < ranks; ++r) {
                TensorShard s;
                if (!shard(rep, TensorRole::Replicated, r, ranks, s) || !s.present || s.a_in != in || s.b_out != in ||
                    !s.bias || s.bias_out != in)
                    replicated_whole = false;
                if (!shard(first, TensorRole::FirstRank, r, ranks, s)) first_rank_only = false;
                else if (r == 0 ? (!s.present || s.a_in != in || s.b_out != out || !s.bias)
                                : (s.present || s.a_in != 0 || s.b_out != 0 || s.bias))
                    first_rank_only = false;
            }
        }
        check(column_tiles, "fuzz: column output shards tile every output exactly once");
        check(row_tiles, "fuzz: row input shards tile every input exactly once");
        check(column_bias_tiles, "fuzz: column bias shards tile every output exactly once");
        check(row_bias_once, "fuzz: row bias is added by exactly one rank");
        check(replicated_whole, "fuzz: replicated places stay whole on every rank");
        check(first_rank_only, "fuzz: first-rank places are only on rank 0");
    }

    if (failures != 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
