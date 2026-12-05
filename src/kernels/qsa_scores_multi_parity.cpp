// src/kernels/qsa_scores_multi_parity.cpp - the QSA block scores of a window of 1..8 queries read each pooled key
// once (block_scores_multi_kernel); this checks them bitwise against the per-query grid (the kernel a call of more
// than 8 queries still takes), including the blocks only some queries have and the dead tail block.
// Usage: qsa_scores_multi_parity [context=65537]   (GPU; exit 77 = SKIPPED without one)
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
}  // namespace

int main(int argc, char** argv) {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) {
        std::printf("qsa_scores_multi_parity: no CUDA device - SKIPPED\n");
        return 77;
    }
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 65537;   // odd: the tail block is partial for some queries
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int PAD = 9;                                         // > 8 queries: the per-query grid
    const int64_t max_blocks = ctx / 4 + 2;
    std::mt19937 rng(11);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> pooled((size_t) (max_blocks * 128)), dead(128), q((size_t) (PAD * 512));
    for (auto& x : pooled) x = g(rng);
    for (auto& x : dead) x = g(rng);
    for (auto& x : q) x = g(rng);
    const float* d_pooled = up(pooled);
    const float* d_dead = up(dead);
    const float* d_q = up(q);
    float *a = nullptr, *b = nullptr;
    ck(cudaMalloc(&a, (size_t) (PAD * max_blocks) * 4), "malloc");
    ck(cudaMalloc(&b, (size_t) (PAD * max_blocks) * 4), "malloc");
    int bad = 0;
    for (int n = 1; n <= 8; ++n) {
        // a window of n consecutive positions ending at ctx-1, padded to PAD with copies of its last query
        std::vector<int32_t> steps((size_t) (PAD * k::kStepCount));
        for (int i = 0; i < PAD; ++i) {
            int32_t* st = steps.data() + (size_t) i * k::kStepCount;
            const int64_t pos = ctx - n + (i < n ? i : n - 1);
            st[k::kStepPos] = (int32_t) pos;
            st[k::kStepNKv] = (int32_t) (pos + 1);
            st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
            st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
        }
        int32_t* d_steps = up(steps);
        ck(cudaMemset(a, 0xff, (size_t) (PAD * max_blocks) * 4), "memset");
        ck(cudaMemset(b, 0xff, (size_t) (PAD * max_blocks) * 4), "memset");
        const int64_t active = steps[(size_t) ((n - 1) * k::kStepCount + k::kStepNBid)] + 1;
        k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, PAD, max_blocks, s, a, nullptr, active);   // per query
        k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, n, max_blocks, s, b, nullptr, active);     // the window
        ck(cudaDeviceSynchronize(), "scores");
        std::vector<float> ha((size_t) (n * max_blocks)), hb((size_t) (n * max_blocks));
        ck(cudaMemcpy(ha.data(), a, ha.size() * 4, cudaMemcpyDeviceToHost), "download");
        ck(cudaMemcpy(hb.data(), b, hb.size() * 4, cudaMemcpyDeviceToHost), "download");
        const bool same = std::memcmp(ha.data(), hb.data(), ha.size() * 4) == 0;
        std::printf("  window of %d at context %lld: %s\n", n, (long long) ctx, same ? "bitwise the per-query scores" : "*** DIFFERS ***");
        bad += !same;
        cudaFree(d_steps);
    }
    std::printf("qsa_scores_multi_parity: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
