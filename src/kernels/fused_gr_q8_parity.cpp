// src/kernels/fused_gr_q8_parity.cpp - the fused hyper-connection read with Q8_0 weights (MANTISSA_HC_NATIVE=1).
//
// Three checks per instance (2048/256 for Qwen4 35B-A3B, 2560/320), each with the previous half's write folded in
// and without:
//   1. fused_gr_read with the GGUF's Q8_0 blocks against a double-precision reference over the DEQUANTIZED values
//      (d * q, the file's exact weights) - the kernel's own summation order is the only difference allowed;
//   2. fused_gr_read_multi with 1..8 tokens, bitwise equal to the single-token calls (the verify window's promise);
//   3. a trap: the BF16 rounding of the same weights (what the --compat-bf16 copy holds) must move the answer by
//      well more than check 1's tolerance, or check 1 could not tell the exact Q8_0 read from a BF16 one.
// Needs a CUDA GPU: exit 77 (SKIPPED) without one.
#include "strata/kernels/fused_gr.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using strata::kernels::FusedGrArgs;
constexpr int HC = 4;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_q8_parity: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ggml's quantize_row_q8_0_ref: d = amax / 127 (stored fp16), q = round(x / d)
std::vector<uint8_t> quantize_q8_0(const std::vector<float>& x, std::vector<float>& deq) {
    const size_t nb = x.size() / 32;
    std::vector<uint8_t> out(nb * 34);
    deq.resize(x.size());
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[b * 32 + i]));
        const float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
        const __half hd = __float2half(d);
        const float dd = __half2float(hd);
        std::memcpy(&out[b * 34], &hd, 2);
        for (int i = 0; i < 32; ++i) {
            const int8_t q = (int8_t) std::lround(x[b * 32 + i] * id);
            out[b * 34 + 2 + i] = (uint8_t) q;
            deq[b * 32 + i] = dd * (float) q;
        }
    }
    return out;
}

double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// The fused read in double: R' = R + bo * 2 sigmoid(inj / hc) when apply; per-stream rms; xn = R' * w_norm * rs;
// lo = silu((down . xn) / hc); inject = w_inject . xn; mixed[d] = mean_c xn[c,d] * sigmoid(up[c,d] . lo).
void reference(int N, int LR, const std::vector<float>& R, bool apply, const std::vector<float>& bo,
               const std::vector<float>& inj, const std::vector<float>& wn, const std::vector<float>& wd,
               const std::vector<float>& wu, const std::vector<float>& wi, float eps, std::vector<double>& mixed,
               std::vector<double>& inject) {
    const int D = HC * N;
    std::vector<double> r((size_t) D), xn((size_t) D), lo((size_t) LR);
    for (int i = 0; i < D; ++i) {
        const int c = i / N, d = i % N;
        r[(size_t) i] = R[(size_t) i] + (apply ? bo[(size_t) d] * 2.0 * sigm(inj[(size_t) c] / HC) : 0.0);
    }
    for (int c = 0; c < HC; ++c) {
        double ss = 0.0;
        for (int d = 0; d < N; ++d) ss += r[(size_t) (c * N + d)] * r[(size_t) (c * N + d)];
        const double rs = 1.0 / std::sqrt(ss / N + eps);
        for (int d = 0; d < N; ++d) xn[(size_t) (c * N + d)] = r[(size_t) (c * N + d)] * wn[(size_t) (c * N + d)] * rs;
    }
    for (int k = 0; k < LR; ++k) {
        double a = 0.0;
        for (int i = 0; i < D; ++i) a += (double) wd[(size_t) k * D + i] * xn[(size_t) i];
        const double x = a / HC;
        lo[(size_t) k] = x * sigm(x);
    }
    inject.assign(HC, 0.0);
    for (int c = 0; c < HC; ++c)
        for (int i = 0; i < D; ++i) inject[(size_t) c] += (double) wi[(size_t) c * D + i] * xn[(size_t) i];
    mixed.assign((size_t) N, 0.0);
    for (int d = 0; d < N; ++d) {
        double s = 0.0;
        for (int c = 0; c < HC; ++c) {
            const size_t i = (size_t) (c * N + d);
            double a = 0.0;
            for (int k = 0; k < LR; ++k) a += (double) wu[i * LR + k] * lo[(size_t) k];
            s += xn[i] * sigm(a);
        }
        mixed[(size_t) d] = s / HC;
    }
}

double rel(const std::vector<double>& want, const std::vector<float>& got) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        num += (want[i] - got[i]) * (want[i] - got[i]);
        den += want[i] * want[i];
    }
    return std::sqrt(num / (den > 0 ? den : 1.0));
}

template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    ck(cudaMalloc(&p, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <class T> std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

int run(int N, int LR) {
    constexpr int T = strata::kernels::kFusedGrMaxT;
    const int D = HC * N;
    const float eps = 1e-6f;
    std::mt19937 rng((unsigned) (N * 7 + LR));
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> R((size_t) T * D), bo((size_t) T * N), inj((size_t) T * HC), wn((size_t) D);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < HC; ++c)
            for (int d = 0; d < N; ++d) R[(size_t) t * D + c * N + d] = g(rng) * std::pow(4.0f, (float) c);   // per-stream scales
    for (auto& x : bo) x = g(rng);
    for (auto& x : inj) x = g(rng);
    for (auto& x : wn) x = 1.0f + 0.1f * g(rng);
    std::vector<float> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = 0.03f * g(rng);
    for (auto& x : wu) x = 0.1f * g(rng);
    for (auto& x : wi) x = 0.02f * g(rng);
    std::vector<float> dqd, dqu, dqi;
    const auto qd = quantize_q8_0(wd, dqd), qu = quantize_q8_0(wu, dqu), qi = quantize_q8_0(wi, dqi);

    float *dR = dev(R), *dBo = dev(bo), *dInj = dev(inj), *dWn = dev(wn);
    const uint16_t* dWd = (const uint16_t*) dev(qd);
    const uint16_t* dWu = (const uint16_t*) dev(qu);
    const uint16_t* dWi = (const uint16_t*) dev(qi);
    float *dRo = nullptr, *dLo = nullptr, *dRs = nullptr, *dIo = nullptr, *dMix = nullptr, *dXn = nullptr;
    ck(cudaMalloc(&dRo, (size_t) T * D * 4), "R_out");
    ck(cudaMalloc(&dLo, (size_t) T * LR * 4), "lo");
    ck(cudaMalloc(&dRs, (size_t) T * HC * 4), "rs");
    ck(cudaMalloc(&dIo, (size_t) T * HC * 4), "inject");
    ck(cudaMalloc(&dMix, (size_t) T * N * 4), "mixed");
    ck(cudaMalloc(&dXn, (size_t) T * D * 4), "xn");

    auto args = [&](int t, bool apply, bool q8) {
        FusedGrArgs a;
        a.R = dR + (size_t) t * D; a.R_out = dRo + (size_t) t * D; a.apply = apply;
        a.bo_prev = dBo + (size_t) t * N; a.inj_prev = dInj + (size_t) t * HC;
        a.w_norm = dWn; a.w_down = dWd; a.w_up = dWu; a.w_inject = dWi; a.eps = eps;
        a.lo = dLo + (size_t) t * LR; a.rs = dRs + (size_t) t * HC; a.inject_out = dIo + (size_t) t * HC;
        a.mixed = dMix + (size_t) t * N; a.n_embd = N; a.hc_lr = LR; a.q8 = q8;
        return a;
    };
    int bad = 0;
    for (int apply = 0; apply < 2; ++apply) {
        // 1. one token against the reference
        std::vector<double> wm, wj;
        std::vector<float> R0(R.begin(), R.begin() + D), bo0(bo.begin(), bo.begin() + N), inj0(inj.begin(), inj.begin() + HC);
        reference(N, LR, R0, apply, bo0, inj0, wn, dqd, dqu, dqi, eps, wm, wj);
        fused_gr_read(args(0, apply, true), nullptr);
        ck(cudaDeviceSynchronize(), "single");
        const double em = rel(wm, host(dMix, (size_t) N)), ej = rel(wj, host(dIo, (size_t) HC));
        const bool ok = em < 1e-4 && ej < 1e-4;   // gr_parity's bound for the BF16 kernels
        std::printf("  %d/%d %s Q8_0 single vs reference: mixed %.2e, inject %.2e %s\n", N, LR,
                    apply ? "apply" : "plain", em, ej, ok ? "pass" : "*** FAIL ***");
        bad += !ok;
        if (!ok) continue;
        // 2. 1..8 tokens in one call, bitwise the single-token calls
        for (int n = 1; n <= T; ++n) {
            std::vector<FusedGrArgs> a((size_t) n);
            for (int t = 0; t < n; ++t) a[(size_t) t] = args(t, apply, true);
            fused_gr_read_multi(a.data(), n, dXn, nullptr);
            ck(cudaDeviceSynchronize(), "multi");
            const auto mm = host(dMix, (size_t) n * N), mi = host(dIo, (size_t) n * HC), ml = host(dLo, (size_t) n * LR);
            const auto mr = host(dRo, (size_t) n * D);
            bool same = true;
            for (int t = 0; t < n && same; ++t) {
                fused_gr_read(a[(size_t) t], nullptr);
                ck(cudaDeviceSynchronize(), "single t");
                const auto sm = host(dMix + (size_t) t * N, (size_t) N), si = host(dIo + (size_t) t * HC, (size_t) HC);
                const auto sl = host(dLo + (size_t) t * LR, (size_t) LR);
                same = std::memcmp(sm.data(), mm.data() + (size_t) t * N, (size_t) N * 4) == 0 &&
                       std::memcmp(si.data(), mi.data() + (size_t) t * HC, (size_t) HC * 4) == 0 &&
                       std::memcmp(sl.data(), ml.data() + (size_t) t * LR, (size_t) LR * 4) == 0;
                if (apply) {
                    const auto sr = host(dRo + (size_t) t * D, (size_t) D);
                    same = same && std::memcmp(sr.data(), mr.data() + (size_t) t * D, (size_t) D * 4) == 0;
                }
            }
            if (!same) {
                std::printf("  %d/%d %s Q8_0 multi T=%d differs from the single-token calls *** FAIL ***\n", N, LR,
                            apply ? "apply" : "plain", n);
                ++bad;
            }
        }
        std::printf("  %d/%d %s Q8_0 multi T=1..%d bitwise the single-token calls: %s\n", N, LR,
                    apply ? "apply" : "plain", T, bad ? "see above" : "pass");
    }
    // 3. the trap, on the reference side: a BF16 rounding of the dequantized weights changes the answer by more
    //    than check 1's tolerance, so check 1 does tell the exact Q8_0 values from a BF16 copy of them.
    {
        auto bf = [](std::vector<float> v) {
            for (auto& x : v) {
                uint32_t u;
                std::memcpy(&u, &x, 4);
                u += 0x7fffu + ((u >> 16) & 1u);
                u &= 0xffff0000u;
                std::memcpy(&x, &u, 4);
            }
            return v;
        };
        std::vector<double> wm, wj, bm, bj;
        std::vector<float> R0(R.begin(), R.begin() + D), bo0(bo.begin(), bo.begin() + N), inj0(inj.begin(), inj.begin() + HC);
        reference(N, LR, R0, false, bo0, inj0, wn, dqd, dqu, dqi, eps, wm, wj);
        reference(N, LR, R0, false, bo0, inj0, wn, bf(dqd), bf(dqu), bf(dqi), eps, bm, bj);
        std::vector<float> bmf(bm.begin(), bm.end());
        const double e = rel(wm, bmf);
        std::printf("  %d/%d BF16 copy vs exact Q8_0 (what MANTISSA_HC_NATIVE changes): mixed %.2e (%s the tolerance)\n",
                    N, LR, e, e > 3e-4 ? "well above" : "*** NOT above ***");
        bad += !(e > 3e-4);
    }
    cudaFree(dR); cudaFree(dBo); cudaFree(dInj); cudaFree(dWn); cudaFree((void*) dWd); cudaFree((void*) dWu);
    cudaFree((void*) dWi); cudaFree(dRo); cudaFree(dLo); cudaFree(dRs); cudaFree(dIo); cudaFree(dMix); cudaFree(dXn);
    return bad;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("fused_gr_q8_parity: no CUDA device - SKIPPED\n");
        return 77;
    }
    int bad = run(2048, 256) + run(2560, 320);
    std::printf("fused_gr_q8_parity: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
