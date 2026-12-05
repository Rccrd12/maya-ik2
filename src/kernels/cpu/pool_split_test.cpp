// src/kernels/cpu/pool_split_test.cpp - the pool's row-split phases (run_split, run_split_multi) against the serial
// expert, many layers in a row, with workers that sleep between phases.
//
// A layer runs two phases back to back (gate/up rows, then down rows).  With MANTISSA_POOL_PARK_WAIT=0 a phase
// does not wait for every worker to park again before the next is published (set below; the default waits): the
// claims carry their batch's epoch, so a worker late from one phase can only fail its claim.  This test is where
// that is checked without a model file: random expert blobs (the arithmetic is the same whatever the bytes), every
// output compared to the serial `s2_expert_vnni_q` bit for bit, across thousands of phases, with a short spin before
// sleep so that workers keep waking up late, and with every batch size from 1 to kMaxSplit experts.
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = strata::kernels::cpu;

int main(int argc, char** argv) {
    int layers = 3000;
    if (argc > 1) layers = std::atoi(argv[1]);
    const cpu::CpuFeatures feat = cpu::cpu_features();
    if (!feat.usable()) {
        std::printf("pool_split_test: CPU lacks %s - SKIPPED\n", feat.reason());
        return 77;
    }
    std::mt19937 rng(1234);
    const int NB = 24;
    std::vector<std::vector<uint8_t>> blobs((size_t) NB, std::vector<uint8_t>((size_t) cpu::BLOB));
    for (auto& b : blobs) for (auto& v : b) v = (uint8_t) rng();
    // the Q2_0 scales are fp16 at the blob's tail: keep them finite and small, so outputs are ordinary numbers
    // (a NaN would still compare bit for bit, but would hide a wrong row behind another NaN)
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f);
    std::vector<float> x((size_t) cpu::MAXT * cpu::H);
    for (auto& v : x) v = ux(rng);
    std::vector<cpu::ActQ> act((size_t) cpu::MAXT);
    for (int t = 0; t < cpu::MAXT; ++t) cpu::act_quant_q8_1(x.data() + (size_t) t * cpu::H, cpu::H, act[(size_t) t]);

    // the serial reference: every (blob, token) pair
    cpu::ExpertScratch ws;
    std::vector<float> ref((size_t) NB * cpu::MAXT * cpu::H);
    for (int b = 0; b < NB; ++b)
        for (int t = 0; t < cpu::MAXT; ++t)
            cpu::s2_expert_vnni_q(blobs[(size_t) b].data(), act[(size_t) t], ref.data() + ((size_t) b * cpu::MAXT + t) * cpu::H, ws);

    // workers sleep between most phases: late wake-ups all the time; no park wait unless the caller asks for it
    const bool keep_park = std::getenv("MANTISSA_POOL_PARK_WAIT") != nullptr;
#ifdef _WIN32
    _putenv_s("MANTISSA_POOL_SPIN_US", "30");   // (MSVC has no setenv)
    if (!keep_park) _putenv_s("MANTISSA_POOL_PARK_WAIT", "0");
#else
    setenv("MANTISSA_POOL_SPIN_US", "30", 1);
    if (!keep_park) setenv("MANTISSA_POOL_PARK_WAIT", "0", 1);
#endif
    cpu::ExpertPool pool(3, false, true);
    std::vector<float> out((size_t) NB * cpu::MAXT * cpu::H);
    int bad = 0;
    for (int it = 0; it < layers && bad == 0; ++it) {
        const int n = 1 + (int) (rng() % (unsigned) cpu::ExpertPool::kMaxSplit);
        std::memset(out.data(), 0xff, out.size() * sizeof(float));
        if (it % 2 == 0) {   // single-token jobs: run_split (modes 1, 2)
            std::vector<cpu::ExpertJob> jobs((size_t) n);
            for (int e = 0; e < n; ++e) {
                jobs[(size_t) e].blob = blobs[(size_t) e].data();
                jobs[(size_t) e].act = &act[(size_t) (e % cpu::MAXT)];
                jobs[(size_t) e].out = out.data() + ((size_t) e * cpu::MAXT + (size_t) (e % cpu::MAXT)) * cpu::H;
            }
            pool.run_split(jobs.data(), n);
            for (int e = 0; e < n; ++e) {
                const size_t o = ((size_t) e * cpu::MAXT + (size_t) (e % cpu::MAXT)) * cpu::H;
                if (std::memcmp(out.data() + o, ref.data() + o, cpu::H * sizeof(float)) != 0) {
                    std::printf("FAIL: layer %d, run_split of %d experts: expert %d differs from serial\n", it, n, e);
                    ++bad;
                    break;
                }
            }
        } else {             // multi-token jobs: run_split_multi (modes 3, 4)
            std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
            for (int e = 0; e < n; ++e) {
                cpu::ExpertJobMulti& j = jobs[(size_t) e];
                j.blob = blobs[(size_t) e].data();
                j.nt = 1 + (int) ((e + it) % 3);
                for (int t = 0; t < j.nt; ++t) {
                    j.act[t] = &act[(size_t) t];
                    j.out[t] = out.data() + ((size_t) e * cpu::MAXT + (size_t) t) * cpu::H;
                }
            }
            pool.run_split_multi(jobs.data(), n);
            for (int e = 0; e < n && bad == 0; ++e)
                for (int t = 0; t < jobs[(size_t) e].nt; ++t) {
                    const size_t o = ((size_t) e * cpu::MAXT + (size_t) t) * cpu::H;
                    if (std::memcmp(out.data() + o, ref.data() + o, cpu::H * sizeof(float)) != 0) {
                        std::printf("FAIL: layer %d, run_split_multi of %d experts: expert %d token %d differs\n", it, n, e, t);
                        ++bad;
                        break;
                    }
                }
        }
    }
    std::printf("pool_split_test: %d layers, %s\n", layers, bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
