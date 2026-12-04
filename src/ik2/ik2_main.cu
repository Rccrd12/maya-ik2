// src/ik2/ik2_main.cu - maya-ik2: Inkling 2 (thinkingmachines/Inkling-2-Small, 594B / ~17B active) on one or two
// GPUs, from an `inkling2` GGUF in llama.cpp PR #32187's layout (docs/INKLING2.md; unsloth/Inkling-2-Small-GGUF's
// files: NVFP4, IQ3_XXS / IQ4_XS and Q*_K experts).
//
//   * The dense weights (attention, router, head) decoded once to FP16 in VRAM (the router in F32); cuBLAS' FP16 GEMMs
//     with F32 sums.  The attention (relative bias, sinks, sliding window, L2 clips) fused: an mma.sync kernel, and a
//     wgmma one on Hopper (sm_90a); the KV cache in FP16 (IK2_KV=fp8: E4M3).
//   * The routed experts as the GGUF holds them, all in pinned host memory (~323 GiB for UD-Q4_K_XL), and a cache of
//     them in VRAM (--cache-gb, at most what the GPU has room for).  A prompt goes through layer by layer in passes of
//     up to 16384 tokens, so each pass streams every expert it misses once, the next layer's prefetched while this one
//     runs; a scan-resistant eviction keeps a pass from flushing the cache.  IK2_WARM fills the cache at load with the
//     experts tokens pick most (a profile written with IK2_POP_OUT).
//   * Decode a token at a time; with IK2_CPU=1 a missing expert is computed on the CPU (AVX-512) when that is sooner
//     than its copy.  Two GPUs (--gpus 2): IK2_EP=1 deals each layer's experts to both (expert parallel - each with its
//     own cache and PCIe link), else the layers are split between them.
//
//   maya-ik2 --model FIRST-SHARD.gguf --serve [--max-context 262144] [--cache-gb 60] [--gpus 1] [--threads 8]
//            [--eos a,b]
//   maya-ik2 --model FIRST-SHARD.gguf --tokens 1,2,3|@FILE [--gen N] [--chunk 2048] [--dump DIR]
// --serve: Maya's engine protocol on stdin / stdout (serve/server.py's StrataEngine: INFO / READY, GEN, PP, T, DONE,
// STOP); --serve-ik2 the older @-line one.  --dump: each layer's output (blk.L.out) and the log-probabilities of every
// prompt position, F32 raw files ([T][C], [T][n_vocab]) - what tools/ik2_compare.py holds against ref/inkling2.py's
// seams.  Settings (IK2_*): docs/SETTINGS.md.
#include "ik2_cpu.hpp"
#include "ik2_cpu_deep.hpp"
#include "ik2_draft.hpp"
#include "ik2_kernels.cuh"
#include "strata/artifact/gguf_reader.hpp"

#include <cublas_v2.h>
#ifndef STRATA_USE_HIP
#include <cuda.h>   // (the driver API: Vmm below)
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
// a spin's pause: _mm_pause comes with windows.h under MSVC, gcc / clang need immintrin.h named
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define IK2_SPIN_PAUSE() _mm_pause()
#elif defined(__aarch64__)
#define IK2_SPIN_PAUSE() __asm__ __volatile__("yield")
#else
#define IK2_SPIN_PAUSE() ((void) 0)
#endif

#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
static inline cudaError_t memPrefetchAsyncCompat(const void* devPtr, size_t count, int dstDevice, cudaStream_t stream = 0) {
    cudaMemLocation loc{};
    if (dstDevice < 0) {
        loc.type = cudaMemLocationTypeHost;
        loc.id = 0;
    } else {
        loc.type = cudaMemLocationTypeDevice;
        loc.id = dstDevice;
    }
    return cudaMemPrefetchAsync(devPtr, count, loc, 0, stream);
}
#define cudaMemPrefetchAsync memPrefetchAsyncCompat

static inline cudaError_t memAdviseCompat(const void* devPtr, size_t count, cudaMemoryAdvise advice, int device) {
    cudaMemLocation loc{};
    if (device < 0) {
        loc.type = cudaMemLocationTypeHost;
        loc.id = 0;
    } else {
        loc.type = cudaMemLocationTypeDevice;
        loc.id = device;
    }
    return cudaMemAdvise(devPtr, count, advice, loc);
}
#define cudaMemAdvise memAdviseCompat
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <fstream>
#include <functional>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <memory>
#include <string>
#include <thread>
#include <csignal>
#include <iostream>
#include <random>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

namespace k = ik2::k;
// A fatal error ends the engine at once: stdout and stderr are flushed, then out WITHOUT std::exit - its flush of every
// stdio stream takes stdin's lock, which the --serve reader thread holds while it waits for input, and its static
// destructors may wait on the GPU while our threads still use it (from the original Maya, #1136).
[[noreturn]] inline void fatal_exit() {
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(1);
}

#define CU(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "maya-ik2: %s: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            fatal_exit();                                                                                  \
        }                                                                                                  \
    } while (0)
#define CB(x)                                                                                              \
    do {                                                                                                   \
        cublasStatus_t e_ = (x);                                                                           \
        if (e_ != CUBLAS_STATUS_SUCCESS) {                                                                 \
            std::fprintf(stderr, "maya-ik2: %s: cuBLAS status %d (line %d)\n", #x, (int) e_, __LINE__);    \
            fatal_exit();                                                                                  \
        }                                                                                                  \
    } while (0)

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "maya-ik2: %s\n", m.c_str());
    fatal_exit();
}

std::string fmt_gib(size_t b) {
    char m[32];
    std::snprintf(m, sizeof m, "%.2f GiB", b / 1073741824.0);
    return m;
}
std::string g_fit_hint;   // the start's note when the experts did not fit, for the late check
bool g_serve_note = false;   // --serve (Maya's protocol): notes also as NOTE lines, which serve/server.py prints
// a line for the log, and under --serve the same as a NOTE (the server relays NOTE, INFO and VRAM lines only)
void note(const std::string& m) {
    std::printf("%s\n", m.c_str());
    if (g_serve_note) std::printf("NOTE maya-ik2: %s\n", m.c_str());
    std::fflush(stdout);
}

// ---- plug and play (IK2_AUTO): settings the engine picks for itself where a setting was left unset
// An environment variable set only when the user (or a launcher) has not set it: what they set by hand always wins.
// True when it was set here.
bool env_default(const char* name, const char* value) {
    if (std::getenv(name)) return false;
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 0);
#endif
    return true;
}
// The physical cores this process may run on (SMT siblings counted once); 0 when not known.
int physical_core_count() {
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (!len) return 0;
    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(),
                                         &len))
        return 0;
    int n = 0;
    for (const char *p = buf.data(), *end = p + len; p < end;) {
        const auto* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p;
        if (e->Relationship == RelationProcessorCore) ++n;
        p += e->Size;
    }
    return n;
#else
    std::vector<std::pair<long, long>> seen;   // (package, core) of every logical CPU this process may run on
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return 0;
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (!CPU_ISSET(i, &set)) continue;
        long v[2] = {-1, -1};
        const char* what[2] = {"physical_package_id", "core_id"};
        for (int j = 0; j < 2; ++j) {
            char path[96];
            std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", i, what[j]);
            if (std::FILE* f = std::fopen(path, "r")) {
                if (std::fscanf(f, "%ld", &v[j]) != 1) v[j] = -1;
                std::fclose(f);
            }
        }
        if (v[0] < 0 || v[1] < 0) return 0;   // (no topology: not known)
        if (std::find(seen.begin(), seen.end(), std::make_pair(v[0], v[1])) == seen.end()) seen.push_back({v[0], v[1]});
    }
    return (int) seen.size();
#endif
}
// The host's memory, in bytes (0: not known).  free: the RAM free now (Windows: the standby list counts); commit: what
// can still be committed - Windows: RAM + page file left (pinned memory is committed: past it an allocation fails);
// Linux: MemAvailable + SwapFree; total: the RAM in all.
struct HostRam {
    size_t free = 0, commit = 0, total = 0;
};
HostRam host_ram() {
    HostRam r;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) r.free = ms.ullAvailPhys, r.commit = ms.ullAvailPageFile, r.total = ms.ullTotalPhys;
#else
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        double kb = 0, swap = 0;
        while (std::fgets(line, sizeof line, f)) {
            if (std::sscanf(line, "MemAvailable: %lf kB", &kb) == 1) r.free = (size_t) (kb * 1024);
            else if (std::sscanf(line, "MemTotal: %lf kB", &kb) == 1) r.total = (size_t) (kb * 1024);
            else if (std::sscanf(line, "SwapFree: %lf kB", &kb) == 1) swap = kb;
        }
        std::fclose(f);
        r.commit = r.free + (size_t) (swap * 1024);
    }
#endif
    return r;
}
// Host -> GPU copy speed in GB/s over pinned memory (the best of a few 64 MiB copies; 0 when it cannot be measured).
double h2d_gbps() {
    const size_t n = (size_t) 64 << 20;
    void* h = nullptr;
    void* d = nullptr;
    if (cudaHostAlloc(&h, n, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    if (cudaMalloc(&d, n) != cudaSuccess) {
        cudaGetLastError();
        cudaFreeHost(h);
        return 0;
    }
    std::memset(h, 0, n);
    double best = 1e30;
    for (int i = 0; i < 4; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if (cudaMemcpy(d, h, n, cudaMemcpyHostToDevice) != cudaSuccess) break;
        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    cudaFree(d);
    cudaFreeHost(h);
    cudaGetLastError();
    return best < 1e29 && best > 0 ? n / best / 1e9 : 0;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// NVML, the driver's management library, loaded at run time (no link to it), kept open once asked: whether a monitor
// is on the GPU, and how much of its memory every process together uses.  A host without it (AMD, no NVML) knows
// neither.
struct Nvml {
    using init_t = int (*)();                                // (nvmlReturn_t: 0 is NVML_SUCCESS)
    using by_bus_t = int (*)(const char*, void**);           // (nvmlDevice_t is a pointer)
    using active_t = int (*)(void*, int*);                   // (nvmlEnableState_t: 1 enabled)
    struct Mem {
        unsigned long long total, free, used;                // (nvmlMemory_t)
    };
    using mem_t = int (*)(void*, Mem*);
    active_t active = nullptr;
    mem_t mem = nullptr;
    void* dev = nullptr;
    int tried = -1;   // the device asked for (-1: none yet)

    bool open(int d) {
        if (tried >= 0) return tried == d && dev;
        tried = d;
        char bus[32] = {};
        if (cudaDeviceGetPCIBusId(bus, (int) sizeof bus, d) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
#ifdef _WIN32
        HMODULE lib = LoadLibraryA("nvml.dll");
        if (!lib) return false;
        auto sym = [&](const char* n) { return (void*) GetProcAddress(lib, n); };
#else
        void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return false;
        auto sym = [&](const char* n) { return dlsym(lib, n); };
#endif
        const auto init = (init_t) sym("nvmlInit_v2");
        const auto by_bus = (by_bus_t) sym("nvmlDeviceGetHandleByPciBusId_v2");
        active = (active_t) sym("nvmlDeviceGetDisplayActive");
        mem = (mem_t) sym("nvmlDeviceGetMemoryInfo");
        if (!init || !by_bus || init() != 0) return false;   // (the library stays loaded: NVML's own handles live in it)
        void* h = nullptr;
        if (by_bus(bus, &h) != 0) return false;
        dev = h;
        return true;
    }
    // 1: a monitor is on the GPU, 0: none, -1: not known
    int display() const {
        int on = 0;
        return dev && active && active(dev, &on) == 0 ? (on ? 1 : 0) : -1;
    }
    // the GPU's memory and what all its processes use, in bytes (false: not known)
    bool memory(uint64_t& total, uint64_t& used) const {
        Mem m{};
        if (!dev || !mem || mem(dev, &m) != 0) return false;
        total = m.total, used = m.used;
        return true;
    }
};
Nvml g_nvml;

// Whether a monitor is on CUDA device d (NVML's "display active"): 1 yes, 0 no, -1 not known.
int display_active(int d) {
    return g_nvml.open(d) ? g_nvml.display() : -1;
}

// This process's memory that Windows keeps in host memory for the GPU (the "GPU Process Memory" performance counter's
// Non Local Usage, read through pdh.dll, loaded at run time): the pinned experts, and any device buffer WDDM placed
// there for want of room - which the GPU then reads and writes over PCIe.  Windows only; elsewhere ok() is false.
// (DXGI's QueryVideoMemoryInfo does not see a buffer moved: it counts where memory was asked for, not where it is.)
struct HostPlaced {
#ifdef _WIN32
    using open_t = LONG(WINAPI*)(LPCWSTR, DWORD_PTR, HANDLE*);
    using add_t = LONG(WINAPI*)(HANDLE, LPCWSTR, DWORD_PTR, HANDLE*);
    using collect_t = LONG(WINAPI*)(HANDLE);
    struct Value {
        DWORD status;
        LONGLONG large;   // (PDH_FMT_COUNTERVALUE with PDH_FMT_LARGE: the status, then the value's union)
    };
    using value_t = LONG(WINAPI*)(HANDLE, DWORD, DWORD*, Value*);
    collect_t collect = nullptr;
    value_t value = nullptr;
    HANDLE query = nullptr, counter = nullptr;
#endif
    bool ok() const {
#ifdef _WIN32
        return counter != nullptr;
#else
        return false;
#endif
    }
    void open(int d) {
#ifdef _WIN32
        if (query) return;
        cudaDeviceProp pr{};
        if (cudaGetDeviceProperties(&pr, d) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        LUID luid;
        std::memcpy(&luid, pr.luid, sizeof luid);
        HMODULE lib = LoadLibraryA("pdh.dll");
        if (!lib) return;
        const auto open_q = (open_t) GetProcAddress(lib, "PdhOpenQueryW");
        const auto add = (add_t) GetProcAddress(lib, "PdhAddEnglishCounterW");
        collect = (collect_t) GetProcAddress(lib, "PdhCollectQueryData");
        value = (value_t) GetProcAddress(lib, "PdhGetFormattedCounterValue");
        if (!open_q || !add || !collect || !value || open_q(nullptr, 0, &query) != 0) return;
        wchar_t path[160];
        std::swprintf(path, 160, L"\\GPU Process Memory(pid_%lu_luid_0x%08lX_0x%08lX_phys_0)\\Non Local Usage",
                      (unsigned long) GetCurrentProcessId(), (unsigned long) luid.HighPart, (unsigned long) luid.LowPart);
        HANDLE c = nullptr;
        if (add(query, path, 0, &c) != 0) return;
        counter = c;
#else
        (void) d;
#endif
    }
    // the bytes now (false: not known)
    bool bytes(uint64_t& b) const {
#ifdef _WIN32
        Value v{};
        if (!counter || collect(query) != 0 || value(counter, 0x00000400 /* PDH_FMT_LARGE */, nullptr, &v) != 0 || v.status > 1)
            return false;
        b = (uint64_t) std::max<LONGLONG>(0, v.large);
        return true;
#else
        (void) b;
        return false;
#endif
    }
};
HostPlaced g_host_placed;

bool g_vram_log = false;   // IK2_VRAM_LOG=1: the GPU's memory on stderr at load, each request's start and end
void vram_log(const char* when) {
    uint64_t t = 0, u = 0, n = 0;
    if (!g_vram_log || !g_nvml.memory(t, u)) return;
    const double t0 = now();
    g_host_placed.bytes(n);
    const double ms = (now() - t0) * 1e3;
    std::fprintf(stderr, "vram %s: %llu MiB used of %llu, %lld free; this process: %llu MiB in host memory (read in %.1f ms)\n",
                 when, (unsigned long long) (u >> 20), (unsigned long long) (t >> 20),
                 (long long) (t >> 20) - (long long) (u >> 20), (unsigned long long) (n >> 20), ms);
    std::fflush(stderr);
}

// ---- the files

struct Shards {
    std::vector<std::unique_ptr<strata::GgufFile>> files;
    std::vector<std::string> paths;
    std::map<std::string, std::pair<int, const strata::TensorInfo*>> by_name;

    explicit Shards(const std::string& first) {
        std::vector<std::string> ps{first};
        const size_t at = first.find("-00001-of-");
        if (at != std::string::npos) {
            const int n = std::atoi(first.c_str() + at + 10);
            for (int i = 2; i <= n; ++i) {
                char num[16];
                std::snprintf(num, sizeof num, "%05d", i);
                std::string p = first;
                p.replace(at + 1, 5, num);
                ps.push_back(p);
            }
        }
        for (const auto& p : ps) {
            files.emplace_back(new strata::GgufFile(p));
            paths.push_back(p);
            for (const auto& t : files.back()->tensors()) by_name[t.name] = {(int) files.size() - 1, &t};
        }
    }
    const strata::TensorInfo* info(const std::string& n) const {
        auto it = by_name.find(n);
        return it == by_name.end() ? nullptr : it->second.second;
    }
    const uint8_t* data(const std::string& n) const {
        auto it = by_name.find(n);
        if (it == by_name.end()) die("no tensor " + n);
        return files[it->second.first]->tensor_data(*it->second.second);
    }
    uint64_t file_offset(const std::string& n) const {
        auto it = by_name.find(n);
        return files[it->second.first]->data_start() + it->second.second->offset;
    }
    int file_of(const std::string& n) const { return by_name.at(n).first; }
    double num(const std::string& key) const {
        const auto* v = files[0]->get(key);
        if (!v) die("no key " + key);
        return v->num();
    }
    const strata::MetaValue* get(const std::string& key) const { return files[0]->get(key); }
};

size_t tensor_bytes(const strata::TensorInfo& t) {
    // (the blocks decoded here first: strata's block_geometry names NVFP4 but has no geometry for it)
    if (k::block_values((int) t.type)) return (size_t) (t.elements() / k::block_values((int) t.type)) * k::block_bytes((int) t.type);
    int e = 0, b = 0;
    if (!strata::block_geometry(t.type, e, b)) die(std::string("type ") + t.type_name() + " of " + t.name);
    return (size_t) (t.elements() / e) * b;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---- the model

struct Config {
    int n_layer, C, H, KV, D, E, K, F, window, d_rel, extent, extent_swa, block, n_vocab, n_rows;
    // A looped model (Inkling-2-Mini): the layers core0 .. core1 - 1 (whole blocks) run n_pass times a token, so a
    // token is n_visit layer visits (n_layer without a loop).  rank: the rank of the loop's message gates.
    int n_visit = 0, n_pass = 1, core0 = 0, core1 = 0, rank = 0;
    float eps, route_scale, qk_clip, rel_clip, alpha, n_floor, gate_cap, up_cap, logit_cap;
    std::vector<bool> sliding;   // by layer
};

// a dense matrix as the GGUF holds it, in VRAM: its blocks [N][K]
struct Mat {
    // (IK2_DENSE=q8 with Q8_0 blocks and K a multiple of 128: the blocks taken apart - the int8 values [N][K] and the
    //  blocks' FP16 scales [N][K / 32] - which a warp reads 128 values an instruction; raw is then null)
    int8_t* q8 = nullptr;
    uint16_t* q8d = nullptr;
    uint8_t* raw = nullptr;     // IK2_DENSE=q8: the blocks, one token's products straight over them
    uint16_t* f16 = nullptr;    // else (the default): an FP16 copy, every product a cuBLAS GEMM - measured faster on an
    int type = 0, N = 0, K = 0; // RTX PRO 6000 (16 against 21 ms a token), for 4 GiB more VRAM
};

struct Layer {
    int dev = 0;   // the GPU it runs on (--gpus: the layers in equal runs)
    bool sliding;
    // FP16 [out][in] (fused projections on !g_dense_q8, or when quant types match on g_dense_q8)
    Mat wq, wk, wv, wr, wgate, wo;
    Mat wqkvrg, wqrg, wk_dyn, wv_dyn;
    uint16_t *sink16 = nullptr;                    // F16 [H][C] (used in g_dense_q8; fused in !g_dense_q8)
    uint16_t *router16 = nullptr;                  // F16 [E][C]
    float *probs_b;                                // F32 [E]
    float *attn_norm, *q_in_norm, *k_in_norm, *v_in_norm, *ffn_norm;
    float *q_clip, *r_clip, *rel_proj;             // [H][D], [H][d_rel], [extent][d_rel]
    float *res_score, *ffn_res_score;              // [nq][C], [C]
    int n_res_q;
    float *sc_k, *sc_v, *sc_attn, *sc_mlp;         // [C'][4]
    uint16_t *sc_k_dyn16 = nullptr, *sc_v_dyn16 = nullptr;   // F16 [KV * 4][C] (used in g_dense_q8; fused in !g_dense_q8)
    // the experts: types, bytes an expert, host blocks, scales (host)
    int ty[3];
    size_t eb[3];            // bytes of a role's part of an expert
    size_t stride[3];        // bytes between two experts' parts in host[r] (eb, or 2 eb in a fused gate_up, or slot_bytes)
    const uint8_t* host[3];
    bool host_contig = false;
    size_t slot_bytes = 0;
    std::vector<float> scale[3];                   // empty: 1
    // a looped core's layer: its later passes' message gates by module (0 q's, 1 k's, 2 v's, 3 the MoE's) -
    // down [rank][2 C], forget and gain [rank][C] - and the four messages' queries [4][C] in that order (F32)
    float *lp_down[4] = {}, *lp_forget[4] = {}, *lp_gain[4] = {}, *lp_query = nullptr;
    uint16_t* lp_bf[4][3] = {};
    // the resident token path (every expert in VRAM): where each expert's blocks are, and the experts' scales, on the
    // device ([E] each; a scale's null: 1)
    uint8_t* tier_cold = nullptr;
    const uint8_t** tab_blob = nullptr;
    float* tab_sc[3] = {};
    std::vector<const uint8_t*> tab_h;             // (tab_blob on the host: a short prompt's groups)
    // the state: of the visit being run (bind_visit)
    uint16_t *kc = nullptr, *vc = nullptr;         // FP16 [kv_cap][KV * D] (IK2_KV=f16)
    uint8_t *kc8 = nullptr, *vc8 = nullptr;        // FP8 E4M3 [kv_cap][KV * D] (IK2_KV=fp8)
    int kv_cap = 0;
    const int* page_table = nullptr;               // device [g_kv_max_pages] for paged global KV (null if unpaged/sliding)
    float *h_k, *h_v, *h_attn, *h_mlp;             // conv histories [3][C']
    float *rec_old[4] = {}, *rec_x[4] = {};        // (speculative) the convs' histories and inputs of a verify window
};

// Multi-slot serving (--parallel N): global visits share a paged KV pool (kKvPageSize = 256 positions/page),
// while sliding visits and conv histories are contiguous [g_parallel][...] per slot.
constexpr int kMaxParallel = 8;
int g_parallel = 1;
int g_kv_total_pages = 0;       // physical pages in shared global KV pool (0 when g_parallel == 1)
int g_kv_max_pages = 0;         // max logical pages per slot
int* g_kv_pt_d = nullptr;       // device [g_parallel][g_kv_max_pages] page tables (null when g_parallel == 1)

// A layer visit and its own state.  Without a loop a visit is a layer; a looped core's layer is visited once a pass,
// each time with that visit's K / V cache and conv histories (the weights, and the experts in the cache, are the
// layer's).  bind_visit() points the layer's state at a visit's (and slot's) before it runs.
struct Visit {
    int l = 0;        // the layer
    int pass = 0;     // the core's pass (0: its first, or a layer outside the core)
    uint16_t *kc = nullptr, *vc = nullptr;
    uint8_t *kc8 = nullptr, *vc8 = nullptr;
    int kv_cap = 0;
    float *h_k = nullptr, *h_v = nullptr, *h_attn = nullptr, *h_mlp = nullptr;
    float *rec_old[4] = {}, *rec_x[4] = {};
};

struct Model {
    Config c;
    std::vector<Layer> L;
    std::vector<Visit> V;   // the visits of a token, in order
    Mat out_w;            // [n_rows][C]
    float *out_norm, *out_res_score, *embd_norm;
    float* lp_query_all = nullptr;   // a looped core's message queries, layer by layer ([n_core][4][C]: Layer::lp_query's)
    const uint8_t* embd;  // host Q8_0 [n_rows][C]
    int embd_type;
};

inline Layer& bind_visit(Model& M, int v, int slot = 0) {
    const Visit& Vi = M.V[v];
    Layer& Ly = M.L[Vi.l];
    const size_t C = M.c.C, KD = (size_t) M.c.KV * M.c.D;
    const size_t kv_off = (Ly.sliding && slot > 0) ? (size_t) slot * Vi.kv_cap * KD : 0;
    Ly.kc = Vi.kc ? Vi.kc + kv_off : nullptr;
    Ly.vc = Vi.vc ? Vi.vc + kv_off : nullptr;
    Ly.kc8 = Vi.kc8 ? Vi.kc8 + kv_off : nullptr;
    Ly.vc8 = Vi.vc8 ? Vi.vc8 + kv_off : nullptr;
    Ly.kv_cap = Vi.kv_cap;
    Ly.page_table = (!Ly.sliding && g_kv_pt_d) ? (g_kv_pt_d + (size_t) slot * g_kv_max_pages) : nullptr;
    Ly.h_k = Vi.h_k + (size_t) slot * 3 * KD;
    Ly.h_v = Vi.h_v + (size_t) slot * 3 * KD;
    Ly.h_attn = Vi.h_attn + (size_t) slot * 3 * C;
    Ly.h_mlp = Vi.h_mlp + (size_t) slot * 3 * C;
    for (int i = 0; i < 4; ++i) Ly.rec_old[i] = Vi.rec_old[i], Ly.rec_x[i] = Vi.rec_x[i];
    return Ly;
}

// ---- the device helpers

cublasHandle_t g_blas;
cudaStream_t g_s;
cudaStream_t g_cs;          // the experts' copies of the token path, beside the compute stream
cudaEvent_t g_ev;
bool g_overlap = true;      // IK2_OVERLAP=0: the copies on the compute stream, before the experts
// The CPU lane (IK2_CPU=1: on): a missing NVFP4 expert computed in host memory by the pool while the others' blocks
// are copied; its own blocks follow on the copy stream without being waited for ("lazy"), so it is in VRAM next time.
ik2::cpu::Pool* g_pool = nullptr;
double g_hp[4] = {};   // IK2_HOSTPROF: one-token forward()s: host time in the route syncs, the CPU lane waits, all, calls
bool g_lane_batch = !getenv("IK2_LANE_BATCH") || std::atoi(getenv("IK2_LANE_BATCH"));   // see forward()
double g_t_cpu_f[2] = {0.5e-3, 1.0e-3};   // seconds an expert on the pool, NVFP4 and Q8_0 (measured as it runs)
double& g_t_cpu = g_t_cpu_f[0];
bool g_cpu_q8 = false;                     // IK2_CPU_Q8=1: Q8_0 experts on the CPU lane too
double g_t_up = 0.36e-3;   // seconds an expert: the pool's (measured as it runs), the link's
uint64_t g_n_cpu = 0, g_n_wait = 0;
double g_cpu_busy = 0;   // the CPU lane's batches: their time in all, how many
long g_cpu_batches = 0;
bool g_lazy_cpu = false;   // IK2_LAZY_CPU=1: an expert still arriving from a lazy copy computed on the CPU
int g_lazy_max = 0, g_lazy_per = 0;   // IK2_LAZY_MAX, IK2_LAZY_PER: lazy batches in flight, lazy copies a call (0: any)
cudaStream_t g_ls = nullptr;          // IK2_LAZY_STREAM=1: lazy copies on their own stream
bool g_cpu_lazy = true;   // IK2_CPU_LAZY=0: a CPU-computed expert is not copied in afterwards (the link carries less)
constexpr int kRing = 256;
cudaEvent_t g_ring[kRing];                   // a lazy batch's end on the copy stream, by sequence number
uint64_t g_seq_next = 1, g_seq_done = 0;
void lazy_poll() {
    while (g_seq_done + 1 < g_seq_next && cudaEventQuery(g_ring[(g_seq_done + 1) % kRing]) == cudaSuccess) ++g_seq_done;
}

// IK2_PROF=1: the stream waited for at each phase's end, its time added to the phase (slower, but where it goes)
bool g_prof = false;
bool g_mv = true;   // IK2_MV=0: a few tokens' experts through the FP16 GEMMs too
// How often each expert is picked by a token (prefill and decode), [n_layer * E]: IK2_POP_OUT=FILE writes it at
// the end (int32 n_layer, int32 E, then uint64 counts); IK2_WARM=FILE fills the expert cache with the most picked
// experts at load, so the first requests do not start from an empty cache.
std::vector<uint64_t> g_pop;
int g_pop_E = 0;
void pop_count(int l, const int* top, int S) {
    if (g_pop.empty()) return;
    for (int i = 0; i < S; ++i) ++g_pop[(size_t) l * g_pop_E + top[i]];
}
void pop_dump() {
    const char* f = getenv("IK2_POP_OUT");
    if (!f || g_pop.empty()) return;
    FILE* o = std::fopen(f, "wb");
    if (!o) return;
    const int32_t hdr[2] = {(int32_t) (g_pop.size() / g_pop_E), (int32_t) g_pop_E};
    std::fwrite(hdr, 4, 2, o);
    std::fwrite(g_pop.data(), 8, g_pop.size(), o);
    std::fclose(o);
}
int g_pop_E_ep = 0;
// IK2_EP=1 with --gpus 2: expert parallel. Every layer's attention and dense weights (and the KV cache) on GPU 0;
// expert e of every layer belongs to GPU e & 1, each GPU with its own cache over all layers and its own PCIe link.
// In decode a layer's picks go to their GPUs at once, both links copying the misses side by side.
bool g_ep = false;
cudaEvent_t g_ep_x, g_ep_cp[2], g_ep_done;
// IK2_TP=1 with --gpus 2: the experts tensor-parallel instead. GPU d holds half of every expert: rows [d F/2, ..) of
// gate and up and rows [d C/2, ..) of down, so every miss is half on each link. A layer: each GPU its half of h
// (gate/up/SwiGLU), the halves swapped (P2P), each GPU its half of the output rows (down), concatenated on GPU 0.
// Attention, dense weights and the KV cache on GPU 0 as with IK2_EP.
bool g_tp = false;
cudaEvent_t g_tp_h[2];
int g_tp_F = 0, g_tp_C = 0;
inline bool dual() { return g_ep || g_tp; }
// which GPU an expert belongs to, [n_layer * E]: IK2_EP_SPLIT = GPU 1's share of the picks (0.5; GPU 0 also holds the
// attention, the dense weights and the KV cache). With IK2_WARM's profile each layer's experts are dealt by how often
// they are picked, so the two GPUs' shares come out as asked; without it by a hash of the expert.
std::vector<uint8_t> g_ep_own;
inline int ep_owner(int l, int e) { return g_ep_own[(size_t) l * g_pop_E_ep + e]; }
bool g_flash = true;   // IK2_FLASH=0: the prefill's attention (FP16 KV) through the logits in memory and cuBLAS, not fused
int g_n_sm = 0;
bool g_group = true;   // IK2_GROUP=0: 2 .. 8 tokens' experts a slot at a time, their attention a head at a time
bool g_group_exp = true, g_group_attn = true;   // (IK2_GROUP=1: the experts grouped only, 2: the attention only)
FILE* g_trace = nullptr;   // IK2_TRACE=FILE: each layer's picks, records of int32 (layer, T, K, T x K experts)
struct Prof {
    double attn = 0, route = 0, upload = 0, experts = 0, rest = 0;
    double t = 0;
    void start() {
        if (g_prof) cudaStreamSynchronize(g_s), t = now();
    }
    void lap(double& acc) {
        if (!g_prof) return;
        cudaStreamSynchronize(g_s);
        const double n = now();
        acc += n - t;
        t = n;
    }
} g_pf;

template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CU(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
    return p;
}

// VRAM that can be given back piece by piece: one range of addresses reserved, the memory mapped into it in chunks
// (CUDA's virtual memory management, the driver's functions looked up at run time).  The expert cache's slots live in
// such a range when the cache follows Windows' budget (IK2_VRAM_FOLLOW): the chunks past the slots still in use are
// given back to the driver and mapped again later at the same addresses, so no pointer to a slot ever changes.
#ifdef STRATA_USE_HIP
// The AMD build has no driver entry points to look up: Vmm never opens there, so IK2_VRAM_FOLLOW and IK2_KV_GROW stay
// off and the cache and the KV keep plain allocations, as before both existed.  Same members as CUDA's, for the callers.
using CUdeviceptr = unsigned long long;
using CUmemGenericAllocationHandle = unsigned long long;
constexpr int CUDA_SUCCESS = 0;
struct Vmm {
    bool ok = false;
    int dev = -1;
    size_t gran = 0;
    bool open(int) { return false; }
    int reserve(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) { return 1; }
    int unreserve(CUdeviceptr, size_t) { return 1; }
    bool map_chunk(CUdeviceptr, size_t, CUmemGenericAllocationHandle&) { return false; }
    void unmap_chunk(CUdeviceptr, size_t, CUmemGenericAllocationHandle) {}
};
#else
struct Vmm {
    decltype(&::cuMemGetAllocationGranularity) granularity = nullptr;
    decltype(&::cuMemAddressReserve) reserve = nullptr;
    decltype(&::cuMemAddressFree) unreserve = nullptr;
    decltype(&::cuMemCreate) create = nullptr;
    decltype(&::cuMemRelease) release = nullptr;
    decltype(&::cuMemMap) map = nullptr;
    decltype(&::cuMemUnmap) unmap = nullptr;
    decltype(&::cuMemSetAccess) access = nullptr;
    decltype(&::cuDeviceGetAttribute) attribute = nullptr;
    bool ok = false;
    int dev = -1;
    size_t gran = 0;

    bool open(int d) {
        if (ok) return dev == d;
#if !defined(CUDART_VERSION) || CUDART_VERSION < 12050
        (void) d;
        return false;   // (cudaGetDriverEntryPointByVersion: CUDA 12.5 on)
#else
        auto get = [](const char* name, void** fn) {
            cudaDriverEntryPointQueryResult r{};
            if (cudaGetDriverEntryPointByVersion(name, fn, 12000, cudaEnableDefault, &r) != cudaSuccess ||
                r != cudaDriverEntryPointSuccess) {
                cudaGetLastError();
                *fn = nullptr;
                return false;
            }
            return true;
        };
        bool all = get("cuMemGetAllocationGranularity", (void**) &granularity) &&
                   get("cuMemAddressReserve", (void**) &reserve) && get("cuMemAddressFree", (void**) &unreserve) &&
                   get("cuMemCreate", (void**) &create) && get("cuMemRelease", (void**) &release) &&
                   get("cuMemMap", (void**) &map) && get("cuMemUnmap", (void**) &unmap) &&
                   get("cuMemSetAccess", (void**) &access) && get("cuDeviceGetAttribute", (void**) &attribute);
        if (!all) return false;
        int vmm = 0;
        if (attribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) d) != CUDA_SUCCESS || !vmm)
            return false;
        CUmemAllocationProp pr = prop(d);
        if (granularity(&gran, &pr, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || !gran) return false;
        dev = d;
        return ok = true;
#endif
    }
    static CUmemAllocationProp prop(int d) {
        CUmemAllocationProp pr{};
        pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        pr.location.id = d;
        return pr;
    }
    // one chunk of `bytes` at `at`, readable and writable by the device (false: no memory for it, nothing changed)
    bool map_chunk(CUdeviceptr at, size_t bytes, CUmemGenericAllocationHandle& h) {
        CUmemAllocationProp pr = prop(dev);
        if (create(&h, bytes, &pr, 0) != CUDA_SUCCESS) return false;
        if (map(at, bytes, 0, h, 0) != CUDA_SUCCESS) {
            release(h);
            return false;
        }
        CUmemAccessDesc ad{};
        ad.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        ad.location.id = dev;
        ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (access(at, bytes, &ad, 1) != CUDA_SUCCESS) {
            unmap(at, bytes);
            release(h);
            return false;
        }
        return true;
    }
    void unmap_chunk(CUdeviceptr at, size_t bytes, CUmemGenericAllocationHandle h) {
        if (unmap(at, bytes) != CUDA_SUCCESS || release(h) != CUDA_SUCCESS) die("VRAM: a chunk of the expert cache not given back");
    }
};
#endif
Vmm g_vmm;

// Y [T][N] (ldy) = X [T][K] FP16 . W [N][K]^T FP16, F32 sums
void gemm16(const uint16_t* W, int N, int Kd, const uint16_t* X, int T, float* Y, int ldy, float beta = 0.0f) {
    const float one = 1.0f;
    CB(cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, Kd, &one, W, CUDA_R_16F, Kd, X, CUDA_R_16F, Kd, &beta, Y,
                    CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

uint8_t* g_stage = nullptr;   // a raw tensor on its way to its FP16 decode
size_t g_stage_bytes = 0;

bool g_dense_q8 = false;
// IK2_DENSE_MV=1: keep a layer's dense matrices as planar Q8_0 (int8 values + FP16 block scales) *as well as* the
// FP16 copy, and take a token's product over the planar form (k::mv_q8p, a warp a row) instead of a hipBLAS f16
// GEMM.  A Q8_0 matrix is 34 / 32 = 1.0625 bytes a value against FP16's 2, so at T = 1 - where the GEMM's macro tile
// is 16 rows deep and 1 is live - the product both reads half the weight bytes and skips the tensor cores.  Measured
// (tests/ik2_dense_bench.cu, the decode shapes): 27-48% less GPU time a call than the f16 GEMM.  The FP16 copy stays
// for T > 1 (prefill and the block path run GEMMs over it), so this costs VRAM: +0.55 GiB of dense weights here.
bool g_dense_mv = false;
// The KV cache in FP16 (IK2_KV=fp8: E4M3, half the bytes).  Against ref/inkling2.py over 48 tokens FP16 kept every
// top-1 token (KL mean 8.5e-4) and FP8 changed 5 (KL 8.3e-3): Inkling's router is full of near-ties, so FP8's 1.5% in
// layer 0's attention output already moves 7 of 48 tokens' experts.  The full layers' cache is 32 KB a token in FP16.
bool g_kv_fp8 = false;
bool g_kv_managed = false;
bool g_managed_experts = false;
size_t g_kv_room = 0;

struct PrefillTail {
    uint8_t* begin;
    size_t bytes;
};
std::vector<PrefillTail> prefill_tails;
size_t parked_bytes = 0;
bool tails_parked = false;

template <class T> T* work_alloc(size_t count, size_t hot_bytes = 2ULL << 20) {
    const size_t n = count * sizeof(T);
    if (!g_managed_experts || !(getenv("IK2_PARK_WORK") && atoi(getenv("IK2_PARK_WORK"))) ||
        n <= hot_bytes + (2ULL << 20))
        return dalloc<T>(count);
    T* p = nullptr;
    CU(cudaMallocManaged(&p, n));
    CU(cudaMemPrefetchAsync(p, n, 0, g_s));
    const size_t first = (hot_bytes + 65535) & ~size_t(65535);
    prefill_tails.push_back({(uint8_t*)p + first, n - first});
    parked_bytes += n - first;
    return p;
}
void place_tails(bool host) {
    if (prefill_tails.empty() || tails_parked == host) return;
    CU(cudaStreamSynchronize(g_s));
    for (auto tail : prefill_tails)
        CU(cudaMemPrefetchAsync(tail.begin, tail.bytes, host ? cudaCpuDeviceId : 0, g_s));
    CU(cudaStreamSynchronize(g_s));
    tails_parked = host;
    std::fprintf(stderr, "scratch tails: %.3f GiB moved to %s\n", double(parked_bytes) / (1ULL << 30),
                 host ? "host" : "GPU");
}
template <class T> T* kv_alloc(size_t n, bool sliding) {
    if (sliding || !g_kv_managed) return dalloc<T>(n);
    T* ptr = nullptr;
    CU(cudaMallocManaged(&ptr, n * sizeof(T)));
    return ptr;
}
// Q8_0 blocks (2 bytes of FP16 scale, 32 int8 values) taken apart into m.q8 / m.q8d on the device; false if the
// matrix cannot be kept so (another type, or K not a multiple of 128)
bool upload_planar(Mat& m, const std::vector<const uint8_t*>& parts, const std::vector<size_t>& part_values) {
    if (m.type != k::kQ8_0 || m.K % 128) return false;
    size_t n = 0;
    for (size_t v : part_values) n += v;
    std::vector<int8_t> q(n);
    std::vector<uint16_t> d(n / 32);
    size_t b = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        const uint8_t* p = parts[i];
        for (size_t j = 0; j < part_values[i] / 32; ++j, ++b, p += 34) {
            std::memcpy(&d[b], p, 2);
            std::memcpy(&q[b * 32], p + 2, 32);
        }
    }
    m.q8 = dalloc<int8_t>(n);
    m.q8d = dalloc<uint16_t>(n / 32);
    CU(cudaMemcpy(m.q8, q.data(), n, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(m.q8d, d.data(), n / 32 * 2, cudaMemcpyHostToDevice));
    return true;
}

// (IK2_DENSE_MV) the FP16 copy of a matrix that is also kept planar: T > 1's products are GEMMs over it, a token's
// are the planar GEMV.  Built from the blocks the matrix itself holds, so the GGUF is still read once; call it after
// upload_planar / try_load_fused_raw, never instead of them.
void add_f16_shadow(Mat& m) {
    if (m.f16 || !(m.q8 || m.raw)) return;
    m.f16 = dalloc<uint16_t>((size_t) m.N * m.K);
    if (m.q8) k::decode_q8p_f16(m.q8, m.q8d, (size_t) m.N * m.K, m.f16, g_s);
    else k::decode_f16(m.type, m.raw, (size_t) m.N * m.K, m.f16, g_s);
}

Mat load_mat(const Shards& S, const std::string& n, int N, int Kd) {
    const auto* t = S.info(n);
    if (!t) die("no tensor " + n);
    if (t->elements() != (uint64_t) N * Kd) die(n + ": " + std::to_string(t->elements()) + " values");
    if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
        die(n + ": type " + t->type_name() + " not read here");
    Mat m;
    m.type = (int) t->type, m.N = N, m.K = Kd;
    const size_t nb = tensor_bytes(*t);
    if (g_dense_q8) {
        if (upload_planar(m, {S.data(n)}, {(size_t) N * Kd})) return m;
        m.raw = dalloc<uint8_t>(nb);
        CU(cudaMemcpy(m.raw, S.data(n), nb, cudaMemcpyHostToDevice));
        return m;
    }
    if (nb > g_stage_bytes) {
        if (g_stage) cudaFree(g_stage);
        g_stage = dalloc<uint8_t>(g_stage_bytes = nb);
    }
    CU(cudaMemcpy(g_stage, S.data(n), nb, cudaMemcpyHostToDevice));
    m.f16 = dalloc<uint16_t>((size_t) N * Kd);
    k::decode_f16(m.type, g_stage, (size_t) N * Kd, m.f16, g_s);
    CU(cudaStreamSynchronize(g_s));
    return m;
}

struct SegPack {
    float* dst[6];
    int off[7];
    int n;
};
// (float4 a thread when every width is a multiple of 4 - the segments' lookup unrolled, so the parameters stay in
// the constant bank instead of being copied to local memory for a dynamic index)
__global__ void unpack_segments4_kernel(const float4* __restrict__ src, int T, SegPack p) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    const int stride4 = p.off[p.n] >> 2;
    if (c4 >= stride4 || t >= T) return;
    const float4 v = src[(size_t) t * stride4 + c4];
    const int col = c4 << 2;
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < p.n && col >= p.off[s] && col < p.off[s + 1]) {
            const int w = p.off[s + 1] - p.off[s];
            *(float4*) (p.dst[s] + (size_t) t * w + (col - p.off[s])) = v;
        }
    }
}
__global__ void unpack_segments_kernel(const float* __restrict__ src, int T, SegPack p) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int stride = p.off[p.n];
    if (col >= stride || t >= T) return;
    const float v = src[(size_t) t * stride + col];
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < p.n && col >= p.off[s] && col < p.off[s + 1]) {
            const int w = p.off[s + 1] - p.off[s];
            p.dst[s][(size_t) t * w + (col - p.off[s])] = v;
        }
    }
}
void unpack_segments(const float* src, int T, const std::initializer_list<std::pair<float*, int>>& segs, cudaStream_t s) {
    SegPack p{};
    p.n = (int) segs.size();
    int off = 0, idx = 0;
    bool vec = ((uintptr_t) src & 15) == 0;
    p.off[0] = 0;
    for (const auto& sg : segs) {
        p.dst[idx] = sg.first;
        vec = vec && (sg.second & 3) == 0 && ((uintptr_t) sg.first & 15) == 0;
        off += sg.second;
        p.off[++idx] = off;
    }
    if (vec) {
        const dim3 grid((unsigned) ((off / 4 + 255) / 256), (unsigned) T);
        unpack_segments4_kernel<<<grid, 256, 0, s>>>((const float4*) src, T, p);
    } else {
        const dim3 grid((unsigned) ((off + 255) / 256), (unsigned) T);
        unpack_segments_kernel<<<grid, 256, 0, s>>>(src, T, p);
    }
}

struct MatPart {
    std::string name;
    int N = 0;
    std::vector<float> f32;
};

void ensure_stage(size_t nb) {
    if (nb > g_stage_bytes) {
        if (g_stage) cudaFree(g_stage);
        g_stage = dalloc<uint8_t>(g_stage_bytes = nb);
    }
}

Mat load_fused_f16(const Shards& S, const std::vector<MatPart>& parts, int Kd) {
    int N_tot = 0;
    for (const auto& pt : parts) N_tot += pt.N;
    Mat m;
    m.N = N_tot;
    m.K = Kd;
    m.f16 = dalloc<uint16_t>((size_t) N_tot * Kd);
    int row = 0;
    for (const auto& pt : parts) {
        if (pt.f32.empty()) {
            const auto* t = S.info(pt.name);
            if (!t) die("no tensor " + pt.name);
            if (t->elements() != (uint64_t) pt.N * Kd) die(pt.name + ": " + std::to_string(t->elements()) + " values");
            if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
                die(pt.name + ": type " + t->type_name() + " not read here");
            const size_t nb = tensor_bytes(*t);
            ensure_stage(nb);
            CU(cudaMemcpy(g_stage, S.data(pt.name), nb, cudaMemcpyHostToDevice));
            k::decode_f16((int) t->type, g_stage, (size_t) pt.N * Kd, m.f16 + (size_t) row * Kd, g_s);
        } else {
            const size_t nb = pt.f32.size() * 4;
            ensure_stage(nb);
            CU(cudaMemcpy(g_stage, pt.f32.data(), nb, cudaMemcpyHostToDevice));
            k::to_f16((const float*) g_stage, pt.f32.size(), m.f16 + (size_t) row * Kd, g_s);
        }
        row += pt.N;
    }
    CU(cudaStreamSynchronize(g_s));
    return m;
}

bool try_load_fused_raw(const Shards& S, const std::vector<MatPart>& parts, int Kd, Mat& out) {
    int ty = -1, N_tot = 0;
    size_t nb_tot = 0;
    for (const auto& pt : parts) {
        if (!pt.f32.empty()) return false;
        const auto* t = S.info(pt.name);
        if (!t) die("no tensor " + pt.name);
        if (t->elements() != (uint64_t) pt.N * Kd) die(pt.name + ": " + std::to_string(t->elements()) + " values");
        if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
            die(pt.name + ": type " + t->type_name() + " not read here");
        if (ty < 0) ty = (int) t->type;
        else if (ty != (int) t->type) return false;
        N_tot += pt.N;
        nb_tot += tensor_bytes(*t);
    }
    out = Mat{};
    out.type = ty;
    out.N = N_tot;
    out.K = Kd;
    {
        std::vector<const uint8_t*> ps;
        std::vector<size_t> vs;
        for (const auto& pt : parts) ps.push_back(S.data(pt.name)), vs.push_back((size_t) pt.N * Kd);
        if (upload_planar(out, ps, vs)) return true;
    }
    out.raw = dalloc<uint8_t>(nb_tot);
    size_t off = 0;
    for (const auto& pt : parts) {
        const size_t nb = tensor_bytes(*S.info(pt.name));
        CU(cudaMemcpy(out.raw + off, S.data(pt.name), nb, cudaMemcpyHostToDevice));
        off += nb;
    }
    return true;
}

// one token's product over a dense matrix kept as the GGUF's blocks, or planar
void mv1(const Mat& m, const float* x, float* y) {
    if (m.q8) k::mv_q8p(m.q8, m.q8d, m.N, m.K, x, y, g_s);
    else k::mv_blocks(m.type, m.raw, m.N, m.K, x, y, g_s);
}
// ... with up to two short convs on its rows: the planar Q8 product has them as its epilogue (a launch less each;
// those rows of y are then not written), any other matrix gets the product and then the convs
void mv1c(const Mat& m, const float* x, float* y, const k::MvConv& c0, const k::MvConv& c1 = k::MvConv{}) {
    if (m.q8) {
        k::mv_q8p_conv(m.q8, m.q8d, m.N, m.K, x, y, c0, c1, g_s);
        return;
    }
    k::mv_blocks(m.type, m.raw, m.N, m.K, x, y, g_s);
    for (const k::MvConv* cv : {&c0, &c1})
        if (cv->n) k::conv4_res(y + cv->r0, cv->hist, cv->w, cv->dyn, cv->heads, 1, cv->n, cv->res, cv->y, g_s);
}

bool g_rec = false;
bool allow_short_batch_products() {
    static const bool verify_only = getenv("IK2_VERIFY_ONLY") && atoi(getenv("IK2_VERIFY_ONLY"));
    return !verify_only || g_rec;
}
uint16_t* g_w16 = nullptr;   // a matrix's FP16 decode for the prompt path's GEMMs (the largest of a layer's)
size_t g_w16_n = 0;          // values it holds
// Y [T][N] = X [T][K] . W^T: one token straight over the blocks (x32), more through an FP16 decode and a GEMM (x16).
// A matrix larger than the decode buffer (the head: its few rows of logits) goes a token at a time over its blocks.
void matmul(const Mat& m, const float* x32, const uint16_t* x16, int T, float* Y, int ldy) {
    if (m.f16) {
        gemm16(m.f16, m.N, m.K, x16, T, Y, ldy);
        return;
    }
    static const bool use_q8_tile = getenv("IK2_Q8_TILE") && atoi(getenv("IK2_Q8_TILE"));
    if (use_q8_tile && allow_short_batch_products() && m.q8 && T >= 2 && T <= 16 && m.K % 32 == 0) {
        k::q8_tile(m.q8, m.q8d, m.N, m.K, x16, T, Y, ldy, g_s);
        return;
    }
    if (m.q8 && T >= 4 && (size_t)m.N * m.K > g_w16_n && g_w16_n >= (size_t)m.K) {
        const int rows = (int)(g_w16_n / m.K);
        for (int r = 0; r < m.N; r += rows) {
            const int n = std::min(rows, m.N - r);
            k::decode_q8p_f16(m.q8 + (size_t)r * m.K, m.q8d + (size_t)r * (m.K / 32), (size_t)n * m.K, g_w16, g_s);
            gemm16(g_w16, n, m.K, x16, T, Y + r, ldy);
        }
        return;
    }
    if (m.K <= 8192 && (T == 1 || (size_t) m.N * m.K > g_w16_n)) {
        for (int t = 0; t < T; ++t) mv1(m, x32 + (size_t) t * m.K, Y + (size_t) t * ldy);
        return;
    }
    if (m.q8) k::decode_q8p_f16(m.q8, m.q8d, (size_t) m.N * m.K, g_w16, g_s);
    else k::decode_f16(m.type, m.raw, (size_t) m.N * m.K, g_w16, g_s);
    gemm16(g_w16, m.N, m.K, x16, T, Y, ldy);
}

std::vector<float> host_f32(const Shards& S, const std::string& n, size_t expect) {
    const auto* t = S.info(n);
    if (!t) die("no tensor " + n);
    if (t->elements() != expect) die(n + ": " + std::to_string(t->elements()) + " values, expected " + std::to_string(expect));
    std::vector<float> v(expect);
    const uint8_t* p = S.data(n);
    if (t->type == 0) {
        std::memcpy(v.data(), p, expect * 4);
    } else if (t->type == 30) {
        for (size_t i = 0; i < expect; ++i) v[i] = bf16_to_f32((uint16_t) (p[2 * i] | (p[2 * i + 1] << 8)));
    } else if (k::block_values((int) t->type)) {
        k::decode_host((int) t->type, p, expect, v.data());
    } else {
        die(n + ": type " + t->type_name());
    }
    return v;
}
float* dev_f32(const std::vector<float>& v) {
    float* p = dalloc<float>(v.size());
    CU(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return p;
}
uint16_t* dev_f16(const std::vector<float>& v) {
    const size_t nb = v.size() * 4;
    ensure_stage(nb);
    CU(cudaMemcpy(g_stage, v.data(), nb, cudaMemcpyHostToDevice));
    uint16_t* p = dalloc<uint16_t>(v.size());
    k::to_f16((const float*) g_stage, v.size(), p, g_s);
    CU(cudaStreamSynchronize(g_s));
    return p;
}
// The GGUF can store expanded BF16 in nominal F32 tensors. Only build the
// compact decode copy when every discarded bit is zero.
uint16_t* exact_bf16(const std::vector<float>& values) {
    std::vector<uint16_t> bits(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        uint32_t word;
        std::memcpy(&word, &values[i], sizeof(word));
        if (word & 0xffffu) return nullptr;
        bits[i] = word >> 16;
    }
    uint16_t* device = dalloc<uint16_t>(bits.size());
    CU(cudaMemcpy(device, bits.data(), bits.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    return device;
}

float* load_f32(const Shards& S, const std::string& n, size_t expect) { return dev_f32(host_f32(S, n, expect)); }
uint16_t* load_f16(const Shards& S, const std::string& n, size_t expect) { return dev_f16(host_f32(S, n, expect)); }

// ---- loading the experts into pinned host memory: pread from the files, several at once

#ifdef _WIN32
inline void* ik2_anon_alloc(size_t bytes) {
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}
inline void ik2_anon_free(void* p, size_t) {
    if (p) VirtualFree(p, 0, MEM_RELEASE);
}
#else
inline void* ik2_anon_alloc(size_t bytes) {
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
}
inline void ik2_anon_free(void* p, size_t bytes) {
    if (p) ::munmap(p, bytes);
}
#endif

struct Pinned {
    struct Block {
        void* ptr = nullptr;
        size_t bytes = 0;
        bool mapped = false;
        bool registered = false;
    };
    std::vector<Block> blocks;
    ~Pinned() {
        for (const auto& b : blocks) {
            if (b.mapped) {
                if (b.registered) cudaHostUnregister(b.ptr);
                ik2_anon_free(b.ptr, b.bytes);
            } else if (b.ptr) {
                cudaFreeHost(b.ptr);
            }
        }
    }
};

void read_into_strided(const std::string& path, uint64_t off, int n_exp, size_t exp_bytes, size_t dst_stride,
                       uint8_t* dst) {
#ifdef _WIN32
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) die("cannot open " + path);
    const size_t chunk = 64ull << 20;
    for (int e = 0; e < n_exp; ++e) {
        size_t done = 0;
        uint8_t* ep = dst + (size_t) e * dst_stride;
        const uint64_t eoff = off + (uint64_t) e * exp_bytes;
        while (done < exp_bytes) {
            const DWORD want = (DWORD) std::min(chunk, exp_bytes - done);
            OVERLAPPED ov{};
            const uint64_t pos = eoff + done;
            ov.Offset = (DWORD) (pos & 0xFFFFFFFFull);
            ov.OffsetHigh = (DWORD) (pos >> 32);
            DWORD got = 0;
            if (!ReadFile(h, ep + done, want, &got, &ov) || got == 0) {
                CloseHandle(h);
                die("read failed: " + path);
            }
            done += (size_t) got;
        }
    }
    CloseHandle(h);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open " + path);
    const size_t chunk = 64ull << 20;
    for (int e = 0; e < n_exp; ++e) {
        size_t done = 0;
        uint8_t* ep = dst + (size_t) e * dst_stride;
        const uint64_t eoff = off + (uint64_t) e * exp_bytes;
        while (done < exp_bytes) {
            const ssize_t r = ::pread(fd, ep + done, std::min(chunk, exp_bytes - done), (off_t) (eoff + done));
            if (r <= 0) die("read failed: " + path);
            done += (size_t) r;
        }
    }
    posix_fadvise(fd, (off_t) off, (off_t) ((uint64_t) n_exp * exp_bytes), POSIX_FADV_DONTNEED);
    ::close(fd);
#endif
}

// ---- the expert cache in VRAM: per-size-class pools, O(1) S3-FIFO with ghost history

// GPU d's half of role r (0 gate, 1 up, 2 down) of an expert: offset in the role's part, bytes (IK2_TP)
inline void tp_part(const Layer& Ly, int d, int r, size_t& off, size_t& bytes) {
    const size_t rows = r < 2 ? (size_t) g_tp_F : (size_t) g_tp_C, rb = Ly.eb[r] / rows, half = rows / 2;
    off = (size_t) d * half * rb, bytes = half * rb;
}
inline size_t tp_bytes(const Layer& Ly, int d) {
    size_t o, b, t = 0;
    for (int r = 0; r < 3; ++r) tp_part(Ly, d, r, o, b), t += b;
    return t;
}
struct ExpertCache {
    static constexpr uint8_t kMaxFreq = 7;
    // The fewest slots a pool may have where the budget cannot give each pool a layer's experts (a 4 GB card): a token's
    // picks twice (2 x 8) and 16.  Such a pool runs a prompt's layer in groups of experts (run_prefill_moe), and the
    // CPU lane takes a token's misses.
    static constexpr int kSmallFloor = 32;
    struct Pool {
        size_t slot_bytes = 0;
        int n_slots = 0, prob_cap = 0, n_layers = 0;
        int n_active = 0;               // slots in use as cache; [n_active, n_base) lent out (lend)
        int n_base = 0;                 // slots in data; [n_base, n_slots): in the full layers' unused KV rows
        int n_live = 0;                 // data's slots with memory under them; [n_live, n_base): given back (follow)
        uint8_t* data = nullptr;
        // (IK2_VRAM_FOLLOW: data is a reserved range, mapped in chunks of chunk_bytes from its start; chunk i has
        //  memory while i < handles.size())
        size_t chunk_bytes = 0, range_bytes = 0;
        std::vector<CUmemGenericAllocationHandle> handles;
        std::vector<uint8_t*> addr;     // slot -> its bytes
        std::vector<int> xrow;          // slot -> (a KV slot) the first KV row it covers; -1: one of data's
        std::vector<uint8_t> xon;       // slot -> (a KV slot) a cache slot now (0: its rows are, or may soon be, KV's)
        uint8_t** addr_d = nullptr;     // (addr, mapped: the token graph's staging reads it on the device)
        std::vector<int> owner;         // slot -> expert idx (l * E + e), -1 if free
        std::vector<uint64_t> used;     // slot -> last tick
        std::vector<uint64_t> sseq;     // slot -> lazy batch seq (0: none)
        std::vector<uint8_t> qid;       // 0=free, 1=prob, 2=main
        std::vector<uint8_t> freq;      // saturating access counter [0..kMaxFreq]
        std::vector<int> prev, next;
        int prob_head = -1, prob_tail = -1, prob_sz = 0;
        int main_head = -1, main_tail = -1, main_sz = 0;
        int free_head = -1;
        uint64_t ghost_seq = 1;
    };

    int n_layers = 0, E = 0;
    std::vector<Pool> pools;
    std::vector<int> layer_pool;       // layer l -> pool index (-1 if on another GPU)
    std::vector<int> loc;              // l * E + e -> slot in pools[layer_pool[l]], or -1
    std::vector<uint64_t> ghost_at;    // l * E + e -> ghost_seq when evicted in decode (0: none)
    int last_handle = -1;
    bool scan = false;   // a long prefill's pass (evict_scan; IK2_SCAN=0: off)
    int core0 = 0, core1 = 0;   // looped core [core0, core1): evict_scan keeps these ahead of non-looped layers
    int tp = -1;         // IK2_TP: this GPU's half of every expert (its index), not whole experts
    uint64_t tick = 0, hits = 0, misses = 0, bytes_up = 0;
    double t_up = 0;

    static void push_back(Pool& P, int q, int s) {
        P.qid[s] = (uint8_t) q;
        P.prev[s] = -1;
        P.next[s] = -1;
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        if (tl < 0) hd = tl = s;
        else P.next[tl] = s, P.prev[s] = tl, tl = s;
        ++sz;
    }
    static int pop_front(Pool& P, int q) {
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        const int s = hd;
        if (s < 0) return -1;
        hd = P.next[s];
        if (hd >= 0) P.prev[hd] = -1;
        else tl = -1;
        P.prev[s] = P.next[s] = -1;
        P.qid[s] = 0;
        --sz;
        return s;
    }
    static int evict_from_prob(Pool& P, uint64_t t, bool& saw_busy_lazy) {
        const int n = P.prob_sz;
        for (int i = 0; i < n; ++i) {
            const int s = pop_front(P, 1);
            if (P.used[s] >= t) {
                push_back(P, 1, s);
                continue;
            }
            if (P.sseq[s] > g_seq_done) {
                lazy_poll();
                if (P.sseq[s] > g_seq_done) {
                    saw_busy_lazy = true;
                    push_back(P, 1, s);
                    continue;
                }
            }
            if (P.freq[s] > 0) {
                P.freq[s] = std::min<uint8_t>(P.freq[s] - 1, 1);
                push_back(P, 2, s);
                continue;
            }
            return s;
        }
        return -1;
    }
    static int evict_from_main(Pool& P, uint64_t t, bool& saw_busy_lazy) {
        int pinned_run = 0;
        while (P.main_sz > 0 && pinned_run < P.main_sz) {
            const int s = pop_front(P, 2);
            if (P.used[s] >= t) {
                ++pinned_run;
                push_back(P, 2, s);
                continue;
            }
            if (P.sseq[s] > g_seq_done) {
                lazy_poll();
                if (P.sseq[s] > g_seq_done) {
                    saw_busy_lazy = true;
                    ++pinned_run;
                    push_back(P, 2, s);
                    continue;
                }
            }
            pinned_run = 0;
            if (P.freq[s] > 0) {
                --P.freq[s];
                push_back(P, 2, s);
                continue;
            }
            return s;
        }
        return -1;
    }
    // A pass that streams nearly every expert of every layer in order (a long prefill), once the cache is full:
    // the victim is the most recently taken probation slot that is free to go (in practice an expert of the layer
    // just computed), not the oldest. Under the usual order such a pass, larger than the cache, evicts the experts of
    // the layers it is about to reach, and the next pass finds none of them (32k after other prompts: 9% hits);
    // like this, the streamed experts take turns in a few slots and the rest of the cache stays for the next pass.
    static int evict_scan(Pool& P, uint64_t t, int E = 0, int core0 = 0, int core1 = 0) {
        // For a looped model, layers in [core0, core1) run multiple times per chunk: evict non-looped experts first so
        // the earliest looped layers stay resident across loop passes and chunks.
        if (core1 > core0 && E > 0) {
            for (int s = P.prob_tail; s >= 0; s = P.prev[s]) {
                if (P.used[s] >= t) continue;
                const int l = P.owner[s] >= 0 ? P.owner[s] / E : -1;
                if (l >= core0 && l < core1) continue;
                if (P.sseq[s] > g_seq_done) {
                    lazy_poll();
                    if (P.sseq[s] > g_seq_done) continue;
                }
                unlink(P, s);
                return s;
            }
        }
        for (int s = P.prob_tail; s >= 0; s = P.prev[s]) {
            if (P.used[s] >= t) continue;
            if (P.sseq[s] > g_seq_done) {
                lazy_poll();
                if (P.sseq[s] > g_seq_done) continue;
            }
            unlink(P, s);
            return s;
        }
        return -1;
    }
    static int alloc_slot(Pool& P, uint64_t t, bool scan = false, int E = 0, int core0 = 0, int core1 = 0) {
        if (P.free_head >= 0) {
            const int s = P.free_head;
            P.free_head = P.next[s];
            P.next[s] = P.prev[s] = -1;
            return s;
        }
        if (scan) {
            const int s = evict_scan(P, t, E, core0, core1);
            if (s >= 0) return s;
        }
        for (int attempt = 0; attempt < 2; ++attempt) {
            bool saw_busy_lazy = false;
            int s = -1;
            if (P.prob_sz > P.prob_cap || P.main_sz == 0) {
                s = evict_from_prob(P, t, saw_busy_lazy);
                if (s < 0) s = evict_from_main(P, t, saw_busy_lazy);
            } else {
                s = evict_from_main(P, t, saw_busy_lazy);
                if (s < 0) {
                    const int prev_main = P.main_sz;
                    s = evict_from_prob(P, t, saw_busy_lazy);
                    if (s < 0 && P.main_sz > prev_main) s = evict_from_main(P, t, saw_busy_lazy);
                }
            }
            if (s >= 0) return s;
            if (attempt == 0 && saw_busy_lazy) {
                CU(cudaStreamSynchronize(g_cs));
                if (g_ls) CU(cudaStreamSynchronize(g_ls));
                g_seq_done = g_seq_next - 1;
                continue;
            }
            break;
        }
        die("expert cache: no slot free");
    }

    void init(const std::vector<Layer>& L, int dev, int n_layers_in, int E_in, size_t budget) {
        n_layers = n_layers_in;
        E = E_in;
        layer_pool.assign(n_layers, -1);
        loc.assign((size_t) n_layers * E, -1);
        ghost_at.assign((size_t) n_layers * E, 0);
        struct Group {
            size_t sb;
            std::vector<int> layers;
        };
        std::map<size_t, std::vector<int>> by_sb;
        for (int l = 0; l < n_layers; ++l) {
            if (dev >= 0 && L[l].dev != dev) continue;   // (dev -1: every layer, an expert-parallel GPU)
            const size_t eb = tp >= 0 ? tp_bytes(L[l], tp) : L[l].eb[0] + L[l].eb[1] + L[l].eb[2];
            const size_t sb = (eb + 255) / 256 * 256;
            by_sb[sb].push_back(l);
        }
        std::vector<Group> grps;
        for (auto& kv : by_sb) grps.push_back({kv.first, std::move(kv.second)});
        // the bytes of `per` slots a pool (at most its layers' experts)
        auto min_req_bytes = [&](const std::vector<Group>& gs, int per) {
            size_t s = 0;
            for (const auto& g : gs) s += (size_t) std::min(per, (int) g.layers.size() * E) * g.sb;
            return s;
        };
        // Groups merged (their slots the bigger size) while a layer's experts a pool do not fit, or past 4 pools.
        auto merge = [&](std::vector<Group> gs, bool to_fit) {
            while (gs.size() > 1 && ((to_fit && min_req_bytes(gs, E) > budget) || gs.size() > 4)) {
                size_t best_waste = SIZE_MAX;
                size_t best_i = 0;
                for (size_t i = 0; i + 1 < gs.size(); ++i) {
                    const size_t w = gs[i].layers.size() * (gs[i + 1].sb - gs[i].sb);
                    if (w < best_waste) best_waste = w, best_i = i;
                }
                gs[best_i + 1].layers.insert(gs[best_i + 1].layers.end(), gs[best_i].layers.begin(),
                                             gs[best_i].layers.end());
                gs.erase(gs.begin() + (ptrdiff_t) best_i);
            }
            return gs;
        };
        // Where even merged pools cannot hold a layer's experts each (Inkling-2-Mini: 128 of 8.1 MiB, 1,033 MiB - a
        // 4 GB card has less beside the dense weights), the pools stay apart and go down to kSmallFloor slots: a
        // prompt's layer then runs its experts in groups that fit (run_prefill_moe).  Before, the engine stopped here.
        std::vector<Group> merged = merge(grps, true);
        const bool small = min_req_bytes(merged, E) > budget;
        grps = small ? merge(std::move(grps), false) : std::move(merged);
        const size_t hard_min = min_req_bytes(grps, small ? kSmallFloor : E);
        if (hard_min > budget)
            die("--cache-gb too small: need at least " + std::to_string((hard_min + (1 << 20) - 1) >> 20) + " MiB");
        const int min_base = small ? kSmallFloor : min_req_bytes(grps, E + 16) <= budget ? E + 16 : E;

        pools.resize(grps.size());
        std::vector<int> pmin(grps.size()), pmax(grps.size());
        for (size_t p = 0; p < grps.size(); ++p) {
            pools[p].slot_bytes = grps[p].sb;
            pools[p].n_layers = (int) grps[p].layers.size();
            for (int l : grps[p].layers) layer_pool[l] = (int) p;
            pmax[p] = pools[p].n_layers * E;
            pmin[p] = std::min(min_base, pmax[p]);
        }
        auto used_for = [&](double spl) {
            size_t u = 0;
            for (size_t p = 0; p < pools.size(); ++p) {
                const int ns = std::clamp((int) std::floor(pools[p].n_layers * spl), pmin[p], pmax[p]);
                u += (size_t) ns * pools[p].slot_bytes;
            }
            return u;
        };
        double lo = 0.0, hi = (double) E;
        for (int it = 0; it < 60; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (used_for(mid) <= budget) lo = mid;
            else hi = mid;
        }
        size_t used = 0;
        for (size_t p = 0; p < pools.size(); ++p) {
            pools[p].n_slots = std::clamp((int) std::floor(pools[p].n_layers * lo), pmin[p], pmax[p]);
            used += (size_t) pools[p].n_slots * pools[p].slot_bytes;
        }
        size_t rem = budget - used;
        bool grew = true;
        while (grew) {
            grew = false;
            for (size_t p = 0; p < pools.size(); ++p) {
                if (pools[p].n_slots < pmax[p] && pools[p].slot_bytes <= rem) {
                    ++pools[p].n_slots;
                    rem -= pools[p].slot_bytes;
                    grew = true;
                }
            }
        }
        if (small) {
            std::string m = "expert cache below a layer's " + std::to_string(E) + " experts (";
            for (size_t p = 0; p < pools.size(); ++p)
                m += (p ? ", " : "") + std::string("pool ") + std::to_string(p) + ": " + std::to_string(pools[p].n_slots);
            note(m + " slots): a prompt's layers run their experts in groups that fit, the CPU lane takes a token's misses");
        }
        for (size_t p = 0; p < pools.size(); ++p) {
            Pool& P = pools[p];
            P.prob_cap = std::max(1, P.n_slots / 5);
            P.data = follow ? follow_alloc(P) : nullptr;
            if (!P.data) P.data = dalloc<uint8_t>((size_t) P.n_slots * P.slot_bytes);
            P.owner.assign(P.n_slots, -1);
            P.used.assign(P.n_slots, 0);
            P.sseq.assign(P.n_slots, 0);
            P.qid.assign(P.n_slots, 0);
            P.freq.assign(P.n_slots, 0);
            P.prev.assign(P.n_slots, -1);
            P.next.assign(P.n_slots, -1);
            for (int s = 0; s < P.n_slots - 1; ++s) P.next[s] = s + 1;
            P.free_head = P.n_slots > 0 ? 0 : -1;
            P.n_active = P.n_slots;
            P.n_base = P.n_slots;
            P.n_live = P.n_slots;
            P.addr.resize(P.n_slots);
            for (int s = 0; s < P.n_slots; ++s) P.addr[s] = P.data + (size_t) s * P.slot_bytes;
            P.xrow.assign(P.n_slots, -1);
            P.xon.assign(P.n_slots, 1);
        }
    }
    // A slot in the KV rows from `row` on (IK2_KV_LEND), out of use until kvx_guard finds its rows free.
    void add_kv_slot(int p, uint8_t* at, int row) {
        Pool& P = pools[p];
        P.addr.push_back(at);
        P.xrow.push_back(row);
        P.xon.push_back(0);
        P.owner.push_back(-1);
        P.used.push_back(0);
        P.sseq.push_back(0);
        P.qid.push_back(0);
        P.freq.push_back(0);
        P.prev.push_back(-1);
        P.next.push_back(-1);
        ++P.n_slots;
    }
    // Takes free slot s out of the free list (false: it was not in it).
    static bool free_remove(Pool& P, int s) {
        for (int* at = &P.free_head; *at >= 0; at = &P.next[*at])
            if (*at == s) {
                *at = P.next[s];
                P.next[s] = P.prev[s] = -1;
                return true;
            }
        return false;
    }
    int total_slots() const {
        int s = 0;
        for (const auto& P : pools) s += P.n_slots;
        return s;
    }
    size_t total_bytes() const {
        size_t b = 0;
        for (const auto& P : pools) b += (size_t) P.n_slots * P.slot_bytes;
        return b;
    }
    uint64_t& slot_sseq(int handle) { return pools[handle >> 20].sseq[handle & 0xfffff]; }
    void touch(int l, int e, uint64_t t) {
        const int idx = l * E + e;
        if (loc[idx] >= 0) {
            Pool& P = pools[layer_pool[l]];
            const int s = loc[idx];
            if (P.used[s] < t) P.used[s] = t;
        }
    }
    // the slot of expert e of layer l, its blocks copied in if missing; pinned for this tick (not evicted in it)
    // st: the stream the copy is queued on; *missed (given): whether it was copied in now
    // copy false: the slot is taken but its blocks are the caller's to copy in (copy_in)
    uint8_t* get(const Layer& Ly, int l, int e, uint64_t t, cudaStream_t st = nullptr, bool* missed = nullptr,
                 bool copy = true, bool is_prefill = false, uint64_t guard_t = 0) {
        if (!st) st = g_s;
        if (missed) *missed = false;
        const int idx = l * E + e;
        const int p = layer_pool[l];
        Pool& P = pools[p];
        if (loc[idx] >= 0) {
            const int s = loc[idx];
            ++hits;
            P.used[s] = t;
            if (P.freq[s] < kMaxFreq) ++P.freq[s];
            last_handle = (p << 20) | s;
            return P.addr[s];
        }
        ++misses;
        if (missed) *missed = true;
        const int best = alloc_slot(P, guard_t ? guard_t : t, scan, E, core0, core1);
        if (P.owner[best] >= 0) {
            const int old_idx = P.owner[best];
            loc[old_idx] = -1;
            if (!is_prefill) ghost_at[old_idx] = P.ghost_seq;
        }
        if (!is_prefill) ++P.ghost_seq;
        const bool is_ghost = !is_prefill && ghost_at[idx] != 0 && (P.ghost_seq - ghost_at[idx]) <= (uint64_t) P.n_slots;
        P.owner[best] = idx;
        P.used[best] = t;
        P.sseq[best] = 0;
        P.freq[best] = is_ghost ? 1 : 0;
        push_back(P, is_ghost ? 2 : 1, best);
        loc[idx] = best;
        last_handle = (p << 20) | best;
        uint8_t* dst = P.addr[best];
        if (copy) copy_in(Ly, e, dst, st);
        return dst;
    }
    static void unlink(Pool& P, int s) {
        const int q = P.qid[s];
        if (!q) return;
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        if (P.prev[s] >= 0) P.next[P.prev[s]] = P.next[s];
        else hd = P.next[s];
        if (P.next[s] >= 0) P.prev[P.next[s]] = P.prev[s];
        else tl = P.prev[s];
        P.prev[s] = P.next[s] = -1;
        P.qid[s] = 0;
        --sz;
    }
    static void rebuild_free(Pool& P) {
        P.free_head = -1;
        for (int s = P.n_slots - 1; s >= 0; --s)
            if ((s < P.n_base ? s < P.n_active : P.xon[s] != 0) && P.owner[s] < 0 && P.qid[s] == 0)
                P.next[s] = P.free_head, P.prev[s] = -1, P.free_head = s;
    }
    // Lends the last k cache slots of pool p as one block of scratch (the experts in them are dropped), for a long
    // prefill whose passes stream the experts anyway; give_back() makes them cache slots again. Nothing may be in
    // flight on those slots (the caller synchronizes first).
    uint8_t* lend(int p, int k) {
        Pool& P = pools[p];
        if (k <= 0 || k > P.n_active) return nullptr;
        const int s0 = P.n_active - k;
        for (int s = s0; s < P.n_active; ++s) {
            unlink(P, s);
            if (P.owner[s] >= 0) loc[P.owner[s]] = -1, P.owner[s] = -1;
            P.used[s] = 0, P.sseq[s] = 0, P.freq[s] = 0;
        }
        P.n_active = s0;
        rebuild_free(P);
        return P.data + (size_t) s0 * P.slot_bytes;
    }
    void give_back(int p) {
        Pool& P = pools[p];
        P.n_active = P.n_live;
        rebuild_free(P);
    }

    // ---- IK2_VRAM_FOLLOW: the slots of data that can be given back to the driver and taken again
    bool follow = false;
    // data as a reserved range of addresses with every chunk mapped (nullptr: not possible here, nothing changed)
    static uint8_t* follow_alloc(Pool& P) {
        const size_t bytes = (size_t) P.n_slots * P.slot_bytes;
        if (!bytes) return nullptr;
        const size_t g = g_vmm.gran;
        const size_t want = getenv("IK2_FOLLOW_CHUNK_MIB") ? (size_t) std::max(1, atoi(getenv("IK2_FOLLOW_CHUNK_MIB"))) << 20
                                                          : (size_t) 64 << 20;
        P.chunk_bytes = (std::max(want, g) + g - 1) / g * g;
        P.range_bytes = (bytes + P.chunk_bytes - 1) / P.chunk_bytes * P.chunk_bytes;
        CUdeviceptr base = 0;
        if (g_vmm.reserve(&base, P.range_bytes, P.chunk_bytes, 0, 0) != CUDA_SUCCESS) return nullptr;
        P.handles.clear();
        for (size_t at = 0; at < P.range_bytes; at += P.chunk_bytes) {
            CUmemGenericAllocationHandle h{};
            if (!g_vmm.map_chunk(base + at, P.chunk_bytes, h)) {
                for (size_t i = 0; i < P.handles.size(); ++i)
                    g_vmm.unmap_chunk(base + i * P.chunk_bytes, P.chunk_bytes, P.handles[i]);
                P.handles.clear();
                g_vmm.unreserve(base, P.range_bytes);
                P.chunk_bytes = P.range_bytes = 0;
                return nullptr;
            }
            P.handles.push_back(h);
        }
        return (uint8_t*) (uintptr_t) base;
    }
    bool can_follow(int p) const { return !pools[p].handles.empty(); }
    // The data slots that fit in the first n chunks.
    static int slots_in_chunks(const Pool& P, size_t n) {
        return (int) std::min<size_t>(P.n_base, n * P.chunk_bytes / P.slot_bytes);
    }
    // Slots [keep, n_live) out of the cache (their experts dropped; the caller has the GPU idle and the token graph's
    // reserve given back), then the chunks past them given back.  keep is rounded up to the chunk the slot before it
    // ends in.  The bytes given back.
    size_t shrink(int p, int keep) {
        Pool& P = pools[p];
        if (!can_follow(p) || P.n_active != P.n_live || keep >= P.n_live) return 0;
        const size_t first = ((size_t) keep * P.slot_bytes + P.chunk_bytes - 1) / P.chunk_bytes;
        if (first >= P.handles.size()) return 0;
        keep = std::min(P.n_live, slots_in_chunks(P, first));
        for (int s = keep; s < P.n_live; ++s) {
            if (P.owner[s] >= 0) loc[P.owner[s]] = -1, P.owner[s] = -1;
            if (P.qid[s]) unlink(P, s);
            else free_remove(P, s);
            P.used[s] = 0, P.sseq[s] = 0, P.freq[s] = 0;
        }
        P.n_live = P.n_active = keep;
        const CUdeviceptr base = (CUdeviceptr) (uintptr_t) P.data;
        size_t freed = 0;
        while (P.handles.size() > first) {
            const size_t i = P.handles.size() - 1;
            g_vmm.unmap_chunk(base + i * P.chunk_bytes, P.chunk_bytes, P.handles[i]);
            P.handles.pop_back();
            freed += P.chunk_bytes;
        }
        rebuild_free(P);
        return freed;
    }
    // Chunks mapped again up to the one slot want - 1 ends in (as many as the driver gives), their slots free in the
    // cache.  The bytes taken.
    size_t grow(int p, int want) {
        Pool& P = pools[p];
        if (!can_follow(p) || P.n_active != P.n_live) return 0;
        want = std::min(want, P.n_base);
        if (want <= P.n_live) return 0;
        const size_t need = std::min(P.range_bytes / P.chunk_bytes,
                                     ((size_t) want * P.slot_bytes + P.chunk_bytes - 1) / P.chunk_bytes);
        const CUdeviceptr base = (CUdeviceptr) (uintptr_t) P.data;
        size_t taken = 0;
        while (P.handles.size() < need) {
            CUmemGenericAllocationHandle h{};
            if (!g_vmm.map_chunk(base + P.handles.size() * P.chunk_bytes, P.chunk_bytes, h)) break;
            P.handles.push_back(h);
            taken += P.chunk_bytes;
        }
        const int live = slots_in_chunks(P, P.handles.size());
        for (int s = P.n_live; s < live; ++s) {
            P.owner[s] = -1, P.qid[s] = 0, P.used[s] = 0, P.sseq[s] = 0, P.freq[s] = 0;
            P.prev[s] = P.next[s] = -1;
        }
        P.n_live = P.n_active = std::max(P.n_live, live);
        rebuild_free(P);
        return taken;
    }
    size_t live_bytes() const {
        size_t b = 0;
        for (const auto& P : pools) b += (size_t) P.n_live * P.slot_bytes;
        return b;
    }
    bool has(int l, int e) const { return loc[l * E + e] >= 0; }
    void copy_in(const Layer& Ly, int e, uint8_t* dst, cudaStream_t st) {
        if (tp >= 0) {   // (gate's half, up's half, down's half, packed)
            size_t off = 0;
            for (int r = 0; r < 3; ++r) {
                size_t o, b;
                tp_part(Ly, tp, r, o, b);
                CU(cudaMemcpyAsync(dst + off, Ly.host[r] + (size_t) e * Ly.stride[r] + o, b, cudaMemcpyHostToDevice, st));
                off += b, bytes_up += b;
            }
            return;
        }
        if (Ly.host_contig) {
            CU(cudaMemcpyAsync(dst, Ly.host[0] + (size_t) e * Ly.slot_bytes, Ly.slot_bytes, cudaMemcpyHostToDevice, st));
            bytes_up += Ly.slot_bytes;
            return;
        }
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            CU(cudaMemcpyAsync(dst + off, Ly.host[r] + (size_t) e * Ly.stride[r], Ly.eb[r], cudaMemcpyHostToDevice, st));
            off += Ly.eb[r];
            bytes_up += Ly.eb[r];
        }
    }
};

// ---- the forward

struct Work {
    static constexpr int kPackRing = 4;
    static constexpr int kMissBatch = 24;
    int Tm, ctx, nk_max, T_sup = 0;
    size_t blk_ld = 0, lg_cap = 0;
    float *h, *res, *r, *a, *tmp, *xq, *xk, *xv, *q, *kk, *vv, *rr, *gate, *sink, *dyn, *kconv, *vconv, *o, *lg;
    float *qkv;         // fused projection staging (aliases gu32)
    float *blocks;      // [n_blk][blk_ld][C]
    uint16_t *x16, *xk16, *xv16, *xq16_sup = nullptr;
    uint16_t *kv_k16 = nullptr, *kv_v16 = nullptr;
    int kv_tmp_cap = 0;
    int* pos;
    float* rlog;
    int* route_d;       // contiguous [S] top (int) followed by [S] weights (float)
    // the experts
    uint16_t *ex16, *w16, *h16;
    float *gu32, *y32, *sg, *su, *wt;
    int *gidx, *inv;
    const uint8_t** blob;
    int* tok;
    uint8_t *pack_h[kPackRing] = {}, *pack_d[kPackRing] = {};   // ring-buffered token path tables
    uint16_t* tp_h = nullptr;   // IK2_TP: the whole h, [S][F] FP16 (each GPU fills its half, then the other's)
    uint8_t* tp_pk = nullptr;   // (the decode's tables of this layer on the device: canonical blobs at +1536)
    float *y_h[kPackRing] = {};                                 // ring-buffered CPU lane outputs [64][C]
    int pack_slot = 0;
    float *x_h = nullptr;                                       // CPU lane inputs [8][C], pinned
    float *emb_h = nullptr;                                     // pinned host staging
    int *pos_h = nullptr, *route_h = nullptr;
    int *gidx_h[2] = {}, *inv_h[2] = {};
    float *sg_h[2] = {}, *su_h[2] = {}, *wt_h[2] = {};
    int *argmax_d = nullptr, *argmax_h = nullptr;
    std::vector<cudaEvent_t> miss_ev;
    // prefill: the next layer's experts copied in while this one runs (prefetch_layer)
    // the prefetches in flight, a ring by layer: their batches' events, expert -> its batch
    // (-1: not prefetched), the layer each slot is for
    static constexpr int kPfRing = 4;
    std::vector<cudaEvent_t> pf_evs[kPfRing];
    std::vector<int> pf_bs[kPfRing];
    int pf_layers[kPfRing] = {-1, -1, -1, -1};
    std::vector<int> miss_pos;   // expert -> its index among this layer's misses (-1: not one)
    std::vector<uint32_t> use;   // [layer * E + e] how many tokens each expert ran in prefills so far
    std::vector<uint64_t> use_tot;   // [layer] their sum
    float* wtr = nullptr;        // [S] the routing weight of each expert-sorted row
    float* wtr_h[2] = {nullptr, nullptr};
    // prefill attention: the relative bias of up to kRelbRows queries x heads, [rows * H][extent] (IK2_RELB=0: off)
    static constexpr int kRelbRows = 512;
    float* relb = nullptr;
    int relb_ext = 0;
    uint16_t* lg16 = nullptr;   // the prefill attention's probabilities (FP16, lg_cap of them; aliases gu32)
    size_t gu32_bytes = 0;   // (gu32's size: a lent scratch only replaces it when it needs more)
    int T_host = 0;          // tokens the pinned host staging (pos_h, route_h, gidx_h, ..) holds
    std::vector<int> cnt, start, fill, hit_exps, miss_exps;
    std::vector<uint8_t*> slot_ptrs;
    std::vector<uint32_t> seen_stamp, gi_stamp;
    std::vector<char> seen_late;
    std::vector<int> gi_idx;
    uint32_t stamp = 0;
    float* logits;
    // A looped core's passes ([Tm][C] each): the stream the core was first given; the bank of the pass before (the
    // blocks it added after its first, then its final stream); a layer's four messages (q's, k's, v's, the MoE's);
    // its three attention inputs before the messages.
    float *lp_pre = nullptr, *lp_bank = nullptr, *lp_msg = nullptr, *lp_in = nullptr;
    float* lp_msg_all = nullptr;   // a token's messages of a pass, every core layer's ([n_core][4][C]): one launch a pass
    float* lp_g = nullptr;   // the message gates' scratch [3][Tm][2 rank + 2]
    float *lp_a = nullptr, *lp_f = nullptr;   // ... of a chunk's: [3][Tm][rank] and [2][Tm][C]
    float* logits_h = nullptr;   // the resident token path's logits, pinned [n_vocab]
    int *cand_d = nullptr, *cand_h = nullptr, *cand_part = nullptr;   // ... its candidates (k::cand_topk's out), scratch
    // a short prompt's experts by groups, every expert in VRAM (forward): the tables, pinned and on the device -
    // [rg_groups] pointers | n [rg_groups] | tok, row [rg_groups][kGroupMax] | sg, su, wt, id [rg_slots]
    uint8_t *rg_h = nullptr, *rg_d = nullptr;
    int rg_slots = 0, rg_groups = 0;
    size_t rg_bytes = 0;
};

// --serve: SIGUSR1 asks the request running to stop (its client went away) at its next token or prompt chunk
volatile std::sig_atomic_t g_cancel = 0;
// IK2_STATS=1: per request, how many tokens the prefill's experts each ran ([0] 1, [1] 2, [2] 3-7, [3] 8+)
uint64_t g_cnt_hist[4] = {0, 0, 0, 0};
// IK2_STATS: a request's experts by where they came from: used and already cached / used and prefetched for this
// pass / used and copied after the routing / prefetched and not used
uint64_t g_src_hist[4] = {0, 0, 0, 0};
extern "C" void on_usr1(int) { g_cancel = 1; }

// Speculative decoding: g_taps [8][g_taps_ld][C] gets the drafter's taps of every position a forward call runs (the
// stream at the start of layers 5, 11, .., 41, the final normed hidden); with g_rec each short conv's history and
// inputs are kept, so that a verify window's rejected part can be taken back (rollback()).
float* g_taps = nullptr;
int g_taps_ld = 0, g_final_tap = 7;   // (the final normed hidden: tap 7, a looped model's 3)
// the drafter's tap a visit's stream (at its start) is, or -1
inline int draft_tap(const Config& c, int l, int vis) {
    if (c.n_pass == 1) return (l % 6 == 5 && l < c.n_layer - 1) ? l / 6 : -1;
    return vis == 5 ? 0 : vis == 23 ? 1 : vis == 41 ? 2 : -1;
}
void conv_rec(Layer& Ly, int which, const float* x, const float* hist, int T, int Cc) {
    if (!g_rec) return;
    CU(cudaMemcpyAsync(Ly.rec_old[which], hist, (size_t) 3 * Cc * 4, cudaMemcpyDeviceToDevice, g_s));
    CU(cudaMemcpyAsync(Ly.rec_x[which], x, (size_t) T * Cc * 4, cudaMemcpyDeviceToDevice, g_s));
}

// The pictures of the request running (GENI): the image encoder's rows (maya-vision's SVE1 records, [n][C] F32), each
// in place of one image token of the prompt - the model reads them as they are, without the embedding's norm.
struct Pictures {
    std::vector<float> rows;
    std::vector<int> row_at;   // a prompt position's row (-1: a token)
    int n = 0;
    void clear() { rows.clear(), row_at.clear(), n = 0; }
    int at(int pos) const { return n && pos < (int) row_at.size() ? row_at[pos] : -1; }
};
Pictures g_img;
// the rows of `path` for the image tokens of ids in order; sig[i]: a hash of position i's row (0: a token), the
// kept state's key beside the ids.  -> an error's text, or empty
std::string load_pictures(const std::string& path, const std::vector<int>& ids, int image_token, int C, Pictures& P,
                          std::vector<uint64_t>& sig) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot read the pictures' file";
    for (;;) {
        int32_t h[5];
        if (std::fread(h, 4, 5, f) != 5) break;
        if (h[0] != 0x31455653 || h[1] <= 0 || h[4] != C) {
            std::fclose(f);
            return "the pictures' file is not the image encoder's for this model";
        }
        const size_t at = P.rows.size(), n = (size_t) h[1] * C;
        P.rows.resize(at + n);
        if (std::fread(P.rows.data() + at, 4, n, f) != n) {
            std::fclose(f);
            return "the pictures' file is cut short";
        }
    }
    std::fclose(f);
    const int n_rows = (int) (P.rows.size() / C);
    P.row_at.assign(ids.size(), -1);
    int k = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != image_token) continue;
        if (k >= n_rows) return "the prompt has more image tokens than its pictures have rows";
        P.row_at[i] = k;
        uint64_t hsh = 1469598103934665603ull;   // FNV-1a over the row's bytes
        const uint8_t* b = (const uint8_t*) (P.rows.data() + (size_t) k * C);
        for (size_t j = 0; j < (size_t) C * 4; ++j) hsh = (hsh ^ b[j]) * 1099511628211ull;
        sig[i] = hsh | 1;
        ++k;
    }
    if (k != n_rows) return "the prompt's image tokens and its pictures' rows do not match";
    P.n = n_rows;
    return "";
}
// the pictures' rows of positions pos0 .. pos0 + T - 1 over their tokens' embeddings in h [T][C]
void place_pictures(float* h, int T, int pos0, int C, cudaStream_t s) {
    if (!g_img.n) return;
    for (int t = 0; t < T;) {
        const int r = g_img.at(pos0 + t);
        if (r < 0) {
            ++t;
            continue;
        }
        int n = 1;
        while (t + n < T && g_img.at(pos0 + t + n) == r + n) ++n;
        CU(cudaMemcpyAsync(h + (size_t) t * C, g_img.rows.data() + (size_t) r * C, (size_t) n * C * 4,
                           cudaMemcpyHostToDevice, s));
        t += n;
    }
}

// a GPU's own: its streams and cuBLAS handle, work buffers and expert cache; use_dev() makes it the current one (the
// globals g_s, g_cs, g_ev, g_blas the kernels and copies go to)
struct DevCtx {
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t ev = nullptr;
    cublasHandle_t blas = nullptr;
    Work W{};
    ExpertCache EC;
};
std::vector<DevCtx> g_dev;
int g_cur = -1;
Work& dev_work(int d) { return g_dev[d].W; }
ExpertCache& dev_cache(int d) { return g_dev[d].EC; }
void use_dev(int d) {
    if (d == g_cur) return;
    if (g_stage) cudaFree(g_stage), g_stage = nullptr, g_stage_bytes = 0;   // (the previous device's)
    CU(cudaSetDevice(d));
    g_cur = d;
    g_s = g_dev[d].s, g_cs = g_dev[d].cs, g_ev = g_dev[d].ev, g_blas = g_dev[d].blas;
}

// (kCand: sampling's candidates - the resident token path finds the largest logits on the device, g_cand; any other
// path gives the logits as kLogits does and leaves g_cand.n at -1)
enum class OutMode { kNone, kArgmax, kLogits, kCand };
constexpr int kCandK = 1000, kCandCap = 4096;   // the largest logits sampling looks at; the candidates a token keeps
struct Cand {
    int n = -1;                    // candidates of the last kCand token (-1: its logits were given instead)
    const int* idx = nullptr;      // [n] token ids, in no order
    const float* val = nullptr;    // [n] their logits
} g_cand;

__global__ void gather_f16_16_kernel(const uint16_t* __restrict__ x16, const int* __restrict__ idx, int n, int C,
                                     uint16_t* __restrict__ y16) {
    const int row = blockIdx.x;
    if (row >= n) return;
    const uint4* src = (const uint4*) (x16 + (size_t) idx[row] * C);
    uint4* dst = (uint4*) (y16 + (size_t) row * C);
    const int n4 = C >> 3;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dst[i] = src[i];
}

// out[idx[row]] += wr[row] * y[row] over rows (one expert's tokens: each token at most once, so no two rows collide)
__global__ void scatter_add_rows_kernel(const float* __restrict__ y, const int* __restrict__ idx,
                                        const float* __restrict__ wr, int C, float* __restrict__ out, int ld) {
    const int row = blockIdx.x;
    const float w = wr[row];
    const float4* src = (const float4*) (y + (size_t) row * C);
    float4* dst = (float4*) (out + (size_t) idx[row] * ld);
    for (int i = threadIdx.x; i < (C >> 2); i += blockDim.x) {
        const float4 a = src[i];
        float4 b = dst[i];
        b.x += w * a.x, b.y += w * a.y, b.z += w * a.z, b.w += w * a.w;
        dst[i] = b;
    }
}

// Y [T] rows (ldy) = rows [r0, r0 + n) of a dense matrix over X: a fused projection's part that takes its own input
Mat mat_rows(const Mat& m, int r0, int n) {   // the rows [r0, r0 + n) of a matrix
    Mat p = m;
    p.N = n;
    if (m.f16) p.f16 = m.f16 + (size_t) r0 * m.K;
    else if (m.q8) p.q8 = m.q8 + (size_t) r0 * m.K, p.q8d = m.q8d + (size_t) r0 * (m.K >> 5);
    else p.raw = m.raw + (size_t) r0 * (m.K / k::block_values(m.type)) * k::block_bytes(m.type);
    return p;
}
void matmul_rows(const Mat& m, int r0, int n, const float* x32, const uint16_t* x16, int T, float* Y, int ldy) {
    matmul(mat_rows(m, r0, n), x32, x16, T, Y, ldy);
}

// A looped layer's message gates over a chunk of tokens.  A gate is two matrix products - g = D [rms(x); rms(m)],
// then F g and G g - and k::loop_gates' kernels take them a token at a time: over a prefill chunk that was a quarter
// of the prefill.  Here the products go through cuBLAS and the kernels are what is left around them.
constexpr int kLoopGemmMin = 32;   // tokens from which the products are cuBLAS's
void loop_gates_chunk(Work& W, const k::LoopGate* gt, int n, int T, int C, int R, float eps) {
    if (T < kLoopGemmMin) {
        k::loop_gates(gt, n, T, C, R, eps, W.lp_g, g_s);
        return;
    }
    const float one = 1.0f, zero = 0.0f;
    float *a1 = W.lp_a, *a2 = a1 + (size_t) T * R, *g = a2 + (size_t) T * R;
    float *f = W.lp_f, *gn = f + (size_t) T * C;
    for (int j = 0; j < n; ++j) {
        // a1 [T][R] = x D_x^T, a2 = m D_m^T (D [R][2 C]: its rows' halves)
        CB(cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, R, T, C, &one, gt[j].D, 2 * C, gt[j].x, C, &zero, a1, R));
        CB(cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, R, T, C, &one, gt[j].D + C, 2 * C, gt[j].m, C, &zero, a2, R));
        k::loop_gate_mix(gt[j].x, gt[j].m, a1, a2, T, C, R, eps, g, g_s);
        // f [T][C] = g F, gn = g G (F, G [R][C])
        CB(cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, C, T, R, &one, gt[j].F, C, g, R, &zero, f, C));
        CB(cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, C, T, R, &one, gt[j].G, C, g, R, &zero, gn, C));
        k::loop_gate_blend(gt[j].x, gt[j].m, f, gn, (size_t) T * C, gt[j].y, g_s);
    }
}

// One layer's attention + post-attention conv + residual into r_out ([T][C]).
// h_in ([T][C]) is unmodified and acts as the residual input; when l % c.block == 0, it is saved to blk(nb).
// msg: a looped core's later pass - the layer's messages [4][T][C] (q's, k's, v's, the MoE's), which gate its q, k and
// v inputs before their norms (so a sliding layer too projects each from its own input).
// g_attn_at: a token's clips, cache write and attention take its position from pos_p on the device (the per-layer
// graphs of forward(): see g_layer_graph)
bool g_attn_at = false;
void run_layer_attn(const Model& M, Layer& Ly, int l, int T, int pos0, const float* h_in, const int* pos_p, int nb,
                    size_t blk_off, float* r_out, Work& W, const float* msg = nullptr) {
    const Config& c = M.c;
    const int C = c.C;
    const size_t TC = (size_t) T * C;
    auto blk = [&](int i) { return W.blocks + ((size_t) i * W.blk_ld + blk_off) * C; };

    const bool need_x32 = g_dense_q8 && T == 1;
    const uint16_t* xk16 = W.x16;
    const uint16_t* xv16 = W.x16;
    const float *in_q = h_in, *in_k = h_in, *in_v = h_in;
    if (msg) {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = h_in;
        k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, W.lp_in, g_s);
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
        float* y32[3] = {W.xq, W.xk, W.xv};
        k::LoopGate gt[3];
        for (int j = 0; j < 3; ++j)
            gt[j] = {W.lp_in + (size_t) (Ly.n_res_q == 3 ? j : 0) * TC, msg + (size_t) j * TC, Ly.lp_down[j],
                     Ly.lp_forget[j], Ly.lp_gain[j], y32[j]};
        loop_gates_chunk(W, gt, 3, T, C, c.rank, 1e-6f);
        for (int j = 0; j < 3; ++j)
            k::rms_f16(y32[j], nw[j], T, C, c.eps, y16[j], need_x32 ? y32[j] : nullptr, g_s);
        in_q = W.xq, in_k = W.xk, in_v = W.xv;
        xk16 = W.xk16, xv16 = W.xv16;
    } else if (l > 0) {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = h_in;
        k::RmsOuts outs{};
        if (Ly.sliding) {
            outs.w[0] = Ly.attn_norm;
            outs.y16[0] = W.x16;
            outs.y32[0] = need_x32 ? W.xq : nullptr;
            k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, c.eps, outs, g_s);
            in_q = in_k = in_v = W.xq;
        } else {
            outs.w[0] = Ly.q_in_norm, outs.w[1] = Ly.k_in_norm, outs.w[2] = Ly.v_in_norm;
            outs.y16[0] = W.x16, outs.y16[1] = W.xk16, outs.y16[2] = W.xv16;
            if (need_x32) outs.y32[0] = W.xq, outs.y32[1] = W.xk, outs.y32[2] = W.xv;
            k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, c.eps, outs, g_s);
            in_q = W.xq, in_k = W.xk, in_v = W.xv;
            xk16 = W.xk16, xv16 = W.xv16;
        }
    } else if (Ly.sliding) {
        k::rms_f16(in_q, Ly.attn_norm, T, C, c.eps, W.x16, need_x32 ? W.xq : nullptr, g_s);
        in_q = in_k = in_v = W.xq;
    } else {
        k::rms_f16(in_q, Ly.q_in_norm, T, C, c.eps, W.x16, need_x32 ? W.xq : nullptr, g_s);
        k::rms_f16(in_k, Ly.k_in_norm, T, C, c.eps, W.xk16, need_x32 ? W.xk : nullptr, g_s);
        k::rms_f16(in_v, Ly.v_in_norm, T, C, c.eps, W.xv16, need_x32 ? W.xv : nullptr, g_s);
        in_q = W.xq, in_k = W.xk, in_v = W.xv;
        xk16 = W.xk16, xv16 = W.xv16;
    }
    const int HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel;
    float *q_p = W.q, *k_p = W.kk, *v_p = W.vv, *r_p = W.rr, *gate_p = W.gate, *sink_p = W.sink;
    float *kd_p = W.dyn, *vd_p = W.dyn;
    if (Ly.sliding) {
        if (Ly.wqkvrg.N > 0) {
            if (msg) {   // the fused rows by the input they take: q | k | v | r, gate (and the sink)
                const int N = Ly.wqkvrg.N;
                matmul_rows(Ly.wqkvrg, 0, HD, in_q, W.x16, T, W.qkv, N);
                matmul_rows(Ly.wqkvrg, HD, KD, in_k, xk16, T, W.qkv + HD, N);
                matmul_rows(Ly.wqkvrg, HD + KD, KD, in_v, xv16, T, W.qkv + HD + KD, N);
                matmul_rows(Ly.wqkvrg, HD + 2 * KD, N - HD - 2 * KD, in_q, W.x16, T, W.qkv + HD + 2 * KD, N);
            } else {
                matmul(Ly.wqkvrg, in_q, W.x16, T, W.qkv, Ly.wqkvrg.N);
            }
            const bool has_sink = !g_dense_q8;
            if (T == 1) {
                q_p = W.qkv;
                k_p = q_p + HD;
                v_p = k_p + KD;
                r_p = v_p + KD;
                gate_p = r_p + HR;
                if (has_sink) sink_p = gate_p + HD;
            } else {
                if (has_sink)
                    unpack_segments(W.qkv, T,
                                    {{W.q, HD}, {W.kk, KD}, {W.vv, KD}, {W.rr, HR}, {W.gate, HD}, {W.sink, c.H}}, g_s);
                else
                    unpack_segments(W.qkv, T, {{W.q, HD}, {W.kk, KD}, {W.vv, KD}, {W.rr, HR}, {W.gate, HD}}, g_s);
            }
            if (!has_sink) gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        } else {
            matmul(Ly.wq, in_q, W.x16, T, q_p, HD);
            matmul(Ly.wk, in_k, xk16, T, k_p, KD);
            matmul(Ly.wv, in_v, xv16, T, v_p, KD);
            matmul(Ly.wr, in_q, W.x16, T, r_p, HR);
            matmul(Ly.wgate, in_q, W.x16, T, gate_p, HD);
            gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        }
        conv_rec(Ly, 0, k_p, Ly.h_k, T, KD);
        conv_rec(Ly, 1, v_p, Ly.h_v, T, KD);
        k::conv4(k_p, Ly.h_k, Ly.sc_k, nullptr, 0, T, KD, W.kconv, g_s);
        k::conv4(v_p, Ly.h_v, Ly.sc_v, nullptr, 0, T, KD, W.vconv, g_s);
    } else {
        if (Ly.wqrg.N > 0) {
            matmul(Ly.wqrg, in_q, W.x16, T, W.qkv, Ly.wqrg.N);
            const bool has_sink = !g_dense_q8;
            if (T == 1) {
                q_p = W.qkv;
                r_p = q_p + HD;
                gate_p = r_p + HR;
                if (has_sink) sink_p = gate_p + HD;
            } else {
                if (has_sink)
                    unpack_segments(W.qkv, T, {{W.q, HD}, {W.rr, HR}, {W.gate, HD}, {W.sink, c.H}}, g_s);
                else
                    unpack_segments(W.qkv, T, {{W.q, HD}, {W.rr, HR}, {W.gate, HD}}, g_s);
            }
            if (!has_sink) gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        } else {
            matmul(Ly.wq, in_q, W.x16, T, q_p, HD);
            matmul(Ly.wr, in_q, W.x16, T, r_p, HR);
            matmul(Ly.wgate, in_q, W.x16, T, gate_p, HD);
            gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        }
        if (!g_dense_q8) {
            const int off_k = T == 1 ? Ly.wqrg.N : 0;
            const int off_v = T == 1 ? Ly.wqrg.N + Ly.wk_dyn.N : 0;
            matmul(Ly.wk_dyn, in_k, xk16, T, W.qkv + off_k, Ly.wk_dyn.N);
            if (T == 1) {
                k_p = W.qkv + off_k;
                kd_p = k_p + KD;
            } else {
                unpack_segments(W.qkv + off_k, T, {{W.kk, KD}, {W.dyn, c.KV * 4}}, g_s);
            }
            conv_rec(Ly, 0, k_p, Ly.h_k, T, KD);
            k::conv4(k_p, Ly.h_k, Ly.sc_k, kd_p, c.KV, T, KD, W.kconv, g_s);

            matmul(Ly.wv_dyn, in_v, xv16, T, W.qkv + off_v, Ly.wv_dyn.N);
            if (T == 1) {
                v_p = W.qkv + off_v;
                vd_p = v_p + KD;
            } else {
                unpack_segments(W.qkv + off_v, T, {{W.vv, KD}, {W.dyn, c.KV * 4}}, g_s);
            }
            conv_rec(Ly, 1, v_p, Ly.h_v, T, KD);
            k::conv4(v_p, Ly.h_v, Ly.sc_v, vd_p, c.KV, T, KD, W.vconv, g_s);
        } else {
            matmul(Ly.wk, in_k, xk16, T, k_p, KD);
            gemm16(Ly.sc_k_dyn16, c.KV * 4, C, xk16, T, kd_p, c.KV * 4);
            conv_rec(Ly, 0, k_p, Ly.h_k, T, KD);
            k::conv4(k_p, Ly.h_k, Ly.sc_k, kd_p, c.KV, T, KD, W.kconv, g_s);

            matmul(Ly.wv, in_v, xv16, T, v_p, KD);
            gemm16(Ly.sc_v_dyn16, c.KV * 4, C, xv16, T, vd_p, c.KV * 4);
            conv_rec(Ly, 1, v_p, Ly.h_v, T, KD);
            k::conv4(v_p, Ly.h_v, Ly.sc_v, vd_p, c.KV, T, KD, W.vconv, g_s);
        }
    }
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f;
    const float v_scale = 32.0f;
    const float k_inv = 1.0f / k_scale, v_inv = 1.0f / v_scale;
    // Long prefill revisits a whole global K/V span. Migrate it in bulk before
    // the flash kernel so warps never have to fault it in one page at a time.
    if (g_kv_managed && !Ly.sliding && T > 8 && pos0 + T > 196608) {
        const size_t bytes = (size_t)(pos0 + T) * KD * (g_kv_fp8 ? 1 : 2);
        CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)Ly.kc8 : (void*)Ly.kc, bytes, Ly.dev, g_s));
        CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)Ly.vc8 : (void*)Ly.vc, bytes, Ly.dev, g_s));
    }
    if (g_attn_at && T == 1) {   // (the position read on the device: the same launches at every position)
        if (g_kv_fp8)
            k::prep_qkv_r_fp8_at(q_p, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, Ly.r_clip, c.H, c.KV, c.D,
                                 c.d_rel, c.qk_clip, c.rel_clip, c.eps, pos_p, !Ly.sliding, c.alpha, c.n_floor,
                                 Ly.kv_cap, k_scale, v_scale, nullptr, g_s, nullptr, nullptr, 0, nullptr,
                                 Ly.page_table);
        else
            k::prep_qkv_r_f16_at(q_p, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, Ly.r_clip, c.H, c.KV, c.D,
                                 c.d_rel, c.qk_clip, c.rel_clip, c.eps, pos_p, !Ly.sliding, c.alpha, c.n_floor,
                                 Ly.kv_cap, nullptr, g_s, nullptr, nullptr, 0, nullptr, Ly.page_table);
    } else if (g_kv_fp8) {
        k::prep_qkv_r_fp8(q_p, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, Ly.r_clip, T, c.H, c.KV, c.D, c.d_rel,
                          c.qk_clip, c.rel_clip, c.eps, Ly.sliding ? nullptr : pos_p, c.alpha, c.n_floor, pos0,
                          Ly.kv_cap, k_scale, v_scale, g_s, Ly.page_table);
    } else {
        k::prep_qkv_r_f16(q_p, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, Ly.r_clip, T, c.H, c.KV, c.D, c.d_rel,
                          c.qk_clip, c.rel_clip, c.eps, Ly.sliding ? nullptr : pos_p, c.alpha, c.n_floor, pos0,
                          Ly.kv_cap, g_s, Ly.page_table);
    }

    const int extent = Ly.sliding ? c.extent_swa : c.extent;
    const int window = Ly.sliding ? c.window : (1 << 30);
    const int k0 = Ly.sliding ? std::max(0, pos0 - c.window + 1) : 0;
    const int nk = pos0 + T - k0;
    const float one = 1.0f, zero = 0.0f;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const int attn_kv_cap = Ly.sliding ? Ly.kv_cap : 0;
    if (T == 1 && g_attn_at) {   // (fixed splits, as the resident path's: k0 and nk follow from *pos_p on the device)
        const int P = Ly.sliding ? std::min(128, std::max(1, (c.window + 63) / 64)) : 128;
        if (g_kv_fp8)
            k::attn_decode_fp8_at(q_p, r_p, sink_p, Ly.kc8, Ly.vc8, attn_kv_cap, c.H, c.KV, pos_p, P, qk_scale * k_inv,
                                  v_inv, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s, Ly.page_table);
        else
            k::attn_decode_f16_at(q_p, r_p, sink_p, Ly.kc, Ly.vc, attn_kv_cap, c.H, c.KV, pos_p, P, qk_scale,
                                  Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s, Ly.page_table);
    } else if (T == 1) {
        if (g_kv_fp8) {
            k::attn_decode_fp8(q_p, r_p, sink_p, Ly.kc8, Ly.vc8, attn_kv_cap, c.H, c.KV, c.D, k0, nk, pos0,
                               qk_scale * k_inv, v_inv, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s,
                               Ly.page_table);
        } else {
            k::attn_decode_f16(q_p, r_p, sink_p, Ly.kc, Ly.vc, attn_kv_cap, c.H, c.KV, c.D, k0, nk, pos0, qk_scale,
                               Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s, Ly.page_table);
        }
    } else if (T <= 8 && g_group && g_group_attn) {
        if (g_kv_fp8) {
            k::attn_multi_fp8(q_p, r_p, sink_p, Ly.kc8, Ly.vc8, attn_kv_cap, T, c.H, c.KV, k0, nk, pos0,
                              qk_scale * k_inv, v_inv, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s,
                              Ly.page_table);
        } else {
            k::attn_multi_f16(q_p, r_p, sink_p, Ly.kc, Ly.vc, attn_kv_cap, T, c.H, c.KV, k0, nk, pos0, qk_scale,
                              Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s, Ly.page_table);
        }
    } else {
        k::to_f16(q_p, (size_t) T * HD, W.x16, g_s);
        uint16_t* lg16 = W.lg16;
        const int GQA = c.H / c.KV;
        // softmax rows (with the relative bias and the sink) -> lg16: the bias as one small GEMM (K = d_rel) first
        auto attn_probs = [&](int Tq, int nk_s, int ts, int k0_s) {
            if (W.relb && extent <= W.relb_ext) {
                const float one_f = 1.0f, zero_f = 0.0f;
                CB(cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, extent, Tq * c.H, c.d_rel, &one_f, Ly.rel_proj,
                                CUDA_R_32F, c.d_rel, r_p + (size_t) ts * HR, CUDA_R_32F, c.d_rel, &zero_f, W.relb,
                                CUDA_R_32F, extent, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
                k::attn_probs_bias_f16(W.lg, lg16, c.H, Tq, nk_s, pos0 + ts, k0_s, qk_scale, W.relb, extent, window,
                                       sink_p + (size_t) ts * c.H, g_s);
            } else {
                k::attn_probs_f16(W.lg, lg16, c.H, Tq, nk_s, pos0 + ts, k0_s, qk_scale, r_p + (size_t) ts * HR,
                                  c.d_rel, Ly.rel_proj, extent, window, sink_p + (size_t) ts * c.H, g_s);
            }
        };
        if ((g_flash || Ly.page_table) && c.D == 128 && W.relb && extent <= W.relb_ext) {
            if (!g_n_sm) CU(cudaDeviceGetAttribute(&g_n_sm, cudaDevAttrMultiProcessorCount, Ly.dev));
            for (int ts = 0; ts < T; ts += Work::kRelbRows) {
                const int Tq = std::min(Work::kRelbRows, T - ts);
                const float one_f = 1.0f, zero_f = 0.0f;
                CB(cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, extent, Tq * c.H, c.d_rel, &one_f, Ly.rel_proj,
                                CUDA_R_32F, c.d_rel, r_p + (size_t) ts * HR, CUDA_R_32F, c.d_rel, &zero_f, W.relb,
                                CUDA_R_32F, extent, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
                const int k_lo = Ly.sliding ? std::max(0, pos0 + ts - c.window + 1) : 0;
                const int ns = k::attn_flash_splits(Tq, c.H, pos0 + ts + Tq - k_lo, g_n_sm);
                if (g_kv_fp8)
                    k::attn_flash_fp8(W.x16 + (size_t) ts * HD, HD, Ly.kc8, Ly.vc8, attn_kv_cap, c.H, c.KV, c.D, Tq,
                                      pos0 + ts, qk_scale * k_inv, v_inv, W.relb, extent, window,
                                      sink_p + (size_t) ts * c.H, W.o + (size_t) ts * HD, HD, W.lg, W.lg_cap, ns, g_s,
                                      Ly.page_table);
                else
                    k::attn_flash_f16(W.x16 + (size_t) ts * HD, HD, Ly.kc, Ly.vc, attn_kv_cap, c.H, c.KV, c.D, Tq,
                                      pos0 + ts, qk_scale, W.relb, extent, window, sink_p + (size_t) ts * c.H,
                                      W.o + (size_t) ts * HD, HD, W.lg, W.lg_cap, ns, g_s, Ly.page_table);
            }
        } else
        for (int ts = 0; ts < T;) {
            const int k0_s = Ly.sliding ? std::max(0, pos0 + ts - c.window + 1) : 0;
            const int nk_ub = pos0 + T - k0_s;
            int Tq = std::max(1, std::min(T - ts, (int) (W.lg_cap / ((size_t) c.H * nk_ub))));
            if (W.relb) Tq = std::min(Tq, Work::kRelbRows);
            const int nk_s = pos0 + ts + Tq - k0_s;
            const long long qn = (long long) Tq * nk_s;
            if (g_kv_fp8) {
                for (int k_off = 0; k_off < nk_s; k_off += W.kv_tmp_cap) {
                    const int nk_c = std::min(W.kv_tmp_cap, nk_s - k_off);
                    k::unpack_kv_fp8_to_f16(Ly.kc8, Ly.vc8, attn_kv_cap, k0_s + k_off, nk_c, KD, k_inv, v_inv, W.kv_k16,
                                            W.kv_v16, g_s, Ly.page_table);
                    for (int g = 0; g < c.KV; ++g) {
                        const uint16_t* Kp = W.kv_k16 + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_T, CUBLAS_OP_N, nk_c, Tq, c.D, &one, Kp, CUDA_R_16F, KD, 0,
                            W.x16 + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_16F, HD, (long long) c.D, &zero,
                            W.lg + (size_t) g * GQA * qn + k_off, CUDA_R_32F, nk_s, qn, GQA, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
                    }
                }
                attn_probs(Tq, nk_s, ts, k0_s);
                for (int k_off = 0; k_off < nk_s; k_off += W.kv_tmp_cap) {
                    const int nk_c = std::min(W.kv_tmp_cap, nk_s - k_off);
                    if (nk_s > W.kv_tmp_cap) {
                        k::unpack_kv_fp8_to_f16(Ly.kc8, Ly.vc8, attn_kv_cap, k0_s + k_off, nk_c, KD, k_inv, v_inv,
                                                W.kv_k16, W.kv_v16, g_s, Ly.page_table);
                    }
                    const float beta = k_off == 0 ? zero : one;
                    for (int g = 0; g < c.KV; ++g) {
                        const uint16_t* Vp = W.kv_v16 + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_N, CUBLAS_OP_N, c.D, Tq, nk_c, &one, Vp, CUDA_R_16F, KD, 0,
                            lg16 + (size_t) g * GQA * qn + k_off, CUDA_R_16F, nk_s, qn, &beta,
                            W.o + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_32F, HD, (long long) c.D, GQA,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    }
                }
            } else {
                const int start = attn_kv_cap > 0 ? (k0_s % attn_kv_cap) : k0_s;
                const int n1 = attn_kv_cap > 0 ? std::min(nk_s, attn_kv_cap - start) : nk_s;
                const int n2 = nk_s - n1;
                for (int g = 0; g < c.KV; ++g) {
                    const uint16_t* Kp1 = Ly.kc + (size_t) start * KD + (size_t) g * c.D;
                    CB(cublasGemmStridedBatchedEx(
                        g_blas, CUBLAS_OP_T, CUBLAS_OP_N, n1, Tq, c.D, &one, Kp1, CUDA_R_16F, KD, 0,
                        W.x16 + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_16F, HD, (long long) c.D, &zero,
                        W.lg + (size_t) g * GQA * qn, CUDA_R_32F, nk_s, qn, GQA, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT));
                    if (n2 > 0) {
                        const uint16_t* Kp2 = Ly.kc + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_T, CUBLAS_OP_N, n2, Tq, c.D, &one, Kp2, CUDA_R_16F, KD, 0,
                            W.x16 + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_16F, HD, (long long) c.D, &zero,
                            W.lg + (size_t) g * GQA * qn + n1, CUDA_R_32F, nk_s, qn, GQA, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
                    }
                }
                attn_probs(Tq, nk_s, ts, k0_s);
                for (int g = 0; g < c.KV; ++g) {
                    const uint16_t* Vp1 = Ly.vc + (size_t) start * KD + (size_t) g * c.D;
                    CB(cublasGemmStridedBatchedEx(
                        g_blas, CUBLAS_OP_N, CUBLAS_OP_N, c.D, Tq, n1, &one, Vp1, CUDA_R_16F, KD, 0,
                        lg16 + (size_t) g * GQA * qn, CUDA_R_16F, nk_s, qn, &zero,
                        W.o + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_32F, HD, (long long) c.D, GQA,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    if (n2 > 0) {
                        const uint16_t* Vp2 = Ly.vc + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_N, CUBLAS_OP_N, c.D, Tq, n2, &one, Vp2, CUDA_R_16F, KD, 0,
                            lg16 + (size_t) g * GQA * qn + n1, CUDA_R_16F, nk_s, qn, &one,
                            W.o + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_32F, HD, (long long) c.D, GQA,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    }
                }
            }
            ts += Tq;
        }
    }
    k::gate_mul_f16(W.o, gate_p, (size_t) T * HD, W.x16, g_dense_q8 && T == 1, g_s);
    matmul(Ly.wo, W.o, W.x16, T, W.tmp, C);
    conv_rec(Ly, 2, W.tmp, Ly.h_attn, T, C);
    if (l % c.block == 0) {
        CU(cudaMemcpyAsync(blk(nb), h_in, TC * 4, cudaMemcpyDeviceToDevice, g_s));
        k::conv4(W.tmp, Ly.h_attn, Ly.sc_attn, nullptr, 0, T, C, r_out, g_s);
    } else {
        k::conv4_res(W.tmp, Ly.h_attn, Ly.sc_attn, nullptr, 0, T, C, h_in, r_out, g_s);
    }
}

// A layer-major prefill pass of many tokens uses nearly every expert of a layer, so the ones not in VRAM can be
// copied in before the layer's routing is known: while the previous layer's experts and this layer's attention run.
// The copy stream then has no idle gap between layers. Slots are taken at the current tick, which keeps the previous
// layer's slots (still being computed) from being evicted; only done when the pool holds both layers with room.
void prefetch_layer(Model& M, int l, Work& W, ExpertCache& EC, int T, const Work* Wpop = nullptr, int own = -1, int ahead = 1) {
    const int pr = ((l % Work::kPfRing) + Work::kPfRing) % Work::kPfRing;
    W.pf_layers[pr] = -1;
    if (getenv("IK2_PREFETCH") && !std::atoi(getenv("IK2_PREFETCH"))) return;
    if (!g_overlap || g_prof || l >= M.c.n_layer || (!dual() && M.L[l].dev != g_cur)) return;
    const Work& U = Wpop ? *Wpop : W;   // (whose picks so far: under EP, GPU 0's)
    const int E = M.c.E, pi = EC.layer_pool[l];
    if (pi < 0 || EC.pools[pi].n_active < (ahead + 1) * E + 16) return;
    Layer& Ly = M.L[l];
    const uint64_t guard_t = EC.tick ? EC.tick : 1;   // protect the currently-computing layer (EC.tick) and prefetched slots
    const uint64_t t = EC.tick + (uint64_t) ahead;   // (the tick its layer will run in: kept till then)
    W.pf_bs[pr].assign(E, -1);
    for (int e = 0; e < E; ++e)
        if ((own < 0 || ep_owner(l, e) == own) && EC.has(l, e)) EC.touch(l, e, t);
    // Only the experts this pass will likely use: P(used) = 1 - (1 - p_e)^(T K) from the prefills so far (p_e the
    // expert's share of the layer's tokens); with little history yet, all of them (IK2_PF_P: the threshold)
    const bool known = !U.use_tot.empty() && U.use_tot[l] >= (uint64_t) 16 * E;
    // (0.999, not 0.5: a request's tokens are alike, so the independent-picks estimate is far too high - at 0.5 a
    // fifth of the prefetched experts went unused; 500 / 800 new tokens 4.2 / 4.3 -> 3.5 / 3.6 s, 21.8k unchanged)
    const double thr = getenv("IK2_PF_P") ? std::atof(getenv("IK2_PF_P")) : 0.999;
    const double picks = (double) T * M.c.K;
    int n = 0;
    for (int e = 0; e < E; ++e) {
        if (EC.has(l, e) || (own >= 0 && ep_owner(l, e) != own)) continue;
        if (known) {
            const double pe = (U.use[(size_t) l * E + e] + 0.5) / (U.use_tot[l] + 0.5 * E);
            if (1.0 - std::pow(1.0 - pe, picks) < thr) continue;
        }
        uint8_t* dst = EC.get(Ly, l, e, t, g_cs, nullptr, false, true, guard_t);
        EC.copy_in(Ly, e, dst, g_cs);
        W.pf_bs[pr][e] = n / Work::kMissBatch;
        if (++n % Work::kMissBatch == 0) CU(cudaEventRecord(W.pf_evs[pr][n / Work::kMissBatch - 1], g_cs));
    }
    if (n % Work::kMissBatch) CU(cudaEventRecord(W.pf_evs[pr][n / Work::kMissBatch], g_cs));
    W.pf_layers[pr] = l;
}

// Each token sums its experts in ascending expert order, exactly as the scalar scatter loop.
__global__ void combine_prefill_groups(const float* y, const int* rows, const float* weights, int C, int K,
                                       float* out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < C / 4; j += blockDim.x) {
        float4 sum = make_float4(0, 0, 0, 0);
        for (int k = 0; k < K; ++k) {
            const int row = rows[t * K + k];
            const float w = weights[row];
            const float4 v = ((const float4*)(y + (size_t)row * C))[j];
            sum.x += w * v.x;
            sum.y += w * v.y;
            sum.z += w * v.z;
            sum.w += w * v.w;
        }
        ((float4*)(out + (size_t)t * C))[j] = sum;
    }
}

void run_prefill_moe(const Model& M, Layer& Ly, int l, int T, const uint16_t* xq16, const int* top, const float* w,
                     const float* r_in, float* h_out, Work& W, ExpertCache& EC, double& t_exp) {
    const Config& c = M.c;
    const int C = c.C, F = c.F, S = T * c.K;
    const double te0 = now();
    if (g_seq_done + 1 < g_seq_next) {
        CU(cudaStreamSynchronize(g_cs));
        if (g_ls) CU(cudaStreamSynchronize(g_ls));
        g_seq_done = g_seq_next - 1;
    }
    std::fill(W.cnt.begin(), W.cnt.end(), 0);
    for (int i = 0; i < S; ++i) ++W.cnt[top[i]];
    if (W.use.empty()) W.use.assign((size_t) c.n_layer * c.E, 0), W.use_tot.assign(c.n_layer, 0);
    const int prl = l % Work::kPfRing;
    const bool pf_here = W.pf_layers[prl] == l && (int) W.pf_bs[prl].size() == c.E;
    for (int e = 0; e < c.E; ++e) {
        W.use[(size_t) l * c.E + e] += W.cnt[e];
        const int k = W.cnt[e];
        if (k) ++g_cnt_hist[k == 1 ? 0 : k == 2 ? 1 : k < 8 ? 2 : 3];
        const bool pfd = pf_here && W.pf_bs[prl][e] >= 0;
        if (k) ++g_src_hist[pfd ? 1 : EC.has(l, e) ? 0 : 2];
        else if (pfd) ++g_src_hist[3];
    }
    W.use_tot[l] += S;
    W.start[0] = 0;
    for (int e = 0; e < c.E; ++e) W.start[e + 1] = W.start[e] + W.cnt[e];
    for (int e = 0; e < c.E; ++e) W.fill[e] = W.start[e];

    const int ps = l & 1;
    int* gidx = W.gidx_h[ps];
    int* inv = W.inv_h[ps];
    float* sg = W.sg_h[ps];
    float* su = W.su_h[ps];
    float* wt = W.wt_h[ps];
    float* wtr = W.wtr_h[ps];
    for (int i = 0; i < S; ++i) {
        const int e = top[i], row = W.fill[e]++;
        gidx[row] = i / c.K;
        inv[i] = row;
        sg[row] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
        su[row] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
        wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][e]);
        wtr[row] = wt[i];
    }

    // the experts on a GPU: d -1 all of them (one GPU), else the ones it owns (IK2_EP), into X.tmp
    auto exec = [&](int d, Work& X, ExpertCache& XC, const uint16_t* xin) {
        const uint64_t tick = ++XC.tick;
        const cudaStream_t cst = g_overlap && !g_prof ? g_cs : g_s;
        X.hit_exps.clear();
        X.miss_exps.clear();
        const double tu = now();
        // A pool with fewer slots than the experts this layer uses (a 4 GB card: ExpertCache::kSmallFloor) cannot pin
        // them all in one tick: the layer then runs its experts in groups that fit, below (run_groups).
        int n_used = 0;
        for (int e = 0; e < c.E; ++e) n_used += W.cnt[e] && (d < 0 || ep_owner(l, e) == d);
        const int grp_cap = XC.pools[XC.layer_pool[l]].n_active - 2;
        // Also in groups (IK2_GROUP_ALWAYS, on by default) a pool that holds the layer's experts but not two layers'
        // (prefetch_layer's need), where it makes two groups of 8 or more: an NVIDIA L4 with 5.6 GiB free (181 slots
        // kept beside a lent chunk) read 5,500 tokens at 772 tok/s in one group, with 5.3 GiB (109 slots, groups)
        // at 875 - the same chunks, 51-52 GiB copied either way.  The same sums in the same order.
        static const bool grp_always = !(getenv("IK2_GROUP_ALWAYS") && !std::atoi(getenv("IK2_GROUP_ALWAYS")));
        const bool grouped = n_used > grp_cap ||
                             (grp_always && cst != g_s && d < 0 && grp_cap / 2 >= 8 && n_used > grp_cap / 2 &&
                              XC.pools[XC.layer_pool[l]].n_active < 2 * c.E + 16 && T * c.K >= 4 * c.E);
        for (int e = 0; e < c.E && !grouped; ++e) {
            if (!W.cnt[e] || (d >= 0 && ep_owner(l, e) != d)) {
                X.slot_ptrs[e] = nullptr;
                continue;
            }
            if (XC.has(l, e)) {
                X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);
                X.hit_exps.push_back(e);
            } else {
                X.slot_ptrs[e] = nullptr;
                X.miss_exps.push_back(e);
            }
        }
        for (int e : X.miss_exps) X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);

        const int n_miss = (int) X.miss_exps.size();
        const int n_batches = (n_miss + Work::kMissBatch - 1) / Work::kMissBatch;
        for (int b = 0; b < n_batches; ++b) {
            const int b0 = b * Work::kMissBatch, b1 = std::min(n_miss, b0 + Work::kMissBatch);
            for (int m = b0; m < b1; ++m) {
                const int e = X.miss_exps[m];
                XC.copy_in(Ly, e, X.slot_ptrs[e], cst);
            }
            if (cst != g_s) CU(cudaEventRecord(X.miss_ev[b], cst));
        }
        XC.t_up += now() - tu;
        g_pf.lap(g_pf.upload);

        static const bool batch_prefill = getenv("IK2_BATCH_PREFILL") && atoi(getenv("IK2_BATCH_PREFILL"));
        const bool batch = batch_prefill && !grouped && d == -1 && !Ly.tab_h.empty() && n_miss == 0 && T >= 64 && C % 8 == 0 &&
                           (size_t)S * (2 * std::max(C, F) + 4 * C) <= X.lg_cap * 4 &&
                           (size_t)S * 2 * F * sizeof(float) <= X.gu32_bytes;
        if (batch) {
            for (int t = 0; t < T; ++t)
                std::sort(inv + t * c.K, inv + (t + 1) * c.K);
        }
        CU(cudaMemcpyAsync(X.gidx, gidx, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.inv, inv, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.sg, sg, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.su, su, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.wtr, wtr, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        auto gate_up_product = [&](int e, const uint16_t* input, float* output) {
            const uint8_t* blob = X.slot_ptrs[e];
            if (Ly.ty[0] == Ly.ty[1]) {
                k::decode_f16(Ly.ty[0], blob, (size_t)2 * F * C, X.w16, g_s);
            } else {
                k::decode_f16(Ly.ty[0], blob, (size_t)F * C, X.w16, g_s);
                k::decode_f16(Ly.ty[1], blob + Ly.eb[0], (size_t)F * C, X.w16 + (size_t)F * C, g_s);
            }
            gemm16(X.w16, 2 * F, C, input, W.cnt[e], output, 2 * F);
        };
        auto down_product = [&](int e, const uint16_t* hidden, float* output) {
            const uint8_t* down = X.slot_ptrs[e] + Ly.eb[0] + Ly.eb[1];
            k::decode_f16(Ly.ty[2], down, (size_t)C * F, X.w16, g_s);
            gemm16(X.w16, C, F, hidden, W.cnt[e], output, C);
        };
        if (batch) {
            // Attention has finished. Its temporary output is free until the next visit.
            uint16_t* sorted_input = (uint16_t*)X.lg;
            float* sorted_out = (float*)(sorted_input + (size_t)S * std::max(C, F));
            gather_f16_16_kernel<<<S, 256, 0, g_s>>>(xin, X.gidx, S, C, sorted_input);
            for (int e : X.hit_exps) {
                const size_t offset = W.start[e];
                gate_up_product(e, sorted_input + offset * C, X.gu32 + offset * 2 * F);
            }
            k::swiglu_cap_f32(X.gu32, S, F, X.sg, X.su, c.gate_cap, c.up_cap, sorted_input, g_s);
            for (int e : X.hit_exps) {
                const size_t offset = W.start[e];
                down_product(e, sorted_input + offset * F, sorted_out + offset * C);
            }
            combine_prefill_groups<<<T, 256, 0, g_s>>>(sorted_out, X.inv, X.wtr, C, c.K, X.tmp);
            X.pf_layers[l % Work::kPfRing] = -1;
            return;
        }
        CU(cudaMemsetAsync(X.tmp, 0, (size_t) T * C * 4, g_s));

        // Each expert: its tokens gathered, gate/up, SwiGLU, down, then added into tmp with their weights. The experts run
        // in index order whatever is cached (each waiting for its copies), so the sums' order and the result do not
        // depend on the cache. Only [T][C] of scratch: no [T * K][C] copies of the inputs or the outputs.
        auto run_exp = [&](int e) {
            const int cnt_e = W.cnt[e], st_e = W.start[e];
            gather_f16_16_kernel<<<cnt_e, 256, 0, g_s>>>(xin, X.gidx + st_e, cnt_e, C, X.ex16);
            gate_up_product(e, X.ex16, X.gu32);
            k::swiglu_cap_f32(X.gu32, cnt_e, F, X.sg + st_e, X.su + st_e, c.gate_cap, c.up_cap, X.h16, g_s);
            down_product(e, X.h16, X.y32);
            scatter_add_rows_kernel<<<cnt_e, 256, 0, g_s>>>(X.y32, X.gidx + st_e, X.wtr + st_e, C, X.tmp, C);
        };
        if (grouped) {
            // The layer's experts in index order, as many a group as the pool can pin (its slots but 2), a tick each:
            // the same sums in the same order as one group.  A group's misses are copied into slots the group before
            // may still be reading, so the copy stream first waits for that group's GEMMs.
            // Two at a time (IK2_GROUP_PP, on by default where a group still holds 8 experts): groups of half that, a
            // group's misses never put in the slots of the group before (guard_t: its tick), so the copy stream waits
            // only for the GEMMs of the group two back and copies a group in while the one before computes.  With
            // one group at a time the link stood idle at every group's end until its last GEMMs were done - with a
            // pool that lends all but a miss batch's slots and 2 (chunk_lend_begin), every 24 experts.
            static cudaEvent_t done_ev[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
            static const bool pp_on = !(getenv("IK2_GROUP_PP") && !std::atoi(getenv("IK2_GROUP_PP")));
            cudaEvent_t* gev = done_ev[d < 0 ? 0 : d];
            for (int i = 0; i < 2; ++i)
                if (!gev[i]) CU(cudaEventCreateWithFlags(&gev[i], cudaEventDisableTiming));
            const bool pp = pp_on && cst != g_s && grp_cap / 2 >= 8;
            const int cap = std::max(1, pp ? grp_cap / 2 : grp_cap);
            std::vector<int> grp, gmiss;
            int g = 0;
            for (int e0 = 0; e0 < c.E; ++g) {
                grp.clear(), gmiss.clear();
                int e = e0;
                for (; e < c.E && (int) grp.size() < cap; ++e)
                    if (W.cnt[e] && (d < 0 || ep_owner(l, e) == d)) grp.push_back(e);
                e0 = e;
                if (grp.empty()) break;
                if (cst != g_s) {
                    if (!pp || g == 0) {   // (every GEMM before: the visits before this one, or the group before)
                        CU(cudaEventRecord(gev[0], g_s));
                        CU(cudaStreamWaitEvent(cst, gev[0], 0));
                    } else if (g >= 2) {   // (the GEMMs of the group two back; the first group's waited for all)
                        CU(cudaStreamWaitEvent(cst, gev[g & 1], 0));
                    }
                }
                const double tg0 = now();
                const uint64_t gt = ++XC.tick;
                const uint64_t guard = pp && g > 0 ? gt - 1 : 0;   // (the group before's slots kept: it may still compute)
                for (int x : grp) {
                    if (XC.has(l, x)) X.slot_ptrs[x] = XC.get(Ly, l, x, gt, cst, nullptr, false, true);
                    else gmiss.push_back(x);
                }
                for (int x : gmiss) X.slot_ptrs[x] = XC.get(Ly, l, x, gt, cst, nullptr, false, true, guard);
                const int nm = (int) gmiss.size(), nb = (nm + Work::kMissBatch - 1) / Work::kMissBatch;
                X.miss_pos.assign(c.E, -1);
                for (int b = 0; b < nb; ++b) {
                    const int b0 = b * Work::kMissBatch, b1 = std::min(nm, b0 + Work::kMissBatch);
                    for (int m = b0; m < b1; ++m) XC.copy_in(Ly, gmiss[m], X.slot_ptrs[gmiss[m]], cst), X.miss_pos[gmiss[m]] = m;
                    if (cst != g_s) CU(cudaEventRecord(X.miss_ev[b], cst));
                }
                XC.t_up += now() - tg0;
                int waited = -1;
                for (int x : grp) {
                    if (X.miss_pos[x] >= 0 && cst != g_s && X.miss_pos[x] / Work::kMissBatch > waited)
                        CU(cudaStreamWaitEvent(g_s, X.miss_ev[waited = X.miss_pos[x] / Work::kMissBatch], 0));
                    run_exp(x);
                }
                if (pp) CU(cudaEventRecord(gev[g & 1], g_s));   // (this group's GEMMs: the group after next waits)
            }
            X.pf_layers[l % Work::kPfRing] = -1;
            return;
        }
        const bool pf = X.pf_layers[l % Work::kPfRing] == l;
        X.miss_pos.assign(c.E, -1);
        for (int m = 0; m < n_miss; ++m) X.miss_pos[X.miss_exps[m]] = m;
        int pf_waited = -1, miss_waited = -1;
        for (int e = 0; e < c.E; ++e) {
            if (!W.cnt[e] || (d >= 0 && ep_owner(l, e) != d)) continue;
            if (pf && X.pf_bs[l % Work::kPfRing][e] >= 0 && X.pf_bs[l % Work::kPfRing][e] > pf_waited)
                CU(cudaStreamWaitEvent(g_s, X.pf_evs[l % Work::kPfRing][pf_waited = X.pf_bs[l % Work::kPfRing][e]], 0));
            if (X.miss_pos[e] >= 0 && cst != g_s && X.miss_pos[e] / Work::kMissBatch > miss_waited)
                CU(cudaStreamWaitEvent(g_s, X.miss_ev[miss_waited = X.miss_pos[e] / Work::kMissBatch], 0));
            run_exp(e);
        }
        X.pf_layers[l % Work::kPfRing] = -1;
    };
    if (g_ep) {   // GPU 1's experts on GPU 1 (the input over, its sums back), GPU 0's meanwhile
        CU(cudaEventRecord(g_ep_x, g_s));
        use_dev(1);
        Work& X1 = dev_work(1);
        CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
        CU(cudaMemcpyPeerAsync(X1.xq16_sup, 1, xq16, 0, (size_t) T * C * 2, g_s));
        exec(1, X1, dev_cache(1), X1.xq16_sup);
        CU(cudaEventRecord(g_ep_done, g_s));
        use_dev(0);
        exec(0, W, EC, xq16);
        CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
        CU(cudaMemcpyPeerAsync(W.y32, 0, X1.tmp, 1, (size_t) T * C * 4, g_s));
        k::add(W.tmp, W.y32, (size_t) T * C, W.tmp, g_s);
    } else if (g_tp) {
        // tensor-parallel experts: (1) each GPU its half of every expert's h into tp_h (GPU 1 with the input copied
        // over), (2) the halves swapped, (3) each GPU its half of the output rows, GPU 1's columns copied to GPU 0
        const int Fd = F / 2, Cd = C / 2;
        auto tp_gu = [&](int d, Work& X, ExpertCache& XC, const uint16_t* xin) {
            const uint64_t tick = ++XC.tick;
            const cudaStream_t cst = g_overlap && !g_prof ? g_cs : g_s;
            X.hit_exps.clear();
            X.miss_exps.clear();
            for (int e = 0; e < c.E; ++e) {
                if (!W.cnt[e]) {
                    X.slot_ptrs[e] = nullptr;
                    continue;
                }
                if (XC.has(l, e)) {
                    X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);
                    X.hit_exps.push_back(e);
                } else {
                    X.slot_ptrs[e] = nullptr;
                    X.miss_exps.push_back(e);
                }
            }
            for (int e : X.miss_exps) X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);
            const int n_miss = (int) X.miss_exps.size();
            const int n_batches = (n_miss + Work::kMissBatch - 1) / Work::kMissBatch;
            for (int b = 0; b < n_batches; ++b) {
                const int b0 = b * Work::kMissBatch, b1 = std::min(n_miss, b0 + Work::kMissBatch);
                for (int m = b0; m < b1; ++m) XC.copy_in(Ly, X.miss_exps[m], X.slot_ptrs[X.miss_exps[m]], cst);
                if (cst != g_s) CU(cudaEventRecord(X.miss_ev[b], cst));
            }
            CU(cudaMemcpyAsync(X.gidx, gidx, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            CU(cudaMemcpyAsync(X.sg, sg, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            CU(cudaMemcpyAsync(X.su, su, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            CU(cudaMemcpyAsync(X.wtr, wtr, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            size_t o0, b0g, o1, b1u;
            tp_part(Ly, d, 0, o0, b0g);
            tp_part(Ly, d, 1, o1, b1u);
            const bool pf = X.pf_layers[l % Work::kPfRing] == l;
            X.miss_pos.assign(c.E, -1);
            for (int m = 0; m < n_miss; ++m) X.miss_pos[X.miss_exps[m]] = m;
            int pf_waited = -1, miss_waited = -1;
            for (int e = 0; e < c.E; ++e) {
                if (!W.cnt[e]) continue;
                if (pf && X.pf_bs[l % Work::kPfRing][e] >= 0 && X.pf_bs[l % Work::kPfRing][e] > pf_waited)
                    CU(cudaStreamWaitEvent(g_s, X.pf_evs[l % Work::kPfRing][pf_waited = X.pf_bs[l % Work::kPfRing][e]], 0));
                if (X.miss_pos[e] >= 0 && cst != g_s && X.miss_pos[e] / Work::kMissBatch > miss_waited)
                    CU(cudaStreamWaitEvent(g_s, X.miss_ev[miss_waited = X.miss_pos[e] / Work::kMissBatch], 0));
                const int cnt_e = W.cnt[e], st_e = W.start[e];
                const uint8_t* sl = X.slot_ptrs[e];
                gather_f16_16_kernel<<<cnt_e, 256, 0, g_s>>>(xin, X.gidx + st_e, cnt_e, C, X.ex16);
                if (Ly.ty[0] == Ly.ty[1]) {
                    k::decode_f16(Ly.ty[0], sl, (size_t) 2 * Fd * C, X.w16, g_s);
                } else {
                    k::decode_f16(Ly.ty[0], sl, (size_t) Fd * C, X.w16, g_s);
                    k::decode_f16(Ly.ty[1], sl + b0g, (size_t) Fd * C, X.w16 + (size_t) Fd * C, g_s);
                }
                gemm16(X.w16, 2 * Fd, C, X.ex16, cnt_e, X.gu32, 2 * Fd);
                k::swiglu_cap_f32(X.gu32, cnt_e, Fd, X.sg + st_e, X.su + st_e, c.gate_cap, c.up_cap, X.h16, g_s);
                CU(cudaMemcpy2DAsync(X.tp_h + (size_t) st_e * F + (size_t) d * Fd, (size_t) F * 2, X.h16, (size_t) Fd * 2,
                                     (size_t) Fd * 2, cnt_e, cudaMemcpyDeviceToDevice, g_s));
            }
            X.pf_layers[l % Work::kPfRing] = -1;
            CU(cudaEventRecord(g_tp_h[d], g_s));
        };
        auto tp_dn = [&](int d, Work& X, const Work& O) {
            // the other GPU's half of h in, then this GPU's rows of down for every expert
            CU(cudaStreamWaitEvent(g_s, g_tp_h[1 - d], 0));
            CU(cudaMemcpy2DAsync(X.tp_h + (size_t) (1 - d) * Fd, (size_t) F * 2, O.tp_h + (size_t) (1 - d) * Fd,
                                 (size_t) F * 2, (size_t) Fd * 2, S, cudaMemcpyDefault, g_s));
            CU(cudaMemsetAsync(X.tmp, 0, (size_t) T * C * 4, g_s));
            size_t o, b0g, b1u;
            tp_part(Ly, d, 0, o, b0g);
            tp_part(Ly, d, 1, o, b1u);
            for (int e = 0; e < c.E; ++e) {
                if (!W.cnt[e]) continue;
                const int cnt_e = W.cnt[e], st_e = W.start[e];
                k::decode_f16(Ly.ty[2], X.slot_ptrs[e] + b0g + b1u, (size_t) Cd * F, X.w16, g_s);
                gemm16(X.w16, Cd, F, X.tp_h + (size_t) st_e * F, cnt_e, X.y32, Cd);
                scatter_add_rows_kernel<<<cnt_e, 256, 0, g_s>>>(X.y32, X.gidx + st_e, X.wtr + st_e, Cd,
                                                               X.tmp + (size_t) d * Cd, C);
            }
        };
        Work& X1 = dev_work(1);
        CU(cudaEventRecord(g_ep_x, g_s));
        use_dev(1);
        CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
        CU(cudaMemcpyPeerAsync(X1.xq16_sup, 1, xq16, 0, (size_t) T * C * 2, g_s));
        tp_gu(1, X1, dev_cache(1), X1.xq16_sup);
        use_dev(0);
        tp_gu(0, W, EC, xq16);
        use_dev(1);
        tp_dn(1, X1, W);
        CU(cudaEventRecord(g_ep_done, g_s));
        use_dev(0);
        tp_dn(0, W, X1);
        CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
        CU(cudaMemcpy2DAsync(W.tmp + Cd, (size_t) C * 4, X1.tmp + Cd, (size_t) C * 4, (size_t) Cd * 4, T,
                             cudaMemcpyDefault, g_s));
    } else {
        exec(-1, W, EC, xq16);
    }
    g_pf.lap(g_pf.experts);
    t_exp += now() - te0;
    conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
    k::conv4_res(W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, r_in, h_out, g_s);
}

void run_head(const Model& M, int T, bool all_logits, OutMode out_mode, int nb, const float* h_in, Work& W,
              std::vector<float>& logits_out, std::vector<int>* argmax_out) {
    const Config& c = M.c;
    const int C = c.C;
    const size_t TC = (size_t) T * C;
    g_pf.start();
    if (out_mode != OutMode::kNone || g_taps) {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = W.blocks + (size_t) i * W.blk_ld * C;
        st.st[nb] = h_in;
        if (out_mode != OutMode::kNone && (all_logits || T == 1)) {
            k::RmsOuts outs{};
            outs.w[0] = M.out_norm;
            outs.y16[0] = W.x16;
            outs.y32[0] = (g_taps || g_dense_q8) ? W.xq : nullptr;
            k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
            if (g_taps)
                CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, TC * 4, cudaMemcpyDeviceToDevice, g_s));
        } else {
            k::attn_res(st, nb + 1, M.out_res_score, 1, T, C, 1e-6f, W.tmp, g_s);
            k::rms(W.tmp, M.out_norm, T, C, c.eps, W.xq, g_s);
            if (g_taps)
                CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, TC * 4, cudaMemcpyDeviceToDevice, g_s));
            if (out_mode != OutMode::kNone) k::to_f16(W.xq + (size_t) (T - 1) * C, (size_t) C, W.x16, g_s);
        }
        if (out_mode != OutMode::kNone) {
            const int t0 = all_logits ? 0 : T - 1, nt = T - t0;
            if (out_mode == OutMode::kArgmax) {
                argmax_out->resize(nt);
                for (int i = 0; i < nt; i += 16) {
                    const int n = std::min(16, nt - i);
                    matmul(M.out_w, W.xq + (size_t) (t0 + i) * C, W.x16 + (size_t) i * C, n, W.logits, c.n_rows);
                    if (n == 1) k::argmax_sum(W.logits, nullptr, nullptr, c.n_vocab, W.argmax_d + i, g_s);
                    else k::argmax_rows(W.logits, c.n_rows, n, c.n_vocab, W.argmax_d + i, g_s);
                }
                CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) nt * 4, cudaMemcpyDeviceToHost, g_s));
                CU(cudaStreamSynchronize(g_s));
                for (int i = 0; i < nt; ++i) (*argmax_out)[i] = W.argmax_h[i];
            } else {
                for (int i = 0; i < nt; i += 16) {   // (W.logits holds 16 rows)
                    const int n = std::min(16, nt - i);
                    matmul(M.out_w, W.xq + (size_t) (t0 + i) * C, W.x16 + (size_t) i * C, n, W.logits, c.n_rows);
                    k::softcap(W.logits, (size_t) n * c.n_rows, c.logit_cap, g_s);
                    const size_t at = logits_out.size();
                    logits_out.resize(at + (size_t) n * c.n_vocab);
                    CU(cudaMemcpy2DAsync(logits_out.data() + at, (size_t) c.n_vocab * 4, W.logits,
                                         (size_t) c.n_rows * 4, (size_t) c.n_vocab * 4, n, cudaMemcpyDeviceToHost,
                                         g_s));
                }
                CU(cudaStreamSynchronize(g_s));
            }
        }
    }
    g_pf.lap(g_pf.rest);
}

// ---- the resident token path
// When the cache holds every expert of the model (Inkling-2-Mini on a 24 GB card) none is ever missing or evicted, so
// an expert's blocks are found on the device (Layer::tab_blob) and a token needs nothing from the host between its
// embedding and its logits: no routing round trip a layer, no table upload.  The position is read on the device too
// (W.pos), so a token's launches do not change from one token to the next and are replayed as one CUDA graph.  The
// dense weights are the GGUF's blocks (IK2_DENSE=q8, the default when the experts fit), one product a launch.
bool g_fast = false;        // set at load: every expert resident, one GPU, the dense weights as blocks (IK2_FAST=0: no)
bool g_fast_want = false;
bool g_graph = true;        // IK2_GRAPH=0: the resident path's launches one by one
bool g_block = true;        // IK2_BLOCK=0: a verify window through forward() instead of the block path
int g_attn_mma = 1;         // a token's attention on the tensor cores (IK2_ATTN_MMA=0: the scalar kernels; 2: the
                            // layers without a window only)
int g_mma_split = 1;        // its blocks a K / V head (k::attn_decode_mma_blocks: the device filled once)
struct FastGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};
bool tier_active = false;
bool stage_cold = false;
FastGraph g_fgraph[2][4]; // by tier, OutMode (single active slot, evicted on slot switch)
int g_fgraph_slot = -1;

// ---- the token graph (IK2_TOKEN_GRAPH, the default with the CPU lane): a token of the cache path - experts in host
// memory, a VRAM cache of them - as one CUDA graph, the resident path's launches, its experts the cached ones.  At
// each visit the GPU writes its picks and the MoE's input to mapped host memory and raises a flag; the host, waiting
// on that flag, computes the picks not in the cache on the CPU lane, writes their rows to mapped memory and raises
// its own flag, which a one-thread kernel on the GPU waits for before the combine reads them.  Meanwhile the GPU runs
// the cached picks.  No sync, no launch from the host between a token's embedding and its logits: forward()'s path
// spent ~9 ms a token in launches and in waking up after 48 syncs.  The cache changes between tokens only (the device
// table of where each expert is - null: not in VRAM - is uploaded before a token, never during one), so no expert a
// token reads is replaced while it runs.
struct TgState {
    bool tried = false, ok = false, dirty = true;
    int nv = 0, K = 0, C = 0, E = 0, nl = 0;
    unsigned seq = 0;
    unsigned *seq_h = nullptr, *seq_d = nullptr;                 // pinned / device: the token's number
    volatile unsigned* rflag_h = nullptr;                        // mapped [nv]: the GPU's picks are out
    unsigned* rflag_d = nullptr;
    volatile unsigned* cflag_h = nullptr;                        // mapped [nv]: the CPU's rows are in
    unsigned* cflag_d = nullptr;
    int *ptop_h = nullptr, *ptop_d = nullptr;                    // mapped [nv][K]: the picks
    const uint8_t **pblob_h = nullptr, **pblob_d = nullptr;      // mapped [nv][K]: their slots as the GPU saw them
    float *px_h = nullptr, *px_d = nullptr;                      // mapped [nv][C]: the MoE's input
    float *yh_h = nullptr, *yh_d = nullptr;                      // mapped [nv][K][C]: the CPU's rows
    // mapped [nl][E]: an expert's slot (null: not in VRAM).  The GPU fills an entry when it stages an expert in (the
    // visits after it, this token's too, find it there); the host takes entries out between tokens only.
    const uint8_t* volatile* tab_h = nullptr;
    const uint8_t** tab_d = nullptr;
    // Staging (IK2_TG_STAGE misses a visit, default 1): the GPU itself copies a missed expert from host memory (its
    // blocks laid out as a slot's, read over PCIe from the kernel) into a reserved slot and runs it there, while the
    // CPU lane takes the visit's other misses.  The reserve: slots taken out of the cache between tokens, a list a
    // pool in mapped memory that the GPU takes from; what it took comes back in a log a visit.
    int gmax = 0, rmax = 0;
    std::vector<const uint8_t*> hdev;                            // a layer's host experts, as the device sees them
    int *rcount_h = nullptr, *rcount_d = nullptr;                // mapped [pools]: slots left in the reserve
    int *rslot_h = nullptr, *rslot_d = nullptr;                  // mapped [pools][rmax]: their indices
    std::vector<int> rcap;
    int *plog_h = nullptr, *plog_d = nullptr;                    // mapped [nv][2 gmax]: (expert, slot) staged
    int *plogn_h = nullptr, *plogn_d = nullptr;                  // mapped [nv]: how many
    void* sjobs_d = nullptr;                                     // device [nv][gmax]: the staging jobs
    int* sjobn_d = nullptr;                                      // device [nv]: how many
    int* sdone_d = nullptr;                                      // device [nv][gmax]: a job's blocks done
    cudaStream_t side = nullptr;                                 // the graph's side branch: the copies
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    std::vector<uint8_t> inflight;                               // (unused: the copies are the GPU's now)
    int mid = 0;
    cudaGraphExec_t exec[4] = {};
    uint64_t key[4] = {};
    // Zero-copy (IK2_TG_ZC misses a visit, default 0: off): the GPU runs a miss itself, its kernels reading the
    // expert's blocks from host memory over PCIe (hdev), instead of the CPU lane.  With few cores the lane is the
    // token's slowest part (an L4 as an 8 GB card: 24.5 tok/s on 6 cores, 20.1 on 4) while the link waits; this
    // splits a visit's misses between the two.  Not the staged ones (those the lane computes this visit).
    int zmax = 0;
    uint64_t tokens = 0, hits = 0, misses = 0, copies = 0, recorded = 0, zc = 0;
    double t_route = 0, t_cpu = 0, t_all = 0;
} g_tg;
int g_token_graph = 1;     // IK2_TOKEN_GRAPH=0: forward()'s path for every token
bool g_tg_cap = false;     // fast_token_launches records the token graph's launches (the cache path's experts)

// Up to zmax of the visit's misses past the first *staged (the ones tg_stage_plan_kernel took) given their blocks in
// host memory: the expert kernels then read them over PCIe, and the host and tg_combine_conv_kernel take them for
// the device's (blob set).  One thread.
__global__ void tg_zerocopy_kernel(const int* __restrict__ top, const uint8_t** blob, int K, const uint8_t* host,
                                   size_t host_sb, int zmax, const int* staged) {
    int skip = staged ? *(const volatile int*) staged : 0, n = 0;
    for (int i = 0; i < K && n < zmax; ++i) {
        if (blob[i]) continue;
        if (skip > 0) {
            --skip;
            continue;
        }
        blob[i] = host + (size_t) top[i] * host_sb;
        ++n;
    }
}

__global__ void tg_publish_kernel(const int* __restrict__ top, const uint8_t* const* __restrict__ blob,
                                  const float* __restrict__ x, int K, int C, int* ptop, const uint8_t** pblob, float* px,
                                  unsigned* flag, const unsigned* __restrict__ seq) {
    const float4* x4 = (const float4*) x;
    float4* p4 = (float4*) px;
    for (int i = threadIdx.x; i < (C >> 2); i += blockDim.x) p4[i] = x4[i];
    if (threadIdx.x < K) ptop[threadIdx.x] = top[threadIdx.x], pblob[threadIdx.x] = blob[threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0) {   // (one fence, after the barrier: cumulative, it orders the block's writes before the flag)
        __threadfence_system();
        *(volatile unsigned*) flag = *seq;
    }
}
__global__ void tg_wait_kernel(const unsigned* flag, const unsigned* __restrict__ seq) {
    const unsigned s = *seq;
    while (*(const volatile unsigned*) flag != s) __nanosleep(128);
    __threadfence_system();
}
// moe_combine_conv_kernel's, a slot's row from the device's experts or, a slot not on the device, the CPU's
__global__ void tg_combine_conv_kernel(const float* __restrict__ y, const float* yh, const uint8_t* const* blob,
                                       const float* __restrict__ wt, int K, int C, float* hist,
                                       const float* __restrict__ w, const float* res, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float a = 0.0f;
    for (int k = 0; k < K; ++k) a += wt[k] * (blob[k] ? y[(size_t) k * C + c] : ((const volatile float*) yh)[(size_t) k * C + c]);
    const float h0 = hist[c], h1 = hist[(size_t) C + c], h2 = hist[(size_t) 2 * C + c];
    const float* wc = w + (size_t) c * 4;
    float b = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * a;
    if (res) b += res[c];
    out[c] = b;
    hist[c] = h1;
    hist[(size_t) C + c] = h2;
    hist[(size_t) 2 * C + c] = a;
}

// Staging: the visit's misses, up to gmax, each given a slot from its pool's reserve (mapped: the host fills it
// between tokens), its table entry written (the next visits find it), its pick's slot set (this visit's experts run
// it) and a job to copy it in; the (expert, slot) pairs logged for the host's books.  One thread.
struct TgStageJob {
    const uint4* src;
    uint4* dst;
    const uint8_t** entry;   // (mapped: the expert's table entry, written once its blocks are in)
};
__global__ void tg_stage_plan_kernel(const int* __restrict__ top, const uint8_t* const* __restrict__ blob, int K,
                                     const uint8_t** tab, int* rcount, const int* rslot, uint8_t* const* paddr,
                                     const uint8_t* host, size_t host_sb, int gmax, TgStageJob* jobs, int* njobs,
                                     int* done, int* plog, int* plogn) {
    int n = 0, left = *(volatile int*) rcount;
    for (int i = 0; i < K && n < gmax && left > 0; ++i) {
        if (blob[i]) continue;
        const int e = top[i], sl = ((const volatile int*) rslot)[--left];
        uint8_t* dst = paddr[sl];
        jobs[n] = {(const uint4*) (host + (size_t) e * host_sb), (uint4*) dst, tab + e};
        done[n] = 0;
        plog[2 * n] = e, plog[2 * n + 1] = sl;
        ++n;
    }
    *(volatile int*) rcount = left;
    *njobs = n;
    *(volatile int*) plogn = n;
}
// the copies (a job a column of blocks, its 16-byte words read from host memory over PCIe, ~22 GB/s with 8 blocks);
// a job's last block writes its table entry, so a visit finds the expert only once all of it is in
__global__ void tg_stage_copy_kernel(const TgStageJob* __restrict__ jobs, const int* __restrict__ njobs, int* done,
                                     size_t n16) {
    const int j = blockIdx.y;
    if (j >= *njobs) return;
    const uint4* src = jobs[j].src;
    uint4* dst = jobs[j].dst;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(done + j, 1) == (int) gridDim.x - 1) {
            __threadfence_system();
            *(const uint8_t* volatile*) jobs[j].entry = (const uint8_t*) dst;
        }
    }
}

struct HostExpertPlan {
    ik2::cpu::TransferBuffers buffers;
    std::vector<std::shared_ptr<ik2::cpu::PackedLayer>> packed;
    std::vector<uint8_t> active;
    bool forced = false;
};
HostExpertPlan host_plan;

void prepare_host_experts(Model& model, size_t bytes_needed, int depth) {
#if defined(IK2_HOST_AVX2) && (defined(__GNUC__) || defined(__clang__))   // (CMake: GCC / Clang only)
    static int threads = getenv("IK2_DEEP_CPU_THREADS") ? std::max(0, atoi(getenv("IK2_DEEP_CPU_THREADS"))) : 0;
    if (!threads || !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c"))
        return;
    if (model.c.C % 64 || model.c.F % 64) return;
    const int limit = getenv("IK2_DEEP_CPU_MIN") ? std::max(0, atoi(getenv("IK2_DEEP_CPU_MIN"))) : 524288;
    host_plan.forced = getenv("IK2_DEEP_CPU_TEST") && atoi(getenv("IK2_DEEP_CPU_TEST"));
    const auto& c = model.c;
    if ((!host_plan.forced && (depth < limit || !bytes_needed))) {
        if (host_plan.active.empty()) return;
        bytes_needed = 0;
    }
    struct Choice {
        int layer;
        double visits_per_byte;
        size_t bytes;
        bool q8;
    };
    std::vector<Choice> choices;
    for (int l = 0; l < c.n_layer; ++l) {
        const auto& layer = model.L[l];
        const bool q8 = layer.ty[0] == k::kQ8_0;
        if (layer.ty[1] != layer.ty[0] || layer.ty[2] != layer.ty[0] || (!q8 && layer.ty[0] != k::kNVFP4)) continue;
        const size_t bytes = (size_t)c.E * (layer.eb[0] + layer.eb[1] + layer.eb[2]);
        const int visits = (l >= c.core0 && l < c.core1) ? c.n_pass : 1;
        choices.push_back({l, (double)visits / bytes, bytes, q8});
    }
    std::stable_sort(choices.begin(), choices.end(),
                     [](const Choice& a, const Choice& b) { return a.visits_per_byte < b.visits_per_byte; });
    std::vector<uint8_t> active(c.n_layer);
    size_t placed = 0;
    for (const auto& choice : choices) {
        if (!host_plan.forced && placed >= bytes_needed) break;
        active[choice.layer] = 1;
        placed += choice.bytes;
    }
    if (active == host_plan.active) return;
    auto& buffers = host_plan.buffers;
    if (placed && !buffers.picks) {
        CU(cudaHostAlloc(&buffers.picks, c.K * sizeof(int), cudaHostAllocPortable));
        CU(cudaHostAlloc(&buffers.input, c.C * sizeof(float), cudaHostAllocPortable));
        CU(cudaHostAlloc(&buffers.gate_up, c.K * 2 * c.F * sizeof(float), cudaHostAllocPortable));
        CU(cudaHostAlloc(&buffers.hidden, c.K * c.F * sizeof(uint16_t), cudaHostAllocPortable));
        CU(cudaHostAlloc(&buffers.output, c.K * c.C * sizeof(float), cudaHostAllocPortable));
        host_plan.packed.resize(c.n_layer);
    }
    const double start = now();
    try {
        for (const auto& choice : choices) {
            const int l = choice.layer;
            if (!active[l] || host_plan.packed[l]) continue;
            auto& layer = model.L[l];
            host_plan.packed[l] =
                ik2::cpu::pack_layer(c.C, c.F, c.K, c.E, layer.host, layer.stride, threads, choice.q8, buffers);
        }
    } catch (const std::bad_alloc&) {
        threads = 0;
        active.assign(c.n_layer, 0);
        std::fprintf(stderr, "host expert allocation failed, using GPU staging\n");
    }
    // A captured host node owns a stable pointer to each selected packed layer.
    // Synchronize before replacing the graph for a different placement.
    CU(cudaStreamSynchronize(g_s));
    for (auto& graph : g_fgraph[1]) {
        if (graph.exec) CU(cudaGraphExecDestroy(graph.exec));
        if (graph.graph) CU(cudaGraphDestroy(graph.graph));
        graph = {};
    }
    host_plan.active = std::move(active);
    if (!threads) host_plan.packed.clear();
    std::fprintf(stderr, "deep CPU: %zu layers, %d threads, placement %.2f s\n",
                 (size_t)std::count(host_plan.active.begin(), host_plan.active.end(), uint8_t(1)), threads,
                 now() - start);
#endif
}

// one token's launches: its embedding row in W.emb_h and its position in W.pos_h[0] (pinned host; copied first)
// Stage only remote expert blobs with long, coalesced PCIe reads.
__global__ void stage_selected_experts(const uint8_t* const* table, const uint8_t* remote, const int* indices,
                                       const uint8_t** selected, size_t nvec, uint4* scratch) {
    const int slot = blockIdx.y, e = indices[slot];
    if (!remote[e])
        return;
    const uint4* src = (const uint4*)table[e];
    uint4* dst = scratch + (size_t)slot * nvec;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nvec; i += blockDim.x * gridDim.x)
        dst[i] = src[i];
    if (!blockIdx.x && !threadIdx.x)
        selected[slot] = (const uint8_t*)dst;
}

void fast_token_launches(Model& M, Work& W, OutMode out_mode, int slot = 0) {
    const Config& c = M.c;
    const int C = c.C, HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel;
    const size_t Cb = (size_t) C * 4;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f, v_scale = 32.0f;
    // the attention's key splits: fixed, so that the launches are the same at every position
    const int P_sl = std::min(128, std::max(1, (c.window + 63) / 64)), P_full = 128;
    if (g_tg_cap) CU(cudaMemcpyAsync(g_tg.seq_d, g_tg.seq_h, 4, cudaMemcpyHostToDevice, g_s));
    CU(cudaMemcpyAsync(W.tmp, W.emb_h, Cb, cudaMemcpyHostToDevice, g_s));
    k::rms(W.tmp, M.embd_norm, 1, C, c.eps, W.h, g_s);
    CU(cudaMemcpyAsync(W.pos, W.pos_h, 4, cudaMemcpyHostToDevice, g_s));
    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    int nb = 0, nb_pre = 0, n_bank = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = M.V[vis].l;
        Layer& Ly = bind_visit(M, vis, slot);
        // a looped core's passes (as forward()'s)
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (M.V[vis].pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * C, blk(i), Cb, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * C, W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, Cb, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
                // the pass's messages, every core layer's at once: the bank stays as it is until the pass ends, and a
                // layer's launch of its own was 7 us on one SM (a job a block: the same sums, 24 launches less a token)
                k::ResStates st{};
                for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * C;
                k::attn_res_jobs(st, n_bank, M.lp_query_all, 2, 2 * (c.core1 - c.core0), C, 1e-6f, W.lp_msg_all, g_s);
            }
        }
        if (M.V[vis].pass > 0) msg = W.lp_msg_all + (size_t) (l - c.core0) * 4 * C;   // (q, k | v, MoE)
        if (g_taps) {   // (the drafter's taps of the token: row 0)
            const int tap = draft_tap(c, l, vis);
            if (tap >= 0)
                CU(cudaMemcpyAsync(g_taps + (size_t) tap * g_taps_ld * C, W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
        }
        // the attention's inputs, normed, in F32: W.xq, W.xk, W.xv (sep: q, k and v each have their own)
        float* x3[3] = {W.xq, W.xk, W.xv};
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        bool sep = !Ly.sliding;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.h;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, 1, C, 1e-6f, W.lp_in, g_s);
                k::LoopGate gt[3];
                for (int j = 0; j < 3; ++j)
                    gt[j] = {W.lp_in + (size_t)(Ly.n_res_q == 3 ? j : 0) * C,
                             msg + (size_t)j * C,
                             Ly.lp_down[j],
                             Ly.lp_forget[j],
                             Ly.lp_gain[j],
                             x3[j],
                             {Ly.lp_bf[j][0], Ly.lp_bf[j][1], Ly.lp_bf[j][2]}};
                k::loop_gates(gt, 3, 1, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms_multi(k::RmsJobs{{x3[0], x3[1], x3[2]}, {nw[0], nw[1], nw[2]}, {x3[0], x3[1], x3[2]}}, 3, C, c.eps,
                             g_s);
                sep = true;
            } else if (l > 0) {
                k::RmsOuts outs{};
                uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
                for (int j = 0; j < Ly.n_res_q; ++j) outs.w[j] = nw[j], outs.y16[j] = y16[j], outs.y32[j] = x3[j];
                k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, 1, C, 1e-6f, c.eps, outs, g_s);
            } else {
                for (int j = 0; j < (sep ? 3 : 1); ++j) k::rms(W.h, nw[j], 1, C, c.eps, x3[j], g_s);
            }
        }
        // the projections, straight over the blocks
        float *q_p, *k_p, *v_p, *r_p, *gate_p, *kd_p = nullptr, *vd_p = nullptr;
        // (k's and v's short convs ride their products' launches - mv1c - and the sinks the clips' launch below)
        if (Ly.sliding) {
            const Mat& m = Ly.wqkvrg;   // q | k | v | r | gate
            q_p = W.qkv, k_p = q_p + HD, v_p = k_p + KD, r_p = v_p + KD, gate_p = r_p + HR;
            if (!sep) {
                mv1c(m, W.xq, W.qkv, k::MvConv{HD, KD, Ly.h_k, Ly.sc_k, nullptr, 0, nullptr, W.kconv},
                     k::MvConv{HD + KD, KD, Ly.h_v, Ly.sc_v, nullptr, 0, nullptr, W.vconv});
            } else if (m.q8) {   // (q, k and v each with its input: k's and v's rows take theirs, one launch)
                k::mv_q8p_conv(m.q8, m.q8d, m.N, m.K, W.xq, W.qkv,
                               k::MvConv{HD, KD, Ly.h_k, Ly.sc_k, nullptr, 0, nullptr, W.kconv},
                               k::MvConv{HD + KD, KD, Ly.h_v, Ly.sc_v, nullptr, 0, nullptr, W.vconv}, g_s,
                               k::MvAlt{W.xk, HD, KD}, k::MvAlt{W.xv, HD + KD, KD});
            } else {
                mv1(mat_rows(m, 0, HD), W.xq, W.qkv);
                mv1c(mat_rows(m, HD, KD), W.xk, k_p, k::MvConv{0, KD, Ly.h_k, Ly.sc_k, nullptr, 0, nullptr, W.kconv});
                mv1c(mat_rows(m, HD + KD, KD), W.xv, v_p,
                     k::MvConv{0, KD, Ly.h_v, Ly.sc_v, nullptr, 0, nullptr, W.vconv});
                mv1(mat_rows(m, HD + 2 * KD, m.N - HD - 2 * KD), W.xq, W.qkv + HD + 2 * KD);
            }
        } else {
            const Mat& m = Ly.wqrg;     // q | r | gate
            mv1(m, W.xq, W.qkv);
            q_p = W.qkv, r_p = q_p + HD, gate_p = r_p + HR;
            k_p = W.kk, v_p = W.vv, kd_p = W.dyn, vd_p = W.dyn + (size_t) c.KV * 4;
            k::mv_f16(Ly.sc_k_dyn16, c.KV * 4, C, W.xk, kd_p, g_s);
            k::mv_f16(Ly.sc_v_dyn16, c.KV * 4, C, W.xv, vd_p, g_s);
            mv1c(Ly.wk, W.xk, k_p, k::MvConv{0, KD, Ly.h_k, Ly.sc_k, kd_p, c.KV, nullptr, W.kconv});
            mv1c(Ly.wv, W.xv, v_p, k::MvConv{0, KD, Ly.h_v, Ly.sc_v, vd_p, c.KV, nullptr, W.vconv});
        }
        // the clips, the token's K and V into the cache at its position, the attention
        const int extent = Ly.sliding ? c.extent_swa : c.extent;
        const int window = Ly.sliding ? c.window : (1 << 30);
        const int P = Ly.sliding ? P_sl : P_full;
        // the attention on the tensor cores, from an FP16 copy of q (IK2_ATTN_MMA=0: the scalar kernels - a layer
        // without a window, its keys the whole context, is bound by their arithmetic)
        const bool mma = g_attn_mma == 1 || (g_attn_mma == 2 && !Ly.sliding);
        const int ring = Ly.sliding ? Ly.kv_cap : 0;
        const int ns = Ly.sliding ? std::min(g_mma_split, std::max(1, (c.window + 63) / 64)) : g_mma_split;
        uint16_t* q16 = mma ? W.x16 : nullptr;
        if (g_kv_fp8) {
            k::prep_qkv_r_fp8_at(q_p, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, Ly.r_clip, c.H, c.KV, c.D, c.d_rel,
                                 c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha, c.n_floor, Ly.kv_cap,
                                 k_scale, v_scale, q16, g_s, Ly.sink16, W.xq, C, W.sink, Ly.page_table);
            if (mma)
                k::attn_decode_mma_fp8(q16, r_p, W.sink, Ly.kc8, Ly.vc8, ring, c.H, c.KV, W.pos, 0, ns,
                                       qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg,
                                       W.o, gate_p, W.x16, g_s, Ly.page_table);
            else
                k::attn_decode_fp8_at(q_p, r_p, W.sink, Ly.kc8, Ly.vc8, Ly.sliding ? Ly.kv_cap : 0, c.H, c.KV, W.pos, P,
                                      qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg,
                                      W.o, g_s, Ly.page_table);
        } else {
            k::prep_qkv_r_f16_at(q_p, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, Ly.r_clip, c.H, c.KV, c.D, c.d_rel,
                                 c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha, c.n_floor, Ly.kv_cap, q16,
                                 g_s, Ly.sink16, W.xq, C, W.sink, Ly.page_table);
            if (mma)
                k::attn_decode_mma_f16(q16, r_p, W.sink, Ly.kc, Ly.vc, ring, c.H, c.KV, W.pos, 0, ns, qk_scale,
                                       Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p, W.x16, g_s,
                                       Ly.page_table);
            else
                k::attn_decode_f16_at(q_p, r_p, W.sink, Ly.kc, Ly.vc, Ly.sliding ? Ly.kv_cap : 0, c.H, c.KV, W.pos, P,
                                      qk_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s, Ly.page_table);
        }
        if (!mma) k::gate_mul_f16(W.o, gate_p, (size_t) HD, W.x16, true, g_s);   // (the tensor cores' merge has it)
        // the output projection with its short conv (and the stream added, but where a block starts: there the
        // stream joins the blocks and starts again)
        const bool first = l % c.block == 0;
        if (first) CU(cudaMemcpyAsync(blk(nb), W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
        mv1c(Ly.wo, W.o, W.tmp, k::MvConv{0, C, Ly.h_attn, Ly.sc_attn, nullptr, 0, first ? nullptr : W.h, W.r});
        if (first) ++nb;
        // the MoE: its input, the router and the picks' tables on the device, the experts
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, 1, C, 1e-6f, W.xq, g_s);
                const k::LoopGate gt{W.xq,
                                     msg + (size_t)3 * C,
                                     Ly.lp_down[3],
                                     Ly.lp_forget[3],
                                     Ly.lp_gain[3],
                                     W.xq,
                                     {Ly.lp_bf[3][0], Ly.lp_bf[3][1], Ly.lp_bf[3][2]}};
                k::loop_gates(&gt, 1, 1, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms(W.xq, Ly.ffn_norm, 1, C, c.eps, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, 1, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        k::mv_f16(Ly.router16, c.E, C, W.xq, W.rlog, g_s);
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + c.K);
        static const int limb = getenv("IK2_EXPERT_LIMB") ? atoi(getenv("IK2_EXPERT_LIMB")) : 0;
        const bool q8_gate = Ly.ty[0] == k::kQ8_0 && Ly.ty[1] == k::kQ8_0;
        const bool fast_gate =
            C % 64 == 0 && (((limb & 1) && Ly.ty[0] == k::kNVFP4 && Ly.ty[1] == k::kNVFP4) || ((limb & 4) && q8_gate));
        const bool fast_down =
            c.F % 64 == 0 && (((limb & 2) && Ly.ty[2] == k::kNVFP4) || ((limb & 8) && Ly.ty[2] == k::kQ8_0));
        static const int exp_mma = getenv("IK2_EXPERT_MMA") ? atoi(getenv("IK2_EXPERT_MMA")) : 1;
        const bool exp_tc = exp_mma && !fast_gate && !fast_down && k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, c.F);
        k::route_token(W.rlog, Ly.probs_b, c.E, c.K, c.route_scale, Ly.tab_blob, Ly.tab_sc[0], Ly.tab_sc[1],
                       Ly.tab_sc[2], rtop, rw, W.blob, W.tok, W.inv, W.sg, W.su, W.wt, g_s, W.xq, C,
                       fast_gate ? W.gu32 : nullptr, q8_gate, exp_tc ? (uint16_t*) W.gu32 : nullptr);
        if (g_tg_cap && g_tg.gmax > 0 && g_tg.hdev[l]) {   // (misses copied in by the GPU itself, for later visits)
            const ExpertCache& ECs = dev_cache(0);
            const int pi = ECs.layer_pool[l];
            const auto& Ps = ECs.pools[pi];
            const size_t jo = (size_t) vis * g_tg.gmax;
            tg_stage_plan_kernel<<<1, 1, 0, g_s>>>(rtop, W.blob, c.K, g_tg.tab_d + (size_t) l * c.E, g_tg.rcount_d + pi,
                                                   g_tg.rslot_d + (size_t) pi * g_tg.rmax, Ps.addr_d,
                                                   g_tg.hdev[l], Ly.slot_bytes, g_tg.gmax,
                                                   (TgStageJob*) g_tg.sjobs_d + jo, g_tg.sjobn_d + vis,
                                                   g_tg.sdone_d + jo, g_tg.plog_d + jo * 2, g_tg.plogn_d + vis);
            CU(cudaEventRecord(g_tg.ev_fork, g_s));
            CU(cudaStreamWaitEvent(g_tg.side, g_tg.ev_fork, 0));
            tg_stage_copy_kernel<<<dim3(8, g_tg.gmax), 256, 0, g_tg.side>>>((const TgStageJob*) g_tg.sjobs_d + jo,
                                                                            g_tg.sjobn_d + vis, g_tg.sdone_d + jo,
                                                                            Ly.slot_bytes / 16);
        }
        if (g_tg_cap && g_tg.zmax > 0 && g_tg.hdev[l])   // (misses the GPU runs from host memory, IK2_TG_ZC)
            tg_zerocopy_kernel<<<1, 1, 0, g_s>>>(rtop, W.blob, c.K, g_tg.hdev[l], Ly.slot_bytes, g_tg.zmax,
                                                 g_tg.gmax > 0 ? g_tg.sjobn_d + vis : nullptr);
        if (g_tg_cap)   // (the picks and the input out to the host, then its flag)
            tg_publish_kernel<<<1, 256, 0, g_s>>>(rtop, W.blob, W.xq, c.K, C, g_tg.ptop_d + (size_t) vis * c.K,
                                                  g_tg.pblob_d + (size_t) vis * c.K, g_tg.px_d + (size_t) vis * C,
                                                  g_tg.rflag_d + vis, g_tg.seq_d);

#ifdef IK2_HOST_AVX2
        if ((tier_active || host_plan.forced) && !host_plan.active.empty() && host_plan.active[l]) {
            auto& buf = host_plan.buffers;
            auto* layer = host_plan.packed[l].get();
            // Keep routing and the nonlinear activation on the GPU. Only the
            // exact-order products run on the CPU, with activations crossing PCIe.
            CU(cudaMemcpyAsync(buf.picks, rtop, c.K * sizeof(int), cudaMemcpyDeviceToHost, g_s));
            CU(cudaMemcpyAsync(buf.input, W.xq, C * sizeof(float), cudaMemcpyDeviceToHost, g_s));
            CU(cudaLaunchHostFunc(g_s, ik2::cpu::gate_up_rows, layer));
            CU(cudaMemcpyAsync(W.gu32, buf.gate_up, c.K * 2 * c.F * sizeof(float), cudaMemcpyHostToDevice, g_s));
            k::swiglu_cap_f32(W.gu32, c.K, c.F, W.sg, W.su, c.gate_cap, c.up_cap, W.h16, g_s);
            CU(cudaMemcpyAsync(buf.hidden, W.h16, c.K * c.F * sizeof(uint16_t), cudaMemcpyDeviceToHost, g_s));
            CU(cudaLaunchHostFunc(g_s, ik2::cpu::down_rows, layer));
            CU(cudaMemcpyAsync(W.y32, buf.output, c.K * C * sizeof(float), cudaMemcpyHostToDevice, g_s));
        } else
#endif
        {
            const size_t exbytes = Ly.eb[0] + Ly.eb[1] + Ly.eb[2];
            if (stage_cold && tier_active && exbytes % 16 == 0 && exbytes * c.K <= W.lg_cap * sizeof(float))
                stage_selected_experts<<<dim3(128, c.K), 256, 0, g_s>>>(Ly.tab_blob, Ly.tier_cold, rtop, W.blob,
                                                                        exbytes / 16, (uint4*)W.lg);
            if (exp_tc) {
                k::experts_gate_up_swiglu_mma(W.blob, c.K, Ly.eb[0], (const uint16_t*) W.gu32, C, c.F, W.sg, W.su,
                                              c.gate_cap, c.up_cap, W.h16, g_s);
                k::experts_down_mma(W.blob, c.K, Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32, g_s);
            } else {
            if (fast_gate)
                k::expert_limb_mv(true, W.blob, Ly.eb[0], C, c.F, c.K, W.xq, W.h16, W.y32, W.sg, W.su, c.gate_cap,
                                  c.up_cap, W.gu32, g_s, q8_gate, true);
            else
                k::experts_gate_up_swiglu(W.blob, W.tok, c.K, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq, C, c.F, W.sg, W.su,
                                          c.gate_cap, c.up_cap, W.h16, g_s);
            if (fast_down && C % 2 == 0)
                k::expert_limb_mv(false, W.blob, Ly.eb[0] + Ly.eb[1], C, c.F, c.K, W.xq, W.h16, W.y32, W.sg, W.su,
                                  c.gate_cap, c.up_cap, W.gu32, g_s, Ly.ty[2] == k::kQ8_0, false);
            else
                k::experts_down(W.blob, c.K, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32, g_s);
            }
        }
        if (g_tg_cap) {   // (the CPU's rows: waited for, then combined with the device's)
            tg_wait_kernel<<<1, 1, 0, g_s>>>(g_tg.cflag_d + vis, g_tg.seq_d);
            tg_combine_conv_kernel<<<(C + 255) / 256, 256, 0, g_s>>>(W.y32, g_tg.yh_d + (size_t) vis * c.K * C, W.blob,
                                                                     W.wt, c.K, C, Ly.h_mlp, Ly.sc_mlp, W.r, W.h);
        } else {
            k::moe_combine_conv(W.y32, W.inv, W.wt, c.K, C, Ly.h_mlp, Ly.sc_mlp, W.r, W.h, g_s);
        }
    }
    if (g_tg_cap && g_tg.gmax > 0) {   // (the side branch's copies joined back before the token ends)
        CU(cudaEventRecord(g_tg.ev_join, g_tg.side));
        CU(cudaStreamWaitEvent(g_s, g_tg.ev_join, 0));
    }
    if (out_mode == OutMode::kNone) return;
    {   // the head
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = W.h;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, 1, C, 1e-6f, c.eps, outs, g_s);
        if (g_taps)
            CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, Cb, cudaMemcpyDeviceToDevice, g_s));
        mv1(M.out_w, W.xq, W.logits);
        if (out_mode == OutMode::kArgmax) {
            k::argmax_sum(W.logits, nullptr, nullptr, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, 4, cudaMemcpyDeviceToHost, g_s));
        } else if (out_mode == OutMode::kCand) {   // (the softcap keeps the logits within +- logit_cap)
            k::softcap(W.logits, (size_t) c.n_rows, c.logit_cap, g_s);
            k::cand_topk(W.logits, c.n_vocab, -c.logit_cap, c.logit_cap, kCandK, kCandCap, W.cand_part, W.cand_d, g_s);
            CU(cudaMemcpyAsync(W.cand_h, W.cand_d, (size_t) (2 + 2 * kCandCap) * 4, cudaMemcpyDeviceToHost, g_s));
        } else {
            k::softcap(W.logits, (size_t) c.n_rows, c.logit_cap, g_s);
            CU(cudaMemcpyAsync(W.logits_h, W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
        }
    }
}

// one token through the resident path: its logits appended to logits_out (kLogits) or its argmax (kArgmax)
void fast_token(Model& M, int tok, int pos, OutMode out_mode, std::vector<float>& logits_out,
                std::vector<int>* argmax_out, int slot = 0) {
    const Config& c = M.c;
    Work& W = dev_work(0);
    const size_t rb = (size_t) c.C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
    k::decode_host(M.embd_type, M.embd + (size_t) tok * rb, c.C, W.emb_h);
    W.pos_h[0] = pos;
    if (!g_graph) {
        fast_token_launches(M, W, out_mode, slot);
    } else {
        if (g_fgraph_slot != slot) {
            CU(cudaStreamSynchronize(g_s));
            for (int t = 0; t < 2; ++t)
                for (int m = 0; m < 4; ++m) {
                    if (g_fgraph[t][m].exec) CU(cudaGraphExecDestroy(g_fgraph[t][m].exec));
                    if (g_fgraph[t][m].graph) CU(cudaGraphDestroy(g_fgraph[t][m].graph));
                    g_fgraph[t][m] = {};
                }
            g_fgraph_slot = slot;
        }
        FastGraph& G = g_fgraph
                               [(tier_active && (stage_cold || !host_plan.active.empty())) || host_plan.forced]
                               [(int) out_mode];
        if (!G.exec) {   // the first token of this kind: its launches recorded
            CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeGlobal));
            fast_token_launches(M, W, out_mode, slot);
            CU(cudaStreamEndCapture(g_s, &G.graph));
            CU(cudaGraphInstantiate(&G.exec, G.graph, 0));
        }
        CU(cudaGraphLaunch(G.exec, g_s));
    }
    CU(cudaStreamSynchronize(g_s));
    if (out_mode == OutMode::kArgmax) {
        argmax_out->assign(1, W.argmax_h[0]);
    } else if (out_mode == OutMode::kLogits) {
        logits_out.insert(logits_out.end(), W.logits_h, W.logits_h + c.n_vocab);
    } else if (out_mode == OutMode::kCand) {
        if (W.cand_h[0] <= kCandCap) {
            g_cand.n = W.cand_h[0], g_cand.idx = W.cand_h + 2, g_cand.val = (const float*) (W.cand_h + 2 + kCandCap);
        } else {   // (more than the buffer holds - logits flat past belief: the logits themselves, this once)
            CU(cudaMemcpy(W.logits_h, W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost));
            logits_out.insert(logits_out.end(), W.logits_h, W.logits_h + c.n_vocab);
            g_cand.n = -1;
        }
    }
}

// ---- the token graph's host side (see TgState)

// Whether the token graph can run this model here, and its buffers.  Once.
bool tg_init(Model& M) {
    if (g_tg.tried) return g_tg.ok;
    g_tg.tried = true;
    const Config& c = M.c;
    auto no = [](const char* why) {
        std::fprintf(stderr, "token graph: off (%s)\n", why);
        return false;
    };
    if (g_fast || !g_pool || !g_dense_q8 || g_dev.size() != 1 || g_tp || g_ep || g_parallel > 1)
        return no("not the cache path");
    if (c.K > ik2::cpu::Pool::kMaxJobs) return no("too many experts a token");
    for (int l = 0; l < c.n_layer; ++l) {
        const Layer& Ly = M.L[l];
        if (Ly.sliding ? Ly.wqkvrg.N <= 0
                       : (Ly.wqrg.N <= 0 || Ly.wk.N <= 0 || Ly.wv.N <= 0 || !Ly.sc_k_dyn16 || !Ly.sc_v_dyn16))
            return no("a layer's projections are not fused");
        if (!Ly.sink16 || !Ly.router16) return no("a layer without its sinks or router in FP16");
        const bool q8 = Ly.ty[0] == k::kQ8_0 && Ly.ty[1] == k::kQ8_0 && Ly.ty[2] == k::kQ8_0;
        const bool nv = Ly.ty[0] == k::kNVFP4 && Ly.ty[1] == k::kNVFP4 && Ly.ty[2] == k::kNVFP4;
        if (!(nv || (q8 && g_cpu_q8))) return no("experts the CPU lane does not compute");
        if (!Ly.host[0] || !Ly.host[1] || !Ly.host[2]) return no("experts not in host memory");
    }
    int dev_ok = 0;
    CU(cudaDeviceGetAttribute(&dev_ok, cudaDevAttrCanMapHostMemory, 0));
    if (!dev_ok) return no("the device does not map host memory");
    g_tg.nv = c.n_visit, g_tg.K = c.K, g_tg.C = c.C, g_tg.E = c.E, g_tg.nl = c.n_layer;
    auto mapped = [](size_t bytes, void** h, void** d) {
        CU(cudaHostAlloc(h, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(*h, 0, bytes);
        CU(cudaHostGetDevicePointer(d, *h, 0));
    };
    const size_t nv = c.n_visit, nt = (size_t) c.n_layer * c.E;
    mapped(nv * 4, (void**) &g_tg.rflag_h, (void**) &g_tg.rflag_d);
    mapped(nv * 4, (void**) &g_tg.cflag_h, (void**) &g_tg.cflag_d);
    mapped(nv * c.K * 4, (void**) &g_tg.ptop_h, (void**) &g_tg.ptop_d);
    mapped(nv * c.K * sizeof(void*), (void**) &g_tg.pblob_h, (void**) &g_tg.pblob_d);
    mapped(nv * c.C * 4, (void**) &g_tg.px_h, (void**) &g_tg.px_d);
    mapped(nv * c.K * c.C * 4, (void**) &g_tg.yh_h, (void**) &g_tg.yh_d);
    mapped(nt * sizeof(void*), (void**) &g_tg.tab_h, (void**) &g_tg.tab_d);
    CU(cudaHostAlloc(&g_tg.seq_h, 4, cudaHostAllocPortable));
    *g_tg.seq_h = 0;
    g_tg.seq_d = dalloc<unsigned>(1);
    CU(cudaMemset(g_tg.seq_d, 0, 4));
    ExpertCache& EC = dev_cache(0);
    // a token's attention: the scalar kernels (IK2_ATTN_MMA unset) - on this path, at a long context, the tensor
    // cores' were slower (64K, 5.5K tokens in: 33.4 against 36.6 tok/s on an RTX 5070 Laptop)
    if (!getenv("IK2_ATTN_MMA")) g_attn_mma = 0;
    // staging: the layers whose host experts the device can read (registered, laid out as slots)
    g_tg.gmax = getenv("IK2_TG_STAGE") ? std::clamp(atoi(getenv("IK2_TG_STAGE")), 0, 8) : 1;
    g_tg.zmax = getenv("IK2_TG_ZC") ? std::clamp(atoi(getenv("IK2_TG_ZC")), 0, c.K) : 0;
    g_tg.hdev.assign(c.n_layer, nullptr);
    int staged_layers = 0;
    if (g_tg.gmax > 0 || g_tg.zmax > 0)
        for (int l = 0; l < c.n_layer; ++l) {
            const Layer& Ly = M.L[l];
            const auto& P = EC.pools[EC.layer_pool[l]];
            if (!Ly.host_contig || Ly.slot_bytes % 16 || P.slot_bytes < Ly.slot_bytes) continue;
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) Ly.host[0], 0) != cudaSuccess) {
                cudaGetLastError();
                continue;
            }
            g_tg.hdev[l] = (const uint8_t*) d, ++staged_layers;
        }
    if (!staged_layers) g_tg.gmax = 0, g_tg.zmax = 0;
    // the reserve: IK2_TG_RESERVE slots in all (default 64), shared by the pools as their layers
    const int total = getenv("IK2_TG_RESERVE") ? std::max(0, atoi(getenv("IK2_TG_RESERVE"))) : 64;
    int layers = 0;
    for (const auto& P : EC.pools) layers += P.n_layers;
    const size_t np = EC.pools.size();
    g_tg.rcap.assign(np, 0);
    for (size_t p = 0; p < np; ++p) {
        g_tg.rcap[p] = g_tg.gmax ? std::min(EC.pools[p].n_slots / 8,
                                            std::max(4, total * EC.pools[p].n_layers / std::max(1, layers)))
                                 : 0;
        g_tg.rmax = std::max(g_tg.rmax, g_tg.rcap[p]);
    }
    mapped(np * 4, (void**) &g_tg.rcount_h, (void**) &g_tg.rcount_d);
    mapped(np * std::max(1, g_tg.rmax) * 4, (void**) &g_tg.rslot_h, (void**) &g_tg.rslot_d);
    mapped(nv * 2 * std::max(1, g_tg.gmax) * 4, (void**) &g_tg.plog_h, (void**) &g_tg.plog_d);
    mapped(nv * 4, (void**) &g_tg.plogn_h, (void**) &g_tg.plogn_d);
    CU(cudaMalloc(&g_tg.sjobs_d, nv * std::max(1, g_tg.gmax) * 4 * sizeof(void*)));
    g_tg.sjobn_d = dalloc<int>(nv);
    g_tg.sdone_d = dalloc<int>(nv * std::max(1, g_tg.gmax));
    CU(cudaStreamCreateWithFlags(&g_tg.side, cudaStreamNonBlocking));
    CU(cudaEventCreateWithFlags(&g_tg.ev_fork, cudaEventDisableTiming));
    CU(cudaEventCreateWithFlags(&g_tg.ev_join, cudaEventDisableTiming));
    for (int l = 0; l < c.n_layer; ++l) {
        Layer& Ly = M.L[l];
        Ly.tab_blob = g_tg.tab_d + (size_t) l * c.E;
        for (int r = 0; r < 3; ++r)
            if (!Ly.scale[r].empty() && !Ly.tab_sc[r]) Ly.tab_sc[r] = dev_f32(Ly.scale[r]);
    }
    std::fprintf(stderr, "token graph: on (a token's %d visits one CUDA graph; the GPU stages %d missed expert%s a "
                         "visit in, %d layers)\n", c.n_visit, g_tg.gmax, g_tg.gmax == 1 ? "" : "s", staged_layers);
    return g_tg.ok = true;
}

inline const uint8_t* tg_slot_ptr(const ExpertCache& EC, int l, int s) {
    const auto& P = EC.pools[EC.layer_pool[l]];
    return P.addr[s];
}

// Before another path uses the cache: the reserve given back to it.
void tg_release() {
    if (!g_tg.ok) return;
    ExpertCache& EC = dev_cache(0);
    for (size_t p = 0; p < EC.pools.size(); ++p) {
        auto& P = EC.pools[p];
        for (int i = 0; i < g_tg.rcount_h[p]; ++i) {
            const int s = g_tg.rslot_h[(size_t) p * g_tg.rmax + i];
            P.next[s] = P.free_head, P.prev[s] = -1;
            P.free_head = s;
        }
        g_tg.rcount_h[p] = 0;
    }
}

// The table from the cache as it is (after a path that changed it: a prompt, another token path).
void tg_rebuild() {
    ExpertCache& EC = dev_cache(0);
    CU(cudaStreamSynchronize(g_cs));
    if (g_ls) CU(cudaStreamSynchronize(g_ls));
    g_seq_done = g_seq_next - 1;
    for (int l = 0; l < g_tg.nl; ++l)
        for (int e = 0; e < g_tg.E; ++e) {
            const int s = EC.loc[(size_t) l * g_tg.E + e];
            g_tg.tab_h[(size_t) l * g_tg.E + e] = s >= 0 ? tg_slot_ptr(EC, l, s) : nullptr;
        }
}

// Between tokens (the GPU idle): the reserve filled again - its slots taken from the cache as a miss's would be
// (the least used of late, none of this token's) and their experts out of the table.
void tg_boundary() {
    ExpertCache& EC = dev_cache(0);
    for (size_t p = 0; p < EC.pools.size(); ++p) {
        auto& P = EC.pools[p];
        int n = g_tg.rcount_h[p];
        while (n < g_tg.rcap[p]) {
            const int s = ExpertCache::alloc_slot(P, EC.tick);
            if (P.owner[s] >= 0) {
                const int old = P.owner[s];
                EC.loc[old] = -1;
                g_tg.tab_h[old] = nullptr;
                P.owner[s] = -1;
            }
            g_tg.rslot_h[(size_t) p * g_tg.rmax + n++] = s;
        }
        g_tg.rcount_h[p] = n;
    }
}

// ---- IK2_KV_LEND=1: the full layers' KV rows a conversation has not reached yet, lent to the expert cache
// A full layer's K and V hold ctx rows each, written in order from the start; while a chat is short most of them
// are unused.  kvx_setup carves their tails into extra cache slots (from the end back).  A slot is the cache's only
// while the rows it covers start at least kKvxOff rows past what the next write of KV rows reaches: kvx_guard,
// before each one (a forward, a parked conversation brought back), takes back from the cache the slots the context
// is about to reach (the GPU idle first) and gives it again those a shorter conversation leaves free (kKvxOn rows
// past it).  Off by default.
bool g_kvx = false;
constexpr int kKvxOff = 1024, kKvxOn = 4096;
uint64_t g_kvx_off = 0, g_kvx_on = 0;
bool g_kvx_log = false;

// The pools' slot tables on the device (every pool, C or not: the token graph's staging reads them), and with
// IK2_KV_LEND the KV slots.
void kvx_setup(Model& M, ExpertCache& EC, bool lend) {
    const size_t KD = (size_t) M.c.KV * M.c.D, row_b = KD * (g_kv_fp8 ? 1 : 2);
    if (lend) {
        std::vector<std::pair<uint8_t*, size_t>> bufs;   // (a full layer visit's K or V, its rows' bytes)
        for (const auto& Vi : M.V) {
            if (M.L[Vi.l].sliding) continue;
            uint8_t* k = g_kv_fp8 ? Vi.kc8 : (uint8_t*) Vi.kc;
            uint8_t* v = g_kv_fp8 ? Vi.vc8 : (uint8_t*) Vi.vc;
            if (k) bufs.push_back({k, (size_t) Vi.kv_cap * row_b});
            if (v) bufs.push_back({v, (size_t) Vi.kv_cap * row_b});
        }
        std::vector<int> added(EC.pools.size(), 0);
        for (const auto& b : bufs) {
            size_t end = b.second;
            for (;;) {
                // the pool with the fewest slots a layer, among those whose slot still fits
                int best = -1;
                double least = 1e30;
                for (size_t p = 0; p < EC.pools.size(); ++p) {
                    const auto& P = EC.pools[p];
                    if (P.slot_bytes > end) continue;
                    const double spl = (double) P.n_slots / std::max(1, P.n_layers);
                    if (spl < least) least = spl, best = (int) p;
                }
                if (best < 0) break;
                const size_t off = (end - EC.pools[best].slot_bytes) & ~(size_t) 255;
                const int row = (int) (off / row_b);
                if (row < kKvxOn) break;   // (rows every conversation reaches)
                EC.add_kv_slot(best, b.first + off, row);
                ++added[best];
                end = off;
            }
        }
        for (size_t p = 0; p < EC.pools.size(); ++p) {
            std::printf("  pool %zu: %d slots more in the full layers' unused KV rows (IK2_KV_LEND)\n", p, added[p]);
        }
        g_kvx = true;
    }
    for (auto& P : EC.pools) {
        P.addr_d = dalloc<uint8_t*>((size_t) P.n_slots);
        CU(cudaMemcpy(P.addr_d, P.addr.data(), (size_t) P.n_slots * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    }
    std::fflush(stdout);
}

// Before KV rows up to `rows` (exclusive) are written: see above.
void kv_grow_to(int rows);

void kvx_guard(int rows) {
    kv_grow_to(rows);   // (IK2_KV_GROW: memory under the rows about to be written)
    if (!g_kvx) return;
    ExpertCache& EC = dev_cache(0);
    bool idle = false;
    auto wait_idle = [&]() {
        if (idle) return;
        CU(cudaDeviceSynchronize());
        g_seq_done = g_seq_next - 1;
        idle = true;
    };
    int n_off = 0, n_on = 0;
    for (size_t p = 0; p < EC.pools.size(); ++p) {
        auto& P = EC.pools[p];
        for (int s = P.n_base; s < P.n_slots; ++s) {
            if (P.xon[s] && P.xrow[s] < rows + kKvxOff) {
                wait_idle();
                if (g_tg.ok) {   // (out of the token graph's reserve, if there)
                    int& n = g_tg.rcount_h[p];
                    int* rs = g_tg.rslot_h + (size_t) p * g_tg.rmax;
                    for (int i = 0; i < n; ++i)
                        if (rs[i] == s) {
                            rs[i] = rs[--n];
                            break;
                        }
                }
                if (P.owner[s] >= 0) {
                    const int idx = P.owner[s];
                    EC.loc[idx] = -1;
                    if (g_tg.ok) g_tg.tab_h[idx] = nullptr;
                    P.owner[s] = -1;
                }
                if (P.qid[s]) ExpertCache::unlink(P, s);
                else ExpertCache::free_remove(P, s);
                P.used[s] = 0, P.sseq[s] = 0, P.freq[s] = 0;
                P.xon[s] = 0;
                ++n_off;
            } else if (!P.xon[s] && P.xrow[s] >= rows + kKvxOn) {
                wait_idle();
                P.xon[s] = 1;
                P.owner[s] = -1;
                P.qid[s] = 0;
                P.used[s] = 0, P.sseq[s] = 0, P.freq[s] = 0;
                P.next[s] = P.free_head, P.prev[s] = -1, P.free_head = s;
                ++n_on;
            }
        }
    }
    if (n_off || n_on) {
        Work& W = dev_work(0);
        for (int i = 0; i < Work::kPfRing; ++i) W.pf_layers[i] = -1;   // (no prefetch of before counts now)
        g_kvx_off += n_off, g_kvx_on += n_on;
        if (g_kvx_log) {
            int on = 0, all = 0;
            for (const auto& P : EC.pools)
                for (int s = P.n_base; s < P.n_slots; ++s) on += P.xon[s], ++all;
            std::fprintf(stderr, "kv lend: rows %d: %d slots back to the KV, %d to the cache (%d of %d in the cache)\n",
                         rows, n_off, n_on, on, all);
        }
    }
}

// ---- IK2_VRAM_FOLLOW: the expert cache follows what the GPU has free (on by default where it can)
// The cache is sized once, from the VRAM free at load less IK2_ROOM_MIB.  What else the GPU shows or runs changes
// afterwards - a monitor on it, whose desktop grows with the windows on it; another program - and once more is asked
// of the GPU's memory than it has, Windows places or moves some of the engine's device buffers in host memory, with no
// error, and the GPU then works them over PCIe: on an RTX 5070 Laptop 8 GB with a 4K monitor on its HDMI port, one
// start in four at IK2_ROOM_MIB=256 had 64 MiB of its buffers in host memory and decoded at 12-25 tok/s instead of
// 35-38 (PCIe GPU->host at 4-5 GB/s instead of 1.3); with another program holding 500 MiB more, Windows took the whole
// engine out of VRAM between requests: 10 tok/s.  384 MiB free at load was always fast.  (Windows' budget for the
// process, DXGI's, says nothing here: the engine is ~700 MiB past it when fast and when slow alike.)
// Two signs, before each request and every 32 tokens: NVML's count of what the GPU has free (nvidia-smi's), which sits
// near 200 MiB while more is asked than there is; and this process's memory in host memory (the GPU Process Memory
// counter's Non Local Usage) past what it was before the cache was made - device buffers Windows put there, the
// cache's own among them when it overflowed the GPU at load.  Under
// IK2_FOLLOW_FREE_MIB - kFollowSlack free (400 - 100 by default) the cache gives back the chunks that bring the GPU to
// IK2_FOLLOW_FREE_MIB free; with buffers put in host memory, to that and the buffers' size and kFollowRoom more, then
// waits: Windows brings them back when it next moves them (within a minute or so on that laptop).  With kFollowGrow
// more than IK2_FOLLOW_FREE_MIB free and none of its buffers in host memory, before a request and not within
// kFollowWait s of giving some back, it takes chunks again, at most up to its size at load.  A slot given back keeps its address (CUDA's virtual memory management: the range stays
// reserved, its memory goes), so nothing that points at slots changes; the experts in it are dropped, as an eviction
// would.  IK2_VRAM_FOLLOW=0: the cache keeps its size.
bool g_follow = false;
// (400 MiB kept free under Windows, where the desktop and other programs take VRAM and WDDM moves buffers out when it
//  runs short; 256 elsewhere, where no driver moves a buffer to host memory: at 400 an NVIDIA L4 with 5.45 GiB free
//  had 379 cache slots instead of 413)
#ifdef _WIN32
int64_t g_follow_free = (int64_t) 400 << 20;
#else
int64_t g_follow_free = (int64_t) 256 << 20;
#endif
constexpr int64_t kFollowSlack = (int64_t) 100 << 20, kFollowGrow = (int64_t) 384 << 20;
constexpr int64_t kFollowMoved = (int64_t) 32 << 20, kFollowRoom = (int64_t) 256 << 20;
constexpr double kFollowWait = 60.0;
double g_follow_shrunk_at = -1e30;
int64_t g_follow_host_ref = -1;   // this process's non-local memory before the cache was made (-1: not known)
uint64_t g_follow_given = 0, g_follow_taken = 0;
int g_follow_shrinks = 0, g_follow_grows = 0;

// The cache given back (shrink) or taken again (grow) in whole chunks until `want` bytes are covered or no pool can move
// more: the plan one chunk at a time to the pool with the most left to give (above a layer's experts and 16, as at
// load) or to take (up to its load size), then the GPU idle and the chunks moved.  The bytes moved (`ms`: how long);
// -1 when nothing was planned (every pool at its least or at its load size, or a prompt's scratch lent).
int64_t follow_resize(bool shrink, int64_t want, double& ms) {
    ms = 0;
    ExpertCache& EC = dev_cache(0);
    std::vector<int> plan(EC.pools.size(), 0);
    int64_t planned = 0;
    for (size_t p = 0; p < EC.pools.size(); ++p)
        if (EC.can_follow((int) p) && EC.pools[p].n_active != EC.pools[p].n_live) return -1;   // (a prompt's scratch lent)
    auto left = [&](size_t p) -> int64_t {   // chunks pool p can still give (shrink) or take (grow)
        const auto& P = EC.pools[p];
        if (!EC.can_follow((int) p)) return 0;
        const int64_t mapped = (int64_t) P.handles.size() - (shrink ? plan[p] : -plan[p]);
        if (!shrink) return (int64_t) (P.range_bytes / P.chunk_bytes) - mapped;
        // (a pool under a layer's experts - a 4 GB card - down to kSmallFloor, so the context's rows can grow there too)
        const int floor_s = P.n_base >= EC.E ? std::min(P.n_base, EC.E + 16) : std::min(P.n_base, ExpertCache::kSmallFloor);
        const int64_t keep = ((int64_t) floor_s * (int64_t) P.slot_bytes + (int64_t) P.chunk_bytes - 1) / (int64_t) P.chunk_bytes;
        return std::max<int64_t>(0, mapped - keep);
    };
    while (planned < want) {
        int best = -1;
        int64_t most = 0;
        for (size_t p = 0; p < EC.pools.size(); ++p)
            if (left(p) > most) most = left(p), best = (int) p;
        if (best < 0) break;
        ++plan[best];
        planned += (int64_t) EC.pools[best].chunk_bytes;
    }
    if (!planned) return -1;
    // the GPU idle, the token graph's reserve back in the cache (its table is rebuilt from the cache next token)
    CU(cudaDeviceSynchronize());
    g_seq_done = g_seq_next - 1;
    tg_release();
    g_tg.dirty = true;
    Work& W = dev_work(0);
    for (int i = 0; i < Work::kPfRing; ++i) W.pf_layers[i] = -1;   // (no prefetch of before counts now)
    size_t moved = 0;
    const double t0 = now();
    for (size_t p = 0; p < EC.pools.size(); ++p) {
        if (!plan[p]) continue;
        auto& P = EC.pools[p];
        const size_t chunks = shrink ? P.handles.size() - (size_t) plan[p] : P.handles.size() + (size_t) plan[p];
        const int slots = ExpertCache::slots_in_chunks(P, chunks);
        moved += shrink ? EC.shrink((int) p, slots) : EC.grow((int) p, slots);
    }
    ms = (now() - t0) * 1e3;
    return (int64_t) moved;
}

// What the cache could give back now (follow_resize's floor: a layer's experts and 16 a pool).
int64_t follow_spare() {
    if (!g_follow || g_fast) return 0;
    const ExpertCache& EC = dev_cache(0);
    int64_t b = 0;
    for (size_t p = 0; p < EC.pools.size(); ++p) {
        const auto& P = EC.pools[p];
        if (!EC.can_follow((int) p)) continue;
        // (a pool under a layer's experts - a 4 GB card - down to kSmallFloor, so the context's rows can grow there too)
        const int floor_s = P.n_base >= EC.E ? std::min(P.n_base, EC.E + 16) : std::min(P.n_base, ExpertCache::kSmallFloor);
        const int64_t keep = ((int64_t) floor_s * (int64_t) P.slot_bytes + (int64_t) P.chunk_bytes - 1) / (int64_t) P.chunk_bytes;
        b += std::max<int64_t>(0, (int64_t) P.handles.size() - keep) * (int64_t) P.chunk_bytes;
    }
    return b;
}

// ---- IK2_KV_GROW: the full layers' KV rows backed by memory only as far as the conversation reaches
// A full layer's K and V hold --max-context rows each, allocated at load: with 128K on an 8 GB card that is about
// 2.3 GB the expert cache does not get, and a prompt reads at half the speed it does with 64K (its passes run in the
// cache's contiguous slots: 5.6K tokens in ~20 s, not ~10), though a chat rarely reaches those rows.  With
// IK2_KV_GROW each full visit's K and V is a reserved range of addresses (CUDA's virtual memory management, as the
// cache's pools) with memory under its first kKvGrowFirst rows; before rows past what is backed are written (kvx_guard,
// before every forward and a parked conversation's return; at a request's start for its whole prompt, before a prompt's
// pass borrows the cache's slots) the next rows get memory, kKvGrowStep at least and kKvGrowAhead past the write, the
// expert cache giving back what the GPU lacks for them beside IK2_FOLLOW_FREE_MIB.  The rows' addresses never change,
// so the kernels see the same buffers.  Rows once backed stay backed until the engine ends.  It replaces IK2_KV_LEND's
// lending of the unused rows (they have no memory now); on by default where the cache follows the GPU's memory.
struct KvGrowRange {
    CUdeviceptr base = 0;
    size_t bytes = 0, chunk = 0;
    std::vector<CUmemGenericAllocationHandle> h;   // chunk i has memory while i < h.size()
};
bool g_kv_grow = false;
std::vector<KvGrowRange> g_kvg;
size_t g_kvg_row_b = 0;          // a row's bytes in a range (K or V of one full visit)
int g_kvg_rows = 0, g_kvg_cap = 0;   // the rows every range has memory under; the rows a range holds
constexpr int kKvGrowFirst = 8192, kKvGrowAhead = 1024, kKvGrowStep = 4096;
int g_kvg_grows = 0;

// A full visit's K or V of `rows` rows: the range reserved, no memory yet (nullptr: not possible).
uint8_t* kv_grow_alloc(size_t rows, size_t row_b) {
    KvGrowRange r;
    r.chunk = g_vmm.gran;
    r.bytes = (rows * row_b + r.chunk - 1) / r.chunk * r.chunk;
    if (g_vmm.reserve(&r.base, r.bytes, r.chunk, 0, 0) != CUDA_SUCCESS) return nullptr;
    g_kvg.push_back(std::move(r));
    g_kvg_row_b = row_b, g_kvg_cap = (int) rows;
    return (uint8_t*) (uintptr_t) g_kvg.back().base;
}

// Memory under the first `rows` rows of every range (false: the driver gave no more).
bool kv_grow_map(int rows) {
    rows = std::min(rows, g_kvg_cap);
    for (auto& r : g_kvg) {
        const size_t want = std::min(r.bytes / r.chunk, ((size_t) rows * g_kvg_row_b + r.chunk - 1) / r.chunk);
        while (r.h.size() < want) {
            CUmemGenericAllocationHandle h{};
            if (!g_vmm.map_chunk(r.base + r.h.size() * r.chunk, r.chunk, h)) return false;
            r.h.push_back(h);
        }
    }
    size_t least = SIZE_MAX;
    for (const auto& r : g_kvg) least = std::min(least, r.h.size() * r.chunk / g_kvg_row_b);
    g_kvg_rows = (int) std::min<size_t>(least, (size_t) g_kvg_cap);
    return true;
}

// Before rows up to `rows` (exclusive) are written: memory under them and kKvGrowAhead more (see above).
void kv_grow_to(int rows) {
    if (!g_kv_grow || g_kvg_rows >= g_kvg_cap || rows + kKvGrowAhead <= g_kvg_rows) return;
    const int target = std::min(g_kvg_cap, std::max(rows + kKvGrowAhead, g_kvg_rows + kKvGrowStep));
    int64_t need = 0;
    for (const auto& r : g_kvg)
        need += (int64_t) (std::min(r.bytes / r.chunk, ((size_t) target * g_kvg_row_b + r.chunk - 1) / r.chunk) -
                           r.h.size()) * (int64_t) r.chunk;
    const int before = g_kvg_rows;
    int64_t given = 0;
    double ms = 0;
    uint64_t t = 0, u = 0;
    if (need > 0 && g_follow && !g_fast && g_nvml.memory(t, u)) {
        const int64_t lack = need + g_follow_free - ((int64_t) t - (int64_t) u);
        if (lack > 0) {
            given = follow_resize(true, lack, ms);
            if (given > 0) g_follow_given += (uint64_t) given, ++g_follow_shrinks, g_follow_shrunk_at = now();
        }
    }
    if (!kv_grow_map(target))
        die("IK2_KV_GROW: no VRAM for the context's rows " + std::to_string(before) + " - " + std::to_string(target) +
            " (IK2_KV_GROW=0: every row at load, as before)");
    ++g_kvg_grows;
    char m[256];
    std::snprintf(m, sizeof m, "the context's rows backed up to %d of %d (%lld MiB more%s)", g_kvg_rows, g_kvg_cap,
                  (long long) (need >> 20),
                  given > 0 ? (", the expert cache gave back " + std::to_string(given >> 20) + " MiB").c_str() : "");
    note(m);
}

// A request that reaches only `rows` rows (its prompt, a short chat after a long one): the rows past it lose their memory
// again, kKvGrowFirst and kKvGrowAhead kept, and the expert cache takes what they held.  Before, rows once backed stayed
// backed until the engine ended: after one 128K conversation every later chat had the cache of a full context, a smaller
// one (slower answers) and no room to lend for a prompt's big chunks (a 120K prompt read in 512-token passes again).
// Only past kKvGrowShrinkMin rows of difference (a chat that grows and shrinks a little moves nothing).  The rows past
// it hold nothing this request reads: a parked conversation coming back writes its rows again (kvx_guard first).
constexpr int kKvGrowShrinkMin = 16384;
void kv_shrink_to(int rows) {
    if (!g_kv_grow || g_kvg.empty()) return;
    const int target = std::min(g_kvg_cap, std::max(kKvGrowFirst, rows + kKvGrowAhead));
    if (g_kvg_rows - target < kKvGrowShrinkMin) return;
    CU(cudaDeviceSynchronize());
    int64_t freed = 0;
    for (auto& r : g_kvg) {
        const size_t want = std::min(r.bytes / r.chunk, ((size_t) target * g_kvg_row_b + r.chunk - 1) / r.chunk);
        while (r.h.size() > want) {
            const size_t i = r.h.size() - 1;
            g_vmm.unmap_chunk(r.base + i * r.chunk, r.chunk, r.h[i]);
            r.h.pop_back();
            freed += (int64_t) r.chunk;
        }
    }
    const int before = g_kvg_rows;
    size_t least = SIZE_MAX;
    for (const auto& r : g_kvg) least = std::min(least, r.h.size() * r.chunk / g_kvg_row_b);
    g_kvg_rows = (int) std::min<size_t>(least, (size_t) g_kvg_cap);
    // what the rows held, to the expert cache at once (the same memory: the GPU's free memory stays as it was)
    double ms = 0;
    int64_t taken = 0;
    if (freed > 0 && g_follow && !g_fast) {
        taken = follow_resize(false, freed, ms);
        if (taken > 0) g_follow_taken += (uint64_t) taken, ++g_follow_grows;
    }
    char m[256];
    std::snprintf(m, sizeof m, "the context's rows past %d given back (%d before, %lld MiB; the expert cache took %lld MiB)",
                  g_kvg_rows, before, (long long) (freed >> 20), (long long) (std::max<int64_t>(0, taken) >> 20));
    note(m);
}

// ---- the on-demand image encoder (serve/server.py's Vision with lend / reclaim; the GLM engine's VLEND / VRECLAIM)
// maya-vision runs on the GPU only while it reads a request's pictures.  Before it starts (VLEND) the expert cache gives
// the driver what the encoder needs beyond what the GPU has free - MAYA_GLM_VISION_LEND_MB, what the server measured,
// and kVisMargin beside it - and does not grow while it runs; once it has ended (VRECLAIM) the cache takes those chunks
// again.  The experts in the chunks given are dropped, as the follower's own shrink drops them: the next tokens read
// them again.  Only with the follower (IK2_VRAM_FOLLOW: chunks that can be given back): without it INFO says
// vision_lend=0 and the server keeps the encoder on the CPU.  On an 8 GB laptop the encoder on the CPU took ~80 s a
// screenshot; Lumo's agent reads one after each browser step.
int64_t g_vis_need = 0;     // MAYA_GLM_VISION_LEND_MB: the encoder's bytes (0: no on-demand encoder)
bool g_vis_lent = false;    // between VLEND and VRECLAIM: the cache does not grow
int64_t g_vis_given = 0;    // what VLEND gave back and VRECLAIM has not taken again yet
constexpr int64_t kVisMargin = (int64_t) 128 << 20;   // VRAM left free beside the encoder

// INFO's vision_lend: the encoder's need when the GPU's free memory and what the cache can give hold it, else 0.
int64_t vision_lend_bytes() {
    uint64_t total = 0, used = 0;
    if (!g_follow || g_fast || g_vis_need <= 0 || !g_nvml.memory(total, used)) return 0;
    const int64_t free_b = (int64_t) total - (int64_t) used;
    return free_b + follow_spare() >= g_vis_need + kVisMargin ? g_vis_need : 0;
}

// VLEND -> "VLENT <bytes the cache gave back>" or "ERR ..."; VRECLAIM -> "VRECLAIMED" or "ERR ..." (the encoder's
// memory not free yet: the server asks again).
std::string vision_lend_cmd(bool lend) {
    uint64_t total = 0, used = 0;
    if (lend) {
        if (!g_follow || g_fast || g_vis_need <= 0) return "ERR this engine does not lend the image encoder its GPU memory";
        if (!g_nvml.memory(total, used)) return "ERR the GPU's free memory is not known";
        const int64_t free_b = (int64_t) total - (int64_t) used;
        const int64_t short_b = g_vis_need + kVisMargin - free_b;
        double ms = 0;
        const int64_t given = short_b > 0 ? std::max<int64_t>(0, follow_resize(true, short_b, ms)) : 0;
        g_vis_given += given;
        g_follow_shrunk_at = -1e30;   // (lent, not taken by another program: the follower's wait does not apply)
        if (given < short_b) {        // (the cache at its least: the encoder would not fit - it stays off the GPU)
            char m[200];
            std::snprintf(m, sizeof m, "ERR the GPU could give the image encoder only %.2f of the %.2f GB it needs",
                          (double) (free_b - kVisMargin + given) / 1073741824.0, (double) g_vis_need / 1073741824.0);
            return m;
        }
        g_vis_lent = true;
        std::fprintf(stderr, "maya-ik2: the image encoder gets %.2f GB of VRAM: %.2f GB free, %.2f GB from the expert "
                             "cache (%.0f ms; taken again when it ends)\n",
                     (double) g_vis_need / 1073741824.0, (double) std::max<int64_t>(0, free_b - kVisMargin) / 1073741824.0,
                     (double) given / 1073741824.0, ms);
        return "VLENT " + std::to_string(given);
    }
    g_vis_lent = false;
    if (g_vis_given <= 0) return "VRECLAIMED";
    if (!g_nvml.memory(total, used)) return "ERR the GPU's free memory is not known";
    const int64_t room = (int64_t) total - (int64_t) used - g_follow_free;
    double ms = 0;
    const int64_t taken = room > 0 ? follow_resize(false, std::min(room, g_vis_given), ms) : 0;
    if (taken < 0) g_vis_given = 0;   // (every pool at its load size again: nothing is owed)
    else g_vis_given = std::max<int64_t>(0, g_vis_given - taken);
    if (taken > 0)
        std::fprintf(stderr, "maya-ik2: the expert cache took back %lld MiB from the image encoder (%.0f ms)\n",
                     (long long) (taken >> 20), ms);
    if (g_vis_given > kFollowSlack) return "ERR the image encoder's memory is not free yet";
    g_vis_given = 0;   // (the rest: the follower takes it before a request, as any free memory)
    return "VRECLAIMED";
}

void vram_follow(bool may_grow) {
    if (!g_follow || g_fast) return;   // (every expert resident: nothing streams, the cache cannot shrink)
    uint64_t total = 0, used = 0, n = 0;
    if (!g_nvml.memory(total, used)) return;
    const int64_t free_b = (int64_t) total - (int64_t) used;
    // (buffers put in host memory: what grew there; a whole process taken out of VRAM lowers it, and is not this)
    int64_t moved_out = 0;
    if (g_follow_host_ref >= 0 && g_host_placed.bytes(n)) {
        moved_out = std::max<int64_t>(0, (int64_t) n - g_follow_host_ref);
        if (moved_out < kFollowMoved) moved_out = 0;
        // still there kFollowWait s after the cache made room for it: host memory the engine itself took since (a
        // longer prompt's pinned buffers), not Windows' doing - the new reference
        else if (g_follow_shrunk_at > 0 && now() - g_follow_shrunk_at > kFollowWait && free_b > g_follow_free)
            g_follow_host_ref = (int64_t) n, moved_out = 0;
    }
    // (buffers in host memory: room for them and kFollowRoom more beside IK2_FOLLOW_FREE_MIB, then Windows' move)
    const int64_t room_for = moved_out ? g_follow_free + moved_out + kFollowRoom : g_follow_free;
    const bool shrink = free_b < g_follow_free - kFollowSlack || (moved_out && free_b < room_for - kFollowSlack);
    const bool grow = !shrink && !moved_out && may_grow && !g_vis_lent && free_b > g_follow_free + kFollowGrow &&
                      now() - g_follow_shrunk_at > kFollowWait;
    if (!shrink && !grow) return;
    double ms = 0;
    const int64_t r = follow_resize(shrink, shrink ? room_for - free_b : free_b - g_follow_free, ms);
    if (r < 0) return;   // (every pool at its least, or at its load size: nothing to do, and no wait for the GPU)
    const size_t moved = (size_t) r;
    if (shrink) {
        g_follow_given += moved, ++g_follow_shrinks;
        g_follow_shrunk_at = now();
    } else {
        g_follow_taken += moved, ++g_follow_grows;
    }
    ExpertCache& EC = dev_cache(0);
    if (!moved) return;
    uint64_t t2 = 0, u2 = 0;
    g_nvml.memory(t2, u2);
    int slots = 0;
    for (const auto& P : EC.pools) slots += P.n_live + (P.n_slots - P.n_base);
    char m[320];
    std::snprintf(m, sizeof m, "VRAM %lld MiB free of %llu%s: the expert cache %s %zu MiB (%d slots now, %.0f ms), %lld MiB free",
                  (long long) (free_b >> 20), (unsigned long long) (total >> 20),
                  moved_out ? (", " + std::to_string(moved_out >> 20) + " MiB of buffers in host memory").c_str() : "",
                  shrink ? "gave back" : "took back", moved >> 20, slots, ms,
                  (long long) (((int64_t) t2 - (int64_t) u2) >> 20));
    note(m);
}

// A decode that crawls says so in the log: under kSlowTokS tokens a second over at least kSlowSpan s (an answer that
// writes a few hundred tokens in ten minutes looks, from outside, like a silent stall), at most once a minute, with what
// the GPU had free and whether the follower moved any of this process's buffers to host memory.  The usual cause on a
// laptop: another program busy on the CPU beside the CPU lane's workers (a build), or the GPU's memory taken by
// another program.
constexpr double kSlowTokS = 3.0, kSlowSpan = 10.0;
double g_slow_said = -1e30;
struct SlowWatch {
    double t0 = now();
    int n0 = 0;
    void check(int n) {
        const double t = now(), dt = t - t0;
        if (dt < kSlowSpan) return;
        const double rate = (n - n0) / dt;
        t0 = t, n0 = n;
        if (rate >= kSlowTokS || t - g_slow_said < 60) return;
        g_slow_said = t;
        uint64_t total = 0, used = 0, host = 0;
        std::string gpu = g_nvml.memory(total, used) ? std::to_string((int64_t) (total - used) >> 20) + " MiB of VRAM free"
                                                     : std::string("VRAM free not known");
        if (g_follow_host_ref >= 0 && g_host_placed.bytes(host) && (int64_t) host > g_follow_host_ref + kFollowMoved)
            gpu += ", " + std::to_string(((int64_t) host - g_follow_host_ref) >> 20) + " MiB of its buffers in host memory";
        char m[400];
        std::snprintf(m, sizeof m, "decode slowed to %.1f tok/s (%.0f s at token %d; %s): another program busy on the CPU "
                      "(a build beside the CPU lane) or on the GPU's memory slows every token", rate, dt, n, gpu.c_str());
        note(m);
    }
};

ik2::cpu::ExpertJob g_tg_jobs[64];

// One token through the token graph: as fast_token, the host serving each visit's CPU experts while it runs.
// false: the graph could not be made (no VRAM for it), the token not run - the caller runs it without the graph.
bool tg_token(Model& M, int tok, int pos, OutMode out_mode, std::vector<float>& logits_out,
              std::vector<int>* argmax_out) {
    const Config& c = M.c;
    const int C = c.C, K = c.K, E = c.E;
    Work& W = dev_work(0);
    ExpertCache& EC = dev_cache(0);
    const double t0 = now();
    if (g_tg.dirty) tg_rebuild(), g_tg.dirty = false;
    ++EC.tick;
    tg_boundary();
    const size_t rb = (size_t) C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
    k::decode_host(M.embd_type, M.embd + (size_t) tok * rb, C, W.emb_h);
    W.pos_h[0] = pos;
    const unsigned seq = ++g_tg.seq;
    *g_tg.seq_h = seq;
    // the graph: recorded again when what it points at changed (a prompt's scratch lent and given back, ...)
    uint64_t key = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { key = (key ^ v) * 1099511628211ull; };
    const void* ptrs[] = {W.h,      W.r,      W.tmp,        W.blocks, W.xq,      W.xk,   W.xv,    W.x16,   W.qkv,
                          W.lg,     W.o,      W.pos,        W.rlog,   W.route_d, W.y32,  W.h16,   W.gu32,  W.blob,
                          W.wt,     W.logits, W.lp_msg_all, W.lp_pre, W.lp_bank, g_taps, W.emb_h, W.pos_h};
    for (const void* p : ptrs) mix((uint64_t) (uintptr_t) p);
    mix(W.blk_ld);
    cudaGraphExec_t& G = g_tg.exec[(int) out_mode];
    if (!G || g_tg.key[(int) out_mode] != key) {
        CU(cudaStreamSynchronize(g_s));
        if (G) {
            CU(cudaGraphExecDestroy(G));
            G = nullptr;
        }
        cudaGraph_t gr = nullptr;
        g_tg_cap = true;
        CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeRelaxed));
        fast_token_launches(M, W, out_mode, 0);
        CU(cudaStreamEndCapture(g_s, &gr));
        g_tg_cap = false;
        // The graph's own memory: after a long prompt (its K / V rows grown out of the cache, IK2_KV_GROW) the GPU can
        // have none left for it - an NVIDIA L4 with 5.0 GiB free died here after 37,000 tokens.  The cache gives
        // back a chunk or more (the GPU idle: nothing of this token is queued yet) and the graph is tried again;
        // where it cannot, the token runs without the graph (the path below in forward), and so do the ones after.
        cudaError_t ie = cudaGraphInstantiate(&G, gr, 0);
        for (const int64_t want : {(int64_t) 64 << 20, (int64_t) 256 << 20}) {
            if (ie != cudaErrorMemoryAllocation) break;
            cudaGetLastError();
            G = nullptr;
            double ms = 0;
            const int64_t given = follow_resize(true, want, ms);
            if (given <= 0) break;
            g_follow_given += (uint64_t) given, ++g_follow_shrinks, g_follow_shrunk_at = now();
            char m[160];
            std::snprintf(m, sizeof m, "token graph: no VRAM for it, the expert cache gave back %lld MiB",
                          (long long) (given >> 20));
            note(m);
            ie = cudaGraphInstantiate(&G, gr, 0);
        }
        if (ie != cudaSuccess) {
            cudaGetLastError();
            G = nullptr;
            CU(cudaGraphDestroy(gr));
            if (ie != cudaErrorMemoryAllocation) CU(ie);
            note("token graph: off (no VRAM to instantiate it): the tokens run without it");
            g_token_graph = 0;
            return false;
        }
        CU(cudaGraphDestroy(gr));
        if (g_tg.dirty) tg_rebuild(), g_tg.dirty = false, tg_boundary();   // (the cache gave back: its table again)
        g_tg.key[(int) out_mode] = key;
        ++g_tg.recorded;
    }
    CU(cudaGraphLaunch(G, g_s));
    (void) cudaStreamQuery(g_s);   // (WDDM: the launch handed to the GPU now, not when the driver's batch fills)
    // each visit: its picks from the GPU, the ones it has no slot for on the CPU lane, their rows back
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const double tw = now();
        for (uint32_t spin = 1;; ++spin) {
            if (g_tg.rflag_h[vis] == seq) break;
            IK2_SPIN_PAUSE();
            if ((spin & 4095) == 0) {
                const cudaError_t e = cudaStreamQuery(g_s);
                if (e != cudaErrorNotReady) {
                    if (g_tg.rflag_h[vis] == seq) break;
                    die(std::string("token graph: the GPU stopped before visit ") + std::to_string(vis) + " (" +
                        cudaGetErrorString(e) + ")");
                }
                if (now() - tw > 60) die("token graph: no picks from the GPU in 60 s");
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        g_tg.t_route += now() - tw;
        const int l = M.V[vis].l;
        const Layer& Ly = M.L[l];
        auto& P = EC.pools[EC.layer_pool[l]];
        const int* top = g_tg.ptop_h + (size_t) vis * K;
        const uint8_t* const* blob = g_tg.pblob_h + (size_t) vis * K;
        const float* x = g_tg.px_h + (size_t) vis * C;
        float* yh = g_tg.yh_h + (size_t) vis * K * C;
        const bool q8 = Ly.ty[0] == k::kQ8_0;
        // what the GPU staged in at this visit: the cache's books
        const int ns = g_tg.gmax ? g_tg.plogn_h[vis] : 0;
        for (int j = 0; j < ns; ++j) {
            const int e = g_tg.plog_h[((size_t) vis * g_tg.gmax + j) * 2], s = g_tg.plog_h[((size_t) vis * g_tg.gmax + j) * 2 + 1];
            const int idx = l * E + e;
            P.owner[s] = idx;
            EC.loc[idx] = s;
            P.used[s] = EC.tick;
            P.freq[s] = 0;
            P.sseq[s] = 0;
            ExpertCache::push_back(P, 1, s);
            ++g_tg.copies, ++EC.misses;
        }
        int n_jobs = 0;
        for (int i = 0; i < K; ++i) {
            const int e = top[i];
            const size_t idx = (size_t) l * E + e;
            if (blob[i]) {   // (on the device: its slot's use, for the cache's choices)
                const int s = EC.loc[idx];
                if (s >= 0) {
                    P.used[s] = EC.tick;
                    if (P.freq[s] < ExpertCache::kMaxFreq) ++P.freq[s];
                    ++g_tg.hits;
                } else {
                    ++g_tg.zc;   // (no slot: read from host memory, IK2_TG_ZC)
                }
                continue;
            }
            ++g_tg.misses;
            auto& J = g_tg_jobs[n_jobs++];
            J.gate = Ly.host[0] + (size_t) e * Ly.stride[0];
            J.up = Ly.host[1] + (size_t) e * Ly.stride[1];
            J.down = Ly.host[2] + (size_t) e * Ly.stride[2];
            J.x = x;
            J.sg = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
            J.su = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
            J.q8 = q8;
            J.y = yh + (size_t) i * C;
        }
        if (n_jobs) {
            const double tc = now();
            g_pool->run_experts(g_tg_jobs, n_jobs, C, c.F, c.gate_cap, c.up_cap);
            g_pool->wait();
            g_tg.t_cpu += now() - tc;
            g_n_cpu += n_jobs, ++g_cpu_batches;
        }
        std::atomic_thread_fence(std::memory_order_release);
        g_tg.cflag_h[vis] = seq;
    }
    CU(cudaStreamSynchronize(g_s));
    if (out_mode == OutMode::kArgmax) {
        argmax_out->assign(1, W.argmax_h[0]);
    } else if (out_mode == OutMode::kLogits) {
        logits_out.insert(logits_out.end(), W.logits_h, W.logits_h + c.n_vocab);
    } else if (out_mode == OutMode::kCand) {
        if (W.cand_h[0] <= kCandCap) {
            g_cand.n = W.cand_h[0], g_cand.idx = W.cand_h + 2, g_cand.val = (const float*) (W.cand_h + 2 + kCandCap);
        } else {
            CU(cudaMemcpy(W.logits_h, W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost));
            logits_out.insert(logits_out.end(), W.logits_h, W.logits_h + c.n_vocab);
            g_cand.n = -1;
        }
    }
    ++g_tg.tokens;
    g_tg.t_all += now() - t0;
    return true;
}


// ---- the block path: the T tokens (2 .. 8) of a speculative step's verify window through the resident path in one
// go - fast_token_launches for several tokens: every position read from the device, the experts grouped on the
// device (an expert's blocks read once for the tokens that picked it), the attention a key's rows read once for the
// window's queries, the convs' histories and inputs kept for a rollback - and its launches replayed as one CUDA graph
// a window size.  The dense products are the tensor cores' (q8_tile, the prompt path's arithmetic).
constexpr int kBlockMax = 8;
struct BlockBufs {
    bool ready = false;
    float* emb_h = nullptr;      // pinned [kBlockMax][C]: the window's embedding rows
    int* pos_h = nullptr;        // pinned [kBlockMax]: its positions
    int* slot_ids_h = nullptr;   // pinned [kMaxParallel]: slot ids for fast_slots
    int* slot_ids_d = nullptr;   // device [kMaxParallel]: slot ids for fast_slots
    float* logits_h = nullptr;   // pinned [kBlockMax][n_vocab] (kLogits)
    const uint8_t** blob = nullptr;   // group_route's arrays, device
    int *n = nullptr, *tok = nullptr, *row = nullptr, *inv = nullptr;
    float *sg = nullptr, *su = nullptr, *wt = nullptr;
    float* lp_msg = nullptr;     // a pass's messages, [n_core][4][kBlockMax][C]
    k::ConvRec* recs[kMaxParallel] = {};   // per-slot visit conv records (rollback_block)
    int n_recs = 0;
    int *cand_d = nullptr, *cand_h = nullptr;   // kCand: each row's k::cand_topk out, [kBlockMax][2 + 2 kCandCap]
};
BlockBufs g_blk;
FastGraph g_bgraph[kBlockMax + 1][4];   // by window size and OutMode (single active slot, evicted on slot switch)
int g_bgraph_slot = -1;
FastGraph g_mgraph[kMaxParallel + 1][2][4];           // multi-slot batch: by B, context tier, and OutMode

void block_init(Model& M) {
    if (g_blk.ready) return;
    const Config& c = M.c;
    const int C = c.C, KD = c.KV * c.D, S = kBlockMax * c.K;
    CU(cudaHostAlloc(&g_blk.emb_h, (size_t) kBlockMax * C * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&g_blk.pos_h, (size_t) kBlockMax * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&g_blk.slot_ids_h, (size_t) kMaxParallel * 4, cudaHostAllocPortable));
    g_blk.slot_ids_d = dalloc<int>(kMaxParallel);
    CU(cudaHostAlloc(&g_blk.logits_h, (size_t) kBlockMax * c.n_vocab * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&g_blk.cand_h, (size_t) kBlockMax * (2 + 2 * kCandCap) * 4, cudaHostAllocPortable));
    g_blk.cand_d = dalloc<int>((size_t) kBlockMax * (2 + 2 * kCandCap));
    g_blk.blob = dalloc<const uint8_t*>(S);
    g_blk.n = dalloc<int>(S), g_blk.inv = dalloc<int>(S);
    g_blk.tok = dalloc<int>((size_t) S * k::kGroupMax), g_blk.row = dalloc<int>((size_t) S * k::kGroupMax);
    g_blk.sg = dalloc<float>(S), g_blk.su = dalloc<float>(S), g_blk.wt = dalloc<float>(S);
    if (c.n_pass > 1) g_blk.lp_msg = dalloc<float>((size_t) (c.core1 - c.core0) * 4 * kBlockMax * C);
    if (!M.V.empty() && M.V[0].rec_old[0] && M.V[0].rec_x[0]) {
        for (int sl = 0; sl < g_parallel; ++sl) {
            std::vector<k::ConvRec> recs;
            for (auto& Vi : M.V) {
                float* hist[4] = {Vi.h_k + (size_t) sl * 3 * KD, Vi.h_v + (size_t) sl * 3 * KD,
                                  Vi.h_attn + (size_t) sl * 3 * C, Vi.h_mlp + (size_t) sl * 3 * C};
                const int cc[4] = {KD, KD, C, C};
                for (int i = 0; i < 4; ++i) {
                    if (!Vi.rec_old[i] || !Vi.rec_x[i]) die("the block path: the convs' records are not allocated");
                    recs.push_back({Vi.rec_old[i], Vi.rec_x[i], hist[i], cc[i]});
                }
            }
            g_blk.n_recs = (int) recs.size();
            g_blk.recs[sl] = dalloc<k::ConvRec>(recs.size());
            CU(cudaMemcpy(g_blk.recs[sl], recs.data(), recs.size() * sizeof(k::ConvRec), cudaMemcpyHostToDevice));
        }
    }
    g_blk.ready = true;
}

// rows [r0, r0 + n) of a planar Q8_0 matrix times x16 [T][K] (FP16): y [T][ldy] (the tensor cores, q8_tile)
void tile_rows(const Mat& m, int r0, int n, const uint16_t* x16, int T, float* y, int ldy) {
    if (!m.q8) die("the block path: a dense matrix that is not planar Q8_0");
    k::q8_tile(m.q8 + (size_t) r0 * m.K, m.q8d + (size_t) r0 * (m.K >> 5), n, m.K, x16, T, y, ldy, g_s);
}

void fast_block_launches(Model& M, Work& W, int T, OutMode out_mode, int slot = 0) {
    const Config& c = M.c;
    const int C = c.C, HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel, S = T * c.K;
    const size_t TC = (size_t) T * C, TCb = TC * 4;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f, v_scale = 32.0f;
    CU(cudaMemcpyAsync(W.tmp, g_blk.emb_h, TCb, cudaMemcpyHostToDevice, g_s));
    k::rms(W.tmp, M.embd_norm, T, C, c.eps, W.h, g_s);
    CU(cudaMemcpyAsync(W.pos, g_blk.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, g_s));
    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    int nb = 0, nb_pre = 0, n_bank = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = M.V[vis].l;
        Layer& Ly = bind_visit(M, vis, slot);
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (M.V[vis].pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, blk(i), TCb, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, TCb, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
                k::ResStates st{};
                for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * TC;
                k::attn_res_jobs_block(st, n_bank, M.lp_query_all, 2, 2 * (c.core1 - c.core0), T, C, 1e-6f,
                                       g_blk.lp_msg, g_s);
            }
        }
        if (M.V[vis].pass > 0) msg = g_blk.lp_msg + (size_t) (l - c.core0) * 4 * TC;   // [4][T][C]: q, k, v, MoE
        if (g_taps) {
            const int tap = draft_tap(c, l, vis);
            if (tap >= 0)
                CU(cudaMemcpyAsync(g_taps + (size_t) tap * g_taps_ld * C, W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
        }
        float* x3[3] = {W.xq, W.xk, W.xv};
        uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        bool sep = !Ly.sliding;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.h;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, W.lp_in, g_s);
                k::LoopGate gt[3];
                for (int j = 0; j < 3; ++j)
                    gt[j] = {W.lp_in + (size_t) (Ly.n_res_q == 3 ? j : 0) * TC, msg + (size_t) j * TC, Ly.lp_down[j],
                             Ly.lp_forget[j], Ly.lp_gain[j], x3[j], {Ly.lp_bf[j][0], Ly.lp_bf[j][1], Ly.lp_bf[j][2]}};
                k::loop_gates(gt, 3, T, C, c.rank, 1e-6f, W.lp_g, g_s);
                for (int j = 0; j < 3; ++j) k::rms_f16(x3[j], nw[j], T, C, c.eps, y16[j], x3[j], g_s);
                sep = true;
            } else if (l > 0) {
                k::RmsOuts outs{};
                for (int j = 0; j < Ly.n_res_q; ++j) outs.w[j] = nw[j], outs.y16[j] = y16[j], outs.y32[j] = x3[j];
                k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, c.eps, outs, g_s);
            } else {
                for (int j = 0; j < (sep ? 3 : 1); ++j) k::rms_f16(W.h, nw[j], T, C, c.eps, y16[j], x3[j], g_s);
            }
        }
        // the projections (the tensor cores), the k and v short convs (their histories and inputs recorded)
        float *q_p, *r_p, *gate_p;
        int q_ld, r_ld, gate_ld;
        if (Ly.sliding) {
            const Mat& m = Ly.wqkvrg;   // q | k | v | r | gate
            const int N = m.N;
            if (!sep) {
                tile_rows(m, 0, N, W.x16, T, W.qkv, N);
            } else {
                tile_rows(m, 0, HD, W.x16, T, W.qkv, N);
                tile_rows(m, HD, KD, W.xk16, T, W.qkv + HD, N);
                tile_rows(m, HD + KD, KD, W.xv16, T, W.qkv + HD + KD, N);
                tile_rows(m, HD + 2 * KD, N - HD - 2 * KD, W.x16, T, W.qkv + HD + 2 * KD, N);
            }
            q_p = W.qkv, r_p = W.qkv + HD + 2 * KD, gate_p = r_p + HR;
            q_ld = r_ld = gate_ld = N;
            k::conv_block(W.qkv + HD, N, Ly.h_k, Ly.sc_k, nullptr, 0, 0, T, KD, nullptr, 0, W.kconv, KD, Ly.rec_old[0],
                          Ly.rec_x[0], g_s);
            k::conv_block(W.qkv + HD + KD, N, Ly.h_v, Ly.sc_v, nullptr, 0, 0, T, KD, nullptr, 0, W.vconv, KD,
                          Ly.rec_old[1], Ly.rec_x[1], g_s);
        } else {
            const Mat& m = Ly.wqrg;     // q | r | gate
            const int N = m.N;
            tile_rows(m, 0, N, W.x16, T, W.qkv, N);
            q_p = W.qkv, r_p = W.qkv + HD, gate_p = r_p + HR;
            q_ld = r_ld = gate_ld = N;
            const int DL = c.KV * 4;
            float *kd = W.dyn, *vd = W.dyn + (size_t) T * DL;
            k::mv_f16_rows(Ly.sc_k_dyn16, DL, C, W.xk, C, T, kd, DL, g_s);
            k::mv_f16_rows(Ly.sc_v_dyn16, DL, C, W.xv, C, T, vd, DL, g_s);
            tile_rows(Ly.wk, 0, KD, W.xk16, T, W.kk, KD);
            tile_rows(Ly.wv, 0, KD, W.xv16, T, W.vv, KD);
            k::conv_block(W.kk, KD, Ly.h_k, Ly.sc_k, kd, DL, c.KV, T, KD, nullptr, 0, W.kconv, KD, Ly.rec_old[0],
                          Ly.rec_x[0], g_s);
            k::conv_block(W.vv, KD, Ly.h_v, Ly.sc_v, vd, DL, c.KV, T, KD, nullptr, 0, W.vconv, KD, Ly.rec_old[1],
                          Ly.rec_x[1], g_s);
        }
        // the clips, the window's K and V into the cache at its positions, the attention of its queries
        const int extent = Ly.sliding ? c.extent_swa : c.extent;
        const int window = Ly.sliding ? c.window : (1 << 30);
        const int ring = Ly.sliding ? Ly.kv_cap : 0;
        const int ns = Ly.sliding ? std::min(g_mma_split, std::max(1, (c.window + 63) / 64)) : g_mma_split;
        uint16_t* q16 = W.x16;
        if (g_kv_fp8) {
            k::prep_qkv_r_fp8_block(q_p, q_ld, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, r_ld, Ly.r_clip, T, c.H,
                                    c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha,
                                    c.n_floor, Ly.kv_cap, k_scale, v_scale, q16, g_s, Ly.sink16, W.xq, C, W.sink,
                                    Ly.page_table);
            k::attn_block_fp8(q16, r_p, r_ld, W.sink, Ly.kc8, Ly.vc8, ring, c.H, c.KV, W.pos, T, ns, qk_scale / k_scale,
                              1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p, gate_ld, W.x16,
                              g_s, Ly.page_table);
        } else {
            k::prep_qkv_r_f16_block(q_p, q_ld, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, r_ld, Ly.r_clip, T, c.H,
                                    c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha,
                                    c.n_floor, Ly.kv_cap, q16, g_s, Ly.sink16, W.xq, C, W.sink, Ly.page_table);
            k::attn_block_f16(q16, r_p, r_ld, W.sink, Ly.kc, Ly.vc, ring, c.H, c.KV, W.pos, T, ns, qk_scale,
                              Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p, gate_ld, W.x16, g_s,
                              Ly.page_table);
        }
        // the output projection and its short conv (the stream added, but where a block starts)
        const bool first = l % c.block == 0;
        if (first) CU(cudaMemcpyAsync(blk(nb), W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
        tile_rows(Ly.wo, 0, C, W.x16, T, W.tmp, C);
        k::conv_block(W.tmp, C, Ly.h_attn, Ly.sc_attn, nullptr, 0, 0, T, C, first ? nullptr : W.h, C, W.r, C,
                      Ly.rec_old[2], Ly.rec_x[2], g_s);
        if (first) ++nb;
        // the MoE: its input, the router, the picks grouped by expert on the device, the experts
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, W.xq, g_s);
                const k::LoopGate gt{W.xq, msg + (size_t) 3 * TC, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], W.xq,
                                     {Ly.lp_bf[3][0], Ly.lp_bf[3][1], Ly.lp_bf[3][2]}};
                k::loop_gates(&gt, 1, T, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms(W.xq, Ly.ffn_norm, T, C, c.eps, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        k::mv_f16_rows(Ly.router16, c.E, C, W.xq, C, T, W.rlog, c.E, g_s);
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        k::route_rows(W.rlog, Ly.probs_b, T, c.E, c.K, c.route_scale, rtop, rw, g_s);
        k::group_route(rtop, rw, S, c.K, Ly.tab_blob, Ly.tab_sc[0], Ly.tab_sc[1], Ly.tab_sc[2], g_blk.blob, g_blk.n,
                       g_blk.tok, g_blk.row, g_blk.sg, g_blk.su, g_blk.wt, g_blk.inv, g_s);
        if (k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, c.F)) {
            uint16_t* limbs = (uint16_t*) W.gu32;
            k::f16_limbs_rows(W.xq, T, C, limbs, g_s);
            k::experts_block_gu(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, T, Ly.eb[0], C, c.F, limbs, g_blk.sg,
                                g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_block_down(g_blk.blob, g_blk.n, g_blk.row, S, Ly.eb[0] + Ly.eb[1], C, c.F, W.h16, W.y32, g_s);
        } else if (Ly.ty[0] == k::kQ8_0 && Ly.ty[1] == k::kQ8_0 && Ly.ty[2] == k::kQ8_0 && C % 32 == 0 && c.F % 32 == 0) {
            uint16_t* limbs = (uint16_t*) W.gu32;
            k::f16_limbs_rows(W.xq, T, C, limbs, g_s);
            k::experts_block_gu_q8(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, T, Ly.eb[0], C, c.F, limbs, g_blk.sg,
                                   g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_block_down_q8(g_blk.blob, g_blk.n, g_blk.row, S, Ly.eb[0] + Ly.eb[1], C, c.F, W.h16, W.y32, g_s);
        } else {
            k::experts_gate_up_swiglu_g(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq,
                                        C, c.F, g_blk.sg, g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_down_g(g_blk.blob, g_blk.n, g_blk.row, S, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32,
                              g_s);
        }
        k::moe_combine_f32(W.y32, g_blk.inv, g_blk.wt, T, c.K, C, W.tmp, false, g_s);
        k::conv_block(W.tmp, C, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, 0, T, C, W.r, C, W.h, C, Ly.rec_old[3], Ly.rec_x[3],
                      g_s);
    }
    if (out_mode == OutMode::kNone) return;
    {   // the head: every token's logits
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = W.h;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
        if (g_taps)
            CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, TCb, cudaMemcpyDeviceToDevice, g_s));
        tile_rows(M.out_w, 0, c.n_rows, W.x16, T, W.logits, c.n_rows);
        if (out_mode == OutMode::kArgmax) {
            k::argmax_rows(W.logits, c.n_rows, T, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) T * 4, cudaMemcpyDeviceToHost, g_s));
        } else if (out_mode == OutMode::kCand) {   // (each row's candidates, as the token path's)
            const size_t cs = 2 + 2 * (size_t) kCandCap;
            k::softcap(W.logits, (size_t) T * c.n_rows, c.logit_cap, g_s);
            for (int t = 0; t < T; ++t)
                k::cand_topk(W.logits + (size_t) t * c.n_rows, c.n_vocab, -c.logit_cap, c.logit_cap, kCandK, kCandCap,
                             W.cand_part, g_blk.cand_d + t * cs, g_s);
            CU(cudaMemcpyAsync(g_blk.cand_h, g_blk.cand_d, (size_t) T * cs * 4, cudaMemcpyDeviceToHost, g_s));
        } else {
            k::softcap(W.logits, (size_t) T * c.n_rows, c.logit_cap, g_s);
            for (int t = 0; t < T; ++t)
                CU(cudaMemcpyAsync(g_blk.logits_h + (size_t) t * c.n_vocab, W.logits + (size_t) t * c.n_rows,
                                   (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
        }
    }
}

// The window tok [T] at positions pos0 .. pos0 + T - 1 through the block path: argmax_out [T] (kArgmax) or logits_out
// [T][n_vocab] appended (kLogits).  The convs' records then hold the window (block_rollback takes it back).
void fast_block(Model& M, const int* tok, int T, int pos0, OutMode out_mode, std::vector<float>& logits_out,
                std::vector<int>* argmax_out, int slot = 0) {
    const Config& c = M.c;
    if (T < 1 || T > kBlockMax) die("fast_block: a window of 1 .. 8 tokens");
    if (!g_blk.ready) block_init(M);
    Work& W = dev_work(0);
    const size_t rb = (size_t) c.C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
    for (int t = 0; t < T; ++t) {
        k::decode_host(M.embd_type, M.embd + (size_t) tok[t] * rb, c.C, g_blk.emb_h + (size_t) t * c.C);
        g_blk.pos_h[t] = pos0 + t;
    }
    if (!g_graph) {
        fast_block_launches(M, W, T, out_mode, slot);
    } else {
        if (g_bgraph_slot != slot) {
            CU(cudaStreamSynchronize(g_s));
            for (int k = 0; k <= kBlockMax; ++k)
                for (int m = 0; m < 4; ++m) {
                    if (g_bgraph[k][m].exec) CU(cudaGraphExecDestroy(g_bgraph[k][m].exec));
                    if (g_bgraph[k][m].graph) CU(cudaGraphDestroy(g_bgraph[k][m].graph));
                    g_bgraph[k][m] = {};
                }
            g_bgraph_slot = slot;
        }
        FastGraph& G = g_bgraph[T][(int) out_mode];
        if (!G.exec) {
            CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeGlobal));
            fast_block_launches(M, W, T, out_mode, slot);
            CU(cudaStreamEndCapture(g_s, &G.graph));
            CU(cudaGraphInstantiate(&G.exec, G.graph, 0));
        }
        CU(cudaGraphLaunch(G.exec, g_s));
    }
    CU(cudaStreamSynchronize(g_s));
    if (out_mode == OutMode::kArgmax) {
        argmax_out->assign(W.argmax_h, W.argmax_h + T);
    } else if (out_mode == OutMode::kLogits) {
        logits_out.insert(logits_out.end(), g_blk.logits_h, g_blk.logits_h + (size_t) T * c.n_vocab);
    }
}
// row t's candidates of the last kCand window (logit, token); false: more than kept (the row's logits then)
bool block_cands(const Model& M, int t, std::vector<std::pair<float, int>>& cd) {
    const int* r = g_blk.cand_h + (size_t) t * (2 + 2 * kCandCap);
    if (r[0] > kCandCap) return false;
    const int* idx = r + 2;
    const float* val = (const float*) (r + 2 + kCandCap);
    cd.resize(r[0]);
    for (int i = 0; i < r[0]; ++i) cd[i] = {val[i], idx[i]};
    return true;
}
// every conv's history as after the first n tokens of the last window (fast_block's records)
void block_rollback(int n, int slot = 0) {
    k::rollback_block(g_blk.recs[slot], g_blk.n_recs, n, g_s);
}

// ---- multi-slot batched decode path: B concurrent requests (2 .. g_parallel), each on its own slot and position,
// sharing tensor-core dense projections, grouped MoE experts, and a single CUDA graph per (B, tier, OutMode).
void fast_slots_launches(Model& M, Work& W, int B, int tier, OutMode out_mode) {
    const Config& c = M.c;
    const int C = c.C, HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel, S = B * c.K;
    const size_t BC = (size_t) B * C, BCb = BC * 4;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f, v_scale = 32.0f;
    const int ns_cap = std::max(1, (int) (W.lg_cap / ((size_t) B * 4 * c.H * 130)));
    const int ns_full = std::min(ns_cap, tier == 0 ? std::max(2, g_mma_split / std::max(1, B / 2))
                                                   : std::max(g_mma_split, 16));
    const int ns_sl = std::min(ns_full, std::max(1, (c.window + 255) / 256));

    CU(cudaMemcpyAsync(W.tmp, g_blk.emb_h, BCb, cudaMemcpyHostToDevice, g_s));
    k::rms(W.tmp, M.embd_norm, B, C, c.eps, W.h, g_s);
    CU(cudaMemcpyAsync(W.pos, g_blk.pos_h, (size_t) B * 4, cudaMemcpyHostToDevice, g_s));
    CU(cudaMemcpyAsync(g_blk.slot_ids_d, g_blk.slot_ids_h, (size_t) B * 4, cudaMemcpyHostToDevice, g_s));

    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    int nb = 0, nb_pre = 0, n_bank = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const Visit& Vi = M.V[vis];
        const int l = Vi.l;
        Layer& Ly = bind_visit(M, vis, 0);   // base pointers (slot 0) for multi-slot kernels
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (Vi.pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, BCb, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * BC, blk(i), BCb, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * BC, W.h, BCb, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, BCb, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
                k::ResStates st{};
                for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * BC;
                k::attn_res_jobs_block(st, n_bank, M.lp_query_all, 2, 2 * (c.core1 - c.core0), B, C, 1e-6f,
                                       g_blk.lp_msg, g_s);
            }
        }
        if (Vi.pass > 0) msg = g_blk.lp_msg + (size_t) (l - c.core0) * 4 * BC;
        float* x3[3] = {W.xq, W.xk, W.xv};
        uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        bool sep = !Ly.sliding;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.h;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, B, C, 1e-6f, W.lp_in, g_s);
                k::LoopGate gt[3];
                for (int j = 0; j < 3; ++j)
                    gt[j] = {W.lp_in + (size_t) (Ly.n_res_q == 3 ? j : 0) * BC, msg + (size_t) j * BC, Ly.lp_down[j],
                             Ly.lp_forget[j], Ly.lp_gain[j], x3[j], {Ly.lp_bf[j][0], Ly.lp_bf[j][1], Ly.lp_bf[j][2]}};
                k::loop_gates(gt, 3, B, C, c.rank, 1e-6f, W.lp_g, g_s);
                for (int j = 0; j < 3; ++j) k::rms_f16(x3[j], nw[j], B, C, c.eps, y16[j], x3[j], g_s);
                sep = true;
            } else if (l > 0) {
                k::RmsOuts outs{};
                for (int j = 0; j < Ly.n_res_q; ++j) outs.w[j] = nw[j], outs.y16[j] = y16[j], outs.y32[j] = x3[j];
                k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, B, C, 1e-6f, c.eps, outs, g_s);
            } else {
                for (int j = 0; j < (sep ? 3 : 1); ++j) k::rms_f16(W.h, nw[j], B, C, c.eps, y16[j], x3[j], g_s);
            }
        }
        float *q_p, *r_p, *gate_p;
        int q_ld, r_ld, gate_ld;
        if (Ly.sliding) {
            const Mat& m = Ly.wqkvrg;
            const int N = m.N;
            if (!sep) {
                tile_rows(m, 0, N, W.x16, B, W.qkv, N);
            } else {
                tile_rows(m, 0, HD, W.x16, B, W.qkv, N);
                tile_rows(m, HD, KD, W.xk16, B, W.qkv + HD, N);
                tile_rows(m, HD + KD, KD, W.xv16, B, W.qkv + HD + KD, N);
                tile_rows(m, HD + 2 * KD, N - HD - 2 * KD, W.x16, B, W.qkv + HD + 2 * KD, N);
            }
            q_p = W.qkv, r_p = W.qkv + HD + 2 * KD, gate_p = r_p + HR;
            q_ld = r_ld = gate_ld = N;
            k::conv_slots(W.qkv + HD, N, Vi.h_k, g_blk.slot_ids_d, Ly.sc_k, nullptr, 0, 0, B, KD, nullptr, 0, W.kconv,
                          KD, g_s);
            k::conv_slots(W.qkv + HD + KD, N, Vi.h_v, g_blk.slot_ids_d, Ly.sc_v, nullptr, 0, 0, B, KD, nullptr, 0,
                          W.vconv, KD, g_s);
        } else {
            const Mat& m = Ly.wqrg;
            const int N = m.N;
            tile_rows(m, 0, N, W.x16, B, W.qkv, N);
            q_p = W.qkv, r_p = W.qkv + HD, gate_p = r_p + HR;
            q_ld = r_ld = gate_ld = N;
            const int DL = c.KV * 4;
            float *kd = W.dyn, *vd = W.dyn + (size_t) B * DL;
            k::mv_f16_rows(Ly.sc_k_dyn16, DL, C, W.xk, C, B, kd, DL, g_s);
            k::mv_f16_rows(Ly.sc_v_dyn16, DL, C, W.xv, C, B, vd, DL, g_s);
            tile_rows(Ly.wk, 0, KD, W.xk16, B, W.kk, KD);
            tile_rows(Ly.wv, 0, KD, W.xv16, B, W.vv, KD);
            k::conv_slots(W.kk, KD, Vi.h_k, g_blk.slot_ids_d, Ly.sc_k, kd, DL, c.KV, B, KD, nullptr, 0, W.kconv, KD,
                          g_s);
            k::conv_slots(W.vv, KD, Vi.h_v, g_blk.slot_ids_d, Ly.sc_v, vd, DL, c.KV, B, KD, nullptr, 0, W.vconv, KD,
                          g_s);
        }
        const int extent = Ly.sliding ? c.extent_swa : c.extent;
        const int window = Ly.sliding ? c.window : (1 << 30);
        const int ring = Ly.sliding ? Vi.kv_cap : 0;
        const int* pts = Ly.sliding ? nullptr : g_kv_pt_d;
        const int ns = Ly.sliding ? ns_sl : ns_full;
        uint16_t* q16 = W.x16;
        if (g_kv_fp8) {
            k::prep_qkv_r_fp8_slots(q_p, q_ld, Ly.q_clip, W.kconv, Vi.kc8, W.vconv, Vi.vc8, r_p, r_ld, Ly.r_clip, B,
                                    c.H, c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, g_blk.slot_ids_d, pts,
                                    g_kv_max_pages, !Ly.sliding, c.alpha, c.n_floor, ring, k_scale, v_scale, q16, g_s,
                                    Ly.sink16, W.xq, C, W.sink);
            k::attn_slots_fp8(q16, r_p, r_ld, W.sink, Vi.kc8, Vi.vc8, ring, c.H, c.KV, W.pos, g_blk.slot_ids_d, pts,
                              g_kv_max_pages, B, ns, qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj, c.d_rel, extent,
                              window, W.lg, W.o, gate_p, gate_ld, W.x16, g_s);
        } else {
            k::prep_qkv_r_f16_slots(q_p, q_ld, Ly.q_clip, W.kconv, Vi.kc, W.vconv, Vi.vc, r_p, r_ld, Ly.r_clip, B, c.H,
                                    c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, g_blk.slot_ids_d, pts,
                                    g_kv_max_pages, !Ly.sliding, c.alpha, c.n_floor, ring, q16, g_s, Ly.sink16, W.xq, C,
                                    W.sink);
            k::attn_slots_f16(q16, r_p, r_ld, W.sink, Vi.kc, Vi.vc, ring, c.H, c.KV, W.pos, g_blk.slot_ids_d, pts,
                              g_kv_max_pages, B, ns, qk_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p,
                              gate_ld, W.x16, g_s);
        }
        const bool first = l % c.block == 0;
        if (first) CU(cudaMemcpyAsync(blk(nb), W.h, BCb, cudaMemcpyDeviceToDevice, g_s));
        tile_rows(Ly.wo, 0, C, W.x16, B, W.tmp, C);
        k::conv_slots(W.tmp, C, Vi.h_attn, g_blk.slot_ids_d, Ly.sc_attn, nullptr, 0, 0, B, C, first ? nullptr : W.h, C,
                      W.r, C, g_s);
        if (first) ++nb;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, B, C, 1e-6f, W.xq, g_s);
                const k::LoopGate gt{W.xq, msg + (size_t) 3 * BC, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], W.xq,
                                     {Ly.lp_bf[3][0], Ly.lp_bf[3][1], Ly.lp_bf[3][2]}};
                k::loop_gates(&gt, 1, B, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms(W.xq, Ly.ffn_norm, B, C, c.eps, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, B, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        k::mv_f16_rows(Ly.router16, c.E, C, W.xq, C, B, W.rlog, c.E, g_s);
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        k::route_rows(W.rlog, Ly.probs_b, B, c.E, c.K, c.route_scale, rtop, rw, g_s);
        k::group_route(rtop, rw, S, c.K, Ly.tab_blob, Ly.tab_sc[0], Ly.tab_sc[1], Ly.tab_sc[2], g_blk.blob, g_blk.n,
                       g_blk.tok, g_blk.row, g_blk.sg, g_blk.su, g_blk.wt, g_blk.inv, g_s);
        if (k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, c.F)) {
            uint16_t* limbs = (uint16_t*) W.gu32;
            k::f16_limbs_rows(W.xq, B, C, limbs, g_s);
            k::experts_block_gu(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, B, Ly.eb[0], C, c.F, limbs, g_blk.sg,
                                g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_block_down(g_blk.blob, g_blk.n, g_blk.row, S, Ly.eb[0] + Ly.eb[1], C, c.F, W.h16, W.y32, g_s);
        } else if (Ly.ty[0] == k::kQ8_0 && Ly.ty[1] == k::kQ8_0 && Ly.ty[2] == k::kQ8_0 && C % 32 == 0 &&
                   c.F % 32 == 0) {
            uint16_t* limbs = (uint16_t*) W.gu32;
            k::f16_limbs_rows(W.xq, B, C, limbs, g_s);
            k::experts_block_gu_q8(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, B, Ly.eb[0], C, c.F, limbs, g_blk.sg,
                                   g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_block_down_q8(g_blk.blob, g_blk.n, g_blk.row, S, Ly.eb[0] + Ly.eb[1], C, c.F, W.h16, W.y32, g_s);
        } else {
            k::experts_gate_up_swiglu_g(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq,
                                        C, c.F, g_blk.sg, g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_down_g(g_blk.blob, g_blk.n, g_blk.row, S, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32,
                              g_s);
        }
        k::moe_combine_f32(W.y32, g_blk.inv, g_blk.wt, B, c.K, C, W.tmp, false, g_s);
        k::conv_slots(W.tmp, C, Vi.h_mlp, g_blk.slot_ids_d, Ly.sc_mlp, nullptr, 0, 0, B, C, W.r, C, W.h, C, g_s);
    }
    if (out_mode == OutMode::kNone) return;
    {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = W.h;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, B, C, 1e-6f, c.eps, outs, g_s);
        tile_rows(M.out_w, 0, c.n_rows, W.x16, B, W.logits, c.n_rows);
        if (out_mode == OutMode::kArgmax) {
            k::argmax_rows(W.logits, c.n_rows, B, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) B * 4, cudaMemcpyDeviceToHost, g_s));
        } else if (out_mode == OutMode::kCand) {
            // Also compute exact argmax before softcap so mixed greedy+sampled batches get exact greedy tokens.
            k::argmax_rows(W.logits, c.n_rows, B, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) B * 4, cudaMemcpyDeviceToHost, g_s));
            const size_t cs = 2 + 2 * (size_t) kCandCap;
            k::softcap(W.logits, (size_t) B * c.n_rows, c.logit_cap, g_s);
            for (int b = 0; b < B; ++b)
                k::cand_topk(W.logits + (size_t) b * c.n_rows, c.n_vocab, -c.logit_cap, c.logit_cap, kCandK, kCandCap,
                             W.cand_part, g_blk.cand_d + b * cs, g_s);
            CU(cudaMemcpyAsync(g_blk.cand_h, g_blk.cand_d, (size_t) B * cs * 4, cudaMemcpyDeviceToHost, g_s));
        } else {
            k::softcap(W.logits, (size_t) B * c.n_rows, c.logit_cap, g_s);
            for (int b = 0; b < B; ++b)
                CU(cudaMemcpyAsync(g_blk.logits_h + (size_t) b * c.n_vocab, W.logits + (size_t) b * c.n_rows,
                                   (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
        }
    }
}

void fast_slots(Model& M, const int* tok, const int* pos, const int* slot_ids, int B, OutMode out_mode,
                std::vector<float>& logits_out, std::vector<int>* argmax_out) {
    const Config& c = M.c;
    if (B < 1 || B > kMaxParallel) die("fast_slots: batch size out of range");
    if (!g_blk.ready) block_init(M);
    Work& W = dev_work(0);
    const size_t rb = (size_t) c.C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
    int max_pos = 0;
    for (int b = 0; b < B; ++b) {
        k::decode_host(M.embd_type, M.embd + (size_t) tok[b] * rb, c.C, g_blk.emb_h + (size_t) b * c.C);
        g_blk.pos_h[b] = pos[b];
        g_blk.slot_ids_h[b] = slot_ids[b];
        if (pos[b] > max_pos) max_pos = pos[b];
    }
    const int tier = max_pos >= 4096 ? 1 : 0;
    if (!g_graph) {
        fast_slots_launches(M, W, B, tier, out_mode);
    } else {
        FastGraph& G = g_mgraph[B][tier][(int) out_mode];
        if (!G.exec) {
            CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeGlobal));
            fast_slots_launches(M, W, B, tier, out_mode);
            CU(cudaStreamEndCapture(g_s, &G.graph));
            CU(cudaGraphInstantiate(&G.exec, G.graph, 0));
        }
        CU(cudaGraphLaunch(G.exec, g_s));
    }
    CU(cudaStreamSynchronize(g_s));
    if (out_mode == OutMode::kArgmax && argmax_out) {
        argmax_out->assign(W.argmax_h, W.argmax_h + B);
    } else if (out_mode == OutMode::kCand && argmax_out) {
        argmax_out->assign(W.argmax_h, W.argmax_h + B);
    } else if (out_mode == OutMode::kLogits) {
        logits_out.insert(logits_out.end(), g_blk.logits_h, g_blk.logits_h + (size_t) B * c.n_vocab);
    }
}


// ---- speculative decoding on the resident path: the drafter's tokens verified as one window (fast_block)

void embed_row(Model& M, int t, float* raw, float* out);

struct SampleCfg {   // temp <= 0: greedy
    double temp = 0, top_p = 1;
    int top_k = 0;
    std::mt19937_64* rng = nullptr;
};
// the serve loop's sampling distribution over candidates cd (logit, token): softmax(logit / temp) over the top_p
// mass of the min(top_k, kCandK) largest (ties: the lower token first) - pick_top's - as (token, probability)
std::vector<std::pair<int, double>> sample_dist(std::vector<std::pair<float, int>>& cd, const SampleCfg& sc) {
    const int kk = std::min((int) cd.size(), sc.top_k > 0 ? std::min(sc.top_k, kCandK) : kCandK);
    std::partial_sort(cd.begin(), cd.begin() + kk, cd.end(),
                      [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                          return a.first > b.first || (a.first == b.first && a.second < b.second);
                      });
    std::vector<double> pr(kk);
    double z = 0;
    for (int j = 0; j < kk; ++j) z += (pr[j] = std::exp((cd[j].first - cd[0].first) / sc.temp));
    double acc = 0;
    int keep = kk;
    for (int j = 0; j < kk; ++j) {
        acc += pr[j] / z;
        if (acc >= sc.top_p) {
            keep = j + 1;
            break;
        }
    }
    double zk = 0;
    for (int j = 0; j < keep; ++j) zk += pr[j];
    std::vector<std::pair<int, double>> out(keep);
    for (int j = 0; j < keep; ++j) out[j] = {cd[j].second, pr[j] / zk};
    return out;
}
int sample_from(const std::vector<std::pair<int, double>>& d, std::mt19937_64& rng, int skip = -1) {
    double z = 0;
    for (const auto& e : d)
        if (e.first != skip) z += e.second;
    if (z <= 0) return d[0].first;
    double u = std::uniform_real_distribution<double>(0, z)(rng);
    for (const auto& e : d) {
        if (e.first == skip) continue;
        u -= e.second;
        if (u <= 0) return e.first;
    }
    for (auto it = d.rbegin(); it != d.rend(); ++it)
        if (it->first != skip) return it->first;
    return d[0].first;
}

// When to draft and how wide (IK2_DRAFT_WIDTH the widest; IK2_DRAFT_ADAPT=0: always that wide): a step's expected
// tokens (1 - a^B) / (1 - a) - a the drafts' acceptance, each accepted given the one before it, from the recent
// steps - over its measured time, against a plain token's; a plain run drafts once in a while to look again.
struct SpecCtl {
    int wmax = 5;
    bool adapt = true;
    double c_plain = 7.8e-3, c[kBlockMax + 1] = {};
    double S = 1, F = 1;   // (the drafts accepted, the ones rejected: decayed counts)
    int plain_run = 0;
    int probe = getenv("IK2_DRAFT_PROBE") ? atoi(getenv("IK2_DRAFT_PROBE")) : 8;   // plain tokens before a look
    int probe_w = 4;
    double decay = getenv("IK2_DRAFT_DECAY") ? atof(getenv("IK2_DRAFT_DECAY")) : 0.85;
    uint64_t steps = 0, plain = 0, drafted = 0, accepted = 0;
    uint64_t hist[kBlockMax] = {};
    SpecCtl() {
        const double prior[kBlockMax + 1] = {0, 7.8e-3, 13.3e-3, 15.1e-3, 16.7e-3, 18.2e-3, 19.8e-3, 21.3e-3, 22.8e-3};
        for (int b = 0; b <= kBlockMax; ++b) c[b] = prior[b];
    }
    int choose(int room) {   // room: the widest a step may be (1: plain)
        const int bmax = std::min(wmax, room);
        if (bmax < 2) return 1;
        if (!adapt) return bmax;
        const double a = std::min(0.98, (S + 0.5) / (S + F + 1.0));
        int best = 1;
        double vb = 1.0 / c_plain;
        for (int b = 2; b <= bmax; ++b) {
            const double e = (1.0 - std::pow(a, b)) / (1.0 - a), v = e / c[b];
            if (v > vb) vb = v, best = b;
        }
        if (best == 1 && plain_run >= probe) best = std::min(probe_w, bmax);   // (a look at the acceptance again)
        return best;
    }
    void took_plain(double t) {
        c_plain = 0.9 * c_plain + 0.1 * t;
        ++plain, ++plain_run;
    }
    void took_spec(int B, int acc, double t) {
        c[B] = 0.8 * c[B] + 0.2 * t;
        S = decay * S + acc, F = decay * F + (acc < B - 1 ? 1 : 0);
        ++steps, drafted += B - 1, accepted += acc, ++hist[acc];
        plain_run = 0;
    }
};

// One speculative step: the anchor (the last chosen token, not run yet) at position P, B - 1 drafts after it, the B
// verified as one window.  next: the tokens chosen after the anchor - the accepted drafts and the target's own next
// token (the last: not run yet, the next step's anchor), cut after a stop token.  The anchor and next but its last
// are then in the cache, the convs' histories taken back to them and the drafter's context written for them.
void spec_step(Model& M, ik2::draft::Drafter* drafter, int anchor, int P, int B, const SampleCfg& sc,
               const std::vector<int>& stops, std::vector<int>& next, int slot = 0) {
    const Config& c = M.c;
    static float *raw = nullptr, *anchor_h = nullptr;
    if (!raw) raw = dalloc<float>(c.C), anchor_h = dalloc<float>(c.C);
    embed_row(M, anchor, raw, anchor_h);
    int dr[kBlockMax];
    ik2::draft::propose(drafter, anchor, anchor_h, P, nullptr, c.n_rows, c.n_vocab, dr, B - 1);
    int tk[kBlockMax];
    tk[0] = anchor;
    for (int j = 1; j < B; ++j) tk[j] = dr[j - 1];
    next.clear();
    std::vector<float> lo;
    if (sc.temp <= 0) {
        std::vector<int> g;
        fast_block(M, tk, B, P, OutMode::kArgmax, lo, &g, slot);
        int n = 0;
        while (n < B - 1 && dr[n] == g[n]) ++n;
        for (int j = 0; j < n; ++j) next.push_back(dr[j]);
        next.push_back(g[n]);
    } else {
        // the drafts are the drafter's argmax (a point mass): accept draft d with the target's probability of it,
        // else sample the target's distribution without d - the target's distribution exactly
        fast_block(M, tk, B, P, OutMode::kCand, lo, nullptr, slot);
        for (int j = 0; j < B; ++j) {
            std::vector<std::pair<float, int>> cd;
            if (!block_cands(M, j, cd)) {   // (more candidates than kept: the row's logits)
                std::vector<float> row((size_t) c.n_vocab);
                CU(cudaMemcpy(row.data(), dev_work(0).logits + (size_t) j * c.n_rows, (size_t) c.n_vocab * 4,
                              cudaMemcpyDeviceToHost));
                cd.resize(c.n_vocab);
                for (int v = 0; v < c.n_vocab; ++v) cd[v] = {row[v], v};
            }
            const auto dist = sample_dist(cd, sc);
            if (j == B - 1) {
                next.push_back(sample_from(dist, *sc.rng));
                break;
            }
            double pd = 0;
            for (const auto& e : dist)
                if (e.first == dr[j]) pd = e.second;
            if (std::uniform_real_distribution<double>(0, 1)(*sc.rng) < pd) {
                next.push_back(dr[j]);
            } else {
                next.push_back(sample_from(dist, *sc.rng, dr[j]));
                break;
            }
        }
    }
    for (size_t j = 0; j + 1 < next.size(); ++j)   // (a stop among the accepted: it is the last)
        if (std::find(stops.begin(), stops.end(), next[j]) != stops.end()) {
            next.resize(j + 1);
            break;
        }
    const int m = (int) next.size();   // (the anchor and next[0 .. m - 2] are kept: m positions)
    if (m < B) block_rollback(m, slot);
    ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, m, P);
    ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, m - 1);
}

// forward()'s graphs of a token's visits (IK2_LAYER_GRAPH), by visit
int g_layer_graph = 1;
struct LayerGraph {
    cudaGraphExec_t exec = nullptr;
    uint64_t key = 0;                 // what its launches point at (recorded again when it changes)
    int nb = 0, nb_pre = 0, n_bank = 0;
    const float* msg = nullptr;
};
std::vector<LayerGraph> g_lgraph;
long g_lgraph_built = 0;

void forward(Model& M, const int* tok, int T, int pos0, bool all_logits, OutMode out_mode, const std::string& dump,
             std::vector<float>& logits_out, std::vector<int>* argmax_out, double& t_exp, int slot = 0) {
    k::enable_grouped_tensor_products(allow_short_batch_products());
    struct FwdTime {
        double t0;
        int T;
        ~FwdTime() {
            if (T == 1) g_hp[2] += now() - t0, g_hp[3] += 1;
        }
    } fwd_time{now(), T};
    kvx_guard(pos0 + T);
    const Config& c = M.c;
    const int C = c.C;
    if (g_fast && T == 1 && dump.empty() && !g_prof && !g_rec && !g_trace && g_pop.empty() && g_img.at(pos0) < 0) {
        fast_token(M, tok[0], pos0, out_mode, logits_out, argmax_out, slot);
        return;
    }
    // the cache path's tokens as one graph each (IK2_TOKEN_GRAPH=0: as below)
    if (g_token_graph && T == 1 && slot == 0 && dump.empty() && !g_prof && !g_rec && !g_trace && g_pop.empty() &&
        g_img.at(pos0) < 0 && tg_init(M) && tg_token(M, tok[0], pos0, out_mode, logits_out, argmax_out))
        return;
    if (!g_tg.dirty) tg_release();   // (the reserve back to the cache, the copies done: another path uses it now)
    g_tg.dirty = true;   // (any other path may change the cache: the token graph's table is rebuilt before its next token)
    if (out_mode == OutMode::kCand) out_mode = OutMode::kLogits, g_cand.n = -1;   // (this path: the logits)
    use_dev(M.L[0].dev);
    Work* Wp = &dev_work(g_cur);
    ExpertCache* ECp = &dev_cache(g_cur);
#define W (*Wp)
#define EC (*ECp)
    // the embedding rows, normed (pinned host staging, no stream sync needed)
    {
        const size_t rb = (size_t) C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
        for (int t = 0; t < T; ++t)
            k::decode_host(M.embd_type, M.embd + (size_t) tok[t] * rb, C, W.emb_h + (size_t) t * C);
        CU(cudaMemcpyAsync(W.tmp, W.emb_h, (size_t) T * C * 4, cudaMemcpyHostToDevice, g_s));
        k::rms(W.tmp, M.embd_norm, T, C, c.eps, W.h, g_s);
        place_pictures(W.h, T, pos0, C, g_s);
        for (int t = 0; t < T; ++t) W.pos_h[t] = pos0 + t;
        CU(cudaMemcpyAsync(W.pos, W.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, g_s));
    }
    int nb = 0;
    const size_t TC = (size_t) T * C;
    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    auto dump_f = [&](const std::string& name, const float* d, size_t n) {
        if (dump.empty()) return;
        std::vector<float> h(n);
        CU(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
        FILE* f = std::fopen((dump + "/" + name + ".f32").c_str(), "wb");
        if (!f) die("cannot write in " + dump);
        std::fwrite(h.data(), 4, n, f);
        std::fclose(f);
    };

    int nb_pre = 0, n_bank = 0;   // (a looped core: the blocks before it, the states of the pass before's bank)
    // IK2_LAYER_GRAPH (1: on, the default): a token's visits each a recorded graph; 2: the same launches (the position
    // read on the device) one by one, to check the graphs against; 0: as before
    const bool layer_graph = g_layer_graph == 1 && T == 1 && dump.empty() && !g_prof && g_dev.size() == 1 && !g_tp &&
                             !g_ep && g_img.at(pos0) < 0;
    g_attn_at = g_layer_graph && T == 1 && dump.empty() && !g_prof && g_dev.size() == 1 && !g_tp && !g_ep;
    const bool pf_fwd = T > 1 && !g_fast && !dual() && g_overlap && !g_prof && g_dev.size() == 1 &&
                        (size_t) T * c.K >= (size_t) 8 * c.E;
    struct ScanGuard {
        ExpertCache* ec = nullptr;
        ~ScanGuard() { if (ec) ec->scan = false; }
    } scan_guard;
    if (pf_fwd) {
        EC.core0 = c.n_pass > 1 ? c.core0 : 0;
        EC.core1 = c.n_pass > 1 ? c.core1 : 0;
        EC.scan = !(getenv("IK2_SCAN") && !std::atoi(getenv("IK2_SCAN")));
        scan_guard.ec = &EC;
        if (!M.V.empty()) prefetch_layer(M, M.V[0].l, W, EC, T, nullptr, -1, 1);
    }
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = M.V[vis].l;   // (the layer: its weights, its experts in the cache; the state is the visit's)
        Layer& Ly = bind_visit(M, vis, slot);
        if (Ly.dev != g_cur) {   // the next GPU's layers: the stream and the block states go along
            const int from = g_cur;
            Work& F = dev_work(from);
            Work& Tn = dev_work(Ly.dev);
            CU(cudaStreamSynchronize(g_dev[from].s));
            CU(cudaMemcpyPeer(Tn.h, Ly.dev, F.h, from, TC * 4));
            for (int i = 0; i < nb; ++i)
                CU(cudaMemcpyPeer(Tn.blocks + (size_t) i * Tn.blk_ld * C, Ly.dev, F.blocks + (size_t) i * F.blk_ld * C,
                                  from, TC * 4));
            CU(cudaMemcpyPeer(Tn.pos, Ly.dev, F.pos, from, (size_t) T * 4));
            use_dev(Ly.dev);
            Wp = &dev_work(g_cur);
            ECp = &dev_cache(g_cur);
        }
        g_pf.start();
        // (Q8_0 experts too with IK2_CPU_Q8=1: the last layers of unsloth's UD-Q4_K_XL)
        const bool lane_q8 = g_cpu_q8 && Ly.ty[0] == k::kQ8_0 && Ly.ty[1] == k::kQ8_0 && Ly.ty[2] == k::kQ8_0;
        const bool cpu_lane = g_pool && g_overlap && !g_prof && T <= 8 &&
                              (lane_q8 || (Ly.ty[0] == k::kNVFP4 && Ly.ty[1] == k::kNVFP4 && Ly.ty[2] == k::kNVFP4));
        double& t_cpu = g_t_cpu_f[lane_q8 ? 1 : 0];
        const double t_up = lane_q8 ? g_t_up * (34.0 / 32.0) / (36.0 / 64.0) : g_t_up;   // (the blocks' bytes a value)
        const int S = T * c.K;
        const float* msg = nullptr;
        // the visit's launches up to its picks on the host: its attention, the MoE's input, the router
        auto visit_launches = [&]() {
        // A looped core.  Its first pass: the stream it is given is kept.  A later pass starts again from that stream
        // and the blocks before the core, and reads the pass before through messages: that pass's bank is the blocks
        // it added after its first (the first is the kept stream) and its final stream.
        if (c.n_pass > 1 && l == c.core0) {
            if (M.V[vis].pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, TC * 4, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, blk(i), TC * 4, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, W.h, TC * 4, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, TC * 4, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
            }
        }
        if (M.V[vis].pass > 0) {   // the layer's messages: q's, k's, v's, the MoE's
            k::ResStates st{};
            for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * TC;
            // (two queries a launch: the kernel takes at most three)
            k::attn_res(st, n_bank, Ly.lp_query, 2, T, C, 1e-6f, W.lp_msg, g_s);
            k::attn_res(st, n_bank, Ly.lp_query + (size_t) 2 * C, 2, T, C, 1e-6f, W.lp_msg + 2 * TC, g_s);
            msg = W.lp_msg;
        }
        // (the drafter's taps: the stream at the start of layers 5, 11, .., 41 - and of a looped model's visits 5, 23
        // and 41, its mtp_config's target_layer_ids)
        if (g_taps) {
            const int tap = draft_tap(c, l, vis);
            if (tap >= 0)
                CU(cudaMemcpyAsync(g_taps + (size_t) tap * g_taps_ld * C, W.h, TC * 4, cudaMemcpyDeviceToDevice, g_s));
        }
        run_layer_attn(M, Ly, l, T, pos0, W.h, W.pos, nb, 0, W.r, W, msg);
        dump_f("blk." + std::to_string(vis) + ".attn_out", W.r, TC);
        if (l % c.block == 0) ++nb;
        // the MoE
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {   // (its message gates the input before the norm)
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, W.xq, g_s);
                const k::LoopGate gt{W.xq, msg + (size_t) 3 * TC, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], W.xq};
                loop_gates_chunk(W, &gt, 1, T, C, c.rank, 1e-6f);
                k::rms_f16(W.xq, Ly.ffn_norm, T, C, c.eps, W.x16, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm;
                outs.y16[0] = W.x16;
                outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        g_pf.lap(g_pf.attn);
        gemm16(Ly.router16, c.E, C, W.x16, T, W.rlog, c.E);
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        k::route(W.rlog, Ly.probs_b, T, c.E, c.K, c.route_scale, rtop, rw, g_s);
        CU(cudaMemcpyAsync(W.route_h, W.route_d, (size_t) S * 8, cudaMemcpyDeviceToHost, g_s));
        if (cpu_lane) CU(cudaMemcpyAsync(W.x_h, W.xq, TC * 4, cudaMemcpyDeviceToHost, g_s));
        };
        if (layer_graph) {
            // A token's visit: its launches recorded once, then replayed as one graph - on this PC's driver a launch
            // of its own cost ~9 us, ~25 of them a visit.  Recorded again when what they point at changes.
            if (g_lgraph.size() < (size_t) c.n_visit) g_lgraph.resize(c.n_visit);
            LayerGraph& G = g_lgraph[vis];
            uint64_t key = 1469598103934665603ull;
            auto mix = [&](uint64_t v) { key = (key ^ v) * 1099511628211ull; };
            const void* ptrs[] = {W.h, W.r, W.tmp, W.blocks, W.xq, W.xk, W.xv, W.x16, W.xk16, W.xv16, W.qkv, W.q,
                                  W.kk, W.vv, W.rr, W.gate, W.sink, W.dyn, W.kconv, W.vconv, W.lg, W.o, W.pos,
                                  W.rlog, W.route_d, W.route_h, W.x_h, W.lp_pre, W.lp_bank, W.lp_msg, W.lp_in,
                                  W.lp_g, g_taps, Ly.kc, Ly.kc8, Ly.h_k, Ly.page_table};
            for (const void* p : ptrs) mix((uint64_t) (uintptr_t) p);
            mix(W.blk_ld), mix((uint64_t) slot), mix(g_rec), mix(cpu_lane), mix(nb), mix(nb_pre), mix(n_bank);
            if (!G.exec || G.key != key) {
                if (G.exec) {
                    CU(cudaStreamSynchronize(g_s));
                    CU(cudaGraphExecDestroy(G.exec));
                    G.exec = nullptr;
                }
                cudaGraph_t gr = nullptr;
                const auto nb0 = nb, nb_pre0 = nb_pre, n_bank0 = n_bank;
                const auto msg0 = msg;
                CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeRelaxed));
                visit_launches();
                CU(cudaStreamEndCapture(g_s, &gr));
                const cudaError_t ie = cudaGraphInstantiate(&G.exec, gr, 0);
                CU(cudaGraphDestroy(gr));
                if (ie == cudaErrorMemoryAllocation) {
                    // (no VRAM left for the graph - a 37,000-token prompt's K / V rows on an L4 with 5.0 GiB free,
                    // the token graph already off: this visit and every one after launched one by one)
                    cudaGetLastError();
                    G.exec = nullptr;
                    g_layer_graph = 0;
                    note("layer graphs: off (no VRAM to instantiate them): the visits run without them");
                    nb = nb0, nb_pre = nb_pre0, n_bank = n_bank0, msg = msg0;
                    visit_launches();
                } else {
                    CU(ie);
                    G.key = key, G.nb = nb, G.nb_pre = nb_pre, G.n_bank = n_bank, G.msg = msg;
                    ++g_lgraph_built;
                }
            } else {   // (the host's side of the launches: where they left the blocks' counts)
                nb = G.nb, nb_pre = G.nb_pre, n_bank = G.n_bank, msg = G.msg;
            }
            if (G.exec) CU(cudaGraphLaunch(G.exec, g_s));
        } else {
            visit_launches();
        }
        { const double ts0 = now(); CU(cudaStreamSynchronize(g_s)); if (T == 1) g_hp[0] += now() - ts0; }
        const int* top = W.route_h;
        const float* w = (const float*) (W.route_h + S);
        pop_count(l, top, S);
        g_pf.lap(g_pf.route);
        if (!dump.empty()) {   // the experts picked, [T][K] int32 (compare with the reference's blk.L.picks)
            FILE* f = std::fopen((dump + "/blk." + std::to_string(vis) + ".picks.i32").c_str(), "wb");
            if (f) std::fwrite(top, 4, (size_t) S, f), std::fclose(f);
        }
        if (g_trace) {
            const int hdr[3] = {l, T, c.K};
            std::fwrite(hdr, 4, 3, g_trace);
            std::fwrite(top, 4, S, g_trace);
        }
        if (g_tp && T == 1 && g_overlap && !g_prof) {   // tensor-parallel experts, one token
            const double te0 = now();
            const int F = c.F, Fd = F / 2, Cd = C / 2;
            CU(cudaEventRecord(g_ep_x, g_dev[0].s));
            const uint8_t* canon[2][16];
            // (1) each GPU: its halves in (hits run first), its half of h for every pick into tp_h (row = the pick)
            for (int d = 1; d >= 0; --d) {
                use_dev(d);
                Work& Wd = dev_work(d);
                ExpertCache& Ed = dev_cache(d);
                const uint64_t tick = ++Ed.tick;
                int ord[16], nhit = 0, nmis = 0, mis[16];
                for (int i = 0; i < S; ++i) {
                    bool missed = false;
                    canon[d][i] = Ed.get(Ly, l, top[i], tick, g_cs, &missed, true, false);
                    if (missed) mis[nmis++] = i;
                    else ord[nhit++] = i;
                }
                for (int j = 0; j < nmis; ++j) ord[nhit + j] = mis[j];
                CU(cudaEventRecord(g_ep_cp[d], g_cs));
                const int ps = Wd.pack_slot;
                Wd.pack_slot = (Wd.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = Wd.pack_h[ps];
                uint8_t* pk_d = Wd.pack_d[ps];
                const uint8_t* blob[16];
                int zeros[16] = {}, orow[16];
                float sgv[16], suv[16];
                for (int j = 0; j < S; ++j) {
                    const int i = ord[j], e = top[i];
                    blob[j] = canon[d][i], orow[j] = i;
                    sgv[j] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                    suv[j] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                }
                std::memcpy(pk, blob, S * sizeof(void*));
                std::memcpy(pk + 512, zeros, S * 4);
                std::memcpy(pk + 768, orow, S * 4);
                std::memcpy(pk + 1024, sgv, S * 4);
                std::memcpy(pk + 1280, suv, S * 4);
                std::memcpy(pk + 1536, canon[d], S * sizeof(void*));
                CU(cudaMemcpyAsync(pk_d, pk, 1600, cudaMemcpyHostToDevice, g_s));
                const auto* pb = (const uint8_t* const*) pk_d;
                const int* ptk = (const int*) (pk_d + 512);
                const int* por = (const int*) (pk_d + 768);
                const float* psg = (const float*) (pk_d + 1024);
                const float* psu = (const float*) (pk_d + 1280);
                if (d == 1) {
                    CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
                    CU(cudaMemcpyPeerAsync(Wd.xq, 1, dev_work(0).xq, 0, (size_t) C * 4, g_s));
                }
                size_t o, b0g;
                tp_part(Ly, d, 0, o, b0g);
                for (int part = 0; part < 2; ++part) {
                    const int p0 = part ? nhit : 0, m = part ? nmis : nhit;
                    if (part) CU(cudaStreamWaitEvent(g_s, g_ep_cp[d], 0));
                    if (!m) continue;
                    k::experts_gate_up_swiglu_rows(pb + p0, ptk + p0, m, Ly.ty[0], Ly.ty[1], b0g, Wd.xq, C, Fd,
                                                   psg + p0, psu + p0, c.gate_cap, c.up_cap, Wd.tp_h + (size_t) d * Fd,
                                                   por + p0, F, g_s);
                }
                CU(cudaEventRecord(g_tp_h[d], g_s));
                Wd.tp_pk = pk_d;
            }
            // (2) each GPU: the other's half of h in, its rows of down; GPU 1's rows to GPU 0, combined there
            for (int d = 1; d >= 0; --d) {
                use_dev(d);
                Work& Wd = dev_work(d);
                const Work& O = dev_work(1 - d);
                CU(cudaStreamWaitEvent(g_s, g_tp_h[1 - d], 0));
                CU(cudaMemcpy2DAsync(Wd.tp_h + (size_t) (1 - d) * Fd, (size_t) F * 2, O.tp_h + (size_t) (1 - d) * Fd,
                                     (size_t) F * 2, (size_t) Fd * 2, S, cudaMemcpyDefault, g_s));
                size_t o, b0g, b1u;
                tp_part(Ly, d, 0, o, b0g);
                tp_part(Ly, d, 1, o, b1u);
                k::experts_down((const uint8_t* const*) (Wd.tp_pk + 1536), S, Ly.ty[2], b0g + b1u, Wd.tp_h, Cd, F,
                                Wd.y32, g_s);
                if (d == 1) {
                    CU(cudaMemcpyPeerAsync(dev_work(0).y32 + (size_t) 8 * C, 0, Wd.y32, 1, (size_t) S * Cd * 4, g_s));
                    CU(cudaEventRecord(g_ep_done, g_s));
                }
            }
            CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
            {
                const int ps = W.pack_slot;
                W.pack_slot = (W.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = W.pack_h[ps];
                uint8_t* pk_d = W.pack_d[ps];
                int id[16];
                float wt[16];
                for (int i = 0; i < S; ++i) {
                    id[i] = i;
                    wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][top[i]]);
                }
                std::memcpy(pk + 768, id, S * 4);
                std::memcpy(pk + 1536, wt, S * 4);
                CU(cudaMemcpyAsync(pk_d + 768, pk + 768, 1024, cudaMemcpyHostToDevice, g_s));
                k::moe_combine_f32(W.y32, (const int*) (pk_d + 768), (const float*) (pk_d + 1536), 1, c.K, Cd, W.tmp,
                                   false, g_s);
                k::moe_combine_f32(W.y32 + (size_t) 8 * C, (const int*) (pk_d + 768), (const float*) (pk_d + 1536), 1,
                                   c.K, Cd, W.tmp + Cd, false, g_s);
            }
            t_exp += now() - te0;
            conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
            k::conv4_res(W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, W.r, W.h, g_s);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        if (g_ep && T == 1 && g_overlap && !g_prof) {
            const double te0 = now();
            const int F = c.F;
            int row_of[16], n_d[2] = {0, 0};
            const uint8_t* blob_d[2][16];
            float sg_d[2][16], su_d[2][16];
            int dev_of[16];
            for (int i = 0; i < S; ++i) dev_of[i] = ep_owner(l, top[i]);
            // GPU 1 first (it has the farther to go): x over, its picks (hits first, then the copied ones), y back
            CU(cudaEventRecord(g_ep_x, g_dev[0].s));
            for (int d = 1; d >= 0; --d) {
                use_dev(d);
                Work& Wd = dev_work(d);
                ExpertCache& Ed = dev_cache(d);
                const uint64_t tick = ++Ed.tick;
                int hit[16], mis[16], nhit = 0, nmis = 0;
                const uint8_t* where[16];
                for (int i = 0; i < S; ++i) {
                    if (dev_of[i] != d) continue;
                    bool missed = false;
                    where[i] = Ed.get(Ly, l, top[i], tick, g_cs, &missed, true, false);
                    (missed ? mis[nmis++] : hit[nhit++]) = i;
                }
                CU(cudaEventRecord(g_ep_cp[d], g_cs));
                int n = 0;
                for (int pass = 0; pass < 2; ++pass)
                    for (int j = 0; j < (pass ? nmis : nhit); ++j) {
                        const int i = pass ? mis[j] : hit[j], e = top[i];
                        blob_d[d][n] = where[i];
                        sg_d[d][n] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                        su_d[d][n] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                        row_of[i] = n++;
                    }
                n_d[d] = n;
                if (d == 1) CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
                if (!n) continue;
                const int ps = Wd.pack_slot;
                Wd.pack_slot = (Wd.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = Wd.pack_h[ps];
                uint8_t* pk_d = Wd.pack_d[ps];
                const int zeros[16] = {};
                std::memcpy(pk, blob_d[d], n * sizeof(void*));
                std::memcpy(pk + 512, zeros, n * 4);
                std::memcpy(pk + 1024, sg_d[d], n * 4);
                std::memcpy(pk + 1280, su_d[d], n * 4);
                CU(cudaMemcpyAsync(pk_d, pk, 1536, cudaMemcpyHostToDevice, g_s));
                const auto* pb = (const uint8_t* const*) pk_d;
                const int* ptk = (const int*) (pk_d + 512);
                const float* psg = (const float*) (pk_d + 1024);
                const float* psu = (const float*) (pk_d + 1280);
                if (d == 1) CU(cudaMemcpyPeerAsync(Wd.xq, 1, dev_work(0).xq, 0, (size_t) C * 4, g_s));
                for (int part = 0; part < 2; ++part) {
                    const int p0 = part ? nhit : 0, m = part ? nmis : nhit;
                    if (part) CU(cudaStreamWaitEvent(g_s, g_ep_cp[d], 0));
                    if (!m) continue;
                    k::experts_gate_up_swiglu(pb + p0, ptk + p0, m, Ly.ty[0], Ly.ty[1], Ly.eb[0], Wd.xq, C, F, psg + p0,
                                              psu + p0, c.gate_cap, c.up_cap, Wd.h16 + (size_t) p0 * F, g_s);
                    k::experts_down(pb + p0, m, Ly.ty[2], Ly.eb[0] + Ly.eb[1], Wd.h16 + (size_t) p0 * F, C, F,
                                    Wd.y32 + (size_t) p0 * C, g_s);
                }
                if (d == 1) {
                    CU(cudaMemcpyPeerAsync(dev_work(0).y32 + (size_t) 8 * C, 0, Wd.y32, 1, (size_t) n * C * 4, g_s));
                    CU(cudaEventRecord(g_ep_done, g_s));
                }
            }
            // on GPU 0 (current): the combine over both GPUs' rows (GPU 1's from row 8)
            if (n_d[1]) CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
            {
                const int ps = W.pack_slot;
                W.pack_slot = (W.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = W.pack_h[ps];
                uint8_t* pk_d = W.pack_d[ps];
                int id[16];
                float wt[16];
                for (int i = 0; i < S; ++i) {
                    id[i] = (dev_of[i] ? 8 : 0) + row_of[i];
                    wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][top[i]]);
                }
                std::memcpy(pk + 768, id, S * 4);
                std::memcpy(pk + 1536, wt, S * 4);
                CU(cudaMemcpyAsync(pk_d + 768, pk + 768, 1024, cudaMemcpyHostToDevice, g_s));
                k::moe_combine_f32(W.y32, (const int*) (pk_d + 768), (const float*) (pk_d + 1536), T, c.K, C, W.tmp,
                                   false, g_s);
            }
            t_exp += now() - te0;
            conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
            k::conv4_res(W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, W.r, W.h, g_s);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        if (g_fast && T > 1 && S <= W.rg_slots && !Ly.tab_h.empty()) {
            // Every expert in VRAM and a prompt of a few tokens (a chat turn): the experts straight over their
            // blocks, an expert's blocks read once for up to kGroupMax of the tokens that picked it.  (The GEMM path
            // below decodes a whole expert to FP16 for the two or three tokens it has: a 47-token prompt took 0.34 s.)
            const double te0 = now();
            const int GM = W.rg_groups;
            const size_t o_n = (size_t) GM * 8, o_tok = o_n + (size_t) GM * 4, o_row = o_tok + (size_t) GM * k::kGroupMax * 4,
                         o_sg = o_row + (size_t) GM * k::kGroupMax * 4, o_su = o_sg + (size_t) W.rg_slots * 4,
                         o_wt = o_su + (size_t) W.rg_slots * 4, o_id = o_wt + (size_t) W.rg_slots * 4;
            auto** gb = (const uint8_t**) W.rg_h;
            int *gn = (int*) (W.rg_h + o_n), *gtok = (int*) (W.rg_h + o_tok), *grow = (int*) (W.rg_h + o_row);
            float *sg = (float*) (W.rg_h + o_sg), *su = (float*) (W.rg_h + o_su), *wt = (float*) (W.rg_h + o_wt);
            int* id = (int*) (W.rg_h + o_id);
            if (++W.stamp == 0) {
                std::fill(W.seen_stamp.begin(), W.seen_stamp.end(), 0);
                std::fill(W.gi_stamp.begin(), W.gi_stamp.end(), 0);
                W.stamp = 1;
            }
            const uint32_t stp = W.stamp;
            int G = 0;
            for (int i = 0; i < S; ++i) {   // slot i (token i / K, one of its picks): row i of h16 and y32
                const int e = top[i];
                int g = W.gi_stamp[e] == stp ? W.gi_idx[e] : -1;
                if (g < 0 || gn[g] == k::kGroupMax) {   // the expert's first group, or its next
                    g = G++;
                    W.gi_stamp[e] = stp, W.gi_idx[e] = g;
                    gb[g] = Ly.tab_h[e], gn[g] = 0;
                }
                gtok[(size_t) g * k::kGroupMax + gn[g]] = i / c.K;
                grow[(size_t) g * k::kGroupMax + gn[g]] = i;
                ++gn[g];
                sg[i] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                su[i] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][e]);
                id[i] = i;
            }
            // (the stream was synchronised after the routing: the copy of the last layer's tables is done)
            CU(cudaMemcpyAsync(W.rg_d, W.rg_h, W.rg_bytes, cudaMemcpyHostToDevice, g_s));
            k::experts_gate_up_swiglu_g((const uint8_t* const*)W.rg_d, (const int*)(W.rg_d + o_n),
                                        (const int*)(W.rg_d + o_tok), (const int*)(W.rg_d + o_row), G, Ly.ty[0],
                                        Ly.ty[1], Ly.eb[0], W.xq, C, c.F, (const float*)(W.rg_d + o_sg),
                                        (const float*)(W.rg_d + o_su), c.gate_cap, c.up_cap, W.h16, g_s, W.x16);
            k::experts_down_g((const uint8_t* const*) W.rg_d, (const int*) (W.rg_d + o_n), (const int*) (W.rg_d + o_row),
                              G, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32, g_s);
            k::moe_combine_f32(W.y32, (const int*) (W.rg_d + o_id), (const float*) (W.rg_d + o_wt), T, c.K, C, W.tmp,
                               false, g_s);
            g_pf.lap(g_pf.experts);
            t_exp += now() - te0;
            conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
            k::conv4_res(W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, W.r, W.h, g_s);
            g_pf.lap(g_pf.rest);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        if (g_mv && S <= 64) {
            const double te0 = now();
            // the token path: each slot (token t's pick i) its expert's blob straight from the cache
            // The slots already in VRAM first, then the ones copied in now: the first group's experts run while the
            // second's blocks are on their way (the copies on a stream of their own).
            const uint8_t* blob[64];
            int tk[64], id[64];
            float sg[64], su[64], wt[64];
            const uint64_t tick = ++EC.tick;
            const cudaStream_t cst = g_overlap && !g_prof ? g_cs : g_s;
            const uint8_t* where[64];
            char late[64] = {};
            int slot_of[64];
            if (++W.stamp == 0) {
                std::fill(W.seen_stamp.begin(), W.seen_stamp.end(), 0);
                std::fill(W.gi_stamp.begin(), W.gi_stamp.end(), 0);
                W.stamp = 1;
            }
            const uint32_t stp = W.stamp;
            lazy_poll();
            double acc_up = 0, acc_cpu = 0;
            int urgent[64], lazy[64];
            int n_urgent = 0, n_lazy = 0;
            for (int i = 0; i < S; ++i) {
                const int e = top[i];
                if (W.seen_stamp[e] == stp) {   // a second token of this call on an expert missing in it
                    late[i] = W.seen_late[e];
                    where[i] = EC.has(l, e) ? EC.get(Ly, l, e, tick, cst, nullptr, false, false) : nullptr;
                    slot_of[i] = where[i] ? EC.last_handle : -1;
                    continue;
                }
                if (EC.has(l, e)) {
                    where[i] = EC.get(Ly, l, e, tick, cst, nullptr, false, false);
                    slot_of[i] = EC.last_handle;
                    if (EC.slot_sseq(EC.last_handle) > g_seq_done) {   // still arriving from a lazy copy
                        // (IK2_LAZY_CPU=1: the CPU computes it from host memory instead of the GPU waiting)
                        if (cpu_lane && g_lazy_cpu) late[i] = 2, acc_cpu += t_cpu;
                        else late[i] = 1;
                    }
                    continue;
                }
                // a miss: the CPU's or the link's, whichever is free first
                if (cpu_lane && acc_cpu + t_cpu <= acc_up + t_up) {
                    late[i] = 2, acc_cpu += t_cpu;
                    // (IK2_LAZY_MAX / IK2_LAZY_PER: at most that many lazy batches in flight and copies a call, so
                    //  a narrow link is not queued up with them; past either the expert is only computed)
                    const bool lazy_ok = g_cpu_lazy && (g_lazy_max <= 0 || (int) (g_seq_next - 1 - g_seq_done) < g_lazy_max) &&
                                         (g_lazy_per <= 0 || n_lazy < g_lazy_per);
                    if (lazy_ok) {   // a slot for its blocks, copied in afterwards
                        where[i] = EC.get(Ly, l, e, tick, cst, nullptr, false, false);
                        slot_of[i] = EC.last_handle;
                        lazy[n_lazy++] = i;
                    } else {            // no slot taken: nothing in VRAM is evicted for it
                        ++EC.misses;
                        where[i] = nullptr, slot_of[i] = -1;
                    }
                } else {
                    late[i] = 1, acc_up += t_up;
                    where[i] = EC.get(Ly, l, e, tick, cst, nullptr, false, false);
                    slot_of[i] = EC.last_handle;
                    urgent[n_urgent++] = i;
                }
                W.seen_stamp[e] = stp;
                W.seen_late[e] = late[i];
            }
            int nh = 0, nw = 0;
            for (int i = 0; i < S; ++i) nh += late[i] == 0, nw += late[i] == 1;
            for (int ui = 0; ui < n_urgent; ++ui) {
                const int i = urgent[ui];
                EC.copy_in(Ly, top[i], (uint8_t*) where[i], cst);
            }
            if (nw && cst != g_s) CU(cudaEventRecord(g_ev, g_cs));
            if (n_lazy > 0) {
                const uint64_t seq = g_seq_next++;
                if (seq > g_seq_done + kRing - 1) {   // the ring's entry is still an unfinished batch's
                    CU(cudaStreamSynchronize(g_cs));
                    if (g_ls) CU(cudaStreamSynchronize(g_ls));
                    g_seq_done = seq - 1;
                }
                const cudaStream_t lst = g_ls ? g_ls : g_cs;   // (IK2_LAZY_STREAM=1: a stream of their own)
                for (int li = 0; li < n_lazy; ++li) {
                    const int i = lazy[li];
                    EC.copy_in(Ly, top[i], (uint8_t*) where[i], lst);
                    EC.slot_sseq(slot_of[i]) = seq;
                }
                CU(cudaEventRecord(g_ring[seq % kRing], lst));
            }
            const int ps = W.pack_slot;
            W.pack_slot = (W.pack_slot + 1) % Work::kPackRing;
            uint8_t* pk = W.pack_h[ps];
            uint8_t* pk_d = W.pack_d[ps];
            float* yh = W.y_h[ps];
            int ph = 0, pm = nh, pc = nh + nw;
            ik2::cpu::ExpertJob jobs[64];
            const int n_jobs = S - nh - nw;
            const double tc0 = now();
            for (int i = 0; i < S; ++i) {
                const int e = top[i], p = late[i] == 2 ? pc++ : late[i] ? pm++ : ph++;
                blob[p] = where[i];
                tk[p] = i / c.K;
                id[i] = p;
                sg[p] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                su[p] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][e]);
                if (late[i] == 2) {
                    auto& J = jobs[p - nh - nw];
                    J.gate = Ly.host[0] + (size_t) e * Ly.stride[0];
                    J.up = Ly.host[1] + (size_t) e * Ly.stride[1];
                    J.down = Ly.host[2] + (size_t) e * Ly.stride[2];
                    J.x = W.x_h + (size_t) (i / c.K) * C;
                    J.sg = sg[p], J.su = su[p];
                    J.q8 = lane_q8;
                    J.y = yh + (size_t) (p - nh - nw) * C;
                    if (!g_lane_batch) ik2::cpu::post_expert(*g_pool, &J, C, c.F, c.gate_cap, c.up_cap);
                }
            }
            // (IK2_LANE_BATCH=1, the default: the call's experts as one batch of row chunks - pool.run_experts)
            if (g_lane_batch && n_jobs > 0) g_pool->run_experts(jobs, n_jobs, C, c.F, c.gate_cap, c.up_cap);
            g_n_cpu += n_jobs, g_n_wait += nw;
            // the groups: a part's (0: in VRAM, 1: waited for) slots by expert, each expert's blocks read once
            int ng[2] = {0, 0};
            const uint8_t* gb[64];
            int gn[64];
            int gtok[64 * k::kGroupMax];
            int grow[64 * k::kGroupMax];
            int G = 0;
            for (int part = 0; part < 2; ++part) {
                if (++W.stamp == 0) {
                    std::fill(W.seen_stamp.begin(), W.seen_stamp.end(), 0);
                    std::fill(W.gi_stamp.begin(), W.gi_stamp.end(), 0);
                    W.stamp = 1;
                }
                const uint32_t gstp = W.stamp;
                for (int i = 0; i < S; ++i) {
                    if (late[i] != part) continue;
                    const int e = top[i];
                    int g;
                    if (W.gi_stamp[e] != gstp) {
                        W.gi_stamp[e] = gstp;
                        g = G++;
                        W.gi_idx[e] = g;
                        gb[g] = where[i];
                        gn[g] = 0;
                        ++ng[part];
                    } else {
                        g = W.gi_idx[e];
                    }
                    gtok[(size_t) g * k::kGroupMax + gn[g]] = i / c.K;
                    grow[(size_t) g * k::kGroupMax + gn[g]] = id[i];
                    ++gn[g];
                }
            }
            g_pf.lap(g_pf.upload);
            // one copy of the tables from pinned memory: [64] pointers, then tok, inv, sg, su, wt [64] each
            std::memcpy(pk, blob, S * sizeof(void*));
            std::memcpy(pk + 512, tk, S * 4);
            std::memcpy(pk + 768, id, S * 4);
            std::memcpy(pk + 1024, sg, S * 4);
            std::memcpy(pk + 1280, su, S * 4);
            std::memcpy(pk + 1536, wt, S * 4);
            // ... and the groups: [64] pointers, n [64], tok [64][8], row [64][8]
            std::memcpy(pk + 1792, gb, G * sizeof(void*));
            std::memcpy(pk + 2304, gn, G * 4);
            std::memcpy(pk + 2560, gtok, (size_t) G * k::kGroupMax * 4);
            std::memcpy(pk + 4608, grow, (size_t) G * k::kGroupMax * 4);
            CU(cudaMemcpyAsync(pk_d, pk, 6656, cudaMemcpyHostToDevice, g_s));
            const auto* pgb = (const uint8_t* const*) (pk_d + 1792);
            const int* pgn = (const int*) (pk_d + 2304);
            const int* pgt = (const int*) (pk_d + 2560);
            const int* pgr = (const int*) (pk_d + 4608);
            const auto* pb = (const uint8_t* const*) pk_d;
            const int* ptk = (const int*) (pk_d + 512);
            const int* pid = (const int*) (pk_d + 768);
            const float* psg = (const float*) (pk_d + 1024);
            const float* psu = (const float*) (pk_d + 1280);
            const float* pwt = (const float*) (pk_d + 1536);
            const int F = c.F;
            // (one token: its NVFP4 experts on the tensor cores, as the resident path runs them; IK2_EXPERT_MMA=0: no)
            static const int exp_mma_c = getenv("IK2_EXPERT_MMA") ? atoi(getenv("IK2_EXPERT_MMA")) : 1;
            const bool tc = exp_mma_c && T == 1 && nh + nw > 0 && k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, F);
            if (tc) k::to_f16_limbs(W.xq, C, (uint16_t*) W.gu32, g_s);
            for (int part = 0; part < 2; ++part) {
                const int p0 = part ? nh : 0, n = part ? nw : nh;
                if (part && cst != g_s) CU(cudaStreamWaitEvent(g_s, g_ev, 0));
                if (!n) continue;
                if (tc) {
                    k::experts_gate_up_swiglu_mma(pb + p0, n, Ly.eb[0], (const uint16_t*) W.gu32, C, F, psg + p0,
                                                  psu + p0, c.gate_cap, c.up_cap, W.h16 + (size_t) p0 * F, g_s);
                    k::experts_down_mma(pb + p0, n, Ly.eb[0] + Ly.eb[1], W.h16 + (size_t) p0 * F, C, F,
                                        W.y32 + (size_t) p0 * C, g_s);
                    continue;
                }
                if (g_group && g_group_exp && T > 1) {
                    const int g0 = part ? ng[0] : 0, gc = ng[part];
                    k::experts_gate_up_swiglu_g(pgb + g0, pgn + g0, pgt + (size_t) g0 * k::kGroupMax,
                                                pgr + (size_t) g0 * k::kGroupMax, gc, Ly.ty[0], Ly.ty[1], Ly.eb[0],
                                                W.xq, C, F, psg, psu, c.gate_cap, c.up_cap, W.h16, g_s);
                    k::experts_down_g(pgb + g0, pgn + g0, pgr + (size_t) g0 * k::kGroupMax, gc, Ly.ty[2],
                                      Ly.eb[0] + Ly.eb[1], W.h16, C, F, W.y32, g_s);
                    continue;
                }
                k::experts_gate_up_swiglu(pb + p0, ptk + p0, n, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq, C, F, psg + p0,
                                          psu + p0, c.gate_cap, c.up_cap, W.h16 + (size_t) p0 * F, g_s);
                k::experts_down(pb + p0, n, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16 + (size_t) p0 * F, C, F,
                                W.y32 + (size_t) p0 * C, g_s);
            }
            if (n_jobs > 0) {
                { const double tw0 = now(); g_pool->wait(); if (T == 1) g_hp[1] += now() - tw0; }
                g_cpu_busy += now() - tc0, ++g_cpu_batches;
                t_cpu = 0.9 * t_cpu + 0.1 * (now() - tc0) / n_jobs;
                CU(cudaMemcpyAsync(W.y32 + (size_t) (nh + nw) * C, yh, (size_t) n_jobs * C * 4, cudaMemcpyHostToDevice,
                                   g_s));
            }
            k::moe_combine_f32(W.y32, pid, pwt, T, c.K, C, W.tmp, false, g_s);
            g_pf.lap(g_pf.experts);
            t_exp += now() - te0;
            conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
            k::conv4_res(W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, W.r, W.h, g_s);
            g_pf.lap(g_pf.rest);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        run_prefill_moe(M, Ly, l, T, W.x16, top, w, W.r, W.h, W, EC, t_exp);
        if (pf_fwd && vis + 1 < c.n_visit) prefetch_layer(M, M.V[vis + 1].l, W, EC, T, nullptr, -1, 1);
        g_pf.lap(g_pf.rest);
        dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
    }
    run_head(M, T, all_logits, out_mode, nb, W.h, W, logits_out, argmax_out);
#undef W
#undef EC
}

// Layer-major super-chunk prefill (single GPU, no dump, no drafter):
// A long prompt in fewer passes: the prefill scratch for a pass of T tokens (~256 KB a token) is lent by the expert
// cache (ExpertCache::lend), which a long prefill streams through anyway, and given back afterwards - so the passes
// can be as long as the cache allows without the decode's cache being smaller (IK2_BORROW=0: off).
struct BigScratch {
    int pool = -1, T_sup = 0;
    size_t blk_ld = 0;
    float *h = nullptr, *r = nullptr, *tmp = nullptr, *blocks = nullptr, *gu32 = nullptr, *qkv = nullptr,
          *y32 = nullptr, *sg = nullptr, *su = nullptr, *wt = nullptr, *wtr = nullptr, *rlog = nullptr;
    uint16_t *xq16_sup = nullptr, *ex16 = nullptr, *h16 = nullptr;
    int *pos = nullptr, *route_d = nullptr, *gidx = nullptr, *inv = nullptr;
    float* lg = nullptr;
    uint16_t* lg16 = nullptr;
    size_t lg_cap = 0;
};
// the scratch of a T-token pass, carved from base (or only its size, base null)
size_t big_carve(const Config& c, int T, size_t gu32_have, size_t lg_want, size_t lg_have, Work* W, uint8_t* base) {
    const size_t C = c.C, F = c.F, S = (size_t) T * c.K, nblk = c.n_layer / c.block + 1;
    const size_t Tr = std::max<size_t>(64, T);
    size_t off = 0;
    auto take = [&](size_t bytes) {
        uint8_t* p = base ? base + off : nullptr;
        off += (bytes + 255) / 256 * 256;
        return p;
    };
    float* h = (float*) take(T * C * 4);
    float* r = (float*) take(T * C * 4);
    float* tmp = (float*) take(T * C * 4);
    float* blocks = (float*) take(nblk * T * C * 4);
    uint16_t* xq = (uint16_t*) take(T * C * 2);
    int* pos = (int*) take((size_t) T * 4);
    float* rlog = (float*) take((size_t) T * c.E * 4);
    int* route = (int*) take(S * 8);
    uint16_t* ex16 = (uint16_t*) take(T * C * 2);
    uint16_t* h16 = (uint16_t*) take(Tr * F * 2);
    const bool new_gu = (size_t) T * 2 * F * 4 > gu32_have;
    float* gu32 = new_gu ? (float*) take((size_t) T * 2 * F * 4) : nullptr;
    float* y32 = (float*) take(Tr * C * 4);
    float* sg = (float*) take(S * 4);
    float* su = (float*) take(S * 4);
    float* wt = (float*) take(S * 4);
    float* wtr = (float*) take(S * 4);
    int* gidx = (int*) take(S * 4);
    int* inv = (int*) take(S * 4);
    // the attention's logits and probabilities, room for kAttnRows queries at the prompt's end (lg_want of each)
    const bool new_lg = lg_want > lg_have;
    float* lg = new_lg ? (float*) take(lg_want * 4) : nullptr;
    uint16_t* lg16 = new_lg ? (uint16_t*) take(lg_want * 2) : nullptr;
    if (W && base) {
        W->h = h, W->r = r, W->tmp = tmp, W->blocks = blocks, W->xq16_sup = xq, W->pos = pos, W->rlog = rlog;
        W->route_d = route, W->ex16 = ex16, W->h16 = h16, W->y32 = y32;
        W->sg = sg, W->su = su, W->wt = wt, W->wtr = wtr, W->gidx = gidx, W->inv = inv;
        if (new_gu) W->gu32 = gu32, W->qkv = gu32, W->lg16 = (uint16_t*) gu32;
        if (new_lg) W->lg = lg, W->lg16 = lg16, W->lg_cap = lg_want;
        W->blk_ld = (size_t) T;
        W->T_sup = T;
    }
    return off;
}
// Tokens a pass for a prompt of n new tokens: W.T_sup, or more with a lent scratch (then big_end gives it back).
int big_begin(const Model& M, Work& W, ExpertCache& EC, int n, int ctx_end, BigScratch& bs) {
    bs.pool = -1;
    if (W.T_sup <= 0 || dual() || (getenv("IK2_BORROW") && !std::atoi(getenv("IK2_BORROW")))) return W.T_sup;
    const Config& c = M.c;
    // the attention's scratch for 256 queries against the whole context: few, large GEMMs (the default ~400 MB left
    // room for only ~20 queries a step at 100k tokens) - also lent for a short prompt at the end of a long context
    const size_t lg_want = (g_flash && !g_kv_fp8 && c.D == 128) ? 0 : (size_t) c.H * 256 * (size_t) ctx_end;
    const bool long_ctx = lg_want > W.lg_cap;
    if (n <= W.T_sup && !long_ctx) return W.T_sup;
    int p = -1;
    size_t most = 0;
    for (size_t i = 0; i < EC.pools.size(); ++i) {
        const size_t b = (size_t) EC.pools[i].n_active * EC.pools[i].slot_bytes;
        if (b > most) most = b, p = (int) i;
    }
    if (p < 0) return W.T_sup;
    const auto& P = EC.pools[p];
    const int k_max = P.n_active - (2 * c.E + 80);   // (prefetch_layer still needs two layers' slots)
    if (k_max <= 0) return W.T_sup;
    const size_t avail = (size_t) k_max * P.slot_bytes;
    const size_t lg_bytes = long_ctx ? (lg_want * 4 + 255) / 256 * 256 + lg_want * 2 + 256 : 0;
    if (lg_bytes >= avail) return W.T_sup;
    int T = W.T_sup;
    if (n > W.T_sup) {
        const size_t per_tok = big_carve(c, 1 << 14, W.gu32_bytes, 0, 0, nullptr, nullptr) >> 14;
        const int T_cap = (int) std::min<size_t>((size_t) W.T_host, (avail - lg_bytes) / (per_tok + 1));
        if (T_cap > W.T_sup) {
            const int passes = (n + T_cap - 1) / T_cap;
            T = (n + passes - 1) / passes;
            while (T > W.T_sup && big_carve(c, T, W.gu32_bytes, lg_want, W.lg_cap, nullptr, nullptr) > avail) T -= 256;
            if (T < W.T_sup) T = W.T_sup;
        }
    }
    if (T == W.T_sup && !long_ctx) return W.T_sup;
    const size_t bytes = T > W.T_sup ? big_carve(c, T, W.gu32_bytes, lg_want, W.lg_cap, nullptr, nullptr) : lg_bytes;
    const int k = (int) ((bytes + P.slot_bytes - 1) / P.slot_bytes);
    CU(cudaStreamSynchronize(g_cs));
    if (g_ls) CU(cudaStreamSynchronize(g_ls));
    CU(cudaStreamSynchronize(g_s));
    g_seq_done = g_seq_next - 1;
    uint8_t* base = EC.lend(p, k);
    if (!base) return W.T_sup;
    bs.h = W.h, bs.r = W.r, bs.tmp = W.tmp, bs.blocks = W.blocks, bs.gu32 = W.gu32, bs.qkv = W.qkv, bs.y32 = W.y32;
    bs.sg = W.sg, bs.su = W.su, bs.wt = W.wt, bs.wtr = W.wtr, bs.rlog = W.rlog, bs.xq16_sup = W.xq16_sup;
    bs.ex16 = W.ex16, bs.h16 = W.h16, bs.pos = W.pos, bs.route_d = W.route_d, bs.gidx = W.gidx, bs.inv = W.inv;
    bs.blk_ld = W.blk_ld, bs.T_sup = W.T_sup;
    bs.lg = W.lg, bs.lg16 = W.lg16, bs.lg_cap = W.lg_cap;
    if (T > W.T_sup) {
        big_carve(c, T, W.gu32_bytes, lg_want, W.lg_cap, &W, base);
    } else {   // only the attention's scratch
        W.lg = (float*) base;
        W.lg16 = (uint16_t*) (base + (lg_want * 4 + 255) / 256 * 256);
        W.lg_cap = lg_want;
    }
    bs.pool = p;
    return T;
}
void big_end(Work& W, ExpertCache& EC, BigScratch& bs) {
    if (bs.pool < 0) return;
    CU(cudaStreamSynchronize(g_cs));
    CU(cudaStreamSynchronize(g_s));
    W.h = bs.h, W.r = bs.r, W.tmp = bs.tmp, W.blocks = bs.blocks, W.gu32 = bs.gu32, W.qkv = bs.qkv, W.y32 = bs.y32;
    W.sg = bs.sg, W.su = bs.su, W.wt = bs.wt, W.wtr = bs.wtr, W.rlog = bs.rlog, W.xq16_sup = bs.xq16_sup;
    W.ex16 = bs.ex16, W.h16 = bs.h16, W.pos = bs.pos, W.route_d = bs.route_d, W.gidx = bs.gidx, W.inv = bs.inv;
    W.blk_ld = bs.blk_ld, W.T_sup = bs.T_sup;
    W.lg = bs.lg, W.lg16 = bs.lg16, W.lg_cap = bs.lg_cap;
    EC.give_back(bs.pool);
    bs.pool = -1;
}

// ---- A prompt in bigger chunks on forward()'s path (a looped model's prompts, which forward_prefill_sup does not
// take): the chunk's scratch lent by the expert cache.  Every expert not in VRAM streams in once a chunk, so with
// 512-token chunks a 5,500-token prompt moved ~260 GB over PCIe (234 tok/s on an RTX 5070 Laptop, 8 GB); 2048-token
// chunks move a quarter of it (608 tok/s).  A static 2048-token scratch takes ~0.5 GB from the decode's cache for
// good (at 64K: 657 slots to 511, 36 to 32 tok/s), so the cache lends it for the prompt and has it back afterwards,
// as big_begin does for forward_prefill_sup.  IK2_LEND_CHUNK: the lent chunk's tokens (default 4096, 0: off).
// 4096 on the RTX 5070 Laptop (8 GB, Lumo's settings, 131K context): a 5,500-token prompt in 2 chunks of 2,750 instead
// of 3 of 1,834 - 52.7 GiB copied instead of 77.8, 522 -> 700 tok/s - for 37 of the decode cache's 763 slots (the
// sliding layers' rings, sized for the chunk).  8192 took 112 slots and the chunk did not fit: 3 chunks again.
int g_lend_chunk = 4096;
struct ChunkLend {
    int pool = -1, Tm = 0;
    size_t gu32_bytes = 0, blk_ld = 0;
    std::vector<std::pair<void**, void*>> saved;
};
// The scratch of a Tm-token chunk, as the work buffers' set-up sizes it (T_sup 0, one GPU): its bytes, and with base
// the buffers pointed into it (the old pointers kept in saved).
// gu32_have: the bytes of the gu32 the work buffers already have - where the chunk needs no more, it keeps that one
// (its lg16 share, (lg_cap + 1) / 2 floats - lg_cap is 64M floats at least - is 128 MiB, a chunk's whole gu32 up to
// ~3,800 tokens: on a 4 GB card about half of what the cache can lend, so a lent chunk there came out under 512).
size_t chunk_carve(const Config& c, size_t lg_cap, int Tm_, Work* W, uint8_t* base,
                   std::vector<std::pair<void**, void*>>* saved, size_t* gu32_bytes, size_t gu32_have = 0) {
    const size_t C = c.C, HD = (size_t) c.H * c.D, KD = (size_t) c.KV * c.D, F = c.F, E = c.E;
    const size_t Tm = Tm_, S = Tm * c.K, T64 = std::max<size_t>(64, Tm);
    size_t off = 0;
    auto take = [&](auto*& field, size_t bytes) {
        if (W && base) {
            saved->push_back({(void**) &field, (void*) field});
            field = (std::remove_reference_t<decltype(field)>) (base + off);
        }
        off += (bytes + 255) / 256 * 256;
    };
    Work dummy;
    Work& w = W ? *W : dummy;
    take(w.h, Tm * C * 4), take(w.r, Tm * C * 4), take(w.tmp, Tm * C * 4);
    take(w.xq, Tm * C * 4), take(w.xk, Tm * C * 4);   // (res and a: read nowhere, so not carved - 5% of a token's)
    take(w.xv, Tm * C * 4);
    take(w.q, Tm * HD * 4), take(w.gate, Tm * HD * 4), take(w.o, Tm * HD * 4);
    take(w.kk, Tm * KD * 4), take(w.vv, Tm * KD * 4), take(w.kconv, Tm * KD * 4), take(w.vconv, Tm * KD * 4);
    take(w.rr, Tm * c.H * c.d_rel * 4), take(w.sink, Tm * c.H * 4);
    take(w.dyn, 2 * Tm * c.KV * 4 * 4);
    take(w.blocks, (size_t) (c.n_layer / c.block + 1) * Tm * C * 4);
    take(w.x16, Tm * std::max(C, HD) * 2), take(w.xk16, Tm * C * 2), take(w.xv16, Tm * C * 2);
    take(w.pos, Tm * 4);
    take(w.rlog, Tm * E * 4), take(w.route_d, S * 2 * 4);
    take(w.ex16, Tm * C * 2);
    take(w.h16, T64 * F * 2);
    // chunk_lend_begin only runs on the cache path where Ly.tab_h is empty (batch_prefill never runs), so gu32 only
    // needs one expert's Tm * 2 * F (not S * 2 * F), plus the QKV and attention-prob aliases.
    const size_t gub = 4 * std::max({Tm * std::max<size_t>(2 * HD + 2 * KD + (size_t) c.H * c.d_rel + c.H,
                                                           (2 * HD + (size_t) c.H * c.d_rel + c.H) + 2 * (KD + (size_t) c.KV * 4)),
                                     Tm * 2 * F, (lg_cap + 1) / 2});
    const bool own_gu = gub > gu32_have;
    if (own_gu) take(w.gu32, gub);
    if (own_gu && W && base) {   // (qkv and lg16 share gu32, as the set-up has them)
        saved->push_back({(void**) &w.qkv, (void*) w.qkv});
        saved->push_back({(void**) &w.lg16, (void*) w.lg16});
        w.qkv = w.gu32, w.lg16 = (uint16_t*) w.gu32;
        *gu32_bytes = gub;
    }
    take(w.y32, T64 * C * 4);
    take(w.wtr, S * 4), take(w.sg, S * 4), take(w.su, S * 4), take(w.wt, S * 4);
    take(w.gidx, S * 4), take(w.inv, S * 4);
    take(w.blob, S * sizeof(void*)), take(w.tok, S * 4);
    take(w.argmax_d, Tm * 4);
    if (c.n_pass > 1) {
        const size_t n_core = c.core1 - c.core0;
        take(w.lp_pre, Tm * C * 4);
        take(w.lp_bank, (n_core / c.block) * Tm * C * 4);
        take(w.lp_msg, 4 * Tm * C * 4);
        take(w.lp_in, 3 * Tm * C * 4);
        take(w.lp_g, 3 * Tm * (2 * (size_t) c.rank + 2) * 4);
        take(w.lp_a, 3 * Tm * (size_t) c.rank * 4);
        take(w.lp_f, 2 * Tm * C * 4);
    }
    return off;
}
// The chunk a prompt of n new tokens runs in: W.Tm, or a bigger one with a lent scratch (chunk_lend_end gives it back).
int chunk_lend_begin(const Model& M, Work& W, ExpertCache& EC, int n, ChunkLend& cl) {
    cl.pool = -1;
    if (g_lend_chunk <= W.Tm || n <= W.Tm || W.T_sup > 0 || dual() || g_taps || W.T_host < g_lend_chunk) return W.Tm;
    const Config& c = M.c;
    // The chunk from k_max of pool q's slots: the passes even (5,500 tokens as 3 of 1,834, not 2048 + 2048 + 1,404 -
    // the same streaming, less scratch), as big as the slots hold.
    auto fit = [&](int q, int k_max) {
        if (k_max <= 0) return W.Tm;
        const size_t avail = (size_t) k_max * EC.pools[q].slot_bytes;
        int T = std::min(g_lend_chunk, n);
        const int passes = (n + T - 1) / T;
        T = (n + passes - 1) / passes;
        while (T > W.Tm && chunk_carve(c, W.lg_cap, T, nullptr, nullptr, nullptr, nullptr, W.gu32_bytes) > avail)
            T -= 128;
        if (T <= W.Tm) return W.Tm;
        const int pn = (n + T - 1) / T;   // (shrunk to fit: the same passes evened again, less scratch lent)
        return std::max((n + pn - 1) / pn, W.Tm);
    };
    // The pool that lends the biggest chunk while keeping two layers' slots and 80 (prefetch_layer's need); or, where
    // none can, one layer's and 16 (the load's least, ExpertCache::init) - that pool's passes then without
    // prefetch_layer (it stands down below its need), as on such a card they ran anyway.  An NVIDIA L4 as a 6 GB card
    // (pools of 269 and 144 slots, E 128) kept 336 and lent none: 5,500 tokens in 11 passes of 512, 259 GiB copied,
    // 201 tok/s.  A pool that holds every expert of its layers lends nothing: its scratch would evict experts the
    // prompt then copies in again, pass after pass (where --chunk 4096 does not fit beside them, main).
    // Keeping prefetch_layer's slots only while that costs no pass: every pass streams the experts not in VRAM again,
    // which prefetch_layer's overlap does not make up for.  An NVIDIA L4 with 5.6 GiB free (509 slots) kept 293 and
    // lent a chunk of 574 tokens: 10 passes, 231 GiB copied, 224 tok/s - with 5.3 GiB free (436 slots, too few to
    // keep 288) it kept 147 and lent 1,598: 99 GiB, 467 tok/s.
    // Last, a pool too small to keep anything a prompt's passes would find again (5.0 GiB free on an L4: 150 slots kept,
    // chunks of 550 tokens, 10 passes, 217 tok/s; a 4 GB card: 128 slots, no lent chunk at all) keeps only what its
    // layers' experts need to stream through in groups (run_prefill_moe's grouped path: two groups of 12, one copied in
    // while the other computes) and lends the rest, as the original engine reads a prompt in big chunks whatever its
    // cache: at 5.0 GiB free ~170 slots more, chunks of ~2,000 tokens instead of 550 (estimated from chunk_carve).  Only where that saves a quarter of the passes or more: a pool that keeps prefetch_layer's
    // slots holds experts the next pass finds (the 8 GB laptop's 37K prompt: 22% fewer bytes copied, #17), which a
    // pass or two fewer would not make up for.  IK2_LEND_KEEP: that least (0: off).
    static const int small_keep = getenv("IK2_LEND_KEEP") ? std::max(0, std::atoi(getenv("IK2_LEND_KEEP")))
                                                          : Work::kMissBatch + 2;
    int p = -1, T = W.Tm;
    for (const int keep : {2 * c.E + 32, c.E + 16, small_keep}) {
        const bool small = keep == small_keep && keep < c.E + 16;
        if (keep <= 0 || (keep == small_keep && !small)) continue;
        int pk = -1, Tk = W.Tm;
        for (size_t i = 0; i < EC.pools.size(); ++i) {
            if (EC.pools[i].n_active >= EC.pools[i].n_layers * c.E) continue;
            const int t = fit((int) i, EC.pools[i].n_active - keep);
            if (t > Tk) Tk = t, pk = (int) i;
        }
        if (pk < 0) continue;
        const int pass_k = (n + Tk - 1) / Tk, pass = (n + T - 1) / T;   // (T: W.Tm while none was found)
        if (small ? pass_k * 4 <= pass * 3 : (p < 0 || pass_k < pass)) p = pk, T = Tk;
    }
    if (p < 0) return W.Tm;
    const auto& P = EC.pools[p];
    const size_t bytes = chunk_carve(c, W.lg_cap, T, nullptr, nullptr, nullptr, nullptr, W.gu32_bytes);
    const int k = (int) ((bytes + P.slot_bytes - 1) / P.slot_bytes);
    CU(cudaStreamSynchronize(g_cs));
    if (g_ls) CU(cudaStreamSynchronize(g_ls));
    CU(cudaStreamSynchronize(g_s));
    g_seq_done = g_seq_next - 1;
    if (!g_tg.dirty) tg_release();   // (the token graph's reserve back in the cache first: it may sit in the lent slots)
    g_tg.dirty = true;
    uint8_t* base = EC.lend(p, k);
    if (!base) return W.Tm;
    cl.saved.clear();
    cl.Tm = W.Tm, cl.gu32_bytes = W.gu32_bytes, cl.blk_ld = W.blk_ld;
    chunk_carve(c, W.lg_cap, T, &W, base, &cl.saved, &W.gu32_bytes, W.gu32_bytes);
    W.Tm = T, W.blk_ld = (size_t) T;
    cl.pool = p;
    return T;
}
void chunk_lend_end(Work& W, ExpertCache& EC, ChunkLend& cl) {
    if (cl.pool < 0) return;
    CU(cudaStreamSynchronize(g_cs));
    if (g_ls) CU(cudaStreamSynchronize(g_ls));
    CU(cudaStreamSynchronize(g_s));
    for (auto it = cl.saved.rbegin(); it != cl.saved.rend(); ++it) *it->first = it->second;
    W.Tm = cl.Tm, W.gu32_bytes = cl.gu32_bytes, W.blk_ld = cl.blk_ld;
    EC.give_back(cl.pool);
    cl.pool = -1;
}

// Sweeps each layer once across up to W.T_sup tokens (sub-chunked attention for KV/attention scratch, then one combined MoE pass).
void forward_prefill_sup(Model& M, const int* tok, int T, int pos0, int sub_chunk, OutMode out_mode,
                         std::vector<float>& logits_out, std::vector<int>* argmax_out, double& t_exp, int slot = 0) {
    kvx_guard(pos0 + T);
    const Config& c = M.c;
    const int C = c.C;
    use_dev(M.L[0].dev);
    Work& W = dev_work(g_cur);
    ExpertCache& EC = dev_cache(g_cur);

    // Embed and norm all T tokens in sub-chunks of <= W.Tm
    {
        const size_t rb = (size_t) C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
        for (int off = 0; off < T; off += W.Tm) {
            const int ts = std::min(W.Tm, T - off);
            for (int t = 0; t < ts; ++t)
                k::decode_host(M.embd_type, M.embd + (size_t) tok[off + t] * rb, C, W.emb_h + (size_t) t * C);
            CU(cudaMemcpyAsync(W.tmp, W.emb_h, (size_t) ts * C * 4, cudaMemcpyHostToDevice, g_s));
            k::rms(W.tmp, M.embd_norm, ts, C, c.eps, W.h + (size_t) off * C, g_s);
            place_pictures(W.h + (size_t) off * C, ts, pos0 + off, C, g_s);
            if (off + ts < T) CU(cudaStreamSynchronize(g_s));   // (W.emb_h reused on next iteration)
        }
        for (int t = 0; t < T; ++t) W.pos_h[t] = pos0 + t;
        CU(cudaMemcpyAsync(W.pos, W.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, g_s));
    }

    // (enough tokens that a layer uses most of its experts; below, the misses copied after the routing cost less than
    // prefetching experts that turn out unused - a 119-token turn took 3.4 s with 2E, 1.9 s without)
    const bool pf = (size_t) T * c.K >= (size_t) 8 * c.E;
    EC.scan = pf && !(getenv("IK2_SCAN") && !std::atoi(getenv("IK2_SCAN")));
    if (dual()) dev_cache(1).scan = EC.scan;
    // (under EP each GPU prefetches the experts it owns, by GPU 0's picks so far)
    // One layer ahead: two or three layers in flight cost more than they hide - their slots squeeze the cache (2x RTX
    // PRO 6000, a 21.8k prompt: copies 244 -> 328 GiB, 8.05 -> 9.73 s); the next layer's prefetch issued before this
    // layer's routing round trip instead of after its experts are queued was slower too
    const int depth = 1;
    auto prefetch = [&](int ll, int ahead) {
        if (!dual()) {
            prefetch_layer(M, ll, W, EC, T, nullptr, -1, ahead);
            return;
        }
        use_dev(1);
        prefetch_layer(M, ll, dev_work(1), dev_cache(1), T, &W, g_tp ? -1 : 1, ahead);
        use_dev(0);
        prefetch_layer(M, ll, W, EC, T, nullptr, g_tp ? -1 : 0, ahead);
    };
    if (pf)
        for (int ll = 0; ll < depth; ++ll) prefetch(ll, ll + 1);
    int nb = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {   // (no loop here: a looped model's prompts go through forward())
        const int l = M.V[vis].l;
        Layer& Ly = bind_visit(M, vis, slot);
        g_pf.start();
        for (int off = 0; off < T; off += sub_chunk) {
            const int ts = std::min(sub_chunk, T - off);
            run_layer_attn(M, Ly, l, ts, pos0 + off, W.h + (size_t) off * C, W.pos + off, nb, off,
                           W.r + (size_t) off * C, W);
        }
        if (l % c.block == 0) ++nb;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = W.blocks + (size_t) i * W.blk_ld * C;
            st.st[nb] = W.r;
            k::RmsOuts outs{};
            outs.w[0] = Ly.ffn_norm;
            outs.y16[0] = W.xq16_sup;
            k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
        }
        g_pf.lap(g_pf.attn);
        gemm16(Ly.router16, c.E, C, W.xq16_sup, T, W.rlog, c.E);
        const int S = T * c.K;
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        k::route(W.rlog, Ly.probs_b, T, c.E, c.K, c.route_scale, rtop, rw, g_s);
        CU(cudaMemcpyAsync(W.route_h, W.route_d, (size_t) S * 8, cudaMemcpyDeviceToHost, g_s));
        CU(cudaStreamSynchronize(g_s));
        const int* top_h = W.route_h;
        const float* w_h = (const float*) (W.route_h + S);
        pop_count(l, top_h, S);
        g_pf.lap(g_pf.route);
        if (g_trace) {
            const int hdr[3] = {l, T, c.K};
            std::fwrite(hdr, 4, 3, g_trace);
            std::fwrite(top_h, 4, S, g_trace);
        }
        run_prefill_moe(M, Ly, l, T, W.xq16_sup, top_h, w_h, W.r, W.h, W, EC, t_exp);
        if (pf) prefetch(l + depth, depth);
        g_pf.lap(g_pf.rest);
    }
    EC.scan = false;
    if (dual()) dev_cache(1).scan = false;

    if (out_mode != OutMode::kNone) {
        g_pf.start();
        const int last = T - 1;
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = W.blocks + ((size_t) i * W.blk_ld + last) * C;
        st.st[nb] = W.h + (size_t) last * C;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm;
        outs.y16[0] = W.x16;
        outs.y32[0] = g_dense_q8 ? W.xq : nullptr;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, 1, C, 1e-6f, c.eps, outs, g_s);
        matmul(M.out_w, W.xq, W.x16, 1, W.logits, c.n_rows);
        if (out_mode == OutMode::kArgmax) {
            argmax_out->resize(1);
            k::argmax_sum(W.logits, nullptr, nullptr, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, 4, cudaMemcpyDeviceToHost, g_s));
            CU(cudaStreamSynchronize(g_s));
            (*argmax_out)[0] = W.argmax_h[0];
        } else {
            k::softcap(W.logits, (size_t) c.n_rows, c.logit_cap, g_s);
            const size_t at = logits_out.size();
            logits_out.resize(at + (size_t) c.n_vocab);
            CU(cudaMemcpyAsync(logits_out.data() + at, W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
            CU(cudaStreamSynchronize(g_s));
        }
        g_pf.lap(g_pf.rest);
    } else {
        CU(cudaStreamSynchronize(g_s));
    }
}

// every short conv's history as after the first n of the verify window's tokens
void rollback(Model& M, int n, int slot = 0) {
    const int C = M.c.C, KD = M.c.KV * M.c.D;
    for (int vis = 0; vis < (int) M.V.size(); ++vis) {
        Layer& Ly = bind_visit(M, vis, slot);
        float* hist[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
        const int cc[4] = {KD, KD, C, C};
        for (int i = 0; i < 4; ++i) k::conv_hist_after(Ly.rec_old[i], Ly.rec_x[i], n, cc[i], hist[i], g_s);
    }
}

// Cold prefill sweeps all experts. Keep its physical GPU allocation until an
// actual deep decode needs the room, then change the backing of the pools. The
// GPU pointer tables themselves are stable, including inside captured graphs.
constexpr int kPlacementInterval = 8192;
int tier_depth = 0;
std::map<uint8_t*, bool> tier_host_groups;

void replace_expert_pools(Model& M, bool managed) {
    ExpertCache& ec = dev_cache(0);
    CU(cudaStreamSynchronize(g_s));
    CU(cudaStreamSynchronize(g_cs));
    if (!managed) {
        // Give back the global pages first so regular cudaMalloc has room.
        const size_t row_bytes = (size_t)M.c.KV * M.c.D * (g_kv_fp8 ? 1 : 2);
        for (auto& v : M.V) {
            if (M.L[v.l].sliding) continue;
            const size_t bytes = (size_t)std::min(tier_depth, v.kv_cap) * row_bytes;
            if (!bytes) continue;
            CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)v.kc8 : (void*)v.kc, bytes, cudaCpuDeviceId, g_s));
            CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)v.vc8 : (void*)v.vc, bytes, cudaCpuDeviceId, g_s));
        }
        CU(cudaStreamSynchronize(g_s));
    }
    for (auto& pool : ec.pools) {
        const size_t bytes = (size_t)pool.n_slots * pool.slot_bytes;
        CU(cudaFree(pool.data));
        if (managed)
            CU(cudaMallocManaged(&pool.data, bytes));
        else
            pool.data = dalloc<uint8_t>(bytes);
        for (int i = 0; i < pool.n_slots; ++i) {
            const int owner = pool.owner[i];
            if (owner < 0) continue;
            const int l = owner / M.c.E, e = owner % M.c.E;
            const Layer& ly = M.L[l];
            auto* dst = pool.data + (size_t)i * pool.slot_bytes;
            if (managed) {
                // First touch on the CPU. Copy only the serialized tensor bytes.
                for (int part = 0; part < 3; ++part) {
                    std::memcpy(dst, ly.host[part] + (size_t)e * ly.stride[part], ly.eb[part]);
                    dst += ly.eb[part];
                }
            } else
                ec.copy_in(ly, e, dst, g_cs);
        }
        if (managed) CU(cudaMemAdvise(pool.data, bytes, cudaMemAdviseSetAccessedBy, 0));
    }
    CU(cudaStreamSynchronize(g_cs));
    for (int l = 0; l < M.c.n_layer; ++l) {
        Layer& ly = M.L[l];
        const auto& pool = ec.pools[ec.layer_pool[l]];
        for (int e = 0; e < M.c.E; ++e) {
            const int slot = ec.loc[(size_t)l * M.c.E + e];
            ly.tab_h[e] = pool.data + (size_t)slot * pool.slot_bytes;
        }
        CU(cudaMemcpy(ly.tab_blob, ly.tab_h.data(), ly.tab_h.size() * sizeof(void*), cudaMemcpyHostToDevice));
    }
    if (!managed) place_tails(false);
    tier_host_groups.clear();
    tier_active = managed;
}

// For deep decode, eight full K/V visits can be many times larger than the
// routed weights read in one step. Keep the live K/V on the GPU and move the
// least used expert ranges to host memory. The graph keeps the same pointers.
void place_decode(Model& M, int depth) {
    if (!g_managed_experts || !g_fast) return;
    Work& W = dev_work(0);
    ExpertCache& ec = dev_cache(0);
    const int elements = M.c.KV * M.c.D;
    const int token_bytes = elements * (g_kv_fp8 ? 1 : 2);
    size_t live = 0;
    for (const auto& v : M.V) {
        if (!M.L[v.l].sliding) live += (size_t)2 * std::min(v.kv_cap, depth + kPlacementInterval) * token_bytes;
    }
    if (live > g_kv_room + parked_bytes && parked_bytes) place_tails(true);
    const size_t room = g_kv_room + (tails_parked ? parked_bytes : 0);
    const size_t need = live > room ? live - room : 0;
    struct Group {
        uint8_t* ptr;
        size_t bytes;
        double score;
    };
    prepare_host_experts(M, need, depth);
    if (!need) {
        if (tier_active) replace_expert_pools(M, false);
        return;
    }
    const bool just_converted = !tier_active;
    if (just_converted) replace_expert_pools(M, true);
    tier_depth = depth;
    std::vector<Group> groups;
    for (auto& pool : ec.pools) {
        // These slot sizes end on half an OS page. Two slots have disjoint
        // page ranges, and preserve more of the routing profile than large groups.
        const int span = pool.slot_bytes % 4096 == 0 ? 1 : 4096 / std::gcd(pool.slot_bytes, size_t(4096));
        for (int i = 0; i < pool.n_slots; i += span) {
            const int n = std::min(span, pool.n_slots - i);
            uint64_t score = 0;
            for (int j = 0; j < n; ++j) {
                const int idx = pool.owner[i + j];
                if (idx < 0) continue;
                const int l = idx / M.c.E;
                if (!host_plan.active.empty() && host_plan.active[l]) continue;
                if (!host_plan.active.empty()) ++score;
                score += W.use.empty() ? ((l >= M.c.core0 && l < M.c.core1) ? M.c.n_pass : 1) : W.use[idx];
            }
            groups.push_back({pool.data + i * pool.slot_bytes, n * pool.slot_bytes, (double)score / n});
        }
    }
    std::stable_sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) { return a.score < b.score; });
    size_t cold = 0;
    for (auto& group : groups) {
        const bool host = cold < need;
        if (host) cold += group.bytes;
        if (!just_converted && (tier_host_groups.count(group.ptr) != 0) == host) continue;
        const int loc = host ? cudaCpuDeviceId : 0;
        CU(cudaMemAdvise(group.ptr, group.bytes, cudaMemAdviseSetPreferredLocation, loc));
        CU(cudaMemPrefetchAsync(group.ptr, group.bytes, loc, g_s));
        if (host)
            tier_host_groups[group.ptr] = true;
        else
            tier_host_groups.erase(group.ptr);
    }
    if (stage_cold) {
        std::vector<uint8_t> flags(M.c.E);
        for (int l = 0; l < M.c.n_layer; ++l) {
            auto& ly = M.L[l];
            auto& pool = ec.pools[ec.layer_pool[l]];
            const size_t span = 4096 / std::gcd(pool.slot_bytes, size_t(4096));
            for (int e = 0; e < M.c.E; ++e) {
                const size_t slot = ec.loc[(size_t)l * M.c.E + e];
                flags[e] = tier_host_groups.count(pool.data + (slot / span) * span * pool.slot_bytes) != 0;
            }
            CU(cudaMemcpy(ly.tier_cold, flags.data(), flags.size(), cudaMemcpyHostToDevice));
        }
    }
    if (cold) {
        for (auto& v : M.V) {
            if (M.L[v.l].sliding) continue;
            const size_t bytes = (size_t)std::min(depth, v.kv_cap) * token_bytes;
            if (!bytes) continue;
            CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)v.kc8 : (void*)v.kc, bytes, 0, g_s));
            CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)v.vc8 : (void*)v.vc, bytes, 0, g_s));
        }
    }
    CU(cudaStreamSynchronize(g_s));
    std::fprintf(stderr, "decode placement: depth %d, %.2f GiB of expert weights on host\n", depth,
                 cold / 1073741824.0);
}

// A repeated suffix proposes tokens already present earlier in this request. Every proposed
// token is checked against the full target; the first mismatch supplies the next anchor.
int suffix_window = 0;
struct SuffixStats {
    int forwards = 0;
    int inputs = 0;
    int offered = 0;
    int accepted = 0;
};
using RowSampler = std::function<int(const float*)>;
int verify_suffix(Model& M, const std::vector<int>& hist, int anchor, int remaining, const std::vector<int>& stops,
                  std::vector<int>& next, double& t_exp, SuffixStats& stats, const RowSampler& sample = {}) {
    constexpr int match = 12;
    const int end = (int)hist.size();
    if (!g_fast || !suffix_window || remaining < match || end < 2 * match) return 0;
    int src = end - match;
    const int floor = std::max(match - 1, end - 65536);
    for (; src >= floor; --src) {
        if (hist[src] == anchor &&
            std::equal(hist.begin() + src - match + 1, hist.begin() + src, hist.end() - match + 1))
            break;
    }
    if (src < floor) return 0;
    int matched = match;
    while (matched < suffix_window && src >= matched && hist[src - matched] == hist[end - matched])
        ++matched;
    const int n = std::min({suffix_window, remaining, end - src, 2 * matched - 8});
    if (n < match) return 0;
    std::vector<float> logits;
    std::vector<int> predicted;
    ++stats.forwards;
    stats.offered += n - 1;
    g_rec = true;
    forward(M, hist.data() + src, n, end, true, sample ? OutMode::kLogits : OutMode::kArgmax, std::string(), logits,
            &predicted, t_exp);
    g_rec = false;
    // Sample from the target once per committed next token. No random numbers
    // are consumed for positions beyond a rejected proposal.
    for (int i = 0; i < n; ++i) {
        const int picked = sample ? sample(logits.data() + (size_t)i * M.c.n_vocab) : predicted[i];
        next.push_back(picked);
        if (i + 1 == n || picked != hist[src + i + 1]) break;
        ++stats.accepted;
        if (std::find(stops.begin(), stops.end(), picked) != stops.end()) break;
    }
    const int used = (int)next.size();
    stats.inputs += used;
    if (used < n) rollback(M, used);
    return used;
}

// the embedding row of token t, normed as the model's input, into out (device [C])
void embed_row(Model& M, int t, float* raw, float* out) {
    const int C = M.c.C;
    float* e = dev_work(M.L[0].dev).emb_h;
    const size_t rb = (size_t) C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
    k::decode_host(M.embd_type, M.embd + (size_t) t * rb, C, e);
    CU(cudaMemcpyAsync(raw, e, (size_t) C * 4, cudaMemcpyHostToDevice, g_s));
    k::rms(raw, M.embd_norm, 1, C, M.c.eps, out, g_s);
}

}  // namespace

int main(int argc, char** argv) {
    // Every CUDA kernel loaded when the context is created, before the expert cache takes the free VRAM (as
    // generate.cpp does).  With CUDA's default lazy loading, a kernel first used mid-prompt found no VRAM left for its
    // code, and ik2::k::check aborted the engine (0xC0000409): "ik2::k::conv4_hist: launch failed: out of memory" at
    // the first prompt pass with a 96K context on an 8 GB card, and the same abort under run_prefill_moe with a
    // desktop that had grown.
    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) {
#if defined(_WIN32)
        _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#else
        setenv("CUDA_MODULE_LOADING", "EAGER", 0);
#endif
    }
#ifndef MAYA_USE_HIP
    // A kernel's local memory (its spilled registers, its stack) is otherwise given for its launch and taken back after
    // it, so a launch needs VRAM again every time: with the expert cache following the GPU's free memory and a 128K
    // context backed to its last row, a prompt's last pass found none ("ik2::k::decode_f16_q8: launch failed: out of
    // memory", 0xC0000409 at 127K of a 128K prompt).  Kept once given (every GPU's primary context, before it is made),
    // the cache sizes itself around it and no launch allocates.
    {
        int nd = 0;
        if (cudaGetDeviceCount(&nd) == cudaSuccess)
#ifndef STRATA_USE_HIP
            for (int d = 0; d < nd; ++d) cudaInitDevice(d, cudaDeviceLmemResizeToMax, 0);
#else
            (void) nd;   // (HIP has no cudaInitDevice; its local memory is not resized per launch)
#endif
        cudaGetLastError();
    }
    // IK2_BALLAST_MIB (tests): that much of GPU 0's VRAM taken at the start and kept, so a big card acts as a smaller
    // one (a 24 GB L4 with 16384 as an 8 GB card) - for plug and play's choices and the cache path on any machine
    if (const char* bm = std::getenv("IK2_BALLAST_MIB"); bm && std::atoll(bm) > 0) {
        void* ballast = nullptr;
        if (cudaMalloc(&ballast, (size_t) std::atoll(bm) << 20) != cudaSuccess) {
            std::fprintf(stderr, "maya-ik2: IK2_BALLAST_MIB=%s: not that much VRAM\n", bm);
            return 1;
        }
        std::printf("IK2_BALLAST_MIB: %s MiB of GPU 0 taken for the run\n", bm);
    }
#endif
    std::string model, toks, dump, draft_path;
    int gen = 16, chunk = 2048, ctx = 262144, threads = 8, n_gpu = 1;
    int kv_chunk = 0;   // (the tokens a chunk the sliding layers' KV rings hold beside their window: chunk, or a lent one)
    bool serve = false, serve_maya = true;   // (--serve: Maya's engine protocol; --serve-ik2: the @-line one)
    std::vector<int> eos_ids;                 // --eos a,b: the tokens a request ends at (Maya's protocol)
    double cache_gb = 60;
    bool chunk_set = false, threads_set = false;   // (given on the command line: plug and play leaves them alone)
    int image_token = 200054;   // --image-token: Inkling 2's <|unused_200054|>, the template's placeholder of a picture
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value of " + a);
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--tokens") {   // (--tokens @FILE: the ids from a file - a long prompt passes a shell's limit)
            toks = next();
            if (!toks.empty() && toks[0] == '@') {
                std::ifstream in(toks.substr(1));
                toks.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
                while (!toks.empty() && std::isspace((unsigned char) toks.back())) toks.pop_back();
            }
        }
        else if (a == "--gen") gen = std::atoi(next().c_str());
        else if (a == "--chunk") chunk = std::atoi(next().c_str()), chunk_set = true;
        else if (a == "--ctx" || a == "--max-context") ctx = std::atoi(next().c_str());   // (--max-context: serve/server.py's name)
        else if (a == "--cache-gb") cache_gb = std::atof(next().c_str());
        else if (a == "--threads") threads = std::atoi(next().c_str()), threads_set = true;
        else if (a == "--gpus") n_gpu = std::atoi(next().c_str());
        else if (a == "--parallel") {
            g_parallel = std::atoi(next().c_str());
            if (g_parallel < 1 || g_parallel > kMaxParallel)
                die("--parallel must be between 1 and " + std::to_string(kMaxParallel));
        }
        else if (a == "--draft") draft_path = next();
        else if (a == "--serve") serve = true;
        else if (a == "--serve-ik2") serve = true, serve_maya = false;
        else if (a == "--eos") {
            const std::string v = next();
            for (const char* p = v.c_str(); *p;) {
                eos_ids.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
        }
        else if (a == "--image-token") image_token = std::atoi(next().c_str());
        else if (a == "--dump") dump = next();
        else die("unknown argument " + a);
    }
    g_prof = getenv("IK2_PROF") && std::atoi(getenv("IK2_PROF"));
    g_flash = !(getenv("IK2_FLASH") && !std::atoi(getenv("IK2_FLASH")));
    g_mv = !getenv("IK2_MV") || std::atoi(getenv("IK2_MV"));
    if (getenv("IK2_LAYER_GRAPH")) g_layer_graph = std::atoi(getenv("IK2_LAYER_GRAPH"));
    if (getenv("IK2_TOKEN_GRAPH")) g_token_graph = std::atoi(getenv("IK2_TOKEN_GRAPH"));
    g_group = !getenv("IK2_GROUP") || std::atoi(getenv("IK2_GROUP"));
    if (getenv("IK2_GROUP")) {
        const int v = std::atoi(getenv("IK2_GROUP"));
        g_group_exp = v == 1 || v >= 3, g_group_attn = v >= 2;
    }
    g_dense_q8 = getenv("IK2_DENSE") && std::string(getenv("IK2_DENSE")) == "q8";
    if (getenv("IK2_KV")) {
        const std::string kv = getenv("IK2_KV");
        if (kv == "f16" || kv == "fp16") g_kv_fp8 = false;
        else if (kv == "fp8" || kv == "e4m3") g_kv_fp8 = true;
        else die("unknown IK2_KV=" + kv + " (expected fp8 or f16)");
    }
    if (getenv("IK2_TRACE") && *getenv("IK2_TRACE")) {
        g_trace = std::fopen(getenv("IK2_TRACE"), "wb");
        if (!g_trace) die(std::string("cannot write ") + getenv("IK2_TRACE"));
    }
    g_serve_note = serve && serve_maya;
    if (model.empty() || (toks.empty() && !serve))
        die("usage: maya-ik2 --model FIRST.gguf (--tokens 1,2,3 [--gen N] | --serve) [--chunk 2048] [--ctx N] ...");
    std::vector<int> prompt;
    for (const char* p = toks.c_str(); *p;) {
        prompt.push_back(std::atoi(p));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    const double t_start = now();
    Shards S(model);
    Model M;
    Config& c = M.c;
    // (unsloth's files since 2026-11-23 are written as llama.cpp master writes them: general.architecture inkling2_loop,
    //  a layer's arrays where PR #32187 writes a visit's, and the loop's own key and tensor names - the same weights.
    //  Read as upstream's aafa3f9f reads them; the earlier files, under Old_Support/ in unsloth's repo, as before)
    const auto* arch = S.get("general.architecture");
    const bool ml = arch && arch->s == "inkling2_loop";
    const std::string a = ml ? "inkling2_loop." : "inkling2.";
    // a key under PR #32187's name, else under llama.cpp master's; a value master writes a visit (an array of equal
    // values) read as one
    auto key = [&](const char* k1, const char* k2 = nullptr) -> double {
        const auto* v = S.get(a + k1);
        if (!v && k2) v = S.get(a + k2);
        if (!v) die(std::string("no key ") + a + k1);
        return v->items.empty() ? v->num() : v->items[0].num();
    };
    c.n_visit = (int) key("block_count");
    c.C = (int) key("embedding_length");
    c.H = (int) key("attention.head_count");
    c.KV = (int) key("attention.head_count_kv");
    c.D = (int) key("attention.key_length");
    c.E = (int) key("expert_count");
    c.K = (int) key("expert_used_count");
    c.F = (int) key("expert_feed_forward_length");
    c.window = (int) key("attention.sliding_window");
    c.d_rel = (int) key("d_rel", "attention.relative_length");
    c.extent = (int) key("rel_extent", "attention.relative_extent");
    c.extent_swa = S.get(a + "rel_extent_swa") ? (int) key("rel_extent_swa") : c.window;   // (master: the window)
    c.block = (int) key("attn_res.block_size");
    c.n_vocab = (int) key("unpadded_vocab_size", "vocab_size_unpadded");
    c.eps = (float) key("attention.layer_norm_rms_epsilon");
    c.route_scale = (float) key("expert_weights_scale");
    c.qk_clip = (float) key("qk_clip_threshold", "attention.qk_clip");
    c.rel_clip = (float) key("rel_clip_threshold", "attention.relative_clip");
    c.alpha = (float) key("log_scaling_alpha", "attention.log_scale_alpha");
    c.n_floor = (float) key("log_scaling_n_floor", "attention.log_scale_floor");
    c.gate_cap = (float) key("mlp_gate_softcap", "activation.situ_beta");
    c.up_cap = (float) key("mlp_up_softcap", "activation.situ_linear_beta");
    c.logit_cap = (float) key("final_logit_softcapping");
    // the loop (Inkling-2-Mini): block_count counts the layer visits, the core's layers once a pass
    if (S.get(a + "num_loops") || S.get(a + "loop.count")) c.n_pass = (int) key("num_loops", "loop.count");
    if (c.n_pass > 1) {
        c.core0 = (int) key("loop.core_start", "loop.start"), c.core1 = (int) key("loop.core_end", "loop.end"),
        c.rank = (int) key("loop.gate_rank");
        if (ml) {   // (master's block_count counts the file's layers, not a token's visits; a loop that varies has other weights a pass)
            if (S.get(a + "loop.varying") && S.get(a + "loop.varying")->num() != 0)
                die("the looped core varies from pass to pass (loop.varying): not read");
            c.n_visit += (c.n_pass - 1) * (c.core1 - c.core0);
        }
        if (c.core0 <= 0 || c.core1 <= c.core0 || c.core0 % c.block || (c.core1 - c.core0) % c.block || c.rank <= 0)
            die("the looped core must start after the first block and span whole blocks");
    }
    const int n_core = c.core1 - c.core0;
    c.n_layer = c.n_visit - (c.n_pass - 1) * n_core;
    {   // the pattern is a visit's; a layer's is its first visit's (the same in every pass)
        const auto* sp = S.get(a + "attention.sliding_window_pattern");
        const bool by_layer = ml && sp && (int) sp->items.size() == c.n_layer;   // (master's array is a layer's)
        if (!sp || (!by_layer && (int) sp->items.size() != c.n_visit)) die("sliding_window_pattern");
        for (int l = 0; l < c.n_layer; ++l)
            c.sliding.push_back(sp->items[by_layer ? l : (l < c.core1 ? l : l + (c.n_pass - 1) * n_core)].u != 0);
    }
    // (a row of an expert is whole blocks of its type: checked per tensor below; 64 covers NVFP4 and Q8_0)
    if (c.D != 128 || c.H % c.KV || c.C % 64 || c.F % 64) die("unexpected shapes");
    const int n_sliding = (int) std::count(c.sliding.begin(), c.sliding.end(), true);
    // Plug and play (IK2_AUTO=0: off).  A card that cannot hold every expert even with no context (Inkling-2-Mini's
    // 14.7 GiB on an 8, 12 or 16 GB card) takes the expert cache path; what an 8 GB laptop needed set by hand there -
    // docs/inkling2-mini/ik2-mini-8gb.json, Lumo's launcher - the engine now sets itself, each only where it was left
    // unset, so a launcher passes the model and the context and nothing else:
    //   IK2_DENSE=q8        the dense weights as their Q8_0 blocks: half an FP16 copy, ~1.1 GiB more for the cache
    //   IK2_ROOM_MIB=auto   256 MiB left free beside a cache that follows the GPU's free memory (2 GiB before)
    //   IK2_KV=fp8          where an FP16 K / V cache at this context would take more than a quarter of the free VRAM
    //   --chunk 512         a static scratch of 512 tokens (a long prompt's bigger chunks are lent: IK2_LEND_CHUNK)
    //   IK2_GATE_TILE=64    a token's loop gates in 64-thread tiles
    // and where the CPU has the lane's kernels, the CPU lane takes the misses a copy would stall the GPU for (with it
    // the token path is one CUDA graph a token):
    //   IK2_CPU=1 IK2_CPU_Q8=1 IK2_LAZY_CPU=1 IK2_LAZY_MAX=2 IK2_LAZY_PER=1, and IK2_UP_MS=5 where the host -> GPU link
    //   measures under 40 GB/s (all but PCIe 5.0 x16: a miss's copy then costs the GPU more than the CPU's sums).
    // The link's peak is not the bar: an RTX 5070 Laptop measured 23.5 GB/s for a 64 MiB copy, but its experts move
    // at 8-11 GB/s in use, and without the lane it decoded 21.6 tok/s against 34 with it.
    // Everywhere: --threads the physical cores where there are fewer than 8 (8, as before, otherwise: the lane is
    // memory bound), IK2_BATCH_PREFILL=1 and IK2_Q8_UNROLL=1 (the same sums, fewer launches / a kernel specialized
    // for the model's widths).  A card that holds every expert is left as it was; one that holds them with an FP8
    // K / V cache gets IK2_KV=fp8 alone.  Off Windows the cache path also gets IK2_KV_GROW=1 (Windows' default).
    if (!(getenv("IK2_AUTO") && !std::atoi(getenv("IK2_AUTO")))) {
        std::string set;
        auto def = [&](const char* k, const char* v) {
            if (env_default(k, v)) set += std::string(set.empty() ? "" : " ") + k + "=" + v;
        };
        if (!threads_set) {
            const int pc = physical_core_count();
            if (pc > 0 && pc < threads) threads = pc, set += std::string(set.empty() ? "" : " ") + "--threads " + std::to_string(pc);
        }
        def("IK2_BATCH_PREFILL", "1");
        def("IK2_Q8_UNROLL", "1");
        size_t exp_b = 0, dense_b = 0, fr = 0, tot = 0;
        for (const auto& kv : S.by_name) {
            const auto& t = *kv.second.second;
            if (!k::block_values((int) t.type)) continue;
            if (t.name.find("_exps.weight") != std::string::npos) exp_b += tensor_bytes(t);
            else if (t.name != "token_embd.weight") dense_b += tensor_bytes(t);
        }
        const bool one = n_gpu == 1 && g_parallel == 1 && draft_path.empty();
        // Whether every expert stays in VRAM is the load's own test below (fits): the experts, the dense weights, the
        // K / V cache at --ctx and 1.5 GiB.  Leaving the K / V out took an NVIDIA L4 (21.6 GiB free, 131K) for a card
        // that holds them: FP16 K / V (4.8 GiB) then sent it down the cache path with none of its settings - 30.7
        // tok/s, where the same card with 16 GB free and the settings below decoded 38.9.  So: every expert in VRAM
        // with the K / V as it is - left alone; with an FP8 K / V (half) - IK2_KV=fp8 alone; else the cache path's.
        size_t kv_vis = 0;   // (FP16 bytes: a position of the full layers' visits, and the sliding layers' rings)
        size_t kv_ring = 0;
        for (int l = 0; l < c.n_layer; ++l) {
            const size_t v = (size_t) (l >= c.core0 && l < c.core1 ? c.n_pass : 1) * c.KV * c.D * 2 * 2;
            if (c.sliding[l]) kv_ring += v * (size_t) std::min(ctx, c.window + std::max(chunk, 4096));
            else kv_vis += v;
        }
        const char* kv_env = getenv("IK2_KV");
        const bool kv8_hand = kv_env && std::string(kv_env) == "fp8";
        const size_t kv16 = kv_vis * (size_t) ctx + kv_ring;
        const size_t base = exp_b + dense_b + ((size_t) 3 << 29);
        const bool cache_ok = exp_b <= (size_t) (cache_gb * 1073741824.0);
        const bool got = one && cudaMemGetInfo(&fr, &tot) == cudaSuccess;
        const bool fit16 = cache_ok && base + (kv8_hand ? kv16 / 2 : kv16) <= fr;
        const bool fit8 = cache_ok && base + kv16 / 2 <= fr && !kv_env;
        // Every expert in VRAM, a looped model (its long prompts in lent chunks, chunk_lend_begin): --chunk 4096 where
        // its scratch fits beside them.  A lent chunk is the room of resident experts, which stream in again: an
        // NVIDIA L4 (21.8 GiB free, 131K, FP8 K / V) read 5,500 tokens at 1,138-1,424 tok/s in 2 lent chunks of 2,750,
        // 1,783 at --chunk 4096 (the original engine: 1,732).
        if (got && (fit16 || fit8) && !chunk_set && chunk < 4096 && c.n_pass > 1) {
            const size_t kv = fit16 ? (kv8_hand ? kv16 / 2 : kv16) : kv16 / 2;
            const size_t more = chunk_carve(c, 0, 4096, nullptr, nullptr, nullptr, nullptr) -
                                chunk_carve(c, 0, chunk, nullptr, nullptr, nullptr, nullptr);
            if (base + kv + more <= fr) chunk = 4096, set += std::string(set.empty() ? "" : " ") + "--chunk 4096";
        }
        if (got && !fit16 && fit8) {
            def("IK2_KV", "fp8");
            note("plug and play (" + fmt_gib(exp_b) + " of experts, " + fmt_gib(fr) + " free: every expert stays in VRAM "
                 "with an FP8 K / V cache): " + set + " (IK2_AUTO=0: none of them; one set by hand wins)");
        } else if (got && !fit16) {
            std::string why = fmt_gib(exp_b) + " of experts, " + fmt_gib(fr) + " free";
            def("IK2_DENSE", "q8");
            def("IK2_ROOM_MIB", "auto");
            def("IK2_GATE_TILE", "64");
            if (kv_vis * (size_t) ctx > fr / 4) def("IK2_KV", "fp8");
#ifndef _WIN32
            // (the K / V cache grown with the conversation, as under Windows by default: allocated whole at 131K it
            //  took 2.4 GiB of an emulated 8 GB card's 7 for good, and the expert cache had what was left.  With the
            //  cache following the GPU's memory, as under Windows, so the cache gives the rows their memory: without
            //  it an L4 as an 8, 12 or 16 GB card read 5,500 and 16K tokens and died at 32K and 64K - "no VRAM for the
            //  context's rows 8192 - 33792".  Keeping 256 MiB free, IK2_ROOM_MIB's, not Windows' 400 (no driver here moves
            //  a buffer to host memory): at 400 the L4 as a 6 GB card had 379 slots instead of 413, 15.7 tok/s, not 17.0)
            const char* fe = getenv("IK2_VRAM_FOLLOW");
            if (ctx > kKvGrowFirst && !(fe && !std::atoi(fe))) {
                def("IK2_KV_GROW", "1");
                def("IK2_VRAM_FOLLOW", "1");
                def("IK2_FOLLOW_FREE_MIB", "256");
            }
#endif
            if (!chunk_set && chunk > 512) chunk = 512, set += std::string(set.empty() ? "" : " ") + "--chunk 512";
            // A card too small for a lent chunk: its pools hold less than a layer's experts and the chunk's slots
            // besides (chunk_lend_begin keeps a layer's and 16), yet the sliding layers' rings are sized for one at
            // load (window + IK2_LEND_CHUNK rows) - ~280 MiB of a 4 GB card's cache for nothing.  So IK2_LEND_CHUNK=0
            // where the GPU has less free than the dense weights and three layers of the biggest experts: an RTX 5070
            // Laptop as a 4 GB card (3.62 GiB free) then had 128 slots and ran (256 tok/s prompt, 23.4 decode), where
            // with the rings for 4,096 it had too few for the expert cache's least; as a 6 GB card (5.48 GiB) it lends
            // 1,086-token chunks.  Now that such a pool lends all but 26 slots (chunk_lend_begin's last keep), 1024
            // rather than 0: rings for chunks of 1,024 instead of 512 (512 rows, ~40 MiB with an FP8 K / V, ~9 slots of
            // 4.3 MiB) for chunks of ~700-1,000 tokens instead of 512 (estimated: 5,500 tokens in 6-8 passes, not 11).
            size_t layer_max = 0;
            {
                std::map<int, size_t> per_layer;
                for (const auto& kv : S.by_name) {
                    const auto& t = *kv.second.second;
                    if (t.name.rfind("blk.", 0) == 0 && t.name.find("_exps.weight") != std::string::npos)
                        per_layer[std::atoi(t.name.c_str() + 4)] += tensor_bytes(t);
                }
                for (const auto& kv : per_layer) layer_max = std::max(layer_max, kv.second);
            }
            if (layer_max && fr < dense_b + 3 * layer_max) def("IK2_LEND_CHUNK", "1024");
            // Chunks of up to 8,192 tokens where the GPU has the dense weights and 5.8 layers of the biggest experts
            // free: a prompt then streams the experts fewer times.  The sliding layers' rings take ~300 MiB more of the
            // cache, so decode is 3-9% slower.  NVIDIA L4, 5,500 / 12,000 / 37,000 tokens: with 7.24 GiB free
            // 921 / 1,332 / 1,182 tok/s -> 1,392 / 1,502 / 1,199; with 10.24, 1,048 / 1,410 / 1,305 -> 1,622 /
            // 1,740 / 1,798.  With 6.24 the rings left too little to lend (37K: 1,116 -> 981), so there not.
            else if (layer_max && fr * 5 >= dense_b * 5 + 29 * layer_max) def("IK2_LEND_CHUNK", "8192");
            const double gbps = h2d_gbps();
            if (gbps > 0) {
                char m[48];
                std::snprintf(m, sizeof m, ", host -> GPU %.1f GB/s", gbps);
                why += m;
            }
            if (ik2::cpu::available() && threads > 1) {
                def("IK2_CPU", "1");
                def("IK2_CPU_Q8", "1");
                def("IK2_LAZY_CPU", "1");
                def("IK2_LAZY_MAX", "2");
                def("IK2_LAZY_PER", "1");
                if (gbps < 40) def("IK2_UP_MS", "5");
            }
            if (!set.empty()) note("plug and play (" + why + "): " + set + " (IK2_AUTO=0: none of them; one set by hand wins)");
        } else if (!set.empty()) {
            note("plug and play: " + set + " (IK2_AUTO=0: none of them; one set by hand wins)");
        }
        // (the two read before the model was open, read again)
        g_dense_q8 = getenv("IK2_DENSE") && std::string(getenv("IK2_DENSE")) == "q8";
        if (const char* kv = getenv("IK2_KV")) {
            const std::string v = kv;
            if (v == "f16" || v == "fp16") g_kv_fp8 = false;
            else if (v == "fp8" || v == "e4m3") g_kv_fp8 = true;
        }
    }
    std::printf("maya-ik2: %d layers (%d sliding), %d experts (%d a token), width %d, vocab %d; %zu shards\n",
                c.n_layer, n_sliding, c.E, c.K, c.C, c.n_vocab, S.files.size());
    if (c.n_pass > 1) {
        std::printf("looped: layers %d .. %d run %d times - %d layer visits a token; message gates of rank %d\n", c.core0,
                    c.core1 - 1, c.n_pass, c.n_visit, c.rank);
        // if (n_gpu != 1) die("a looped model: one GPU so far (--gpus 1)");
        if (!draft_path.empty() && (c.C != 2304 || c.n_visit != 48)) die("--draft: a looped model other than Inkling-2-Mini");
    }
    // a looped model's prompt in lent chunks (chunk_lend_begin): one GPU, one sequence, no drafter.  A sliding layer's
    // ring holds its window and a chunk's tokens, so it is sized for the lent chunk (4096: ~0.16 GiB more than 2048 at 131K, FP8)
    if (getenv("IK2_LEND_CHUNK")) g_lend_chunk = std::max(0, std::atoi(getenv("IK2_LEND_CHUNK")));
    if (c.n_pass <= 1 || !draft_path.empty() || n_gpu != 1 || g_parallel != 1) g_lend_chunk = 0;
    kv_chunk = std::max(chunk, g_lend_chunk);
    if (getenv("IK2_POP_OUT")) g_pop.assign((size_t) c.n_layer * c.E, 0), g_pop_E = c.E;
    g_tp_F = c.F, g_tp_C = c.C;
    if (n_gpu == 2 && getenv("IK2_EP") && std::atoi(getenv("IK2_EP"))) {
        const double share = getenv("IK2_EP_SPLIT") ? std::atof(getenv("IK2_EP_SPLIT")) : 0.5;
        g_pop_E_ep = c.E;
        g_ep_own.assign((size_t) c.n_layer * c.E, 0);
        std::vector<uint64_t> cnt;
        if (const char* wf = getenv("IK2_WARM"); wf && *wf) {
            FILE* in = std::fopen(wf, "rb");
            int32_t hdr[2] = {0, 0};
            if (in && std::fread(hdr, 4, 2, in) == 2 && hdr[0] == c.n_layer && hdr[1] == c.E) {
                cnt.resize((size_t) c.n_layer * c.E);
                if (std::fread(cnt.data(), 8, cnt.size(), in) != cnt.size()) cnt.clear();
            }
            if (in) std::fclose(in);
        }
        for (int l = 0; l < c.n_layer; ++l) {
            if (cnt.empty()) {
                for (int e = 0; e < c.E; ++e)
                    g_ep_own[(size_t) l * c.E + e] = ((uint32_t) (e * 2654435761u + l * 40503u) >> 8) % 10000 < share * 10000;
                continue;
            }
            std::vector<int> ord(c.E);
            for (int e = 0; e < c.E; ++e) ord[e] = e;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return cnt[(size_t) l * c.E + a] > cnt[(size_t) l * c.E + b]; });
            double got[2] = {0, 0};
            const double want[2] = {1.0 - share, share};
            for (int e : ord) {   // (the GPU furthest below its share takes the next most picked)
                const double v = (double) cnt[(size_t) l * c.E + e] + 1.0;
                const int d = got[0] / want[0] <= got[1] / want[1] ? 0 : 1;
                g_ep_own[(size_t) l * c.E + e] = (uint8_t) d;
                got[d] += v;
            }
        }
    }

    {
        int nd = 0;
        CU(cudaGetDeviceCount(&nd));
        if (n_gpu < 1 || n_gpu > nd) die("--gpus " + std::to_string(n_gpu) + ": " + std::to_string(nd) + " visible");
    }
    g_dev.resize(n_gpu);
    for (int d = 0; d < n_gpu; ++d) {
        CU(cudaSetDevice(d));
        CU(cudaStreamCreate(&g_dev[d].s));
        CU(cudaStreamCreate(&g_dev[d].cs));
        CU(cudaEventCreateWithFlags(&g_dev[d].ev, cudaEventDisableTiming));
        CB(cublasCreate(&g_dev[d].blas));
        CB(cublasSetStream(g_dev[d].blas, g_dev[d].s));
        CB(cublasSetMathMode(g_dev[d].blas, CUBLAS_DEFAULT_MATH));
        // cuBLAS's workspace given now, before the expert cache takes the VRAM (IK2_BLAS_WS_MIB, 32: what cuBLAS
        // asks for on Hopper and later).  Left to itself cuBLAS takes one from the stream's pool at the first large
        // GEMM - mid-prompt, with the cache already sized - and when the GPU had no room it ran without and left the
        // allocation's error behind, which the next kernel's check took for its own launch: "ik2::k::decode_f16_nvfp4:
        // launch failed: out of memory" (0xC0000409) at a 40K-token prompt on an RTX 5070 Laptop 8 GB.
        {
            const size_t ws = (size_t) (getenv("IK2_BLAS_WS_MIB") ? std::max(1, atoi(getenv("IK2_BLAS_WS_MIB"))) : 32) << 20;
            CB(cublasSetWorkspace(g_dev[d].blas, dalloc<uint8_t>(ws), ws));
        }
    }
    g_ep = n_gpu == 2 && getenv("IK2_EP") && std::atoi(getenv("IK2_EP"));
    g_tp = n_gpu == 2 && !g_ep && getenv("IK2_TP") && std::atoi(getenv("IK2_TP"));
    if (dual()) {
        int p01 = 0, p10 = 0;
        CU(cudaDeviceCanAccessPeer(&p01, 0, 1));
        CU(cudaDeviceCanAccessPeer(&p10, 1, 0));
        if (p01 && p10) {
            CU(cudaSetDevice(0));
            CU(cudaDeviceEnablePeerAccess(1, 0));
            CU(cudaSetDevice(1));
            CU(cudaDeviceEnablePeerAccess(0, 0));
        }
        CU(cudaSetDevice(0));
        CU(cudaEventCreateWithFlags(&g_ep_x, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&g_ep_cp[0], cudaEventDisableTiming));
        CU(cudaSetDevice(1));
        CU(cudaEventCreateWithFlags(&g_ep_cp[1], cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&g_ep_done, cudaEventDisableTiming));
        CU(cudaSetDevice(0));
        CU(cudaEventCreateWithFlags(&g_tp_h[0], cudaEventDisableTiming));
        CU(cudaSetDevice(1));
        CU(cudaEventCreateWithFlags(&g_tp_h[1], cudaEventDisableTiming));
        std::printf("%s over 2 GPUs (peer access %s)\n", g_tp ? "experts tensor-parallel" : "expert parallel",
                    p01 && p10 ? "on" : "off: copies through the host");
    }
    use_dev(0);
    g_overlap = !getenv("IK2_OVERLAP") || std::atoi(getenv("IK2_OVERLAP"));
    for (auto& e : g_ring) CU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    // (off by default: on an RTX PRO 6000 node's Xeon 6737P an NVFP4 expert takes 0.73 ms on 7 threads against 0.33 ms
    //  over PCIe, and the lane measured 16.4 against 16.8 tok/s - IK2_CPU=1 to try it)
    if (getenv("IK2_CPU") && std::atoi(getenv("IK2_CPU")) && ik2::cpu::available() && threads > 1 && n_gpu == 1)
        g_pool = new ik2::cpu::Pool(threads - 1);
    if (g_pool)
        note(std::string("CPU lane: ") + ik2::cpu::isa_name() + " kernels, " + std::to_string(threads - 1) + " threads");
    else if (getenv("IK2_CPU") && std::atoi(getenv("IK2_CPU")))
        note(std::string("CPU lane off (kernels: ") + ik2::cpu::isa_name() + ", threads " + std::to_string(threads) +
             ", GPUs " + std::to_string(n_gpu) + "): every missing expert is copied over PCIe");
    if (getenv("IK2_CPU_Q8")) g_cpu_q8 = std::atoi(getenv("IK2_CPU_Q8")) != 0;
    if (getenv("IK2_UP_MS")) g_t_up = std::atof(getenv("IK2_UP_MS")) * 1e-3;
    g_cpu_lazy = !getenv("IK2_CPU_LAZY") || std::atoi(getenv("IK2_CPU_LAZY"));
    g_lazy_cpu = getenv("IK2_LAZY_CPU") && std::atoi(getenv("IK2_LAZY_CPU"));
    g_lazy_max = getenv("IK2_LAZY_MAX") ? std::atoi(getenv("IK2_LAZY_MAX")) : 0;
    g_lazy_per = getenv("IK2_LAZY_PER") ? std::atoi(getenv("IK2_LAZY_PER")) : 0;
    if (getenv("IK2_LAZY_STREAM") && std::atoi(getenv("IK2_LAZY_STREAM")) && n_gpu == 1) {
        int lo = 0, hi = 0;
        CU(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CU(cudaStreamCreateWithPriority(&g_ls, cudaStreamNonBlocking, lo));
    }
    if (n_gpu > 1 && getenv("IK2_DENSE")) die("IK2_DENSE with --gpus > 1");

    // Do the experts all fit in VRAM beside the dense weights and the K / V cache (Inkling-2-Mini's 14.7 GiB on a 24 GB
    // card)?  Then they all stay there: the dense weights are kept as the GGUF's blocks unless IK2_DENSE says otherwise
    // (half an FP16 copy's bytes, a token's products straight over them) and tokens take the resident path
    // (IK2_FAST=0: off; IK2_GRAPH=0: its launches one by one instead of a CUDA graph a token).
    g_graph = !(getenv("IK2_GRAPH") && !std::atoi(getenv("IK2_GRAPH")));
    g_block = !(getenv("IK2_BLOCK") && !std::atoi(getenv("IK2_BLOCK")));
    g_attn_mma = c.D == 128 && c.H / c.KV <= 8 ? (getenv("IK2_ATTN_MMA") ? std::atoi(getenv("IK2_ATTN_MMA")) : 1) : 0;
    g_mma_split = k::attn_decode_mma_blocks(c.KV);
    if (g_parallel > 1 && n_gpu > 1) die("--parallel > 1 requires --gpus 1");
    if (n_gpu == 1 && getenv("IK2_KV_MANAGED") && atoi(getenv("IK2_KV_MANAGED"))) {
        if (g_parallel > 1) die("--parallel > 1 is not supported with IK2_KV_MANAGED");
        int concurrent = 0;
        CU(cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, 0));
        if (!concurrent) die("IK2_KV_MANAGED requires concurrent managed memory");
        g_kv_managed = true;
        std::printf("global KV: on-demand managed pages, sliding KV in VRAM\n");
    }
    if (n_gpu == 1 && !g_pool) {
        size_t exp_b = 0, dense_b = 0, kv_b = 0;
        for (const auto& kv : S.by_name) {
            const auto& t = *kv.second.second;
            if (!k::block_values((int) t.type)) continue;
            if (t.name.find("_exps.weight") != std::string::npos) exp_b += tensor_bytes(t);
            else if (t.name != "token_embd.weight") dense_b += tensor_bytes(t);
        }
        const size_t global_cap = g_parallel > 1
            ? (size_t) ((ctx + k::kKvPageSize - 1) / k::kKvPageSize) * k::kKvPageSize
            : (size_t) ctx;
        for (int l = 0; l < c.n_layer; ++l) {
            const size_t cap = c.sliding[l] ? (size_t) std::min(ctx, c.window + std::max(kv_chunk, ik2::draft::kBlock)) : global_cap;
            const size_t mult = c.sliding[l] ? (size_t) g_parallel : 1;
            if (!g_kv_managed || c.sliding[l])
                kv_b += mult * (l >= c.core0 && l < c.core1 ? c.n_pass : 1) * cap * c.KV * c.D * (g_kv_fp8 ? 1 : 2) * 2;
        }
        size_t fr0 = 0, tot0 = 0;
        CU(cudaMemGetInfo(&fr0, &tot0));
        const size_t reserve = (size_t) 3 << 29;   // (the work buffers and a quarter of a GiB of room: 1.5 GiB)
        // the drafter (--draft, loaded before the expert cache): its weights as FP16 (the file's BF16 bytes), its
        // global layer's FP16 K / V for IK2_DRAFT_CTX positions (default the context), its windowed layers' F32 rings
        // and its work buffers - left out, a context that fit without it pushed experts out of VRAM with it
        size_t draft_b = 0, draft_tok = 0;
        if (!draft_path.empty()) {
            if (FILE* df = std::fopen(draft_path.c_str(), "rb")) {
                std::fseek(df, 0, SEEK_END);
                draft_b = (size_t) std::max<long>(0, std::ftell(df));
                std::fclose(df);
            }
            const int want = getenv("IK2_DRAFT_CTX") ? std::atoi(getenv("IK2_DRAFT_CTX")) : 0;
            const size_t per = (size_t) c.KV * c.D * 2 * 2;   // (a position of the global layer: K and V in FP16)
            if (want > 0) draft_b += (size_t) std::min(ctx, std::max(want, 2048)) * per;
            else draft_tok = per;                             // (the whole context: grows with it)
            draft_b += (size_t) 2 * std::min(ctx, 2048) * c.KV * c.D * 8 + ((size_t) 256 << 20);
        }
        size_t kv_tok = 0, kv_fixed = 0;   // (the K / V bytes a context position costs, and those that do not grow)
        for (int l = 0; l < c.n_layer; ++l) {
            if (g_kv_managed && !c.sliding[l]) continue;
            const size_t visit = (size_t) (l >= c.core0 && l < c.core1 ? c.n_pass : 1) * c.KV * c.D * (g_kv_fp8 ? 1 : 2) * 2;
            if (c.sliding[l])
                kv_fixed += (size_t) g_parallel * visit * (size_t) std::min(ctx, c.window + std::max(kv_chunk, ik2::draft::kBlock));
            else kv_tok += visit;
        }
        size_t par_fixed = 0;   // (--parallel > 1: extra slots' conv histories and multi-slot CUDA graphs)
        if (g_parallel > 1) {
            const size_t conv_slot = (size_t) c.n_visit * 3 * (2 * (size_t) c.KV * c.D + 2 * (size_t) c.C) * 4;
            par_fixed = (size_t) (g_parallel - 1) * (conv_slot + (g_graph ? (48ULL << 20) : 0));
        }
        const bool fits = exp_b + dense_b + kv_b + par_fixed + draft_b + (size_t) ctx * draft_tok + reserve <= fr0 &&
                          exp_b <= (size_t) (cache_gb * 1073741824.0);
        if (fits && !getenv("IK2_DENSE")) g_dense_q8 = true;
        g_fast_want = fits && g_dense_q8 && !(getenv("IK2_FAST") && !std::atoi(getenv("IK2_FAST")));
        stage_cold = getenv("IK2_STAGE_COLD") && atoi(getenv("IK2_STAGE_COLD"));
        g_managed_experts = g_fast_want && g_kv_managed && getenv("IK2_TIER") && atoi(getenv("IK2_TIER"));
        std::printf("experts %.1f GiB, dense weights %.1f GiB as blocks, K / V cache %.1f GiB%s, %.1f GiB free: %s\n",
                    exp_b / 1073741824.0, dense_b / 1073741824.0, kv_b / 1073741824.0,
                    draft_path.empty() ? "" : (", the drafter " + fmt_gib(draft_b + (size_t) ctx * draft_tok)).c_str(),
                    fr0 / 1073741824.0, fits ? "every expert stays in VRAM" : "the experts in host memory, a cache of them in VRAM");
        if (!fits && exp_b <= (size_t) (cache_gb * 1073741824.0) && !(getenv("IK2_FAST") && !std::atoi(getenv("IK2_FAST")))) {
            // the largest context (a multiple of 4096) that would keep every expert in VRAM, if any
            // (half a GiB more than the estimate: what the dense weights, the work buffers and the drafter take in the
            //  end ran up to a quarter of a GiB past it on a 3090 with another process holding 1 GB of it)
            const size_t fixed = exp_b + dense_b + kv_fixed + par_fixed + draft_b + reserve + ((size_t) 1 << 29), per = kv_tok + draft_tok;
            const long fit_ctx = fr0 > fixed && per ? (long) ((fr0 - fixed) / per) / 4096 * 4096 : 0;
            char m[400];
            if (fit_ctx >= 4096)
                std::snprintf(m, sizeof m, "%.1f GiB of VRAM free, %.1f GiB needed: the experts stay in host memory and "
                              "decode runs at about half speed. --max-context %ld or lower keeps them all in VRAM",
                              fr0 / 1073741824.0, (exp_b + dense_b + kv_b + par_fixed + draft_b + (size_t) ctx * draft_tok + reserve) /
                              1073741824.0, fit_ctx);
            else
                std::snprintf(m, sizeof m, "%.1f GiB of VRAM free: too little to keep every expert in VRAM at any "
                              "context; the experts stay in host memory and decode runs at about half speed",
                              fr0 / 1073741824.0);
            note(m);
            g_fit_hint = m;
        }
    }

    // Is there memory for the experts in pinned host memory?  A card that cannot hold every expert (8 GB: Inkling-2-Mini's
    // 14.7 GiB of experts) keeps them in RAM that cannot be paged out.  The start stops here, saying what to do, only
    // where it could not work: a PC with too little RAM in all (the experts and 2 GiB for the system), or too little
    // left to commit (Windows: RAM + page file; past it the allocation fails minutes into the load).  Less RAM free
    // than that right now is only a note: Windows (and Linux with swap) moves other programs' memory out to make room -
    // an RTX 5070 Laptop with 31.4 GiB and 14.4 GiB free runs.  IK2_RAM_CHECK=0: no check.
    if (!(getenv("IK2_HOST") ? std::string(getenv("IK2_HOST")) == "mmap" : g_fast_want) &&
        !(getenv("IK2_RAM_CHECK") && !std::atoi(getenv("IK2_RAM_CHECK")))) {
        size_t exp_host = 0;
        for (const auto& kv : S.by_name) {
            const auto& t = *kv.second.second;
            if (k::block_values((int) t.type) && t.name.find("_exps.weight") != std::string::npos)
                exp_host += tensor_bytes(t);
        }
        const size_t need = exp_host + ((size_t) 1 << 29);   // (and half a GiB: the server, the work buffers)
        const HostRam ram = host_ram();
        const double G = 1073741824.0;
        char m[1024];
        if (ram.total > 0 && ram.total < need + ((size_t) 2 << 30)) {
            std::snprintf(m, sizeof m,
                          "not enough RAM: the GPU cannot hold every expert, so they are kept in host memory that "
                          "cannot be paged out - %.1f GiB of it - and this PC has %.1f GiB of RAM in all. It needs a "
                          "GPU with ~24 GB of VRAM, or a PC with 24 GB of RAM or more (32 GB is comfortable). "
                          "IK2_RAM_CHECK=0 starts anyway (it may fail or run very slowly)",
                          need / G, ram.total / G);
            note(m);
            die(m);
        }
        if (ram.commit > 0 && ram.commit < need) {
#ifdef _WIN32
            std::snprintf(m, sizeof m,
                          "not enough memory: the GPU cannot hold every expert, so they are kept in host memory that "
                          "cannot be paged out - %.1f GiB of it - and Windows can commit only %.1f GiB more (RAM + page "
                          "file). Close other programs, or make the page file bigger (System > About > Advanced system "
                          "settings > Performance > Virtual memory), then start again. IK2_RAM_CHECK=0 starts anyway",
                          need / G, ram.commit / G);
#else
            std::snprintf(m, sizeof m,
                          "not enough free memory: the GPU cannot hold every expert, so they are kept in host memory "
                          "that cannot be paged out - %.1f GiB of it - and only %.1f GiB is available (RAM + swap) of "
                          "the PC's %.1f GiB. Close other programs (another model, a browser) and start again. "
                          "IK2_RAM_CHECK=0 starts anyway",
                          need / G, ram.commit / G, ram.total / G);
#endif
            note(m);
            die(m);
        }
        if (ram.free > 0 && ram.free < need) {
            std::snprintf(m, sizeof m,
                          "%.1f GiB of RAM free for %.1f GiB of experts in pinned memory: the system moves other "
                          "programs' memory to disk to make room, so the load and those programs may be slower for a "
                          "while; closing some (a browser, another model) avoids it", ram.free / G, need / G);
            note(m);
        } else {
            std::printf("host RAM: %.1f GiB free, %.1f GiB needed for the experts\n", ram.free / G, need / G);
            std::fflush(stdout);
        }
    }

    // the dense weights
    const double t_dense = now();
    const size_t C = c.C, HD = (size_t) c.H * c.D, KD = (size_t) c.KV * c.D;
    M.L.resize(c.n_layer);
    // two layouts: llama.cpp PR #32187's (ref/inkling2.py's: the short convs folded, gate and up apart) and unsloth's
    // "GGUF_shard_rewrite" one that llama.cpp's master reads (names of its own, the convs' residual and scale outside
    // their weights, gate and up fused - gate's rows first - with one scale): the second's folded here as it loads
    const bool rw = S.info("blk.0.ffn_gate_up_exps.weight") != nullptr;
    auto nm = [&](const std::string& b, const char* old_name) -> std::string {
        static const std::map<std::string, std::string> m = {
            {"attn_r.weight", "attn_rel.weight"}, {"attn_r_clip.weight", "attn_rel_clip.weight"},
            {"attn_rel_proj.weight", "attn_rel_bias.weight"}, {"attn_res_score.weight", "attn_res_query.weight"},
            {"ffn_res_score.weight", "ffn_res_query.weight"}, {"output_res_score.weight", "output_res_query.weight"},
            {"attn_q_in_norm.weight", "attn_q_inp_norm.weight"}, {"attn_k_in_norm.weight", "attn_k_inp_norm.weight"},
            {"attn_v_in_norm.weight", "attn_v_inp_norm.weight"}, {"shortconv_k.weight", "attn_k_conv.weight"},
            {"shortconv_v.weight", "attn_v_conv.weight"}, {"shortconv_attn.weight", "attn_post_conv.weight"},
            {"shortconv_mlp.weight", "ffn_post_conv.weight"}, {"shortconv_k_dyn.weight", "attn_k_conv_proj.weight"},
            {"shortconv_v_dyn.weight", "attn_v_conv_proj.weight"}};
        auto it = m.find(old_name);
        return b + (rw && it != m.end() ? it->second : std::string(old_name));
    };
    // a conv's weights [C'][4] with the residual (tap 3: the current token) and the output scale folded in
    auto conv_w = [&](const std::string& b, const char* n, size_t Cc, bool dynamic) -> float* {
        auto w = host_f32(S, nm(b, n), Cc * 4);
        if (rw) {
            const float sc = 1.0f / std::sqrt((float) ((dynamic ? 2 : 1) * 4 + 1));
            for (size_t i = 0; i < Cc; ++i) {
                for (int j = 0; j < 4; ++j) w[i * 4 + j] *= sc;
                w[i * 4 + 3] += sc;
            }
        }
        return dev_f32(w);
    };
    auto dyn_host = [&](const std::string& b, const char* n) -> std::vector<float> {
        auto w = host_f32(S, nm(b, n), (size_t) c.KV * 4 * C);
        if (rw)
            for (auto& x : w) x *= 1.0f / std::sqrt(9.0f);
        return w;
    };
    std::printf("layout: %s\n", rw ? "unsloth's GGUF_shard_rewrite (llama.cpp master)" : "llama.cpp PR #32187");
    struct ExpJob {
        int l;
        std::string name;   // a tensor read whole into pinned memory
        std::vector<int> roles;
    };
    std::vector<ExpJob> exp_jobs;
    size_t host_total = 0;
    M.embd_norm = load_f32(S, "token_embd_norm.weight", C);   // (on GPU 0, where the embedding rows go)
    std::vector<float> lp_q, lp_kv;   // a looped core's message queries, [2 n_core][C] each
    std::vector<float> lp_all;
    if (c.n_pass > 1 && !ml) {   // (master: a core layer's four rows are its own loop_msg_query, read below)
        lp_q = host_f32(S, "loop_res_query.weight", (size_t) 2 * n_core * C);
        lp_kv = host_f32(S, "loop_kv_res_query.weight", (size_t) 2 * n_core * C);
    }
    for (int l = 0; l < c.n_layer; ++l) {
        Layer& Ly = M.L[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        Ly.dev = dual() ? 0 : l * n_gpu / c.n_layer;
        use_dev(Ly.dev);
        Ly.sliding = c.sliding[l];
        auto sink_v = host_f32(S, b + "attn_sink_proj.weight", (size_t) c.H * C);
        if (Ly.sliding) {
            std::vector<MatPart> qkv_parts = {
                {b + "attn_q.weight", (int) HD, {}},
                {b + "attn_k.weight", (int) KD, {}},
                {b + "attn_v.weight", (int) KD, {}},
                {nm(b, "attn_r.weight"), c.H * c.d_rel, {}},
                {b + "attn_gate.weight", (int) HD, {}},
            };
            if (!g_dense_q8) {
                qkv_parts.push_back({"", c.H, std::move(sink_v)});
                Ly.wqkvrg = load_fused_f16(S, qkv_parts, (int) C);
            } else {
                if (!try_load_fused_raw(S, qkv_parts, (int) C, Ly.wqkvrg)) {
                    Ly.wq = load_mat(S, b + "attn_q.weight", (int) HD, (int) C);
                    Ly.wk = load_mat(S, b + "attn_k.weight", (int) KD, (int) C);
                    Ly.wv = load_mat(S, b + "attn_v.weight", (int) KD, (int) C);
                    Ly.wr = load_mat(S, nm(b, "attn_r.weight"), c.H * c.d_rel, (int) C);
                    Ly.wgate = load_mat(S, b + "attn_gate.weight", (int) HD, (int) C);
                }
                Ly.sink16 = dev_f16(sink_v);
            }
        } else {
            std::vector<MatPart> qrg_parts = {
                {b + "attn_q.weight", (int) HD, {}},
                {nm(b, "attn_r.weight"), c.H * c.d_rel, {}},
                {b + "attn_gate.weight", (int) HD, {}},
            };
            auto kd_v = dyn_host(b, "shortconv_k_dyn.weight");
            auto vd_v = dyn_host(b, "shortconv_v_dyn.weight");
            if (!g_dense_q8) {
                qrg_parts.push_back({"", c.H, std::move(sink_v)});
                Ly.wqrg = load_fused_f16(S, qrg_parts, (int) C);
                Ly.wk_dyn = load_fused_f16(S, {{b + "attn_k.weight", (int) KD, {}}, {"", c.KV * 4, std::move(kd_v)}},
                                           (int) C);
                Ly.wv_dyn = load_fused_f16(S, {{b + "attn_v.weight", (int) KD, {}}, {"", c.KV * 4, std::move(vd_v)}},
                                           (int) C);
            } else {
                if (!try_load_fused_raw(S, qrg_parts, (int) C, Ly.wqrg)) {
                    Ly.wq = load_mat(S, b + "attn_q.weight", (int) HD, (int) C);
                    Ly.wr = load_mat(S, nm(b, "attn_r.weight"), c.H * c.d_rel, (int) C);
                    Ly.wgate = load_mat(S, b + "attn_gate.weight", (int) HD, (int) C);
                }
                Ly.wk = load_mat(S, b + "attn_k.weight", (int) KD, (int) C);
                Ly.wv = load_mat(S, b + "attn_v.weight", (int) KD, (int) C);
                Ly.sink16 = dev_f16(sink_v);
                Ly.sc_k_dyn16 = dev_f16(kd_v);
                Ly.sc_v_dyn16 = dev_f16(vd_v);
            }
        }
        Ly.wo = load_mat(S, b + "attn_output.weight", (int) C, (int) HD);
        Ly.router16 = load_f16(S, b + "ffn_gate_inp.weight", (size_t) c.E * C);
        Ly.probs_b = load_f32(S, b + "exp_probs_b.bias", c.E);
        Ly.ffn_norm = load_f32(S, b + "ffn_norm.weight", C);
        if (Ly.sliding) {
            Ly.attn_norm = load_f32(S, b + "attn_norm.weight", C);
        } else {
            Ly.q_in_norm = load_f32(S, nm(b, "attn_q_in_norm.weight"), C);
            Ly.k_in_norm = load_f32(S, nm(b, "attn_k_in_norm.weight"), C);
            Ly.v_in_norm = load_f32(S, nm(b, "attn_v_in_norm.weight"), C);
        }
        Ly.q_clip = load_f32(S, b + "attn_q_clip.weight", HD);
        Ly.r_clip = load_f32(S, nm(b, "attn_r_clip.weight"), (size_t) c.H * c.d_rel);
        {   // [extent][d_rel]: PR #32187's attn_rel_proj is [d_rel][extent], the rewrite's attn_rel_bias already this
            const int ext = Ly.sliding ? c.extent_swa : c.extent;
            const auto v = host_f32(S, nm(b, "attn_rel_proj.weight"), (size_t) ext * c.d_rel);
            std::vector<float> t(v.size());
            if (rw) {
                t = v;
            } else {
                for (int r = 0; r < c.d_rel; ++r)
                    for (int e = 0; e < ext; ++e) t[(size_t) e * c.d_rel + r] = v[(size_t) r * ext + e];
            }
            Ly.rel_proj = dev_f32(t);
        }
        if (l > 0) {
            const std::string rn = nm(b, "attn_res_score.weight");
            const auto* ti = S.info(rn);
            if (!ti) die(rn);
            Ly.n_res_q = (int) (ti->elements() / C);
            Ly.res_score = load_f32(S, rn, (size_t) Ly.n_res_q * C);
        }
        Ly.ffn_res_score = load_f32(S, nm(b, "ffn_res_score.weight"), C);
        Ly.sc_k = conv_w(b, "shortconv_k.weight", KD, !Ly.sliding);
        Ly.sc_v = conv_w(b, "shortconv_v.weight", KD, !Ly.sliding);
        Ly.sc_attn = conv_w(b, "shortconv_attn.weight", C, false);
        Ly.sc_mlp = conv_w(b, "shortconv_mlp.weight", C, false);
        // the experts: (role tensor, its roles); a fused gate_up is gate's F rows then up's, an expert's 2 F rows
        std::vector<std::pair<std::string, std::vector<int>>> parts;
        if (rw) parts = {{"gate_up", {0, 1}}, {"down", {2}}};
        else parts = {{"gate", {0}}, {"up", {1}}, {"down", {2}}};
        for (const auto& pr : parts) {
            const std::string n = b + "ffn_" + pr.first + "_exps.weight";
            const auto* ti = S.info(n);
            if (!ti) die("no " + n);
            const int nr = (int) pr.second.size();
            if (ti->elements() != (uint64_t) c.E * c.F * C * nr) die(n + ": shape");
            if (!k::block_values((int) ti->type)) die(n + ": type " + ti->type_name() + " not decoded here");
            if (C % k::block_values((int) ti->type) || c.F % k::block_values((int) ti->type))
                die(n + ": a row is not whole " + ti->type_name() + " blocks");
            const size_t per = tensor_bytes(*ti) / c.E;
            std::vector<float> sc;
            const std::string sn = b + "ffn_" + pr.first + "_exps.scale";
            if (S.info(sn)) sc = host_f32(S, sn, c.E);
            else if (ti->type == k::kNVFP4) die(n + ": NVFP4 without its .scale");
            for (int i = 0; i < nr; ++i) {
                const int r = pr.second[i];
                Ly.ty[r] = (int) ti->type;
                Ly.eb[r] = per / nr;
                Ly.stride[r] = per;
                Ly.scale[r] = sc;
            }
            host_total += tensor_bytes(*ti);
            exp_jobs.push_back({l, n, pr.second});
        }
        if (c.n_pass > 1 && l >= c.core0 && l < c.core1) {   // the core: its later passes' message gates and queries
            static const char* mod[4] = {"attn", "k", "v", "mlp"};
            static const char* mod_ml[4] = {"q", "k", "v", "ffn"};   // (master's *_ctrl)
            for (int m = 0; m < 4; ++m) {
                const std::string p = ml ? b + "loop_" + mod_ml[m] + "_ctrl_" : b + "loop_" + mod[m] + "_";
                const bool compact = g_fast_want && getenv("IK2_GATE_BF16") && atoi(getenv("IK2_GATE_BF16"));
                const auto down = host_f32(S, p + "down.weight", (size_t)c.rank * 2 * C);
                Ly.lp_down[m] = dev_f32(down);
                if (compact) Ly.lp_bf[m][0] = exact_bf16(down);
                for (int fg = 0; fg < 2; ++fg) {   // (the file's [C][rank] by rank, [rank][C]: k::loop_gate's layout)
                    const auto w = host_f32(S, p + (fg ? "gain.weight" : "forget.weight"), C * c.rank);
                    std::vector<float> t(w.size());
                    for (size_t ch = 0; ch < C; ++ch)
                        for (int r = 0; r < c.rank; ++r) t[(size_t) r * C + ch] = w[ch * c.rank + r];
                    (fg ? Ly.lp_gain[m] : Ly.lp_forget[m]) = dev_f32(t);
                    if (compact) Ly.lp_bf[m][fg + 1] = exact_bf16(t);
                }
            }
            // loop_res_query: rows 2 i (q's) and 2 i + 1 (the MoE's) of core layer i; loop_kv_res_query: k's and v's
            const size_t i = (size_t) (l - c.core0);
            std::vector<float> q(4 * C);
            if (ml) {   // (master keeps a core layer's four rows together, in this order)
                q = host_f32(S, b + "loop_msg_query.weight", (size_t) 4 * C);
            } else {
                std::memcpy(q.data(), lp_q.data() + 2 * i * C, C * 4);
                std::memcpy(q.data() + C, lp_kv.data() + 2 * i * C, C * 4);
                std::memcpy(q.data() + 2 * C, lp_kv.data() + (2 * i + 1) * C, C * 4);
                std::memcpy(q.data() + 3 * C, lp_q.data() + (2 * i + 1) * C, C * 4);
            }
            Ly.lp_query = dev_f32(q);
            lp_all.insert(lp_all.end(), q.begin(), q.end());
            if (l == c.core1 - 1) M.lp_query_all = dev_f32(lp_all);
        }
    }
    // the visits of a token and their state (FP8 E4M3 or FP16 KV; sliding layers ring-buffered in both CLI and --serve)
    if (g_parallel > 1) {
        use_dev(0);
        g_kv_max_pages = (ctx + k::kKvPageSize - 1) / k::kKvPageSize;
        g_kv_total_pages = g_kv_max_pages;
        g_kv_pt_d = dalloc<int>((size_t) g_parallel * g_kv_max_pages);
        CU(cudaMemset(g_kv_pt_d, 0, (size_t) g_parallel * g_kv_max_pages * sizeof(int)));
    }
    {   // IK2_KV_GROW (above kv_grow_to): where the cache follows the GPU's memory, unless set to 0; =1 elsewhere
        const char* kg = getenv("IK2_KV_GROW");
        const char* fe = getenv("IK2_VRAM_FOLLOW");
#ifdef _WIN32
        const bool want = !(kg && !std::atoi(kg)) && !(fe && !std::atoi(fe));
#else
        const bool want = kg && std::atoi(kg);
#endif
        uint64_t t_ = 0, u_ = 0;
        g_kv_grow = want && ctx > kKvGrowFirst && n_gpu == 1 && g_parallel == 1 && !dual() && !g_tp && !g_ep &&
                    !g_kv_managed && !g_managed_experts && !g_fast_want && draft_path.empty() && g_nvml.open(0) &&
                    g_nvml.memory(t_, u_) && g_vmm.open(0);
        if (kg && std::atoi(kg) && !g_kv_grow)
            note("IK2_KV_GROW: off (it needs a context past " + std::to_string(kKvGrowFirst) + ", one GPU and one "
                 "sequence, no drafter, NVML and CUDA's virtual memory management)");
    }
    M.V.resize(c.n_visit);
    for (int v = 0; v < c.n_visit; ++v) {
        Visit& Vi = M.V[v];
        if (c.n_pass == 1 || v < c.core0) Vi.l = v;
        else if (v < c.core0 + c.n_pass * n_core) Vi.l = c.core0 + (v - c.core0) % n_core, Vi.pass = (v - c.core0) / n_core;
        else Vi.l = v - (c.n_pass - 1) * n_core;
        const Layer& Ly = M.L[Vi.l];
        use_dev(Ly.dev);
        Vi.kv_cap = Ly.sliding ? std::min(ctx, c.window + std::max(kv_chunk, ik2::draft::kBlock))
                               : (g_parallel > 1 ? g_kv_total_pages * k::kKvPageSize : ctx);
        const size_t kv_rows = Ly.sliding ? (size_t) g_parallel * Vi.kv_cap : (size_t) Vi.kv_cap;
        if (g_kv_grow && !Ly.sliding) {   // (a reserved range each, its memory as the conversation reaches it)
            const size_t row_b = (size_t) KD * (g_kv_fp8 ? 1 : 2);
            uint8_t* k = kv_grow_alloc(kv_rows, row_b);
            uint8_t* vv = kv_grow_alloc(kv_rows, row_b);
            if (!k || !vv) die("IK2_KV_GROW: no address range for a layer's KV rows (IK2_KV_GROW=0: as before)");
            if (g_kv_fp8) Vi.kc8 = k, Vi.vc8 = vv;
            else Vi.kc = (uint16_t*) k, Vi.vc = (uint16_t*) vv;
        } else if (g_kv_fp8) {
            Vi.kc8 = kv_alloc<uint8_t>(kv_rows * KD, Ly.sliding);
            Vi.vc8 = kv_alloc<uint8_t>(kv_rows * KD, Ly.sliding);
        } else {
            Vi.kc = kv_alloc<uint16_t>(kv_rows * KD, Ly.sliding);
            Vi.vc = kv_alloc<uint16_t>(kv_rows * KD, Ly.sliding);
        }
        Vi.h_k = dalloc<float>((size_t) g_parallel * 3 * KD);
        Vi.h_v = dalloc<float>((size_t) g_parallel * 3 * KD);
        Vi.h_attn = dalloc<float>((size_t) g_parallel * 3 * C);
        Vi.h_mlp = dalloc<float>((size_t) g_parallel * 3 * C);
    }
    if (g_kv_grow) {
        // (IK2_KV_GROW_FIRST: the rows backed at load, kKvGrowFirst - fewer to see a conversation's growth soon)
        const int first = getenv("IK2_KV_GROW_FIRST") ? std::max(256, atoi(getenv("IK2_KV_GROW_FIRST"))) : kKvGrowFirst;
        if (!kv_grow_map(first)) die("IK2_KV_GROW: no VRAM for the context's first rows (IK2_KV_GROW=0: as before)");
        size_t all = 0;
        for (const auto& r : g_kvg) all += r.bytes;
        note("the context's rows backed as the conversation reaches them: " + std::to_string(g_kvg_rows) + " of " +
             std::to_string(g_kvg_cap) + " now (" + std::to_string((g_kvg.size() * g_kvg_rows * g_kvg_row_b) >> 20) +
             " of " + std::to_string(all >> 20) + " MiB)");
    }
    c.n_rows = (int) (S.info("output.weight")->elements() / C);
    M.out_w = load_mat(S, "output.weight", c.n_rows, (int) C);
    if (g_dense_q8) {   // (a layer's largest; the head's logits go a token at a time over its blocks)
        g_w16_n = (2 * HD + 2 * KD + (size_t) c.H * c.d_rel) * C;
        g_w16 = dalloc<uint16_t>(g_w16_n);
    }
    M.out_norm = load_f32(S, "output_norm.weight", C);
    M.out_res_score = load_f32(S, rw ? "output_res_query.weight" : "output_res_score.weight", C);
    M.embd = S.data("token_embd.weight");
    M.embd_type = (int) S.info("token_embd.weight")->type;
    if (!k::block_values(M.embd_type)) die("token_embd's type");
    if (g_stage) cudaFree(g_stage), g_stage = nullptr, g_stage_bytes = 0;
    {
        size_t kv_bytes = 0;
        for (const auto& Vi : M.V) {
            const size_t mult = M.L[Vi.l].sliding ? (size_t) g_parallel : 1;
            kv_bytes += mult * (size_t) Vi.kv_cap * KD * (g_kv_fp8 ? 1 : 2) * 2;
        }
        if (g_parallel > 1)
            std::printf("kv cache: %s (%.2f GiB across %d layer%s, parallel=%d, paged global pool=%d pages x %d)\n",
                        g_kv_fp8 ? "FP8 E4M3" : "FP16", kv_bytes / 1073741824.0, c.n_visit,
                        c.n_pass > 1 ? " visits" : "s", g_parallel, g_kv_total_pages, k::kKvPageSize);
        else
            std::printf("kv cache: %s (%.2f GiB across %d layer%s)\n", g_kv_fp8 ? "FP8 E4M3" : "FP16",
                        kv_bytes / 1073741824.0, c.n_visit, c.n_pass > 1 ? " visits" : "s");
        std::fflush(stdout);
    }
    size_t fr = 0, tot = 0;
    for (int d = 0; d < n_gpu; ++d) {
        use_dev(d);
        CU(cudaMemGetInfo(&fr, &tot));
        std::printf("dense weights in VRAM: %.1f s; GPU %d: %.1f GiB of %.1f free\n", now() - t_dense, d,
                    fr / 1073741824.0, tot / 1073741824.0);
        std::fflush(stdout);
    }

    // the experts into pinned host memory: the allocations, then the reads, several files at once.  IK2_HOST=mmap:
    // read where the files are mapped instead (pageable: slower copies, no 323 GiB of host memory - for several
    // GPUs whose caches hold most of the experts)
    const double t_host = now();
    Pinned pin;
    double t_alloc = 0;
    // (the resident path keeps every expert in VRAM, so no pinned host copy is needed: the experts go from where the
    //  files are mapped straight to their slots, and stay in the page cache for the next load - IK2_HOST=pinned: as
    //  for the other models)
    const bool host_mmap = getenv("IK2_HOST") ? std::string(getenv("IK2_HOST")) == "mmap" : g_fast_want;
    if (host_mmap) {
        if (g_pool) die("IK2_HOST=mmap with the CPU lane");
        for (const auto& J : exp_jobs) {
            Layer& Ly = M.L[J.l];
            const uint8_t* p = S.data(J.name);
            for (size_t i = 0; i < J.roles.size(); ++i) Ly.host[J.roles[i]] = p + i * Ly.eb[J.roles[i]];
            {   // (read ahead: a cold file otherwise comes in a page fault at a time)
                const size_t pg = 4096, a0 = (size_t) p & ~(pg - 1);
                const size_t len = (size_t) p - a0 + tensor_bytes(*S.info(J.name));
#ifdef _WIN32
                WIN32_MEMORY_RANGE_ENTRY entry{(void*) a0, len};
                PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
#else
                ::madvise((void*) a0, len, MADV_WILLNEED);
#endif
            }
        }
        std::printf("experts: read where the files are mapped (IK2_HOST=mmap)\n");
        std::fflush(stdout);
    } else {
        // Pinned host memory: anonymous mappings read into and then registered with CUDA, a layer as soon as its
        // reads are done (323 GiB in ~60 s from VAST); IK2_ALLOC=hostalloc: cudaHostAlloc instead, which pins at
        // ~3 GiB/s (the driver serializes it; 110-190 s)
        bool use_mmap_reg = !(getenv("IK2_ALLOC") && std::string(getenv("IK2_ALLOC")) == "hostalloc");
        if (use_mmap_reg) {
            const size_t probe_bytes = 2ULL << 20;
            void* mp = ik2_anon_alloc(probe_bytes);
            if (!mp) {
                use_mmap_reg = false;
            } else {
                *((volatile uint8_t*) mp) = 0;
                if (cudaHostRegister(mp, probe_bytes, cudaHostRegisterPortable) != cudaSuccess) {
                    cudaGetLastError();
                    use_mmap_reg = false;
                } else {
                    CU(cudaHostUnregister(mp));
                }
                ik2_anon_free(mp, probe_bytes);
            }
        }
        pin.blocks.resize(c.n_layer);
        if (use_mmap_reg) {
            for (int l = 0; l < c.n_layer; ++l) {
                const Layer& Ly = M.L[l];
                const size_t slot_bytes = Ly.eb[0] + Ly.eb[1] + Ly.eb[2];
                const size_t layer_bytes = (size_t) c.E * slot_bytes;
                void* p = ik2_anon_alloc(layer_bytes);
                if (!p) {
                    for (int k = 0; k < l; ++k) ik2_anon_free(pin.blocks[k].ptr, pin.blocks[k].bytes);
                    pin.blocks.assign(c.n_layer, {});
                    use_mmap_reg = false;
                    break;
                }
                pin.blocks[l] = {p, layer_bytes, true, false};
            }
        }
        // (pinned: the allocations and the reads overlap - a layer's reads start as soon as its buffer exists;
        // IK2_ALLOC_THREADS threads allocate, default 1)
        std::vector<std::atomic<int>> ready(c.n_layer);
        for (auto& r : ready) r.store(use_mmap_reg ? 1 : 0);
        for (int l = 0; l < c.n_layer; ++l) {
            Layer& Ly = M.L[l];
            const size_t slot_bytes = Ly.eb[0] + Ly.eb[1] + Ly.eb[2];
            Ly.host_contig = true;
            Ly.slot_bytes = slot_bytes;
            Ly.stride[0] = Ly.stride[1] = Ly.stride[2] = slot_bytes;
        }
        std::vector<std::thread> alloc_th;
        std::atomic<int> next_alloc{0};
        double t_alloc_end = 0;
        std::atomic<int> alloc_left{use_mmap_reg ? 0 : c.n_layer};
        if (!use_mmap_reg) {
            const int na = std::max(1, getenv("IK2_ALLOC_THREADS") ? std::atoi(getenv("IK2_ALLOC_THREADS")) : 1);
            for (int t = 0; t < na; ++t)
                alloc_th.emplace_back([&]() {
                    for (;;) {
                        const int l = next_alloc++;
                        if (l >= c.n_layer) return;
                        const size_t layer_bytes = (size_t) c.E * M.L[l].slot_bytes;
                        void* p = nullptr;
                        CU(cudaHostAlloc(&p, layer_bytes, cudaHostAllocPortable));
                        pin.blocks[l] = {p, layer_bytes, false, false};
                        ready[l].store(1, std::memory_order_release);
                        if (--alloc_left == 0) t_alloc_end = now();
                    }
                });
        }
        auto wait_layer = [&](int l) {
            while (!ready[l].load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            Layer& Ly = M.L[l];
            uint8_t* buf = (uint8_t*) pin.blocks[l].ptr;
            Ly.host[0] = buf;
            Ly.host[1] = buf + Ly.eb[0];
            Ly.host[2] = buf + Ly.eb[0] + Ly.eb[1];
        };
        std::vector<std::atomic<int>> jobs_left(c.n_layer);
        for (auto& v : jobs_left) v.store(0);
        for (const auto& J : exp_jobs) ++jobs_left[J.l];
        std::mutex reg_m;
        std::condition_variable reg_cv;
        std::deque<int> reg_q;
        int reg_fail = 0;
        std::thread reg_th;
        if (use_mmap_reg)
            reg_th = std::thread([&]() {   // registers each layer once its reads are done, while the others are read
                for (int done = 0; done < c.n_layer; ++done) {
                    int l;
                    {
                        std::unique_lock<std::mutex> lk(reg_m);
                        reg_cv.wait(lk, [&] { return !reg_q.empty(); });
                        l = reg_q.front();
                        reg_q.pop_front();
                    }
                    if (cudaHostRegister(pin.blocks[l].ptr, pin.blocks[l].bytes, cudaHostRegisterPortable) == cudaSuccess)
                        pin.blocks[l].registered = true;
                    else
                        cudaGetLastError(), ++reg_fail;
                }
            });
        auto layer_read = [&](int l) {
            if (!use_mmap_reg) return;
            {
                std::lock_guard<std::mutex> lk(reg_m);
                reg_q.push_back(l);
            }
            reg_cv.notify_one();
        };
        for (int l = 0; l < c.n_layer; ++l)
            if (jobs_left[l].load() == 0) layer_read(l);
        std::vector<std::thread> th;
        std::atomic<int> next{0};
        for (int t = 0; t < threads; ++t)
            th.emplace_back([&]() {
                for (;;) {
                    const int j = next++;
                    if (j >= (int) exp_jobs.size()) return;
                    const auto& J = exp_jobs[j];
                    wait_layer(J.l);
                    const Layer& Ly = M.L[J.l];
                    const size_t role_off = J.roles[0] == 0 ? 0 : (J.roles[0] == 1 ? Ly.eb[0] : Ly.eb[0] + Ly.eb[1]);
                    const size_t exp_bytes = tensor_bytes(*S.info(J.name)) / c.E;
                    uint8_t* dst = (uint8_t*) pin.blocks[J.l].ptr + role_off;
                    read_into_strided(S.paths[S.file_of(J.name)], S.file_offset(J.name), c.E, exp_bytes,
                                      Ly.slot_bytes, dst);
                    if (--jobs_left[J.l] == 0) layer_read(J.l);
                }
            });
        for (auto& t : alloc_th) t.join();
        for (auto& t : th) t.join();
        for (int l = 0; l < c.n_layer; ++l) wait_layer(l);   // (host[] of layers no job read)
        t_alloc = (use_mmap_reg ? 0.0 : t_alloc_end - t_host);
        const double t_read = now() - t_host - t_alloc;   // (the reads left after the last allocation)
        double t_pin = 0;
        if (use_mmap_reg) {
            const double tp0 = now();
            reg_th.join();   // (the layers read last are still registering)
            t_pin = now() - tp0;
            if (reg_fail > 0)
                std::fprintf(stderr, "maya-ik2: warning: cudaHostRegister failed on %d layers (running pageable)\n",
                             reg_fail);
        }
        if (use_mmap_reg) {
            std::printf("experts in pinned (mmap+register) memory: %.1f GiB; allocating %.1f s, reading %.1f s "
                        "(%.2f GiB/s), pinning %.1f s\n",
                        host_total / 1073741824.0, t_alloc, t_read, host_total / 1073741824.0 / t_read, t_pin);
        } else {
            std::printf("experts in pinned memory: %.1f GiB; allocating %.1f s, reading %.1f s (%.2f GiB/s)\n",
                        host_total / 1073741824.0, t_alloc, t_read, host_total / 1073741824.0 / t_read);
        }
        std::fflush(stdout);
    }

    // the drafter (before the expert cache takes what VRAM is left)
    ik2::draft::Drafter* drafter = nullptr;
    uint16_t* draft_head = M.out_w.f16;
    if (!draft_path.empty()) {
        if (n_gpu != 1) die("--draft: one GPU only so far");
        if (!draft_head && M.out_w.q8) {   // (a Q8_0 head: an FP16 copy for the drafter's base logits and its fold)
            const size_t n = (size_t) c.n_rows * c.C;
            draft_head = dalloc<uint16_t>(n);
            k::decode_q8p_f16(M.out_w.q8, M.out_w.q8d, n, draft_head, g_s);
        }
        if (!draft_head) die("--draft: the output head is neither FP16 nor planar Q8_0");
        g_final_tap = c.n_pass == 1 ? 7 : 3;
        const double t0 = now();
        try {
            drafter = ik2::draft::load(draft_path, c.C, ctx, g_blas, g_s);
            ik2::draft::fold(drafter, draft_head, c.n_rows);
        } catch (const std::exception& e) {
            die(e.what());
        }
        if (M.out_w.q8 && draft_head != M.out_w.f16) {   // (the FP16 copy was the fold's: the base logits from the blocks)
            ik2::draft::set_head_q8(drafter, M.out_w.q8, M.out_w.q8d);
            CU(cudaStreamSynchronize(g_s));
            CU(cudaFree(draft_head));
            draft_head = nullptr;
        }
        g_taps_ld = std::max(chunk, ik2::draft::kBlock);
        g_taps = dalloc<float>((size_t) (g_final_tap + 1) * g_taps_ld * c.C);
        for (auto& Vi : M.V) {
            const size_t cc[4] = {KD, KD, C, C};
            for (int i = 0; i < 4; ++i) {
                Vi.rec_old[i] = dalloc<float>(3 * cc[i]);
                Vi.rec_x[i] = dalloc<float>((size_t) ik2::draft::kBlock * cc[i]);
            }
        }
        std::printf("drafter: %s, %.2f GiB of VRAM, %.1f s\n", draft_path.c_str(),
                    ik2::draft::bytes(drafter) / 1073741824.0, now() - t0);
    }

    if (getenv("IK2_SUFFIX") && n_gpu == 1 && g_fast_want && !drafter)
        suffix_window = std::min({std::max(0, atoi(getenv("IK2_SUFFIX"))), chunk, 128});
    if (suffix_window >= 8) {
        for (auto& v : M.V) {
            const size_t cc[] = {KD, KD, C, C};
            for (int j = 0; j < 4; ++j) {
                v.rec_old[j] = dalloc<float>(3 * cc[j]);
                v.rec_x[j] = dalloc<float>((size_t)suffix_window * cc[j]);
            }
        }
        std::printf("suffix verification: up to %d inputs per target forward\n", suffix_window);
    } else
        suffix_window = 0;

    // the work buffers and the expert cache, a set a GPU
    for (int d = 0; d < n_gpu; ++d) {
    use_dev(d);
    CU(cudaMemGetInfo(&fr, &tot));
    Work& W = g_dev[d].W;
    W.Tm = std::max(chunk, 1);
    W.ctx = ctx;
    W.nk_max = std::min(ctx, ctx);
    // Tokens a layer-major prefill pass (every expert not in VRAM streams in once a pass): 16384 when there is room
    // (a pass's scratch is ~280 KB a token: 4.6 GB, taken from the expert cache), else 4096.
    // (a looped model's prompts go through forward(): forward_prefill_sup has no loop yet)
    // ... nor the resident path's models: a pass borrows cache slots, which would evict experts
    W.T_sup = ((n_gpu == 1 || dual()) && draft_path.empty() && c.n_pass == 1 && !g_fast_want && fr >= (20ULL << 30)) ? (fr >= (60ULL << 30) ? 16384 : 4096) : 0;
    // IK2_SUP=N: tokens a layer-major prefill pass (each pass streams every expert not in the cache once)
    if (W.T_sup > 0 && getenv("IK2_SUP")) W.T_sup = std::max(W.Tm, std::atoi(getenv("IK2_SUP")));
    const size_t Tm = W.Tm, S8 = Tm * c.K;
    const size_t T_buf = std::max(Tm, (size_t) W.T_sup), S_buf = T_buf * c.K;
    W.blk_ld = T_buf;
    for (float** p : {&W.h, &W.r, &W.tmp})
        *p = work_alloc<float>(T_buf * C);
    for (float** p : {&W.xq, &W.xk, &W.xv})
        *p = work_alloc<float>(Tm * C);
    W.res = W.a = nullptr;   // (read nowhere)
    W.q = work_alloc<float>(Tm * HD), W.gate = work_alloc<float>(Tm * HD), W.o = work_alloc<float>(Tm * HD);
    W.kk = work_alloc<float>(Tm * KD), W.vv = work_alloc<float>(Tm * KD), W.kconv = work_alloc<float>(Tm * KD);
    W.vconv = work_alloc<float>(Tm * KD);
    W.rr = work_alloc<float>(Tm * c.H * c.d_rel), W.sink = work_alloc<float>(Tm * c.H);
    W.dyn =
        work_alloc<float>(2 * Tm * c.KV * 4); // (a full layer's dynamic taps: k's, and on the resident path v's beside)
    W.lg_cap = std::max((size_t) 8 * c.H * (size_t) ctx + (size_t) 8 * c.H * 128 * 130, (size_t) 64 << 20);
    const bool flash_only = g_flash && c.D == 128 && (!getenv("IK2_RELB") || atoi(getenv("IK2_RELB")));
    if (flash_only && g_fast_want) W.lg_cap = std::max((size_t)64 << 20, (size_t)8 * c.H * 128 * 130);
    W.lg = work_alloc<float>(W.lg_cap, 72ULL << 20);
    W.blocks = work_alloc<float>((size_t)(c.n_layer / c.block + 1) * T_buf * C);
    W.x16 = work_alloc<uint16_t>(Tm * std::max(C, HD)), W.xk16 = work_alloc<uint16_t>(Tm * C),
    W.xv16 = work_alloc<uint16_t>(Tm * C);
    if (W.T_sup > 0 || dual()) W.xq16_sup = work_alloc<uint16_t>(T_buf * C);
    if (!getenv("IK2_RELB") || std::atoi(getenv("IK2_RELB"))) {
        W.relb_ext = std::max(c.extent, c.extent_swa);
        W.relb = work_alloc<float>((size_t)Work::kRelbRows * c.H * W.relb_ext);
    }
    if (g_kv_fp8 && !(flash_only && g_fast_want)) {
        W.kv_tmp_cap = std::min(ctx, 32768);
        W.kv_k16 = work_alloc<uint16_t>((size_t)W.kv_tmp_cap * KD);
        W.kv_v16 = work_alloc<uint16_t>((size_t)W.kv_tmp_cap * KD);
    }
    W.pos = work_alloc<int>(T_buf);
    W.rlog = work_alloc<float>(T_buf * c.E), W.route_d = work_alloc<int>(S_buf * 2);
    W.ex16 = work_alloc<uint16_t>(T_buf * C),
    W.w16 = work_alloc<uint16_t>((size_t)2 * c.F * C); // (one expert's tokens)
    W.h16 = work_alloc<uint16_t>(std::max<size_t>(64, T_buf) * c.F);
    W.gu32_bytes = 4 * std::max({S8 * 2 * (size_t) c.F,
                  Tm * std::max<size_t>(2 * HD + 2 * KD + (size_t) c.H * c.d_rel + c.H,
                                        (2 * HD + (size_t) c.H * c.d_rel + c.H) + 2 * (KD + (size_t) c.KV * 4)),
                  T_buf * 2 * (size_t) c.F, (W.lg_cap + 1) / 2});
    W.gu32 = work_alloc<float>(W.gu32_bytes / 4);
    W.qkv = W.gu32;
    W.lg16 = (uint16_t*) W.gu32;
    W.y32 = work_alloc<float>(std::max<size_t>(64, T_buf) * C);
    if (g_tp)
        W.tp_h = work_alloc<uint16_t>(std::max<size_t>(64, S_buf) *
                                      c.F); // (one expert's tokens; the token path's <= 64 rows)
    W.wtr = work_alloc<float>(S_buf);
    W.sg = work_alloc<float>(S_buf), W.su = work_alloc<float>(S_buf), W.wt = work_alloc<float>(S_buf);
    W.gidx = work_alloc<int>(S_buf), W.inv = work_alloc<int>(S_buf);
    W.blob = work_alloc<const uint8_t*>(S8), W.tok = work_alloc<int>(S8);
    for (int i = 0; i < Work::kPackRing; ++i) {
        CU(cudaHostAlloc(&W.pack_h[i], 8192, cudaHostAllocPortable));
        W.pack_d[i] = work_alloc<uint8_t>(8192);
        if (g_pool) CU(cudaHostAlloc(&W.y_h[i], (size_t) 64 * C * 4, cudaHostAllocPortable));
    }
    if (W.T_sup > 0 || dual() || g_taps || g_lend_chunk <= (int) Tm) g_lend_chunk = 0;
    else g_lend_chunk = std::min(g_lend_chunk, ctx);
    // (a lent scratch can take up to ctx tokens a pass; a lent chunk up to g_lend_chunk)
    W.T_host = (int) std::max<size_t>({T_buf, W.T_sup > 0 ? (size_t) ctx : 0, (size_t) g_lend_chunk});
    const size_t S_host = (size_t) W.T_host * c.K;
    for (int i = 0; i < 2; ++i) {
        CU(cudaHostAlloc(&W.gidx_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.inv_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.sg_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.su_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.wt_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.wtr_h[i], S_host * 4, cudaHostAllocPortable));
    }
    CU(cudaHostAlloc(&W.x_h, (size_t) 8 * C * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.emb_h, (size_t) W.T_host * C * 4, cudaHostAllocPortable));   // (Tm, or a lent chunk's)
    CU(cudaHostAlloc(&W.pos_h, (size_t) W.T_host * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.route_h, S_host * 8, cudaHostAllocPortable));
    W.argmax_d = work_alloc<int>(Tm);
    CU(cudaHostAlloc(&W.argmax_h, (size_t) W.T_host * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.logits_h, (size_t) c.n_rows * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.cand_h, (size_t) (2 + 2 * kCandCap) * 4, cudaHostAllocPortable));
    {   // (IK2_RG_SLOTS: the slots - tokens x picks - up to which a prompt's experts go by groups; 0: never)
        // (96 tokens by default: past ~128 the FP16 GEMMs are the faster way)
        const int want = getenv("IK2_RG_SLOTS") ? std::atoi(getenv("IK2_RG_SLOTS")) : 96 * c.K;
        W.rg_slots = std::max(0, std::min(want, (int) std::max<size_t>(64, T_buf)));
        W.rg_groups = c.E + W.rg_slots / k::kGroupMax;
        W.rg_bytes = (size_t) W.rg_groups * (8 + 4 + 8 * k::kGroupMax) + (size_t) W.rg_slots * 16;
        CU(cudaHostAlloc(&W.rg_h, W.rg_bytes, cudaHostAllocPortable));
        W.rg_d = work_alloc<uint8_t>(W.rg_bytes);
    }
    W.cand_d = work_alloc<int>(2 + 2 * kCandCap);
    W.cand_part = work_alloc<int>(k::cand_scratch(c.n_vocab));
    const int n_ev = (c.E + Work::kMissBatch - 1) / Work::kMissBatch;
    W.miss_ev.resize(n_ev);
    for (int i = 0; i < n_ev; ++i) CU(cudaEventCreateWithFlags(&W.miss_ev[i], cudaEventDisableTiming));
    for (int r = 0; r < Work::kPfRing; ++r) {
        W.pf_evs[r].resize(n_ev);
        for (int i = 0; i < n_ev; ++i) CU(cudaEventCreateWithFlags(&W.pf_evs[r][i], cudaEventDisableTiming));
    }
    W.cnt.assign(c.E + 1, 0);
    W.start.assign(c.E + 1, 0);
    W.fill.assign(c.E + 1, 0);
    W.hit_exps.reserve(c.E);
    W.miss_exps.reserve(c.E);
    W.slot_ptrs.assign(c.E, nullptr);
    W.seen_stamp.assign(c.E, 0);
    W.gi_stamp.assign(c.E, 0);
    W.seen_late.assign(c.E, 0);
    W.gi_idx.assign(c.E, 0);
    W.logits = dalloc<float>((size_t) 16 * c.n_rows);
    if (c.n_pass > 1) {
        W.lp_pre = work_alloc<float>(Tm * C);
        W.lp_bank = work_alloc<float>((size_t)(n_core / c.block) * Tm *
                                      C); // (the pass's blocks after its first, its final stream)
        W.lp_msg = work_alloc<float>(4 * Tm * C);
        W.lp_msg_all = dalloc<float>((size_t) n_core * 4 * C);
        W.lp_in = work_alloc<float>(3 * Tm * C);
        W.lp_g = work_alloc<float>(3 * Tm * (2 * (size_t)c.rank + 2));
        W.lp_a = work_alloc<float>(3 * Tm * (size_t)c.rank);
        W.lp_f = work_alloc<float>(2 * Tm * C);
    }
    for (auto& Vi : M.V) {   // the conv histories start at zero
        if (M.L[Vi.l].dev != d) continue;
        CU(cudaMemset(Vi.h_k, 0, (size_t) g_parallel * 3 * KD * 4));
        CU(cudaMemset(Vi.h_v, 0, (size_t) g_parallel * 3 * KD * 4));
        CU(cudaMemset(Vi.h_attn, 0, (size_t) g_parallel * 3 * C * 4));
        CU(cudaMemset(Vi.h_mlp, 0, (size_t) g_parallel * 3 * C * 4));
    }
    ExpertCache& EC = g_dev[d].EC;
    g_vram_log = getenv("IK2_VRAM_LOG") && std::atoi(getenv("IK2_VRAM_LOG"));
    g_nvml.open(d);
    g_host_placed.open(d);
    vram_log("before the expert cache");
    CU(cudaMemGetInfo(&fr, &tot));
    if (g_vram_log) std::fprintf(stderr, "vram: CUDA sees %zu MiB free of %zu\n", fr >> 20, tot >> 20);
    {   // IK2_VRAM_FOLLOW (above vram_follow): on by default where it can be - NVML's count of the GPU's memory, one
        // GPU and one sequence, the cache in plain VRAM, CUDA's virtual memory management
        const char* fe = getenv("IK2_VRAM_FOLLOW");
#ifdef _WIN32
        const bool want = !(fe && !std::atoi(fe));
#else
        // (elsewhere no driver moves a buffer to host memory: asked for only - and with IK2_KV_GROW, unless set to 0:
        //  the context's rows get their memory from the cache as the conversation grows, which only the follower gives
        //  back.  Without it an NVIDIA L4 with 7 or 15 GiB free stopped at the first rows past 8,192 of a 32K prompt:
        //  "IK2_KV_GROW: no VRAM for the context's rows 8192 - 33792")
        const bool want = fe ? std::atoi(fe) != 0 : g_kv_grow;
#endif
        uint64_t t_ = 0, u_ = 0;
        const bool can = n_gpu == 1 && g_parallel == 1 && !dual() && !g_tp && !g_ep && !g_managed_experts && !g_fast_want &&
                         g_nvml.memory(t_, u_) && g_vmm.open(d);
        g_follow = want && can;
        EC.follow = g_follow;
        if (getenv("IK2_FOLLOW_FREE_MIB")) g_follow_free = (int64_t) std::max(0, atoi(getenv("IK2_FOLLOW_FREE_MIB"))) << 20;
        if (const char* v = getenv("MAYA_GLM_VISION_LEND_MB"))   // (the on-demand image encoder's need: vision_lend_cmd)
            g_vis_need = (int64_t) std::max(0LL, std::atoll(v)) << 20;
        if (fe && std::atoi(fe) && !can)
            note("IK2_VRAM_FOLLOW: off (it needs NVML, one GPU and one sequence, and CUDA's virtual memory management)");
    }
    // (what is left free: 2 GiB beside a cache that streams experts in and out; a quarter of one when every expert
    //  stays in VRAM - nothing more is allocated but a token's graph)
    // (IK2_ROOM_MIB overrides the streaming reserve: an 8 GB card has no 2 GiB to spare beside the cache)
    // (IK2_ROOM_MIB=auto: 256 MiB when the cache follows the GPU's free memory, which then gives back what the desktop
    //  takes later; without that, IK2_ROOM_DISPLAY_MIB - 384 - when a monitor is on this GPU, 256 when none is.  On an
    //  RTX 5070 Laptop with a 4K monitor on its HDMI port 256 left one start in four at 12-21 tok/s, 384 none)
    const char* room_env = getenv("IK2_ROOM_MIB");
    size_t room;
    if (room_env && !std::strcmp(room_env, "auto")) {
        const int disp = g_follow ? -1 : display_active(d);
        const int mib = disp == 1 ? (getenv("IK2_ROOM_DISPLAY_MIB") ? std::max(0, atoi(getenv("IK2_ROOM_DISPLAY_MIB"))) : 384)
                                  : 256;
        room = (size_t) mib << 20;
        note("VRAM left free beside the expert cache, GPU " + std::to_string(d) + ": " + std::to_string(mib) + " MiB (" +
             (g_follow ? "the cache follows the GPU's free memory, " + std::to_string(g_follow_free >> 20) + " MiB kept free"
              : disp == 1 ? std::string("a monitor is on this GPU")
              : disp == 0 ? std::string("no monitor on this GPU")
                          : std::string("monitor not known")) + ")");
    } else {
        room = room_env      ? (size_t) std::max(0, atoi(room_env)) << 20
               : g_fast_want ? (size_t) 256 << 20
                             : (size_t) 2 << 30;
    }
    size_t budget = std::min((size_t) (cache_gb * 1073741824.0), fr > room ? fr - room : (size_t) 0);
    if (g_follow) {
        // (under WDDM CUDA's free memory is Windows' budget for the process less its use, not what the GPU has: with
        //  a desktop that holds more than that budget allows for, a cache sized from it overflows the GPU, and its
        //  last chunk lands in host memory - read over PCIe from then on: 24-26 tok/s instead of 36-38.  So the
        //  cache also leaves IK2_FOLLOW_FREE_MIB of what NVML says the GPU has free)
        uint64_t t_ = 0, u_ = 0;
        if (g_nvml.memory(t_, u_)) {
            const int64_t phys = (int64_t) t_ - (int64_t) u_ - g_follow_free;
            if (phys < (int64_t) budget) {
                // (at least half CUDA's: a GPU that full at load is the follower's to deal with, not a refusal to load)
                const size_t b = std::max((size_t) std::max<int64_t>(phys, 0), budget / 2);
                note("the expert cache sized from the GPU's free memory: " + std::to_string(b >> 20) + " MiB, not the " +
                     std::to_string(budget >> 20) + " CUDA's count allows");
                budget = b;
            }
        }
        // (this process's memory in host memory before the cache: the pinned experts.  The reference stays this
        //  load-time count, not one taken after a request: a cache that overflowed the GPU at load has its last chunks
        //  in host memory from the start, and only a count from before it sees them)
        uint64_t n_ = 0;
        if (g_host_placed.bytes(n_)) g_follow_host_ref = (int64_t) n_;
    }
    EC.tp = g_tp ? d : -1;
    EC.init(M.L, dual() ? -1 : d, c.n_layer, c.E, budget);
    {
        const bool want = getenv("IK2_KV_LEND") && std::atoi(getenv("IK2_KV_LEND"));
        const bool can = g_parallel == 1 && n_gpu == 1 && !dual() && !g_tp && !g_ep && draft_path.empty() &&
                         !g_kv_managed && !g_managed_experts && !g_kv_grow;
        if (want && g_kv_grow)   // (the unused rows have no memory to lend: the cache has it instead)
            note("IK2_KV_LEND: off - IK2_KV_GROW gives the cache the memory of the rows the conversation has not reached");
        else if (want && !can) std::printf("IK2_KV_LEND: off (one GPU, one sequence, no drafter, no managed memory)\n");
        g_kvx_log = getenv("IK2_KVX_LOG") && std::atoi(getenv("IK2_KVX_LOG"));
        kvx_setup(M, EC, want && can);
    }
    vram_log("after the expert cache");
    std::printf("expert cache, GPU %d: %d slots across %zu pools (%.1f GiB); load %.1f s in all\n", d, EC.total_slots(),
                EC.pools.size(), EC.total_bytes() / 1073741824.0, now() - t_start);
    for (size_t p = 0; p < EC.pools.size(); ++p)
        std::printf("  pool %zu: %d slots of %.1f MiB (%.1f GiB, %d layers)\n", p, EC.pools[p].n_slots,
                    EC.pools[p].slot_bytes / 1048576.0,
                    (double) EC.pools[p].n_slots * EC.pools[p].slot_bytes / 1073741824.0, EC.pools[p].n_layers);
    const char* wf = getenv("IK2_WARM");
    if ((wf && *wf) || g_ep) {   // the cache filled with the most picked experts (IK2_POP_OUT's file or all owned for EP)
        FILE* in = (wf && *wf) ? std::fopen(wf, "rb") : nullptr;
        int32_t hdr[2] = {0, 0};
        std::vector<uint64_t> cnt;
        if (in && std::fread(hdr, 4, 2, in) == 2 && hdr[0] == c.n_layer && hdr[1] == c.E) {
            cnt.resize((size_t) c.n_layer * c.E);
            if (std::fread(cnt.data(), 8, cnt.size(), in) != cnt.size()) cnt.clear();
        }
        if (in) std::fclose(in);
        if (cnt.empty() && g_ep) cnt.assign((size_t) c.n_layer * c.E, 1);
        if (cnt.empty()) {
            std::printf("warm: the cache starts empty\n");
        } else {
            const double tw = now();
            const uint64_t m0 = EC.misses, b0 = EC.bytes_up;
            int n = 0;
            for (size_t p = 0; p < EC.pools.size(); ++p) {
                std::vector<int> idx;
                for (int l = 0; l < c.n_layer; ++l)
                    if (EC.layer_pool[l] == (int) p)
                        for (int e = 0; e < c.E; ++e)
                            if (!g_ep || ep_owner(l, e) == d) idx.push_back(l * c.E + e);
                // the most picked first; the chosen ones then go in least picked first, so that the evictions that
                // start from the oldest take the least picked
                std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
                const int k = std::min((int) idx.size(), EC.pools[p].n_active);
                for (int i = k - 1; i >= 0; --i) {
                    const int l = idx[i] / c.E, e = idx[i] % c.E;
                    EC.get(M.L[l], l, e, EC.tick, g_cs, nullptr, true, true);
                    ++n;
                }
            }
            CU(cudaStreamSynchronize(g_cs));
            ++EC.tick;   // (taken in the tick the first prefetch uses, they would all count as in use: none evictable)
            // the profile also seeds the prefetch's picture of which experts a pass uses (W.use, as 100k picks a
            // layer): without it the first long-enough request prefetches all 18k experts
            W.use.assign((size_t) c.n_layer * c.E, 0), W.use_tot.assign(c.n_layer, 0);
            for (int l = 0; l < c.n_layer; ++l) {
                long double sum = 0;
                for (int e = 0; e < c.E; ++e) sum += cnt[(size_t) l * c.E + e];
                if (sum <= 0) continue;
                for (int e = 0; e < c.E; ++e) {
                    W.use[(size_t) l * c.E + e] = (uint64_t) (100000.0L * cnt[(size_t) l * c.E + e] / sum + 0.5L);
                    W.use_tot[l] += W.use[(size_t) l * c.E + e];
                }
            }
            std::printf("warm: %d experts (%.1f GiB) copied in %.1f s\n", n, (EC.bytes_up - b0) / 1073741824.0,
                        now() - tw);
            EC.misses = m0, EC.bytes_up = b0;
        }
    }
    if (g_fast_want && d == 0) {   // the resident path: every expert in now, and where each is on the device
        auto blocks = [](const Mat& m) { return m.raw || m.q8; };   // (kept as the GGUF's blocks, whole or planar)
        bool all = !EC.pools.empty(), raw = blocks(M.out_w);
        for (const auto& P : EC.pools) all = all && P.n_active >= P.n_layers * c.E;
        for (const auto& Ly : M.L)
            raw = raw && blocks(Ly.wo) && (Ly.sliding ? blocks(Ly.wqkvrg) : (blocks(Ly.wqrg) && blocks(Ly.wk) && blocks(Ly.wv)));
        if (all && raw) {
            const double tw = now();
            const uint64_t m0 = EC.misses, b0 = EC.bytes_up;
            int n = 0;
            for (int l = 0; l < c.n_layer; ++l)
                for (int e = 0; e < c.E; ++e)
                    if (!EC.has(l, e)) EC.get(M.L[l], l, e, EC.tick, g_cs, nullptr, true, true), ++n;
            CU(cudaStreamSynchronize(g_cs));
            ++EC.tick;
            for (int l = 0; l < c.n_layer; ++l) {
                Layer& Ly = M.L[l];
                const auto& P = EC.pools[EC.layer_pool[l]];
                std::vector<const uint8_t*> tab(c.E);
                for (int e = 0; e < c.E; ++e) tab[e] = P.addr[EC.loc[(size_t) l * c.E + e]];
                if (stage_cold)
                    Ly.tier_cold = dalloc<uint8_t>(c.E);
                Ly.tab_blob = dalloc<const uint8_t*>(c.E);
                CU(cudaMemcpy(Ly.tab_blob, tab.data(), (size_t) c.E * sizeof(void*), cudaMemcpyHostToDevice));
                Ly.tab_h = tab;
                for (int r = 0; r < 3; ++r)
                    if (!Ly.scale[r].empty()) Ly.tab_sc[r] = dev_f32(Ly.scale[r]);
            }
            EC.misses = m0, EC.bytes_up = b0;
            g_fast = true;
            std::printf("resident: every expert in VRAM (%d copied in %.1f s); tokens take the resident path%s\n", n,
                        now() - tw, g_graph ? ", a CUDA graph each" : "");
        } else {
            if (!all) {   // (the estimate said yes, the VRAM left after the dense weights and the drafter said no)
                size_t short_b = 0;
                int have = 0, want = 0;
                for (const auto& P : EC.pools) {
                    have += P.n_active, want += P.n_layers * c.E;
                    if (P.n_active < P.n_layers * c.E) short_b += (size_t) (P.n_layers * c.E - P.n_active) * P.slot_bytes;
                }
                size_t per = 0;   // (the K / V bytes of a context position)
                for (int l = 0; l < c.n_layer; ++l)
                    if (!c.sliding[l] && !g_kv_managed)
                        per += (size_t) (l >= c.core0 && l < c.core1 ? c.n_pass : 1) * c.KV * c.D * (g_kv_fp8 ? 1 : 2) * 2;
                const long less = per ? (long) ((short_b + ((size_t) 256 << 20)) / per + 4095) / 4096 * 4096 : 0;
                char m[400];
                std::snprintf(m, sizeof m, "resident path off: the expert cache holds %d of %d experts (%.2f GiB short)%s;"
                              " decode runs at about half speed%s. --max-context %ld or lower keeps them all in VRAM",
                              have, want, short_b / 1073741824.0, drafter ? " beside the drafter" : "",
                              drafter ? " and the drafter is off" : "", std::max(4096L, (long) ctx - less));
                note(m);
            } else {
                std::printf("resident path off: a dense matrix is not kept as blocks\n");
            }
        }
    }
    std::fflush(stdout);
    }
    if (g_managed_experts) {
        CU(cudaStreamSynchronize(g_s));
        size_t remaining = 0, total = 0;
        CU(cudaMemGetInfo(&remaining, &total));
        // An image encoder can start on demand after the engine comes up.
        const size_t reserve =
            (size_t)(getenv("IK2_HEADROOM_MIB") ? std::max(0, atoi(getenv("IK2_HEADROOM_MIB"))) : 1536) << 20;
        g_kv_room = remaining > reserve ? remaining - reserve : 0;
    }
#ifdef _WIN32
    // The tensors read where the model file is mapped (the dense matrices, now in VRAM) leave their pages in the
    // working set, which the available-RAM figure park_live goes by does not count.  Only those pages are handed
    // back, once: VirtualUnlock on pages that are not locked takes them out of the working set (as mm3_os.hpp's
    // drop_mapped).  token_embd stays: its rows are read on the host every token.  Not with IK2_HOST=mmap, where
    // the experts are the mapping.
    if (!host_mmap) {
        auto drop = [](const uint8_t* p, const uint8_t* q) {   // (the whole pages of [p, q))
            const uintptr_t pg = 4096, lo = ((uintptr_t) p + pg - 1) / pg * pg, hi = (uintptr_t) q / pg * pg;
            if (hi > lo) (void) VirtualUnlock((LPVOID) lo, (SIZE_T) (hi - lo));
        };
        for (const auto& F : S.files) {
            if (F->tensors().empty()) continue;
            const auto& t0 = F->tensors().front();
            const uint8_t* base = F->tensor_data(t0) - t0.offset - F->data_start();
            const uint8_t *lo = base + F->data_start(), *hi = base + F->file_size();
            const strata::TensorInfo* e = F->find("token_embd.weight");
            if (!e) {
                drop(lo, hi);
            } else {
                drop(lo, F->tensor_data(*e));
                drop(F->tensor_data(*e) + tensor_bytes(*e), hi);
            }
        }
    }
#endif
    // the caches' counters, summed over the GPUs
    auto ec_sum = [&](auto f) {
        double v = 0;
        for (auto& D : g_dev) v += (double) f(D.EC);
        return v;
    };

    if (serve && serve_maya && g_parallel > 1) {
        // Multi-slot continuous batching server (--serve --parallel N): speaks Maya's multi protocol
        // ("READY <ctx> stop multi=<N>", GEN/GENI with rid=<id>, PP/T/DONE/ERR with <rid>, STOP <rid>, STOP, QUIT).
        // Global visits share a paged KV pool (g_kv_total_pages x 256 positions); sliding visits and conv histories
        // live per slot [0 .. g_parallel - 1].
        if (eos_ids.empty()) {
            if (const auto* e = S.get("tokenizer.ggml.eos_token_id")) eos_ids.push_back((int) e->u);
            eos_ids.push_back(199999);
        }
#ifndef _WIN32
        std::signal(SIGPIPE, SIG_IGN);
#endif
#ifdef SIGUSR1   // (Windows has no SIGUSR1: the single-request path guards it the same way)
        std::signal(SIGUSR1, on_usr1);
#endif

        auto parse_ints = [](const std::string& t) {
            std::vector<int> v;
            for (const char* p = t.c_str(); *p;) {
                if (*p == '-' && p[1] == 0) break;
                v.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
            return v;
        };

        struct Snap {
            int pos = -1;
            std::vector<std::vector<float>> h;
            std::vector<std::vector<uint8_t>> kv_k, kv_v;
        };
        struct Slot {
            bool busy = false;
            uint64_t last_used = 0;
            std::vector<int> pages;
            std::vector<int> hist;
            std::vector<uint64_t> hist_sig;
            std::vector<float> last_logits;
            std::vector<Snap> snaps;
            int snap_next = 0;
        };
        const size_t kv_elem_b = g_kv_fp8 ? 1 : 2;
        const int snaps_per_slot = 4;
        std::vector<Slot> slots((size_t) g_parallel);
        for (int s = 0; s < g_parallel; ++s) {
            slots[s].snaps.resize((size_t) snaps_per_slot);
            for (auto& sn : slots[s].snaps) {
                sn.kv_k.resize(M.V.size());
                sn.kv_v.resize(M.V.size());
                sn.h.reserve(M.V.size() * 4);
                for (size_t l = 0; l < M.V.size(); ++l) {
                    auto& Ly = bind_visit(M, (int) l, s);
                    const size_t cc[4] = {KD, KD, C, C};
                    for (int i = 0; i < 4; ++i) sn.h.emplace_back(3 * cc[i], 0.0f);
                    if (Ly.sliding && Ly.kv_cap < ctx) {
                        const size_t bytes = (size_t) c.window * KD * kv_elem_b;
                        sn.kv_k[l].resize(bytes);
                        sn.kv_v[l].resize(bytes);
                    }
                }
            }
        }
        std::vector<int> free_pages;
        free_pages.reserve((size_t) g_kv_total_pages);
        for (int p = g_kv_total_pages - 1; p >= 0; --p) free_pages.push_back(p);

        int draft_slot = -1, draft_pos = 0;
        uint64_t lru_clock = 0;
        double t_exp = 0;

        auto sync_slot_pt = [&](int s) {
            if (!g_kv_pt_d || slots[s].pages.empty()) return;
            use_dev(0);
            CU(cudaMemcpyAsync(g_kv_pt_d + (size_t) s * g_kv_max_pages, slots[s].pages.data(),
                               slots[s].pages.size() * sizeof(int), cudaMemcpyHostToDevice, g_s));
        };
        auto trim_slot_pages = [&](int s, int keep_tokens) {
            const int keep_pages = keep_tokens > 0 ? (keep_tokens + k::kKvPageSize - 1) / k::kKvPageSize : 0;
            bool changed = false;
            while ((int) slots[s].pages.size() > keep_pages) {
                free_pages.push_back(slots[s].pages.back());
                slots[s].pages.pop_back();
                changed = true;
            }
            if (changed) sync_slot_pt(s);
        };
        auto snap_copy = [&](int s, Snap& sn, bool save) {
            const size_t cc[4] = {KD, KD, C, C};
            const cudaMemcpyKind kv_dir = save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
            const size_t row_b = (size_t) KD * kv_elem_b;
            for (size_t l = 0; l < M.V.size(); ++l) {
                Layer& Ly = bind_visit(M, (int) l, s);
                use_dev(Ly.dev);
                float* hs[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                for (int i = 0; i < 4; ++i) {
                    float* sv = sn.h[l * 4 + i].data();
                    CU(cudaMemcpyAsync(save ? sv : hs[i], save ? hs[i] : sv, 3 * cc[i] * 4, kv_dir, g_s));
                }
                if (sn.pos > 0 && Ly.sliding && Ly.kv_cap < ctx) {
                    const int w = std::min(sn.pos, c.window);
                    const int k_start = sn.pos - w;
                    const int s0 = k_start % Ly.kv_cap;
                    const int n1 = std::min(w, Ly.kv_cap - s0);
                    const int n2 = w - n1;
                    uint8_t* dk = g_kv_fp8 ? Ly.kc8 : (uint8_t*) Ly.kc;
                    uint8_t* dv = g_kv_fp8 ? Ly.vc8 : (uint8_t*) Ly.vc;
                    uint8_t* hk = sn.kv_k[l].data();
                    uint8_t* hv = sn.kv_v[l].data();
                    CU(cudaMemcpyAsync(save ? hk : dk + (size_t) s0 * row_b, save ? dk + (size_t) s0 * row_b : hk,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    CU(cudaMemcpyAsync(save ? hv : dv + (size_t) s0 * row_b, save ? dv + (size_t) s0 * row_b : hv,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    if (n2 > 0) {
                        CU(cudaMemcpyAsync(save ? hk + (size_t) n1 * row_b : dk,
                                           save ? dk : hk + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                        CU(cudaMemcpyAsync(save ? hv + (size_t) n1 * row_b : dv,
                                           save ? dv : hv + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                    }
                }
            }
            for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
        };
        auto reset_slot = [&](int s) {
            for (auto& sn : slots[s].snaps) sn.pos = -1;
            for (int vis = 0; vis < (int) M.V.size(); ++vis) {
                Layer& Ly = bind_visit(M, vis, s);
                use_dev(Ly.dev);
                CU(cudaMemsetAsync(Ly.h_k, 0, 3 * KD * 4, g_s));
                CU(cudaMemsetAsync(Ly.h_v, 0, 3 * KD * 4, g_s));
                CU(cudaMemsetAsync(Ly.h_attn, 0, 3 * C * 4, g_s));
                CU(cudaMemsetAsync(Ly.h_mlp, 0, 3 * C * 4, g_s));
            }
            slots[s].hist.clear();
            slots[s].hist_sig.clear();
            slots[s].last_logits.clear();
            trim_slot_pages(s, 0);
            if (draft_slot == s) draft_slot = -1;
        };
        auto evict_idle_slot = [&](int exclude_slot) -> bool {
            int victim = -1;
            for (int s = 0; s < g_parallel; ++s) {
                if (s == exclude_slot || slots[s].busy || slots[s].pages.empty()) continue;
                if (victim < 0 || slots[s].last_used < slots[victim].last_used) victim = s;
            }
            if (victim < 0) return false;
            reset_slot(victim);
            return true;
        };
        auto ensure_slot_pages = [&](int s, int max_pos_inclusive) -> bool {
            if (max_pos_inclusive < 0) return true;
            const int need = (max_pos_inclusive >> k::kKvPageShift) + 1;
            if (need > g_kv_max_pages) return false;
            bool added = false;
            while ((int) slots[s].pages.size() < need) {
                if (free_pages.empty() && !evict_idle_slot(s)) return false;
                slots[s].pages.push_back(free_pages.back());
                free_pages.pop_back();
                added = true;
            }
            if (added) sync_slot_pt(s);
            return true;
        };

        std::printf("INFO engine=ik2 engine_kind=ik2 model=Inkling-2 kv=%s ctx=%d gpus=%d resident=%d parallel=%d\n",
                    g_kv_fp8 ? "fp8" : "f16", ctx, n_gpu, g_fast ? 1 : 0, g_parallel);
        for (int s = 0; s < g_parallel; ++s) reset_slot(s);
        CU(cudaStreamSynchronize(g_s));
        std::printf("READY %d stop multi=%d\n", ctx, g_parallel);
        std::fflush(stdout);
        std::fprintf(stderr, "maya-ik2 serve_multi: parallel=%d, paged global KV=%d pages x %d tokens\n",
                     g_parallel, g_kv_total_pages, k::kKvPageSize);

        static std::mutex m_in;
        static std::condition_variable cv_in;
        static std::deque<std::string> q_in;
        static std::unordered_set<int> stop_rids;
        static std::atomic<bool> stop_all{false};
        static bool eof_in = false;
        std::thread([]() {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (l == "STOP") {
                    stop_all.store(true);
                    cv_in.notify_one();
                    continue;
                }
                if (l.rfind("STOP ", 0) == 0) {
                    const int rid = std::atoi(l.c_str() + 5);
                    {
                        std::lock_guard<std::mutex> lk(m_in);
                        stop_rids.insert(rid);
                    }
                    cv_in.notify_one();
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lk(m_in);
                    q_in.push_back(std::move(l));
                }
                cv_in.notify_one();
            }
            {
                std::lock_guard<std::mutex> lk(m_in);
                eof_in = true;
            }
            cv_in.notify_one();
        }).detach();

        struct Req {
            int rid = -1;
            int slot = -1;
            int max_new = 0, top_k = 0;
            double temp = 0, top_p = 1;
            long long seed = -1;
            std::string emb_path;
            std::vector<int> ids;
            std::vector<uint64_t> sig;
            Pictures pics;
            std::mt19937_64 rng;
            bool prefilling = true;
            int prefill_pos = 0;
            int cached = 0;
            int n_out = 0;
            int pending_tok = -1;
            bool emitted = false;
            bool done = false;
            double t0 = 0, t1 = 0;
            const char* reason = "length";
        };
        std::deque<std::unique_ptr<Req>> waiting;
        std::vector<std::unique_ptr<Req>> active;
        bool quit_req = false;

        auto is_stopped = [&](int rid) -> bool {
            if (stop_all.load() || g_cancel) return true;
            std::lock_guard<std::mutex> lk(m_in);
            return stop_rids.count(rid) > 0;
        };
        auto clear_stopped = [&](int rid) {
            std::lock_guard<std::mutex> lk(m_in);
            stop_rids.erase(rid);
        };

        auto pick_top_r = [&](std::vector<std::pair<float, int>>& cd, Req& r) -> int {
            const int kk = std::min((int) cd.size(), r.top_k > 0 ? std::min(r.top_k, kCandK) : kCandK);
            std::partial_sort(cd.begin(), cd.begin() + kk, cd.end(),
                              [](const std::pair<float, int>& a2, const std::pair<float, int>& b2) {
                                  return a2.first > b2.first || (a2.first == b2.first && a2.second < b2.second);
                              });
            std::vector<double> pr(kk);
            double z = 0;
            for (int j = 0; j < kk; ++j) z += (pr[j] = std::exp((cd[j].first - cd[0].first) / r.temp));
            double acc = 0;
            int keep = kk;
            for (int j = 0; j < kk; ++j) {
                acc += pr[j] / z;
                if (acc >= r.top_p) {
                    keep = j + 1;
                    break;
                }
            }
            double zk = 0;
            for (int j = 0; j < keep; ++j) zk += pr[j];
            double u = std::uniform_real_distribution<double>(0, zk)(r.rng);
            for (int j = 0; j < keep; ++j) {
                u -= pr[j];
                if (u <= 0) return cd[j].second;
            }
            return cd[keep - 1].second;
        };
        auto pick_row = [&](const float* row, Req& r) -> int {
            if (r.temp <= 0) return (int) (std::max_element(row, row + c.n_vocab) - row);
            std::vector<std::pair<float, int>> cd(c.n_vocab);
            for (int v = 0; v < c.n_vocab; ++v) cd[v] = {row[v], v};
            return pick_top_r(cd, r);
        };

        auto finish_req = [&](Req& r, const char* why) {
            if (r.done) return;
            r.reason = why;
            r.done = true;
            const double t2 = now();
            const double p_ms = r.prefilling ? (t2 - r.t0) * 1e3 : (r.t1 - r.t0) * 1e3;
            const double d_ms = r.prefilling ? 0.0 : (t2 - r.t1) * 1e3;
            std::printf("DONE %d %d %zu %.1f %.1f %s 0 0 %d\n", r.rid, r.n_out, r.ids.size(), p_ms, d_ms, r.reason,
                        r.cached);
            std::fflush(stdout);
            if (r.slot >= 0) {
                if (r.prefilling) reset_slot(r.slot);
                slots[r.slot].busy = false;
                slots[r.slot].last_used = ++lru_clock;
            }
            clear_stopped(r.rid);
        };

        auto parse_line = [&](const std::string& line) {
            std::istringstream in(line);
            std::string cmd, ids_s, emb_path;
            in >> cmd;
            if (cmd.empty()) return;
            if (cmd == "QUIT") {
                quit_req = true;
                return;
            }
            const bool geni = (cmd == "GENI");
            if (cmd != "GEN" && !geni) return;
            auto rq = std::make_unique<Req>();
            in >> rq->max_new;
            if (rq->max_new < 0) rq->max_new = 0;
            std::string w;
            while (in >> w) {
                const size_t eq = w.find('=');
                if (eq == std::string::npos) {
                    if (geni && emb_path.empty() && ids_s.empty() &&
                        w.find_first_not_of("0123456789,-") != std::string::npos)
                        emb_path = w;
                    else
                        ids_s = w;
                    continue;
                }
                const std::string k = w.substr(0, eq), v = w.substr(eq + 1);
                if (k == "temperature") rq->temp = std::atof(v.c_str());
                else if (k == "top_p") rq->top_p = std::atof(v.c_str());
                else if (k == "top_k") rq->top_k = std::atoi(v.c_str());
                else if (k == "seed") rq->seed = std::atoll(v.c_str());
                else if (k == "rid") rq->rid = std::atoi(v.c_str());
            }
            rq->emb_path = emb_path;
            rq->ids = parse_ints(ids_s);
            if (rq->ids.empty() || (int) rq->ids.size() + rq->max_new > ctx) {
                std::printf("ERR %d %s\nDONE %d 0 %zu 0 0 cancel 0 0 0\n", rq->rid,
                            rq->ids.empty() ? "an empty prompt"
                                            : ("the prompt and max_tokens pass the context (" + std::to_string(ctx) + ")").c_str(),
                            rq->rid, rq->ids.size());
                std::fflush(stdout);
                return;
            }
            rq->sig.assign(rq->ids.size(), 0);
            if (!rq->emb_path.empty()) {
                const std::string err = load_pictures(rq->emb_path, rq->ids, image_token, c.C, rq->pics, rq->sig);
                if (!err.empty()) {
                    std::printf("ERR %d %s\nDONE %d 0 %zu 0 0 cancel 0 0 0\n", rq->rid, err.c_str(), rq->rid,
                                rq->ids.size());
                    std::fflush(stdout);
                    return;
                }
            }
            rq->rng.seed(rq->seed >= 0 ? (uint64_t) rq->seed
                                       : (1234ULL ^ ((uint64_t) rq->rid * 0x9e3779b97f4a7c15ULL)));
            waiting.push_back(std::move(rq));
        };

        auto drain_stdin = [&](bool block_if_empty) {
            std::deque<std::string> batch;
            {
                std::unique_lock<std::mutex> lk(m_in);
                if (block_if_empty) {
                    cv_in.wait(lk, [&] { return !q_in.empty() || eof_in || stop_all.load() || !stop_rids.empty(); });
                }
                batch.swap(q_in);
                if (eof_in && batch.empty()) quit_req = true;
            }
            while (!batch.empty()) {
                parse_line(batch.front());
                batch.pop_front();
            }
        };

        // Compute reusable prefix length and matching snapshot index (-2 = exact match, -1 = reset, >=0 = snap idx)
        auto match_slot = [&](int s, const Req& r, int& snap_idx) -> int {
            const Slot& sl = slots[s];
            size_t L = 0;
            auto hsig = [&](size_t i) { return i < sl.hist_sig.size() ? sl.hist_sig[i] : (uint64_t) 0; };
            while (L < sl.hist.size() && L < r.ids.size() && sl.hist[L] == r.ids[L] && hsig(L) == r.sig[L]) ++L;
            if (L > 0 && L == sl.hist.size() && L < r.ids.size()) {
                snap_idx = -3;   // pure append on top of current slot state
                return (int) L;
            }
            if (L > 0 && L == sl.hist.size() && L == r.ids.size() && !sl.last_logits.empty()) {
                snap_idx = -2;   // exact prompt hit with cached logits
                return (int) L;
            }
            int best = -1;
            for (int i = 0; i < (int) sl.snaps.size(); ++i) {
                if (sl.snaps[i].pos >= 0 && sl.snaps[i].pos <= (int) L && sl.snaps[i].pos < (int) r.ids.size() &&
                    (best < 0 || sl.snaps[i].pos > sl.snaps[best].pos))
                    best = i;
            }
            snap_idx = best;
            return best >= 0 ? sl.snaps[best].pos : 0;
        };

        auto try_admit = [&]() {
            while (!waiting.empty()) {
                if (is_stopped(waiting.front()->rid)) {
                    auto rq = std::move(waiting.front());
                    waiting.pop_front();
                    std::printf("DONE %d 0 %zu 0 0 cancel 0 0 0\n", rq->rid, rq->ids.size());
                    std::fflush(stdout);
                    clear_stopped(rq->rid);
                    continue;
                }
                const Req& cand = *waiting.front();
                int best_s = -1, best_reuse = -1, best_snap = -1;
                for (int s = 0; s < g_parallel; ++s) {
                    if (slots[s].busy) continue;
                    int sn = -1;
                    const int reuse = match_slot(s, cand, sn);
                    if (best_s < 0 || reuse > best_reuse ||
                        (reuse == best_reuse && slots[s].last_used < slots[best_s].last_used)) {
                        best_s = s, best_reuse = reuse, best_snap = sn;
                    }
                }
                if (best_s < 0) break;   // all slots busy

                // Backpressure check: ensure enough pages exist (free + reclaimable idle) for prompt + 1 decode page.
                const int prompt_pages = ((int) cand.ids.size() + k::kKvPageSize - 1) / k::kKvPageSize;
                const int need_pages = active.empty() ? prompt_pages : std::min(g_kv_max_pages, prompt_pages + 1);
                const int reuse_pages = best_reuse > 0 ? (best_reuse + k::kKvPageSize - 1) / k::kKvPageSize : 0;
                int avail = (int) free_pages.size() + std::max(0, (int) slots[best_s].pages.size() - reuse_pages);
                for (int s = 0; s < g_parallel; ++s) {
                    if (s != best_s && !slots[s].busy) avail += (int) slots[s].pages.size();
                }
                if (avail < std::max(0, need_pages - reuse_pages)) {
                    if (!active.empty()) break;   // wait for an active request to free pages
                    auto rq = std::move(waiting.front());
                    waiting.pop_front();
                    std::printf("ERR %d prompt exceeds paged KV capacity\nDONE %d 0 %zu 0 0 cancel 0 0 0\n",
                                rq->rid, rq->rid, rq->ids.size());
                    std::fflush(stdout);
                    continue;
                }

                auto rq = std::move(waiting.front());
                waiting.pop_front();
                rq->slot = best_s;
                rq->t0 = now();
                Slot& sl = slots[best_s];
                sl.busy = true;

                int L = best_reuse;
                if (best_snap == -2) {
                    // Exact prompt cache hit with valid last_logits
                } else if (best_snap == -3) {
                    // Pure append on top of sl.hist (L == sl.hist.size() < rq->ids.size())
                    sl.last_logits.clear();
                } else if (best_snap >= 0) {
                    const int sp = sl.snaps[best_snap].pos;
                    snap_copy(best_s, sl.snaps[best_snap], false);
                    for (auto& sn : sl.snaps)
                        if (sn.pos > sp) sn.pos = -1;
                    sl.hist.resize((size_t) sp);
                    if (sl.hist_sig.size() > (size_t) sp) sl.hist_sig.resize((size_t) sp);
                    sl.last_logits.clear();
                    trim_slot_pages(best_s, sp);
                    L = sp;
                } else {
                    reset_slot(best_s);
                    L = 0;
                }

                rq->cached = L;
                rq->prefill_pos = L;
                if (drafter) {
                    if (L == 0 && active.empty()) {
                        draft_slot = best_s;
                        draft_pos = 0;
                    } else if (draft_slot == best_s && L > 0 && draft_pos >= L && (draft_pos - L) <= 1024 &&
                               L < (int) rq->ids.size()) {
                        draft_pos = L;
                    } else if (draft_slot == best_s) {
                        draft_slot = -1;
                    }
                }
                if (!ensure_slot_pages(best_s, (int) rq->ids.size() - 1)) {
                    reset_slot(best_s);
                    sl.busy = false;
                    std::printf("ERR %d failed to allocate KV pages\nDONE %d 0 %zu 0 0 cancel 0 0 0\n",
                                rq->rid, rq->rid, rq->ids.size());
                    std::fflush(stdout);
                    continue;
                }

                if (L == (int) rq->ids.size()) {
                    rq->prefilling = false;
                    rq->t1 = rq->t0;
                    if (rq->max_new == 0) {
                        finish_req(*rq, "length");
                        continue;
                    }
                    rq->pending_tok = pick_row(sl.last_logits.data(), *rq);
                    rq->emitted = false;
                } else {
                    rq->prefilling = true;
                }
                active.push_back(std::move(rq));
            }
        };

        const bool use_cand = !(getenv("IK2_CAND") && !std::atoi(getenv("IK2_CAND")));
        const int slots_check = getenv("IK2_SLOTS_CHECK") ? std::atoi(getenv("IK2_SLOTS_CHECK")) : 0;
        int slots_checked = 0;
        SpecCtl sctl;
        const bool spec_on = drafter && g_fast && g_block;
        sctl.wmax = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, kBlockMax) : 5;
        sctl.adapt = !(getenv("IK2_DRAFT_ADAPT") && !atoi(getenv("IK2_DRAFT_ADAPT")));
        int pf_rr = 0;

        while (true) {
            drain_stdin(active.empty() && waiting.empty() && !quit_req);

            // Cancel any active requests that received STOP
            for (auto& rp : active) {
                if (!rp->done && is_stopped(rp->rid)) finish_req(*rp, "cancel");
            }
            active.erase(std::remove_if(active.begin(), active.end(), [](const std::unique_ptr<Req>& p) { return p->done; }),
                         active.end());

            // Cancel any queued requests that received STOP (even behind a page-blocked head)
            for (auto it = waiting.begin(); it != waiting.end();) {
                if (is_stopped((*it)->rid)) {
                    std::printf("DONE %d 0 %zu 0 0 cancel 0 0 0\n", (*it)->rid, (*it)->ids.size());
                    std::fflush(stdout);
                    clear_stopped((*it)->rid);
                    it = waiting.erase(it);
                } else {
                    ++it;
                }
            }

            try_admit();

            if (active.empty()) {
                if (waiting.empty()) {
                    stop_all.store(false);
                    g_cancel = 0;
                    {
                        std::lock_guard<std::mutex> lk(m_in);
                        if (q_in.empty()) stop_rids.clear();
                    }
                    if (quit_req) {
                        pop_dump();
                        break;
                    }
                }
                continue;
            }

            // 1) Interleaved chunked prefill: run one chunk for one prefilling request per step
            {
                Req* pf_req = nullptr;
                for (size_t off = 0; off < active.size(); ++off) {
                    Req& r = *active[(pf_rr + off) % active.size()];
                    if (!r.done && r.prefilling) {
                        pf_req = &r;
                        pf_rr = (int) ((pf_rr + off + 1) % active.size());
                        break;
                    }
                }
                if (pf_req) {
                    Req& r = *pf_req;
                    const int p0 = r.prefill_pos;
                    const int n = std::min(chunk, (int) r.ids.size() - p0);
                    const bool last_c = (p0 + n == (int) r.ids.size());
                    std::vector<float> lo;
                    if (!r.emb_path.empty()) std::swap(g_img, r.pics);
                    forward(M, r.ids.data() + p0, n, p0, false, last_c ? OutMode::kLogits : OutMode::kNone,
                            std::string(), lo, nullptr, t_exp, r.slot);
                    if (!r.emb_path.empty()) std::swap(g_img, r.pics);
                    if (drafter && draft_slot == r.slot) {
                        if (draft_pos == p0) {
                            ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, n, p0);
                            if (last_c) ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
                            draft_pos = p0 + n;
                        } else {
                            draft_slot = -1;
                        }
                    }
                    r.prefill_pos = p0 + n;
                    if ((int) r.ids.size() - r.cached > chunk) {
                        const double ms = (now() - r.t0) * 1e3;
                        std::printf("PP %d %d %zu %.0f %.1f %d\n", r.rid, r.prefill_pos, r.ids.size(), ms,
                                    (r.prefill_pos - r.cached) / std::max(1e-3, ms / 1e3), r.cached);
                        std::fflush(stdout);
                    }
                    if (last_c) {
                        Slot& sl = slots[r.slot];
                        sl.hist = r.ids;
                        sl.hist_sig = r.sig;
                        sl.last_logits = lo;
                        Snap& sn = sl.snaps[sl.snap_next];
                        sl.snap_next = (sl.snap_next + 1) % (int) sl.snaps.size();
                        sn.pos = (int) sl.hist.size();
                        snap_copy(r.slot, sn, true);
                        r.t1 = now();
                        r.prefilling = false;
                        if (r.max_new == 0) {
                            finish_req(r, "length");
                        } else {
                            r.pending_tok = pick_row(lo.data(), r);
                            r.emitted = false;
                        }
                    }
                }
            }

            // 2) Emit any newly produced tokens for decoding requests, and finish stopped/maxed ones
            std::vector<Req*> dec;
            bool flushed = false;
            for (auto& rp : active) {
                Req& r = *rp;
                if (r.done || r.prefilling) continue;
                if (!r.emitted) {
                    if (is_stopped(r.rid)) {
                        finish_req(r, "cancel");
                        continue;
                    }
                    std::printf("T %d %d\n", r.rid, r.pending_tok);
                    flushed = true;
                    ++r.n_out;
                    r.emitted = true;
                    if (std::find(eos_ids.begin(), eos_ids.end(), r.pending_tok) != eos_ids.end()) {
                        finish_req(r, "stop");
                        continue;
                    }
                    if (r.n_out >= r.max_new || (int) slots[r.slot].hist.size() >= ctx) {
                        finish_req(r, "length");
                        continue;
                    }
                }
                dec.push_back(&r);
            }
            if (flushed) std::fflush(stdout);

            // 3) Advance decoding requests (solo path with optional DSpark, or CUDA-graphed batched fast_slots)
            if (!dec.empty()) {
                // Ensure KV pages for all decoding requests
                std::vector<Req*> dec_ok;
                dec_ok.reserve(dec.size());
                for (Req* rp : dec) {
                    const int P = (int) slots[rp->slot].hist.size();
                    if (!ensure_slot_pages(rp->slot, P)) {
                        std::printf("NOTE maya-ik2: rid %d stopped early: paged KV pool full (%d pages)\n",
                                    rp->rid, g_kv_total_pages);
                        std::fflush(stdout);
                        finish_req(*rp, "length");
                        continue;
                    }
                    dec_ok.push_back(rp);
                }
                if (dec_ok.size() == 1) {
                    Req& r = *dec_ok[0];
                    const int sl = r.slot;
                    const int P = (int) slots[sl].hist.size();
                    slots[sl].last_logits.clear();
                    const bool can_spec = spec_on && draft_slot == sl && draft_pos == P;
                    int B = can_spec ? sctl.choose(std::min(r.max_new - r.n_out, ctx - P)) : 1;
                    if (B >= 2 && !ensure_slot_pages(sl, P + B - 1)) B = 1;
                    if (B >= 2) {
                        SampleCfg sc;
                        sc.temp = r.temp, sc.top_p = r.top_p, sc.top_k = r.top_k, sc.rng = &r.rng;
                        std::vector<int> next;
                        const double ts = now();
                        spec_step(M, drafter, r.pending_tok, P, B, sc, eos_ids, next, sl);
                        CU(cudaStreamSynchronize(g_s));
                        sctl.took_spec(B, (int) next.size() - 1, now() - ts);
                        slots[sl].hist.push_back(r.pending_tok);
                        for (size_t j = 0; j + 1 < next.size(); ++j) {
                            std::printf("T %d %d\n", r.rid, next[j]);
                            slots[sl].hist.push_back(next[j]);
                            ++r.n_out;
                        }
                        if (next.size() > 1) std::fflush(stdout);
                        draft_pos = (int) slots[sl].hist.size();
                        r.pending_tok = next.back();
                        r.emitted = false;
                    } else {
                        const double ts = now();
                        const OutMode om = r.temp <= 0 ? OutMode::kArgmax : (use_cand ? OutMode::kCand : OutMode::kLogits);
                        std::vector<float> lo;
                        std::vector<int> ag;
                        g_cand.n = -1;
                        forward(M, &r.pending_tok, 1, P, false, om, std::string(), lo, &ag, t_exp, sl);
                        slots[sl].hist.push_back(r.pending_tok);
                        if (drafter && draft_slot == sl && draft_pos == P) {
                            ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, 1, P);
                            ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, 0);
                            draft_pos = P + 1;
                        } else if (draft_slot == sl) {
                            draft_slot = -1;
                        }
                        if (can_spec) sctl.took_plain(now() - ts);
                        if (r.temp <= 0) {
                            r.pending_tok = ag[0];
                        } else if (g_cand.n >= 0) {
                            std::vector<std::pair<float, int>> cd(g_cand.n);
                            for (int i = 0; i < g_cand.n; ++i) cd[i] = {g_cand.val[i], g_cand.idx[i]};
                            r.pending_tok = pick_top_r(cd, r);
                        } else {
                            r.pending_tok = pick_row(lo.data(), r);
                        }
                        r.emitted = false;
                    }
                } else if (dec_ok.size() >= 2) {
                    const int B = (int) dec_ok.size();
                    std::vector<int> toks(B), poss(B), sids(B);
                    bool any_sample = false;
                    for (int b = 0; b < B; ++b) {
                        Req& r = *dec_ok[b];
                        toks[b] = r.pending_tok;
                        poss[b] = (int) slots[r.slot].hist.size();
                        sids[b] = r.slot;
                        slots[r.slot].last_logits.clear();
                        if (r.temp > 0) any_sample = true;
                        if (draft_slot == r.slot) draft_slot = -1;
                    }
                    if (g_fast) {
                        if (slots_checked < slots_check) {
                            // (IK2_SLOTS_CHECK=n: compare fast_slots logits against solo forward() on identical state)
                            const size_t cc[4] = {KD, KD, C, C};
                            std::vector<std::vector<std::vector<float>>> saved_h((size_t) B);
                            CU(cudaStreamSynchronize(g_s));
                            for (int b = 0; b < B; ++b) {
                                saved_h[b].reserve(M.V.size() * 4);
                                for (size_t l = 0; l < M.V.size(); ++l) {
                                    Layer& Ly = bind_visit(M, (int) l, sids[b]);
                                    float* hs[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                                    for (int i = 0; i < 4; ++i) {
                                        saved_h[b].emplace_back(3 * cc[i]);
                                        CU(cudaMemcpy(saved_h[b].back().data(), hs[i], 3 * cc[i] * 4,
                                                      cudaMemcpyDeviceToHost));
                                    }
                                }
                            }
                            std::vector<float> lb;
                            fast_slots(M, toks.data(), poss.data(), sids.data(), B, OutMode::kLogits, lb, nullptr);
                            CU(cudaStreamSynchronize(g_s));
                            for (int b = 0; b < B; ++b) {
                                for (size_t l = 0; l < M.V.size(); ++l) {
                                    Layer& Ly = bind_visit(M, (int) l, sids[b]);
                                    float* hs[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                                    for (int i = 0; i < 4; ++i) {
                                        CU(cudaMemcpy(hs[i], saved_h[b][l * 4 + i].data(), 3 * cc[i] * 4,
                                                      cudaMemcpyHostToDevice));
                                    }
                                }
                            }
                            double mx = 0, kl = 0;
                            int dis = 0;
                            for (int b = 0; b < B; ++b) {
                                std::vector<float> ref_row;
                                forward(M, &toks[b], 1, poss[b], false, OutMode::kLogits, std::string(), ref_row,
                                        nullptr, t_exp, sids[b]);
                                const float* a = ref_row.data();
                                const float* br = lb.data() + (size_t) b * c.n_vocab;
                                double ma = -1e30, mb = -1e30, sa = 0, sb = 0;
                                for (int v = 0; v < c.n_vocab; ++v)
                                    ma = std::max(ma, (double) a[v]), mb = std::max(mb, (double) br[v]);
                                for (int v = 0; v < c.n_vocab; ++v)
                                    sa += std::exp(a[v] - ma), sb += std::exp(br[v] - mb);
                                for (int v = 0; v < c.n_vocab; ++v) {
                                    mx = std::max(mx, (double) std::fabs(a[v] - br[v]));
                                    const double pa = std::exp(a[v] - ma) / sa;
                                    if (pa > 0)
                                        kl += pa * ((a[v] - ma - std::log(sa)) - (br[v] - mb - std::log(sb)));
                                }
                                const int aa = (int) (std::max_element(a, a + c.n_vocab) - a);
                                const int ab = (int) (std::max_element(br, br + c.n_vocab) - br);
                                dis += aa != ab;
                                Req& r = *dec_ok[b];
                                slots[r.slot].hist.push_back(r.pending_tok);
                                r.pending_tok = pick_row(a, r);
                                r.emitted = false;
                            }
                            std::fprintf(stderr,
                                         "slots check, step %d (B=%d): max |dlogit| %.4f, KL %.2e a row, argmax differs in %d\n",
                                         slots_checked, B, mx, kl / B, dis);
                            std::fflush(stderr);
                            ++slots_checked;
                        } else {
                        const OutMode om = any_sample ? (use_cand ? OutMode::kCand : OutMode::kLogits) : OutMode::kArgmax;
                        std::vector<float> lo;
                        std::vector<int> ag;
                        fast_slots(M, toks.data(), poss.data(), sids.data(), B, om, lo, &ag);
                        for (int b = 0; b < B; ++b) {
                            Req& r = *dec_ok[b];
                            slots[r.slot].hist.push_back(r.pending_tok);
                            if (r.temp <= 0) {
                                r.pending_tok = (om == OutMode::kLogits)
                                                    ? pick_row(lo.data() + (size_t) b * c.n_vocab, r)
                                                    : ag[b];
                            } else if (om == OutMode::kCand) {
                                std::vector<std::pair<float, int>> cd;
                                if (block_cands(M, b, cd)) {
                                    r.pending_tok = pick_top_r(cd, r);
                                } else {
                                    std::vector<float> row((size_t) c.n_vocab);
                                    CU(cudaMemcpy(row.data(), dev_work(0).logits + (size_t) b * c.n_rows,
                                                  (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost));
                                    r.pending_tok = pick_row(row.data(), r);
                                }
                            } else {
                                r.pending_tok = pick_row(lo.data() + (size_t) b * c.n_vocab, r);
                            }
                            r.emitted = false;
                        }
                        }
                    } else {
                        for (int b = 0; b < B; ++b) {
                            Req& r = *dec_ok[b];
                            const OutMode om = r.temp <= 0 ? OutMode::kArgmax : OutMode::kLogits;
                            std::vector<float> lo;
                            std::vector<int> ag;
                            forward(M, &toks[b], 1, poss[b], false, om, std::string(), lo, &ag, t_exp, sids[b]);
                            slots[r.slot].hist.push_back(r.pending_tok);
                            r.pending_tok = r.temp <= 0 ? ag[0] : pick_row(lo.data(), r);
                            r.emitted = false;
                        }
                    }
                }
            }

            // Sweep finished requests
            active.erase(std::remove_if(active.begin(), active.end(), [](const std::unique_ptr<Req>& p) { return p->done; }),
                         active.end());
            if (active.empty() && waiting.empty()) {
                stop_all.store(false);
                g_cancel = 0;
            }
        }
        std::fflush(stdout);
        std::_Exit(0);   // (QUIT in --parallel: out at once - the OS frees the pinned runs and the driver's state; a full
                         //  teardown took >30 s - from the original Maya)
    }

    if (serve) {
        // --serve: requests on stdin, a line each - "GEN max_new temperature top_p seed stop,stop ids,ids,..." - and
        // the answer on stdout as "@TOK id" lines then "@END reason prompt_tokens cached_tokens prompt_s gen_s".  The
        // tokens whose state the model holds are kept: a request that starts with them runs only what follows.
        std::vector<int> hist;
        std::vector<uint64_t> hist_sig;   // a picture row's hash at its position (shorter than hist: the rest are tokens)
        std::vector<float> last;
        double t_exp = 0;
        // Snapshots of every short conv's history (plus sliding-layer KV windows in host RAM) at the end of a
        // request's prompt (before its generation): an agent's next turn usually agrees with the last one up to
        // there and no further (the model's own reply comes back re-rendered, its thinking dropped), so the state
        // goes back to that point instead of the start. Full-layer KV needs nothing: positions rewrite cleanly.
        // Beside them, a prefix snapshot: the state where a request parted from the one before it after a long
        // shared start (a new chat after another: the same system prompt and tools, then another question).  The
        // next chat goes on from there instead of reading the shared start again.  It keeps its tokens: it is good
        // for a request that starts with them while the live history has them too (the full layers' KV rows).
        struct Snap {
            int pos = -1;
            std::vector<float*> h;   // [layer * 4 + conv]
            std::vector<std::vector<uint8_t>> kv_k, kv_v;
            bool prefix = false;
            std::vector<int> toks;        // (a prefix snapshot's tokens and their picture hashes)
            std::vector<uint64_t> tsig;
        };
        const size_t kv_elem_b = g_kv_fp8 ? 1 : 2;
        constexpr int kEndSnaps = 8, kPrefixSnaps = 2;
        constexpr int kPrefixLeast = 512;   // (a shared start this much past the state's: worth a snapshot)
        std::vector<Snap> snaps(kEndSnaps + kPrefixSnaps);
        for (int i = kEndSnaps; i < kEndSnaps + kPrefixSnaps; ++i) snaps[i].prefix = true;
        int psnap_next = 0;
        // (the role token of a user message, where a request's own part starts: Inkling 2's <|message_user|>)
        const int snap_token = getenv("IK2_SNAP_TOKEN") ? std::atoi(getenv("IK2_SNAP_TOKEN"))
                               : (c.n_pass > 1 && c.n_vocab == 200058) ? 200000 : -1;
        for (auto& sn : snaps) {
            sn.kv_k.resize(M.V.size());
            sn.kv_v.resize(M.V.size());
            for (size_t l = 0; l < M.V.size(); ++l) {   // (l: a visit)
                auto& Ly = bind_visit(M, (int) l);
                use_dev(Ly.dev);
                const size_t cc[4] = {KD, KD, C, C};
                for (int i = 0; i < 4; ++i) sn.h.push_back(dalloc<float>(3 * cc[i]));
                if (Ly.sliding && Ly.kv_cap < ctx) {
                    const size_t bytes = (size_t) c.window * KD * kv_elem_b;
                    sn.kv_k[l].resize(bytes);
                    sn.kv_v[l].resize(bytes);
                }
            }
        }
        int snap_next = 0;
        auto snap_copy = [&](Snap& sn, bool save) {
            const size_t cc[4] = {KD, KD, C, C};
            const cudaMemcpyKind kv_dir = save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
            const size_t row_b = (size_t) KD * kv_elem_b;
            for (size_t l = 0; l < M.V.size(); ++l) {   // (l: a visit)
                Layer& Ly = bind_visit(M, (int) l);
                use_dev(Ly.dev);
                float* hs[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                for (int i = 0; i < 4; ++i) {
                    float* sv = sn.h[l * 4 + i];
                    CU(cudaMemcpyAsync(save ? sv : hs[i], save ? hs[i] : sv, 3 * cc[i] * 4, cudaMemcpyDeviceToDevice, g_s));
                }
                if (sn.pos > 0 && Ly.sliding && Ly.kv_cap < ctx) {
                    const int w = std::min(sn.pos, c.window);
                    const int k_start = sn.pos - w;
                    const int s0 = k_start % Ly.kv_cap;
                    const int n1 = std::min(w, Ly.kv_cap - s0);
                    const int n2 = w - n1;
                    uint8_t* dk = g_kv_fp8 ? Ly.kc8 : (uint8_t*) Ly.kc;
                    uint8_t* dv = g_kv_fp8 ? Ly.vc8 : (uint8_t*) Ly.vc;
                    uint8_t* hk = sn.kv_k[l].data();
                    uint8_t* hv = sn.kv_v[l].data();
                    CU(cudaMemcpyAsync(save ? hk : dk + (size_t) s0 * row_b, save ? dk + (size_t) s0 * row_b : hk,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    CU(cudaMemcpyAsync(save ? hv : dv + (size_t) s0 * row_b, save ? dv + (size_t) s0 * row_b : hv,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    if (n2 > 0) {
                        CU(cudaMemcpyAsync(save ? hk + (size_t) n1 * row_b : dk,
                                           save ? dk : hk + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                        CU(cudaMemcpyAsync(save ? hv + (size_t) n1 * row_b : dv,
                                           save ? dv : hv + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                    }
                }
            }
            for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
        };
        auto reset = [&]() {
            for (auto& sn : snaps)
                if (!sn.prefix) sn.pos = -1;
            for (int vis = 0; vis < (int) M.V.size(); ++vis) {
                Layer& Ly = bind_visit(M, vis);
                use_dev(Ly.dev);
                CU(cudaMemset(Ly.h_k, 0, 3 * KD * 4));
                CU(cudaMemset(Ly.h_v, 0, 3 * KD * 4));
                CU(cudaMemset(Ly.h_attn, 0, 3 * C * 4));
                CU(cudaMemset(Ly.h_mlp, 0, 3 * C * 4));
            }
            hist.clear();
            hist_sig.clear();
            last.clear();
        };
        // IK2_SLOT_KEEP (8; 0: off): conversations kept in host RAM.  The state above is one conversation's; a request
        // from another (an agent's side call: a summary, a sub-task, a picture's description) threw it away, and the
        // next turn of the first read its whole prompt again (10-20 s at 100k tokens).  Now the conversation held is
        // parked first, at its latest snapshot (the full layers' KV rows before it, the snapshot's conv histories and
        // sliding windows, the drafter's context), and a request that continues a parked one gets it back in a copy
        // instead of a read.  The parked take at most half of the RAM free now over a 4 GiB reserve, counting what
        // they hold (IK2_SLOT_RAM_GB: at most that), and at most IK2_SLOT_KEEP; the least recently used is given up first.
        struct Park {
            std::vector<int> ids;                               // the tokens before its point
            std::vector<uint64_t> sig;                          // their pictures' hashes (as hist_sig: may be shorter)
            std::vector<std::vector<uint8_t>> h, kv_k, kv_v;    // conv histories [visit * 4 + conv]; K / V [visit]
            std::vector<uint8_t> draft;                         // the drafter's context caches
            size_t bytes = 0;
            uint64_t tick = 0;
        };
        std::vector<std::unique_ptr<Park>> parks;
        const size_t kParkMax = getenv("IK2_SLOT_KEEP") ? (size_t) std::clamp(atoi(getenv("IK2_SLOT_KEEP")), 0, 64) : 8;
        const bool park_on = kParkMax > 0;
        const double park_cap_gib = getenv("IK2_SLOT_RAM_GB") ? std::atof(getenv("IK2_SLOT_RAM_GB")) : 0.0;
        constexpr int kParkLeast = 2048;   // a shorter conversation is read again in about a second
        constexpr int kParkGain = 1024;    // a parked one comes back when it gives a request this many more tokens
        uint64_t park_tick = 0;
        double park_trimmed = -1e9;   // (when the working set was last handed back: see park_live)
        auto ram_free_now = []() -> double {   // bytes the OS can give now (Windows: RAM and commit both), 0: unknown
#ifdef _WIN32
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof(ms);
            return GlobalMemoryStatusEx(&ms) ? (double) std::min(ms.ullAvailPhys, ms.ullAvailPageFile) : 0.0;
#else
            double kb = 0;
            if (FILE* f = std::fopen("/proc/meminfo", "r")) {
                char line[256];
                while (std::fgets(line, sizeof line, f))
                    if (std::sscanf(line, "MemAvailable: %lf kB", &kb) == 1) break;
                std::fclose(f);
            }
            return kb * 1024;
#endif
        };
        // a's tokens and pictures are where b starts
        auto starts = [](const std::vector<int>& a, const std::vector<uint64_t>& as, const std::vector<int>& b,
                         const std::vector<uint64_t>& bs) {
            if (a.size() > b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i)
                if (a[i] != b[i] || (i < as.size() ? as[i] : 0) != (i < bs.size() ? bs[i] : 0)) return false;
            return true;
        };
        auto ring = [&](int v) { return M.L[M.V[v].l].sliding && M.V[v].kv_cap < ctx; };
        auto park_live = [&](const Snap& sn, const Park* keep) {
            const double t0 = now(), G = 1073741824.0;
            const int pos = sn.pos;
            const size_t row_b = (size_t) KD * kv_elem_b, cc[4] = {KD, KD, C, C};
            size_t need = drafter ? ik2::draft::context_bytes(drafter, pos) : 0;
            for (int v = 0; v < (int) M.V.size(); ++v)
                need += (size_t) 3 * (2 * KD + 2 * C) * 4 + 2 * (size_t) (ring(v) ? std::min(pos, c.window) : pos) * row_b;
            // (the same conversation parked at an earlier point: this one replaces it)
            for (size_t i = 0; i < parks.size();)
                if (parks[i].get() != keep && starts(parks[i]->ids, parks[i]->sig, hist, hist_sig) &&
                    parks[i]->ids.size() <= (size_t) pos)
                    parks.erase(parks.begin() + (long) i);
                else
                    ++i;
            size_t held = 0;
            for (auto& p : parks) held += p->bytes;
            double free_b = ram_free_now();
            // (the RAM kept free beside the parked conversations: 4 GiB, IK2_PARK_RESERVE_GIB; 1 with pinned experts,
            //  where most of the engine's memory is locked and a 31 GB laptop has 1.5-5 GB available while it runs -
            //  4 there refused every park, ~0.2 GiB for a 5.6K-token chat; a park is pageable heap, touched only when
            //  the conversation comes back)
            const double reserve = (getenv("IK2_PARK_RESERVE_GIB") ? std::max(0.0, std::atof(getenv("IK2_PARK_RESERVE_GIB")))
                                                                   : host_mmap ? 4.0 : 1.0) * G;
#ifdef _WIN32
            // IK2_HOST=mmap: the experts are the model file's pages, in the working set after the load though they
            // are in VRAM, and Windows counts them as taken.  Handed back to its standby list (a page used again
            // comes back from there) they are free for this - about the model's size.  Not with pinned experts: a
            // whole-set trim there takes the CPU lane's memory, the heap and the snapshots too, private pages that go
            // to the pagefile just when RAM is short; the mapping's own pages went back after the load.
            if (host_mmap && (double) need > ((double) held + free_b - reserve) / 2 - (double) held &&
                now() - park_trimmed > 60) {
                park_trimmed = now();
                SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
                free_b = ram_free_now();
            }
#endif
            double room = ((double) held + free_b - reserve) / 2;
            if (park_cap_gib > 0) room = std::min(room, park_cap_gib * G);
            while (!parks.empty() && ((double) (held + need) > room || parks.size() >= kParkMax)) {
                int lru = -1;
                for (int i = 0; i < (int) parks.size(); ++i)
                    if (parks[i].get() != keep && (lru < 0 || parks[i]->tick < parks[lru]->tick)) lru = i;
                if (lru < 0) break;
                held -= parks[lru]->bytes;
                parks.erase(parks.begin() + lru);
            }
            if ((double) (held + need) > room || parks.size() >= kParkMax) {
                std::fprintf(stderr, "ik2 slots: a conversation of %d tokens not kept (%.2f GiB; room for %.2f GiB)\n", pos,
                             need / G, std::max(0.0, room - held) / G);
                return;
            }
            auto p = std::make_unique<Park>();
            try {
                p->ids.assign(hist.begin(), hist.begin() + pos);
                p->sig.assign(hist_sig.begin(), hist_sig.begin() + (long) std::min(hist_sig.size(), (size_t) pos));
                p->h.resize(M.V.size() * 4);
                p->kv_k.resize(M.V.size());
                p->kv_v.resize(M.V.size());
                for (int v = 0; v < (int) M.V.size(); ++v) {
                    Layer& Ly = bind_visit(M, v);
                    use_dev(Ly.dev);
                    for (int i = 0; i < 4; ++i) {
                        p->h[v * 4 + i].resize(3 * cc[i] * 4);
                        CU(cudaMemcpyAsync(p->h[v * 4 + i].data(), sn.h[v * 4 + i], 3 * cc[i] * 4, cudaMemcpyDeviceToHost, g_s));
                    }
                    if (ring(v)) {   // (the snapshot's window, in host RAM already)
                        const size_t n = (size_t) std::min(pos, c.window) * row_b;
                        p->kv_k[v].assign(sn.kv_k[v].begin(), sn.kv_k[v].begin() + (long) n);
                        p->kv_v[v].assign(sn.kv_v[v].begin(), sn.kv_v[v].begin() + (long) n);
                    } else {         // (the rows of positions 0 .. pos - 1)
                        const size_t n = (size_t) pos * row_b;
                        p->kv_k[v].resize(n);
                        p->kv_v[v].resize(n);
                        CU(cudaMemcpyAsync(p->kv_k[v].data(), g_kv_fp8 ? (void*) Ly.kc8 : (void*) Ly.kc, n, cudaMemcpyDefault, g_s));
                        CU(cudaMemcpyAsync(p->kv_v[v].data(), g_kv_fp8 ? (void*) Ly.vc8 : (void*) Ly.vc, n, cudaMemcpyDefault, g_s));
                    }
                }
                for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
                if (drafter) {
                    p->draft.resize(ik2::draft::context_bytes(drafter, pos));
                    ik2::draft::save_context(drafter, pos, p->draft.data());
                }
            } catch (const std::bad_alloc&) {
                std::fprintf(stderr, "ik2 slots: a conversation of %d tokens not kept (no RAM for %.2f GiB)\n", pos, need / G);
                return;
            }
            p->bytes = need;
            p->tick = ++park_tick;
            parks.push_back(std::move(p));
            std::fprintf(stderr, "ik2 slots: kept a conversation of %d tokens (%.2f GiB) in %.0f ms; %zu kept, %.2f GiB\n",
                         pos, need / G, (now() - t0) * 1e3, parks.size(), (held + need) / G);
        };
        auto park_restore = [&](Park& p) {
            const double t0 = now();
            const int pos = (int) p.ids.size();
            const size_t row_b = (size_t) KD * kv_elem_b, cc[4] = {KD, KD, C, C};
            for (auto& sn : snaps)
                if (!sn.prefix) sn.pos = -1;   // (they were the other conversation's; a prefix one checks its tokens)
            Snap& sn = snaps[snap_next];
            snap_next = (snap_next + 1) % kEndSnaps;
            kvx_guard(pos);   // (the full layers' rows of 0 .. pos - 1 copied in below)
            for (int v = 0; v < (int) M.V.size(); ++v) {
                Layer& Ly = bind_visit(M, v);
                use_dev(Ly.dev);
                for (int i = 0; i < 4; ++i)
                    CU(cudaMemcpyAsync(sn.h[v * 4 + i], p.h[v * 4 + i].data(), 3 * cc[i] * 4, cudaMemcpyHostToDevice, g_s));
                if (ring(v)) {
                    std::copy(p.kv_k[v].begin(), p.kv_k[v].end(), sn.kv_k[v].begin());
                    std::copy(p.kv_v[v].begin(), p.kv_v[v].end(), sn.kv_v[v].begin());
                } else {
                    const size_t n = (size_t) pos * row_b;
                    CU(cudaMemcpyAsync(g_kv_fp8 ? (void*) Ly.kc8 : (void*) Ly.kc, p.kv_k[v].data(), n, cudaMemcpyDefault, g_s));
                    CU(cudaMemcpyAsync(g_kv_fp8 ? (void*) Ly.vc8 : (void*) Ly.vc, p.kv_v[v].data(), n, cudaMemcpyDefault, g_s));
                }
            }
            for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
            sn.pos = pos;
            snap_copy(sn, false);   // (the conv histories and sliding windows into the visits; the snapshot stays)
            if (drafter && !p.draft.empty()) ik2::draft::load_context(drafter, pos, p.draft.data());
            hist = p.ids;
            hist_sig = p.sig;
            last.clear();
            p.tick = ++park_tick;
            std::fprintf(stderr, "ik2 slots: back to a conversation of %d tokens in %.0f ms\n", pos, (now() - t0) * 1e3);
        };
        auto parse_ints = [](const std::string& t) {
            std::vector<int> v;
            for (const char* p = t.c_str(); *p;) {
                if (*p == '-' && p[1] == 0) break;
                v.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
            return v;
        };
#ifdef SIGUSR1
        std::signal(SIGUSR1, on_usr1);
#endif
        // Maya's protocol (serve/server.py's StrataEngine): "GEN <max_new> [key=value ...] <ids>" in; "PP ..." per
        // prompt pass, "T <id>" per token and "DONE <generated> <prompt> <prompt_ms> <decode_ms> <stop|length|cancel>
        // 0 0 <reused>" out; "STOP" mid-request ends it at the next token (or between the prompt's passes), "QUIT"
        // ends the engine.  The tokens a request ends at: --eos, else the GGUF's eos and <|endoftext|>.
        if (eos_ids.empty()) {
            if (const auto* e = S.get("tokenizer.ggml.eos_token_id")) eos_ids.push_back((int) e->u);
            eos_ids.push_back(199999);   // (Inkling 2's <|endoftext|>)
        }
        vram_follow(false);   // (the room the first request's own buffers need, before they are made)
        if (serve_maya) {
            std::printf("INFO engine=ik2 engine_kind=ik2 model=Inkling-2 kv=%s ctx=%d gpus=%d resident=%d vision_lend=%lld\n",
                        g_kv_fp8 ? "fp8" : "f16", ctx, n_gpu, g_fast ? 1 : 0, (long long) vision_lend_bytes());
            std::printf("READY %d stop\n", ctx);
        } else {
            std::printf("@READY ctx %d\n", ctx);
        }
        std::fflush(stdout);
        // stdin on a thread: a STOP while a request runs is seen at once (the request loop looks at g_cancel)
        // (static: the reader thread is detached and may outlive this scope at QUIT)
        static std::mutex in_m;
        static std::condition_variable in_cv;
        static std::deque<std::string> in_q;
        static bool in_eof = false;
        static std::atomic<bool> busy{false};
        std::thread([]() {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (l == "STOP" || l.rfind("STOP ", 0) == 0) {
                    if (busy) g_cancel = 1;
                    continue;
                }
                std::lock_guard<std::mutex> lk(in_m);
                in_q.push_back(l);
                in_cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(in_m);
            in_eof = true;
            in_cv.notify_one();
        }).detach();
        auto next_line = [&](std::string& l) {
            std::unique_lock<std::mutex> lk(in_m);
            in_cv.wait(lk, [&] { return !in_q.empty() || in_eof; });
            if (in_q.empty()) return false;
            l = std::move(in_q.front());
            in_q.pop_front();
            return true;
        };
        std::string line;
        std::mt19937_64 rng(1234);
        // speculative decoding (--draft, the resident path): the controller decides each step; IK2_DRAFT_WIDTH the
        // widest window, IK2_DRAFT_ADAPT=0 always that wide
        SpecCtl sctl;
        const bool spec_on = drafter && g_fast && g_block;
        sctl.wmax = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, kBlockMax) : 5;
        sctl.adapt = !(getenv("IK2_DRAFT_ADAPT") && !atoi(getenv("IK2_DRAFT_ADAPT")));
        while (next_line(line)) {
            std::istringstream in(line);
            std::string cmd, stops_s, ids_s, emb_path;
            int max_new = 0, top_k = 0;
            double temp = 0, top_p = 1;
            long long seed = -1;
            in >> cmd;
            if (cmd == "QUIT") {
                pop_dump();
                break;
            }
            // VLEND / VRECLAIM (between requests): the on-demand image encoder is about to start on this GPU, or has
            // ended (vision_lend_cmd)
            if (serve_maya && (cmd == "VLEND" || cmd == "VRECLAIM")) {
                std::printf("%s\n", vision_lend_cmd(cmd == "VLEND").c_str());
                std::fflush(stdout);
                continue;
            }
            // GENI: GEN with the request's pictures - "GENI <max_new> [key=value ...] <pictures file> <ids>", the file
            // the image encoder's rows (SVE1 records back to back), one row an image token of the ids in order
            const bool geni = cmd == "GENI";
            if (cmd != "GEN" && !geni) {   // (Maya's PAUSE / WRAP and the like: not offered in READY, so not sent)
                if (!serve_maya) {
                    std::printf("@END error unknown_command 0 0 0 0\n");
                    std::fflush(stdout);
                }
                continue;
            }
            std::vector<int> stops;
            if (serve_maya) {
                in >> max_new;
                std::string w;
                while (in >> w) {
                    const size_t eq = w.find('=');
                    if (eq == std::string::npos) {
                        if (geni && emb_path.empty() && ids_s.empty() && w.find_first_not_of("0123456789,-") != std::string::npos)
                            emb_path = w;   // (the pictures' file comes before the ids)
                        else
                            ids_s = w;
                        continue;
                    }
                    const std::string k = w.substr(0, eq), v = w.substr(eq + 1);
                    if (k == "temperature") temp = std::atof(v.c_str());
                    else if (k == "top_p") top_p = std::atof(v.c_str());
                    else if (k == "top_k") top_k = std::atoi(v.c_str());
                    else if (k == "seed") seed = std::atoll(v.c_str());
                }
                stops = eos_ids;
            } else {
                in >> max_new >> temp >> top_p >> seed >> stops_s >> ids_s;
                stops = parse_ints(stops_s);
            }
            const std::vector<int> ids = parse_ints(ids_s);
            if (ids.empty() || (int) ids.size() + max_new > ctx) {
                if (serve_maya)
                    std::printf("ERR %s\nDONE 0 %zu 0 0 cancel 0 0 0\n",
                                ids.empty() ? "an empty prompt" :
                                    ("the prompt and max_tokens pass the context (" + std::to_string(ctx) + ")").c_str(),
                                ids.size());
                else
                    std::printf("@END error %s %zu 0 0 0\n", ids.empty() ? "empty_prompt" : "context_length", ids.size());
                std::fflush(stdout);
                continue;
            }
            g_img.clear();
            std::vector<uint64_t> sig(ids.size(), 0);
            if (!emb_path.empty()) {
                const std::string err = load_pictures(emb_path, ids, image_token, c.C, g_img, sig);
                if (!err.empty()) {
                    g_img.clear();
                    std::printf("ERR %s\nDONE 0 %zu 0 0 cancel 0 0 0\n", err.c_str(), ids.size());
                    std::fflush(stdout);
                    continue;
                }
            }
            busy = true;
            vram_log("request");
            vram_follow(true);
            if (seed >= 0) rng.seed((uint64_t) seed);
            g_cancel = 0;
            size_t L = 0;   // (a picture's position is the same only with the same rows: its hash beside its token)
            auto hsig = [&](size_t i) { return i < hist_sig.size() ? hist_sig[i] : (uint64_t) 0; };
            while (L < hist.size() && L < ids.size() && hist[L] == ids[L] && hsig(L) == sig[L]) ++L;
            const size_t common0 = L;   // (the start this request shares with the live history)
            auto usable = [&](const Snap& sn, size_t upto) {
                if (sn.pos < 0 || sn.pos > (int) upto || sn.pos >= (int) ids.size()) return false;
                if (!sn.prefix) return true;
                return std::equal(sn.toks.begin(), sn.toks.end(), ids.begin()) &&
                       std::equal(sn.tsig.begin(), sn.tsig.end(), sig.begin());
            };
            if (park_on && (hist.size() >= (size_t) kParkLeast || !parks.empty())) {
                int live = 0;   // what the state held gives this request (as below: L, or a snapshot at or before it)
                if (L == hist.size() && (L < ids.size() || !last.empty())) live = (int) L;
                else
                    for (auto& sn : snaps)
                        if (usable(sn, L)) live = std::max(live, sn.pos);
                int top = -1;   // the held conversation's latest snapshot: what parking it keeps
                for (int i = 0; i < (int) snaps.size(); ++i)
                    if (!snaps[i].prefix && snaps[i].pos >= 0 && (top < 0 || snaps[i].pos > snaps[top].pos)) top = i;
                Park* back = nullptr;   // the parked conversation this request goes on from the furthest
                for (auto& p : parks)
                    if (p->ids.size() < ids.size() && (int) p->ids.size() > live + kParkGain &&
                        (!back || p->ids.size() > back->ids.size()) && starts(p->ids, p->sig, ids, sig))
                        back = p.get();
                if (top >= 0 && snaps[top].pos >= kParkLeast && snaps[top].pos > live + kParkGain)
                    park_live(snaps[top], back);
                if (back) {
                    park_restore(*back);
                    L = hist.size();
                }
            }
            // (IK2_KV_GROW: the prompt's rows get memory as its passes reach them, below - a long prompt's first passes
            //  then borrow the room of the rows it has not reached yet for bigger chunks; the rows a longer chat
            //  backed before and this request does not reach given back first.  Only after the conversation held
            //  was put aside above: park_live copies its rows 0 .. pos - 1 to host RAM, and rows given back before
            //  that copy have no memory under them - cudaMemcpyAsync's "invalid argument", the engine ended with
            //  exit code 1 when a 37K-token chat was followed by a 9K-token one)
            kv_shrink_to((int) ids.size());
            if (L < hist.size() || L == ids.size()) {
                // back to the latest snapshot at or before L that leaves a token to run (one past it is dropped:
                // its position's state follows from a prefix the request does not share)
                int best = -1;
                for (int i = 0; i < (int) snaps.size(); ++i)
                    if (usable(snaps[i], L) && (best < 0 || snaps[i].pos > snaps[best].pos))
                        best = i;
                if (L == hist.size() && L == ids.size() && !last.empty()) {
                    // (the same tokens again: the last logits answer)
                } else if (best >= 0) {
                    const int sp = snaps[best].pos;
                    snap_copy(snaps[best], false);
                    for (auto& sn : snaps)
                        if (!sn.prefix && sn.pos > sp) sn.pos = -1;
                    hist.resize(sp);
                    if (hist_sig.size() > (size_t) sp) hist_sig.resize(sp);
                    last.clear();
                    L = sp;
                } else {
                    reset(), L = 0;
                }
            }
            const int cached = (int) L;
            // the point this request parts from the last one, after a long shared start: a prefix snapshot there
            int split = 0;
            if (common0 >= (size_t) cached + kPrefixLeast && common0 < ids.size()) split = (int) common0;
            // ... or, the first time, where the last user message starts (its role token: Inkling 2's
            // <|message_user|>, IK2_SNAP_TOKEN): a new chat shares the system prompt and the tools before it
            if (!split && snap_token >= 0)
                for (size_t q = ids.size(); q-- > (size_t) cached + kPrefixLeast;)
                    if (ids[q] == snap_token) {
                        split = (int) q;
                        break;
                    }
            const double t0 = now();
            const uint64_t miss0 = dev_cache(0).misses, bytes0 = dev_cache(0).bytes_up;
            for (auto& v : g_cnt_hist) v = 0;
            for (auto& v : g_src_hist) v = 0;
            bool cancelled = false;
            if (tier_active && ids.size() - L >= (size_t)2 * chunk) replace_expert_pools(M, false);
            if (L < ids.size()) {
                const int T_sup = g_dev[0].W.T_sup;
                const int sub_chunk = std::min(g_dev[0].W.Tm, 512);
                if (T_sup > 0 && (n_gpu == 1 || dual()) && (int) (ids.size() - L) > 64) {
                    kv_grow_to((int) ids.size());   // (before the scratch is lent: the cache cannot give back then)
                    BigScratch bs;
                    const int T_pass = big_begin(M, g_dev[0].W, dev_cache(0), (int) (ids.size() - L), (int) ids.size(), bs);
                    for (size_t p0 = L; p0 < ids.size(); p0 += T_pass) {
                        if (g_cancel) {   // (a prompt half run: nothing of it is kept)
                            cancelled = true;
                            break;
                        }
                        const int n = (int) std::min<size_t>(T_pass, ids.size() - p0);
                        const bool last_c = p0 + n == ids.size();
                        std::vector<float> lo;
                        forward_prefill_sup(M, ids.data() + p0, n, (int) p0, sub_chunk,
                                            last_c ? OutMode::kLogits : OutMode::kNone, lo, nullptr, t_exp);
                        if (last_c) last = std::move(lo);
                        if (serve_maya) {   // (read, total, ms, tok/s, reused)
                            const double ms = (now() - t0) * 1e3;
                            std::printf("PP %zu %zu %.0f %.1f %d\n", p0 + n, ids.size(), ms,
                                        (p0 + n - L) / std::max(1e-3, ms / 1e3), (int) L);
                            std::fflush(stdout);
                        }
                    }
                    big_end(g_dev[0].W, dev_cache(0), bs);
                } else {
                    ChunkLend cl;   // (a long prompt in bigger chunks, their scratch lent by the expert cache)
                    // With IK2_KV_GROW the rows get memory pass by pass, and the chunk is chosen again before each
                    // pass from what the cache can lend then: a 120K prompt's first passes take the room of the rows
                    // it has not reached for 2,048-token chunks, its last ones what is left (before, every row was
                    // backed at the start and the whole prompt ran in 512-token chunks: ~250 tok/s, every pass
                    // streaming nearly every expert).  The rows are backed before the lend: a lent cache cannot
                    // give back memory.
                    const bool step = g_kv_grow && !drafter;
                    int ch_note = 0;
                    auto lend_at = [&](size_t p0) -> int {
                        if (drafter) return chunk;
                        if (step) kv_grow_to((int) std::min(ids.size(), p0 + (size_t) std::max(g_lend_chunk, chunk)));
                        const int t = chunk_lend_begin(M, g_dev[0].W, dev_cache(0), (int) (ids.size() - p0), cl);
                        if (step && t != ch_note && ids.size() - p0 > (size_t) chunk) {
                            char m[160];
                            std::snprintf(m, sizeof m, "the prompt from token %zu in chunks of %d tokens%s", p0, t,
                                          cl.pool >= 0 ? " (their scratch lent by the expert cache)" : "");
                            note(m);
                            ch_note = t;
                        }
                        return t;
                    };
                    int ch = lend_at(L);
                    for (size_t p0 = L, n = 0; p0 < ids.size(); p0 += n) {
                        if (g_cancel) {   // (a prompt half run: nothing of it is kept)
                            cancelled = true;
                            break;
                        }
                        if (step && p0 > L) {
                            chunk_lend_end(g_dev[0].W, dev_cache(0), cl);
                            ch = lend_at(p0);
                        }
                        n = std::min<size_t>(ch, ids.size() - p0);
                        if (split > (int) p0 && split < (int) (p0 + n)) n = (size_t) split - p0;
                        const bool last_c = p0 + n == ids.size();
                        std::vector<float> lo;
                        forward(M, ids.data() + p0, n, (int) p0, false, last_c ? OutMode::kLogits : OutMode::kNone,
                                std::string(), lo, nullptr, t_exp);
                        if (last_c && getenv("IK2_PROMPT_HASH") && lo.size() >= (size_t) c.n_vocab) {
                            // (the prompt's last logits as a hash, appended to that file: two ways of reaching a
                            //  state told apart)
                            const float* row = lo.data() + lo.size() - c.n_vocab;
                            uint64_t hsh = 1469598103934665603ull;
                            for (int v = 0; v < c.n_vocab; ++v) hsh = (hsh ^ ((const uint32_t*) row)[v]) * 1099511628211ull;
                            if (FILE* f = std::fopen(getenv("IK2_PROMPT_HASH"), "a")) {
                                std::fprintf(f, "%zu tokens, from %d: %016llx\n", ids.size(), cached, (unsigned long long) hsh);
                                std::fclose(f);
                            }
                        }
                        if (last_c) last = std::move(lo);
                        if (split > 0 && (int) (p0 + n) == split) {   // (the shared start's state, for the next chat)
                            Snap& ps = snaps[kEndSnaps + psnap_next];
                            psnap_next = (psnap_next + 1) % kPrefixSnaps;
                            ps.pos = split;
                            ps.toks.assign(ids.begin(), ids.begin() + split);
                            ps.tsig.assign(sig.begin(), sig.begin() + split);
                            snap_copy(ps, true);
                        }
                        if (drafter) {   // (the drafter's context for these positions, from their taps)
                            ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, n, (int) p0);
                            if (last_c) ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
                        }
                        if (serve_maya && ids.size() - L > (size_t)chunk) {
                            const double ms = (now() - t0) * 1e3;
                            std::printf("PP %zu %zu %.0f %.1f %d\n", p0 + n, ids.size(), ms,
                                        (p0 + n - L) / std::max(1e-3, ms / 1e3), cached);
                            std::fflush(stdout);
                        }
                    }
                    chunk_lend_end(g_dev[0].W, dev_cache(0), cl);
                }
            }
            if (cancelled) {
                reset();
                if (serve_maya) std::printf("DONE 0 %zu %.1f 0 cancel 0 0 %d\n", ids.size(), (now() - t0) * 1e3, cached);
                else std::printf("@END cancelled %zu %d %.3f %.3f\n", ids.size(), cached, now() - t0, 0.0);
                std::fflush(stdout);
                busy = false;
                continue;
            }
            if (L < ids.size()) {
                hist = ids;
                hist_sig = sig;
                Snap& sn = snaps[snap_next];
                snap_next = (snap_next + 1) % kEndSnaps;
                sn.pos = (int) hist.size();
                snap_copy(sn, true);
            }
            place_decode(M, (int)ids.size());
            const double t1 = now();
            vram_log("prompt read");
            if (getenv("IK2_STATS"))
                std::printf("prefill stats: %zu tokens run, %llu expert copies (%.1f GiB) in %.2f s; experts that ran 1 / 2 / 3-7 / 8+ "
                            "tokens: %llu / %llu / %llu / %llu\n",
                            ids.size() - (size_t) cached, (unsigned long long) (dev_cache(0).misses - miss0),
                            (dev_cache(0).bytes_up - bytes0) / 1073741824.0, t1 - t0,
                            (unsigned long long) g_cnt_hist[0], (unsigned long long) g_cnt_hist[1],
                            (unsigned long long) g_cnt_hist[2], (unsigned long long) g_cnt_hist[3]);
            if (getenv("IK2_STATS"))
                std::printf("prefill sources: used and cached %llu, used and prefetched %llu, used and copied after the "
                            "routing %llu, prefetched and unused %llu\n",
                            (unsigned long long) g_src_hist[0], (unsigned long long) g_src_hist[1],
                            (unsigned long long) g_src_hist[2], (unsigned long long) g_src_hist[3]);
            // softmax(logits / T) over the top_p mass of the 1000 largest of the (logit, token) pairs given (the
            // whole vocabulary, or the candidates the resident token path found on the device: every logit of the
            // highest bins that hold 1000 - the same 1000 either way; ties: the lower token first)
            auto pick_top = [&](std::vector<std::pair<float, int>>& cd) -> int {
                const int kk = std::min((int) cd.size(), top_k > 0 ? std::min(top_k, kCandK) : kCandK);
                std::partial_sort(cd.begin(), cd.begin() + kk, cd.end(),
                                  [](const std::pair<float, int>& a2, const std::pair<float, int>& b2) {
                                      return a2.first > b2.first || (a2.first == b2.first && a2.second < b2.second);
                                  });
                std::vector<double> pr(kk);
                double z = 0;
                for (int j = 0; j < kk; ++j) z += (pr[j] = std::exp((cd[j].first - cd[0].first) / temp));
                double acc = 0;
                int keep = kk;
                for (int j = 0; j < kk; ++j) {
                    acc += pr[j] / z;
                    if (acc >= top_p) {
                        keep = j + 1;
                        break;
                    }
                }
                double zk = 0;
                for (int j = 0; j < keep; ++j) zk += pr[j];
                double u = std::uniform_real_distribution<double>(0, zk)(rng);
                for (int j = 0; j < keep; ++j) {
                    u -= pr[j];
                    if (u <= 0) return cd[j].second;
                }
                return cd[keep - 1].second;
            };
            auto pick = [&](const float* r) -> int {
                if (temp <= 0) return (int) (std::max_element(r, r + c.n_vocab) - r);
                std::vector<std::pair<float, int>> cd(c.n_vocab);
                for (int v = 0; v < c.n_vocab; ++v) cd[v] = {r[v], v};
                return pick_top(cd);
            };
            auto pick_cand = [&]() -> int {
                std::vector<std::pair<float, int>> cd(g_cand.n);
                for (int i = 0; i < g_cand.n; ++i) cd[i] = {g_cand.val[i], g_cand.idx[i]};
                return pick_top(cd);
            };
            // IK2_CAND=0: sampling takes the whole vocabulary's logits from the device every token
            const bool use_cand = !(getenv("IK2_CAND") && !std::atoi(getenv("IK2_CAND")));
            bool cand = false;   // the last token's logits came as candidates (g_cand), not in `last`
            const char* reason = "length";
            int n_out = 0, follow_at = 32;
            SlowWatch slow;
            int greedy_tok = temp <= 0 && !last.empty() ? pick(last.data()) : -1;
            int pending_sample = -1;
            const RowSampler suffix_sample = temp > 0 ? RowSampler(pick) : RowSampler{};
            int suffix_at = 0;
            SuffixStats suffix_stats;
            size_t next_placement = hist.size() + kPlacementInterval;
            for (int i = 0; i < max_new; ++i) {
                if (g_managed_experts && hist.size() >= next_placement) {
                    place_decode(M, (int)hist.size());
                    next_placement = hist.size() + kPlacementInterval;
                }
                if (g_cancel) {
                    reason = "cancelled";
                    break;
                }
                const int tok = temp <= 0             ? greedy_tok
                                : pending_sample >= 0 ? pending_sample
                                : cand                ? pick_cand()
                                                      : pick(last.data());
                pending_sample = -1;
                ++n_out;
                if (n_out % 128 == 0) vram_log("decode");
                if (n_out >= follow_at) {   // (a speculative step adds several)
                    vram_follow(false), follow_at = n_out + 32;
                    slow.check(n_out);
                }
                std::printf(serve_maya ? "T %d\n" : "@TOK %d\n", tok);
                std::fflush(stdout);
                if (std::find(stops.begin(), stops.end(), tok) != stops.end()) {
                    reason = "stop";
                    break;
                }
                if (i + 1 == max_new) break;
                if (suffix_window && i >= suffix_at) {
                    std::vector<int> next;
                    const int n =
                        verify_suffix(M, hist, tok, max_new - i - 1, stops, next, t_exp, suffix_stats, suffix_sample);
                    if (n) {
                        hist.push_back(tok);
                        if (g_cancel) {
                            if (n > 1) rollback(M, 1);
                            last.clear();
                            reason = "cancelled";
                            break;
                        }
                        for (int j = 0; j < n - 1; ++j) {
                            std::printf(serve_maya ? "T %d\n" : "@TOK %d\n", next[j]);
                            hist.push_back(next[j]);
                        }
                        std::fflush(stdout);
                        n_out += n - 1;
                        i += n - 1;
                        if (temp <= 0)
                            greedy_tok = next.back();
                        else
                            pending_sample = next.back();
                        last.clear();
                        if (n < 8) suffix_at = i + 16;
                        continue;
                    }
                }
                const int B = spec_on ? sctl.choose(std::min(max_new - i - 1, ctx - (int) hist.size())) : 1;
                if (B >= 2) {
                    SampleCfg sc;
                    sc.temp = temp, sc.top_p = top_p, sc.top_k = top_k, sc.rng = &rng;
                    std::vector<int> next;
                    const double ts = now();
                    spec_step(M, drafter, tok, (int) hist.size(), B, sc, stops, next);
                    CU(cudaStreamSynchronize(g_s));
                    sctl.took_spec(B, (int) next.size() - 1, now() - ts);
                    hist.push_back(tok);
                    for (size_t j = 0; j + 1 < next.size(); ++j) {
                        std::printf(serve_maya ? "T %d\n" : "@TOK %d\n", next[j]);
                        hist.push_back(next[j]);
                    }
                    std::fflush(stdout);
                    n_out += (int) next.size() - 1;
                    i += (int) next.size() - 1;
                    if (temp <= 0) greedy_tok = next.back();
                    else pending_sample = next.back();
                    last.clear();
                    cand = false;
                    if (g_cancel) {
                        reason = "cancelled";
                        break;
                    }
                    continue;
                }
                const double tp0 = now();
                if (temp <= 0) {
                    std::vector<float> lo;
                    std::vector<int> ag;
                    forward(M, &tok, 1, (int) hist.size(), false, OutMode::kArgmax, std::string(), lo, &ag, t_exp);
                    greedy_tok = ag[0];
                    last.clear();
                } else {
                    std::vector<float> lo;
                    forward(M, &tok, 1, (int) hist.size(), false, use_cand ? OutMode::kCand : OutMode::kLogits,
                            std::string(), lo, nullptr, t_exp);
                    cand = use_cand && g_cand.n >= 0;
                    last = std::move(lo);
                }
                if (spec_on) {   // (the drafter's context for the token: its taps, row 0)
                    ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, 1, (int) hist.size());
                    ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, 0);
                    CU(cudaStreamSynchronize(g_s));
                    sctl.took_plain(now() - tp0);
                }
                hist.push_back(tok);
            }
            if (suffix_stats.forwards)
                std::fprintf(stderr, "suffix: %d target forwards verified %d inputs, accepted %d/%d proposals\n",
                             suffix_stats.forwards, suffix_stats.inputs, suffix_stats.accepted, suffix_stats.offered);
            if (spec_on && getenv("IK2_STATS"))
                std::fprintf(stderr, "speculative: %llu windows, %llu of %llu drafts accepted, %llu plain tokens\n",
                             (unsigned long long) sctl.steps, (unsigned long long) sctl.accepted,
                             (unsigned long long) sctl.drafted, (unsigned long long) sctl.plain);
            vram_log("done");
            if (serve_maya)
                std::printf("DONE %d %zu %.1f %.1f %s %d %d %d\n", n_out, ids.size(), (t1 - t0) * 1e3,
                            (now() - t1) * 1e3, std::strcmp(reason, "cancelled") == 0 ? "cancel" : reason,
                            suffix_stats.accepted, suffix_stats.offered, cached);
            else
                std::printf("@END %s %zu %d %.3f %.3f\n", reason, ids.size(), cached, t1 - t0, now() - t1);
            std::fflush(stdout);
            busy = false;
        }
        std::fflush(stdout);
        std::_Exit(0);   // (QUIT / end of input: out at once - the OS frees the pinned runs and the driver's state; a full
                         //  teardown took >30 s - from the original Maya)
    }
    if ((int) prompt.size() + gen > ctx) die("prompt + gen past --ctx");
    // the prompt
    std::vector<float> logits;
    double t_exp = 0;
    const double tp = now();
    const bool all = !dump.empty();
    int first_best = -1;
    const int T_sup = g_dev[0].W.T_sup;
    const int sub_chunk = std::min(g_dev[0].W.Tm, 512);
    kv_grow_to((int) prompt.size());   // (IK2_KV_GROW: the prompt's rows before a scratch is lent - a lent cache gives back nothing)
    if (T_sup > 0 && (n_gpu == 1 || dual()) && !drafter && !all && (int) prompt.size() > 64) {
        BigScratch bs;
        const int T_pass = big_begin(M, g_dev[0].W, dev_cache(0), (int) prompt.size(), (int) prompt.size(), bs);
        if (T_pass != T_sup) std::printf("prefill passes of %d tokens (scratch lent by the expert cache)\n", T_pass);
        for (int p0 = 0; p0 < (int) prompt.size(); p0 += T_pass) {
            const int n = std::min(T_pass, (int) prompt.size() - p0);
            const bool last = p0 + n == (int) prompt.size();
            const OutMode om = (last && gen > 0) ? OutMode::kArgmax : OutMode::kNone;
            std::vector<float> lo;
            std::vector<int> ag;
            forward_prefill_sup(M, prompt.data() + p0, n, p0, sub_chunk, om, lo, &ag, t_exp);
            if (last && !ag.empty()) first_best = ag[0];
        }
        big_end(g_dev[0].W, dev_cache(0), bs);
    } else {
        ChunkLend cl;
        const int ch = (!drafter && !all) ? chunk_lend_begin(M, g_dev[0].W, dev_cache(0), (int) prompt.size(), cl) : chunk;
        if (ch != chunk)
            std::printf("prompt chunks of %d tokens (scratch lent by the expert cache: pool %d keeps %d slots)\n", ch,
                        cl.pool, dev_cache(0).pools[cl.pool].n_active);
        for (int p0 = 0; p0 < (int) prompt.size(); p0 += ch) {
            const int n = std::min(ch, (int) prompt.size() - p0);
            const bool last = p0 + n == (int) prompt.size();
            // (IK2_PROMPT_HASH: the prompt's last logits as a hash, to tell two ways of running a prompt apart)
            static const bool phash = getenv("IK2_PROMPT_HASH") != nullptr;
            const OutMode om = all ? OutMode::kLogits : (!last ? OutMode::kNone : (phash ? OutMode::kLogits : (gen > 0 || drafter) ? OutMode::kArgmax : OutMode::kNone));
            std::vector<float> lo;
            std::vector<int> ag;
            forward(M, prompt.data() + p0, n, p0, all, om, all ? dump : std::string(), lo, &ag, t_exp);
            if (all) logits.insert(logits.end(), lo.begin(), lo.end());
            else if (last && phash && !lo.empty()) {
                const float* row = lo.data() + lo.size() - c.n_vocab;
                uint64_t hsh = 1469598103934665603ull;
                for (int v = 0; v < c.n_vocab; ++v) hsh = (hsh ^ ((const uint32_t*) row)[v]) * 1099511628211ull;
                first_best = (int) (std::max_element(row, row + c.n_vocab) - row);
                std::printf("prompt logits hash %016llx, argmax %d\n", (unsigned long long) hsh, first_best);
            } else if (last && !ag.empty()) first_best = ag[0];
            if (drafter) {
                ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, n, p0);
                if (last) ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
            }
        }
        chunk_lend_end(g_dev[0].W, dev_cache(0), cl);
    }
    const double prompt_s = now() - tp;
    std::printf("prompt: %zu tokens in %.2f s (%.1f tok/s); experts %.2f s of it, uploads %.2f s; cache %llu hits, "
                "%llu misses, %.1f GiB copied\n",
                prompt.size(), prompt_s, prompt.size() / prompt_s, t_exp, ec_sum([](ExpertCache& e) { return e.t_up; }),
                (unsigned long long) ec_sum([](ExpertCache& e) { return e.hits; }),
                (unsigned long long) ec_sum([](ExpertCache& e) { return e.misses; }),
                ec_sum([](ExpertCache& e) { return e.bytes_up; }) / 1073741824.0);
    if (g_prof) {   // (the prompt's own phases: g_pf is reset for the generation below)
        const double gib = ec_sum([](ExpertCache& e) { return e.bytes_up; }) / 1073741824.0;
        std::printf("prompt profile: attention %.2f s, router %.2f s, uploads %.2f s (%.1f GiB, %.1f GB/s), experts %.2f s, "
                    "rest %.2f s\n", g_pf.attn, g_pf.route, g_pf.upload, gib,
                    g_pf.upload > 0 ? gib * 1.073741824 / g_pf.upload : 0.0, g_pf.experts, g_pf.rest);
    }
    std::fflush(stdout);
    if (all) {
        // log-probabilities of every prompt position
        std::vector<float> lp(logits.size());
        for (size_t t = 0; t < prompt.size(); ++t) {
            const float* r = logits.data() + t * c.n_vocab;
            double m = -1e30, s = 0;
            for (int v = 0; v < c.n_vocab; ++v) m = std::max(m, (double) r[v]);
            for (int v = 0; v < c.n_vocab; ++v) s += std::exp(r[v] - m);
            const double ls = m + std::log(s);
            for (int v = 0; v < c.n_vocab; ++v) lp[t * c.n_vocab + v] = (float) (r[v] - ls);
        }
        FILE* f = std::fopen((dump + "/logprobs.f32").c_str(), "wb");
        std::fwrite(lp.data(), 4, lp.size(), f);
        std::fclose(f);
        const float* r_last = logits.data() + (prompt.size() - 1) * c.n_vocab;
        first_best = (int) (std::max_element(r_last, r_last + c.n_vocab) - r_last);
        logits.clear();
    }
    if (gen) place_decode(M, (int)prompt.size());
    // greedy generation
    g_pf = Prof{};
    std::vector<int> out;
    const double tg = now();
    const uint64_t h0 = (uint64_t) ec_sum([](ExpertCache& e) { return e.hits; }),
                   m0 = (uint64_t) ec_sum([](ExpertCache& e) { return e.misses; });
    int n_steps = 0;
    const int verify_check = getenv("IK2_VERIFY_CHECK") ? std::atoi(getenv("IK2_VERIFY_CHECK")) : 0;
    const int block_check = getenv("IK2_BLOCK_CHECK") ? std::atoi(getenv("IK2_BLOCK_CHECK")) : 0;
    double t_draft = 0, t_verify = 0;
    std::vector<int> acc_hist(ik2::draft::kBlock, 0);
    // IK2_FORCE=FILE (comma-separated ids): the tokens fed are these instead of the model's own picks, and how often
    // its pick agrees with the next one is counted - two builds then run the same tokens (a fair speed comparison)
    // and the agreement measures their numerics on real text
    std::vector<int> force;
    int agree = 0;
    if (getenv("IK2_FORCE")) {
        FILE* ff = std::fopen(getenv("IK2_FORCE"), "r");
        if (!ff) die("IK2_FORCE: cannot read the file");
        int v;
        while (std::fscanf(ff, "%d,", &v) == 1) force.push_back(v);
        std::fclose(ff);
    }
    // IK2_LOGITS_OUT=FILE: every generated token's logits [n_vocab] F32 appended there (with IK2_FORCE: two builds'
    // logits over the same tokens, to compare)
    FILE* lo = getenv("IK2_LOGITS_OUT") ? std::fopen(getenv("IK2_LOGITS_OUT"), "wb") : nullptr;
    const bool use_suffix = suffix_window && !lo && force.empty() && !drafter;
    std::vector<int> suffix_hist;
    if (use_suffix) suffix_hist = prompt;
    int suffix_at = 0;
    SuffixStats suffix_stats;
    int next_placement = kPlacementInterval;
    for (int i = 0, best = first_best; i < gen && !drafter; ++i) {
        if (g_managed_experts && i >= next_placement) {
            place_decode(M, (int)prompt.size() + i);
            next_placement = i + kPlacementInterval;
        }
        const int tok = i < (int) force.size() ? force[i] : best;
        if (i < (int) force.size()) agree += best == force[i];
        out.push_back(tok);
        std::printf("%d%s", tok, i + 1 < gen ? "," : "\n");
        std::fflush(stdout);
        if (i + 1 == gen) break;
        if (use_suffix) {
            std::vector<int> next;
            const int n =
                i < suffix_at ? 0 : verify_suffix(M, suffix_hist, tok, gen - i - 1, {}, next, t_exp, suffix_stats);
            suffix_hist.push_back(tok);
            if (n) {
                for (int j = 0; j < n - 1; ++j) {
                    out.push_back(next[j]);
                    suffix_hist.push_back(next[j]);
                    std::printf("%d,", next[j]);
                }
                i += n - 1;
                best = next.back();
                if (n < 8) suffix_at = i + 16;
                continue;
            }
        }
        std::vector<int> ag;
        if (lo) logits.clear();
        forward(M, &tok, 1, (int) prompt.size() + i, false, lo ? OutMode::kLogits : OutMode::kArgmax, std::string(),
                logits, &ag, t_exp);
        if (lo) {
            std::fwrite(logits.data(), sizeof(float), (size_t) c.n_vocab, lo);
            best = (int) (std::max_element(logits.begin(), logits.begin() + c.n_vocab) - logits.begin());
        } else {
            best = ag[0];
        }
    }
    if (lo) std::fclose(lo);
    if (!force.empty())
        std::printf("forced: %d tokens fed, the model's pick agreed with the next one %d times (%.2f%%)\n",
                    (int) std::min<size_t>(force.size(), out.size()), agree,
                    100.0 * agree / std::max<size_t>(1, std::min<size_t>(force.size(), out.size())));

    if (suffix_stats.forwards)
        std::fprintf(stderr, "suffix: %d target forwards verified %d inputs, accepted %d/%d proposals\n",
                     suffix_stats.forwards, suffix_stats.inputs, suffix_stats.accepted, suffix_stats.offered);
    SpecCtl ctl;
    if (drafter && g_fast && g_block) {
        // (the resident path: the controller picks plain tokens or a window; greedy, as the CLI's generation is)
        ctl.wmax = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, kBlockMax) : 5;
        ctl.adapt = !(getenv("IK2_DRAFT_ADAPT") && !atoi(getenv("IK2_DRAFT_ADAPT")));
        int anchor = first_best, P = (int) prompt.size();
        out.push_back(anchor);
        const SampleCfg sc;
        std::vector<int> next;
        while ((int) out.size() < gen && P < ctx) {
            const int room = std::min(gen - (int) out.size(), ctx - P);
            const int B = ctl.choose(room);
            const double ts = now();
            if (B < 2) {
                std::vector<float> lo;
                std::vector<int> ag;
                forward(M, &anchor, 1, P, false, OutMode::kArgmax, std::string(), lo, &ag, t_exp);
                ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, 1, P);
                ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, 0);
                CU(cudaStreamSynchronize(g_s));
                ctl.took_plain(now() - ts);
                anchor = ag[0], P += 1;
                out.push_back(anchor);
                continue;
            }
            spec_step(M, drafter, anchor, P, B, sc, std::vector<int>{}, next);
            CU(cudaStreamSynchronize(g_s));
            ctl.took_spec(B, (int) next.size() - 1, now() - ts);
            for (int j = 0; j < (int) next.size() && (int) out.size() < gen; ++j) out.push_back(next[j]);
            P += (int) next.size();
            anchor = next.back();
        }
        for (size_t j = 0; j < out.size(); ++j) std::printf("%d%s", out[j], j + 1 < out.size() ? "," : "\n");
    } else if (drafter) {
        // draft 7 after the anchor, verify the 8 in one call, keep the agreeing prefix and the target's next token
        float *raw = dalloc<float>(c.C), *anchor_h = dalloc<float>(c.C);
        auto argmax_row = [&](const float* r) { return (int) (std::max_element(r, r + c.n_vocab) - r); };
        int anchor = first_best, P = (int) prompt.size();
        out.push_back(anchor);
        // IK2_DRAFT_WIDTH: the tokens a step verifies, the anchor and width - 1 drafts (2 .. 8)
        const int width = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, ik2::draft::kBlock)
                                                    : ik2::draft::kBlock;
        const bool margin_check = getenv("IK2_MARGIN") != nullptr;
        while ((int) out.size() < gen && P < ctx) {
            const int B = std::min(width, ctx - P);
            const double t0 = now();
            embed_row(M, anchor, raw, anchor_h);
            int dr[ik2::draft::kBlock - 1];
            if (B > 1) ik2::draft::propose(drafter, anchor, anchor_h, P, draft_head, c.n_rows, c.n_vocab, dr, B - 1);
            const double t1 = now();
            int tk[ik2::draft::kBlock];
            tk[0] = anchor;
            for (int j = 1; j < B; ++j) tk[j] = dr[j - 1];
            g_rec = true;
            logits.clear();
            std::vector<int> ag;
            const bool need_logits = n_steps < verify_check || margin_check;
            const bool use_block = g_fast && g_block && !need_logits;
            if (use_block && n_steps < block_check) {
                // (IK2_BLOCK_CHECK=n: the first n windows through both paths, their logits compared; forward()'s
                //  then taken)
                std::vector<float> lb;
                fast_block(M, tk, B, P, OutMode::kLogits, lb, nullptr);
                block_rollback(0);
                forward(M, tk, B, P, true, OutMode::kLogits, std::string(), logits, nullptr, t_exp);
                double mx = 0, kl = 0;
                int dis = 0;
                for (int j = 0; j < B; ++j) {
                    const float* a = logits.data() + (size_t) j * c.n_vocab;
                    const float* b = lb.data() + (size_t) j * c.n_vocab;
                    double ma = -1e30, mb = -1e30, sa = 0, sb = 0;
                    for (int v = 0; v < c.n_vocab; ++v) ma = std::max(ma, (double) a[v]), mb = std::max(mb, (double) b[v]);
                    for (int v = 0; v < c.n_vocab; ++v) sa += std::exp(a[v] - ma), sb += std::exp(b[v] - mb);
                    for (int v = 0; v < c.n_vocab; ++v) {
                        mx = std::max(mx, (double) std::fabs(a[v] - b[v]));
                        const double pa = std::exp(a[v] - ma) / sa;
                        if (pa > 0) kl += pa * ((a[v] - ma - std::log(sa)) - (b[v] - mb - std::log(sb)));
                    }
                    dis += argmax_row(a) != argmax_row(b);
                }
                std::printf("block check, step %d (%d tokens at %d): max |dlogit| %.4f, KL %.2e a row, argmax differs in %d\n",
                            n_steps, B, P, mx, kl / B, dis);
                ag.clear();
                for (int j = 0; j < B; ++j) ag.push_back(argmax_row(logits.data() + (size_t) j * c.n_vocab));
            } else if (use_block)
                fast_block(M, tk, B, P, OutMode::kArgmax, logits, &ag);
            else
                forward(M, tk, B, P, true, need_logits ? OutMode::kLogits : OutMode::kArgmax, std::string(), logits,
                        &ag, t_exp);
            if (n_steps < verify_check) {
                // the same window again through each other path (the convs' history taken back first): the
                // logits' largest difference and the argmax disagreements against the grouped run
                const bool ge = g_group_exp, ga = g_group_attn;
                const int modes[3][2] = {{0, 0}, {1, 0}, {0, 1}};
                const char* names[3] = {"neither grouped", "experts grouped only", "attention grouped only"};
                for (int m = 0; m < 3; ++m) {
                    rollback(M, 0);
                    g_group_exp = modes[m][0], g_group_attn = modes[m][1];
                    std::vector<float> lb;
                    forward(M, tk, B, P, true, OutMode::kLogits, std::string(), lb, nullptr, t_exp);
                    double mx = 0;
                    int dis = 0;
                    for (int j = 0; j < B; ++j) {
                        const float* a = logits.data() + (size_t) j * c.n_vocab;
                        const float* b = lb.data() + (size_t) j * c.n_vocab;
                        for (int v = 0; v < c.n_vocab; ++v) mx = std::max(mx, (double) std::fabs(a[v] - b[v]));
                        dis += argmax_row(a) != argmax_row(b);
                    }
                    std::printf("verify check, step %d, grouped vs %s: max |dlogit| %.4f, argmax differs in %d of %d rows\n",
                                n_steps, names[m], mx, dis, B);
                }
                g_group_exp = ge, g_group_attn = ga;
                rollback(M, 0);
                logits.clear();
                forward(M, tk, B, P, true, OutMode::kLogits, std::string(), logits, nullptr, t_exp);
            }
            g_rec = false;
            int g[ik2::draft::kBlock];
            if (need_logits) {
                for (int j = 0; j < B; ++j) g[j] = argmax_row(logits.data() + (size_t) j * c.n_vocab);
            } else {
                for (int j = 0; j < B; ++j) g[j] = ag[j];
            }
            if (margin_check) {   // the target's top-2 margin at each verified position (near ties flip)
                for (int j = 0; j < B; ++j) {
                    const float* r = logits.data() + (size_t) j * c.n_vocab;
                    float b1 = -1e30f, b2 = -1e30f;
                    int i1 = -1, i2 = -1;
                    for (int v = 0; v < c.n_vocab; ++v) {
                        if (r[v] > b1) b2 = b1, i2 = i1, b1 = r[v], i1 = v;
                        else if (r[v] > b2) b2 = r[v], i2 = v;
                    }
                    if (b1 - b2 < 0.05f)
                        std::printf("near tie at position %d: %d %.4f, %d %.4f\n", P + j, i1, b1, i2, b2);
                }
            }
            int n = 0;
            while (n < B - 1 && dr[n] == g[n]) ++n;
            if (n + 1 < B) {
                if (use_block && n_steps >= block_check) block_rollback(n + 1);
                else rollback(M, n + 1);
            }
            ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, n + 1, P);
            ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n);
            for (int j = 0; j < n && (int) out.size() < gen; ++j) out.push_back(dr[j]);
            if ((int) out.size() < gen) out.push_back(g[n]);
            anchor = g[n];
            P += n + 1;
            ++n_steps;
            ++acc_hist[n];
            t_draft += t1 - t0;
            t_verify += now() - t1;
        }
        for (size_t j = 0; j < out.size(); ++j) std::printf("%d%s", out[j], j + 1 < out.size() ? "," : "\n");
    }
    const double gen_s = now() - tg;
    if (drafter && (ctl.steps || ctl.plain)) {
        std::printf("speculative: %llu windows (%llu drafts, %llu accepted: %.2f tokens a window; accepted drafts:",
                    (unsigned long long) ctl.steps, (unsigned long long) ctl.drafted, (unsigned long long) ctl.accepted,
                    ctl.steps ? 1.0 + (double) ctl.accepted / ctl.steps : 0.0);
        for (int j = 0; j < kBlockMax; ++j) std::printf(" %llu", (unsigned long long) ctl.hist[j]);
        std::printf("), %llu plain tokens; a window %.1f ms (widths 2 .. 6:", (unsigned long long) ctl.plain,
                    ctl.c[std::min(ctl.wmax, kBlockMax)] * 1e3);
        for (int b = 2; b <= 6; ++b) std::printf(" %.1f", ctl.c[b] * 1e3);
        std::printf("), a plain token %.1f ms\n", ctl.c_plain * 1e3);
    }
    if (drafter && n_steps) {
        std::printf("speculative: %d steps, %.2f tokens a step (accepted drafts: ", n_steps,
                    (double) (out.size() - 1) / n_steps);
        for (int j = 0; j < ik2::draft::kBlock; ++j) std::printf("%d%s", acc_hist[j], j + 1 < ik2::draft::kBlock ? " " : "");
        std::printf("); drafting %.1f ms a step, verifying %.1f ms\n", t_draft * 1e3 / n_steps, t_verify * 1e3 / n_steps);
    }
    if (g_pool)
        std::printf("CPU lane: %d threads, %llu experts computed on the CPU (%.2f ms each at the end), %llu waited for\n",
                    g_pool->size(), (unsigned long long) g_n_cpu, g_t_cpu * 1e3, (unsigned long long) g_n_wait);
    if (g_pool && g_cpu_batches)
        std::printf("CPU lane batches: %ld, %.1f us each, Q8_0 %.2f ms a job\n", g_cpu_batches,
                    g_cpu_busy / g_cpu_batches * 1e6, g_t_cpu_f[1] * 1e3);
    if (g_lgraph_built) std::printf("layer graphs: %ld recorded\n", g_lgraph_built);
    if (g_tg.tokens)
        std::printf("token graph: %llu tokens, %.2f ms each (picks waited for %.2f ms, CPU lane %.2f ms); %llu hits, "
                    "%llu on the CPU, %llu read from host memory, %llu copied in; %llu graphs recorded\n",
                    (unsigned long long) g_tg.tokens, g_tg.t_all / g_tg.tokens * 1e3, g_tg.t_route / g_tg.tokens * 1e3,
                    g_tg.t_cpu / g_tg.tokens * 1e3, (unsigned long long) g_tg.hits, (unsigned long long) g_tg.misses,
                    (unsigned long long) g_tg.zc, (unsigned long long) g_tg.copies, (unsigned long long) g_tg.recorded);
    if (getenv("IK2_HOSTPROF") && g_hp[3] > 0)
        std::printf("one-token forwards: %.0f, %.2f ms each: route syncs %.2f ms, CPU lane waits %.2f ms, rest %.2f ms\n",
                    g_hp[3], g_hp[2] / g_hp[3] * 1e3, g_hp[0] / g_hp[3] * 1e3, g_hp[1] / g_hp[3] * 1e3,
                    (g_hp[2] - g_hp[0] - g_hp[1]) / g_hp[3] * 1e3);
    if (g_prof)
        std::printf("profile (all calls): attention %.2f s, router %.2f s, uploads %.2f s, experts %.2f s, rest %.2f s\n",
                    g_pf.attn, g_pf.route, g_pf.upload, g_pf.experts, g_pf.rest);
    if (out.size() > 1)
        std::printf("generation: %d tokens in %.2f s (%.2f tok/s); cache %llu hits, %llu misses in it\n",
                    (int) out.size() - 1, gen_s, (out.size() - 1) / gen_s, (unsigned long long) (ec_sum([](ExpertCache& e) { return e.hits; }) - h0),
                    (unsigned long long) (ec_sum([](ExpertCache& e) { return e.misses; }) - m0));
    std::printf("generated:");
    for (int t : out) std::printf(" %d", t);
    std::printf("\n");
    std::fflush(stdout);
    if (g_trace) std::fclose(g_trace);
    pop_dump();
    return 0;
}
