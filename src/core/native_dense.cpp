#include "strata/core/native_dense.hpp"
#include "strata/core/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/env_switch.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <set>

namespace strata::core {
namespace {
// MANTISSA_HC_NATIVE (on by default): the hyper-connection weights (hc_{attn,ffn}_{down,up,inject}) are served
// from the GGUF's own Q8_0 blocks instead of the pack's BF16 copy (`iq_pack.py --compat-bf16` widens them from Q8_0): 1.06 bytes per
// weight instead of 2 (~320 MB less VRAM and dense traffic per token on Qwen4 35B-A3B), and the file's exact values.
// Read by the fused hyper-connection kernels (fused_gr.cu, WQ8) and, for prompts, dequantized to BF16 per chunk.
// On by default since the field tests (8 GB: +5-6 tok/s decode and 1354 expert slots instead of 1187; 6 GB: more
// prompt speed too). MANTISSA_HC_NATIVE=0 keeps the BF16 copy. The program turns it off (native_dense_set_hc) for
// the modes without the fused read (--gpu-stages, layer dumps, stage timing), which only take BF16 weights.
bool is_hc_weight(const std::string& name) {
    return name.ends_with(".hc_attn_down.weight") || name.ends_with(".hc_attn_up.weight") ||
           name.ends_with(".hc_attn_inject.weight") || name.ends_with(".hc_ffn_down.weight") ||
           name.ends_with(".hc_ffn_up.weight") || name.ends_with(".hc_ffn_inject.weight");
}
bool g_hc_allowed = true;
bool hc_native_enabled() {
    static const bool env_on = [] {
        const char* e = std::getenv("MANTISSA_HC_NATIVE");   // unset: on; 0/false/off/no: off
        return e == nullptr || strata::platform::env_switch_value(e);
    }();
    return env_on && g_hc_allowed;
}
bool eligible(const strata::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    if (is_hc_weight(name)) return hc_native_enabled() && tensor.type == 8;   // GGML_TYPE_Q8_0 only
    // Match the native PLE kernel: Q2_0, IQ3_XXS and IQ4_XS. Other keys retain the packed BF16 fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23);
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// the trunk's layers: a GGUF that ships its MTP block counts it into block_count (nextn_predict_layers more) - the
// runner serves the trunk, so blk.<trunk>.* and above are not its (and have no canonical entry)
int trunk_layers(const strata::GgufFile& gguf) {
    const auto* bc = gguf.get("qwen4exp.block_count");
    const auto* nextn = gguf.get("qwen4exp.nextn_predict_layers");
    return bc ? (int) (bc->u - (nextn ? nextn->u : 0)) : INT_MAX;
}
bool in_mtp_block(const strata::TensorInfo& tensor, int trunk) {
    const auto& name = tensor.name;
    if (trunk == INT_MAX || name.rfind("blk.", 0) != 0) return false;
    return std::atoi(name.c_str() + 4) >= trunk;
}
struct DeviceFree { void operator()(void* p) const { if (p) cudaFree(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    DevicePtr data;
    void* in_pool = nullptr;   // a hyper-connection weight: its place in the one shared allocation
};
// The hc weights are 240 matrices of ~2.2 MB on Qwen4 35B-A3B: one cudaMalloc each is rounded up by the driver
// (2 MB granules on Windows), which on the field test ate the whole VRAM saving (free VRAM after load the same as
// with the BF16 copy).  They go into ONE allocation instead, each at a 256-byte boundary.
constexpr uint64_t kHcAlign = 256;
uint64_t hc_aligned(uint64_t b) { return (b + kHcAlign - 1) / kHcAlign * kHcAlign; }
}

void native_dense_set_hc(bool allowed) { g_hc_allowed = allowed; }

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            const int trunk = trunk_layers(gguf);
            for (const auto& tensor : gguf.tensors())
                if (eligible(tensor, include_ple_key) && !in_mtp_block(tensor, trunk) &&
                    strata::kernels::native_mmvq_supported(tensor.type) &&
                    tensor.shape.size() == 2)
                    out.insert(tensor.name);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

NativeDense::~NativeDense() {
    if (scratch_) cudaFree(scratch_);
    for (void* p : weights_) cudaFree(p);
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key) {
    if (scratch_ || !weights_.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    try {
        std::vector<Pending> pending;
        std::set<std::string> seen;
        int max_in = 0;
        uint64_t total = 0;
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        DevicePtr hc_pool;
        uint64_t hc_total = 0, hc_at = 0;
        if (hc_native_enabled()) {
            for (const auto& path : shards) {
                strata::GgufFile gguf(path);
                const int trunk = trunk_layers(gguf);
                for (const auto& tensor : gguf.tensors())
                    if (is_hc_weight(tensor.name) && eligible(tensor, include_ple_key) && !in_mtp_block(tensor, trunk) &&
                        tensor.shape.size() == 2 && tensor.shape[0] <= INT_MAX && tensor.shape[1] <= INT_MAX)
                        hc_total += hc_aligned(strata::kernels::native_mmvq_weight_bytes(
                            tensor.type, (int) tensor.shape[0], (int) tensor.shape[1]));
            }
            if (hc_total) {
                void* allocation = nullptr;
                const auto status = cudaMalloc(&allocation, hc_total);
                hc_pool.reset(allocation);
                if (status != cudaSuccess) {
                    err = std::string("native dense: the hyper-connection weights (MANTISSA_HC_NATIVE): ") +
                          cudaGetErrorString(status);
                    return false;
                }
            }
        }
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture")) {
                err = strata::check_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number || !tensors ||
                       count->u != split_count || number->u == 0 || number->u >= split_count ||
                       tensors->u != split_tensors) {
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors()) offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap"; return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !strata::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
            }
            const int trunk = trunk_layers(gguf);
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || in_mtp_block(tensor, trunk)) continue;
                if (!seen.insert(tensor.name).second) {
                    err = "native dense: duplicate tensor " + tensor.name; return false;
                }
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                }
                auto& ref = found->second;
                if (ref.native_data) { err = "native dense: override already attached"; return false; }
                if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                const bool hc = is_hc_weight(tensor.name);   // its pack copy is BF16 (--compat-bf16), not quantized
                if ((!ref.quantized() && !hc) || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
                const auto bytes = strata::kernels::native_mmvq_weight_bytes(
                    tensor.type, (int) ref.ne0, (int) ref.ne1);
                void* allocation = nullptr;
                void* in_pool = nullptr;
                cudaError_t status = cudaSuccess;
                if (hc) {
                    if (hc_at + hc_aligned(bytes) > hc_total) {
                        err = "native dense: the hyper-connection weights outgrew their allocation: " + tensor.name;
                        return false;
                    }
                    in_pool = static_cast<uint8_t*>(hc_pool.get()) + hc_at;
                    hc_at += hc_aligned(bytes);
                } else {
                    status = cudaMalloc(&allocation, bytes);
                }
                DevicePtr data(allocation);
                void* dst = hc ? in_pool : data.get();
                if (status == cudaSuccess)
                    status = cudaMemcpy(dst, gguf.tensor_data(tensor), bytes, cudaMemcpyHostToDevice);
                if (status != cudaSuccess) {
                    err = "native dense upload " + tensor.name + ": " + cudaGetErrorString(status); return false;
                }
                if (!hc) max_in = (std::max)(max_in, (int) ref.ne0);   // (the hc kernels never use the q8_1 scratch)
                total += bytes;
                pending.push_back(Pending{&ref, (int) tensor.type, bytes, std::move(data), in_pool});
            }
        }
        if (pending.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        void* allocation = nullptr;
        const auto status = cudaMalloc(&allocation, strata::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != cudaSuccess) { err = std::string("native dense scratch: ") + cudaGetErrorString(status); return false; }
        // All checks and allocations finish before publishing any reference.
        weights_.reserve(pending.size());
        for (auto& item : pending) {
            item.ref->native_data = item.in_pool ? item.in_pool : item.data.get();
            item.ref->native_type = item.type;
            item.ref->native_q8_1 = scratch.get();
            if (!item.in_pool) weights_.push_back(item.data.release());
        }
        if (hc_pool) weights_.push_back(hc_pool.release());
        scratch_ = scratch.release();
        bytes_ = total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
} // namespace strata::core
