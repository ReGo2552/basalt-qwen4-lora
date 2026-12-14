#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <type_traits>

namespace basalt::models::qwen4exp::lora {

// Graphs capture only the address of a slot. The rank, scale and device pointers are read on every replay.
struct Slot {
    float* a;
    float* b;
    float scale;
    int rank;
};

namespace {
constexpr int kLayers = 40, kInterval = 4, kQsaTargets = 4, kTargets = (int) Target::SharedDown + 1;
constexpr int kGdnBegin = kLayers / kInterval * kQsaTargets;
constexpr int kSharedBegin = kGdnBegin + kLayers - kLayers / kInterval;
constexpr int kSlots = kSharedBegin + kLayers;
constexpr int kRank = 128, kRows = 256, kThreads = 128;
constexpr int kHidden = kA3b.embd, kAttention = kA3b.value(), kKv = 2 * 256;

int slot_of(int64_t layer, Target target) {
    if (layer < 0 || layer >= kLayers) return -1;
    const bool qsa = layer % kInterval == kInterval - 1;
    if (target == Target::SharedDown) return kSharedBegin + (int) layer;
    if (target == Target::GdnOut) return qsa ? -1 : kGdnBegin + (int) (layer - layer / kInterval);
    if (!qsa || (unsigned) target >= kQsaTargets) return -1;
    return (int) (layer / kInterval) * kQsaTargets + (int) target;
}
int inputs(Target t) {
    if (t == Target::SharedDown) return kA3b.ff;
    return t == Target::O || t == Target::GdnOut ? kAttention : kHidden;
}
int outputs(Target t) {
    if (t == Target::Q) return 2 * kAttention;
    return t == Target::K || t == Target::V ? kKv : kHidden;
}

bool check(cudaError_t status, const char* op, std::string& err) {
    if (status == cudaSuccess) return true;
    err = std::string("Qwen4 LoRA: ") + op + ": " + cudaGetErrorString(status);
    return false;
}

__device__ __forceinline__ float warp_sum(float val) {
    for (int d = 16; d; d >>= 1) val += __shfl_down_sync(0xffffffff, val, d);
    return val;
}

// One block per row and rank. The reduction order is independent of the window and row number.
template <class X>
__device__ void shrink(const Slot& slot, const X* x, float* z, int in, int r, int row, int t) {
    if (r >= slot.rank) return;
    const float* a = slot.a + r * in;
    x += row * in;
    float sum = 0;
    for (int i = t; i < in; i += kThreads) {
        float xi;
        if constexpr (std::is_same_v<X, float>) xi = x[i];
        else xi = __half2float(__ushort_as_half(x[i]));
        sum = fmaf(a[i], xi, sum);
    }
    sum = warp_sum(sum);
    __shared__ float partial[kThreads / 32];
    if ((t & 31) == 0) partial[t / 32] = sum;
    __syncthreads();
    if (t < 32) {
        sum = warp_sum(t < kThreads / 32 ? partial[t] : 0.0f);
        if (t == 0) z[row * kRank + r] = sum;
    }
}

template <class X>
__global__ void shrink_kernel(const Slot* slot, const X* x, float* z, int in) {
    shrink(*slot, x, z, in, blockIdx.x, blockIdx.y, threadIdx.x);
}

// A warp owns a whole output. No atomics, no writes at all on a base or untargeted projection.
template <class Y>
__device__ void expand(const Slot& slot, const float* z, Y* y, int out, int col, int row, int lane) {
    if (!slot.rank || col >= out) return;
    const float* b = slot.b + col * slot.rank;
    float sum = 0;
    for (int i = lane; i < slot.rank; i += 32) sum = fmaf(b[i], z[row * kRank + i], sum);
    sum = warp_sum(sum);
    if (lane != 0) return;
    Y& v = y[row * out + col];
    if constexpr (std::is_same_v<Y, float>) v = fmaf(slot.scale, sum, v);
    else {
        const float base = __bfloat162float(__ushort_as_bfloat16(v));
        v = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(slot.scale, sum, base)));
    }
}

template <class Y>
__global__ void expand_kernel(const Slot* slot, const float* z, Y* y, int out) {
    expand(*slot, z, y, out, (blockIdx.x * kThreads + threadIdx.x) / 32, blockIdx.y, threadIdx.x & 31);
}
}  // namespace

size_t Device::bytes(const Adapter& adapter) {
    size_t n = 0;
    for (const auto& p : adapter.projections)
        if ((unsigned) p.target < kTargets) n += (p.a.size() + p.b.size()) * sizeof(float);
    return n;
}

size_t Device::max_bytes() {
    // All ordinary targets share one budget: a full-rank QSA adapter still fits without reserving
    // extra VRAM for projections an adapter may not target.
    size_t n = 0;
    for (Target t : {Target::Q, Target::K, Target::V, Target::O}) n += inputs(t) + outputs(t);
    return n * kRank * (kLayers / kInterval) * sizeof(float);
}

size_t Device::overhead() {
    return kSlots * sizeof(Slot) + kTargets * kRows * kRank * sizeof(float);
}

Device::~Device() {
    if (slots_) cudaFree(slots_);
}

bool Device::init(core::ModelGeometry& g, std::string& err, size_t reserve_bytes) {
    static_assert(sizeof ranks_ / sizeof *ranks_ == kSlots);
    if (slots_ || g.lora) {
        err = "Qwen4 LoRA: already initialized";
        return false;
    }
    if (g.n_layers != kLayers || g.qsa_interval != kInterval || g.n_embd != kHidden ||
        g.n_head != kA3b.heads || g.head_dim != 256 || g.n_head_kv != 2 || g.idx_key_dim != kA3b.idx_dim ||
        g.hc_lr != kA3b.lr || g.ssm_state_size != 128 || g.ssm_v_heads != kA3b.gdn_v ||
        g.ssm_value_dim != kAttention || g.n_ff != kA3b.ff || g.n_expert != 256) {
        err = "Qwen4 LoRA: expected Qwen4-35B-A3B geometry";
        return false;
    }
    capacity_ = reserve_bytes ? std::min(reserve_bytes, max_bytes()) : max_bytes();
    if (!check(cudaGetDevice(&device_), "device", err) ||
        !check(cudaMalloc(&slots_, overhead() + capacity_), "reserve", err) || !bind(nullptr, err))
        return false;
    g.lora = this;
    return true;
}

bool Device::bind(const Adapter* adapter, std::string& err) {
    int current = -1;
    if (!check(cudaGetDevice(&current), "device", err)) return false;
    if (!slots_ || current != device_) {
        err = "Qwen4 LoRA: binding on the wrong device or before initialization";
        return false;
    }
    Slot table[kSlots]{};
    auto* at = reinterpret_cast<float*>(reinterpret_cast<char*>(slots_) + overhead());
    if (adapter) {
        if (adapter->projections.empty() || bytes(*adapter) > capacity_) {
            err = "Qwen4 LoRA: empty adapter or adapter exceeds the reserved memory";
            return false;
        }
        for (const auto& p : adapter->projections) {
            const int i = slot_of(p.layer, p.target);
            if (i < 0 || table[i].rank || p.rank < 1 || p.rank > kRank || !(p.scale > 0) || !std::isfinite(p.scale) ||
                p.in != inputs(p.target) || p.out != outputs(p.target) ||
                p.a.size() != (size_t) p.rank * p.in || p.b.size() != (size_t) p.rank * p.out) {
                err = "Qwen4 LoRA: invalid or duplicate projection on layer " + std::to_string(p.layer);
                return false;
            }
            table[i] = {at, at + p.a.size(), p.scale, p.rank};
            at += p.a.size() + p.b.size();
        }
    }

    // The arena is reused in place. Join all model streams before overwriting it, and publish the descriptors
    // only after the new factors have been copied. Nonblocking streams must also see the new table before replay.
    ready_ = false;
    if (!check(cudaDeviceSynchronize(), "join before switch", err)) return false;
    if (adapter) {
        for (const auto& p : adapter->projections) {
            const Slot& slot = table[slot_of(p.layer, p.target)];
            if (!check(cudaMemcpy(slot.a, p.a.data(), p.a.size() * sizeof(float),
                                  cudaMemcpyHostToDevice), "upload A", err) ||
                !check(cudaMemcpy(slot.b, p.b.data(), p.b.size() * sizeof(float),
                                  cudaMemcpyHostToDevice), "upload B", err))
                return false;
        }
    }
    if (!check(cudaMemcpy(slots_, table, sizeof table, cudaMemcpyHostToDevice), "publish table", err) ||
        !check(cudaDeviceSynchronize(), "join after switch", err)) return false;
    for (int i = 0; i < kSlots; ++i) ranks_[i] = table[i].rank;
    ready_ = true;
    return true;
}

bool Device::may_add(int64_t layer, Target target, void* stream) const {
    const int i = slot_of(layer, target);
    if (!ready_ || i < 0 || ranks_[i] != 0) return true;
    cudaStreamCaptureStatus capture{};
    return cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &capture) != cudaSuccess ||
           capture != cudaStreamCaptureStatusNone;
}

template <class X, class Y>
bool Device::add(int64_t layer, Target target, const X* x, Y* y, int64_t rows, void* stream, std::string& err) const {
    const int i = slot_of(layer, target);
    if (!ready_ || i < 0 || !x || !y || rows <= 0) {
        err = "Qwen4 LoRA: invalid projection or incomplete binding";
        return false;
    }
    const auto cs = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture{};
    if (!check(cudaStreamIsCapturing(cs, &capture), "query capture", err)) return false;
    // A replay may select another adapter or no adapter. Eager execution can skip absent slots.
    const int rank = capture == cudaStreamCaptureStatusNone ? ranks_[i] : kRank;
    if (!rank) return true;
    const int in = inputs(target), out = outputs(target);
    auto* z = reinterpret_cast<float*>(slots_ + kSlots) + (int) target * kRows * kRank;
    for (int64_t start = 0; start < rows; start += kRows) {
        const int n = (int) std::min<int64_t>(rows - start, kRows);
        shrink_kernel<<<dim3(rank, n), kThreads, 0, cs>>>(slots_ + i, x + start * in, z, in);
        if (!check(cudaGetLastError(), "shrink", err)) return false;
        expand_kernel<<<dim3((out * 32 + kThreads - 1) / kThreads, n), kThreads, 0, cs>>>(
            slots_ + i, z, y + start * out, out);
        if (!check(cudaGetLastError(), "expand", err)) return false;
    }
    return true;
}

template bool Device::add(int64_t, Target, const float*, float*, int64_t, void*, std::string&) const;
template bool Device::add(int64_t, Target, const uint16_t*, float*, int64_t, void*, std::string&) const;
template bool Device::add(int64_t, Target, const uint16_t*, uint16_t*, int64_t, void*, std::string&) const;

}  // namespace basalt::models::qwen4exp::lora
