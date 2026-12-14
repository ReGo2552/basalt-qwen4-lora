#pragma once

#include "basalt/kernels/cpu/expert_delta.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::qwen4exp::lora {

/// One layer's A[expert,rank,ff], B[expert,embd,rank]. The host and the graph have
/// separate tables: a mapped allocation need not have identical host and device addresses.
struct RoutedSlot {
    const float* a;
    const float* b;
    float scale;
    int rank;
};

struct RoutedTable {
    static constexpr int layers = 40, experts = 256;
    RoutedSlot slots[layers]{};

    kernels::cpu::ExpertDelta expert(int64_t layer, int64_t id) const {
        if (layer < 0 || layer >= layers || id < 0 || id >= experts) return {};
        const auto& s = slots[layer];
        if (!s.rank) return {};
        const auto offset = (std::size_t) id * s.rank;
        return {s.a + offset * kA3b.ff, s.b + offset * kA3b.embd, s.scale, s.rank};
    }
};

}  // namespace basalt::models::qwen4exp::lora
