// Qwen4 LoRA: one active adapter per engine. Device memory is separate from the packed base weights.
#pragma once

#include "basalt/models/qwen4exp/lora/peft.hpp"
#include <cstddef>
#include <cstdint>

namespace basalt::core { struct ModelGeometry; }

namespace basalt::models::qwen4exp::lora {

struct Slot;

class Device {
public:
    Device() = default;
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    static size_t bytes(const Adapter& adapter);
    static size_t max_bytes();
    static size_t overhead();

    // On the model's CUDA device, before copying g or capturing any graphs. A zero reserve takes max_bytes().
    bool init(core::ModelGeometry& g, std::string& err, size_t reserve_bytes = 0);
    // Only at a serialized request boundary. Flush all prefix/session state when switching. nullptr selects the base.
    // If upload fails the caller must not run a graph until a successful rebind.
    bool bind(const Adapter* adapter, std::string& err);

    // Eager execution can skip producing the projection input for a missing slot. Graphs must always keep it.
    bool may_add(int64_t layer, Target target, void* stream) const;

    // y += scale * B * (A * x), contiguous rows. X is FP32 or FP16 bits; Y is FP32 or BF16 bits.
    // The Q, K and V streams may overlap; repeated calls for the same target must be ordered.
    template <class X, class Y>
    bool add(int64_t layer, Target target, const X* x, Y* y, int64_t rows, void* stream, std::string& err) const;

private:
    Slot* slots_ = nullptr;
    size_t capacity_ = 0;
    int device_ = -1;
    bool ready_ = false;
    int ranks_[110] = {};   // ten QSA layers x four, thirty GDN outputs, forty shared experts
};

}  // namespace basalt::models::qwen4exp::lora
