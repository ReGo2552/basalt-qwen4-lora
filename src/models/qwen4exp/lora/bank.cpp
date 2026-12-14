#include "bank.hpp"

#include <cuda_runtime.h>
#include <exception>
#include <utility>

namespace basalt::models::qwen4exp::lora {

bool Bank::init(core::ModelGeometry& g, std::string& err) {
    return device_.init(g, err, kDeviceBytes);
}

bool Bank::load(std::uint64_t generation, const std::string& dir, std::string& err) {
    if (generation == 0 || entries_.contains(generation)) {
        err = "LoRA generation is reserved or already loaded";
        return false;
    }
    if (entries_.size() == kAdapters) {
        err = "LoRA registry is full (maximum 8 generations)";
        return false;
    }
    try {
        Adapter adapter;
        if (!load_peft(dir, adapter, err)) return false;
        const std::size_t bytes = Device::bytes(adapter);
        if (bytes == 0 || bytes > kDeviceBytes || bytes > kHostBytes - host_bytes_) {
            err = "LoRA exceeds the configured adapter memory budget";
            return false;
        }
        entries_.emplace(generation, Entry{std::move(adapter), bytes});
        host_bytes_ += bytes;
        return true;
    } catch (const std::exception& e) {
        err = std::string("cannot load LoRA: ") + e.what();
        return false;
    }
}

bool Bank::unload(std::uint64_t generation, std::string& err) {
    const auto it = entries_.find(generation);
    if (it == entries_.end()) {
        err = "LoRA generation is not loaded";
        return false;
    }
    if (!selected_ || *selected_ == generation) {
        err = "cannot unload a bound LoRA generation";
        return false;
    }
    host_bytes_ -= it->second.bytes;
    entries_.erase(it);
    return true;
}

bool Bank::select(std::uint64_t generation, std::string& err) {
    const Adapter* adapter = nullptr;
    if (generation != 0) {
        const auto it = entries_.find(generation);
        if (it == entries_.end()) {
            err = "LoRA generation is not loaded";
            return false;
        }
        adapter = &it->second.adapter;
    }
    if (selected_ && *selected_ == generation) return true;
    const auto status = cudaDeviceSynchronize();
    if (status != cudaSuccess) {
        err = std::string("cannot settle CUDA before switching LoRA: ") + cudaGetErrorString(status);
        selected_.reset();
        return false;
    }
    selected_.reset();
    if (!device_.bind(adapter, err)) return false;
    selected_ = generation;
    return true;
}

}  // namespace basalt::models::qwen4exp::lora
