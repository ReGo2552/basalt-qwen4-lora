#pragma once

#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/lora/peft.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>

namespace basalt::models::qwen4exp::lora {

// Owned by one startup and called by its single-slot serving thread after the previous request has drained.
class Bank {
public:
    bool init(core::ModelGeometry& g, std::string& err);
    bool load(std::uint64_t generation, const std::string& dir, std::string& err);
    bool unload(std::uint64_t generation, std::string& err);
    bool select(std::uint64_t generation, std::string& err);

private:
    static constexpr std::size_t kDeviceBytes = 128u << 20;
    static constexpr std::size_t kHostBytes = 512u << 20;
    static constexpr std::size_t kAdapters = 8;
    Device device_;
    struct Entry {
        Adapter adapter;
        std::size_t bytes;
    };
    std::map<std::uint64_t, Entry> entries_;
    std::size_t host_bytes_ = 0;
    std::optional<std::uint64_t> selected_{0};
};

}  // namespace basalt::models::qwen4exp::lora
