// Scalar host probe for lora_reference.py. Exercise the real loader, not a second safetensors parser.
#include "basalt/models/qwen4exp/lora/peft.hpp"

#include <cstdio>
#include <fstream>
#include <vector>

using namespace basalt::models::qwen4exp::lora;

const char* name(Target target) {
    switch (target) {
        case Target::Q: return "q_proj";
        case Target::K: return "k_proj";
        case Target::V: return "v_proj";
        case Target::O: return "o_proj";
        case Target::GdnOut: return "linear_attn.out_proj";
        case Target::SharedDown: return "mlp.shared_expert.down_proj";
    }
    return "unknown";
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    Adapter adapter;
    std::string err;
    if (!load_peft(argv[1], adapter, err)) {
        std::printf("load_peft: %s\n", err.c_str());
        return 1;
    }
    std::ofstream out(argv[2], std::ios::binary);
    for (const auto& p : adapter.projections) {
        std::printf("%d %s %d\n", p.layer, name(p.target), p.rank);
        std::vector<double> y(p.out, 0.125);
        for (int r = 0; r < p.rank; ++r) {
            double t = 0;
            for (int j = 0; j < p.in; ++j) t += p.a[r * p.in + j] * double((j % 13) - 6) / 7.0;
            for (int k = 0; k < p.out; ++k) y[k] += p.scale * t * p.b[k * p.rank + r];
        }
        out.write(reinterpret_cast<const char*>(y.data()), y.size() * sizeof(double));
    }
    out.close();
    return out ? 0 : 2;
}
