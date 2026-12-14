// QSA LoRA import. Validate the entire manifest before allocating or decoding the first matrix.
#include "basalt/models/qwen4exp/lora/peft.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "../../../program/grammar/json_value.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace basalt::models::qwen4exp::lora {
namespace {

using Json = program::grammar::JsonValue;
using Type = Json::Type;
using View = std::string_view;
using Path = std::filesystem::path;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

// The grammar reader preserves every key. Reject duplicates after unescaping (including in metadata),
// invalid Unicode and unescaped controls, which are not errors for the grammar reader.
bool utf8(View text) {
    for (size_t i = 0; i < text.size();) {
        const auto first = (uint8_t) text[i++];
        if (first < 128) continue;
        if (first < 0xc2 || first > 0xf4) return false;
        const int n = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        uint32_t cp = first & (0x3fU >> n);
        for (int j = 0; j < n; ++j) {
            if (i == text.size() || (text[i] & 0xc0) != 0x80) return false;
            cp = (cp << 6) | (text[i++] & 0x3f);
        }
        if ((n == 2 && cp < 0x800) || (n == 3 && cp < 0x10000) || (cp >= 0xd800 && cp <= 0xdfff) ||
            cp > 0x10ffff) return false;
    }
    return true;
}

void check_json(const Json& value) {
    if (value.is(Type::String)) require(utf8(value.s), "invalid UTF-8 in JSON");
    std::set<View> seen;
    for (const auto& [key, child] : value.members) {
        require(utf8(key) && seen.insert(key).second, "invalid or duplicate JSON key");
        check_json(child);
    }
    for (const auto& child : value.items) check_json(child);
}

Json read_json(std::ifstream& file, uint64_t bytes, bool header) {
    require(bytes > 0 && bytes <= 256 * 1024, "invalid JSON size (limit 256 KiB)");
    std::string text((size_t) bytes, '\0');
    require(bool(file.read(text.data(), (std::streamsize) bytes)), "truncated JSON");
    if (header) require(text.front() == '{', "invalid safetensors header");
    bool quoted = false;
    for (size_t i = 0; i < text.size(); ++i) {
        if (quoted && text[i] == '\\') ++i;
        else if (text[i] == '"') quoted = !quoted;
        else if (quoted && (uint8_t) text[i] < 32) throw std::runtime_error("unescaped control in JSON");
    }
    Json obj;
    std::string err;
    if (!program::grammar::JsonReader::parse(text, obj, err)) throw std::runtime_error(err);
    require(obj.is(Type::Object), "expected a JSON object");
    check_json(obj);
    return obj;
}

std::ifstream open_file(const Path& dir, const char* name, uint64_t& size) {
    const auto path = dir / name;
    std::error_code ec;
    require(std::filesystem::is_regular_file(path, ec), std::string("missing file: ") + name);
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff end = file.tellg();
    require(end >= 0 && bool(file.seekg(0)), std::string("cannot read ") + name);
    size = (uint64_t) end;
    return file;
}

const Json& field(const Json& obj, const char* name, Type t) {
    const auto* v = obj.get(name);
    require(v && v->is(t), std::string("missing or invalid ") + name);
    return *v;
}

int64_t number(const Json& j) {
    int64_t n = 0;
    require(j.parse_int64(n) && j.s.front() != '-', "expected a nonnegative integer");
    return n;
}

int qsa_layer(int64_t n) {
    require(n >= 0 && n < 40 && n % 4 == 3, "expected a Qwen4-35B-A3B QSA layer (3, 7, ..., 39)");
    return (int) n;
}

Target target(View name) {
    if (name == "q_proj") return Target::Q;
    if (name == "k_proj") return Target::K;
    if (name == "v_proj") return Target::V;
    if (name == "o_proj") return Target::O;
    throw std::runtime_error("only self_attn q_proj, k_proj, v_proj and o_proj are supported");
}

struct Config {
    int rank;
    float scale;
    std::set<Target> targets;
    std::set<int> layers;
};

Config config(const Path& dir) {
    uint64_t bytes;
    auto file = open_file(dir, "adapter_config.json", bytes);
    const auto obj = read_json(file, bytes, false);
    require(field(obj, "peft_type", Type::String).s == "LORA", "expected peft_type=LORA");
    if (const auto* base = obj.get("base_model_name_or_path"); base && !base->is(Type::Null)) {
        auto id = base->s;
        for (char& c : id) {
            if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
            if (c == '\\') c = '/';
        }
        while (!id.empty() && id.back() == '/') id.pop_back();
        require(base->is(Type::String) && (id == "qwen4-35b-a3b" || id.ends_with("/qwen4-35b-a3b") ||
                id.find("models--qwen--qwen4-35b-a3b/snapshots/") != std::string::npos),
                "base_model_name_or_path is not Qwen4-35B-A3B");
    }
    if (const auto* b = obj.get("bias")) require(b->s == "none", "LoRA bias is unsupported");
    if (const auto* init = obj.get("init_lora_weights"))
        require(init->is(Type::Bool) || init->s == "gaussian", "unsupported init_lora_weights (requires original base)");
    for (const auto& [key, v] : obj.members) {
        if (key.starts_with("use_") || key == "fan_in_fan_out" || key == "lora_bias" || key == "ensure_weight_tying") {
            if (!v.is(Type::Null) && !(v.is(Type::Bool) && !v.b))
                throw std::runtime_error("unsupported LoRA flag: " + Json::quote(key.substr(0, 64)));
        }
    }
    for (const char* key : {"rank_pattern", "alpha_pattern", "modules_to_save", "target_parameters", "layer_replication",
                            "alora_invocation_tokens", "trainable_token_indices", "exclude_modules", "arrow_config",
                            "kasa_config", "monteclora_config", "velora_config", "astra_config", "loftq_config",
                            "corda_config", "megatron_config"}) {
        const auto* v = obj.get(key);
        require(!v || v->is(Type::Null) || (v->is(Type::Object) && v->members.empty()) ||
                (v->is(Type::Array) && v->items.empty()), std::string("unsupported ") + key);
    }
    Config c{};
    const auto rank = number(field(obj, "r", Type::Number));
    require(rank > 0 && rank <= 128, "LoRA rank must be in [1,128]");
    c.rank = (int) rank;
    const auto& text = field(obj, "lora_alpha", Type::Number).s;
    float alpha = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), alpha);
    c.scale = alpha / (float) rank;
    require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() &&
            std::isfinite(c.scale) && c.scale > 0, "invalid lora_alpha");
    for (const auto& module : field(obj, "target_modules", Type::Array).items) {
        View name = module.s;
        if (name.starts_with("self_attn.")) name.remove_prefix(View("self_attn.").size());
        require(c.targets.insert(target(name)).second, "duplicate target_modules entry");
    }
    require(!c.targets.empty(), "empty target_modules");
    if (const auto* pattern = obj.get("layers_pattern"))
        require(pattern->is(Type::Null) || pattern->s == "layers", "unsupported layers_pattern");
    if (const auto* layers = obj.get("layers_to_transform"); layers && !layers->is(Type::Null)) {
        if (layers->is(Type::Number)) c.layers.insert(qsa_layer(number(*layers)));
        else {
            require(layers->is(Type::Array) && !layers->items.empty(), "invalid layers_to_transform");
            for (const auto& l : layers->items)
                require(c.layers.insert(qsa_layer(number(l))).second, "duplicate layers_to_transform entry");
        }
    }
    return c;
}

bool strip(View& s, View token) {
    if (!s.starts_with(token)) return false;
    s.remove_prefix(token.size());
    return true;
}

using Key = std::pair<int, Target>;

Key tensor_key(View name, bool& is_a, View& prefix) {
    auto s = name;
    strip(s, "base_model.model.");
    strip(s, "model.");
    strip(s, "language_model.");
    require(strip(s, "layers."), "unknown tensor prefix (expected text layers)");
    auto root = name.substr(0, name.size() - s.size());
    require(prefix.empty() || prefix == root, "mixed tensor prefixes");
    prefix = root;
    int layer = 0;
    const auto result = std::from_chars(s.data(), s.data() + s.size(), layer);
    require(result.ec == std::errc{} && s.front() != '0', "invalid tensor layer");
    s.remove_prefix((size_t) (result.ptr - s.data()));
    require(strip(s, ".self_attn."), "only QSA self_attn tensors are supported");
    const auto dot = s.find('.');
    require(dot != View::npos, "missing LoRA factor");
    const Target t = target(s.substr(0, dot));
    s.remove_prefix(dot);
    is_a = s == ".lora_A.weight";
    require(is_a || s == ".lora_B.weight", "expected lora_A.weight or lora_B.weight");
    return {qsa_layer(layer), t};
}

struct Matrix {
    int64_t begin, end;
    View dtype;
    std::vector<float>* dst;
};

Matrix matrix(const Json& desc, Projection& p, bool a) {
    require(desc.is(Type::Object) && desc.members.size() == 3, "invalid safetensors descriptor");
    const View dtype = field(desc, "dtype", Type::String).s;
    require(dtype == "F16" || dtype == "BF16" || dtype == "F32", "expected F16, BF16 or F32");
    const auto& shape = field(desc, "shape", Type::Array).items;
    const int rows = a ? p.rank : p.out, cols = a ? p.in : p.rank;
    require(shape.size() == 2 && number(shape[0]) == rows && number(shape[1]) == cols,
            "wrong tensor shape: expected [" + std::to_string(rows) + "," + std::to_string(cols) + "]");
    const auto& offsets = field(desc, "data_offsets", Type::Array).items;
    require(offsets.size() == 2, "invalid data_offsets");
    Matrix m{number(offsets[0]), number(offsets[1]), dtype, a ? &p.a : &p.b};
    require(m.end - m.begin == rows * cols * (dtype == "F32" ? 4 : 2), "tensor byte count does not match shape");
    return m;
}

void read_matrix(std::ifstream& f, const Matrix& m) {
    const auto bytes = (size_t) (m.end - m.begin);
    auto& dst = *m.dst;
    dst.resize(bytes / (m.dtype == "F32" ? 4 : 2));
    if (m.dtype == "F32") {
        require(bool(f.read(reinterpret_cast<char*>(dst.data()), (std::streamsize) bytes)), "truncated F32 data");
    } else {
        std::vector<uint16_t> buf(dst.size());
        require(bool(f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) bytes)), "truncated 16-bit data");
        std::transform(buf.begin(), buf.end(), dst.begin(), m.dtype == "F16" ? fp16_to_fp32 : bf16_to_fp32);
    }
    for (float x : dst) if (!std::isfinite(x)) throw std::runtime_error("nonfinite LoRA weight");
}

Adapter weights(const Path& dir, const Config& c) {
    uint64_t bytes, n = 0;
    auto file = open_file(dir, "adapter_model.safetensors", bytes);
    require(bytes >= sizeof n && bool(file.read(reinterpret_cast<char*>(&n), sizeof n)) && n <= bytes - sizeof n,
            "invalid header size");
    const auto header = read_json(file, n, true);
    std::map<Key, Projection> pairs;
    std::set<Target> present;
    std::vector<Matrix> matrices;
    View prefix;
    for (const auto& [name, desc] : header.members) {
        if (name == "__metadata__") {
            require(desc.is(Type::Object), "invalid safetensors metadata");
            for (const auto& kv : desc.members) require(kv.second.is(Type::String), "non-string metadata");
            continue;
        }
        bool a = false;
        const auto key = tensor_key(name, a, prefix);
        const auto [layer, t] = key;
        require(c.targets.count(t) && (c.layers.empty() || c.layers.count(layer)), "tensor not declared by config");
        auto& p = pairs[key];
        p.layer = layer;
        p.target = t;
        p.rank = c.rank;
        p.scale = c.scale;
        p.in = t == Target::O ? kA3b.value() : kA3b.embd;
        p.out = t == Target::Q ? 2 * kA3b.value() : t == Target::O ? kA3b.embd : 2 * 256;
        try {
            matrices.push_back(matrix(desc, p, a));
        } catch (const std::runtime_error& e) {
            throw std::runtime_error(name + ": " + e.what());
        }
        present.insert(t);
    }
    // A single prefix, canonical decimal layer indices and unique JSON keys leave at most one A and one B per pair.
    require(present == c.targets && matrices.size() == pairs.size() * 2 &&
            (c.layers.empty() || pairs.size() == c.layers.size() * c.targets.size()), "missing LoRA factor or target");
    std::sort(matrices.begin(), matrices.end(), [](const Matrix& x, const Matrix& y) { return x.begin < y.begin; });
    int64_t end = 0;
    for (const auto& m : matrices) {
        require(m.begin == end, "gap or overlap in safetensors data");
        end = m.end;
    }
    require((uint64_t) end == bytes - sizeof n - n, "truncated or trailing safetensors data");
    for (const auto& m : matrices) read_matrix(file, m);
    Adapter adapter;
    for (auto& pair : pairs) adapter.projections.push_back(std::move(pair.second));
    return adapter;
}

}  // namespace

bool load_peft(const std::string& directory, Adapter& out, std::string& err) {
    try {
        require(!directory.empty() && directory.find('\0') == std::string::npos, "invalid adapter directory");
        const Path dir(std::u8string(directory.begin(), directory.end()));
        out = weights(dir, config(dir));
        err.clear();
        return true;
    } catch (const std::exception& e) {
        err = std::string("LoRA: ") + e.what();
        return false;
    }
}

}  // namespace basalt::models::qwen4exp::lora
