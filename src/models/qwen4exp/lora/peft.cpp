// Qwen4-35B-A3B LoRA import. Validate the entire manifest before allocating or decoding the first matrix.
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

using Key = std::pair<int, Target>;

struct Module {
    Target target;
    View name;
    int in, out;
};

constexpr Module modules[] = {
    {Target::Q, "self_attn.q_proj", kA3b.embd, 2 * kA3b.value()},
    {Target::K, "self_attn.k_proj", kA3b.embd, 2 * 256},
    {Target::V, "self_attn.v_proj", kA3b.embd, 2 * 256},
    {Target::O, "self_attn.o_proj", kA3b.value(), kA3b.embd},
    {Target::GdnOut, "linear_attn.out_proj", kA3b.value(), kA3b.embd},
    {Target::SharedDown, "mlp.shared_expert.down_proj", kA3b.ff, kA3b.embd},
};

bool strip(View& s, View token) {
    if (!s.starts_with(token)) return false;
    s.remove_prefix(token.size());
    return true;
}

bool text_layers(View& s) {
    auto part = s;
    strip(part, "base_model.model.");
    strip(part, "model.");
    strip(part, "language_model.");
    if (!strip(part, "layers.")) return false;
    s = part;
    return true;
}

int layer_index(int64_t n) {
    require(n >= 0 && n < 40, "expected a Qwen4-35B-A3B text layer in [0,39]");
    return (int) n;
}

int take_layer(View& s) {
    int layer = 0;
    const auto result = std::from_chars(s.data(), s.data() + s.size(), layer);
    require(result.ec == std::errc{} && s.front() != '-' &&
            (s.front() != '0' || result.ptr == s.data() + 1), "invalid layer number");
    s.remove_prefix((size_t) (result.ptr - s.data()));
    require(strip(s, "."), "missing layer module");
    return layer_index(layer);
}

bool applies(int layer, Target t) {
    if (t == Target::SharedDown) return true;
    return (layer % 4 == 3) == (t != Target::GdnOut);
}

// PEFT accepts a module name suffix in the config, but the tensor path is always fully qualified.
const Module& module(View name, bool suffix) {
    for (const auto& m : modules) {
        if (m.name == name) return m;
        if (suffix && !name.empty() && m.name.size() > name.size() &&
            m.name.ends_with(name) && m.name[m.name.size() - name.size() - 1] == '.') return m;
    }
    throw std::runtime_error("unsupported LoRA module: " + Json::quote(std::string(name.substr(0, 100))));
}

struct Config {
    int rank;
    float scale;
    std::set<Target> targets;     // suffixes without an explicit layer
    std::set<Key> exact;          // layer-qualified declarations
    std::set<int> layers;
};

void add_target(Config& c, const Json& entry) {
    require(entry.is(Type::String), "expected a string in target_modules");
    View name = entry.s;
    if (text_layers(name)) {
        const int layer = take_layer(name);
        const auto t = module(name, false).target;
        require(applies(layer, t) && (c.layers.empty() || c.layers.contains(layer)),
                "module incompatible with declared layer: " + Json::quote(entry.s.substr(0, 100)));
        require(c.exact.emplace(layer, t).second, "duplicate qualified LoRA target");
    } else {
        require(c.targets.insert(module(name, true).target).second, "duplicate target_modules entry");
    }
}

Config config(const Path& dir) {
    uint64_t bytes;
    auto file = open_file(dir, "adapter_config.json", bytes);
    const auto obj = read_json(file, bytes, false);
    require(field(obj, "peft_type", Type::String).s == "LORA", "expected peft_type=LORA");
    {
        auto id = field(obj, "base_model_name_or_path", Type::String).s;
        for (char& c : id) {
            if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
            if (c == '\\') c = '/';
        }
        while (!id.empty() && id.back() == '/') id.pop_back();
        constexpr View cache = "models--qwen--qwen4-35b-a3b/snapshots/";
        const auto pos = id.rfind(cache);
        const bool snapshot = pos != std::string::npos && (!pos || id[pos - 1] == '/') &&
                id.size() == pos + cache.size() + 40 &&
                id.find_first_not_of("0123456789abcdef", pos + cache.size()) == std::string::npos;
        require(id.find('\0') == std::string::npos &&
                (id == "qwen4-35b-a3b" || id.ends_with("/qwen4-35b-a3b") || snapshot),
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
    if (const auto* pattern = obj.get("layers_pattern"))
        require(pattern->is(Type::Null) || pattern->s == "layers", "unsupported layers_pattern");
    if (const auto* layers = obj.get("layers_to_transform"); layers && !layers->is(Type::Null)) {
        if (layers->is(Type::Number)) c.layers.insert(layer_index(number(*layers)));
        else {
            require(layers->is(Type::Array) && !layers->items.empty(), "invalid layers_to_transform");
            for (const auto& l : layers->items)
                require(c.layers.insert(layer_index(number(l))).second, "duplicate layers_to_transform entry");
        }
    }
    for (const auto& entry : field(obj, "target_modules", Type::Array).items) add_target(c, entry);
    require(!c.targets.empty() || !c.exact.empty(), "empty target_modules");
    for (const auto& key : c.exact)
        require(!c.targets.contains(key.second), "overlapping qualified and generic LoRA targets");
    // A layer list restricts generic targets to compatible layers, not a Cartesian product:
    // GDN and QSA are mutually exclusive, while every layer has a shared expert.
    for (int l : c.layers) {
        for (auto t : c.targets) if (applies(l, t)) c.exact.emplace(l, t);
    }
    return c;
}

const Module& tensor_module(View name, int& layer, bool& is_a, View& prefix) {
    auto s = name;
    require(text_layers(s), "unknown tensor prefix (expected text layers)");
    auto root = name.substr(0, name.size() - s.size());
    require(prefix.empty() || prefix == root, "mixed tensor prefixes");
    prefix = root;
    layer = take_layer(s);
    constexpr View a = ".lora_A.weight", b = ".lora_B.weight";
    is_a = s.ends_with(a);
    require(is_a || s.ends_with(b), "expected lora_A.weight or lora_B.weight");
    s.remove_suffix(a.size());
    const auto& m = module(s, false);
    require(applies(layer, m.target), "projection does not belong to this text layer");
    return m;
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
        std::vector<uint16_t> buf(std::min<size_t>(dst.size(), 32768));
        for (size_t i = 0; i < dst.size(); i += buf.size()) {
            const size_t count = std::min(buf.size(), dst.size() - i);
            require(bool(f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) count * 2)), "truncated 16-bit data");
            std::transform(buf.begin(), buf.begin() + count, dst.begin() + i,
                           m.dtype == "F16" ? fp16_to_fp32 : bf16_to_fp32);
        }
    }
    for (float x : dst) if (!std::isfinite(x)) throw std::runtime_error("nonfinite LoRA weight");
}

Adapter weights(const Path& dir, const Config& c, size_t max_bytes) {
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
        try {
            int layer;
            bool a;
            const auto& mod = tensor_module(name, layer, a, prefix);
            const auto t = mod.target;
            const Key key{layer, t};
            require(c.exact.contains(key) || (c.layers.empty() && c.targets.contains(t)),
                    "tensor not declared by config");
            auto& p = pairs[key];
            p.layer = layer;
            p.target = t;
            p.rank = c.rank;
            p.scale = c.scale;
            p.in = mod.in;
            p.out = mod.out;
            matrices.push_back(matrix(desc, p, a));
            present.insert(t);
        } catch (const std::runtime_error& e) {
            throw std::runtime_error(Json::quote(name.substr(0, 160)) + ": " + e.what());
        }
    }
    // A single prefix, canonical decimal layer indices and unique JSON keys leave at most one A and one B per pair.
    require(matrices.size() == pairs.size() * 2, "missing LoRA factor");
    for (Target t : c.targets) require(present.contains(t), "missing declared LoRA target");
    for (const auto& key : c.exact)
        require(pairs.contains(key), "missing declared projection on layer " + std::to_string(key.first));
    std::sort(matrices.begin(), matrices.end(), [](const Matrix& x, const Matrix& y) { return x.begin < y.begin; });
    int64_t end = 0;
    uint64_t fp32_bytes = 0;
    for (const auto& m : matrices) {
        require(m.begin == end, "gap or overlap in safetensors data");
        end = m.end;
        fp32_bytes += (uint64_t) (m.end - m.begin) * (m.dtype == "F32" ? 1 : 2);
    }
    require(fp32_bytes <= max_bytes, "adapter needs " + std::to_string(fp32_bytes) +
            " bytes of FP32 factors; available budget " + std::to_string(max_bytes));
    require((uint64_t) end == bytes - sizeof n - n, "truncated or trailing safetensors data");
    for (const auto& m : matrices) read_matrix(file, m);
    Adapter adapter;
    for (auto& pair : pairs) adapter.projections.push_back(std::move(pair.second));
    return adapter;
}

}  // namespace

bool load_peft(const std::string& directory, Adapter& out, std::string& err) {
    return load_peft(directory, out, err, 512u << 20);
}

bool load_peft(const std::string& directory, Adapter& out, std::string& err, std::size_t max_bytes) {
    try {
        require(!directory.empty() && directory.find('\0') == std::string::npos, "invalid adapter directory");
        const Path dir(std::u8string(directory.begin(), directory.end()));
        out = weights(dir, config(dir), max_bytes);
        err.clear();
        return true;
    } catch (const std::exception& e) {
        err = std::string("LoRA: ") + e.what();
        return false;
    }
}

}  // namespace basalt::models::qwen4exp::lora
