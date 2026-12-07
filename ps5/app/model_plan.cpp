// SPDX-License-Identifier: GPL-3.0-or-later
#include "model_plan.hpp"

#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

namespace ps5lm {

namespace {

constexpr double kGiB = 1073741824.0;

// GGUF metadata value types.
enum : uint32_t { U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 };

// A GGUF header from a file, or from memory (the start of a remote file);
// the PS5's libc has no fmemopen.
struct Reader {
    FILE *       f   = nullptr;
    const char * mem = nullptr;
    size_t       size = 0, pos = 0;
    bool         bad = false;

    size_t read(void * out, size_t n) {
        if (f) {
            return std::fread(out, 1, n, f);
        }
        const size_t k = pos + n <= size ? n : 0;
        std::memcpy(out, mem + pos, k);
        pos += k;
        return k;
    }
    template <typename T> T get() {
        T v{};
        if (read(&v, sizeof(v)) != sizeof(v)) {
            bad = true;
        }
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (bad || n > (1u << 24)) {
            bad = true;
            return {};
        }
        std::string s(n, '\0');
        if (n && read(s.data(), n) != n) {
            bad = true;
        }
        return s;
    }
    void skip(uint64_t n) {
        if (f && n <= 4096) {
            // Keep small metadata skips sequential so stdio can reuse its read
            // buffer. In particular, GGUF tokenizer string arrays contain
            // hundreds of thousands of short strings.
            char scratch[4096];
            if (read(scratch, (size_t) n) != n) {
                bad = true;
            }
        } else if (f ? std::fseek(f, (long) n, SEEK_CUR) != 0 : pos + n > size) {
            bad = true;
        }
        pos += f ? 0 : n;
    }
};

uint64_t scalar_size(uint32_t t) {
    switch (t) {
        case U8: case I8: case BOOL: return 1;
        case U16: case I16: return 2;
        case U32: case I32: case F32: return 4;
        case U64: case I64: case F64: return 8;
        default: return 0;
    }
}

// A scalar as an integer; 0 for strings and arrays.
uint64_t read_int(Reader & r, uint32_t t) {
    switch (t) {
        case U8: return r.get<uint8_t>();
        case I8: return (uint64_t) r.get<int8_t>();
        case U16: return r.get<uint16_t>();
        case I16: return (uint64_t) r.get<int16_t>();
        case U32: return r.get<uint32_t>();
        case I32: return (uint64_t) r.get<int32_t>();
        case U64: return r.get<uint64_t>();
        case I64: return (uint64_t) r.get<int64_t>();
        case BOOL: return r.get<uint8_t>();
        case F32: return (uint64_t) r.get<float>();
        case F64: return (uint64_t) r.get<double>();
        default: return 0;
    }
}

std::string lower(std::string s) {
    for (auto & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

ModelInfo parse_model_info(Reader r, const std::string & path, uint64_t file_bytes);

}  // namespace

// The vision projector for a model: an "mmproj" .gguf in the same folder.
// With several, the one whose name shares the longest start with the
// model's, once "mmproj" and separators are set aside
// ("mmproj-gemma-4-E4B-f16.gguf" for "gemma-4-E4B_q4_0-it.gguf").
// A name can match a whole family ("qwen3" pairs any Qwen with the 3.5 9B's
// projector, #106), so with the model's width known, a projector whose header
// gives another output width is passed over and the next-best name is tried.
// A projector without that key is paired by its name alone.
std::string find_mmproj(const std::string & model_path, uint32_t n_embd) {
    const size_t slash = model_path.find_last_of('/');
    const std::string dir = model_path.substr(0, slash);
    const auto key = [](std::string n) {
        n = lower(n);
        if (const size_t at = n.find("mmproj"); at != std::string::npos) {
            n.erase(at, 6);
        }
        n.erase(std::remove_if(n.begin(), n.end(), [](char c) { return c == '-' || c == '_' || c == '.'; }), n.end());
        return n;
    };
    const std::string want = key(model_path.substr(slash + 1));
    std::vector<std::pair<size_t, std::string>> found;  // name in common, file name
    DIR * d = opendir(dir.c_str());
    if (!d) {
        return {};
    }
    while (dirent * e = readdir(d)) {
        const std::string n = e->d_name;
        if (lower(n).find("mmproj") == std::string::npos || n.size() < 6 || lower(n.substr(n.size() - 5)) != ".gguf") {
            continue;
        }
        const std::string k = key(n);
        size_t common = 0;
        while (common < k.size() && common < want.size() && k[common] == want[common]) {
            ++common;
        }
        // At least the family's name in common ("gemma4e4b"), so a lone
        // projector of another model is not paired.
        if (common >= 5) {
            found.emplace_back(common, n);
        }
    }
    closedir(d);
    std::sort(found.begin(), found.end(), [](const auto & a, const auto & b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    for (const auto & [common, n] : found) {
        const std::string path = dir + "/" + n;
        if (n_embd) {
            Reader r;
            r.f = std::fopen(path.c_str(), "rb");
            const uint32_t width = parse_model_info(r, path, 0).projection_dim;
            if (width && width != n_embd) {
                continue;
            }
        }
        return path;
    }
    return {};
}

namespace {

// Reads a GGUF header from `f` (and closes it). `file_bytes` is the whole
// file's size when `f` holds only its start; 0 to measure `f`.
ModelInfo parse_model_info(Reader r, const std::string & path, uint64_t file_bytes) {
    FILE * f = r.f;
    ModelInfo m;
    m.path      = path;
    m.file_name = path.substr(path.find_last_of('/') + 1);
    m.name      = m.file_name;

    if (!f && !r.mem) {
        m.error = "cannot open";
        return m;
    }
    if (r.get<uint32_t>() != 0x46554747u) {  // "GGUF"
        if (f) {
            std::fclose(f);
        }
        m.error = "not a GGUF file";
        return m;
    }
    r.get<uint32_t>();  // version
    r.get<uint64_t>();  // tensor count
    const uint64_t n_kv = r.get<uint64_t>();

    std::map<std::string, uint64_t> ints;  // every scalar, and the largest element of numeric arrays
    std::map<std::string, uint64_t> sums;  // numeric arrays: the sum of their elements
    std::map<std::string, std::vector<uint64_t>> arrs;  // numeric arrays, element by element
    std::map<std::string, std::string> strs;
    for (uint64_t i = 0; i < n_kv && !r.bad; i++) {
        const std::string key = r.str();
        const uint32_t    t   = r.get<uint32_t>();
        if (t == STRING) {
            strs[key] = r.str();
        } else if (t == ARRAY) {
            const uint32_t et = r.get<uint32_t>();
            const uint64_t n  = r.get<uint64_t>();
            if (et == STRING) {
                for (uint64_t j = 0; j < n && !r.bad; j++) {
                    r.skip(r.get<uint64_t>());
                }
            } else if (n <= 4096) {  // per-layer values, such as head_count_kv
                uint64_t mx = 0, sum = 0;
                std::vector<uint64_t> & vals = arrs[key];
                for (uint64_t j = 0; j < n; j++) {
                    const uint64_t v = read_int(r, et);
                    mx = std::max(mx, v);
                    sum += v;
                    vals.push_back(v);
                }
                ints[key] = mx;
                sums[key] = sum;
            } else {
                r.skip(n * scalar_size(et));  // vocabularies and the like
            }
        } else {
            ints[key] = read_int(r, t);
        }
    }
    if (f) {
        std::fseek(f, 0, SEEK_END);
    }
    m.file_bytes = file_bytes ? file_bytes : f ? (uint64_t) std::ftell(f) : r.size;
    if (f) {
        std::fclose(f);
    }
    if (r.bad) {
        m.error = "metadata could not be read";
        return m;
    }

    m.arch = strs["general.architecture"];
    m.projector_type = strs["clip.projector_type"];
    // A projector's output width, only from files convert_hf_to_gguf.py marks as
    // "mmproj": older LLaVA-style ones (convert_image_encoder_to_gguf.py) store
    // the CLIP's own projection_dim there (768), not the text model's width.
    for (const char * k : { "clip.vision.projection_dim", "clip.audio.projection_dim" }) {
        if (strs["general.type"] == "mmproj" && ints.count(k) && !m.projection_dim) {
            m.projection_dim = (uint32_t) ints[k];
        }
    }
    if (!strs["general.name"].empty()) {
        m.name = strs["general.name"];
    }
    // PrismML's own packings of Bonsai models (their fork's types 142 and 143,
    // file types 141 and 143), which this llama.cpp refuses at load.
    if (ints.count("prism.hadamard.version") && ints.count("general.file_type")) {
        const uint64_t ftype = ints["general.file_type"];
        if (ftype == 141 || ftype == 143) {
            m.error = ftype == 141 ? "PrismML's PQ2_0: convert it to Q2_0 on a PC with scripts/bonsai-pq2-to-q2.py"
                                   : "PrismML's PTQ1_0, which llama.cpp cannot load; get its Q2_0 file";
            return m;
        }
    }
    const std::string a = m.arch + ".";
    m.decision = strs[a + "decision.type"];
    auto num = [&](const std::string & k, uint64_t def = 0) {
        auto it = ints.find(a + k);
        return it == ints.end() ? def : it->second;
    };
    // block_count includes the MTP blocks some files carry (Qwen 3.8's
    // UD-Q2_K_XL has 65); they are not part of the main stack.
    m.n_layer         = (uint32_t) (num("block_count") - num("nextn_predict_layers"));
    m.n_ff            = (uint32_t) num("feed_forward_length");
    const uint64_t n_head = num("attention.head_count");
    m.n_head_kv       = (uint32_t) num("attention.head_count_kv", n_head);
    const uint64_t n_embd = num("embedding_length");
    m.n_embd          = (uint32_t) n_embd;
    const uint64_t head_dim = n_head ? n_embd / n_head : 0;
    m.key_length      = (uint32_t) num("attention.key_length", head_dim);
    m.value_length    = (uint32_t) num("attention.value_length", head_dim);
    m.full_attn_every = (uint32_t) std::max<uint64_t>(1, num("full_attention_interval", 1));
    m.n_ctx_train     = (uint32_t) num("context_length");
    // Which layers keep a KV cache and which a recurrent state, by llama.cpp's
    // rule for the architecture. A per-layer head_count_kv (Nemotron-H, Granite
    // 4 hybrid, LFM2, Jamba) gives a cache only to its non-zero layers; the
    // others are recurrent, except on Nemotron-H, whose layers with a
    // feed-forward keep neither. Nemotron Nano 9B v2 has 56 layers: 4
    // attention, 25 feed-forward, 27 Mamba.
    std::vector<uint8_t> is_kv(m.n_layer, 1), is_rec(m.n_layer, 0);
    const auto hkv = arrs.find(a + "attention.head_count_kv");
    const auto ffs = arrs.find(a + "feed_forward_length");
    const bool nemotron_h = m.arch == "nemotron_h" || m.arch == "nemotron_h_moe";
    for (uint32_t il = 0; il < m.n_layer; il++) {
        if (hkv != arrs.end()) {
            const bool attn = il >= hkv->second.size() || hkv->second[il] != 0;
            const bool ff   = ffs == arrs.end() || il >= ffs->second.size() || ffs->second[il] != 0;
            is_kv[il]  = attn;
            is_rec[il] = !attn && !(nemotron_h && ff);
        } else if (m.arch == "mamba" || m.arch == "mamba2") {
            is_kv[il]  = 0;
            is_rec[il] = 1;
        } else if (m.arch == "falcon-h1") {  // attention and Mamba side by side in every layer
            is_rec[il] = 1;
        } else if (m.full_attn_every > 1) {  // Qwen 3.5/3.8: every n-th layer is attention
            is_kv[il]  = (il + 1) % m.full_attn_every == 0;
            is_rec[il] = !is_kv[il];
        }
    }
    if (hkv != arrs.end()) {
        m.n_attn_layers = (uint32_t) std::count(is_kv.begin(), is_kv.end(), 1);
    }
    uint64_t n_rec = std::count(is_rec.begin(), is_rec.end(), 1);

    // Sliding-window attention with its layers listed (true: a window layer),
    // as llama.cpp reads it. A pattern only in llama.cpp's code (Gemma) or a
    // single number is counted as full attention, which over-reserves.
    const auto pattern = sums.find(a + "attention.sliding_window_pattern");
    if (pattern != sums.end() && num("attention.sliding_window")) {
        m.n_swa_layers = (uint32_t) std::min<uint64_t>(pattern->second, m.n_kv_layers());
        m.swa_window   = (uint32_t) num("attention.sliding_window");
    }
    m.n_expert        = (uint32_t) num("expert_count");

    // A learned relative position bias (Inkling 2) is built per head for every
    // cached token and ubatch token. ggml-vulkan's compute buffer grew by about
    // 208 bytes for each (Inkling 2 Mini, -ub 64, q8_0 cache, all on the GPU):
    // 226 MiB at 16k, 832 MiB at 64k, 1673 MiB at 128k.
    if (num("attention.relative_extent")) {
        m.bias_bytes = 208.0;
    }

    // Looped models (Inkling 2): the layers [loop.start, loop.end) run loop.count
    // times a token, and llama.cpp gives every pass its own cache slot. Inkling 2
    // Mini has 24 layers and 48 slots: 8 hold the whole context, 40 the window.
    const uint64_t loop_count = num("loop.count"), loop_start = num("loop.start"), loop_end = num("loop.end");
    if (loop_count > 1 && loop_start < loop_end && loop_end <= m.n_layer) {
        const auto swa = arrs.find(a + "attention.sliding_window_pattern");
        uint32_t n_slot = 0, n_kv = 0, n_swa = 0;
        n_rec = 0;
        for (uint32_t il = 0; il < m.n_layer; il++) {
            const uint32_t passes = il >= loop_start && il < loop_end ? (uint32_t) loop_count : 1;
            n_slot += passes;
            n_kv   += is_kv[il] ? passes : 0;
            n_rec  += is_rec[il] ? passes : 0;
            if (m.swa_window && swa != arrs.end() && il < swa->second.size() && swa->second[il]) {
                n_swa += passes;
            }
        }
        m.n_layer       = n_slot;
        m.n_attn_layers = m.n_attn_layers || m.full_attn_every > 1 ? n_kv : 0;
        m.n_swa_layers  = m.swa_window ? std::min(n_swa, m.n_kv_layers()) : 0;
    }

    // Recurrent layers (Gated DeltaNet, Mamba): a fixed f32 state each,
    // the recurrent matrix plus the convolution window.
    const uint64_t inner = num("ssm.inner_size"), state = num("ssm.state_size");
    if (inner && state) {
        const uint64_t groups = num("ssm.group_count", 1), conv = num("ssm.conv_kernel", 4);
        m.state_bytes = n_rec * (inner * state + (conv - 1) * (inner + 2 * groups * state)) * 4;
    }
    m.ok = m.n_layer > 0;
    if (!m.ok) {
        m.error = "no layer count for architecture '" + m.arch + "'";
    }
    return m;
}

}  // namespace

ModelInfo read_model_info(const std::string & path) {
    Reader r;
    r.f = std::fopen(path.c_str(), "rb");
    if (r.f) {
        // A larger stdio buffer reduces refill overhead while walking GGUF
        // metadata. Small skips stay sequential in Reader::skip() above.
        std::setvbuf(r.f, nullptr, _IOFBF, 1 << 20);
    }
    ModelInfo m = parse_model_info(r, path, 0);
    m.mmproj = find_mmproj(path, m.n_embd);
    if (!m.mmproj.empty()) {
        struct stat st = {};
        m.mmproj_bytes = stat(m.mmproj.c_str(), &st) == 0 ? (uint64_t) st.st_size : 0;
        Reader pr;
        pr.f = std::fopen(m.mmproj.c_str(), "rb");
        if (pr.f) {
            std::setvbuf(pr.f, nullptr, _IOFBF, 1 << 20);
        }
        m.projector_type = parse_model_info(pr, m.mmproj, 0).projector_type;
    }
    return m;
}

ModelInfo read_model_header(const std::string & name, const std::string & head, uint64_t file_bytes) {
    Reader r;
    r.mem  = head.data();
    r.size = head.size();
    return parse_model_info(r, name, file_bytes);
}

namespace {

double kv_bytes_per_layer_token(const ModelInfo & m, const std::string & type) {
    const double per_elem = type == "f16" ? 2.0 : type == "q8_0" ? 34.0 / 32 : 18.0 / 32;  // q4_0
    return (double) m.n_head_kv * (m.key_length + m.value_length) * per_elem;
}

}  // namespace

double kv_bytes_per_token(const ModelInfo & m, const std::string & type) {
    return (m.n_kv_layers() - m.n_swa_layers) * kv_bytes_per_layer_token(m, type);
}

// Sampling as each model's authors recommend it. Settings the planner works
// out (context, cache type) are not here.
const std::vector<Preset> & presets() {
    static const std::vector<Preset> table = {
        // PrismML's model card (thinking mode); min_p 0.05 is not in the file.
        { "bonsai", "Bonsai 2", "Qwen 3.8 27B in ternary weights; Q2_0 is 7.1 GiB and keeps 64k with room to spare",
          { "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.05" }, 65536 },
        // Thinking Machines' model card; the GGUF carries the same in general.sampling.*.
        { "inkling", "Inkling 2", "26B MoE, 3.4B active, looped; UD-Q2_K_XL leaves room for a long context",
          { "--temp", "1.0", "--top-p", "1.0", "--top-k", "0", "--min-p", "0" } },
        { "qwen3.8", "Qwen 3.8", "27B hybrid Gated DeltaNet; UD-Q2_K_XL holds 64k context on the GPU",
          { "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0" } },
        { "qwen3.6", "Qwen 3.6", "MoE 35B-A3B or dense 27B; the MoE decodes fastest",
          { "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0" } },
        { "qwen3.5", "Qwen 3.5", "hybrid like 3.8; 9B at Q4_K_M leaves room for long context",
          { "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0" } },
        { "ornith", "Ornith 1.5", "Qwen 3.5 based 9B",
          { "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0" } },
        { "gemma", "Gemma 4", "12B at Q3_K_M / IQ4_XS, E4B at Q4_0",
          { "--temp", "1.0", "--top-p", "0.95", "--top-k", "64" } },
        { "gpt-oss", "gpt-oss", "20B MoE, 3.6B active; MXFP4 is its only size, so context stays short",
          { "--temp", "1.0", "--top-p", "1.0" }, 16384 },
        { "granite", "Granite 4.2", "3B and 8B, fast and plain",
          { "--temp", "0.0" } },
        { "nemotron", "Nemotron 3 Nano", "hybrid Mamba, 1M context trained",
          { "--temp", "0.6", "--top-p", "0.95" } },
        { "mistral", "Mistral", "7B v0.3 and the Small line",
          { "--temp", "0.15" } },
        { "llama", "Llama 3", "8B fits at any 4-bit quant",
          { "--temp", "0.6", "--top-p", "0.9" } },
    };
    return table;
}

const Preset * find_preset(const ModelInfo & m) {
    if (!m.decision.empty()) {
        return nullptr;  // no sampling: a decision model reads its answers off one forward pass
    }
    const std::string hay = lower(m.file_name + " " + m.name + " " + m.arch);
    for (const auto & p : presets()) {
        if (hay.find(p.match) != std::string::npos) {
            return &p;
        }
    }
    return nullptr;
}

Plan plan_model(const ModelInfo & m, double budget_gib, uint32_t ctx_cap, const char * kv_force, uint32_t ubatch,
                const char * disk_cache_mode, uint32_t disk_cache_mib, const char * disk_cache_dir) {
    if (kv_force && (*kv_force == '\0' || std::strcmp(kv_force, "auto") == 0)) {
        kv_force = nullptr;
    }
    std::string dmode = disk_cache_mode ? lower(disk_cache_mode) : "off";
    if (dmode != "auto" && dmode != "on" && dmode != "off") {
        dmode = "off";
    }
    Plan p;
    const Preset * preset = find_preset(m);
    if (preset && preset->max_ctx) {
        ctx_cap = std::min(ctx_cap, preset->max_ctx);
    }
    // Decision prompts are short; 4k keeps the cache small for the wide batch below.
    if (!m.decision.empty()) {
        ctx_cap = std::min<uint32_t>(ctx_cap, 4096);
    }
    if (m.n_ctx_train) {
        ctx_cap = std::min(ctx_cap, m.n_ctx_train);
    }
    p.weights_gib = (m.file_bytes + m.mmproj_bytes) / kGiB;
    p.state_gib   = m.state_bytes / kGiB;
    // Compute buffers and the CPU side (the title heap shares the pool), plus
    // one prompt checkpoint of the recurrent state. Calibrated on the console:
    // Qwen3.8-27B UD-Q2_K_XL at 64k with a q4_0 cache ran with 11.38 GiB free.
    // ponytail: 0.25 GiB for the image encoder's buffers is a guess; measure on the console.
    // Decision models (laya, clef, vllm-d3, lfm2-d1-omni) and non-causal image
    // encoders (mtmd caps an image to the ubatch) need a whole prompt or image in
    // one ubatch, so they get 2048, the size #13 ran on the console.
    // A causal projector (Qwen's) takes the image in pieces: its model gets
    // kVisionUbatch and is not wide.
    const bool causal_vision = !m.mmproj.empty() && m.decision.empty() && causal_projector(m.projector_type);
    const bool wide = !m.decision.empty() || (!m.mmproj.empty() && !causal_vision);
    const bool auto_ubatch = !wide && !causal_vision && ubatch == kPromptUbatchAuto;
    p.ubatch = wide ? 2048 : causal_vision ? kVisionUbatch : auto_ubatch ? kPromptUbatch : ubatch;
    // Compute buffers grow with the ubatch, by about 38 bytes a token for each
    // unit of feed-forward width: on Qwen 3.8 27B (17,408 wide), at 64k with a
    // q4_0 cache, ggml-vulkan's device and host compute buffers took 41 MiB
    // at -ub 64 and 321 MiB at 512 (confirmed on console: 1.26 vs 0.98 GiB free).
    // The 0.75 GiB base holds the 64 the console was calibrated at. If a header
    // omits feed_forward_length during auto sizing, fall back to 16384 so auto
    // step-up never assumes larger ubatches are free.
    auto reserve_for = [&](uint32_t ub, bool conservative_ff) -> double {
        const double ff = (conservative_ff && m.n_ff == 0) ? 16384.0 : (double) m.n_ff;
        const double ub_extra = !wide && ub > 64 ? (ub - 64) * ff * 38.0 / kGiB : 0.0;
        // shortcut: 0.5 GiB more compute buffer for the 2048 ubatch is a guess; measure on the console.
        // A causal vision model keeps the 0.5 as headroom: each photo needs working
        // memory, and free memory shrank by about 0.5 GiB over 100 photos on the
        // console (Qwen 3.8 27B, -ub 256).
        return 0.75 + p.state_gib + (m.mmproj.empty() ? 0.0 : 0.25) + (wide || causal_vision ? 0.5 : 0.0) + ub_extra;
    };
    auto kv_for = [&](uint32_t ctx, const char * t, uint32_t ub) -> double {
        // Window layers hold the window and one ubatch, padded to 256,
        // whatever the context (llama.cpp's iSWA cache without --swa-full).
        const uint32_t swa_tokens = std::min(ctx, (m.swa_window + ub + 255) / 256 * 256);
        return (kv_bytes_per_token(m, t) * ctx +
                m.n_swa_layers * kv_bytes_per_layer_token(m, t) * swa_tokens) / kGiB;
    };
    const double base_reserve = reserve_for(p.ubatch, false);
    p.reserve_gib = base_reserve;

    // The longest context first, and at each length the best cache that fits.
    // Honor the caller's ctx_cap ("Longest context") strictly; never exceed it automatically.
    static const uint32_t ctxs[]  = { 262144, 196608, 131072, 65536, 32768, 16384, 8192, 4096 };
    static const char *   types[] = { "f16", "q8_0", "q4_0" };
    const auto try_fit = [&](const char * only_type, uint32_t plan_ubatch, double reserve, double fit_budget,
                             Plan & out, uint32_t max_ctx = 0) {
        const uint32_t limit = max_ctx ? std::min(ctx_cap, max_ctx) : ctx_cap;
        for (uint32_t ctx : ctxs) {
            if (ctx > limit) {
                continue;
            }
            for (const char * t : types) {
                if (only_type && std::strcmp(t, only_type) != 0) {
                    continue;
                }
                // f16 only where it is cheap: q8_0 costs nothing measurable in quality.
                if (!only_type && std::strcmp(t, "f16") == 0 && (ctx > 8192 || plan_ubatch < kPromptUbatch)) {
                    continue;
                }
                const double kv    = kv_for(ctx, t, plan_ubatch);
                const double bias  = m.bias_bytes * ctx * plan_ubatch / kGiB;
                const double total = p.weights_gib + kv + bias + p.state_gib + reserve;
                if (total <= fit_budget) {
                    out.fits        = true;
                    out.ctx         = ctx;
                    out.ubatch      = plan_ubatch;
                    out.reserve_gib = reserve;
                    out.kv_type     = t;
                    out.kv_gib      = kv;
                    out.total_gib   = total;
                    return;
                }
            }
        }
    };

    try_fit(kv_force, p.ubatch, base_reserve, budget_gib, p);

    const bool     allow_kv_step   = m.decision.empty() && (dmode == "auto" || dmode == "on");
    const uint32_t min_honored_ctx = std::min<uint32_t>(ctx_cap, 8192);
    const bool     step_for_longer = (dmode == "on");
    bool           overflow_kv_step = false;
    bool           compact_compute  = false;
    if (allow_kv_step && kv_force && std::strcmp(kv_force, "q4_0") != 0
        && (!p.fits || (step_for_longer ? p.ctx < ctx_cap : p.ctx < min_honored_ctx))) {
        Plan q4_plan = p;
        q4_plan.fits = false;
        q4_plan.ctx  = 0;
        try_fit("q4_0", p.ubatch, base_reserve, budget_gib, q4_plan);
        if (q4_plan.fits && (!p.fits || q4_plan.ctx > p.ctx)) {
            p = q4_plan;
            overflow_kv_step = true;
        }
    }

    // When disk spillover is enabled and VRAM is tight (!fits or ctx < ctx_cap), compacting
    // ubatch 64 -> 32 frees ~0.05 GiB of compute scratch without dropping the single RAM prompt
    // checkpoint (-ctxcp 1 is always preserved so hybrid/recurrent models keep multi-turn reuse).
    // Accept tight_plan only when it rescues !fits or unlocks a strictly longer context.
    // Gating on dmode != "off" keeps "Off" 100% identical to main.
    if (m.decision.empty() && !wide && !causal_vision && (auto_ubatch || ubatch == kPromptUbatch)
        && dmode != "off" && (!p.fits || p.ctx < ctx_cap)) {
        const uint32_t tight_ubatch  = 32;
        const double   tight_reclaim = p.ubatch > 32 ? 0.05 : 0.0;
        const double   tight_reserve = std::max(0.50, base_reserve - tight_reclaim);

        const auto run_tight = [&](double reserve, Plan & out, bool & did_kv_step) {
            out.fits    = false;
            out.ctx     = 0;
            did_kv_step = false;
            try_fit(kv_force, tight_ubatch, reserve, budget_gib, out, ctx_cap);
            const bool need_step = !out.fits || (step_for_longer ? out.ctx < ctx_cap : out.ctx < min_honored_ctx);
            if (allow_kv_step && need_step && kv_force && std::strcmp(kv_force, "q4_0") != 0) {
                Plan q4 = out;
                q4.fits = false;
                q4.ctx  = 0;
                try_fit("q4_0", tight_ubatch, reserve, budget_gib, q4, ctx_cap);
                if (q4.fits && (!out.fits || q4.ctx > out.ctx)) {
                    out = q4;
                    did_kv_step = true;
                }
            }
        };

        Plan tight_plan    = p;
        bool tight_kv_step = false;
        run_tight(tight_reserve, tight_plan, tight_kv_step);
        if (tight_plan.fits && (!p.fits || tight_plan.ctx > p.ctx)) {
            overflow_kv_step = (kv_force && tight_plan.kv_type != kv_force) || tight_kv_step;
            p = tight_plan;
            compact_compute = true;
        }
    }

    // Step -ub up when headroom allows without giving up context length or KV precision.
    if (p.fits && auto_ubatch && !compact_compute) {
        static const uint32_t candidates[] = { 512, 256, 128 };
        for (uint32_t ub : candidates) {
            const double res   = reserve_for(ub, true);
            const double kv    = kv_for(p.ctx, p.kv_type.c_str(), ub);
            const double bias  = m.bias_bytes * p.ctx * ub / kGiB;
            const double total = p.weights_gib + kv + bias + p.state_gib + res;
            if (total <= budget_gib) {
                p.ubatch      = ub;
                p.reserve_gib = res;
                p.kv_gib      = kv;
                p.total_gib   = total;
                break;
            }
        }
    }

    char why[192];
    if (!p.fits) {
        p.total_gib = p.weights_gib + p.state_gib + p.reserve_gib;
        std::snprintf(why, sizeof(why), "needs %.1f GiB with a 4k context; %.1f GiB is free", p.total_gib, budget_gib);
        p.why = why;
        return p;
    }
    const double headroom_gib   = std::max(0.0, budget_gib - p.total_gib);
    const bool   near_full_vram = headroom_gib < 0.75 || compact_compute;
    const bool   disk_supported = m.decision.empty() && disk_cache_dir && *disk_cache_dir && disk_cache_mib > 0;
    const bool   disk_enabled   = disk_supported && (dmode == "on" || (dmode == "auto" && near_full_vram));
    const std::string why_suffix = std::string(overflow_kv_step ? " (expanded)" : "") + (disk_enabled ? " + disk" : "");
    std::snprintf(why, sizeof(why), "%s%uk context, %s cache%s%s: %.1f of %.1f GiB",
                  m.decision.empty() ? "" : ("decision model (" + m.decision + "), ").c_str(), p.ctx / 1024,
                  p.kv_type.c_str(), m.mmproj.empty() ? "" : ", images", why_suffix.c_str(),
                  p.total_gib, budget_gib);
    p.why = why;

    // One prompt checkpoint (preserving patches/0010's fast path and multi-turn
    // prefix reuse on recurrent/hybrid models) and -cram 0 because CPU heap and
    // Vulkan0 share PS5's Direct Memory pool.
    const uint32_t min_batch = (dmode != "off" && near_full_vram) ? 128 : 256;
    const uint32_t batch_arg = causal_vision ? kVisionImageCap
                             : wide          ? std::max<uint32_t>(256, p.ubatch)
                                             : std::max<uint32_t>(min_batch, p.ubatch);
    p.args = { "-m", m.path, "-ngl", "999", "-fit", "off", "-lm", "none",
               "-c", std::to_string(p.ctx), "-fa", "on", "-ctk", p.kv_type, "-ctv", p.kv_type,
               "-b", std::to_string(batch_arg),
               "-ub", std::to_string(p.ubatch), "-np", "1",
               "-ctxcp", "1", "-cram", "0",
               "--host", "0.0.0.0", "--port", "8081" };
    if (disk_enabled) {
        p.args.insert(p.args.end(), { "--cache-disk", disk_cache_dir, "--cache-disk-mib", std::to_string(disk_cache_mib) });
    }
    if (!m.mmproj.empty()) {
        p.args.insert(p.args.end(), { "--mmproj", m.mmproj });
    }
    if (causal_vision) {
        p.args.insert(p.args.end(), { "--image-max-tokens", std::to_string(kVisionImageCap) });
    }
    if (preset) {
        p.args.insert(p.args.end(), preset->args.begin(), preset->args.end());
    }
    return p;
}

bool causal_projector(const std::string & projector_type) {
    return lower(projector_type).rfind("qwen", 0) == 0;
}

std::vector<std::string> find_models(const std::vector<std::string> & dirs) {
    std::vector<std::string> out;
    for (const auto & d : dirs) {
        DIR * dir = opendir(d.c_str());
        if (!dir) {
            continue;
        }
        while (dirent * e = readdir(dir)) {
            const std::string n = e->d_name;
            if (n.size() < 6 || lower(n.substr(n.size() - 5)) != ".gguf" || n[0] == '.') {
                continue;
            }
            // Split models: only the first part, which llama.cpp opens.
            const auto split = n.find("-of-");
            if (split != std::string::npos && n.find("-00001-of-") == std::string::npos) {
                continue;
            }
            // Vision projectors are not models on their own.
            if (lower(n).find("mmproj") != std::string::npos) {
                continue;
            }
            out.push_back(d + "/" + n);
        }
        closedir(dir);
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace ps5lm
