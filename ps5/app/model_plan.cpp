// SPDX-License-Identifier: GPL-3.0-or-later
#include "model_plan.hpp"

#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <type_traits>
#include <utility>
#include <vector>

namespace ps5lm {

namespace {

constexpr double kGiB = 1073741824.0;

int seek64(FILE * f, int64_t off, int whence) {
#if defined(_WIN32)
    return _fseeki64(f, off, whence);
#else
    return fseeko(f, (off_t) off, whence);
#endif
}

int64_t tell64(FILE * f) {
#if defined(_WIN32)
    return _ftelli64(f);
#else
    return (int64_t) ftello(f);
#endif
}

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
        if (bad) {
            return 0;
        }
        if (f) {
            return std::fread(out, 1, n, f);
        }
        if (n > size || pos > size - n) {
            return 0;
        }
        if (n) {
            std::memcpy(out, mem + pos, n);
            pos += n;
        }
        return n;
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
        if (bad || n == 0) {
            return;
        }
        if (f && n <= 4096) {
            // Keep small metadata skips sequential so stdio can reuse its read
            // buffer. In particular, GGUF tokenizer string arrays contain
            // hundreds of thousands of short strings.
            char scratch[4096];
            if (read(scratch, (size_t) n) != n) {
                bad = true;
            }
        } else if (f) {
            if (n > (uint64_t) std::numeric_limits<int64_t>::max() || seek64(f, (int64_t) n, SEEK_CUR) != 0) {
                bad = true;
            }
        } else {
            if (n > size - pos) {
                bad = true;
            } else {
                pos += (size_t) n;
            }
        }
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

// A scalar as an integer; sets r.bad on unknown GGUF scalar types.
uint64_t read_int(Reader & r, uint32_t t) {
    switch (t) {
        case U8: return r.get<uint8_t>();
        case I8: {
            const int8_t v = r.get<int8_t>();
            return v < 0 ? 0 : (uint64_t) v;
        }
        case U16: return r.get<uint16_t>();
        case I16: {
            const int16_t v = r.get<int16_t>();
            return v < 0 ? 0 : (uint64_t) v;
        }
        case U32: return r.get<uint32_t>();
        case I32: {
            const int32_t v = r.get<int32_t>();
            return v < 0 ? 0 : (uint64_t) v;
        }
        case U64: return r.get<uint64_t>();
        case I64: {
            const int64_t v = r.get<int64_t>();
            return v < 0 ? 0 : (uint64_t) v;
        }
        case BOOL: return r.get<uint8_t>();
        case F32: {
            const float v = r.get<float>();
            if (!std::isfinite(v) || v < 0.0f || v >= 18446744073709551616.0f) {
                return 0;
            }
            return (uint64_t) v;
        }
        case F64: {
            const double v = r.get<double>();
            if (!std::isfinite(v) || v < 0.0 || v >= 18446744073709551616.0) {
                return 0;
            }
            return (uint64_t) v;
        }
        default:
            r.bad = true;
            return 0;
    }
}

std::string lower(std::string s) {
    for (auto & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

// Parses split GGUF basenames such as "Model-00001-of-00002.gguf" (case-insensitive -of- & .gguf).
bool parse_split_gguf_name(const std::string & fname, std::string * prefix_low, uint64_t * part_out, uint64_t * total_out) {
    const std::string low = lower(fname);
    if (low.size() <= 5 || low.compare(low.size() - 5, 5, ".gguf") != 0) {
        return false;
    }
    const size_t stem_end = low.size() - 5;
    const size_t of       = low.rfind("-of-");
    if (of == std::string::npos || of == 0 || of + 4 >= stem_end) {
        return false;
    }
    const size_t dash = low.rfind('-', of - 1);
    if (dash == std::string::npos || dash == 0 || dash + 1 >= of) {
        return false;
    }
    const size_t part_len = of - (dash + 1);
    const size_t tot_len  = stem_end - (of + 4);
    if (part_len > 9 || tot_len > 9) {
        return false;
    }
    uint64_t part_num = 0;
    for (size_t i = dash + 1; i < of; ++i) {
        if (!std::isdigit((unsigned char) low[i])) {
            return false;
        }
        part_num = part_num * 10 + (uint64_t) (low[i] - '0');
    }
    uint64_t total_num = 0;
    for (size_t i = of + 4; i < stem_end; ++i) {
        if (!std::isdigit((unsigned char) low[i])) {
            return false;
        }
        total_num = total_num * 10 + (uint64_t) (low[i] - '0');
    }
    if (part_num == 0 || total_num == 0 || part_num > total_num) {
        return false;
    }
    *prefix_low = low.substr(0, dash);
    *part_out   = part_num;
    *total_out  = total_num;
    return true;
}

struct SplitGgufInfo {
    uint64_t total_bytes = 0;
    uint32_t parts_found = 0;
    uint32_t parts_total = 0;
    std::string last_path{};
};

SplitGgufInfo sum_split_gguf_bytes(const std::string & path, uint64_t shard_bytes) {
    const size_t      slash = path.find_last_of('/');
    const std::string dir   = slash == std::string::npos ? std::string(".") : path.substr(0, slash);
    const std::string fname = slash == std::string::npos ? path : path.substr(slash + 1);
    std::string prefix;
    uint64_t    part = 0, total = 0;
    if (!parse_split_gguf_name(fname, &prefix, &part, &total) || total <= 1) {
        return { shard_bytes, 0, 0 };
    }
    std::string last_path;
    std::set<uint64_t> seen_parts;
    uint64_t           sum = 0;
    if (shard_bytes > 0) {
        seen_parts.insert(part);
        sum = shard_bytes;
    }
    DIR * d = opendir(dir.c_str());
    if (!d) {
        return { sum, (uint32_t) seen_parts.size(), (uint32_t) total };
    }
    while (dirent * e = readdir(d)) {
        std::string eprefix;
        uint64_t    epart = 0, etotal = 0;
        if (!parse_split_gguf_name(e->d_name, &eprefix, &epart, &etotal)) {
            continue;
        }
        if (eprefix != prefix || etotal != total || epart < 1 || epart > total || seen_parts.count(epart)) {
            continue;
        }
        struct stat st = {};
        if (stat((dir + "/" + e->d_name).c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
            if (epart == total) {
                last_path = dir + "/" + e->d_name;
            }
            seen_parts.insert(epart);
            sum += (uint64_t) st.st_size;
        }
    }
    closedir(d);
    return { std::max(shard_bytes, sum), (uint32_t) seen_parts.size(), (uint32_t) total, last_path };
}

bool mtp_supported_arch(const std::string & arch) {
    return arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3next" || arch == "qwen4exp" ||
           arch == "deepseek32" || arch == "deepseek4" || arch == "deepseek41" || arch == "glm_dsa" ||
           arch == "bailingmoe3" || arch == "nemotron_h_moe";
}

// The directory can be truncated in a downloaded header. A partial scan
// never authorizes draft decoding, even when an early entry matches.
bool has_nextn_tensor(Reader & r, uint64_t count) {
    bool found = false;
    for (uint64_t i = 0; i < count && !r.bad; ++i) {
        const std::string name = r.str();
        const uint32_t dims = r.get<uint32_t>();
        if (dims == 0 || dims > 4) {
            r.bad = true;
            return false;
        }
        r.skip(dims * sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint64_t));
        found |= name.find(".nextn.") != std::string::npos || name.find("nextn_") != std::string::npos;
    }
    return found && !r.bad;
}

ModelInfo parse_model_info(Reader r, const std::string & path, uint64_t file_bytes, bool last_shard = false);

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
    const std::string dir = slash == std::string::npos ? std::string(".") : model_path.substr(0, slash);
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
ModelInfo parse_model_info(Reader r, const std::string & path, uint64_t file_bytes, bool last_shard) {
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
    const uint64_t n_tensors = r.get<uint64_t>();
    const uint64_t n_kv = r.get<uint64_t>();

    std::map<std::string, uint64_t> ints;  // every scalar, and the largest element of numeric arrays
    std::map<std::string, uint64_t> sums;  // numeric arrays: the sum of their elements
    std::map<std::string, std::vector<uint64_t>> arrs;  // numeric arrays, element by element
    std::map<std::string, std::string> strs;
    for (uint64_t i = 0; i < n_kv && !r.bad; i++) {
        const std::string key = r.str();
        const uint32_t    t   = r.get<uint32_t>();
        if (r.bad) {
            break;
        }
        if (t == STRING) {
            strs[key] = r.str();
        } else if (t == ARRAY) {
            const uint32_t et = r.get<uint32_t>();
            const uint64_t n  = r.get<uint64_t>();
            if (r.bad) {
                break;
            }
            if (et == STRING) {
                for (uint64_t j = 0; j < n && !r.bad; j++) {
                    const uint64_t sl = r.get<uint64_t>();
                    if (!r.bad) {
                        r.skip(sl);
                    }
                }
            } else {
                const uint64_t esz = scalar_size(et);
                if (esz == 0) {
                    r.bad = true;
                    break;
                }
                if (n <= 4096) {  // per-layer values, such as head_count_kv
                    uint64_t mx = 0, sum = 0;
                    std::vector<uint64_t> & vals = arrs[key];
                    for (uint64_t j = 0; j < n && !r.bad; j++) {
                        const uint64_t v = read_int(r, et);
                        mx = std::max(mx, v);
                        sum += v;
                        vals.push_back(v);
                    }
                    ints[key] = mx;
                    sums[key] = sum;
                } else if (n > std::numeric_limits<uint64_t>::max() / esz) {
                    r.bad = true;
                } else {
                    r.skip(n * esz);  // vocabularies and the like
                }
            }
        } else {
            ints[key] = read_int(r, t);
        }
    }
    const auto nextn_layers = ints.find(strs["general.architecture"] + ".nextn_predict_layers");
    if (!r.bad && (last_shard || (nextn_layers != ints.end() && nextn_layers->second > 0))) {
        Reader directory = r;
        m.has_mtp = has_nextn_tensor(directory, n_tensors);
        m.tensor_directory_complete = !directory.bad;
    }
    if (last_shard) {
        if (f) {
            std::fclose(f);
        }
        return m;
    }
    uint64_t measured_bytes = file_bytes;
    if (!measured_bytes) {
        if (f) {
            if (seek64(f, 0, SEEK_END) == 0) {
                const int64_t end = tell64(f);
                if (end > 0) {
                    measured_bytes = (uint64_t) end;
                }
            }
        } else {
            measured_bytes = r.size;
        }
    }
    m.file_bytes = measured_bytes;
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
    // UD-Q2_K_XL has 65); they are not part of the main stack. Guard against underflow/huge values.
    const uint64_t raw_blocks = num("block_count");
    const uint64_t nextn      = num("nextn_predict_layers");
    if (raw_blocks == 0 || raw_blocks <= nextn || raw_blocks - nextn > 65536) {
        m.error = "no layer count for architecture '" + m.arch + "'";
        return m;
    }
    const uint32_t base_layers = (uint32_t) (raw_blocks - nextn);
    m.n_nextn                  = nextn <= 65536 ? (uint32_t) nextn : 0;
    m.n_layer                  = base_layers;
    m.n_ff                     = (uint32_t) num("feed_forward_length");
    m.n_expert                 = (uint32_t) num("expert_count");
    const uint64_t exp_ff      = num("expert_feed_forward_length");
    const uint64_t exp_used    = num("expert_used_count", m.n_expert ? 1 : 0);
    const uint64_t sh_ff       = num("expert_shared_feed_forward_length");
    const uint64_t sh_cnt      = num("expert_shared_count");
    uint64_t       active_ff   = m.n_ff;
    if (m.n_expert > 0 && exp_ff > 0) {
        const uint64_t shared = sh_ff > 0 ? sh_ff : exp_ff * sh_cnt;
        active_ff = std::max<uint64_t>(active_ff, exp_ff * std::max<uint64_t>(1, exp_used) + shared);
    }
    m.eff_ff = (uint32_t) std::min<uint64_t>(active_ff, std::numeric_limits<uint32_t>::max());

    const uint64_t n_head   = num("attention.head_count");
    m.n_head_kv             = (uint32_t) num("attention.head_count_kv", n_head);
    const uint64_t n_embd   = num("embedding_length");
    m.n_embd                = (uint32_t) n_embd;
    const uint64_t head_dim = n_head ? n_embd / n_head : 0;
    m.key_length            = (uint32_t) num("attention.key_length", head_dim);
    uint64_t val_def        = head_dim;
    if (m.arch == "glm5-next" || m.arch == "kimi-k3" || m.arch == "kimi-k31") {
        if (const uint64_t lora_kv = num("attention.kv_lora_rank"); lora_kv > 0) {
            val_def = lora_kv;
        }
    }
    m.value_length          = (uint32_t) num("attention.value_length", val_def);
    const uint64_t key_swa  = num("attention.key_length_swa", m.key_length);
    const uint64_t val_swa  = num("attention.value_length_swa", m.value_length);
    const uint64_t mla_k    = num("attention.key_length_mla");
    const uint64_t mla_v    = num("attention.value_length_mla");
    m.has_mla               = (mla_k > 0 && mla_v > 0);
    const uint64_t def_int  = (m.arch == "minimax-01") ? 8
                            : (m.arch == "qwen35" || m.arch == "qwen35moe" ||
                               m.arch == "qwen3next" || m.arch == "qwen4exp") ? 4
                            : 1;
    m.full_attn_every       = (uint32_t) std::max<uint64_t>(1, num("full_attention_interval", def_int));
    m.n_ctx_train           = (uint32_t) num("context_length");

    // Per-layer KV/recurrent classification matching llama.cpp rules.
    std::vector<uint8_t> is_kv(base_layers, 1), is_rec(base_layers, 0);
    const auto hkv            = arrs.find(a + "attention.head_count_kv");
    const auto ffs            = arrs.find(a + "feed_forward_length");
    const auto rec_arr        = arrs.find(a + "attention.recurrent_layers");
    const bool has_rec_scalar = rec_arr == arrs.end() && ints.count(a + "attention.recurrent_layers");
    const bool rec_scalar_val = has_rec_scalar && ints.at(a + "attention.recurrent_layers") != 0;
    const bool nemotron_h     = m.arch == "nemotron_h" || m.arch == "nemotron_h_moe";
    const bool pure_recr_arch = m.arch == "mamba" || m.arch == "mamba2" ||
                                m.arch == "rwkv6" || m.arch == "rwkv6qwen2" ||
                                m.arch == "rwkv7" || m.arch == "arwkv7";
    for (uint32_t il = 0; il < base_layers; il++) {
        if (rec_arr != arrs.end()) {
            const bool rec = il < rec_arr->second.size() && rec_arr->second[il] != 0;
            is_rec[il] = rec;
            is_kv[il]  = !rec;
        } else if (has_rec_scalar) {
            is_rec[il] = rec_scalar_val;
            is_kv[il]  = !rec_scalar_val;
        } else if (m.arch == "falcon-h1" || m.arch == "zaya1" ||
                   m.arch == "inkling2" || m.arch == "inkling2_loop") {
            is_kv[il]  = 1;
            is_rec[il] = 1;
        } else if (hkv != arrs.end()) {
            const bool attn = il >= hkv->second.size() || hkv->second[il] != 0;
            const bool ff   = ffs == arrs.end() || il >= ffs->second.size() || ffs->second[il] != 0;
            is_kv[il]  = attn;
            is_rec[il] = !attn && !(nemotron_h && ff);
        } else if (pure_recr_arch) {
            is_kv[il]  = 0;
            is_rec[il] = 1;
        } else if (m.full_attn_every > 1) {
            is_kv[il]  = (il + 1) % m.full_attn_every == 0;
            is_rec[il] = !is_kv[il];
        }
    }

    // Shared-KV layers (Gemma 3n / Gemma 4 / kv_source_map) allocate 0 own KV slots.
    std::vector<uint8_t> has_own_kv = is_kv;
    const uint64_t       shared_kv  = num("attention.shared_kv_layers");
    if ((m.arch == "gemma4" || m.arch == "gemma4-assistant") && shared_kv > 0) {
        const uint32_t own_limit = base_layers > shared_kv ? (uint32_t) (base_layers - shared_kv) : 0;
        for (uint32_t il = own_limit; il < base_layers; il++) {
            has_own_kv[il] = 0;
        }
    } else if (m.arch == "gemma3n") {
        for (uint32_t il = 20; il < base_layers; il++) {
            has_own_kv[il] = 0;
        }
    }
    if (const auto kv_src = arrs.find(a + "attention.kv_source_map"); kv_src != arrs.end()) {
        for (uint32_t il = 0; il < base_layers && il < kv_src->second.size(); il++) {
            if (kv_src->second[il] != il) {
                has_own_kv[il] = 0;
            }
        }
    }

    // Sliding-window attention: explicit array, scalar pattern, or llama.cpp arch default.
    std::vector<uint8_t> is_swa(base_layers, 0);
    uint64_t             swa_win = num("attention.sliding_window");
    if (m.arch == "gemma2" && swa_win == 0) {
        swa_win = 4096;
    } else if (m.arch == "exaone4" && base_layers == 64 && swa_win == 0) {
        swa_win = 4096;
    } else if (m.arch == "phi3" || m.arch == "moshi" || m.arch == "lfm2moe") {
        swa_win = 0;
    }
    const auto swa_arr       = arrs.find(a + "attention.sliding_window_pattern");
    const auto swa_scalar_it = ints.find(a + "attention.sliding_window_pattern");
    auto       apply_swa     = [&](uint64_t pat, bool dense_first) {
        for (uint32_t il = 0; il < base_layers; il++) {
            if (!is_kv[il]) {
                continue;
            }
            if (pat == 0) {
                is_swa[il] = 1;
            } else if (dense_first) {
                is_swa[il] = (il % pat) != 0;
            } else {
                is_swa[il] = (il % pat) < (pat - 1);
            }
        }
    };
    if (swa_win > 0) {
        if (swa_arr != arrs.end()) {
            for (uint32_t il = 0; il < base_layers; il++) {
                is_swa[il] = is_kv[il] && il < swa_arr->second.size() && swa_arr->second[il] != 0;
            }
        } else if (swa_scalar_it != ints.end()) {
            const bool dense_first = m.arch == "cohere2moe" || m.arch == "laguna" ||
                                     m.arch == "smallthinker" || m.arch == "modern-bert";
            apply_swa(swa_scalar_it->second, dense_first);
        } else if (m.arch == "gemma2" || m.arch == "gpt-oss") {
            apply_swa(2, false);
        } else if (m.arch == "gemma3" || m.arch == "gemma-embedding" || m.arch == "gemma-embedding2") {
            apply_swa(6, false);
        } else if (m.arch == "gemma3n" || m.arch == "ricursive") {
            apply_swa(5, false);
        } else if (m.arch == "lfm2") {
            apply_swa(0, false);
        } else if (m.arch == "afmoe" || m.arch == "cohere2" || m.arch == "exaone-moe" ||
                   m.arch == "llama4" || m.arch == "limite" || m.arch == "mellum" ||
                   m.arch == "muse-glimmer" || m.arch == "olmo2" ||
                   (m.arch == "exaone4" && base_layers == 64)) {
            apply_swa(4, false);
        } else if (m.arch == "plamo3") {
            apply_swa(8, false);
        } else if (m.arch == "cohere2moe" || m.arch == "laguna" || m.arch == "smallthinker") {
            apply_swa(4, true);
        } else if (m.arch == "modern-bert") {
            apply_swa(3, true);
        }
    }

    // A learned relative position bias (Inkling 2) is built per head for every
    // cached token and ubatch token. ggml-vulkan's compute buffer grew by about
    // 208 bytes for each (Inkling 2 Mini, -ub 64, q8_0 cache, all on the GPU):
    // 226 MiB at 16k, 832 MiB at 64k, 1673 MiB at 128k.
    if (num("attention.relative_extent")) {
        m.bias_bytes = 208.0;
    }

    // Looped models (Inkling 2) give every pass [loop.start, loop.end) its own KV/state slot.
    const uint64_t loop_count = num("loop.count");
    const uint64_t loop_start = num("loop.start");
    const uint64_t loop_end   = num("loop.end");
    const bool     do_loop    = loop_count > 1 && loop_start < loop_end && loop_end <= base_layers;
    uint32_t       n_slot = 0, n_own_kv = 0, n_own_swa = 0;
    uint64_t       n_rec = 0;
    for (uint32_t il = 0; il < base_layers; il++) {
        const uint32_t passes = (do_loop && il >= loop_start && il < loop_end) ? (uint32_t) loop_count : 1;
        n_slot += passes;
        n_rec  += is_rec[il] ? passes : 0;
        if (has_own_kv[il]) {
            n_own_kv += passes;
            if (is_swa[il]) {
                n_own_swa += passes;
            }
        }
        const uint64_t layer_hkv = (hkv != arrs.end() && il < hkv->second.size()) ? hkv->second[il] : m.n_head_kv;
        const uint64_t layer_k   = is_swa[il] ? key_swa : m.key_length;
        const uint64_t layer_v   = is_swa[il] ? val_swa : m.value_length;
        if (is_kv[il] && layer_hkv > 0) {
            if ((layer_k > 0 && layer_k % 32 != 0) || (layer_v > 0 && layer_v % 32 != 0)) {
                m.has_unaligned_kv_head = true;
            }
            const uint64_t layer_elems = layer_hkv * (layer_k + layer_v);
            if (is_swa[il]) {
                m.max_swa_layer_kv_elems = std::max(m.max_swa_layer_kv_elems, layer_elems);
            } else {
                m.max_full_layer_kv_elems = std::max(m.max_full_layer_kv_elems, layer_elems);
            }
        }
        if (has_own_kv[il] && layer_hkv > 0) {
            if (is_swa[il]) {
                m.swa_kv_k_elems += (double) passes * (double) layer_hkv * (double) layer_k;
                if (!m.has_mla) {
                    m.swa_kv_v_elems += (double) passes * (double) layer_hkv * (double) layer_v;
                }
            } else {
                m.full_kv_k_elems += (double) passes * (double) layer_hkv * (double) layer_k;
                if (!m.has_mla) {
                    m.full_kv_v_elems += (double) passes * (double) layer_hkv * (double) layer_v;
                }
            }
        }
    }
    m.n_layer              = n_slot;
    m.has_attn_layer_count = true;
    m.n_attn_layers        = n_own_kv;
    m.n_swa_layers         = (swa_win > 0) ? std::min(n_own_swa, n_own_kv) : 0;
    m.swa_window           = (m.n_swa_layers > 0) ? (uint32_t) swa_win : 0;

    // Sparse indexer KV cache (qwen4exp compact_kpool from patches/0042, glm5-next kpool, DSA/MSA).
    const uint64_t idx_dim   = num("attention.indexer.key_length");
    const uint64_t idx_top_k = num("attention.indexer.top_k");
    if (m.arch == "qwen4exp" && idx_dim > 0) {
        uint64_t kpool = 0;
        if (const auto cr = arrs.find(a + "attention.compress_ratios"); cr != arrs.end()) {
            for (uint32_t il = 0; il < base_layers && il < cr->second.size(); il++) {
                if (cr->second[il] > 0) {
                    kpool = cr->second[il];
                    break;
                }
            }
        } else {
            kpool = num("attention.compress_ratios");
        }
        uint32_t qsa_layers = 0;
        for (uint32_t il = 0; il < base_layers; il++) {
            if (!is_rec[il]) {
                ++qsa_layers;
            }
        }
        if (qsa_layers > 0 && idx_dim % 32 != 0) {
            m.has_unaligned_kv_head = true;
        }
        if (kpool > 1) {
            m.idx_kpool          = (uint32_t) kpool;
            m.idx_dim            = (uint32_t) idx_dim;
            m.idx_compact_layers = qsa_layers;
        } else {
            m.idx_kv_k_elems += (double) qsa_layers * (double) idx_dim;
        }
    } else if ((m.arch == "glm5-next" || m.arch == "deepseek32" || m.arch == "glm-dsa" ||
                m.arch == "kimi-k31" || m.arch == "dots3note" || m.arch == "mistral-large4" ||
                m.arch == "minimax-m3" || m.arch == "hy_v4") &&
               idx_dim > 0 && idx_top_k > 0) {
        const auto     idx_types            = arrs.find(a + "attention.indexer.types");
        const bool     has_idx_types_scalar = idx_types == arrs.end() && ints.count(a + "attention.indexer.types");
        const uint64_t idx_row              = (m.arch == "glm5-next") ? 3 : 1;
        uint32_t       n_idx_layers         = 0;
        for (uint32_t il = 0; il < base_layers; il++) {
            bool has_idx = false;
            if (idx_types != arrs.end()) {
                has_idx = il < idx_types->second.size() && idx_types->second[il] != 0;
            } else if (has_idx_types_scalar) {
                has_idx = ints.at(a + "attention.indexer.types") != 0;
            } else {
                has_idx = !is_rec[il] && has_own_kv[il] && !is_swa[il];
            }
            if (has_idx) {
                ++n_idx_layers;
            }
        }
        if (n_idx_layers > 0 && idx_dim % 32 != 0) {
            m.has_unaligned_kv_head = true;
        }
        m.idx_kv_k_elems += (double) n_idx_layers * (double) idx_row * (double) idx_dim;
    }

    // Recurrent layers (RWKV WKV, shortconv, KDA, Mamba/GDN SSM): fixed f32 state per recurrent layer.
    const uint64_t wkv     = num("wkv.head_size");
    const uint64_t l_cache = num("shortconv.l_cache");
    const uint64_t kda     = num("kda.head_dim");
    const uint64_t inner   = num("ssm.inner_size");
    const uint64_t state   = num("ssm.state_size");
    if (wkv > 0) {
        const uint64_t ts = num("token_shift_count", 2);
        m.state_bytes = n_rec * (ts * n_embd + n_embd * wkv) * 4;
    } else if (l_cache > 1 && inner == 0) {
        uint64_t sconv_ch = n_embd;
        if (m.arch == "inkling2" || m.arch == "inkling2_loop") {
            uint64_t max_k_gqa = 0;
            for (uint32_t il = 0; il < base_layers; il++) {
                const uint64_t lk   = is_swa[il] ? key_swa : m.key_length;
                const uint64_t lhkv = (hkv != arrs.end() && il < hkv->second.size()) ? hkv->second[il] : m.n_head_kv;
                max_k_gqa = std::max(max_k_gqa, lhkv * lk);
            }
            sconv_ch = 2 * max_k_gqa + 2 * n_embd;
        }
        m.state_bytes = n_rec * sconv_ch * (l_cache - 1) * 4;
    } else if (m.arch == "zaya1" && n_head > 0 && m.key_length > 0) {
        const uint64_t conv      = num("ssm.conv_kernel", 2);
        const uint64_t conv_cols = conv > 1 ? conv - 1 : 0;
        const uint64_t n_cca_qk  = (n_head + (uint64_t) m.n_head_kv) * (uint64_t) m.key_length;
        const uint64_t v_half    = ((uint64_t) m.n_head_kv * (uint64_t) m.value_length) / 2;
        m.state_bytes = n_rec * (2 * conv_cols * n_cca_qk + v_half) * 4;
    } else if (kda > 0 && n_head > 0) {
        const uint64_t conv      = num("ssm.conv_kernel");
        const uint64_t conv_cols = conv > 0 ? conv - 1 : 3;
        const uint64_t d_inner   = n_head * kda;
        m.state_bytes = n_rec * (3 * conv_cols * d_inner + kda * kda * n_head) * 4;
    } else if (m.arch == "minimax-01" && n_head > 0 && m.key_length > 0) {
        m.state_bytes = n_rec * (uint64_t) m.key_length * (uint64_t) m.key_length * n_head * 4;
    } else if (inner && state) {
        const uint64_t groups    = num("ssm.group_count", 1);
        const uint64_t conv      = num("ssm.conv_kernel", 4);
        const uint64_t conv_cols = conv > 1 ? conv - 1 : 0;
        m.state_bytes = n_rec * (inner * state + conv_cols * (inner + 2 * groups * state)) * 4;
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
    if (m.ok) {
        const SplitGgufInfo split = sum_split_gguf_bytes(path, m.file_bytes);
        m.file_bytes        = split.total_bytes;
        m.split_parts_found = split.parts_found;
        m.split_parts_total = split.parts_total;
        if (m.n_nextn && m.tensor_directory_complete && !m.is_split_incomplete() && !split.last_path.empty()) {
            Reader last;
            last.f = std::fopen(split.last_path.c_str(), "rb");
            const auto tail = parse_model_info(last, split.last_path, 0, true);
            m.tensor_directory_complete = tail.tensor_directory_complete;
            m.has_mtp = m.tensor_directory_complete && (m.has_mtp || tail.has_mtp);
        }
    }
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

double kv_elem_bytes(const char * type) {
    if (std::strcmp(type, "f16") == 0) {
        return 2.0;
    }
    if (std::strcmp(type, "q8_0") == 0) {
        return 34.0 / 32.0;
    }
    return 18.0 / 32.0;  // q4_0
}

int kv_type_rank(const std::string & type) {
    if (type == "f16") {
        return 3;
    }
    if (type == "q8_0") {
        return 2;
    }
    if (type == "q8_0/q4_0") {
        return 1;
    }
    return 0;  // q4_0
}

void split_kv_type(const std::string & type, const char ** k_out, const char ** v_out) {
    if (type == "f16") {
        *k_out = "f16";
        *v_out = "f16";
    } else if (type == "q8_0") {
        *k_out = "q8_0";
        *v_out = "q8_0";
    } else if (type == "q8_0/q4_0") {
        *k_out = "q8_0";
        *v_out = "q4_0";
    } else {
        *k_out = "q4_0";
        *v_out = "q4_0";
    }
}

bool has_per_layer_kv_elems(const ModelInfo & m) {
    return m.has_attn_layer_count || m.full_kv_k_elems > 0 || m.full_kv_v_elems > 0 ||
           m.swa_kv_k_elems > 0 || m.swa_kv_v_elems > 0 || m.idx_kv_k_elems > 0;
}

}  // namespace

bool kv_type_supported(const ModelInfo & m, const std::string & type) {
    if (type == "f16") {
        return true;
    }
    if (type != "q8_0" && type != "q8_0/q4_0" && type != "q4_0") {
        return false;
    }
    if (m.has_unaligned_kv_head || (m.key_length && m.key_length % 32 != 0) ||
        (m.value_length && m.value_length % 32 != 0)) {
        return false;
    }
    if (m.arch == "grok" || m.arch == "t5" || m.arch == "t5encoder") {
        // llama.cpp forces flash_attn off for Grok/T5 and rejects quantized V cache.
        return false;
    }
    if (type == "q8_0/q4_0") {
        if (m.has_mla || m.arch == "deepseek4" || m.arch == "deepseek41") {
            return false;
        }
        const bool pure_recr = m.has_attn_layer_count && m.n_kv_layers() == 0 &&
                               m.idx_kv_k_elems == 0 && m.idx_compact_layers == 0;
        if (pure_recr) {
            return false;
        }
    }
    return true;
}

double kv_bytes_per_token(const ModelInfo & m, const std::string & type) {
    const char * tk = nullptr;
    const char * tv = nullptr;
    split_kv_type(type, &tk, &tv);
    const double bk = kv_elem_bytes(tk);
    const double bv = kv_elem_bytes(tv);
    if (has_per_layer_kv_elems(m)) {
        const double fk = m.full_kv_k_elems + (m.n_swa_layers == 0 ? m.swa_kv_k_elems : 0.0);
        const double fv = m.full_kv_v_elems + (m.n_swa_layers == 0 ? m.swa_kv_v_elems : 0.0);
        return fk * bk + fv * bv + m.idx_kv_k_elems * bk;
    }
    const double n_full = (double) (m.n_kv_layers() > m.n_swa_layers ? m.n_kv_layers() - m.n_swa_layers : 0);
    return n_full * (double) m.n_head_kv * ((double) m.key_length * bk + (m.has_mla ? 0.0 : (double) m.value_length * bv));
}

uint64_t fa_scratch_bytes(const ModelInfo & m, const std::string & type, uint32_t tokens, uint32_t ubatch) {
    // A quantized cache ("q8_0", "q8_0/q4_0", "q4_0") is copied from 64 queries
    // a batch, an f16 one (its rows strided, as every KV head of a token is kept
    // together) from 256. Pure-recurrent models have no KV attention layers.
    if (m.n_kv_layers() == 0 || tokens == 0 || ubatch < (type == "f16" ? 256u : 64u)) {
        return 0;
    }
    uint64_t layer_elems = 0;
    if (m.n_kv_layers() > m.n_swa_layers) {
        layer_elems = m.n_swa_layers == 0
                          ? std::max(m.max_full_layer_kv_elems, m.max_swa_layer_kv_elems)
                          : m.max_full_layer_kv_elems;
    } else {
        layer_elems = m.max_swa_layer_kv_elems;
    }
    if (layer_elems == 0) {
        layer_elems = (uint64_t) m.n_head_kv * ((uint64_t) m.key_length + (uint64_t) m.value_length);
    }
    return layer_elems * (uint64_t) tokens * 2ull;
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
        { "qwen4", "Qwen 4", "Hybrid MoE with streamed expert and embedding weights",
          { "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0" } },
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
    // #102-A: compute disk_supported immediately so disabled/unavailable disk cache cannot alter planning.
    const bool disk_supported = m.decision.empty() && disk_cache_dir && *disk_cache_dir && disk_cache_mib > 0;
    if (!disk_supported) {
        dmode = "off";
    }
    bool kv_forced_incompatible = false;
    if (kv_force && !kv_type_supported(m, kv_force)) {
        kv_forced_incompatible = true;
        if (std::strcmp(kv_force, "q8_0/q4_0") == 0 && kv_type_supported(m, "q8_0")) {
            kv_force = "q8_0";
        } else {
            kv_force = nullptr;
        }
    }
    Plan p;
    p.weights_gib = (m.file_bytes + m.mmproj_bytes) / kGiB;
    p.state_gib   = m.state_bytes / kGiB;
    if (m.is_split_incomplete()) {
        char why[128];
        std::snprintf(why, sizeof(why), "incomplete split model (%u of %u shards)",
                      m.split_parts_found, m.split_parts_total);
        p.total_gib = p.weights_gib + p.state_gib;
        p.why       = why;
        return p;
    }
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
    const uint32_t eff_w = m.eff_ff ? m.eff_ff : m.n_ff;
    auto reserve_for = [&](uint32_t ub, bool conservative_ff) -> double {
        const double ff       = (conservative_ff && eff_w == 0) ? 16384.0 : (double) eff_w;
        const double ub_extra = !wide && ub > 64 ? (ub - 64) * ff * 38.0 / kGiB : 0.0;
        // shortcut: 0.5 GiB more compute buffer for the 2048 ubatch is a guess; measure on the console.
        // A causal vision model keeps the 0.5 as headroom: each photo needs working
        // memory, and free memory shrank by about 0.5 GiB over 100 photos on the
        // console (Qwen 3.8 27B, -ub 256).
        return 0.75 + p.state_gib + (m.mmproj.empty() ? 0.0 : 0.25) + (wide || causal_vision ? 0.5 : 0.0) + ub_extra;
    };
    // Window layers hold the window and one ubatch, padded to 256, whatever
    // the context (llama.cpp's iSWA cache without --swa-full).
    auto swa_tokens_for = [&](uint32_t ctx, uint32_t ub) -> uint32_t {
        return std::min(ctx, (m.swa_window + ub + 255) / 256 * 256);
    };
    auto kv_for = [&](uint32_t ctx, const char * t, uint32_t ub) -> double {
        const char * tk = nullptr;
        const char * tv = nullptr;
        split_kv_type(t, &tk, &tv);
        const double   bk         = kv_elem_bytes(tk);
        const double   bv         = kv_elem_bytes(tv);
        const uint32_t swa_tokens = swa_tokens_for(ctx, ub);
        double swa_bytes = 0;
        if (has_per_layer_kv_elems(m)) {
            swa_bytes = m.n_swa_layers == 0 ? 0.0
                                            : (m.swa_kv_k_elems * bk + m.swa_kv_v_elems * bv) * (double) swa_tokens;
        } else {
            swa_bytes = (double) m.n_swa_layers * (double) m.n_head_kv *
                        ((double) m.key_length * bk + (m.has_mla ? 0.0 : (double) m.value_length * bv)) *
                        (double) swa_tokens;
        }
        double compact_idx_bytes = 0;
        if (m.idx_kpool > 1 && m.idx_dim > 0 && m.idx_compact_layers > 0) {
            // Exact 0042 compact_kpool: raw_ring(4096) + pool((ctx / kpool + 1) + 512) per non-recurrent layer in type_k.
            const double pool_rows = 4096.0 + ((double) ctx / (double) m.idx_kpool + 1.0) + 512.0;
            compact_idx_bytes      = (double) m.idx_compact_layers * (double) m.idx_dim * pool_rows * bk;
        }
        return (kv_bytes_per_token(m, t) * (double) ctx + swa_bytes + compact_idx_bytes) / kGiB;
    };
    // Flash attention copies the single largest layer: full-attention layers
    // hold the whole context, window layers only their window (#137).
    auto scratch_for = [&](uint32_t ctx, const std::string & t, uint32_t ub) -> uint64_t {
        if (m.n_kv_layers() == 0 || ctx == 0 || ub < (t == "f16" ? 256u : 64u)) {
            return 0;
        }
        const bool has_full = m.n_kv_layers() > m.n_swa_layers;
        const bool has_swa  = m.n_swa_layers > 0;
        if (has_full && has_swa && (m.max_full_layer_kv_elems > 0 || m.max_swa_layer_kv_elems > 0)) {
            const uint64_t def_elems  = (uint64_t) m.n_head_kv * ((uint64_t) m.key_length + (uint64_t) m.value_length);
            const uint64_t full_elems = m.max_full_layer_kv_elems ? m.max_full_layer_kv_elems : def_elems;
            const uint64_t swa_elems  = m.max_swa_layer_kv_elems  ? m.max_swa_layer_kv_elems  : def_elems;
            const uint64_t full_sz    = full_elems * (uint64_t) ctx * 2ull;
            const uint64_t swa_sz     = swa_elems * (uint64_t) swa_tokens_for(ctx, ub) * 2ull;
            return std::max(full_sz, swa_sz);
        }
        return fa_scratch_bytes(m, t, has_full ? ctx : swa_tokens_for(ctx, ub), ub);
    };
    const double base_reserve = reserve_for(p.ubatch, false);
    p.reserve_gib = base_reserve;

    // The longest context first, and at each length the best cache that fits.
    // Honor the caller's ctx_cap ("Longest context") strictly; never exceed it automatically.
    static const uint32_t ctxs[]  = { 262144, 196608, 131072, 98304, 65536, 49152, 32768, 24576, 16384, 12288, 8192, 4096 };
    static const char *   types[] = { "f16", "q8_0", "q8_0/q4_0", "q4_0" };
    const bool can_quant_kv = kv_type_supported(m, "q8_0");
    const bool pure_recr    = m.has_attn_layer_count && m.n_kv_layers() == 0 &&
                              m.idx_kv_k_elems == 0 && m.idx_compact_layers == 0;
    const auto try_fit = [&](const char * only_type, uint32_t plan_ubatch, double reserve, double fit_budget,
                             Plan & out, uint32_t max_ctx = 0) {
        const uint32_t limit        = max_ctx ? std::min(ctx_cap, max_ctx) : ctx_cap;
        const bool     prefer_ub256 = !only_type && auto_ubatch && plan_ubatch == kPromptUbatch;
        const double   res256       = prefer_ub256 ? reserve_for(256u, true) : 0.0;
        const auto     type_allowed = [&](uint32_t ctx, const char * t) -> bool {
            if (!kv_type_supported(m, t)) {
                return false;
            }
            if (only_type && std::strcmp(t, only_type) != 0) {
                return false;
            }
            // f16 only where it is cheap unless no KV cache or quantized KV is unsupported.
            if (!only_type && !pure_recr && can_quant_kv && std::strcmp(t, "f16") == 0 &&
                (ctx > 8192 || plan_ubatch < kPromptUbatch)) {
                return false;
            }
            return true;
        };
        const auto fits_at = [&](uint32_t ctx, const char * t, uint32_t ub, double res) -> bool {
            const double   kv      = kv_for(ctx, t, ub);
            const double   bias    = m.bias_bytes * ctx * ub / kGiB;
            const uint64_t scratch = scratch_for(ctx, t, ub);
            const double   total   = p.weights_gib + kv + bias + scratch / kGiB + p.state_gib + res;
            return total <= fit_budget;
        };
        const auto commit_fit = [&](uint32_t ctx, const char * t) {
            const double   kv      = kv_for(ctx, t, plan_ubatch);
            const double   bias    = m.bias_bytes * ctx * plan_ubatch / kGiB;
            const uint64_t scratch = scratch_for(ctx, t, plan_ubatch);
            const double   total   = p.weights_gib + kv + bias + scratch / kGiB + p.state_gib + reserve;
            out.fits          = true;
            out.ctx           = ctx;
            out.ubatch        = plan_ubatch;
            out.reserve_gib   = reserve;
            out.kv_type       = t;
            out.kv_gib        = kv;
            out.scratch_bytes = scratch;
            out.total_gib     = total;
        };
        for (uint32_t ctx : ctxs) {
            if (ctx > limit) {
                continue;
            }
            // In auto KV + auto -ub mode, prefer a KV type that keeps at least -ub 256
            // at this ctx tier before accepting a heavier KV type that forces -ub < 256.
            if (prefer_ub256) {
                for (const char * t : types) {
                    if (type_allowed(ctx, t) && fits_at(ctx, t, 256u, res256) &&
                        fits_at(ctx, t, plan_ubatch, reserve)) {
                        commit_fit(ctx, t);
                        return;
                    }
                }
            }
            for (const char * t : types) {
                if (type_allowed(ctx, t) && fits_at(ctx, t, plan_ubatch, reserve)) {
                    commit_fit(ctx, t);
                    return;
                }
            }
        }
    };

    try_fit(kv_force, p.ubatch, base_reserve, budget_gib, p);

    // #102-B & #102-D: progressive KV fallback (f16 -> q8_0 -> q8_0/q4_0 -> q4_0), triggered ONLY
    // when explicit kv_force fails to fit or falls below min_honored_ctx (never overrides >= 8k).
    const bool     allow_kv_step   = m.decision.empty() && (dmode == "auto" || dmode == "on");
    const uint32_t min_honored_ctx = std::min<uint32_t>(ctx_cap, 8192);
    auto           try_kv_ladder   = [&](const char * start_type, uint32_t plan_ubatch, double reserve,
                                         Plan & out, uint32_t max_ctx) -> bool {
        if (!allow_kv_step || !start_type) {
            return false;
        }
        if (out.fits && out.ctx >= min_honored_ctx) {
            return false;
        }
        int start_idx = -1;
        for (int i = 0; i < 4; ++i) {
            if (std::strcmp(types[i], start_type) == 0) {
                start_idx = i;
                break;
            }
        }
        if (start_idx < 0) {
            return false;
        }
        Plan best    = out;
        bool stepped = false;
        for (int i = start_idx + 1; i < 4; ++i) {
            if (!kv_type_supported(m, types[i])) {
                continue;
            }
            Plan cand = out;
            cand.fits          = false;
            cand.ctx           = 0;
            cand.scratch_bytes = 0;
            try_fit(types[i], plan_ubatch, reserve, budget_gib, cand, max_ctx);
            if (cand.fits && (!best.fits || cand.ctx > best.ctx)) {
                best    = cand;
                stepped = true;
                if (best.ctx >= min_honored_ctx) {
                    break;
                }
            }
        }
        if (stepped) {
            out = best;
        }
        return stepped;
    };

    bool overflow_kv_step = try_kv_ladder(kv_force, p.ubatch, base_reserve, p, ctx_cap);
    bool compact_compute  = false;

    // Tight compute compaction (text 64 -> 32 or causal vision 256 -> 128) when disk cache is enabled.
    // For text models, -ub 32 disables RADV use_dequant_kv (requires neq1 >= 64), so restrict it strictly
    // to rescuing !p.fits or p.ctx < 16384 (never drop >= 16k high-ubatch plans to -ub 32).
    // Physics-based reclaim avoids arbitrary fudge constants (#102-C).
    const uint32_t text_rescue_cap   = std::min<uint32_t>(ctx_cap, 16384u);
    const bool     need_text_compact = !wide && !causal_vision && (auto_ubatch || ubatch == kPromptUbatch) &&
                                       (!p.fits || (p.ctx < 16384u && (p.ctx < ctx_cap || overflow_kv_step)));
    const bool     need_vis_compact  = causal_vision && (!p.fits || p.ctx < ctx_cap || overflow_kv_step);
    const bool     can_compact       = m.decision.empty() && dmode != "off" && (need_text_compact || need_vis_compact);
    if (can_compact) {
        const uint32_t tight_ubatch  = causal_vision ? 128u : 32u;
        const uint32_t tight_max_ctx = causal_vision ? ctx_cap : text_rescue_cap;
        double         tight_reserve = base_reserve;
        if (causal_vision) {
            tight_reserve = std::max(0.50, std::min(reserve_for(tight_ubatch, false),
                                                    base_reserve - (eff_w ? 0.0 : 0.015)));
        } else if (p.ubatch > tight_ubatch) {
            const double eff_phys      = eff_w ? (double) eff_w : 16384.0;
            const double ctx_ref       = p.ctx ? (double) p.ctx : 4096.0;
            const double tight_reclaim = std::clamp(
                ((double) (p.ubatch - tight_ubatch) * eff_phys * 38.0 +
                 (double) (p.ubatch - tight_ubatch) * ctx_ref * 2.0) / kGiB,
                0.015, 0.04);
            tight_reserve = std::max(0.50, base_reserve - tight_reclaim);
        }

        const auto run_tight = [&](double reserve, Plan & out, bool & did_kv_step) {
            out.fits          = false;
            out.ctx           = 0;
            out.scratch_bytes = 0;
            did_kv_step = false;
            try_fit(kv_force, tight_ubatch, reserve, budget_gib, out, tight_max_ctx);
            did_kv_step = try_kv_ladder(kv_force, tight_ubatch, reserve, out, tight_max_ctx);
        };

        Plan tight_plan    = p;
        bool tight_kv_step = false;
        run_tight(tight_reserve, tight_plan, tight_kv_step);
        const bool preserves_better_kv = p.fits && tight_plan.ctx == p.ctx && overflow_kv_step &&
                                         kv_type_rank(tight_plan.kv_type) > kv_type_rank(p.kv_type);
        if (tight_plan.fits && (!p.fits || tight_plan.ctx > p.ctx || preserves_better_kv)) {
            overflow_kv_step = tight_kv_step || (kv_force && tight_plan.kv_type != kv_force);
            p                = tight_plan;
            compact_compute  = true;
        }
    }

    // #102-E: capture base_headroom_gib BEFORE #132 adaptive -ub step-up so step-up never silently
    // flips near_full_vram. #136 Tier-1 RAM (-cram) sizes from post--ub headroom_gib below, so -ub
    // always steps monotonically up to budget_gib without any preserve_tier1 cliff.
    // Budget a separate draft cache before spending spare memory on a wider
    // batch. Use at least q8_0 for both draft caches, even with mixed trunk KV.
    double draft_kv = 0.0;
    const char * draft_type = p.kv_type == "f16" ? "f16" : "q8_0";
    constexpr double draft_reserve = 0.15;
    if (p.fits && m.decision.empty() && m.n_nextn && m.has_mtp && mtp_supported_arch(m.arch)) {
        const double width = std::max<double>(m.max_full_layer_kv_elems,
            (double) m.n_head_kv * ((double) m.key_length + m.value_length));
        const double extra = width * kv_elem_bytes(draft_type) * p.ctx * m.n_nextn / kGiB;
        if (width > 0 && p.total_gib + extra + draft_reserve <= budget_gib) {
            p.mtp = true;
            draft_kv = extra;
            p.kv_gib += draft_kv;
            p.reserve_gib += draft_reserve;
            p.total_gib += draft_kv + draft_reserve;
        }
    }

    const double base_headroom_gib = p.fits ? std::max(0.0, budget_gib - p.total_gib) : 0.0;
    const bool   near_full_vram    = p.fits && (base_headroom_gib < 0.75 || compact_compute);

    // Step -ub up monotonically when headroom allows without giving up context length or KV precision (#102-D/E).
    if (p.fits && auto_ubatch && !compact_compute && !overflow_kv_step) {
        static const uint32_t candidates[] = { 512, 256, 128 };
        for (uint32_t ub : candidates) {
            const double   res     = reserve_for(ub, true) + (p.mtp ? draft_reserve : 0.0);
            const double   kv      = kv_for(p.ctx, p.kv_type.c_str(), ub) + draft_kv;
            const double   bias    = m.bias_bytes * p.ctx * ub / kGiB;
            const uint64_t scratch = scratch_for(p.ctx, p.kv_type, ub);
            const double   total   = p.weights_gib + kv + bias + scratch / kGiB + p.state_gib + res;
            if (total <= budget_gib) {
                p.ubatch        = ub;
                p.reserve_gib   = res;
                p.kv_gib        = kv;
                p.scratch_bytes = scratch;
                p.total_gib     = total;
                break;
            }
        }
    }

    // Reuse the ordinary planner so streamed plans still account for flash scratch,
    // mixed KV types, recurrent state and the caller's context and cache choices.
    if (!p.fits && m.ok && m.decision.empty() && m.n_expert >= 8 && m.file_bytes / kGiB > budget_gib) {
        const bool rows = m.arch == "qwen4exp";
        // Estimates from the streamed builds. Keep the projector resident and
        // leave 512 MiB outside the expert cache for transient allocations.
        const double full = p.weights_gib;
        p.weights_gib = (rows ? 1.6 : std::min(m.file_bytes / kGiB * 0.25, 2.5)) + m.mmproj_bytes / kGiB;
        for (double min_cache : {4.0, 1.5}) {
            try_fit(kv_force, p.ubatch, base_reserve, budget_gib - min_cache - 0.5, p);
            if (p.fits) {
                const double free_gib = budget_gib - p.total_gib - 0.5;
                // Round down after reserving transient space. Smaller steps can
                // keep up to 192 MiB more experts resident at the same context.
                constexpr uint32_t cache_step_mib = 64;
                p.moe_cache_mib = static_cast<uint32_t>(free_gib * 1024 / cache_step_mib) * cache_step_mib;
                p.moe_stream = true;
                p.stream_rows = rows;
                p.weights_gib += p.moe_cache_mib / 1024.0;
                p.total_gib   += p.moe_cache_mib / 1024.0;
                break;
            }
        }
        if (!p.fits) {
            p.weights_gib = full;
        }
    }

    char why[224];
    if (!p.fits) {
        p.total_gib = p.weights_gib + p.state_gib + p.reserve_gib;
        std::snprintf(why, sizeof(why), "needs %.1f GiB with a 4k context; %.1f GiB is free", p.total_gib, budget_gib);
        p.why = why;
        return p;
    }
    const char * ctk = nullptr;
    const char * ctv = nullptr;
    split_kv_type(p.kv_type, &ctk, &ctv);
    p.kv_type_k = ctk;
    p.kv_type_v = ctv;

    const double headroom_gib = std::max(0.0, budget_gib - p.total_gib);
    const bool   disk_enabled = disk_supported && (dmode == "on" || (dmode == "auto" && near_full_vram));
    std::string why_extra;
    if (p.moe_stream) {
        why_extra += ", " + std::to_string(p.moe_cache_mib) + " MiB MoE stream";
    }
    if (compact_compute) {
        why_extra += ", ub " + std::to_string(p.ubatch);
    }
    if (overflow_kv_step || kv_forced_incompatible) {
        why_extra += ", adjusted KV";
    }
    if (p.mtp) {
        why_extra += ", MTP";
    }
    if (disk_enabled) {
        why_extra += " + disk";
    }
    std::snprintf(why, sizeof(why), "%s%uk context, %s cache%s%s: %.1f of %.1f GiB",
                  m.decision.empty() ? "" : ("decision model (" + m.decision + "), ").c_str(), p.ctx / 1024,
                  p.kv_type.c_str(), m.mmproj.empty() ? "" : ", images", why_extra.c_str(),
                  p.total_gib, budget_gib);
    p.why = why;

    // Headroom-gated Tier-1 GDDR6 RAM cache + abortable idle pre-save (Disk Cache v2, #136):
    // - Text-only non-MoE-streamed models with >= 1.75 GiB free headroom get a tightly
    //   bounded Tier-1 RAM cache (256..512 MiB, 64 MiB steps) that spills older chats to SSD
    //   and calls ps5lm_heap_trim(), always keeping >= 1.50 GiB untouched for GPU/compute.
    // - Tight models (< 1.75 GiB headroom, e.g. 18B/27B), MoE-streamed models, compact-kpool
    //   architectures (qwen4exp, whose park-only KV layout cannot use RAM state_seq_get_data_ext),
    //   and vision models (!mmproj.empty(), per #75) keep -cram 0.
    // - Always sizes from post--ub headroom_gib (never caps -ub < 256 to squeeze 256 MiB of -cram).
    // - Enable abortable idle pre-save (3000 ms) whenever disk_enabled is active (including
    //   alongside -cram > 0 for overflow slots that exceed Tier-1 RAM or the 768 MiB floor).
    // - When disk_cache is off/disabled, args remain 100% identical to main (-cram 0).
    uint32_t   cram_mib           = 0;
    bool       presave_enabled    = false;
    const bool compact_kpool_arch = lower(m.arch) == "qwen4exp";
    if (disk_enabled) {
        if (m.mmproj.empty() && !p.moe_stream && !compact_kpool_arch && headroom_gib + 1e-6 >= 1.75) {
            const uint32_t bounded = std::min<uint32_t>(
                512u, (static_cast<uint32_t>((headroom_gib - 1.25) * 512.0 + 1e-3) / 64u) * 64u);
            if (bounded >= 256u) {
                cram_mib = bounded;
            }
        }
        presave_enabled = true;
    }

    // One prompt checkpoint (preserving patches/0010's fast path and multi-turn
    // prefix reuse on recurrent/hybrid models) and bounded/no RAM cache because CPU heap and
    // Vulkan0 share PS5's Direct Memory pool. Keep min batch >= 256 (#102-A..E TTFT fix).
    const uint32_t batch_arg = causal_vision ? kVisionImageCap
                             : std::max<uint32_t>(256u, p.ubatch);
    p.args = { "-m", m.path, "-ngl", "999", "-fit", "off", "-lm", "none",
               "-c", std::to_string(p.ctx), "-fa", "on", "-ctk", p.kv_type_k, "-ctv", p.kv_type_v,
               "-b", std::to_string(batch_arg),
               "-ub", std::to_string(p.ubatch), "-np", "1",
               "-ctxcp", "1", "-cram", std::to_string(cram_mib),
               "--host", "0.0.0.0", "--port", "8081" };
    // Sample on the GPU for chat models: avoids full-vocab host logit copies and
    // saves 100-250 MiB of host output buffers (0035/0036). Patch 0018 keeps
    // grammars and reasoning budgets on-device with exact host fallback, and
    // 0009 disables it per-task for /v1/introspect. Decision models read raw
    // logits directly off one forward pass and do not sample.
    if (m.decision.empty()) {
        p.args.push_back("--backend-sampling");
    }
    if (disk_enabled) {
        p.args.insert(p.args.end(), { "--cache-disk", disk_cache_dir, "--cache-disk-mib", std::to_string(disk_cache_mib) });
        if (presave_enabled) {
            p.args.insert(p.args.end(), { "--cache-disk-presave-ms", "3000" });
        }
    }
    if (p.moe_stream) {
        p.args.insert(p.args.end(), { "--moe-stream", "--moe-cache-mib", std::to_string(p.moe_cache_mib) });
        if (p.stream_rows) {
            const char * draft = p.kv_type == "f16" ? "f16" : "q8_0";
            p.args.insert(p.args.end(), { "-ctkd", draft, "-ctvd", draft });
        }
    }
    if (!m.mmproj.empty()) {
        p.args.insert(p.args.end(), { "--mmproj", m.mmproj });
    }
    if (causal_vision) {
        p.args.insert(p.args.end(), { "--image-max-tokens", std::to_string(kVisionImageCap) });
    }
    if (p.mtp) {
        p.args.insert(p.args.end(), { "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
                                      "--spec-draft-backend-sampling", "-ctkd", draft_type, "-ctvd", draft_type });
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
            std::string split_prefix;
            uint64_t    split_part = 0, split_total = 0;
            if (parse_split_gguf_name(n, &split_prefix, &split_part, &split_total)) {
                if (split_part != 1) {
                    continue;
                }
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
