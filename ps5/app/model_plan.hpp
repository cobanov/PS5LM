// Model plans for the PS5LM app: what is in a GGUF, and the llama-server
// arguments that fit it on the console's GPU.
//
// A plan picks the longest context and the best KV cache type that fit the
// device memory left after the weights, from the model's own metadata (only
// attention layers keep a KV cache; hybrid models such as Qwen 3.5/3.8 keep
// one in four, and their recurrent layers a fixed state). Known models add
// their recommended sampling from the preset table.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ps5lm {

struct ModelInfo {
    std::string path;
    std::string file_name;
    std::string name;   // general.name, or the file name
    std::string arch;   // general.architecture
    std::string decision;  // "<arch>.decision.type" (openjev, clef, lfm2-d1, ...): answers /v1/systemone, not chat
    uint64_t    file_bytes      = 0;
    uint32_t    n_layer               = 0;
    uint32_t    n_ff                  = 0;   // feed-forward width, the widest layer's
    uint32_t    eff_ff                = 0;   // effective active FFN width per token (dense or active MoE + shared)
    uint32_t    n_head_kv             = 0;
    uint32_t    key_length            = 0;   // per KV head
    uint32_t    value_length          = 0;
    uint32_t    full_attn_every       = 1;   // 1: every layer is attention
    uint32_t    n_attn_layers         = 0;   // layers with an allocated KV cache; 0: by full_attn_every unless has_attn_layer_count
    uint32_t    n_swa_layers          = 0;   // attention layers that keep only a sliding window
    uint32_t    swa_window            = 0;   // that window, in tokens
    uint32_t    n_ctx_train           = 0;
    uint32_t    n_nextn = 0;
    bool        has_mtp = false;
    bool        tensor_directory_complete = false;
    uint32_t    n_expert              = 0;   // 0: dense
    uint64_t    state_bytes           = 0;   // recurrent state, all layers (f32)
    double      bias_bytes            = 0;   // attention bias buffers, per context token and ubatch token
    uint32_t    n_embd                = 0;   // embedding_length: the width a projector must feed
    uint32_t    projection_dim        = 0;   // a projector's output width (clip.vision/audio.projection_dim), 0: unknown
    std::string mmproj;                      // a vision projector beside the model, or empty
    uint64_t    mmproj_bytes          = 0;
    std::string projector_type;              // clip.projector_type: the projector's own, or the paired one's
    bool        has_mla               = false; // key_length_mla > 0 && value_length_mla > 0 (caches K only)
    bool        has_attn_layer_count  = false; // exact per-layer count computed (allows n_kv_layers() == 0)
    bool        has_unaligned_kv_head = false; // any KV layer head_k % 32 != 0 or head_v % 32 != 0
    double      full_kv_k_elems       = 0;   // full-attn own-KV sum(hkv * key_len) per token
    double      full_kv_v_elems       = 0;   // full-attn own-KV sum(hkv * val_len) per token (!has_mla)
    double      swa_kv_k_elems        = 0;   // SWA own-KV sum(hkv * key_len) per window token
    double      swa_kv_v_elems        = 0;   // SWA own-KV sum(hkv * val_len) per window token (!has_mla)
    double      idx_kv_k_elems        = 0;   // non-compact sparse indexer K elems per ctx token (in type_k)
    uint32_t    idx_kpool             = 0;   // qwen4exp compact_kpool divisor (>1 uses pool + ring in type_k)
    uint32_t    idx_dim               = 0;   // qwen4exp indexer head size
    uint32_t    idx_compact_layers    = 0;   // qwen4exp non-recurrent trunk layers using compact_kpool
    uint64_t    max_full_layer_kv_elems = 0; // largest full-attn layer's hkv * (key_len + val_len)
    uint64_t    max_swa_layer_kv_elems  = 0; // largest SWA layer's hkv * (key_len + val_len)
    uint32_t    split_parts_found     = 0;   // local split shards found (>0 when split)
    uint32_t    split_parts_total     = 0;   // expected split shard count from filename (>1 when split; 0 when unsplit)
    bool        ok                    = false;
    std::string error;

    uint32_t n_kv_layers() const {
        return (has_attn_layer_count || n_attn_layers) ? n_attn_layers
             : full_attn_every > 1                     ? n_layer / full_attn_every
                                                       : n_layer;
    }

    bool is_split_incomplete() const {
        return split_parts_total > 0 && split_parts_found < split_parts_total;
    }
};

// Reads the metadata of a GGUF file (not its tensors).
// The same from the first bytes of a GGUF file (a range request to a model
// host), with the whole file's size: enough to plan before downloading.
// Fetch enough to hold the metadata (16 MiB covers large vocabularies).
ModelInfo read_model_header(const std::string & name, const std::string & head, uint64_t file_bytes);

// The vision projector ("mmproj") beside a model, or empty. With the model's
// width (n_embd), a projector whose header gives another output width is passed
// over for the next-best name.
std::string find_mmproj(const std::string & model_path, uint32_t n_embd = 0);

ModelInfo read_model_info(const std::string & path);

// Bytes of KV cache per token of context, for a cache type ("f16", "q8_0", "q8_0/q4_0", "q4_0"):
// the full-attention layers (plus non-compact sparse indexer K cache). Sliding-window and
// compact_kpool layers add their bounded budgets inside plan_model.
double kv_bytes_per_token(const ModelInfo & m, const std::string & type);

// True if `type` ("f16", "q8_0", "q8_0/q4_0", "q4_0") is valid for `m` in llama.cpp.
bool kv_type_supported(const ModelInfo & m, const std::string & type);

// The Vulkan scratch flash attention takes for a dense f16 copy of one layer's
// K and V (ggml-vulkan's prealloc_x), at that many cache tokens: a quantized
// cache ("q8_0", "q8_0/q4_0", "q4_0") is copied for a ubatch of 64 or more,
// and on AMD (but RDNA4) an f16 cache too for a ubatch of 256 or more, as its
// rows are strided. Returns 0 below those ubatches or when the model has no
// KV-cache attention layers.
uint64_t fa_scratch_bytes(const ModelInfo & m, const std::string & type, uint32_t tokens, uint32_t ubatch);

struct Preset {
    const char * match;      // case-insensitive substring of the file or model name
    const char * label;      // what the UI calls it
    const char * note;       // one line about it on a PS5
    std::vector<std::string> args;   // sampling and template arguments
    uint32_t     max_ctx = 0;        // 0: the planner decides
};

const std::vector<Preset> & presets();
const Preset * find_preset(const ModelInfo & m);

// llama-server's -ub for language models: how many prompt tokens go through
// the GPU at once. kPromptUbatch (64) is the minimum/floor batch; passing
// kPromptUbatchAuto (0, the default) first picks the longest context and best
// KV cache at 64, then steps -ub up through {512, 256, 128} while the total
// still fits the budget. Decision models and non-causal image encoders take
// 2048 whatever this says (a whole prompt or image in one).
constexpr uint32_t kPromptUbatch     = 64;
constexpr uint32_t kPromptUbatchAuto = 0;

// Vision models whose image tokens go through the model causally (Qwen's
// projectors) take an image in n_batch pieces, so they need no wide ubatch.
// On the console Qwen 3.8 27B UD-IQ2_S with its F16 projector had 0.90 GiB
// free when ready at -ub 1024 and 1.47 GiB at -ub 256, at the same speed and
// with the same answers. They get this ubatch, and a 1280-token batch and
// image cap: a 1280x1261 photo goes in whole.
constexpr uint32_t kVisionUbatch   = 256;
constexpr uint32_t kVisionImageCap = 1280;

// Whether a projector type takes its image causally: Qwen's mergers. Others
// (Gemma's, for one) keep the wide ubatch, as llama.cpp needs their whole
// image in one.
bool causal_projector(const std::string & projector_type);

struct Plan {
    bool        moe_stream    = false;
    bool        stream_rows   = false;
    uint32_t    moe_cache_mib = 0;
    bool        fits = false;
    uint32_t    ctx  = 0;
    uint32_t    ubatch = 0;
    std::string kv_type;      // cache type summary ("f16", "q8_0", "q8_0/q4_0", "q4_0")
    std::string kv_type_k;    // actual -ctk type (draft caches in #162 keep floor >= q8_0, never q8_0/q4_0)
    std::string kv_type_v;    // actual -ctv type
    bool        mtp = false;
    double      weights_gib   = 0;
    double      kv_gib        = 0;
    uint64_t    scratch_bytes = 0;  // flash attention's dense f16 K/V scratch (ggml-vulkan prealloc_x)
    double      state_gib     = 0;
    double      reserve_gib  = 0;   // compute buffers and the CPU side
    double      total_gib    = 0;
    std::string why;          // one line for the UI
    std::vector<std::string> args;  // full llama-server arguments
};

// budget_gib: device memory free before loading (the app reads it from ggml).
// kv_force: one cache type ("f16", "q8_0", "q8_0/q4_0", "q4_0") instead of the best that fits.
// ubatch: prompt batch for a language model (0 = auto step-up 512/256/128/64 within budget).
Plan plan_model(const ModelInfo & m, double budget_gib, uint32_t ctx_cap = 65536, const char * kv_force = nullptr,
                uint32_t ubatch = kPromptUbatchAuto, const char * disk_cache_mode = "off",
                uint32_t disk_cache_mib = 4096, const char * disk_cache_dir = "/data/PS5LM/cache/prompts");

// Every .gguf in the given folders (not recursive), sorted by name. Split
// files are listed by their first part only.
std::vector<std::string> find_models(const std::vector<std::string> & dirs);

}  // namespace ps5lm
