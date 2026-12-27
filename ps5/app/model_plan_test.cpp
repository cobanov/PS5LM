// Host check for model_plan.cpp:
//   c++ -std=c++17 -O1 ps5/app/model_plan_test.cpp ps5/app/model_plan.cpp -o build/model_plan_test
//   build/model_plan_test          synthetic headers only
//   build/model_plan_test models   also the real GGUF files in models/
// Uses the budget the console reported (11.38 GiB free) and the two
// configurations measured there.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "model_plan.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

// A GGUF header with string and uint32 metadata, optional tensor directory.
struct Gguf {
    std::string kvs;
    uint64_t    n = 0;
    template <class T> static std::string raw(T v) { return std::string((const char *) &v, sizeof(v)); }
    static std::string str(const std::string & v) { return raw<uint64_t>(v.size()) + v; }
    Gguf & kv(const std::string & k, const std::string & v) { kvs += str(k) + raw<uint32_t>(8) + str(v); n++; return *this; }
    Gguf & kv(const std::string & k, uint32_t v) { kvs += str(k) + raw<uint32_t>(4) + raw(v); n++; return *this; }
    Gguf & kv(const std::string & k, const std::vector<bool> & v) {  // a bool array
        kvs += str(k) + raw<uint32_t>(9) + raw<uint32_t>(7) + raw<uint64_t>(v.size());
        for (bool b : v) {
            kvs += (char) b;
        }
        n++;
        return *this;
    }
    Gguf & kv(const std::string & k, const std::vector<uint32_t> & v) {  // a uint32 array
        kvs += str(k) + raw<uint32_t>(9) + raw<uint32_t>(4) + raw<uint64_t>(v.size());
        for (uint32_t x : v) {
            kvs += raw(x);
        }
        n++;
        return *this;
    }
    Gguf & kv_u64(const std::string & k, uint64_t v) { kvs += str(k) + raw<uint32_t>(10) + raw(v); n++; return *this; }
    Gguf & kv_raw(const std::string & k, uint32_t type, const std::string & payload) {
        kvs += str(k) + raw<uint32_t>(type) + payload;
        n++;
        return *this;
    }
    std::string tensors;
    uint64_t n_t = 0;
    Gguf & tensor(const std::string & name) {
        tensors += str(name) + raw<uint32_t>(1) + raw<uint64_t>(1) + raw<uint32_t>(0) + raw<uint64_t>(0);
        n_t++;
        return *this;
    }
    std::string bytes() const { return "GGUF" + raw<uint32_t>(3) + raw(n_t) + raw(n) + kvs + tensors; }
};

bool has_args(const ps5lm::Plan & p, const char * flag, const char * value) {
    auto it = std::find(p.args.begin(), p.args.end(), flag);
    return it != p.args.end() && it + 1 != p.args.end() && *(it + 1) == value;
}

bool no_arg(const ps5lm::Plan & p, const char * flag) {
    return std::find(p.args.begin(), p.args.end(), flag) == p.args.end();
}

uint32_t get_arg_u32(const ps5lm::Plan & p, const char * flag) {
    auto it = std::find(p.args.begin(), p.args.end(), flag);
    assert(it != p.args.end() && it + 1 != p.args.end());
    return static_cast<uint32_t>(std::stoul(*(it + 1)));
}

}  // namespace

int main(int argc, char ** argv) {
    const double budget = 11.38;

    // Split GGUF sets sum all sibling shards, and oversized sparse MoE models
    // fall back to --moe-stream (with PLE row streaming for qwen4exp) while
    // oversized dense models are still rejected.
    {
        char dir[] = "/tmp/model_plan_split.XXXXXX";
        assert(mkdtemp(dir));
        const std::string at = dir;
        Gguf q4;
        q4.kv("general.architecture", "qwen4exp").kv("general.name", "Qwen4-35B-A3B")
            .kv("qwen4exp.block_count", 41u).kv("qwen4exp.nextn_predict_layers", 1u)
            .kv("qwen4exp.attention.head_count", 16u).kv("qwen4exp.attention.head_count_kv", 2u)
            .kv("qwen4exp.embedding_length", 2048u).kv("qwen4exp.attention.key_length", 256u)
            .kv("qwen4exp.attention.value_length", 256u).kv("qwen4exp.full_attention_interval", 4u)
            .kv("qwen4exp.context_length", 1048576u).kv("qwen4exp.expert_count", 256u)
            .kv("qwen4exp.ssm.inner_size", 4096u).kv("qwen4exp.ssm.state_size", 128u)
            .kv("qwen4exp.ssm.group_count", 16u).kv("qwen4exp.ssm.conv_kernel", 4u);
        const std::string s1 = at + "/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf";
        const std::string s2 = at + "/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf";
        {
            std::ofstream(s1, std::ios::binary) << q4.bytes();
            std::ofstream(s2, std::ios::binary) << std::string(4096, 'x');
        }
        const ps5lm::ModelInfo sm = ps5lm::read_model_info(s1);
        assert(sm.ok && sm.file_bytes == q4.bytes().size() + 4096);
        assert(ps5lm::find_preset(sm) && std::string(ps5lm::find_preset(sm)->label) == "Qwen 4");
        unlink(s1.c_str());
        unlink(s2.c_str());
        rmdir(dir);

        // Full 23.4 GB Qwen4-35B-A3B (with and without 857 MiB vision projector):
        const ps5lm::ModelInfo q4_full =
            ps5lm::read_model_header("Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", q4.bytes(), 23385775616ull);
        const ps5lm::Plan qp = ps5lm::plan_model(q4_full, budget, 65536);
        assert(qp.fits && qp.moe_stream && qp.stream_rows && qp.moe_cache_mib >= 4096);
        assert(qp.ctx == 65536 && has_args(qp, "--moe-cache-mib", std::to_string(qp.moe_cache_mib).c_str()));
        assert(std::find(qp.args.begin(), qp.args.end(), "--moe-stream") != qp.args.end());
        assert(has_args(qp, "-ctkd", "q8_0") && has_args(qp, "-ctvd", "q8_0"));

        // A 64 MiB increase in the budget goes to streamed experts. Do not
        // change KV, microbatch, context or the 512 MiB transient reserve.
        for (int step = 0; step < 8; ++step) {
            const double available = budget + step / 16.0;
            const auto grown = ps5lm::plan_model(q4_full, available, 65536);
            assert(grown.fits && grown.moe_stream && grown.ctx == qp.ctx);
            assert(grown.kv_type == qp.kv_type && grown.ubatch == qp.ubatch);
            assert(grown.reserve_gib == qp.reserve_gib);
            assert(grown.moe_cache_mib == qp.moe_cache_mib + 64u * step);
            assert(grown.total_gib + 0.5 <= available);
            assert(grown.total_gib + 0.5 + 64.0 / 1024 > available);
        }

        ps5lm::ModelInfo q4_vis = q4_full;
        q4_vis.mmproj = "/data/PS5LM/models/qwen4-35b/mmproj-F16.gguf";
        q4_vis.mmproj_bytes = 899283200ull;
        q4_vis.projector_type = "qwen3vl_merger";
        const ps5lm::Plan qvp = ps5lm::plan_model(q4_vis, budget, 262144);
        assert(qvp.fits && qvp.moe_stream && qvp.stream_rows && qvp.moe_cache_mib >= 4096);
        assert(has_args(qvp, "--mmproj", q4_vis.mmproj.c_str()));

        // Oversized generic sparse MoE (60 GB, 128 experts) also plans with --moe-stream.
        ps5lm::ModelInfo big_moe;
        big_moe.ok = true; big_moe.arch = "qwen3moe"; big_moe.file_bytes = 60ull << 30;
        big_moe.n_layer = 48; big_moe.n_head_kv = 4; big_moe.key_length = big_moe.value_length = 128;
        big_moe.n_expert = 128; big_moe.n_ctx_train = 131072;
        const ps5lm::Plan bmp = ps5lm::plan_model(big_moe, budget, 65536);
        assert(bmp.fits && bmp.moe_stream && !bmp.stream_rows && bmp.moe_cache_mib >= 4096);

        // Oversized dense model (20 GB, 0 experts) must still be rejected.
        ps5lm::ModelInfo big_dense;
        big_dense.ok = true; big_dense.arch = "llama"; big_dense.file_bytes = 20ull << 30;
        big_dense.n_layer = 32; big_dense.n_head_kv = 8; big_dense.key_length = big_dense.value_length = 128;
        assert(!ps5lm::plan_model(big_dense, budget).fits);
        big_moe.split_parts_found = 1;
        big_moe.split_parts_total = 2;
        assert(!ps5lm::plan_model(big_moe, budget).fits);
        const auto mixed = ps5lm::plan_model(q4_full, budget, 16384, "q8_0/q4_0");
        assert(mixed.moe_stream && mixed.ctx <= 16384 && mixed.total_gib + 0.5 <= budget);
        assert(has_args(mixed, "-ctk", "q8_0") && has_args(mixed, "-ctv", "q4_0"));
        assert(has_args(mixed, "-ctkd", "q8_0") && has_args(mixed, "-ctvd", "q8_0"));
        assert(!ps5lm::plan_model(q4_full, 2.0).fits);
    }

    // A decision model (Clef is Qwen 3.5 9B with a decision head): found from
    // "<arch>.decision.type", a wide ubatch, a 4k cap and no chat sampling.
    Gguf clef;
    clef.kv("general.architecture", "qwen35").kv("general.name", "Clef Flash Qwen3.5 9B")
        .kv("qwen35.block_count", 32u).kv("qwen35.attention.head_count", 16u)
        .kv("qwen35.attention.head_count_kv", 4u).kv("qwen35.embedding_length", 4096u)
        .kv("qwen35.context_length", 262144u).kv("qwen35.decision.type", "clef");
    const ps5lm::ModelInfo d = ps5lm::read_model_header("clef-flash-Q4_K_M.gguf", clef.bytes(), 5ull << 30);
    assert(d.ok && d.decision == "clef");
    assert(!ps5lm::find_preset(d));
    const ps5lm::Plan dp = ps5lm::plan_model(d, budget);
    assert(dp.fits && dp.ctx == 4096 && has_args(dp, "-ub", "2048") && has_args(dp, "-b", "2048"));
    assert(std::find(dp.args.begin(), dp.args.end(), "--backend-sampling") == dp.args.end());
    assert(dp.why.find("decision model (clef)") == 0);

    // The same model without the decision key is a chat model: with ample
    // headroom auto -ub steps up to 512 (not the 2048 wide decision batch).
    Gguf chat;
    chat.kv("general.architecture", "qwen35").kv("general.name", "Qwen3.5 9B")
        .kv("qwen35.block_count", 32u).kv("qwen35.attention.head_count", 16u)
        .kv("qwen35.attention.head_count_kv", 4u).kv("qwen35.embedding_length", 4096u)
        .kv("qwen35.context_length", 262144u);
    const ps5lm::ModelInfo c = ps5lm::read_model_header("Qwen3.5-9B-Q4_K_M.gguf", chat.bytes(), 5ull << 30);
    assert(c.ok && c.decision.empty() && ps5lm::find_preset(c));
    const ps5lm::Plan cp = ps5lm::plan_model(c, budget);
    assert(cp.fits && cp.ctx > 4096 && has_args(cp, "-ub", "512") && has_args(cp, "-b", "512"));
    assert(std::find(cp.args.begin(), cp.args.end(), "--backend-sampling") != cp.args.end());

    // Reconciled with #137: a quantized cache ("q8_0", "q8_0/q4_0", "q4_0")
    // takes flash attention's dense f16 copy of one layer: 4 heads x
    // (256 + 256) x 64k x 2 bytes = 256 MiB. An f16 cache's strided rows are
    // copied the same way from -ub 256 and read in place below it; a ubatch
    // under 64 is never copied.
    const double gib = 1073741824.0;
    assert(ps5lm::fa_scratch_bytes(c, "q8_0", 65536, 64) == 256ull << 20);
    assert(ps5lm::fa_scratch_bytes(c, "q8_0/q4_0", 65536, 64) == 256ull << 20);
    assert(ps5lm::fa_scratch_bytes(c, "q4_0", 65536, 64) == 256ull << 20);
    assert(ps5lm::fa_scratch_bytes(c, "f16", 65536, 256) == 256ull << 20);
    assert(ps5lm::fa_scratch_bytes(c, "f16", 65536, 128) == 0);
    assert(ps5lm::fa_scratch_bytes(c, "q8_0", 65536, 32) == 0);
    assert(ps5lm::fa_scratch_bytes(c, "q8_0/q4_0", 65536, 32) == 0);
    assert(cp.kv_type != "f16" && cp.scratch_bytes == ps5lm::fa_scratch_bytes(c, cp.kv_type, cp.ctx, cp.ubatch));
    // The plan counts it: at -ub 64, a budget 1 MiB short of the plan no longer
    // holds that cache at that context, though it would without the scratch.
    const ps5lm::Plan c64 = ps5lm::plan_model(c, budget, 65536, nullptr, ps5lm::kPromptUbatch);
    const ps5lm::Plan short_by_1mib = ps5lm::plan_model(c, c64.total_gib - 1.0 / 1024, 65536, nullptr, ps5lm::kPromptUbatch);
    assert(c64.scratch_bytes > 0 && c64.total_gib - c64.scratch_bytes / gib < c64.total_gib - 1.0 / 1024);
    assert(!(short_by_1mib.ctx == c64.ctx && short_by_1mib.kv_type == c64.kv_type));
    // So does the -ub step-up: the -ub 512 plan's total holds the scratch, and
    // 1 MiB short of it auto keeps the context and cache with a smaller ubatch.
    const double parts = cp.weights_gib + cp.kv_gib + cp.state_gib + cp.reserve_gib;
    assert(c.bias_bytes == 0 && std::fabs(cp.total_gib - (parts + cp.scratch_bytes / gib)) < 1e-9);
    const ps5lm::Plan step_short = ps5lm::plan_model(c, cp.total_gib - 1.0 / 1024);
    assert(step_short.ctx == cp.ctx && step_short.kv_type == cp.kv_type && step_short.ubatch < cp.ubatch);
    // An f16 plan stepped up to -ub 256 or more counts it too; at -ub 64 it is 0.
    const ps5lm::Plan f16p = ps5lm::plan_model(c, budget, 65536, "f16");
    assert(f16p.fits && f16p.kv_type == "f16" && f16p.ubatch >= 256);
    assert(f16p.scratch_bytes > 0 && f16p.scratch_bytes == ps5lm::fa_scratch_bytes(c, "f16", f16p.ctx, f16p.ubatch));
    const ps5lm::Plan f16_64 = ps5lm::plan_model(c, budget, 65536, "f16", ps5lm::kPromptUbatch);
    assert(f16_64.fits && f16_64.kv_type == "f16" && f16_64.scratch_bytes == 0);
    // Asymmetric q8_0/q4_0 plans also count the full f16 K+V scratch in total_gib.
    const ps5lm::Plan casym = ps5lm::plan_model(c, budget, 65536, "q8_0/q4_0", ps5lm::kPromptUbatch);
    assert(casym.fits && casym.kv_type == "q8_0/q4_0" && casym.scratch_bytes == (256ull << 20));
    assert(std::fabs(casym.total_gib - (casym.weights_gib + casym.kv_gib + casym.scratch_bytes / gib +
                                        casym.state_gib + casym.reserve_gib)) < 1e-9);

    // Inkling 2 Mini (inkling2_loop): layers 6 to 17 run three times, each pass
    // with its own cache slot, so 48 slots: the full-attention layers 5 and 23
    // once, 11 and 17 three times (8), and 40 window layers.
    Gguf ink;
    std::vector<bool> ink_swa(24, true);
    for (int il : { 5, 11, 17, 23 }) {
        ink_swa[il] = false;
    }
    ink.kv("general.architecture", "inkling2_loop").kv("general.name", "Inkling-2-Mini")
        .kv("inkling2_loop.block_count", 24u).kv("inkling2_loop.attention.head_count", 24u)
        .kv("inkling2_loop.attention.head_count_kv", 8u).kv("inkling2_loop.embedding_length", 2304u)
        .kv("inkling2_loop.attention.key_length", 128u).kv("inkling2_loop.attention.value_length", 128u)
        .kv("inkling2_loop.context_length", 1048576u).kv("inkling2_loop.expert_count", 128u)
        .kv("inkling2_loop.attention.sliding_window", 1024u)
        .kv("inkling2_loop.attention.sliding_window_pattern", ink_swa)
        .kv("inkling2_loop.loop.count", 3u).kv("inkling2_loop.loop.start", 6u).kv("inkling2_loop.loop.end", 18u);
    const ps5lm::ModelInfo ik = ps5lm::read_model_header("Inkling-2-Mini-UD-Q2_K_XL.gguf", ink.bytes(), 9141428384ull);
    assert(ik.ok && ik.n_layer == 48 && ik.n_kv_layers() == 48 && ik.n_swa_layers == 40);
    const ps5lm::Preset * ikp = ps5lm::find_preset(ik);
    assert(ikp && std::string(ikp->label) == "Inkling 2");
    const ps5lm::Plan ikplan = ps5lm::plan_model(ik, budget);
    assert(ikplan.fits && ikplan.ctx >= 32768 && ikplan.total_gib <= budget);

    // Nemotron Nano 9B v2 (nemotron_h): head_count_kv and feed_forward_length per
    // layer. Only the 4 layers with KV heads keep a cache; the 27 with neither
    // KV heads nor a feed-forward are Mamba and keep a state; the 25 MLP layers
    // keep nothing. Counting all 56 as attention planned 3.9 GiB of q4_0 cache
    // at 64k where q8_0 needs 0.53 GiB (issue #107).
    {
        const std::string layout = "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-";
        std::vector<uint32_t> nh_kv, nh_ff;
        for (char c : layout) {
            nh_kv.push_back(c == '*' ? 8u : 0u);
            nh_ff.push_back(c == '-' ? 15680u : 0u);
        }
        Gguf nh;
        nh.kv("general.architecture", "nemotron_h").kv("general.name", "NVIDIA-Nemotron-Nano-9B-v2")
            .kv("nemotron_h.block_count", 56u).kv("nemotron_h.attention.head_count", 40u)
            .kv("nemotron_h.attention.head_count_kv", nh_kv).kv("nemotron_h.feed_forward_length", nh_ff)
            .kv("nemotron_h.embedding_length", 4480u).kv("nemotron_h.attention.key_length", 128u)
            .kv("nemotron_h.attention.value_length", 128u).kv("nemotron_h.context_length", 131072u)
            .kv("nemotron_h.ssm.inner_size", 10240u).kv("nemotron_h.ssm.state_size", 128u)
            .kv("nemotron_h.ssm.group_count", 8u).kv("nemotron_h.ssm.conv_kernel", 4u);
        const ps5lm::ModelInfo nm =
            ps5lm::read_model_header("NVIDIA-Nemotron-Nano-9B-v2-Q4_K_M.gguf", nh.bytes(), 6525153760ull);
        assert(nm.ok && nm.n_layer == 56 && nm.n_kv_layers() == 4 && nm.n_head_kv == 8);
        assert(nm.state_bytes == 27ull * (10240 * 128 + 3 * (10240 + 2 * 8 * 128)) * 4);
        const double kv64 = ps5lm::kv_bytes_per_token(nm, "q8_0") * 65536 / (1024.0 * 1024 * 1024);
        assert(kv64 > 0.52 && kv64 < 0.54);
        const ps5lm::Plan np = ps5lm::plan_model(nm, budget);
        assert(np.fits && np.ctx == 65536 && np.kv_type != "q4_0");
    }

    // Granite 4 hybrid and LFM2 also list head_count_kv per layer, without a
    // feed-forward rule: every layer without KV heads is recurrent.
    {
        std::vector<uint32_t> g_kv(40, 0u);
        for (int il : { 5, 15, 25, 35 }) {
            g_kv[il] = 8u;
        }
        Gguf g;
        g.kv("general.architecture", "granitehybrid").kv("granitehybrid.block_count", 40u)
            .kv("granitehybrid.attention.head_count", 32u).kv("granitehybrid.attention.head_count_kv", g_kv)
            .kv("granitehybrid.embedding_length", 4096u).kv("granitehybrid.feed_forward_length", 8192u)
            .kv("granitehybrid.ssm.inner_size", 8192u).kv("granitehybrid.ssm.state_size", 128u)
            .kv("granitehybrid.ssm.group_count", 1u).kv("granitehybrid.ssm.conv_kernel", 4u);
        const ps5lm::ModelInfo gm = ps5lm::read_model_header("granite-4.0-h-small.gguf", g.bytes(), 4ull << 30);
        assert(gm.ok && gm.n_kv_layers() == 4);
        assert(gm.state_bytes == 36ull * (8192 * 128 + 3 * (8192 + 2 * 128)) * 4);
    }

    // A larger prompt batch costs compute buffer, counted by the feed-forward width.
    // Explicit ubatch is honored; auto ubatch steps down instead of sacrificing ctx or KV.
    Gguf wide_ff = chat;
    wide_ff.kv("qwen35.feed_forward_length", 12288u);
    const ps5lm::ModelInfo w = ps5lm::read_model_header("Qwen3.5-9B-Q4_K_M.gguf", wide_ff.bytes(), 5ull << 30);
    const ps5lm::Plan w64  = ps5lm::plan_model(w, budget, 65536, nullptr, ps5lm::kPromptUbatch);
    const ps5lm::Plan w512 = ps5lm::plan_model(w, budget, 65536, nullptr, 512);
    assert(w.n_ff == 12288 && has_args(w64, "-ub", "64") && has_args(w512, "-ub", "512") && has_args(w512, "-b", "512"));
    assert(w512.reserve_gib - w64.reserve_gib > 0.18 && w512.reserve_gib - w64.reserve_gib < 0.21);

    // Tight VRAM: give only enough room above the 64k base for -ub 128 (+0.028 GiB),
    // not -ub 256 (+0.084 GiB) or -ub 512 (+0.195 GiB). Context and KV stay intact.
    const ps5lm::Plan w_tight_128 = ps5lm::plan_model(w, w64.total_gib + 0.05, 65536, w64.kv_type.c_str());
    assert(w_tight_128.fits && w_tight_128.ctx == w64.ctx && w_tight_128.kv_type == w64.kv_type);
    assert(has_args(w_tight_128, "-ub", "128") && has_args(w_tight_128, "-b", "256"));
    const ps5lm::Plan w_tight_64 = ps5lm::plan_model(w, w64.total_gib + 0.01, 65536, w64.kv_type.c_str());
    assert(w_tight_64.fits && w_tight_64.ctx == w64.ctx && w_tight_64.kv_type == w64.kv_type);
    assert(has_args(w_tight_64, "-ub", "64") && has_args(w_tight_64, "-b", "256"));

    // Bonsai 2: upstream's Q2_0 loads with its preset (64k at most, PrismML's
    // sampling); PrismML's own PQ2_0 and PTQ1_0 say what to do instead.
    const auto bonsai = [](uint32_t ftype) {
        Gguf g;
        g.kv("general.architecture", "qwen35").kv("general.name", "Ternary-Bonsai-2-27B")
            .kv("qwen35.block_count", 64u).kv("qwen35.attention.head_count", 24u)
            .kv("qwen35.attention.head_count_kv", 4u).kv("qwen35.embedding_length", 5120u)
            .kv("qwen35.attention.key_length", 256u).kv("qwen35.attention.value_length", 256u)
            .kv("qwen35.full_attention_interval", 4u).kv("qwen35.context_length", 262144u)
            .kv("prism.hadamard.version", 1u).kv("general.file_type", ftype);
        return g.bytes();
    };
    const ps5lm::ModelInfo b = ps5lm::read_model_header("Ternary-Bonsai-2-27B-Q2_0.gguf", bonsai(41), 7626008928ull);
    const ps5lm::Preset * bp = ps5lm::find_preset(b);
    assert(b.ok && bp && std::string(bp->label) == "Bonsai 2");
    const ps5lm::Plan bpl = ps5lm::plan_model(b, 12.0, 131072);
    assert(bpl.fits && bpl.ctx == 65536 && has_args(bpl, "--min-p", "0.05"));
    const ps5lm::ModelInfo pq = ps5lm::read_model_header("Ternary-Bonsai-2-27B-PQ2_0.gguf", bonsai(141), 7206168928ull);
    assert(!pq.ok && pq.error.find("bonsai-pq2-to-q2.py") != std::string::npos);
    const ps5lm::ModelInfo pt = ps5lm::read_model_header("Ternary-Bonsai-2-27B-PTQ1_0.gguf", bonsai(143), 5946648928ull);
    assert(!pt.ok && pt.error.find("PTQ1_0") != std::string::npos);

    // Sliding-window attention (#57): Spark-X2.6 4B's header. 27 of its 36
    // layers keep a 512-token window, so 256k fits; counted as full attention
    // it stopped at 128k.
    std::vector<bool> swa;
    for (int i = 0; i < 36; i++) {
        swa.push_back(i % 4 != 3);
    }
    Gguf spark;
    spark.kv("general.architecture", "spark2_5").kv("spark2_5.block_count", 36u)
        .kv("spark2_5.attention.head_count", 16u).kv("spark2_5.attention.head_count_kv", 4u)
        .kv("spark2_5.embedding_length", 2560u).kv("spark2_5.attention.key_length", 256u)
        .kv("spark2_5.attention.value_length", 256u).kv("spark2_5.context_length", 1048576u)
        .kv("spark2_5.attention.sliding_window", 512u).kv("spark2_5.attention.sliding_window_pattern", swa);
    const ps5lm::ModelInfo s = ps5lm::read_model_header("Spark-X2.6-4B-Q8_0.gguf", spark.bytes(), 4375021824ull);
    assert(s.ok && s.n_swa_layers == 27 && s.swa_window == 512);
    assert(kv_bytes_per_token(s, "q8_0") == 9 * 4 * 512 * 34.0 / 32);
    const ps5lm::Plan sp = ps5lm::plan_model(s, budget, 262144);
    assert(sp.fits && sp.ctx == 262144 && sp.kv_type == "q8_0");
    ps5lm::ModelInfo full = s;
    full.n_swa_layers = 0;
    assert(ps5lm::plan_model(full, budget, 262144).ctx == 131072);

    // A Qwen projector beside its model takes images in pieces: a narrow
    // ubatch, a 1280 batch and image cap, and the headroom kept. Another
    // projector type keeps the wide ubatch.
    {
        char dir[] = "/tmp/model_plan_test.XXXXXX";
        assert(mkdtemp(dir));
        const std::string at = dir;
        const auto write = [&](const std::string & name, const Gguf & g) {
            std::ofstream(at + "/" + name, std::ios::binary) << g.bytes();
        };
        Gguf projector;
        projector.kv("general.architecture", "clip").kv("clip.projector_type", "qwen3vl_merger");
        write("Qwen3.8-27B-UD-IQ2_S.gguf", chat);
        write("mmproj-Qwen3.8-27B-F16.gguf", projector);
        const ps5lm::ModelInfo m = ps5lm::read_model_info(at + "/Qwen3.8-27B-UD-IQ2_S.gguf");
        assert(m.mmproj == at + "/mmproj-Qwen3.8-27B-F16.gguf" && m.projector_type == "qwen3vl_merger");
        const ps5lm::Plan vp = ps5lm::plan_model(m, budget, 8192);
        assert(has_args(vp, "-ub", "256") && has_args(vp, "-b", "1280") && has_args(vp, "--image-max-tokens", "1280"));
        assert(vp.reserve_gib >= 0.75 + 0.25 + 0.5);
        assert(!ps5lm::causal_projector("gemma3") && ps5lm::causal_projector("qwen2vl_merger"));
        ps5lm::ModelInfo g = m;
        g.projector_type = "gemma3";
        const ps5lm::Plan gp = ps5lm::plan_model(g, budget, 8192);
        assert(has_args(gp, "-ub", "2048") && has_args(gp, "-b", "2048"));
        assert(std::find(gp.args.begin(), gp.args.end(), "--image-max-tokens") == gp.args.end());
        unlink((at + "/Qwen3.8-27B-UD-IQ2_S.gguf").c_str());
        unlink((at + "/mmproj-Qwen3.8-27B-F16.gguf").c_str());
        rmdir(dir);
    }

    // Built-in MTP speculative decoding: auto-enabled when the GGUF declares
    // nextn_predict_layers > 0 on a supported architecture, actually contains
    // a NextN tensor, and fits within remaining headroom without shrinking ctx/KV.
    {
        Gguf mtp_ok;
        mtp_ok.kv("general.architecture", "qwen35").kv("general.name", "Qwen3.8-27B")
            .kv("qwen35.block_count", 65u).kv("qwen35.nextn_predict_layers", 1u)
            .kv("qwen35.attention.head_count", 24u).kv("qwen35.attention.head_count_kv", 4u)
            .kv("qwen35.embedding_length", 5120u).kv("qwen35.attention.key_length", 256u)
            .kv("qwen35.attention.value_length", 256u).kv("qwen35.full_attention_interval", 4u)
            .kv("qwen35.context_length", 262144u)
            .tensor("blk.0.attn_q.weight").tensor("blk.64.nextn.eh_proj.weight");
        const ps5lm::ModelInfo mm = ps5lm::read_model_header("Qwen3.8-27B-UD-Q2_K_XL.gguf", mtp_ok.bytes(), 9828981664ull);
        assert(mm.ok && mm.n_layer == 64 && mm.n_nextn == 1 && mm.has_mtp);
        // The current planner accounts for flash scratch. This exact 64k case
        // no longer has draft headroom at 11.38 GiB.
        const auto constrained = ps5lm::plan_model(mm, budget, 65536);
        assert(constrained.fits && !constrained.mtp && constrained.ctx == 65536);
        const ps5lm::Plan mp = ps5lm::plan_model(mm, budget + 1.0, 65536);
        assert(mp.fits && mp.ctx == 65536 && mp.mtp);
        assert(has_args(mp, "--spec-type", "draft-mtp") && has_args(mp, "--spec-draft-n-max", "2"));
        assert(std::find(mp.args.begin(), mp.args.end(), "--spec-draft-backend-sampling") != mp.args.end());
        assert(mp.why.find(", MTP") != std::string::npos);

        // Tight budget: never shrink ctx/KV to fit MTP; drop MTP cleanly instead.
        ps5lm::ModelInfo no_mtp = mm;
        no_mtp.n_nextn = 0; no_mtp.has_mtp = false;
        const ps5lm::Plan base_p = ps5lm::plan_model(no_mtp, budget, 65536, nullptr, ps5lm::kPromptUbatch);
        const ps5lm::Plan tight  = ps5lm::plan_model(mm, base_p.total_gib + 0.05, 65536, base_p.kv_type.c_str());
        assert(tight.fits && tight.ctx == base_p.ctx && tight.kv_type == base_p.kv_type && !tight.mtp);

        // Trunk-only GGUF with stray nextn_predict_layers=1 and no NextN tensor: must stay off.
        Gguf trunk_only;
        trunk_only.kv("general.architecture", "qwen35").kv("qwen35.block_count", 65u)
            .kv("qwen35.nextn_predict_layers", 1u).kv("qwen35.attention.head_count", 24u)
            .kv("qwen35.attention.head_count_kv", 4u).kv("qwen35.embedding_length", 5120u)
            .kv("qwen35.full_attention_interval", 4u).kv("qwen35.context_length", 262144u)
            .tensor("blk.0.attn_q.weight");
        const ps5lm::ModelInfo tm = ps5lm::read_model_header("Qwen3.8-27B-trunk.gguf", trunk_only.bytes(), 9000000000ull);
        assert(tm.ok && tm.n_nextn == 1 && !tm.has_mtp);
        assert(!ps5lm::plan_model(tm, budget, 65536).mtp);

        // Decision model or unknown arch: MTP must stay off.
        ps5lm::ModelInfo dm = mm; dm.decision = "clef";
        assert(!ps5lm::plan_model(dm, budget).mtp);
        ps5lm::ModelInfo um = mm; um.arch = "custom_router";
        assert(!ps5lm::plan_model(um, budget).mtp);
        // Reject partial entries and a truncated directory after a matching entry.
        Gguf partial = mtp_ok;
        partial.tensor("blk.64.output.weight");
        auto truncated = partial.bytes();
        truncated.pop_back();
        const auto short_header = ps5lm::read_model_header("short.gguf", truncated, 9000000000ull);
        assert(short_header.ok && !short_header.has_mtp && !ps5lm::plan_model(short_header, budget).mtp);
        char dir[] = "/tmp/model-plan-mtp.XXXXXX";
        assert(mkdtemp(dir));
        const std::string first = std::string(dir) + "/M-00001-of-00002.gguf";
        const std::string last = std::string(dir) + "/M-00002-of-00002.gguf";
        std::ofstream(first, std::ios::binary) << mtp_ok.bytes();
        const auto missing = ps5lm::read_model_info(first);
        assert(missing.is_split_incomplete() && !ps5lm::plan_model(missing, budget).fits);
        std::ofstream(last, std::ios::binary) << truncated;
        assert(!ps5lm::read_model_info(first).has_mtp);
        std::ofstream(first, std::ios::binary) << truncated;
        std::ofstream(last, std::ios::binary) << mtp_ok.bytes();
        assert(!ps5lm::read_model_info(first).has_mtp);
        std::ofstream(first, std::ios::binary) << trunk_only.bytes();
        std::ofstream(last, std::ios::binary) << truncated;
        assert(!ps5lm::read_model_info(first).has_mtp);
        std::ofstream(last, std::ios::binary) << Gguf().tensor("blk.64.nextn.eh_proj.weight").bytes();
        const auto complete = ps5lm::read_model_info(first);
        assert(complete.has_mtp && ps5lm::plan_model(complete, budget).mtp);
        unlink(first.c_str());
        unlink(last.c_str());
        rmdir(dir);
    }

    // A projector is paired by name, but "qwen3" alone matches every Qwen
    // (#106): where both widths are in the headers and differ, the next-best
    // name is tried, and without one the model runs text only. A projector
    // without the key is still paired by its name (above).
    {
        char dir[] = "/tmp/model_plan_test.XXXXXX";
        assert(mkdtemp(dir));
        const std::string at = dir;
        std::vector<std::string> files;
        const auto write = [&](const std::string & name, const Gguf & g) {
            std::ofstream(at + "/" + name, std::ios::binary) << g.bytes();
            files.push_back(at + "/" + name);
        };
        const auto qwen = [](uint32_t width) {
            Gguf g;
            g.kv("general.architecture", "qwen35").kv("qwen35.block_count", 32u)
                .kv("qwen35.attention.head_count", 16u).kv("qwen35.attention.head_count_kv", 4u)
                .kv("qwen35.embedding_length", width).kv("qwen35.context_length", 262144u);
            return g;
        };
        const auto projector = [](uint32_t width) {
            Gguf g;
            g.kv("general.architecture", "clip").kv("general.type", "mmproj")
                .kv("clip.projector_type", "qwen3vl_merger").kv("clip.vision.projection_dim", width);
            return g;
        };
        // An older LLaVA-style projector: no general.type, and projection_dim is
        // the CLIP's own (768), not the 4096 its model needs.
        Gguf llava;
        llava.kv("general.architecture", "llama").kv("llama.block_count", 32u)
            .kv("llama.attention.head_count", 32u).kv("llama.attention.head_count_kv", 32u)
            .kv("llama.embedding_length", 4096u).kv("llama.context_length", 4096u);
        Gguf llava_projector;
        llava_projector.kv("general.architecture", "clip").kv("clip.projector_type", "mlp")
            .kv("clip.vision.projection_dim", 768u);
        write("Qwen3.5-9B-Q4_K_M.gguf", qwen(4096));
        write("Qwen3.8-27B-UD-Q2_K_XL.gguf", qwen(5120));
        write("Qwen3.5-0.8B-Q4_K_M.gguf", qwen(1024));
        write("Qwen3.5-9B.mmproj-Q8_0.gguf", projector(4096));
        write("mmproj-Qwen3-F16.gguf", projector(1024));
        write("llava-v1.5-7b-Q5_K_M.gguf", llava);
        write("llava-v1.5-7b-mmproj-model-f16.gguf", llava_projector);

        const ps5lm::ModelInfo nine = ps5lm::read_model_info(at + "/Qwen3.5-9B-Q4_K_M.gguf");
        assert(nine.n_embd == 4096 && nine.mmproj == at + "/Qwen3.5-9B.mmproj-Q8_0.gguf");
        // 9B's projector is the best name for 0.8B, but feeds 4096 wide: the next one fits.
        const ps5lm::ModelInfo small = ps5lm::read_model_info(at + "/Qwen3.5-0.8B-Q4_K_M.gguf");
        assert(small.mmproj == at + "/mmproj-Qwen3-F16.gguf");
        // No projector feeds 5120: text only, and the plan has no images.
        const ps5lm::ModelInfo big = ps5lm::read_model_info(at + "/Qwen3.8-27B-UD-Q2_K_XL.gguf");
        assert(big.n_embd == 5120 && big.mmproj.empty() && big.mmproj_bytes == 0);
        const ps5lm::Plan bp = ps5lm::plan_model(big, budget, 8192);
        assert(std::find(bp.args.begin(), bp.args.end(), "--mmproj") == bp.args.end());
        // A legacy projector's 768 is not a model width: it pairs by name.
        const ps5lm::ModelInfo lv = ps5lm::read_model_info(at + "/llava-v1.5-7b-Q5_K_M.gguf");
        assert(lv.n_embd == 4096 && lv.mmproj == at + "/llava-v1.5-7b-mmproj-model-f16.gguf");
        // Without the model's width, the name alone decides, as before.
        assert(ps5lm::find_mmproj(at + "/Qwen3.8-27B-UD-Q2_K_XL.gguf") == at + "/Qwen3.5-9B.mmproj-Q8_0.gguf");

        for (const auto & f : files) {
            unlink(f.c_str());
        }
        rmdir(dir);
    }

    // Tight-VRAM planner, preserved -ctxcp 1 accounting, adaptive -ub compatibility, and --cache-disk modes:
    {
        const auto equal_plans = [](const ps5lm::Plan & a, const ps5lm::Plan & b) {
            return a.fits == b.fits && a.ctx == b.ctx && a.ubatch == b.ubatch && a.kv_type == b.kv_type &&
                   std::fabs(a.weights_gib - b.weights_gib) < 1e-9 &&
                   std::fabs(a.kv_gib - b.kv_gib) < 1e-9 &&
                   a.scratch_bytes == b.scratch_bytes &&
                   std::fabs(a.state_gib - b.state_gib) < 1e-9 &&
                   std::fabs(a.reserve_gib - b.reserve_gib) < 1e-9 &&
                   std::fabs(a.total_gib - b.total_gib) < 1e-9 &&
                   a.why == b.why && a.args == b.args;
        };

        // Never emit -ctxcp 0 (breaks hybrid/recurrent single-chat reuse) or -ctxcp 4 across any mode/budget.
        // Default kPromptUbatchAuto still steps -ub up to 512 on ample headroom and matches Off verbatim.
        const ps5lm::Plan c_def  = ps5lm::plan_model(c, budget);
        const ps5lm::Plan c_off  = ps5lm::plan_model(c, budget, 65536, "auto", ps5lm::kPromptUbatchAuto, "off");
        const ps5lm::Plan c_auto = ps5lm::plan_model(c, budget, 65536, "auto", ps5lm::kPromptUbatchAuto, "auto");
        const ps5lm::Plan c_on   = ps5lm::plan_model(c, budget, 65536, "auto", ps5lm::kPromptUbatchAuto, "on");
        assert(equal_plans(c_def, c_off));
        assert(c_off.fits && has_args(c_off, "-ub", "512") && has_args(c_off, "-ctxcp", "1") &&
               has_args(c_off, "-cram", "0") && no_arg(c_off, "--cache-disk"));
        assert(c_auto.fits && has_args(c_auto, "-ub", "512") && has_args(c_auto, "-ctxcp", "1") &&
               has_args(c_auto, "-cram", "0") && no_arg(c_auto, "--cache-disk"));
        assert(c_on.fits && has_args(c_on, "-ub", "512") && has_args(c_on, "-ctxcp", "1") &&
               has_args(c_on, "-cram", "512") && has_args(c_on, "--cache-disk-presave-ms", "3000") &&
               has_args(c_on, "--cache-disk", "/data/PS5LM/cache/prompts"));
        assert(!has_args(c_auto, "-ctxcp", "0") && !has_args(c_on, "-ctxcp", "0") &&
               !has_args(c_auto, "-ctxcp", "4") && !has_args(c_on, "-ctxcp", "4"));

        // Exact 2 * state_gib accounting on hybrid/recurrent models across normal and tight compaction.
        ps5lm::ModelInfo hyb = c;
        hyb.state_bytes = 160ull << 20;
        const ps5lm::Plan hyb_norm = ps5lm::plan_model(hyb, budget, 65536, nullptr, ps5lm::kPromptUbatch, "off");
        assert(std::fabs(hyb_norm.reserve_gib - (0.75 + hyb_norm.state_gib)) < 1e-6);
        assert(hyb_norm.scratch_bytes == (256ull << 20));
        assert(std::fabs(hyb_norm.total_gib - (hyb_norm.weights_gib + hyb_norm.kv_gib +
                                               hyb_norm.scratch_bytes / gib + 2.0 * hyb_norm.state_gib + 0.75)) < 1e-6);

        // Tight 18B MoE (10.59 GiB weights + 160 MiB state; FA scratch adds 12 MiB at 12k, 16 MiB at 16k for -ub >= 64, 0 at -ub 32):
        // - @ 11.75 GiB: "off" gets 12k q8_0 (-ub 64); "auto" unlocks 16k q8_0 (-ub 32, scratch == 0, --cache-disk).
        // - @ 11.78 GiB: "off" already fits 16k q8_0 at -ub 64, so "auto" keeps -ub 64 without downgrading ubatch.
        // - @ 11.82 GiB: #132 adaptive -ub steps 16k q8_0 up to -ub 128.
        Gguf moe;
        moe.kv("general.architecture", "qwen35moe").kv("general.name", "Qwen3.5 18B A3B")
            .kv("qwen35moe.block_count", 48u).kv("qwen35moe.attention.head_count", 16u)
            .kv("qwen35moe.attention.head_count_kv", 2u).kv("qwen35moe.embedding_length", 2048u)
            .kv("qwen35moe.attention.key_length", 128u).kv("qwen35moe.attention.value_length", 128u)
            .kv("qwen35moe.full_attention_interval", 4u).kv("qwen35moe.context_length", 262144u)
            .kv("qwen35moe.expert_count", 64u);
        ps5lm::ModelInfo moe18 = ps5lm::read_model_header("qwen3.5-18b-a3b-Q4_K_M.gguf", moe.bytes(), 11375418272ull);
        moe18.state_bytes = 160ull << 20;
        const ps5lm::Plan p18_def = ps5lm::plan_model(moe18, 11.75, 65536, "q8_0");
        const ps5lm::Plan p18_off = ps5lm::plan_model(moe18, 11.75, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "off");
        assert(equal_plans(p18_def, p18_off));
        assert(p18_off.fits && p18_off.ctx == 12288 && p18_off.scratch_bytes == (12ull << 20) &&
               has_args(p18_off, "-b", "256") && has_args(p18_off, "-ub", "64") &&
               has_args(p18_off, "-ctxcp", "1") && has_args(p18_off, "-cram", "0") &&
               std::fabs(p18_off.reserve_gib - (0.75 + p18_off.state_gib)) < 1e-6 &&
               no_arg(p18_off, "--cache-disk"));
        const ps5lm::Plan p18_auto = ps5lm::plan_model(moe18, 11.75, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "auto", 8192);
        assert(p18_auto.fits && p18_auto.ctx == 16384 && p18_auto.kv_type == "q8_0" && p18_auto.scratch_bytes == 0 &&
               has_args(p18_auto, "-ctxcp", "1") && !has_args(p18_auto, "-ctxcp", "0") && !has_args(p18_auto, "-ctxcp", "4") &&
               has_args(p18_auto, "-ub", "32") && has_args(p18_auto, "-b", "256") && has_args(p18_auto, "-cram", "0") &&
               p18_auto.why.find("ub 32") != std::string::npos &&
               has_args(p18_auto, "--cache-disk", "/data/PS5LM/cache/prompts"));
        // At 11.78 GiB, 16k q8_0 (+16 MiB scratch) fits at -ub 64 (not -ub 128), so "auto" keeps -ub 64 without downgrading to -ub 32.
        const ps5lm::Plan p18_keep_ub64 = ps5lm::plan_model(moe18, 11.78, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "auto", 8192);
        assert(p18_keep_ub64.fits && p18_keep_ub64.ctx == 16384 && p18_keep_ub64.kv_type == "q8_0" &&
               p18_keep_ub64.scratch_bytes == (16ull << 20) &&
               has_args(p18_keep_ub64, "-ub", "64") && has_args(p18_keep_ub64, "-b", "256") &&
               has_args(p18_keep_ub64, "-ctxcp", "1") && has_args(p18_keep_ub64, "--cache-disk", "/data/PS5LM/cache/prompts"));
        // At 11.82 GiB with 65536 cap, 16k already fits at -ub 64 (>= 16384), so tight compaction refuses to drop to -ub 32
        // (which would disable RADV use_dequant_kv); instead #132 adaptive -ub steps up to 128.
        const ps5lm::Plan p18_keep16 = ps5lm::plan_model(moe18, 11.82, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "auto", 8192);
        assert(p18_keep16.fits && p18_keep16.ctx == 16384 && p18_keep16.kv_type == "q8_0" &&
               has_args(p18_keep16, "-ub", "128") && has_args(p18_keep16, "-b", "256") &&
               has_args(p18_keep16, "--cache-disk", "/data/PS5LM/cache/prompts"));
        // Capped at 16384 on 11.82 GiB, #132 adaptive -ub steps up to 128.
        const ps5lm::Plan p18_auto_ub128 = ps5lm::plan_model(moe18, 11.82, 16384, "q8_0", ps5lm::kPromptUbatchAuto, "auto", 8192);
        assert(p18_auto_ub128.fits && p18_auto_ub128.ctx == 16384 && p18_auto_ub128.kv_type == "q8_0" &&
               has_args(p18_auto_ub128, "-ub", "128") && has_args(p18_auto_ub128, "-b", "256") &&
               has_args(p18_auto_ub128, "-ctxcp", "1") && has_args(p18_auto_ub128, "--cache-disk", "/data/PS5LM/cache/prompts"));
        const ps5lm::Plan p18_fixed_ub64 = ps5lm::plan_model(moe18, 11.82, 16384, "q8_0", ps5lm::kPromptUbatch, "auto", 8192);
        assert(p18_fixed_ub64.fits && p18_fixed_ub64.ctx == 16384 && p18_fixed_ub64.kv_type == "q8_0" &&
               has_args(p18_fixed_ub64, "-ub", "64") && has_args(p18_fixed_ub64, "-b", "256") &&
               has_args(p18_fixed_ub64, "-ctxcp", "1") && has_args(p18_fixed_ub64, "--cache-disk", "/data/PS5LM/cache/prompts"));

        // Tight 27B hybrid (IQ2_M, 9.54 GiB + 160 MiB state; FA scratch adds 96 MiB at 24k, 128 MiB at 32k, 256 MiB at 64k):
        // - "off" drops cleanly to 24k intermediate step at 11.76 GiB (-b 512 -ub 512 -ctxcp 1)
        // - "auto" + q8_0 @ 11.76 GiB keeps 24k q8_0 -ub 512 instead of dropping to 32k -ub 32
        // - "on" + q8_0 @ 11.30 GiB honors explicit q8_0 once >= 8k fits (#102-D fix)
        ps5lm::ModelInfo iq2_27b;
        iq2_27b.ok = true; iq2_27b.file_bytes = 10243816864ull; iq2_27b.n_layer = 64; iq2_27b.full_attn_every = 4;
        iq2_27b.n_head_kv = 4; iq2_27b.key_length = iq2_27b.value_length = 256; iq2_27b.state_bytes = 160ull << 20;

        const ps5lm::Plan p27_def = ps5lm::plan_model(iq2_27b, 11.87, 65536, "q8_0");
        const ps5lm::Plan p27_off = ps5lm::plan_model(iq2_27b, 11.87, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "off");
        assert(equal_plans(p27_def, p27_off));
        assert(p27_off.fits && p27_off.ctx == 32768 && p27_off.kv_type == "q8_0" &&
               has_args(p27_off, "-b", "256") && has_args(p27_off, "-ctxcp", "1") &&
               has_args(p27_off, "-ub", "128") && no_arg(p27_off, "--cache-disk"));
        const ps5lm::Plan p27_off_fixed = ps5lm::plan_model(iq2_27b, 11.87, 65536, "q8_0", ps5lm::kPromptUbatch, "off");
        assert(p27_off_fixed.fits && p27_off_fixed.ctx == 32768 && p27_off_fixed.kv_type == "q8_0" &&
               has_args(p27_off_fixed, "-b", "256") && has_args(p27_off_fixed, "-ctxcp", "1") &&
               has_args(p27_off_fixed, "-ub", "64") && no_arg(p27_off_fixed, "--cache-disk"));
        const ps5lm::Plan p27_def_tight = ps5lm::plan_model(iq2_27b, 11.76, 65536, "q8_0");
        const ps5lm::Plan p27_off_tight = ps5lm::plan_model(iq2_27b, 11.76, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "off");
        assert(equal_plans(p27_def_tight, p27_off_tight));
        assert(p27_off_tight.fits && p27_off_tight.ctx == 24576 && p27_off_tight.kv_type == "q8_0" &&
               has_args(p27_off_tight, "-b", "512") && has_args(p27_off_tight, "-ub", "512") &&
               has_args(p27_off_tight, "-ctxcp", "1") && no_arg(p27_off_tight, "--cache-disk"));

        const ps5lm::Plan p27_q8 = ps5lm::plan_model(iq2_27b, 11.76, 65536, "q8_0", ps5lm::kPromptUbatchAuto,
                                                     "auto", 2048, "/data/PS5LM/cache/prompts");
        assert(p27_q8.fits && p27_q8.ctx == 24576 && p27_q8.kv_type == "q8_0" &&
               has_args(p27_q8, "-b", "512") && has_args(p27_q8, "-ctxcp", "1") &&
               !has_args(p27_q8, "-ctxcp", "0") && !has_args(p27_q8, "-ctxcp", "4") &&
               has_args(p27_q8, "-ub", "512") &&
               has_args(p27_q8, "--cache-disk", "/data/PS5LM/cache/prompts"));

        const ps5lm::Plan p27_on_1130 = ps5lm::plan_model(iq2_27b, 11.30, 65536, "q8_0", ps5lm::kPromptUbatchAuto,
                                                          "on", 2048, "/data/PS5LM/cache/prompts");
        assert(p27_on_1130.fits && p27_on_1130.ctx == 16384 && p27_on_1130.kv_type == "q8_0" &&
               p27_on_1130.ubatch >= 64 && has_args(p27_on_1130, "-b", "256") &&
               has_args(p27_on_1130, "-ctxcp", "1") && !has_args(p27_on_1130, "-ctxcp", "0") &&
               p27_on_1130.why.find("+ disk") != std::string::npos);
        const ps5lm::Plan p27_on_1130_fixed = ps5lm::plan_model(iq2_27b, 11.30, 65536, "q8_0", ps5lm::kPromptUbatch,
                                                                "on", 2048, "/data/PS5LM/cache/prompts");
        assert(p27_on_1130_fixed.fits && p27_on_1130_fixed.ctx == 16384 && p27_on_1130_fixed.kv_type == "q8_0" &&
               has_args(p27_on_1130_fixed, "-b", "256") && has_args(p27_on_1130_fixed, "-ub", "64") &&
               has_args(p27_on_1130_fixed, "-ctxcp", "1"));

        const ps5lm::Plan p27_auto = ps5lm::plan_model(iq2_27b, 12.00, 65536, "auto", ps5lm::kPromptUbatchAuto,
                                                       "auto", 2048, "/data/PS5LM/cache/prompts");
        assert(p27_auto.fits && p27_auto.ctx == 65536 && p27_auto.kv_type == "q4_0" &&
               p27_auto.scratch_bytes == (256ull << 20) &&
               has_args(p27_auto, "-ctxcp", "1") && !has_args(p27_auto, "-ctxcp", "0") && !has_args(p27_auto, "-ctxcp", "4"));

        // Edge cases (#102-A): invalid disk_cache_mode, 0 MiB, or empty dir -> exact "off" parity.
        const ps5lm::Plan fb = ps5lm::plan_model(iq2_27b, 11.87, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "bogus", 2048);
        assert(equal_plans(fb, p27_off));
        assert(no_arg(fb, "--cache-disk") && has_args(fb, "-b", "256") && has_args(fb, "-ctxcp", "1"));
        const ps5lm::Plan zero_mib = ps5lm::plan_model(iq2_27b, 11.76, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "on", 0);
        assert(equal_plans(zero_mib, p27_off_tight));
        assert(no_arg(zero_mib, "--cache-disk"));
        const ps5lm::Plan empty_dir = ps5lm::plan_model(iq2_27b, 11.76, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "on", 2048, "");
        assert(equal_plans(empty_dir, p27_off_tight));
        const ps5lm::Plan capped = ps5lm::plan_model(iq2_27b, 11.87, 16384, "auto", ps5lm::kPromptUbatchAuto, "on", 4096);
        assert(capped.fits && capped.ctx == 16384 && has_args(capped, "--cache-disk", "/data/PS5LM/cache/prompts"));
    }

    // Planner v2 Phase A & B tests:
    {

        // 1. Progressive KV fallback ladder (#102-B & #102-D): f16 -> q8_0 -> q8_0/q4_0 -> q4_0.
        // Choose budget on iq2_27b (base weights+state+reserve = 10.6028 GiB):
        // f16 4k = 0.25 GiB (fits 10.85), f16 8k = 0.50 GiB (needs 11.1028), q8_0 8k = 0.2656 (10.868), q8_0 16k = 0.53125 (11.134).
        // At 11.00 GiB with kv_force="f16", f16 fails 8k, ladder stops at q8_0 (12288 >= 8192) instead of jumping to q4_0,
        // and !overflow_kv_step keeps -ub 64 (#102-D).
        ps5lm::ModelInfo iq2_27b;
        iq2_27b.ok = true; iq2_27b.file_bytes = 10243816864ull; iq2_27b.n_layer = 64; iq2_27b.full_attn_every = 4;
        iq2_27b.n_head_kv = 4; iq2_27b.key_length = iq2_27b.value_length = 256; iq2_27b.state_bytes = 160ull << 20;

        // f16 8k at -ub 64 needs 11.1028 GiB (> 11.06); q8_0 12k (+48 MiB scratch) needs 11.048 GiB (<= 11.06).
        const ps5lm::Plan lad_q8 = ps5lm::plan_model(iq2_27b, 11.06, 65536, "f16", ps5lm::kPromptUbatchAuto, "auto", 2048);
        assert(lad_q8.fits && lad_q8.kv_type == "q8_0" && lad_q8.ctx == 12288 &&
               has_args(lad_q8, "-ctk", "q8_0") && has_args(lad_q8, "-ctv", "q8_0") &&
               has_args(lad_q8, "-ub", "64") && lad_q8.why.find("adjusted KV") != std::string::npos);

        // At 10.85 GiB with kv_force="q8_0", -ub 32 compaction rescues q8_0 at 8k (10.8494 <= 10.85) before sacrificing KV.
        const ps5lm::Plan lad_keep_q8 = ps5lm::plan_model(iq2_27b, 10.85, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "on", 2048);
        assert(lad_keep_q8.fits && lad_keep_q8.kv_type == "q8_0" && lad_keep_q8.ctx == 8192 &&
               has_args(lad_keep_q8, "-ub", "32"));
        // At 10.84 GiB, q8_0 8k exceeds budget even at -ub 32 (10.8494 > 10.84), so ladder stops at q8_0/q4_0 (10.8059 <= 10.84).
        const ps5lm::Plan lad_asym = ps5lm::plan_model(iq2_27b, 10.84, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "on", 2048);
        assert(lad_asym.fits && lad_asym.kv_type == "q8_0/q4_0" && lad_asym.kv_type_k == "q8_0" &&
               lad_asym.kv_type_v == "q4_0" && lad_asym.ctx == 8192 &&
               has_args(lad_asym, "-ctk", "q8_0") && has_args(lad_asym, "-ctv", "q4_0") &&
               has_args(lad_asym, "-ub", "64"));

        // 2. Monotonic #132 adaptive -ub step-up across 1.74 / 1.76 GiB base headroom (no preserve_tier1 cliff; post--ub < 1.75 -> -cram 0):
        // Text model (eff_ff = 17408): base weights+state+reserve = 9.00 GiB, q8_0 16k = 0.53125 -> 9.53125 GiB.
        // Both 1.74 GiB (budget = 11.27125) and 1.76 GiB (budget = 11.29125) headroom must keep -ub 512 monotonically.
        Gguf q14_ff;
        q14_ff.kv("general.architecture", "qwen35").kv("qwen35.block_count", 64u)
            .kv("qwen35.full_attention_interval", 4u).kv("qwen35.attention.head_count", 24u)
            .kv("qwen35.attention.head_count_kv", 4u).kv("qwen35.embedding_length", 5120u)
            .kv("qwen35.attention.key_length", 256u).kv("qwen35.attention.value_length", 256u)
            .kv("qwen35.feed_forward_length", 17408u).kv("qwen35.context_length", 16384u);
        const ps5lm::ModelInfo m14 = ps5lm::read_model_header("qwen14b.gguf", q14_ff.bytes(), (uint64_t) (8.25 * 1073741824.0));
        // Base at 16k q8_0 -ub 64 includes 64 MiB FA scratch: 9.53125 + 0.0625 = 9.59375 GiB.
        const double m14_base = ps5lm::plan_model(m14, 20.0, 16384, "q8_0", ps5lm::kPromptUbatch, "off").total_gib;
        assert(std::fabs(m14_base - (9.53125 + 64.0 / 1024.0)) < 1e-6);
        const ps5lm::Plan hr_174 = ps5lm::plan_model(m14, m14_base + 1.74, 16384, "q8_0", ps5lm::kPromptUbatchAuto, "on", 4096);
        const ps5lm::Plan hr_176 = ps5lm::plan_model(m14, m14_base + 1.76, 16384, "q8_0", ps5lm::kPromptUbatchAuto, "on", 4096);
        assert(hr_174.fits && hr_174.ctx == 16384 && hr_174.ubatch == 512 && has_args(hr_174, "-cram", "0"));
        assert(hr_176.fits && hr_176.ctx == 16384 && hr_176.ubatch == 512 && has_args(hr_176, "-cram", "0"));
        assert(hr_176.ubatch >= hr_174.ubatch);
        // #136 Tier-1 -cram headroom deducts FA scratch: 1.74 GiB post--ub headroom stays -cram 0, 1.76 GiB gets -cram 256.
        const double m14_ub512 = ps5lm::plan_model(m14, 20.0, 16384, "q8_0", 512, "off").total_gib;
        const ps5lm::Plan hr_post_174 = ps5lm::plan_model(m14, m14_ub512 + 1.74, 16384, "q8_0", ps5lm::kPromptUbatchAuto, "on", 4096);
        const ps5lm::Plan hr_post_176 = ps5lm::plan_model(m14, m14_ub512 + 1.76, 16384, "q8_0", ps5lm::kPromptUbatchAuto, "on", 4096);
        assert(hr_post_174.ubatch == 512 && has_args(hr_post_174, "-cram", "0"));
        assert(hr_post_176.ubatch == 512 && has_args(hr_post_176, "-cram", "256"));

        // 2b. Auto KV prefers a KV type that keeps -ub >= 256 before accepting a heavier KV type forcing -ub < 256:
        // Qwen3.8-27B-UD-Q2_K_XL (8.69 GiB weights, 150 MiB state, ff=17408) at real Fat console budget 11.38 GiB:
        // with #137's 256 MiB FA scratch counted, 64k q4_0 safely fits -ub 256 (~157 MiB margin; -ub 512 would overshoot by ~4.5 MiB).
        ps5lm::ModelInfo q27_xl = m14;
        q27_xl.file_bytes       = (uint64_t) (8.69 * 1073741824.0);
        q27_xl.n_ctx_train      = 262144;
        q27_xl.state_bytes      = 157500000ull;  // ~150 MiB GDN state
        for (const char * dm : { "off", "auto", "on" }) {
            const ps5lm::Plan p27_xl = ps5lm::plan_model(q27_xl, 11.38, 65536, "auto", ps5lm::kPromptUbatchAuto, dm, 4096);
            assert(p27_xl.fits && p27_xl.ctx == 65536 && p27_xl.kv_type == "q4_0" && p27_xl.ubatch == 256 &&
                   p27_xl.scratch_bytes == (256ull << 20) && (11.38 - p27_xl.total_gib) > 0.15);
        }
        // At 11.65 GiB, q8_0/q4_0 (+256 MiB scratch) only fits at -ub 64 (42 MiB margin), while q4_0 fits -ub 512:
        // auto prefers q4_0 -ub 512 over q8_0/q4_0 -ub 64.
        const ps5lm::Plan p27_pref = ps5lm::plan_model(q27_xl, 11.65, 65536, "auto", ps5lm::kPromptUbatchAuto, "off");
        assert(p27_pref.fits && p27_pref.ctx == 65536 && p27_pref.kv_type == "q4_0" && p27_pref.ubatch == 512);
        // With ample headroom (e.g. heavier 9.45 GiB 27B on PS5 Pro 12.57 GiB, or 14B 8.37 GiB at 11.45 GiB),
        // auto still picks q8_0/q4_0 when -ub >= 256 fits (including FA scratch):
        ps5lm::ModelInfo q27_pro = q27_xl;
        q27_pro.file_bytes       = (uint64_t) (9.45 * 1073741824.0);
        const ps5lm::Plan p27_pro = ps5lm::plan_model(q27_pro, 12.57, 65536, "auto", ps5lm::kPromptUbatchAuto, "on", 4096);
        assert(p27_pro.fits && p27_pro.ctx == 65536 && p27_pro.kv_type == "q8_0/q4_0" && p27_pro.ubatch >= 256 &&
               p27_pro.scratch_bytes == (256ull << 20));

        Gguf q14_dense;
        q14_dense.kv("general.architecture", "qwen3").kv("qwen3.block_count", 40u)
            .kv("qwen3.attention.head_count", 40u).kv("qwen3.attention.head_count_kv", 8u)
            .kv("qwen3.embedding_length", 5120u).kv("qwen3.attention.key_length", 128u)
            .kv("qwen3.attention.value_length", 128u).kv("qwen3.feed_forward_length", 17408u)
            .kv("qwen3.context_length", 40960u);
        const ps5lm::ModelInfo mq14 = ps5lm::read_model_header("Qwen3-14B-Q4_K_M.gguf", q14_dense.bytes(),
                                                               (uint64_t) (8.37 * 1073741824.0));
        // With 128 MiB FA scratch at 32k, 32k q8_0/q4_0 -ub 256 needs 11.395 GiB (fits at 11.45 GiB; at 11.38 GiB prefers q4_0 -ub 512).
        const ps5lm::Plan pq14_1138 = ps5lm::plan_model(mq14, 11.38, 65536, "auto", ps5lm::kPromptUbatchAuto, "on", 4096);
        assert(pq14_1138.fits && pq14_1138.ctx == 32768 && pq14_1138.kv_type == "q4_0" && pq14_1138.ubatch == 512);
        const ps5lm::Plan pq14 = ps5lm::plan_model(mq14, 11.45, 65536, "auto", ps5lm::kPromptUbatchAuto, "on", 4096);
        assert(pq14.fits && pq14.ctx == 32768 && pq14.kv_type == "q8_0/q4_0" && pq14.ubatch >= 256 &&
               pq14.scratch_bytes == (128ull << 20));

        // If NO KV type fits with -ub 256 at a ctx tier, auto still keeps that ctx tier at -ub 64 (never drops ctx):
        const double q27_64k_q4_ub64 = ps5lm::plan_model(q27_xl, 11.38, 65536, "q4_0", ps5lm::kPromptUbatch, "off").total_gib;
        const ps5lm::Plan p27_floor = ps5lm::plan_model(q27_xl, q27_64k_q4_ub64 + 0.02, 65536, "auto", ps5lm::kPromptUbatchAuto, "off");
        assert(p27_floor.fits && p27_floor.ctx == 65536 && p27_floor.kv_type == "q4_0" && p27_floor.ubatch == 64);

        // 2c. Mistral-24B-IQ3_XXS @ 12.57 GiB (dmode="on", kv_force="q8_0") keeps 24k -ub 512 instead of 32k -ub 32:
        Gguf mistral24;
        mistral24.kv("general.architecture", "llama").kv("llama.block_count", 40u)
            .kv("llama.attention.head_count", 32u).kv("llama.attention.head_count_kv", 8u)
            .kv("llama.embedding_length", 5120u).kv("llama.attention.key_length", 128u)
            .kv("llama.attention.value_length", 128u).kv("llama.feed_forward_length", 32768u)
            .kv("llama.context_length", 32768u);
        const ps5lm::ModelInfo mm24 = ps5lm::read_model_header("Mistral-24B-IQ3_XXS.gguf", mistral24.bytes(),
                                                               (uint64_t) (9.18 * 1073741824.0));
        const ps5lm::Plan pm24 = ps5lm::plan_model(mm24, 12.57, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "on", 4096);
        assert(pm24.fits && pm24.ctx == 24576 && pm24.kv_type == "q8_0" && pm24.ubatch == 512 &&
               has_args(pm24, "-ub", "512"));

        // 3. Intermediate 4096-aligned contexts (12k, 24k, 48k, 96k) and auto q8_0/q4_0 selection (#162 no composite in -ctk/-ctv):
        ps5lm::ModelInfo dense;
        dense.ok = true; dense.file_bytes = 5ull << 30; dense.n_layer = 32;
        dense.n_head_kv = 4; dense.key_length = dense.value_length = 128;
        // 32 * 4 * 128 = 16384 K elems & 16384 V elems/tok.
        // At q8_0: 32768 * 34/32 = 34816 B/tok (1 GiB = 30923 tok; 32k = 1.0375 GiB, 24k = 0.7781 GiB).
        // base = 5.0 + 0.75 = 5.75 GiB.
        const double kv8  = ps5lm::kv_bytes_per_token(dense, "q8_0") / (1024.0 * 1024.0 * 1024.0);
        const double kv4  = ps5lm::kv_bytes_per_token(dense, "q4_0") / (1024.0 * 1024.0 * 1024.0);
        const double kva  = ps5lm::kv_bytes_per_token(dense, "q8_0/q4_0") / (1024.0 * 1024.0 * 1024.0);
        assert(kva > kv4 && kva < kv8);
        const auto d_scr = [&](uint32_t ctx, const char * t) {
            return ps5lm::fa_scratch_bytes(dense, t, ctx, ps5lm::kPromptUbatch) / gib;
        };
        assert(ps5lm::plan_model(dense, 5.75 + kv8 * 12288.0 + d_scr(12288, "q8_0") + 0.001, 16384, "q8_0", ps5lm::kPromptUbatch, "off").ctx == 12288);
        assert(ps5lm::plan_model(dense, 5.75 + kv8 * 24576.0 + d_scr(24576, "q8_0") + 0.001, 32768, "q8_0", ps5lm::kPromptUbatch, "off").ctx == 24576);
        assert(ps5lm::plan_model(dense, 5.75 + kv8 * 49152.0 + d_scr(49152, "q8_0") + 0.001, 65536, "q8_0", ps5lm::kPromptUbatch, "off").ctx == 49152);
        assert(ps5lm::plan_model(dense, 5.75 + kv8 * 98304.0 + d_scr(98304, "q8_0") + 0.001, 131072, "q8_0", ps5lm::kPromptUbatch, "off").ctx == 98304);
        // Auto picks q8_0/q4_0 when q8_0 overflows budget at 32k but q8_0/q4_0 (+FA scratch) fits:
        const ps5lm::Plan p_asym = ps5lm::plan_model(dense, 5.75 + kva * 32768.0 + d_scr(32768, "q8_0/q4_0") + 0.005, 32768, "auto", ps5lm::kPromptUbatch, "off");
        assert(p_asym.fits && p_asym.ctx == 32768 && p_asym.kv_type == "q8_0/q4_0" &&
               p_asym.kv_type_k == "q8_0" && p_asym.kv_type_v == "q4_0" &&
               has_args(p_asym, "-ctk", "q8_0") && has_args(p_asym, "-ctv", "q4_0") &&
               no_arg(p_asym, "-ctkd") && no_arg(p_asym, "-ctvd") &&
               p_asym.why.find("q8_0/q4_0 cache") != std::string::npos);

        // 4. MoE eff_ff = max(dense_ff, expert_ff * expert_used + shared_ff):
        Gguf moe_eff;
        moe_eff.kv("general.architecture", "qwen35moe").kv("qwen35moe.block_count", 48u)
            .kv("qwen35moe.full_attention_interval", 4u).kv("qwen35moe.attention.head_count", 16u)
            .kv("qwen35moe.attention.head_count_kv", 2u).kv("qwen35moe.embedding_length", 2048u)
            .kv("qwen35moe.feed_forward_length", 2048u).kv("qwen35moe.expert_count", 64u)
            .kv("qwen35moe.expert_used_count", 8u).kv("qwen35moe.expert_feed_forward_length", 2048u)
            .kv("qwen35moe.expert_shared_feed_forward_length", 4096u);
        const ps5lm::ModelInfo me = ps5lm::read_model_header("moe-eff.gguf", moe_eff.bytes(), 4ull << 30);
        assert(me.ok && me.n_ff == 2048 && me.eff_ff == 2048u * 8u + 4096u);
        const ps5lm::Plan me64  = ps5lm::plan_model(me, 11.38, 65536, "q8_0", ps5lm::kPromptUbatch, "off");
        const ps5lm::Plan me512 = ps5lm::plan_model(me, 11.38, 65536, "q8_0", 512, "off");
        assert(me512.reserve_gib - me64.reserve_gib > 0.30);  // scales with 20480 eff_ff, not 2048 n_ff

        // 5. Hard-rejection guards on q8_0/q4_0 & quantized KV (MLA, deepseek4/41, grok, head%32!=0 incl. SWA, pure-recurrent):
        // MLA (K only cached, has_v = !is_mla):
        Gguf mla;
        mla.kv("general.architecture", "deepseek2").kv("deepseek2.block_count", 60u)
            .kv("deepseek2.attention.head_count", 128u).kv("deepseek2.attention.head_count_kv", 1u)
            .kv("deepseek2.embedding_length", 7168u).kv("deepseek2.attention.key_length", 576u)
            .kv("deepseek2.attention.value_length", 512u).kv("deepseek2.attention.key_length_mla", 576u)
            .kv("deepseek2.attention.value_length_mla", 512u).kv("deepseek2.context_length", 131072u);
        const ps5lm::ModelInfo mm = ps5lm::read_model_header("deepseek-mla.gguf", mla.bytes(), 4ull << 30);
        assert(mm.ok && mm.has_mla && mm.full_kv_v_elems == 0.0);
        assert(std::fabs(ps5lm::kv_bytes_per_token(mm, "f16") - 60.0 * 1.0 * 576.0 * 2.0) < 1e-6);
        assert(!ps5lm::kv_type_supported(mm, "q8_0/q4_0") && ps5lm::kv_type_supported(mm, "q8_0"));
        const ps5lm::Plan mp = ps5lm::plan_model(mm, 11.38, 16384, "q8_0/q4_0", ps5lm::kPromptUbatch, "off");
        assert(mp.fits && mp.kv_type == "q8_0" && has_args(mp, "-ctk", "q8_0") && has_args(mp, "-ctv", "q8_0"));

        // deepseek4 & deepseek41 forbid q8_0/q4_0:
        Gguf ds4;
        ds4.kv("general.architecture", "deepseek4").kv("deepseek4.block_count", 32u)
            .kv("deepseek4.attention.head_count", 16u).kv("deepseek4.attention.head_count_kv", 4u)
            .kv("deepseek4.embedding_length", 2048u).kv("deepseek4.attention.key_length", 128u)
            .kv("deepseek4.attention.value_length", 128u);
        const ps5lm::ModelInfo mds4 = ps5lm::read_model_header("ds4.gguf", ds4.bytes(), 4ull << 30);
        assert(!ps5lm::kv_type_supported(mds4, "q8_0/q4_0") && ps5lm::kv_type_supported(mds4, "q8_0"));
        ps5lm::ModelInfo mds41 = mds4; mds41.arch = "deepseek41";
        assert(!ps5lm::kv_type_supported(mds41, "q8_0/q4_0"));

        // grok forces flash_attn off -> rejects all quantized V modes, keeps f16 past 8192:
        Gguf grok;
        grok.kv("general.architecture", "grok").kv("grok.block_count", 32u)
            .kv("grok.attention.head_count", 32u).kv("grok.attention.head_count_kv", 8u)
            .kv("grok.embedding_length", 4096u).kv("grok.attention.key_length", 128u)
            .kv("grok.attention.value_length", 128u).kv("grok.context_length", 32768u);
        const ps5lm::ModelInfo mgr = ps5lm::read_model_header("grok.gguf", grok.bytes(), 4ull << 30);
        assert(!ps5lm::kv_type_supported(mgr, "q8_0") && !ps5lm::kv_type_supported(mgr, "q8_0/q4_0") &&
               !ps5lm::kv_type_supported(mgr, "q4_0") && ps5lm::kv_type_supported(mgr, "f16"));
        const ps5lm::Plan pgr = ps5lm::plan_model(mgr, 11.38, 32768, "q8_0/q4_0", ps5lm::kPromptUbatch, "off");
        assert(pgr.fits && pgr.ctx >= 16384 && pgr.kv_type == "f16" &&
               has_args(pgr, "-ctk", "f16") && has_args(pgr, "-ctv", "f16"));

        // head % 32 != 0 (e.g. SWA key_length_swa = 80 on Gemma 4):
        Gguf g4_bad_head;
        g4_bad_head.kv("general.architecture", "gemma4").kv("gemma4.block_count", 10u)
            .kv("gemma4.attention.head_count", 16u).kv("gemma4.attention.head_count_kv", 4u)
            .kv("gemma4.embedding_length", 2048u).kv("gemma4.attention.key_length", 256u)
            .kv("gemma4.attention.value_length", 256u).kv("gemma4.attention.key_length_swa", 80u)
            .kv("gemma4.attention.value_length_swa", 80u).kv("gemma4.attention.sliding_window", 512u)
            .kv("gemma4.attention.sliding_window_pattern", std::vector<bool>{ true, true, false, true, true, false, true, true, false, false });
        const ps5lm::ModelInfo mg4b = ps5lm::read_model_header("gemma4-bad.gguf", g4_bad_head.bytes(), 4ull << 30);
        assert(mg4b.ok && mg4b.has_unaligned_kv_head);
        assert(!ps5lm::kv_type_supported(mg4b, "q8_0") && !ps5lm::kv_type_supported(mg4b, "q8_0/q4_0") &&
               !ps5lm::kv_type_supported(mg4b, "q4_0") && ps5lm::kv_type_supported(mg4b, "f16"));
        const ps5lm::Plan pg4b = ps5lm::plan_model(mg4b, 11.38, 32768, "q4_0");
        assert(pg4b.fits && pg4b.kv_type == "f16" && pg4b.ctx == 32768);

        // Pure-recurrent Mamba & RWKV7: n_kv_layers() == 0, forbids q8_0/q4_0, kv_bytes == 0, wkv/ssm state exact:
        Gguf mamba;
        mamba.kv("general.architecture", "mamba").kv("mamba.block_count", 48u)
            .kv("mamba.embedding_length", 2560u).kv("mamba.ssm.inner_size", 5120u)
            .kv("mamba.ssm.state_size", 16u).kv("mamba.ssm.group_count", 1u).kv("mamba.ssm.conv_kernel", 4u)
            .kv("mamba.context_length", 131072u);
        const ps5lm::ModelInfo mmb = ps5lm::read_model_header("mamba.gguf", mamba.bytes(), 2ull << 30);
        assert(mmb.ok && mmb.n_kv_layers() == 0 && ps5lm::kv_bytes_per_token(mmb, "f16") == 0.0);
        assert(!ps5lm::kv_type_supported(mmb, "q8_0/q4_0"));
        const ps5lm::Plan pmb = ps5lm::plan_model(mmb, 11.38, 131072, "auto");
        assert(pmb.fits && pmb.ctx == 131072 && pmb.kv_type == "f16");
        assert(ps5lm::fa_scratch_bytes(mmb, "q8_0", 131072, 64) == 0 && pmb.scratch_bytes == 0);

        Gguf rwkv;
        rwkv.kv("general.architecture", "rwkv7").kv("rwkv7.block_count", 32u)
            .kv("rwkv7.embedding_length", 2048u).kv("rwkv7.wkv.head_size", 64u);
        const ps5lm::ModelInfo mrw = ps5lm::read_model_header("rwkv7.gguf", rwkv.bytes(), 2ull << 30);
        assert(mrw.ok && mrw.n_kv_layers() == 0 && mrw.state_bytes == 32ull * (2 * 2048 + 2048 * 64) * 4);

        // 6. Architecture coverage (Gemma 2/3/3n/4, gpt-oss, LFM2, recurrent_layers, qwen4exp compact_kpool, KDA, NextN clamp):
        Gguf gemma2;
        gemma2.kv("general.architecture", "gemma2").kv("gemma2.block_count", 42u)
            .kv("gemma2.attention.head_count", 16u).kv("gemma2.attention.head_count_kv", 8u)
            .kv("gemma2.embedding_length", 3584u).kv("gemma2.attention.key_length", 256u)
            .kv("gemma2.attention.value_length", 256u);
        const ps5lm::ModelInfo mg2 = ps5lm::read_model_header("gemma2.gguf", gemma2.bytes(), 4ull << 30);
        assert(mg2.ok && mg2.n_kv_layers() == 42 && mg2.n_swa_layers == 21 && mg2.swa_window == 4096);

        Gguf gemma4;
        std::vector<bool> g4_swa(42, true);
        for (int i : { 5, 11, 17, 23, 29, 35, 41 }) {
            g4_swa[i] = false;
        }
        gemma4.kv("general.architecture", "gemma4").kv("gemma4.block_count", 42u)
            .kv("gemma4.attention.head_count", 16u).kv("gemma4.attention.head_count_kv", 8u)
            .kv("gemma4.embedding_length", 3840u).kv("gemma4.attention.key_length", 512u)
            .kv("gemma4.attention.value_length", 512u).kv("gemma4.attention.key_length_swa", 256u)
            .kv("gemma4.attention.value_length_swa", 256u).kv("gemma4.attention.shared_kv_layers", 12u)
            .kv("gemma4.attention.sliding_window", 1024u).kv("gemma4.attention.sliding_window_pattern", g4_swa);
        const ps5lm::ModelInfo mg4 = ps5lm::read_model_header("gemma4.gguf", gemma4.bytes(), 5ull << 30);
        assert(mg4.ok && mg4.n_kv_layers() == 30 && mg4.n_swa_layers == 25 &&
               mg4.full_kv_k_elems == 5.0 * 8.0 * 512.0 && mg4.swa_kv_k_elems == 25.0 * 8.0 * 256.0);
        // Gemma 4 distinct full (512/512) vs SWA (256/256) layer dims: FA scratch sizes from full layer.
        assert(ps5lm::fa_scratch_bytes(mg4, "q8_0", 16384, 64) == 8ull * (512ull + 512ull) * 16384ull * 2ull);

        Gguf lfm2;
        lfm2.kv("general.architecture", "lfm2").kv("lfm2.block_count", 16u)
            .kv("lfm2.attention.head_count", 32u)
            .kv("lfm2.attention.head_count_kv", std::vector<uint32_t>{ 0, 0, 8, 0, 0, 8, 0, 0, 8, 0, 0, 8, 0, 0, 8, 0 })
            .kv("lfm2.embedding_length", 2048u).kv("lfm2.shortconv.l_cache", 3u)
            .kv("lfm2.attention.sliding_window", 1024u);
        const ps5lm::ModelInfo mlfm = ps5lm::read_model_header("lfm2.gguf", lfm2.bytes(), 1ull << 30);
        assert(mlfm.ok && mlfm.n_kv_layers() == 5 && mlfm.n_swa_layers == 5 &&
               mlfm.state_bytes == 11ull * 2048ull * 2ull * 4ull);
        // SWA-only model (LFM2): FA scratch uses swa_tokens_for(ctx, ub), not full ctx.
        const ps5lm::Plan plfm = ps5lm::plan_model(mlfm, 11.38, 65536, "q8_0", ps5lm::kPromptUbatch);
        assert(plfm.fits && plfm.ctx == 65536);
        const uint32_t lfm_swa_toks = (1024u + 64u + 255u) / 256u * 256u;  // 1280
        assert(plfm.scratch_bytes == ps5lm::fa_scratch_bytes(mlfm, "q8_0", lfm_swa_toks, 64));
        assert(plfm.scratch_bytes == 8ull * (64ull + 64ull) * lfm_swa_toks * 2ull);
        // SWA-only model with distinct SWA head dims (256 vs full 512) uses SWA layer dims for scratch.
        Gguf swa_only_dim;
        swa_only_dim.kv("general.architecture", "lfm2").kv("lfm2.block_count", 4u)
            .kv("lfm2.attention.head_count", 16u).kv("lfm2.attention.head_count_kv", 4u)
            .kv("lfm2.embedding_length", 2048u).kv("lfm2.attention.key_length", 512u)
            .kv("lfm2.attention.value_length", 512u).kv("lfm2.attention.key_length_swa", 256u)
            .kv("lfm2.attention.value_length_swa", 256u).kv("lfm2.attention.sliding_window", 1024u);
        const ps5lm::ModelInfo mswad = ps5lm::read_model_header("swa-dim.gguf", swa_only_dim.bytes(), 1ull << 30);
        assert(mswad.ok && mswad.n_kv_layers() == 4 && mswad.n_swa_layers == 4);
        assert(ps5lm::fa_scratch_bytes(mswad, "q8_0", 1280, 64) == 4ull * (256ull + 256ull) * 1280ull * 2ull);

        Gguf q4exp;
        q4exp.kv("general.architecture", "qwen4exp").kv("qwen4exp.block_count", 65u).kv("qwen4exp.nextn_predict_layers", 1u)
            .kv("qwen4exp.full_attention_interval", 4u).kv("qwen4exp.attention.head_count", 24u)
            .kv("qwen4exp.attention.head_count_kv", 4u).kv("qwen4exp.embedding_length", 5120u)
            .kv("qwen4exp.attention.key_length", 256u).kv("qwen4exp.attention.value_length", 256u)
            .kv("qwen4exp.attention.indexer.head_count", 4u).kv("qwen4exp.attention.indexer.key_length", 64u)
            .kv("qwen4exp.attention.indexer.top_k", 2048u).kv("qwen4exp.attention.compress_ratios", 4u)
            .kv("qwen4exp.ssm.inner_size", 4096u).kv("qwen4exp.ssm.state_size", 128u);
        const ps5lm::ModelInfo mq4e = ps5lm::read_model_header("qwen4exp.gguf", q4exp.bytes(), 7ull << 30);
        assert(mq4e.ok && mq4e.n_layer == 64 && mq4e.n_kv_layers() == 16 &&
               mq4e.idx_kpool == 4 && mq4e.idx_dim == 64 && mq4e.idx_compact_layers == 16);
        const ps5lm::Plan pq4e = ps5lm::plan_model(mq4e, 11.38, 65536, "q8_0", ps5lm::kPromptUbatch, "off");
        assert(pq4e.fits && pq4e.ctx == 65536);
        const double expected_kv_64k_q8 =
            (16.0 * 4.0 * 512.0 * 65536.0 + 16.0 * 64.0 * (4096.0 + 65536.0 / 4.0 + 1.0 + 512.0)) *
            (34.0 / 32.0) / 1073741824.0;
        assert(std::fabs(pq4e.kv_gib - expected_kv_64k_q8) < 1e-6);

        // NextN clamping on sliding_window_pattern + scalar sliding_window_pattern + attention.recurrent_layers:
        Gguf nextn_swa;
        std::vector<bool> ns_pat(34, true);
        nextn_swa.kv("general.architecture", "qwen35").kv("qwen35.block_count", 34u).kv("qwen35.nextn_predict_layers", 2u)
            .kv("qwen35.attention.head_count", 16u).kv("qwen35.attention.head_count_kv", 4u)
            .kv("qwen35.embedding_length", 2048u).kv("qwen35.attention.sliding_window", 512u)
            .kv("qwen35.attention.sliding_window_pattern", ns_pat)
            .kv("qwen35.attention.recurrent_layers", std::vector<bool>(34, false));
        const ps5lm::ModelInfo mns = ps5lm::read_model_header("nextn-swa.gguf", nextn_swa.bytes(), 2ull << 30);
        assert(mns.ok && mns.n_layer == 32 && mns.n_swa_layers == 32);

        Gguf scalar_swa;
        scalar_swa.kv("general.architecture", "spark2_5").kv("spark2_5.block_count", 36u)
            .kv("spark2_5.attention.head_count", 16u).kv("spark2_5.attention.head_count_kv", 4u)
            .kv("spark2_5.embedding_length", 2560u).kv("spark2_5.attention.sliding_window", 512u)
            .kv("spark2_5.attention.sliding_window_pattern", 4u);
        const ps5lm::ModelInfo mss = ps5lm::read_model_header("scalar-swa.gguf", scalar_swa.bytes(), 4ull << 30);
        assert(mss.ok && mss.n_swa_layers == 27 && mss.n_kv_layers() == 36);

        // KDA state size & underflow guards (block_count <= nextn, conv_kernel == 0, unknown GGUF scalar type):
        Gguf kda_g;
        kda_g.kv("general.architecture", "kimi-linear").kv("kimi-linear.block_count", 20u)
            .kv("kimi-linear.attention.head_count", 32u).kv("kimi-linear.attention.head_count_kv", 4u)
            .kv("kimi-linear.embedding_length", 4096u).kv("kimi-linear.kda.head_dim", 128u)
            .kv("kimi-linear.ssm.conv_kernel", 4u)
            .kv("kimi-linear.attention.recurrent_layers", std::vector<bool>(20, true));
        const ps5lm::ModelInfo mkda = ps5lm::read_model_header("kimi.gguf", kda_g.bytes(), 2ull << 30);
        assert(mkda.ok && mkda.n_kv_layers() == 0 &&
               mkda.state_bytes == 20ull * (3ull * 3ull * 32ull * 128ull + 128ull * 128ull * 32ull) * 4ull);

        Gguf bad_nextn;
        bad_nextn.kv("general.architecture", "qwen35").kv("qwen35.block_count", 4u).kv("qwen35.nextn_predict_layers", 4u);
        assert(!ps5lm::read_model_header("bad-nextn.gguf", bad_nextn.bytes(), 1ull << 30).ok);

        Gguf zero_conv;
        zero_conv.kv("general.architecture", "mamba").kv("mamba.block_count", 12u)
            .kv("mamba.ssm.inner_size", 1024u).kv("mamba.ssm.state_size", 16u).kv("mamba.ssm.conv_kernel", 0u);
        const ps5lm::ModelInfo mzc = ps5lm::read_model_header("zero-conv.gguf", zero_conv.bytes(), 1ull << 30);
        assert(mzc.ok && mzc.state_bytes == 12ull * 1024ull * 16ull * 4ull);

        Gguf bad_type;
        bad_type.kv_raw("general.bad", 99u, std::string(4, '\0')).kv("general.architecture", "llama").kv("llama.block_count", 32u);
        assert(!ps5lm::read_model_header("bad-type.gguf", bad_type.bytes(), 1ull << 30).ok);

        // 7. 64-bit Reader::skip() over a > 4 GiB sparse GGUF file:
        {
            char dir[] = "/tmp/model_plan_skip64.XXXXXX";
            assert(mkdtemp(dir));
            const std::string fpath = std::string(dir) + "/huge.gguf";
            const int fd = open(fpath.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
            assert(fd >= 0);
            Gguf huge;
            huge.kv("general.architecture", "llama").kv("llama.block_count", 32u)
                .kv("llama.attention.head_count", 32u).kv("llama.attention.head_count_kv", 8u)
                .kv("llama.embedding_length", 4096u);
            // Append an array entry spanning > 4 GiB sparse payload, followed by trailing context_length key!
            const uint64_t skip_elems = (1ull << 30) + 1024ull;  // uint32 -> 4 GiB + 4 KiB
            Gguf tail;
            tail.kv("llama.context_length", 131072u);
            const std::string arr_hdr = Gguf::str("tokenizer.big") + Gguf::raw<uint32_t>(9) +
                                        Gguf::raw<uint32_t>(4) + Gguf::raw<uint64_t>(skip_elems);
            const std::string head_bytes = "GGUF" + Gguf::raw<uint32_t>(3) + Gguf::raw<uint64_t>(0) +
                                           Gguf::raw<uint64_t>(huge.n + 2) + huge.kvs + arr_hdr;
            assert(write(fd, head_bytes.data(), head_bytes.size()) == (ssize_t) head_bytes.size());
            const off_t tail_off = (off_t) (head_bytes.size() + skip_elems * 4ull);
            assert(lseek(fd, tail_off, SEEK_SET) == tail_off);
            assert(write(fd, tail.kvs.data(), tail.kvs.size()) == (ssize_t) tail.kvs.size());
            close(fd);
            const ps5lm::ModelInfo mh = ps5lm::read_model_info(fpath);
            unlink(fpath.c_str());
            rmdir(dir);
            assert(mh.ok && mh.n_ctx_train == 131072 && mh.file_bytes > (4ull << 30));
        }

        // 8. Causal vision -ub 256 -> 128 tight compaction:
        // Qwen3-VL with ff=17408 at tight budget rescues 8k by dropping -ub 256 -> 128 while preserving -b 1280 & image cap.
        Gguf qvl;
        qvl.kv("general.architecture", "qwen35").kv("qwen35.block_count", 32u)
            .kv("qwen35.attention.head_count", 16u).kv("qwen35.attention.head_count_kv", 4u)
            .kv("qwen35.embedding_length", 4096u).kv("qwen35.feed_forward_length", 17408u)
            .kv("qwen35.context_length", 32768u);
        ps5lm::ModelInfo mvl = ps5lm::read_model_header("qwen35-vl.gguf", qvl.bytes(), 8ull << 30);
        mvl.mmproj = "/tmp/mmproj-qwen35-vl.gguf";
        mvl.mmproj_bytes = 512ull << 20;
        mvl.projector_type = "qwen3vl_merger";
        const ps5lm::Plan vl_base = ps5lm::plan_model(mvl, 20.0, 8192, "q8_0", ps5lm::kPromptUbatchAuto, "off");
        assert(vl_base.fits && vl_base.ctx == 8192 && vl_base.ubatch == 256);
        const ps5lm::Plan vl_tight_off = ps5lm::plan_model(mvl, vl_base.total_gib - 0.04, 8192, "q8_0", ps5lm::kPromptUbatchAuto, "off");
        assert(vl_tight_off.fits && vl_tight_off.ctx == 4096);
        const ps5lm::Plan vl_tight_auto = ps5lm::plan_model(mvl, vl_base.total_gib - 0.04, 8192, "q8_0", ps5lm::kPromptUbatchAuto, "auto", 4096);
        assert(vl_tight_auto.fits && vl_tight_auto.ctx == 8192 && vl_tight_auto.ubatch == 128 &&
               has_args(vl_tight_auto, "-ub", "128") && has_args(vl_tight_auto, "-b", "1280") &&
               has_args(vl_tight_auto, "--image-max-tokens", "1280") &&
               vl_tight_auto.why.find("ub 128") != std::string::npos);

        // 9. Local split GGUF sibling shard summing & completeness in read_model_info() / plan_model():
        {
            char dir[] = "/tmp/model_plan_split.XXXXXX";
            assert(mkdtemp(dir));
            const std::string at = dir;
            Gguf sg;
            sg.kv("general.architecture", "llama").kv("llama.block_count", 32u)
                .kv("llama.attention.head_count", 32u).kv("llama.attention.head_count_kv", 8u)
                .kv("llama.embedding_length", 4096u).kv("llama.context_length", 32768u);
            const std::string hdr = sg.bytes();
            const std::string s1  = at + "/Qwen4-Split-00001-of-00002.gguf";
            const std::string s2  = at + "/Qwen4-Split-00002-OF-00002.GGUF";
            const std::string bad = at + "/-of-00002.gguf";
            {
                std::ofstream f1(s1, std::ios::binary);
                f1 << hdr << std::string(4096, '\0');
            }
            {
                std::ofstream f2(s2, std::ios::binary);
                f2 << std::string(8192, '\0');
            }
            {
                std::ofstream fb(bad, std::ios::binary);
                fb << hdr;
            }
            const auto found = ps5lm::find_models({ at });
            // Shard 2 (-OF-00002.GGUF) is skipped; shard 1 and degenerate -of-00002.gguf are listed cleanly.
            assert(found.size() == 2);
            const ps5lm::ModelInfo ms = ps5lm::read_model_info(s1);
            assert(ms.ok && ms.file_bytes == hdr.size() + 4096u + 8192u &&
                   ms.split_parts_found == 2 && ms.split_parts_total == 2 && !ms.is_split_incomplete());
            assert(ps5lm::plan_model(ms, budget).fits);
            const ps5lm::ModelInfo mb = ps5lm::read_model_info(bad);
            assert(mb.ok && mb.file_bytes == hdr.size() &&
                   mb.split_parts_found == 0 && mb.split_parts_total == 0 && !mb.is_split_incomplete());
            assert(ps5lm::plan_model(mb, budget).fits);

            // Missing trailing shard (00001 of 00002 only): detected as incomplete, plan refuses to fit/load.
            unlink(s2.c_str());
            const ps5lm::ModelInfo ms_trail = ps5lm::read_model_info(s1);
            assert(ms_trail.ok && ms_trail.file_bytes == hdr.size() + 4096u &&
                   ms_trail.split_parts_found == 1 && ms_trail.split_parts_total == 2 && ms_trail.is_split_incomplete());
            const ps5lm::Plan p_trail = ps5lm::plan_model(ms_trail, 20.0);
            assert(!p_trail.fits && p_trail.args.empty() &&
                   p_trail.why.find("incomplete split model (1 of 2 shards)") != std::string::npos);

            unlink(s1.c_str());
            unlink(bad.c_str());

            // 9b. Complete 3-shard split model -> split_parts_found == 3, split_parts_total == 3, fits == true.
            const std::string t1 = at + "/Tri-Model-00001-of-00003.gguf";
            const std::string t2 = at + "/Tri-Model-00002-of-00003.gguf";
            const std::string t3 = at + "/Tri-Model-00003-of-00003.gguf";
            {
                std::ofstream f(t1, std::ios::binary);
                f << hdr << std::string(1000, '\0');
            }
            {
                std::ofstream f(t2, std::ios::binary);
                f << std::string(2000, '\0');
            }
            {
                std::ofstream f(t3, std::ios::binary);
                f << std::string(3000, '\0');
            }
            const ps5lm::ModelInfo mt_full = ps5lm::read_model_info(t1);
            assert(mt_full.ok && mt_full.file_bytes == hdr.size() + 6000u &&
                   mt_full.split_parts_found == 3 && mt_full.split_parts_total == 3 && !mt_full.is_split_incomplete());
            assert(ps5lm::plan_model(mt_full, budget).fits);

            // 9c. Missing middle shard (00001 and 00003 of 00003; 00002 missing) -> incomplete (2 of 3), fits == false.
            unlink(t2.c_str());
            const ps5lm::ModelInfo mt_mid = ps5lm::read_model_info(t1);
            assert(mt_mid.ok && mt_mid.file_bytes == hdr.size() + 1000u + 3000u &&
                   mt_mid.split_parts_found == 2 && mt_mid.split_parts_total == 3 && mt_mid.is_split_incomplete());
            const ps5lm::Plan p_mid = ps5lm::plan_model(mt_mid, 20.0);
            assert(!p_mid.fits && p_mid.args.empty() &&
                   p_mid.why.find("incomplete split model (2 of 3 shards)") != std::string::npos);

            // 9d. Duplicate case-variant shard, stray mismatched total, other prefix, and 0-byte middle shard
            // must NEVER make an incomplete 3-shard set look complete or distort shard 1 size.
            const std::string dup1   = at + "/tri-model-00001-OF-00003.GGUF";
            const std::string stray4 = at + "/Tri-Model-00002-of-00004.gguf";
            const std::string other  = at + "/Other-Model-00002-of-00003.gguf";
            const std::string empty2 = at + "/Tri-Model-00002-of-00003.gguf";
            {
                std::ofstream f(dup1, std::ios::binary);
                f << std::string(99999, '\0');
            }
            {
                std::ofstream f(stray4, std::ios::binary);
                f << std::string(5000, '\0');
            }
            {
                std::ofstream f(other, std::ios::binary);
                f << std::string(5000, '\0');
            }
            {
                std::ofstream f(empty2, std::ios::binary);  // 0 bytes
            }
            const ps5lm::ModelInfo mt_noise = ps5lm::read_model_info(t1);
            assert(mt_noise.ok && mt_noise.file_bytes == hdr.size() + 1000u + 3000u &&
                   mt_noise.split_parts_found == 2 && mt_noise.split_parts_total == 3 && mt_noise.is_split_incomplete());
            const ps5lm::Plan p_noise = ps5lm::plan_model(mt_noise, 20.0);
            assert(!p_noise.fits && p_noise.args.empty() &&
                   p_noise.why.find("2 of 3") != std::string::npos);

            unlink(t1.c_str());
            unlink(t3.c_str());
            unlink(dup1.c_str());
            unlink(stray4.c_str());
            unlink(other.c_str());
            unlink(empty2.c_str());
            rmdir(dir);
        }

        // 10. Arch metadata & guard fixes:
        // 10a. lfm2moe is full-attention (SWA_TYPE_NONE), never misclassified as SWA even if sliding_window is present.
        Gguf lfm2m;
        lfm2m.kv("general.architecture", "lfm2moe").kv("lfm2moe.block_count", 16u)
            .kv("lfm2moe.attention.head_count", 32u)
            .kv("lfm2moe.attention.head_count_kv", std::vector<uint32_t>{ 0, 0, 8, 0, 0, 8, 0, 0, 8, 0, 0, 8, 0, 0, 8, 0 })
            .kv("lfm2moe.embedding_length", 2048u).kv("lfm2moe.shortconv.l_cache", 3u)
            .kv("lfm2moe.attention.sliding_window", 1024u);
        const ps5lm::ModelInfo mlfm2m = ps5lm::read_model_header("lfm2moe.gguf", lfm2m.bytes(), 2ull << 30);
        assert(mlfm2m.ok && mlfm2m.n_kv_layers() == 5 && mlfm2m.n_swa_layers == 0 && mlfm2m.swa_window == 0);

        // 10b. zaya1 and minimax-01 recurrent state_bytes match llama-hparams.cpp:224-269.
        Gguf zaya;
        zaya.kv("general.architecture", "zaya1").kv("zaya1.block_count", 40u)
            .kv("zaya1.attention.head_count", 16u).kv("zaya1.attention.head_count_kv", 2u)
            .kv("zaya1.embedding_length", 2048u).kv("zaya1.attention.key_length", 128u)
            .kv("zaya1.attention.value_length", 128u).kv("zaya1.ssm.conv_kernel", 2u);
        const ps5lm::ModelInfo mzaya = ps5lm::read_model_header("zaya1.gguf", zaya.bytes(), 4ull << 30);
        assert(mzaya.ok && mzaya.n_kv_layers() == 40 &&
               mzaya.state_bytes == 40ull * (2ull * 1ull * (16ull + 2ull) * 128ull + (2ull * 128ull) / 2ull) * 4ull);

        Gguf mm01;
        mm01.kv("general.architecture", "minimax-01").kv("minimax-01.block_count", 80u)
            .kv("minimax-01.attention.head_count", 64u).kv("minimax-01.attention.head_count_kv", 8u)
            .kv("minimax-01.embedding_length", 8192u).kv("minimax-01.attention.key_length", 128u)
            .kv("minimax-01.attention.value_length", 128u);
        const ps5lm::ModelInfo mmm01 = ps5lm::read_model_header("minimax-01.gguf", mm01.bytes(), 4ull << 30);
        assert(mmm01.ok && mmm01.full_attn_every == 8 && mmm01.n_kv_layers() == 10 &&
               mmm01.state_bytes == 70ull * 128ull * 128ull * 64ull * 4ull);

        // 10c. idx_dim % 32 != 0 sets has_unaligned_kv_head (forces f16).
        Gguf q4_bad_idx;
        q4_bad_idx.kv("general.architecture", "qwen4exp").kv("qwen4exp.block_count", 16u)
            .kv("qwen4exp.attention.head_count", 16u).kv("qwen4exp.attention.head_count_kv", 4u)
            .kv("qwen4exp.embedding_length", 2048u).kv("qwen4exp.attention.key_length", 128u)
            .kv("qwen4exp.attention.value_length", 128u)
            .kv("qwen4exp.attention.indexer.key_length", 48u).kv("qwen4exp.attention.compress_ratios", 4u);
        const ps5lm::ModelInfo mq4bi = ps5lm::read_model_header("q4-bad-idx.gguf", q4_bad_idx.bytes(), 2ull << 30);
        assert(mq4bi.ok && mq4bi.has_unaligned_kv_head && !ps5lm::kv_type_supported(mq4bi, "q8_0") &&
               ps5lm::kv_type_supported(mq4bi, "f16"));

        // 10d. glm5-next / kimi-k3 / kimi-k31 fall back missing attention.value_length to attention.kv_lora_rank.
        Gguf glm5n;
        glm5n.kv("general.architecture", "glm5-next").kv("glm5-next.block_count", 8u)
            .kv("glm5-next.attention.head_count", 32u)
            .kv("glm5-next.attention.head_count_kv", std::vector<uint32_t>{ 0, 1, 0, 1, 0, 1, 0, 1 })
            .kv("glm5-next.embedding_length", 5120u).kv("glm5-next.attention.key_length", 576u)
            .kv("glm5-next.attention.key_length_mla", 576u).kv("glm5-next.attention.value_length_mla", 512u)
            .kv("glm5-next.attention.kv_lora_rank", 512u)
            .kv("glm5-next.attention.indexer.key_length", 128u).kv("glm5-next.attention.indexer.top_k", 2048u);
        const ps5lm::ModelInfo mglm5 = ps5lm::read_model_header("glm5-next.gguf", glm5n.bytes(), 4ull << 30);
        assert(mglm5.ok && mglm5.value_length == 512 && !mglm5.has_unaligned_kv_head &&
               ps5lm::kv_type_supported(mglm5, "q8_0"));

        // 10e. t5 rejects quantized V cache and keeps f16.
        Gguf t5;
        t5.kv("general.architecture", "t5").kv("t5.block_count", 12u)
            .kv("t5.attention.head_count", 12u).kv("t5.attention.head_count_kv", 12u)
            .kv("t5.embedding_length", 768u).kv("t5.attention.key_length", 64u)
            .kv("t5.attention.value_length", 64u).kv("t5.context_length", 16384u);
        const ps5lm::ModelInfo mt5 = ps5lm::read_model_header("t5.gguf", t5.bytes(), 1ull << 30);
        assert(mt5.ok && !ps5lm::kv_type_supported(mt5, "q8_0") && !ps5lm::kv_type_supported(mt5, "q8_0/q4_0") &&
               !ps5lm::kv_type_supported(mt5, "q4_0") && ps5lm::kv_type_supported(mt5, "f16"));

        // 10f. qwen35 / qwen35moe / qwen3next / qwen4exp default full_attention_interval = 4 when omitted.
        assert(c.full_attn_every == 4 && c.n_kv_layers() == 8);
        assert(mq4bi.full_attn_every == 4 && mq4bi.n_kv_layers() == 4);

        // 10g. Negative signed ints (I8/I16/I32/I64) in GGUF metadata clamp to 0 in read_int().
        Gguf neg;
        const int8_t  n8  = -5;
        const int16_t n16 = -100;
        const int32_t n32 = -1;
        const int64_t n64 = -42;
        neg.kv("general.architecture", "llama").kv("llama.block_count", 32u)
            .kv("llama.attention.head_count", 32u).kv("llama.attention.head_count_kv", 8u)
            .kv("llama.embedding_length", 4096u)
            .kv_raw("llama.attention.sliding_window", 5u, Gguf::raw(n32))  // I32 = -1 -> 0
            .kv_raw("llama.feed_forward_length", 11u, Gguf::raw(n64))      // I64 = -42 -> 0
            .kv_raw("llama.expert_count", 3u, Gguf::raw(n16))              // I16 = -100 -> 0
            .kv_raw("llama.nextn_predict_layers", 1u, Gguf::raw(n8));      // I8 = -5 -> 0
        const ps5lm::ModelInfo mneg = ps5lm::read_model_header("neg.gguf", neg.bytes(), 2ull << 30);
        assert(mneg.ok && mneg.n_layer == 32 && mneg.swa_window == 0 && mneg.n_ff == 0 && mneg.n_expert == 0);
    }

    // Disk cache spillover modes: "off" matches main, "on" always adds flags for chat models
    // (never decision models or zero limit), "auto" triggers only when headroom < 0.75 GiB.
    {
        const ps5lm::Plan p_default = ps5lm::plan_model(c, budget);
        const ps5lm::Plan p_off     = ps5lm::plan_model(c, budget, 65536, nullptr, ps5lm::kPromptUbatchAuto, "off", 4096, "/data/PS5LM/cache/prompts");
        assert(p_off.args == p_default.args && p_off.why == p_default.why);
        assert(std::find(p_off.args.begin(), p_off.args.end(), "--cache-disk") == p_off.args.end());

        const ps5lm::Plan p_on = ps5lm::plan_model(c, budget, 65536, nullptr, ps5lm::kPromptUbatch, "on", 8192, "/data/PS5LM/cache/prompts");
        assert(has_args(p_on, "--cache-disk", "/data/PS5LM/cache/prompts"));
        assert(has_args(p_on, "--cache-disk-mib", "8192"));
        assert(p_on.why.find(" + disk") != std::string::npos);

        const ps5lm::Plan p_zero = ps5lm::plan_model(c, budget, 65536, nullptr, ps5lm::kPromptUbatch, "on", 0, "/data/PS5LM/cache/prompts");
        assert(std::find(p_zero.args.begin(), p_zero.args.end(), "--cache-disk") == p_zero.args.end());
        const ps5lm::Plan p_nodir = ps5lm::plan_model(c, budget, 65536, nullptr, ps5lm::kPromptUbatch, "on", 4096, "");
        assert(std::find(p_nodir.args.begin(), p_nodir.args.end(), "--cache-disk") == p_nodir.args.end());

        const ps5lm::Plan dp_on = ps5lm::plan_model(d, budget, 65536, nullptr, ps5lm::kPromptUbatch, "on", 4096, "/data/PS5LM/cache/prompts");
        assert(std::find(dp_on.args.begin(), dp_on.args.end(), "--cache-disk") == dp_on.args.end());

        const ps5lm::Plan p_auto_loose = ps5lm::plan_model(c, budget, 65536, nullptr, ps5lm::kPromptUbatch, "auto", 4096, "/data/PS5LM/cache/prompts");
        assert(budget - p_auto_loose.total_gib >= 0.75);
        assert(std::find(p_auto_loose.args.begin(), p_auto_loose.args.end(), "--cache-disk") == p_auto_loose.args.end());

        const double tight_budget = p_auto_loose.total_gib + 0.30;
        const ps5lm::Plan p_auto_tight = ps5lm::plan_model(c, tight_budget, 65536, nullptr, ps5lm::kPromptUbatch, "auto", 4096, "/data/PS5LM/cache/prompts");
        assert(p_auto_tight.fits && (tight_budget - p_auto_tight.total_gib) < 0.75);
        assert(has_args(p_auto_tight, "--cache-disk", "/data/PS5LM/cache/prompts"));
        assert(has_args(p_auto_tight, "--cache-disk-mib", "4096"));
        assert(has_args(p_auto_tight, "-cram", "0"));
        assert(has_args(p_auto_tight, "--cache-disk-presave-ms", "3000"));

        // Off mode stays 100% identical to main: -cram 0 and no presave flag.
        assert(has_args(p_off, "-cram", "0"));
        assert(no_arg(p_off, "--cache-disk-presave-ms"));
        assert(has_args(p_auto_loose, "-cram", "0"));
        assert(no_arg(p_auto_loose, "--cache-disk-presave-ms"));
        assert(has_args(dp_on, "-cram", "0"));
        assert(no_arg(dp_on, "--cache-disk-presave-ms"));
    }

    // Tight Memory-First Tier-1 headroom-gated GDDR6 RAM cache (-cram) & overflow idle pre-save (--cache-disk-presave-ms):
    // - 2B / 9B / 14B-A3B (text-only, headroom >= 1.75 GiB): bounded -cram in [256, 512] MiB (64 MiB step,
    //   hard-capped at 512 MiB), always preserving >= 1.50 GiB untouched for GPU/-ub/FA, plus presave 3000 for overflow slots.
    // - 18B / 27B (headroom < 1.75 GiB): -cram 0 + --cache-disk-presave-ms 3000.
    // - Vision models (!mmproj.empty()): NEVER -cram > 0 even with ample headroom -> -cram 0 + presave 3000.
    {
        auto make_hybrid = [](const char * name, uint64_t bytes, uint32_t layers, uint64_t state_bytes) {
            ps5lm::ModelInfo m;
            m.ok              = true;
            m.path            = std::string("/data/PS5LM/models/") + name;
            m.file_name       = name;
            m.name            = name;
            m.arch            = "qwen35";
            m.file_bytes      = bytes;
            m.n_layer         = layers;
            m.full_attn_every = 4;
            m.n_head_kv       = 4;
            m.key_length      = 256;
            m.value_length    = 256;
            m.state_bytes     = state_bytes;
            m.n_ctx_train     = 262144;
            return m;
        };

        // 2B (~2.0 GiB weights, ample headroom ~8.0 GiB) -> hard-capped at -cram 512 + overflow presave 3000.
        const auto m2b = make_hybrid("Qwen3.5-2B-Q8_0.gguf", 2ull << 30, 24, 32ull << 20);
        const ps5lm::Plan p2b_off = ps5lm::plan_model(m2b, budget, 65536, nullptr, ps5lm::kPromptUbatchAuto, "off");
        assert(p2b_off.args == ps5lm::plan_model(m2b, budget).args);
        assert(has_args(p2b_off, "-cram", "0") && no_arg(p2b_off, "--cache-disk-presave-ms"));
        const ps5lm::Plan p2b_on = ps5lm::plan_model(m2b, budget, 65536, nullptr, ps5lm::kPromptUbatch, "on", 4096, "/data/PS5LM/cache/prompts");
        const double h2b = budget - p2b_on.total_gib;
        assert(p2b_on.fits && h2b >= 5.0);
        assert(get_arg_u32(p2b_on, "-cram") == 512u);
        assert(h2b - (512.0 / 1024.0) >= 1.50);
        assert(has_args(p2b_on, "--cache-disk-presave-ms", "3000"));

        // 9B (~5.2 GiB weights, headroom ~4.0 GiB) -> bounded 64-MiB-aligned -cram in [256, 512] + presave 3000.
        const auto m9b = make_hybrid("Qwen3.5-9B-Q4_K_M.gguf", 5583457484ull, 32, 80ull << 20);
        const ps5lm::Plan p9b_on = ps5lm::plan_model(m9b, budget, 65536, nullptr, ps5lm::kPromptUbatch, "on", 4096, "/data/PS5LM/cache/prompts");
        const double h9b = budget - p9b_on.total_gib;
        const uint32_t cram9b = get_arg_u32(p9b_on, "-cram");
        assert(p9b_on.fits && h9b >= 1.75);
        assert(cram9b == 512u && (cram9b % 64u) == 0u);
        assert(h9b - (cram9b / 1024.0) >= 1.50);
        assert(has_args(p9b_on, "--cache-disk-presave-ms", "3000"));

        // 14B-A3B (~7.6 GiB weights, headroom ~1.9 GiB) -> bounded -cram in [256, 512], leaves >= 1.50 GiB free + presave 3000.
        const auto m14b = make_hybrid("Qwen3.5-14B-A3B-Q4_K_M.gguf", 8160437862ull, 40, 100ull << 20);
        const ps5lm::Plan p14b_on = ps5lm::plan_model(m14b, budget, 32768, nullptr, ps5lm::kPromptUbatch, "on", 4096, "/data/PS5LM/cache/prompts");
        const double h14b = budget - p14b_on.total_gib;
        const uint32_t cram14b = get_arg_u32(p14b_on, "-cram");
        assert(p14b_on.fits && h14b >= 1.75 && h14b < 3.0);
        assert(cram14b >= 256u && cram14b <= 512u && (cram14b % 64u) == 0u);
        assert(h14b - (cram14b / 1024.0) >= 1.50);
        assert(has_args(p14b_on, "--cache-disk-presave-ms", "3000"));

        // Exact headroom threshold boundary: 1.75 GiB -> -cram 256; 1.70 GiB -> -cram 0 + presave 3000.
        const double b_at_175 = p14b_on.total_gib + 1.75;
        const ps5lm::Plan p_at_175 = ps5lm::plan_model(m14b, b_at_175, 32768, p14b_on.kv_type.c_str(), ps5lm::kPromptUbatch, "on", 4096, "/data/PS5LM/cache/prompts");
        assert(p_at_175.fits && get_arg_u32(p_at_175, "-cram") == 256u);
        // Guard binary-float rounding right at exact 1.75 / 2.25 GiB boundaries.
        const ps5lm::Plan p_at_175_eps = ps5lm::plan_model(m14b, b_at_175 - 1e-7, 32768, p14b_on.kv_type.c_str(), ps5lm::kPromptUbatch, "on", 4096, "/data/PS5LM/cache/prompts");
        assert(p_at_175_eps.fits && get_arg_u32(p_at_175_eps, "-cram") == 256u);
        const ps5lm::Plan p_at_225_eps = ps5lm::plan_model(m14b, p14b_on.total_gib + 2.25 - 1e-7, 32768, p14b_on.kv_type.c_str(), ps5lm::kPromptUbatch, "on", 4096, "/data/PS5LM/cache/prompts");
        assert(p_at_225_eps.fits && get_arg_u32(p_at_225_eps, "-cram") == 512u);
        assert(has_args(p_at_175, "--cache-disk-presave-ms", "3000"));

        const double b_below_175 = p14b_on.total_gib + 1.70;
        const ps5lm::Plan p_below_175 = ps5lm::plan_model(m14b, b_below_175, 32768, p14b_on.kv_type.c_str(), ps5lm::kPromptUbatch, "on", 4096, "/data/PS5LM/cache/prompts");
        assert(p_below_175.fits && has_args(p_below_175, "-cram", "0"));
        assert(has_args(p_below_175, "--cache-disk-presave-ms", "3000"));

        // PS5 Pro budget (~13.0 GiB free out of 13.375 GiB pool): 14B STILL hard-capped at -cram 512 (>= 1.5 GiB free).
        const double pro_budget = 13.0;
        const ps5lm::Plan p14b_pro = ps5lm::plan_model(m14b, pro_budget, 32768, nullptr, ps5lm::kPromptUbatch, "on", 4096, "/data/PS5LM/cache/prompts");
        assert(p14b_pro.fits && (pro_budget - p14b_pro.total_gib) >= 2.25);
        assert(get_arg_u32(p14b_pro, "-cram") == 512u);
        assert(pro_budget - p14b_pro.total_gib - (512.0 / 1024.0) >= 1.50);
        assert(has_args(p14b_pro, "--cache-disk-presave-ms", "3000"));

        // 18B & 27B tight models (headroom < 1.75 GiB): -cram 0 + --cache-disk-presave-ms 3000.
        const auto m18b = make_hybrid("Qwen3.5-18B-A3B-Q4_K_M.gguf", 9771050598ull, 48, 128ull << 20);
        const ps5lm::Plan p18b_on = ps5lm::plan_model(m18b, budget, 16384, nullptr, ps5lm::kPromptUbatch, "on", 4096, "/data/PS5LM/cache/prompts");
        assert(p18b_on.fits && (budget - p18b_on.total_gib) < 1.75);
        assert(has_args(p18b_on, "-cram", "0"));
        assert(has_args(p18b_on, "--cache-disk-presave-ms", "3000"));

        const auto m27b = make_hybrid("Qwen3.8-27B-UD-IQ2_M.gguf", 10243816864ull, 64, 160ull << 20);
        const ps5lm::Plan p27b_auto = ps5lm::plan_model(m27b, budget, 16384, "q8_0", ps5lm::kPromptUbatch, "auto", 4096, "/data/PS5LM/cache/prompts");
        assert(p27b_auto.fits && (budget - p27b_auto.total_gib) < 0.75);
        assert(has_args(p27b_auto, "-cram", "0"));
        assert(has_args(p27b_auto, "--cache-disk-presave-ms", "3000"));
        const ps5lm::Plan p27b_off = ps5lm::plan_model(m27b, budget, 16384, "q8_0", ps5lm::kPromptUbatchAuto, "off");
        assert(p27b_off.args == ps5lm::plan_model(m27b, budget, 16384, "q8_0").args);
        assert(has_args(p27b_off, "-cram", "0") && no_arg(p27b_off, "--cache-disk-presave-ms"));

        // Vision model with HUGE headroom (~7 GiB): MUST stay -cram 0 (never Tier-1 RAM per #75) + presave 3000.
        ps5lm::ModelInfo mv = m2b;
        mv.mmproj         = "/data/PS5LM/models/mmproj-Qwen3.5-2B-F16.gguf";
        mv.mmproj_bytes   = 400ull << 20;
        mv.projector_type = "qwen3vl_merger";
        const ps5lm::Plan pv_on = ps5lm::plan_model(mv, budget, 65536, nullptr, ps5lm::kPromptUbatch, "on", 4096, "/data/PS5LM/cache/prompts");
        assert(pv_on.fits && (budget - pv_on.total_gib) > 4.0);
        assert(has_args(pv_on, "-cram", "0"));
        assert(has_args(pv_on, "--cache-disk-presave-ms", "3000"));
        const ps5lm::Plan pv_off = ps5lm::plan_model(mv, budget, 65536, nullptr, ps5lm::kPromptUbatchAuto, "off");
        assert(pv_off.args == ps5lm::plan_model(mv, budget, 65536).args);
        assert(has_args(pv_off, "-cram", "0") && no_arg(pv_off, "--cache-disk-presave-ms"));

        // Compact-kpool qwen4exp with HUGE headroom (~8 GiB): MUST stay -cram 0 + presave 3000.
        ps5lm::ModelInfo mq4 = m2b;
        mq4.file_name = "Qwen4Exp-2B-Q8_0.gguf";
        mq4.name      = "Qwen4Exp-2B-Q8_0.gguf";
        mq4.arch      = "qwen4exp";
        const ps5lm::Plan pq4_on = ps5lm::plan_model(mq4, budget, 65536, nullptr, ps5lm::kPromptUbatchAuto, "on", 4096, "/data/PS5LM/cache/prompts");
        assert(pq4_on.fits && (budget - pq4_on.total_gib) > 4.0);
        assert(has_args(pq4_on, "-cram", "0"));
        assert(has_args(pq4_on, "--cache-disk-presave-ms", "3000"));
        const ps5lm::Plan pq4_off = ps5lm::plan_model(mq4, budget, 65536, nullptr, ps5lm::kPromptUbatchAuto, "off");
        assert(pq4_off.args == ps5lm::plan_model(mq4, budget, 65536).args);
        assert(has_args(pq4_off, "-cram", "0") && no_arg(pq4_off, "--cache-disk-presave-ms"));

        // Post--ub headroom_gib invariant: adaptive -ub MUST step up (>= 256) before -cram sizing;
        // never cap -ub < 256 just to squeeze 256 MiB of -cram when post--ub headroom drops below 1.75 GiB.
        ps5lm::ModelInfo m_ub = make_hybrid("Qwen3.5-9B-AutoUb-Q4_K_M.gguf", 5583457484ull, 32, 80ull << 20);
        m_ub.n_ff = 17408;
        const ps5lm::Plan p_ub64 = ps5lm::plan_model(m_ub, budget, 32768, "q8_0", 64, "off");
        const double tight_budget = p_ub64.total_gib + 1.85; // >= 1.75 at -ub 64, < 1.75 after -ub 512 step-up
        const ps5lm::Plan p_ub_auto = ps5lm::plan_model(m_ub, tight_budget, 32768, "q8_0", ps5lm::kPromptUbatchAuto, "on", 4096, "/data/PS5LM/cache/prompts");
        assert(p_ub_auto.fits);
        assert(p_ub_auto.ubatch >= 256u);
        assert((tight_budget - p_ub_auto.total_gib) < 1.75);
        assert(has_args(p_ub_auto, "-cram", "0"));
        assert(has_args(p_ub_auto, "--cache-disk-presave-ms", "3000"));
    }

    if (argc < 2) {
        std::puts("model_plan_test: ok (synthetic only)");
        return 0;
    }
    bool saw_q2k = false, saw_iq2xxs = false;
    for (const auto & path : ps5lm::find_models({ argv[1] })) {
        const ps5lm::ModelInfo m = ps5lm::read_model_info(path);
        assert(m.ok);
        const ps5lm::Plan p = ps5lm::plan_model(m, budget);
        const ps5lm::Preset * pre = ps5lm::find_preset(m);
        std::printf("%-34s %s L%u kvL%u kvh%u k%u v%u state %.0f MiB | %s | %s\n", m.file_name.c_str(),
                    m.arch.c_str(), m.n_layer, m.n_kv_layers(), m.n_head_kv, m.key_length, m.value_length,
                    m.state_bytes / 1048576.0, p.why.c_str(), pre ? pre->label : "-");
        if (m.arch == "qwen35") {
            // Qwen 3.8 27B: 16 of 64 layers keep a KV cache, 4 heads of 256.
            assert(m.n_layer == 64 && m.n_kv_layers() == 16 && m.n_head_kv == 4 && m.key_length == 256);
            assert(kv_bytes_per_token(m, "f16") == 65536.0);
            assert(m.state_bytes > 140.0 * 1048576 && m.state_bytes < 170.0 * 1048576);
            assert(pre && std::string(pre->label) == "Qwen 3.8");
        }
        if (m.file_name.find("UD-Q2_K_XL") != std::string::npos) {
            // Ran on the console: 64k with a q4_0 cache.
            assert(p.fits && p.ctx == 65536 && p.kv_type == "q4_0");
            saw_q2k = true;
        }
        if (m.file_name.find("UD-IQ2_XXS") != std::string::npos) {
            // 4k at f16 ran; 64k needs at most q8_0 at this size.
            assert(p.fits && p.ctx == 65536 && p.kv_type == "q8_0");
            saw_iq2xxs = true;
        }
    }
    assert(saw_q2k && saw_iq2xxs);
    // Nothing fits in too little memory.
    ps5lm::ModelInfo big;
    big.ok = true; big.file_bytes = 20ull << 30; big.n_layer = 32; big.n_head_kv = 8;
    big.key_length = big.value_length = 128;
    assert(!ps5lm::plan_model(big, budget).fits);
    std::puts("model_plan_test: ok");
}
