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
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

// A GGUF header with string and uint32 metadata, no tensors.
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
    // magic, version 3, tensor count, metadata count, metadata
    std::string bytes() const { return "GGUF" + raw<uint32_t>(3) + raw<uint64_t>(0) + raw(n) + kvs; }
};

bool has_args(const ps5lm::Plan & p, const char * flag, const char * value) {
    auto it = std::find(p.args.begin(), p.args.end(), flag);
    return it != p.args.end() && it + 1 != p.args.end() && *(it + 1) == value;
}

}  // namespace

int main(int argc, char ** argv) {
    const double budget = 11.38;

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
        const auto no_arg = [](const ps5lm::Plan & p, const char * flag) {
            return std::find(p.args.begin(), p.args.end(), flag) == p.args.end();
        };
        const auto equal_plans = [](const ps5lm::Plan & a, const ps5lm::Plan & b) {
            return a.fits == b.fits && a.ctx == b.ctx && a.ubatch == b.ubatch && a.kv_type == b.kv_type &&
                   std::fabs(a.weights_gib - b.weights_gib) < 1e-9 &&
                   std::fabs(a.kv_gib - b.kv_gib) < 1e-9 &&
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
               has_args(c_on, "-cram", "0") && has_args(c_on, "--cache-disk", "/data/PS5LM/cache/prompts"));
        assert(!has_args(c_auto, "-ctxcp", "0") && !has_args(c_on, "-ctxcp", "0") &&
               !has_args(c_auto, "-ctxcp", "4") && !has_args(c_on, "-ctxcp", "4"));

        // Exact 2 * state_gib accounting on hybrid/recurrent models across normal and tight compaction.
        ps5lm::ModelInfo hyb = c;
        hyb.state_bytes = 160ull << 20;
        const ps5lm::Plan hyb_norm = ps5lm::plan_model(hyb, budget, 65536, nullptr, ps5lm::kPromptUbatch, "off");
        assert(std::fabs(hyb_norm.reserve_gib - (0.75 + hyb_norm.state_gib)) < 1e-6);
        assert(std::fabs(hyb_norm.total_gib - (hyb_norm.weights_gib + hyb_norm.kv_gib + 2.0 * hyb_norm.state_gib + 0.75)) < 1e-6);

        // Tight 18B MoE (10.59 GiB weights + 160 MiB state):
        // - @ 11.74 GiB: "off" gets 8k q8_0 (-b 256 -ub 64 -ctxcp 1); "auto" unlocks 16k q8_0 (-b 128 -ub 32 -ctxcp 1 --cache-disk).
        // - @ 11.80 GiB: "off" already fits 16k q8_0 at -ub 64, so "auto" keeps -ub 64 -ctxcp 1 without downgrading ubatch.
        Gguf moe;
        moe.kv("general.architecture", "qwen35moe").kv("general.name", "Qwen3.5 18B A3B")
            .kv("qwen35moe.block_count", 48u).kv("qwen35moe.attention.head_count", 16u)
            .kv("qwen35moe.attention.head_count_kv", 2u).kv("qwen35moe.embedding_length", 2048u)
            .kv("qwen35moe.attention.key_length", 128u).kv("qwen35moe.attention.value_length", 128u)
            .kv("qwen35moe.full_attention_interval", 4u).kv("qwen35moe.context_length", 262144u)
            .kv("qwen35moe.expert_count", 64u);
        ps5lm::ModelInfo moe18 = ps5lm::read_model_header("qwen3.5-18b-a3b-Q4_K_M.gguf", moe.bytes(), 11375418272ull);
        moe18.state_bytes = 160ull << 20;
        const ps5lm::Plan p18_def = ps5lm::plan_model(moe18, 11.74, 65536, "q8_0");
        const ps5lm::Plan p18_off = ps5lm::plan_model(moe18, 11.74, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "off");
        assert(equal_plans(p18_def, p18_off));
        assert(p18_off.fits && p18_off.ctx == 8192 && has_args(p18_off, "-b", "256") && has_args(p18_off, "-ub", "64") &&
               has_args(p18_off, "-ctxcp", "1") && has_args(p18_off, "-cram", "0") &&
               std::fabs(p18_off.reserve_gib - (0.75 + p18_off.state_gib)) < 1e-6 &&
               no_arg(p18_off, "--cache-disk"));
        const ps5lm::Plan p18_auto = ps5lm::plan_model(moe18, 11.74, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "auto", 8192);
        assert(p18_auto.fits && p18_auto.ctx == 16384 && p18_auto.kv_type == "q8_0" &&
               has_args(p18_auto, "-ctxcp", "1") && !has_args(p18_auto, "-ctxcp", "0") && !has_args(p18_auto, "-ctxcp", "4") &&
               has_args(p18_auto, "-ub", "32") && has_args(p18_auto, "-b", "128") && has_args(p18_auto, "-cram", "0") &&
               has_args(p18_auto, "--cache-disk", "/data/PS5LM/cache/prompts"));
        // At 11.77 GiB, 16k q8_0 fits at -ub 64 (not -ub 128), so "auto" keeps -ub 64 without downgrading to -ub 32.
        const ps5lm::Plan p18_keep_ub64 = ps5lm::plan_model(moe18, 11.77, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "auto", 8192);
        assert(p18_keep_ub64.fits && p18_keep_ub64.ctx == 16384 && p18_keep_ub64.kv_type == "q8_0" &&
               has_args(p18_keep_ub64, "-ub", "64") && has_args(p18_keep_ub64, "-b", "128") &&
               has_args(p18_keep_ub64, "-ctxcp", "1") && has_args(p18_keep_ub64, "--cache-disk", "/data/PS5LM/cache/prompts"));
        // At 11.80 GiB with kPromptUbatchAuto, #132 adaptive -ub steps up to 128 (while explicit kPromptUbatch stays at 64).
        const ps5lm::Plan p18_auto_ub128 = ps5lm::plan_model(moe18, 11.80, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "auto", 8192);
        assert(p18_auto_ub128.fits && p18_auto_ub128.ctx == 16384 && p18_auto_ub128.kv_type == "q8_0" &&
               has_args(p18_auto_ub128, "-ub", "128") && has_args(p18_auto_ub128, "-b", "128") &&
               has_args(p18_auto_ub128, "-ctxcp", "1") && has_args(p18_auto_ub128, "--cache-disk", "/data/PS5LM/cache/prompts"));
        const ps5lm::Plan p18_fixed_ub64 = ps5lm::plan_model(moe18, 11.80, 65536, "q8_0", ps5lm::kPromptUbatch, "auto", 8192);
        assert(p18_fixed_ub64.fits && p18_fixed_ub64.ctx == 16384 && p18_fixed_ub64.kv_type == "q8_0" &&
               has_args(p18_fixed_ub64, "-ub", "64") && has_args(p18_fixed_ub64, "-b", "128") &&
               has_args(p18_fixed_ub64, "-ctxcp", "1") && has_args(p18_fixed_ub64, "--cache-disk", "/data/PS5LM/cache/prompts"));

        // Tight 27B hybrid (IQ2_M, 9.54 GiB + 160 MiB state):
        // - "off" stays 100% identical to main (-b 256 -ub 64 -ctxcp 1) and drops to 16k at 11.66 GiB
        // - "auto" + q8_0 @ 11.66 GiB unlocks 32k q8_0 (-ub 32 -b 128 -ctxcp 1)
        // - "on" + q8_0 @ 11.30 GiB expands 16k -> 32k q4_0 ("(expanded)") keeping -ub 64 -ctxcp 1
        ps5lm::ModelInfo iq2_27b;
        iq2_27b.ok = true; iq2_27b.file_bytes = 10243816864ull; iq2_27b.n_layer = 64; iq2_27b.full_attn_every = 4;
        iq2_27b.n_head_kv = 4; iq2_27b.key_length = iq2_27b.value_length = 256; iq2_27b.state_bytes = 160ull << 20;

        const ps5lm::Plan p27_def = ps5lm::plan_model(iq2_27b, 11.74, 65536, "q8_0");
        const ps5lm::Plan p27_off = ps5lm::plan_model(iq2_27b, 11.74, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "off");
        assert(equal_plans(p27_def, p27_off));
        assert(p27_off.fits && p27_off.ctx == 32768 && p27_off.kv_type == "q8_0" &&
               has_args(p27_off, "-b", "256") && has_args(p27_off, "-ctxcp", "1") &&
               has_args(p27_off, "-ub", "128") && no_arg(p27_off, "--cache-disk"));
        const ps5lm::Plan p27_off_fixed = ps5lm::plan_model(iq2_27b, 11.74, 65536, "q8_0", ps5lm::kPromptUbatch, "off");
        assert(p27_off_fixed.fits && p27_off_fixed.ctx == 32768 && p27_off_fixed.kv_type == "q8_0" &&
               has_args(p27_off_fixed, "-b", "256") && has_args(p27_off_fixed, "-ctxcp", "1") &&
               has_args(p27_off_fixed, "-ub", "64") && no_arg(p27_off_fixed, "--cache-disk"));
        const ps5lm::Plan p27_def_tight = ps5lm::plan_model(iq2_27b, 11.66, 65536, "q8_0");
        const ps5lm::Plan p27_off_tight = ps5lm::plan_model(iq2_27b, 11.66, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "off");
        assert(equal_plans(p27_def_tight, p27_off_tight));
        assert(p27_off_tight.fits && p27_off_tight.ctx == 16384 && p27_off_tight.kv_type == "q8_0" &&
               has_args(p27_off_tight, "-ctxcp", "1") && no_arg(p27_off_tight, "--cache-disk"));

        const ps5lm::Plan p27_q8 = ps5lm::plan_model(iq2_27b, 11.66, 65536, "q8_0", ps5lm::kPromptUbatchAuto,
                                                     "auto", 2048, "/data/PS5LM/cache/prompts");
        assert(p27_q8.fits && p27_q8.ctx == 32768 && p27_q8.kv_type == "q8_0" &&
               has_args(p27_q8, "-b", "128") && has_args(p27_q8, "-ctxcp", "1") &&
               !has_args(p27_q8, "-ctxcp", "0") && !has_args(p27_q8, "-ctxcp", "4") &&
               has_args(p27_q8, "-ub", "32") &&
               has_args(p27_q8, "--cache-disk", "/data/PS5LM/cache/prompts"));

        const ps5lm::Plan p27_on_1130 = ps5lm::plan_model(iq2_27b, 11.30, 65536, "q8_0", ps5lm::kPromptUbatchAuto,
                                                          "on", 2048, "/data/PS5LM/cache/prompts");
        assert(p27_on_1130.fits && p27_on_1130.ctx == 32768 && p27_on_1130.kv_type == "q4_0" &&
               p27_on_1130.ubatch >= 64 &&
               has_args(p27_on_1130, "-ctxcp", "1") && !has_args(p27_on_1130, "-ctxcp", "0") &&
               p27_on_1130.why.find("(expanded)") != std::string::npos);
        const ps5lm::Plan p27_on_1130_fixed = ps5lm::plan_model(iq2_27b, 11.30, 65536, "q8_0", ps5lm::kPromptUbatch,
                                                                "on", 2048, "/data/PS5LM/cache/prompts");
        assert(p27_on_1130_fixed.fits && p27_on_1130_fixed.ctx == 32768 && p27_on_1130_fixed.kv_type == "q4_0" &&
               has_args(p27_on_1130_fixed, "-b", "128") && has_args(p27_on_1130_fixed, "-ub", "64") &&
               has_args(p27_on_1130_fixed, "-ctxcp", "1") &&
               p27_on_1130_fixed.why.find("(expanded)") != std::string::npos);

        const ps5lm::Plan p27_auto = ps5lm::plan_model(iq2_27b, 11.74, 65536, "auto", ps5lm::kPromptUbatchAuto,
                                                       "auto", 2048, "/data/PS5LM/cache/prompts");
        assert(p27_auto.fits && p27_auto.ctx == 65536 && p27_auto.kv_type == "q4_0" &&
               has_args(p27_auto, "-ctxcp", "1") && !has_args(p27_auto, "-ctxcp", "0") && !has_args(p27_auto, "-ctxcp", "4"));

        // Edge cases: invalid disk_cache_mode -> off (exact main parity), 0 MiB omits --cache-disk, ctx_cap honored strictly.
        const ps5lm::Plan fb = ps5lm::plan_model(iq2_27b, 11.74, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "bogus", 2048);
        assert(equal_plans(fb, p27_off));
        assert(no_arg(fb, "--cache-disk") && has_args(fb, "-b", "256") && has_args(fb, "-ctxcp", "1"));
        const ps5lm::Plan zero_mib = ps5lm::plan_model(iq2_27b, 11.74, 65536, "q8_0", ps5lm::kPromptUbatchAuto, "on", 0);
        assert(no_arg(zero_mib, "--cache-disk"));
        const ps5lm::Plan capped = ps5lm::plan_model(iq2_27b, 11.74, 16384, "auto", ps5lm::kPromptUbatchAuto, "on", 4096);
        assert(capped.fits && capped.ctx == 16384 && has_args(capped, "--cache-disk", "/data/PS5LM/cache/prompts"));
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
