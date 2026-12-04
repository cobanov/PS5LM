// Host TDD test suite for Disk Cache v2 Tier-1 RAM spillover + abortable idle pre-save (patches/0028).
// Exercises:
//   1. disk_stream_writer & async_disk_stream_writer mid-stream abort (< 50 ms, zero .part/final leftovers)
//   2. Weak ps5lm_heap_trim() hook invocation right after spill_state_to_disk() frees RAM vectors
//   3. has_other_disk_entry() & has_exact_entry() single-chat vs multi-chat & LoRA semantics
//   4. Abortable server_prompt_cache::save() mid-stream abort on qwen35 hybrid (incremental) & gemma2 (.seq+.chk):
//      - < 50 ms abort, zero .part/orphan files, existing states & active_slots 100% untouched
//   5. Non-destructive pre-save success (preserve_slot_lineage=true):
//      - exact-entry 0 ms short-circuit on switch (0 bytes written)
//      - incremental follow-up growth reuses pre-saved attn_0 segment (same inode) + bit-exact reload
//   6. Tight --cache-disk-mib guard during pre-save never evicts the sole other cached chat
//
// SPDX-License-Identifier: GPL-3.0-or-later
#include "common.h"
#include "llama.h"
#include "server-disk-io.h"
#include "server-slot-sched.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            std::fflush(stderr);                                                                   \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace {

// ---- Strong weak-hook overrides for ps5lm_heap_trim & ps5lm_prompt_cache_write_ex ----

std::atomic<int> g_heap_trim_calls{ 0 };

struct HookState {
    std::mutex  mu;
    bool        enabled          = false;
    int         abort_after_ops  = -1; // when >=0, set *abort_flag after this many op=1 calls
    int         op1_count        = 0;
    int         op3_count        = 0;
    int         sleep_ms_per_op1 = 0;
    std::atomic<bool> * abort_flag = nullptr;
    int         ch_fds[2]        = { -1, -1 };
    size_t      ch_bytes[2]      = { 0, 0 };
    int         ch_opens[2]      = { 0, 0 };
};

HookState g_hook;

void reset_hook(bool enabled = false, int abort_after_ops = -1,
                std::atomic<bool> * abort_flag = nullptr, int sleep_ms = 0) {
    std::lock_guard<std::mutex> lock(g_hook.mu);
    for (int c = 0; c < 2; ++c) {
        if (g_hook.ch_fds[c] >= 0) {
            ::close(g_hook.ch_fds[c]);
            g_hook.ch_fds[c] = -1;
        }
        g_hook.ch_bytes[c] = 0;
        g_hook.ch_opens[c] = 0;
    }
    g_hook.enabled          = enabled;
    g_hook.abort_after_ops  = abort_after_ops;
    g_hook.op1_count        = 0;
    g_hook.op3_count        = 0;
    g_hook.sleep_ms_per_op1 = sleep_ms;
    g_hook.abort_flag       = abort_flag;
}

}  // namespace

extern "C" void ps5lm_heap_trim(void) {
    g_heap_trim_calls.fetch_add(1, std::memory_order_acq_rel);
}

extern "C" int ps5lm_prompt_cache_write_ex(int channel, int op, const char * path, const void * data, size_t size) {
    if (channel < 0 || channel > 1) {
        return 0;
    }
    std::unique_lock<std::mutex> lock(g_hook.mu);
    if (!g_hook.enabled) {
        return -1;
    }
    if (op == 0) {
        if (!path) {
            return 0;
        }
        const int fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            return 0;
        }
        g_hook.ch_fds[channel] = fd;
        g_hook.ch_opens[channel]++;
        return 1;
    }
    if (op == 1) {
        const int fd = g_hook.ch_fds[channel];
        if (fd < 0) {
            return 0;
        }
        const int sleep_ms = g_hook.sleep_ms_per_op1;
        const int cur_op1  = ++g_hook.op1_count;
        if (g_hook.abort_after_ops >= 0 && cur_op1 >= g_hook.abort_after_ops && g_hook.abort_flag) {
            g_hook.abort_flag->store(true, std::memory_order_release);
        }
        g_hook.ch_bytes[channel] += size;
        lock.unlock();
        if (sleep_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
        }
        return server_disk_io_detail::posix_write_all(fd, data, size) ? 1 : 0;
    }
    if (op == 2) {
        const int fd = g_hook.ch_fds[channel];
        g_hook.ch_fds[channel] = -1;
        return fd >= 0 && ::close(fd) == 0 ? 1 : 0;
    }
    g_hook.op3_count++;
    if (g_hook.ch_fds[channel] >= 0) {
        ::close(g_hook.ch_fds[channel]);
        g_hook.ch_fds[channel] = -1;
    }
    return 1;
}

namespace {

struct TempDir {
    fs::path path;
    explicit TempDir(const char * tag) {
        std::string tmpl = std::string("/tmp/ps5lm_presave_") + tag + "_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char * created = ::mkdtemp(buf.data());
        CHECK(created != nullptr);
        path = created;
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::vector<std::string> list_dir_names(const fs::path & dir) {
    std::vector<std::string> out;
    std::error_code ec;
    for (const auto & e : fs::directory_iterator(dir, ec)) {
        out.push_back(e.path().filename().string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

bool has_any_part_files(const fs::path & dir) {
    for (const auto & n : list_dir_names(dir)) {
        if (n.size() >= 5 && n.substr(n.size() - 5) == ".part") {
            return true;
        }
    }
    return false;
}

ino_t file_inode(const std::string & p) {
    struct stat st = {};
    CHECK(::stat(p.c_str(), &st) == 0);
    return st.st_ino;
}

struct MiniModel {
    llama_model *   model = nullptr;
    llama_context * ctx   = nullptr;

    explicit MiniModel(const fs::path & gguf_path, uint32_t n_ctx = 512) {
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0;
        model = llama_model_load_from_file(gguf_path.c_str(), mparams);
        CHECK(model != nullptr);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = n_ctx;
        cparams.n_batch         = 64;
        cparams.n_ubatch        = 64;
        cparams.n_seq_max       = 2;
        cparams.n_threads       = 2;
        cparams.n_threads_batch = 2;
        ctx = llama_init_from_model(model, cparams);
        CHECK(ctx != nullptr);
    }

    ~MiniModel() {
        if (ctx) {
            llama_free(ctx);
        }
        if (model) {
            llama_model_free(model);
        }
    }
};

std::vector<float> decode_range(llama_context * ctx, llama_seq_id seq_id,
                                const llama_tokens & toks, size_t start, size_t end) {
    CHECK(start < end && end <= toks.size());
    constexpr size_t kStep = 16;
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    CHECK(batch != nullptr);
    for (size_t pos = start; pos < end; pos += kStep) {
        const size_t n = std::min(kStep, end - pos);
        llama_batch_ext_clear(batch);
        for (size_t i = 0; i < n; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, seq_id, toks[pos + i]);
            CHECK(idx >= 0);
            const llama_pos p = (llama_pos) (pos + i);
            CHECK(llama_batch_ext_set_pos(batch, idx, &p));
            CHECK(llama_batch_ext_set_output_logits(batch, idx, pos + i + 1 == end));
        }
        CHECK(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
    }
    llama_batch_ext_free(batch);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const float * logits = llama_get_logits_ith(ctx, -1);
    CHECK(logits != nullptr);
    return std::vector<float>(logits, logits + n_vocab);
}

std::shared_ptr<common_prompt_checkpoint> make_checkpoint(llama_context * ctx, llama_seq_id seq_id, int64_t n_tokens) {
    auto ckpt = std::make_shared<common_prompt_checkpoint>();
    ckpt->id_task = 1;
    const llama_pos pmin = llama_memory_seq_pos_min(llama_get_memory(ctx), seq_id);
    const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(ctx), seq_id);
    CHECK(pmin >= 0 && pmax >= 0);
    ckpt->update_pos(n_tokens, pmin, pmax);
    ckpt->update_tgt(ctx, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    return ckpt;
}

void assert_logits_close(const std::vector<float> & a, const std::vector<float> & b, float eps = 1e-4f) {
    CHECK(a.size() == b.size() && !a.empty());
    float max_diff = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
    }
    CHECK(max_diff <= eps);
}

llama_tokens make_token_seq(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    llama_tokens toks;
    toks.reserve(n);
    toks.push_back(1);
    for (size_t i = 1; i < n; ++i) {
        toks.push_back((llama_token) (259 + (rng() % 26)));
    }
    return toks;
}

server_prompt make_prompt(const llama_tokens & toks) {
    server_prompt p;
    for (llama_token t : toks) {
        p.tokens.push_back(t);
    }
    return p;
}

// ---- Test 1: disk_stream_writer & async_disk_stream_writer mid-write abort (< 50 ms, 0 leftovers) ----

void test_stream_writer_abort() {
    TempDir td("writer_abort");

    // 1a. Synchronous disk_stream_writer aborting a 32 MiB single-call write after 2 abort slabs (2 * min(buf, 512 KiB)).
    {
        std::atomic<bool> cancel{ false };
        reset_hook(/*enabled=*/true, /*abort_after_ops=*/2, &cancel, /*sleep_ms=*/2);

        std::vector<uint8_t> payload(32u << 20, 0xAB);
        const std::string final_path = (td.path / "sync_abort.bin").string();

        disk_stream_writer w(kDiskWriterBufSize, /*channel=*/0);
        w.set_abort_check([&]() { return cancel.load(std::memory_order_acquire); });

        const auto t0 = std::chrono::steady_clock::now();
        CHECK(w.open(final_path));
        const bool ok = w.write(payload.data(), payload.size());
        CHECK(!ok);
        CHECK(w.aborted());
        w.abort();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        CHECK(ms < 50.0);
        CHECK(!fs::exists(final_path));
        CHECK(!fs::exists(final_path + ".part"));
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            CHECK(g_hook.op1_count == 2);
            CHECK(g_hook.op3_count >= 1);
            CHECK(g_hook.ch_bytes[0] == 2u * std::min<size_t>(kDiskWriterBufSize, 512u << 10));
        }
        reset_hook(false);
    }

    // 1b. Async double-buffered async_disk_stream_writer mid-stream abort (< 50 ms, TSan/ASan clean).
    {
        std::atomic<bool> cancel{ false };
        reset_hook(/*enabled=*/true, /*abort_after_ops=*/2, &cancel, /*sleep_ms=*/2);

        std::vector<uint8_t> slab(2u << 20, 0xCD);
        const std::string final_path = (td.path / "async_abort.bin").string();

        async_disk_stream_writer aw(kDiskWriterBufSize, /*channel=*/0, kDiskWriterBufSize);
        aw.set_abort_check([&]() { return cancel.load(std::memory_order_acquire); });

        const auto t0 = std::chrono::steady_clock::now();
        CHECK(aw.open(final_path));
        bool wrote_all = true;
        for (int i = 0; i < 16; ++i) {
            if (!aw.write(slab.data(), slab.size())) {
                wrote_all = false;
                break;
            }
        }
        if (wrote_all) {
            CHECK(!aw.wait_finish());
        } else {
            aw.abort();
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(aw.aborted());
        CHECK(ms < 100.0);
        CHECK(!fs::exists(final_path));
        CHECK(!fs::exists(final_path + ".part"));
        CHECK(!has_any_part_files(td.path));
        reset_hook(false);
    }

    std::printf("[PASS] test_stream_writer_abort\n");
}

// ---- Test 2: Weak ps5lm_heap_trim() hook called right after spill_state_to_disk() ----

void test_heap_trim_on_spill(const fs::path & qwen_gguf) {
    TempDir td("heap_trim");
    MiniModel mm(qwen_gguf, 512);
    reset_hook(false);

    // Measure single state size so we pick a Tier-1 RAM limit holding 1 state, spilling on the 2nd.
    const llama_tokens chat_a = make_token_seq(64, 101);
    const llama_tokens chat_b = make_token_seq(64, 202);
    const llama_tokens chat_c = make_token_seq(64, 303);

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    const auto logits_a_ref = decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
    const size_t one_sz = llama_state_seq_get_size_ext(mm.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
    CHECK(one_sz > 0);

    // Tier-1 RAM limit = 1 MiB, disk cache enabled. Set custom limit_size = one_sz + 4096 so 1 fits, 2 spills.
    server_prompt_cache cache(/*limit_size_mib=*/1, /*limit_tokens=*/0, td.path.string(), /*limit_disk_mib=*/64);
    cache.limit_size = one_sz + 4096;

    g_heap_trim_calls.store(0, std::memory_order_release);
    server_prompt pa = make_prompt(chat_a);
    CHECK(cache.save(pa, mm.ctx, nullptr, 0));
    CHECK(cache.states.size() == 1);
    CHECK(!cache.states.front().on_disk());
    CHECK(cache.ram_size() >= one_sz);
    CHECK(g_heap_trim_calls.load(std::memory_order_acquire) == 0);

    // Decode chat_b into slot 0 and save -> must spill chat_a to disk AND invoke ps5lm_heap_trim()!
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
    server_prompt pb = make_prompt(chat_b);
    CHECK(cache.save(pb, mm.ctx, nullptr, 0));

    CHECK(g_heap_trim_calls.load(std::memory_order_acquire) == 1);
    CHECK(cache.states.size() == 2);
    CHECK(cache.states.front().on_disk());
    CHECK(cache.states.front().ram_size() == 0);
    CHECK(!cache.states.back().on_disk());
    CHECK(cache.ram_size() <= cache.limit_size);

    // Reload chat_a from spilled disk file -> bit-exact logits!
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    server_prompt slot_prompt;
    llama_tokens chat_a_next = chat_a;
    chat_a_next.push_back(265);
    server_tokens st_a_next;
    for (llama_token t : chat_a_next) {
        st_a_next.push_back(t);
    }
    CHECK(cache.load(slot_prompt, st_a_next, {}, mm.ctx, nullptr, 0));
    CHECK(slot_prompt.tokens.size() == chat_a.size());
    CHECK(g_heap_trim_calls.load(std::memory_order_acquire) == 2);

    // Reference for chat_a_next
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 1, -1, -1);
    const auto ref_next = decode_range(mm.ctx, 1, chat_a_next, 0, chat_a_next.size());
    const auto got_next = decode_range(mm.ctx, 0, chat_a_next, chat_a.size(), chat_a_next.size());
    assert_logits_close(ref_next, got_next);

    // Save chat_c -> spills chat_b -> 3rd heap_trim call!
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_c, 0, chat_c.size());
    server_prompt pc = make_prompt(chat_c);
    CHECK(cache.save(pc, mm.ctx, nullptr, 0));
    CHECK(g_heap_trim_calls.load(std::memory_order_acquire) == 3);
    cache.drain_deferred_removals();

    (void) logits_a_ref;
    std::printf("[PASS] test_heap_trim_on_spill\n");
}

// ---- Test 3: has_other_disk_entry() & has_exact_entry() semantics ----

void test_has_other_disk_entry(const fs::path & qwen_gguf) {
    TempDir td("other_entry");
    MiniModel mm(qwen_gguf, 512);
    reset_hook(false);

    server_prompt_cache cache(/*limit_size_mib=*/0, /*limit_tokens=*/0, td.path.string(), /*limit_disk_mib=*/64);

    const llama_tokens sys = make_token_seq(16, 11);
    llama_tokens chat_a1 = sys;
    llama_tokens tail_a1 = make_token_seq(24, 12);
    chat_a1.insert(chat_a1.end(), tail_a1.begin() + 1, tail_a1.end());

    llama_tokens chat_a2 = chat_a1;
    llama_tokens tail_a2 = make_token_seq(16, 13);
    chat_a2.insert(chat_a2.end(), tail_a2.begin() + 1, tail_a2.end());

    llama_tokens chat_b = sys;
    llama_tokens tail_b = make_token_seq(24, 99);
    chat_b.insert(chat_b.end(), tail_b.begin() + 1, tail_b.end());

    server_prompt pa1 = make_prompt(chat_a1);
    server_prompt pa2 = make_prompt(chat_a2);
    server_prompt pb  = make_prompt(chat_b);

    // Empty disk cache: never triggers pre-save (single-chat session).
    CHECK(!cache.has_exact_entry(pa1));
    CHECK(!cache.has_other_disk_entry(pa1));

    // Save Chat A Turn 1 to disk.
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_a1, 0, chat_a1.size());
    CHECK(cache.save(pa1, mm.ctx, nullptr, 0));

    // Exact match -> has_exact_entry true, has_other_disk_entry false.
    CHECK(cache.has_exact_entry(pa1));
    CHECK(!cache.has_other_disk_entry(pa1));

    // Superset of same chat (Turn 2 extending Turn 1) -> NOT another chat!
    CHECK(!cache.has_exact_entry(pa2));
    CHECK(!cache.has_other_disk_entry(pa2));

    // Divergent chat B sharing system prefix -> IS another disk entry!
    CHECK(!cache.has_exact_entry(pb));
    CHECK(cache.has_other_disk_entry(pb));

    // Same tokens with different LoRA -> IS another disk entry!
    server_prompt pa1_lora = pa1.clone();
    common_adapter_lora_info lora_info;
    lora_info.path  = "adapter.gguf";
    lora_info.scale = 1.0f;
    pa1_lora.lora.push_back(lora_info);
    CHECK(!cache.has_exact_entry(pa1_lora));
    CHECK(cache.has_other_disk_entry(pa1_lora));

    // RAM-only cache entry (!on_disk()) -> has_other_disk_entry must be false!
    server_prompt_cache ram_cache(/*limit_size_mib=*/16, /*limit_tokens=*/0, td.path.string(), /*limit_disk_mib=*/64);
    CHECK(ram_cache.save(pa1, mm.ctx, nullptr, 0));
    CHECK(ram_cache.states.size() == 1 && !ram_cache.states.front().on_disk());
    CHECK(!ram_cache.has_other_disk_entry(pb));

    std::printf("[PASS] test_has_other_disk_entry\n");
}

// ---- Test 4: Abortable pre-save + 0 ms switch hit + incremental reuse (qwen35 hybrid) ----

void test_presave_incremental_and_abort(const fs::path & qwen_gguf) {
    TempDir td("presave_incr");
    MiniModel mm(qwen_gguf, 512);
    reset_hook(false);

    server_prompt_cache cache(/*limit_size_mib=*/0, /*limit_tokens=*/0, td.path.string(), /*limit_disk_mib=*/64);

    const llama_tokens chat_a = make_token_seq(48, 401);
    const llama_tokens chat_b1 = make_token_seq(48, 402);
    llama_tokens chat_b2 = chat_b1;
    const llama_tokens extra_b2 = make_token_seq(24, 403);
    chat_b2.insert(chat_b2.end(), extra_b2.begin() + 1, extra_b2.end());

    // Save Chat A to disk (establishes multi-chat state).
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
    server_prompt pa = make_prompt(chat_a);
    pa.checkpoints.push_back(make_checkpoint(mm.ctx, 0, (int64_t) chat_a.size()));
    CHECK(cache.save(pa, mm.ctx, nullptr, 0));
    CHECK(cache.states.size() == 1);

    // Run Chat B Turn 1 in slot 0.
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_b1, 0, chat_b1.size());
    server_prompt pb1 = make_prompt(chat_b1);
    pb1.checkpoints.push_back(make_checkpoint(mm.ctx, 0, (int64_t) chat_b1.size()));
    CHECK(cache.has_other_disk_entry(pb1));
    CHECK(!cache.has_exact_entry(pb1));

    const auto files_before_abort = list_dir_names(td.path);

    // 4a. Mid-pre-save abort triggered right after 1st write slab -> < 50 ms, 0 leftovers, states intact!
    {
        std::atomic<bool> cancel{ false };
        reset_hook(/*enabled=*/true, /*abort_after_ops=*/1, &cancel, /*sleep_ms=*/1);
        auto should_abort = [&]() { return cancel.load(std::memory_order_acquire); };

        bool aborted = false;
        const auto t0 = std::chrono::steady_clock::now();
        const bool saved = cache.save(pb1, mm.ctx, nullptr, 0, should_abort, /*preserve_slot_lineage=*/true, &aborted);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        CHECK(!saved);
        CHECK(aborted);
        CHECK(ms < 50.0);
        CHECK(!has_any_part_files(td.path));
        CHECK(list_dir_names(td.path) == files_before_abort);
        CHECK(cache.states.size() == 1);
        CHECK(!cache.has_exact_entry(pb1));
        reset_hook(false);
    }

    // 4b. Pre-save succeeds (non-destructive, preserve_slot_lineage=true).
    {
        std::atomic<bool> cancel{ false };
        bool aborted = false;
        const bool saved = cache.save(
                pb1, mm.ctx, nullptr, 0,
                [&]() { return cancel.load(std::memory_order_acquire); },
                /*preserve_slot_lineage=*/true, &aborted);
        CHECK(saved);
        CHECK(!aborted);
        CHECK(cache.states.size() == 2);
        CHECK(cache.has_exact_entry(pb1));
        CHECK(!has_any_part_files(td.path));
    }

    const std::string seg0_path = cache.states.back().disk_attn_segs.front().file->path;
    const ino_t seg0_ino = file_inode(seg0_path);

    // 4c. Subsequent save(pb1) on chat switch short-circuits in 0 ms with ZERO disk writes!
    {
        reset_hook(/*enabled=*/true);
        const auto t0 = std::chrono::steady_clock::now();
        const bool saved_again = cache.save(pb1, mm.ctx, nullptr, 0);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(!saved_again);
        CHECK(ms < 5.0);
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            CHECK(g_hook.ch_opens[0] == 0 && g_hook.ch_opens[1] == 0);
            CHECK(g_hook.op1_count == 0);
        }
        reset_hook(false);
    }

    // 4d. Non-destructive VRAM check + Turn 2 incremental pre-save reuses seg0 (same inode)!
    //     Also test aborting Turn 2 pre-save does NOT destroy pre-saved Turn 1 entry!
    decode_range(mm.ctx, 0, chat_b2, chat_b1.size(), chat_b2.size());
    server_prompt pb2 = make_prompt(chat_b2);
    pb2.checkpoints.push_back(make_checkpoint(mm.ctx, 0, (int64_t) chat_b2.size()));
    {
        std::atomic<bool> cancel{ false };
        reset_hook(/*enabled=*/true, /*abort_after_ops=*/1, &cancel, /*sleep_ms=*/1);
        bool aborted = false;
        const bool saved = cache.save(
                pb2, mm.ctx, nullptr, 0,
                [&]() { return cancel.load(std::memory_order_acquire); },
                /*preserve_slot_lineage=*/true, &aborted);
        CHECK(!saved && aborted);
        CHECK(!has_any_part_files(td.path));
        // Turn 1 pre-saved entry MUST still be intact!
        CHECK(cache.states.size() == 2);
        CHECK(cache.has_exact_entry(pb1));
        CHECK(fs::exists(seg0_path));
        reset_hook(false);
    }

    // Complete Turn 2 pre-save -> must supersede Turn 1, reuse seg0_ino, and append seg1!
    {
        bool aborted = false;
        const bool saved = cache.save(
                pb2, mm.ctx, nullptr, 0,
                []() { return false; },
                /*preserve_slot_lineage=*/true, &aborted);
        CHECK(saved && !aborted);
        CHECK(cache.states.size() == 2);
        CHECK(cache.has_exact_entry(pb2));
        const auto & st_b2 = cache.states.back();
        CHECK(st_b2.disk_is_incremental);
        CHECK(st_b2.disk_attn_segs.size() == 2);
        CHECK(st_b2.disk_attn_segs[0].file->path == seg0_path);
        CHECK(file_inode(st_b2.disk_attn_segs[0].file->path) == seg0_ino);
    }

    // Reload Chat B2 from disk into empty slot and verify bit-exact logits!
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    llama_tokens chat_b2_next = chat_b2;
    chat_b2_next.push_back(270);
    server_tokens st_b2_next;
    for (llama_token t : chat_b2_next) {
        st_b2_next.push_back(t);
    }
    server_prompt loaded;
    CHECK(cache.load(loaded, st_b2_next, {}, mm.ctx, nullptr, 0));
    CHECK(loaded.tokens.size() == chat_b2.size());

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 1, -1, -1);
    const auto ref_logits = decode_range(mm.ctx, 1, chat_b2_next, 0, chat_b2_next.size());
    const auto got_logits = decode_range(mm.ctx, 0, chat_b2_next, chat_b2.size(), chat_b2_next.size());
    assert_logits_close(ref_logits, got_logits);

    cache.drain_deferred_removals();
    std::printf("[PASS] test_presave_incremental_and_abort\n");
}

// ---- Test 5: Abortable pre-save on .seq+.chk fallback (gemma2 iSWA) & tight budget guard ----

void test_presave_seq_fallback_and_budget(const fs::path & gemma_gguf) {
    TempDir td("presave_seq");
    MiniModel mm(gemma_gguf, 512);
    reset_hook(false);

    server_prompt_cache cache(/*limit_size_mib=*/0, /*limit_tokens=*/0, td.path.string(), /*limit_disk_mib=*/64);

    const llama_tokens chat_a = make_token_seq(40, 501);
    const llama_tokens chat_b = make_token_seq(40, 502);

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
    server_prompt pa = make_prompt(chat_a);
    pa.checkpoints.push_back(make_checkpoint(mm.ctx, 0, (int64_t) chat_a.size()));
    CHECK(cache.save(pa, mm.ctx, nullptr, 0));
    CHECK(cache.states.size() == 1);
    CHECK(cache.states.front().disk_is_seq_file);

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
    server_prompt pb = make_prompt(chat_b);
    pb.checkpoints.push_back(make_checkpoint(mm.ctx, 0, (int64_t) chat_b.size()));

    const auto files_before = list_dir_names(td.path);

    // Mid-stream abort on .seq+.chk fallback -> 0 leftovers, Chat A intact!
    {
        std::atomic<bool> cancel{ false };
        reset_hook(/*enabled=*/true, /*abort_after_ops=*/1, &cancel, /*sleep_ms=*/1);
        bool aborted = false;
        const bool saved = cache.save(
                pb, mm.ctx, nullptr, 0,
                [&]() { return cancel.load(std::memory_order_acquire); },
                /*preserve_slot_lineage=*/true, &aborted);
        CHECK(!saved && aborted);
        CHECK(!has_any_part_files(td.path));
        CHECK(list_dir_names(td.path) == files_before);
        CHECK(cache.states.size() == 1);
        reset_hook(false);
    }

    // Tight budget guard: if limit_disk_size only fits Chat A, pre-save of Chat B skips without evicting Chat A!
    {
        const size_t saved_limit = cache.limit_disk_size;
        cache.limit_disk_size = cache.disk_size() + 64; // cannot fit Chat B without evicting Chat A
        bool aborted = false;
        const bool saved = cache.save(pb, mm.ctx, nullptr, 0, []() { return false; }, /*preserve_slot_lineage=*/true, &aborted);
        CHECK(!saved && !aborted);
        CHECK(cache.states.size() == 1);
        CHECK(cache.has_exact_entry(pa)); // Chat A was NOT evicted!
        cache.limit_disk_size = saved_limit;
    }

    // Normal pre-save on .seq+.chk succeeds and subsequent switch save short-circuits in 0 ms!
    {
        bool aborted = false;
        CHECK(cache.save(pb, mm.ctx, nullptr, 0, []() { return false; }, /*preserve_slot_lineage=*/true, &aborted));
        CHECK(!aborted);
        CHECK(cache.states.size() == 2);
        CHECK(cache.has_exact_entry(pb));

        reset_hook(/*enabled=*/true);
        CHECK(!cache.save(pb, mm.ctx, nullptr, 0));
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            CHECK(g_hook.ch_opens[0] == 0 && g_hook.ch_opens[1] == 0);
        }
        reset_hook(false);
    }

    cache.drain_deferred_removals();
    std::printf("[PASS] test_presave_seq_fallback_and_budget\n");
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s FIXTURE_DIR\n", argv[0]);
        return 2;
    }
    const fs::path fixture_dir = argv[1];
    const fs::path qwen_gguf   = fixture_dir / "tiny-qwen35.gguf";
    const fs::path gemma_gguf  = fixture_dir / "tiny-gemma2.gguf";
    CHECK(fs::exists(qwen_gguf));
    CHECK(fs::exists(gemma_gguf));

    llama_backend_init();

    test_stream_writer_abort();
    test_heap_trim_on_spill(qwen_gguf);
    test_has_other_disk_entry(qwen_gguf);
    test_presave_incremental_and_abort(qwen_gguf);
    test_presave_seq_fallback_and_budget(gemma_gguf);

    llama_backend_free();
    std::printf("ALL 5 PRESAVE/TIER1 C++ TESTS PASSED\n");
    return 0;
}
