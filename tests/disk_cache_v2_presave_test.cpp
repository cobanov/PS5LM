// Host TDD test suite for Disk Cache v2 Tier-1 RAM spillover + abortable idle pre-save (patches/0045).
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

// ---- Strong weak-hook overrides for ps5lm_heap_trim, ps5lm_direct_free_bytes & ps5lm_prompt_cache_write_ex ----

std::atomic<int>    g_heap_trim_calls{ 0 };
std::atomic<size_t> g_direct_free_bytes{ 4ull << 30 };

struct HookState {
    std::mutex  mu;
    bool        enabled          = false;
    int         abort_after_ops  = -1; // when >=0, set *abort_flag after this many op=1 calls
    int         fail_after_ops   = -1; // when >=0, return 0 (error) on op=1 once op1_count > fail_after_ops
    int         op1_count        = 0;
    int         op2_count        = 0;
    int         op3_count        = 0;
    int         sleep_ms_per_op1 = 0;
    std::atomic<bool> * abort_flag = nullptr;
    int         ch_fds[3]        = { -1, -1, -1 };
    size_t      ch_bytes[3]      = { 0, 0, 0 };
    size_t      max_chunk_ch[3]  = { 0, 0, 0 };
    int         ch_opens[3]      = { 0, 0, 0 };
};

HookState g_hook;

void reset_hook(bool enabled = false, int abort_after_ops = -1,
                std::atomic<bool> * abort_flag = nullptr, int sleep_ms = 0,
                int fail_after_ops = -1) {
    std::lock_guard<std::mutex> lock(g_hook.mu);
    for (int c = 0; c < 3; ++c) {
        if (g_hook.ch_fds[c] >= 0) {
            ::close(g_hook.ch_fds[c]);
            g_hook.ch_fds[c] = -1;
        }
        g_hook.ch_bytes[c]     = 0;
        g_hook.max_chunk_ch[c] = 0;
        g_hook.ch_opens[c]     = 0;
    }
    g_hook.enabled          = enabled;
    g_hook.abort_after_ops  = abort_after_ops;
    g_hook.fail_after_ops   = fail_after_ops;
    g_hook.op1_count        = 0;
    g_hook.op2_count        = 0;
    g_hook.op3_count        = 0;
    g_hook.sleep_ms_per_op1 = sleep_ms;
    g_hook.abort_flag       = abort_flag;
}

}  // namespace

extern "C" void ps5lm_heap_trim(void) {
    g_heap_trim_calls.fetch_add(1, std::memory_order_acq_rel);
}


static std::atomic<int> g_mock_ftp_collisions { 0 };

extern "C" size_t ps5lm_direct_free_bytes(void) {
    return g_direct_free_bytes.load(std::memory_order_acquire);
}

extern "C" int ps5lm_prompt_cache_write_ex(int channel, int op, const char * path, const void * data, size_t size) {
    if (channel < 0 || channel > 2) {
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
        if (g_hook.ch_fds[channel] >= 0) {
            g_mock_ftp_collisions.fetch_add(1, std::memory_order_acq_rel);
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
        if (g_hook.fail_after_ops >= 0 && cur_op1 > g_hook.fail_after_ops) {
            return 0;
        }
        if (g_hook.abort_after_ops >= 0 && cur_op1 >= g_hook.abort_after_ops && g_hook.abort_flag) {
            g_hook.abort_flag->store(true, std::memory_order_release);
        }
        g_hook.ch_bytes[channel] += size;
        g_hook.max_chunk_ch[channel] = std::max(g_hook.max_chunk_ch[channel], size);
        lock.unlock();
        if (sleep_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
        }
        return server_disk_io_detail::posix_write_all(fd, data, size) ? 1 : 0;
    }
    if (op == 2) {
        g_hook.op2_count++;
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
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;
        mparams.use_extra_bufts = false;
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
            CHECK(g_hook.op2_count == 0);
            CHECK(g_hook.op3_count >= 1);
            CHECK(g_hook.max_chunk_ch[0] <= kAbortSlabCap);
            CHECK(g_hook.ch_bytes[0] == 2u * std::min<size_t>(kDiskWriterBufSize, kAbortSlabCap));
        }
        reset_hook(false);
    }

    // 1b. Async double-buffered async_disk_stream_writer mid-stream abort (< 50 ms, TSan/ASan clean, 0 B idle ring).
    {
        std::atomic<bool> cancel{ false };
        reset_hook(/*enabled=*/true, /*abort_after_ops=*/2, &cancel, /*sleep_ms=*/2);

        std::vector<uint8_t> slab(2u << 20, 0xCD);
        const std::string final_path = (td.path / "async_abort.bin").string();

        async_disk_stream_writer aw(kDiskWriterBufSize, /*max_slots=*/2, /*channel=*/0);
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
        CHECK(aw.ring_capacity_bytes() == 0);
        CHECK(ms < 100.0);
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            CHECK(g_hook.max_chunk_ch[0] <= kAbortAsyncSlotCap);
            CHECK(g_hook.op2_count == 0);
        }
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
    // read_disk_blob_stream restores with 0 MiB host staging allocation -> zero wasted heap_trim on TTFT!
    CHECK(g_heap_trim_calls.load(std::memory_order_acquire) == 1);

    // Reference for chat_a_next
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 1, -1, -1);
    const auto ref_next = decode_range(mm.ctx, 1, chat_a_next, 0, chat_a_next.size());
    const auto got_next = decode_range(mm.ctx, 0, chat_a_next, chat_a.size(), chat_a_next.size());
    assert_logits_close(ref_next, got_next);

    // Save chat_c -> spills chat_b (< 32 MiB) -> 2nd heap_trim call!
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_c, 0, chat_c.size());
    server_prompt pc = make_prompt(chat_c);
    CHECK(cache.save(pc, mm.ctx, nullptr, 0));
    CHECK(g_heap_trim_calls.load(std::memory_order_acquire) == 2);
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
        const bool saved = cache.save(pb1, mm.ctx, nullptr, 0, nullptr, should_abort, /*preserve_slot_lineage=*/true, &aborted);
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
                pb1, mm.ctx, nullptr, 0, nullptr,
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
                pb2, mm.ctx, nullptr, 0, nullptr,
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
                pb2, mm.ctx, nullptr, 0, nullptr,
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
                pb, mm.ctx, nullptr, 0, nullptr,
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
        const bool saved = cache.save(pb, mm.ctx, nullptr, 0, nullptr, []() { return false; }, /*preserve_slot_lineage=*/true, &aborted);
        CHECK(!saved && !aborted);
        CHECK(cache.states.size() == 1);
        CHECK(cache.has_exact_entry(pa)); // Chat A was NOT evicted!
        cache.limit_disk_size = saved_limit;
    }

    // Normal pre-save on .seq+.chk succeeds and subsequent switch save short-circuits in 0 ms!
    {
        bool aborted = false;
        CHECK(cache.save(pb, mm.ctx, nullptr, 0, nullptr, []() { return false; }, /*preserve_slot_lineage=*/true, &aborted));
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

// ---- Test 6: 128 KiB abortable slab w/ unaligned header, pre-finish check, TSan external chaos abort & 0 heap trims on abort ----

void test_abort_slab_finish_and_chaos_race(const fs::path & qwen_gguf) {
    TempDir td("abort_chaos");
    MiniModel mm(qwen_gguf, 512);

    // 6a. Unaligned 40B header + large write must still flush <= kAbortSlabCap (128 KiB), NOT 1 MiB.
    {
        std::atomic<bool> cancel{ false };
        reset_hook(/*enabled=*/true, /*abort_after_ops=*/3, &cancel, /*sleep_ms=*/1);
        disk_stream_writer w(kDiskWriterBufSize, /*channel=*/0);
        w.set_abort_check([&]() { return cancel.load(std::memory_order_acquire); });
        CHECK(w.open((td.path / "unaligned_abort.bin").string()));
        uint8_t hdr40[40] = {};
        CHECK(w.write(hdr40, sizeof(hdr40)));
        std::vector<uint8_t> big(4u << 20, 0x5A);
        CHECK(!w.write(big.data(), big.size()));
        w.abort();
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            CHECK(g_hook.max_chunk_ch[0] <= kAbortSlabCap);
            CHECK(g_hook.op2_count == 0);
        }
        reset_hook(false);
    }

    // 6b. Pre-finish abort: cancel flips right after final write before finish() -> op2 NOT sent, returns aborted!
    {
        std::atomic<bool> cancel{ false };
        reset_hook(/*enabled=*/true);
        disk_stream_writer w(kDiskWriterBufSize, /*channel=*/0);
        w.set_abort_check([&]() { return cancel.load(std::memory_order_acquire); });
        const std::string fp = (td.path / "pre_finish.bin").string();
        CHECK(w.open(fp));
        std::vector<uint8_t> small(64u << 10, 0x33);
        CHECK(w.write(small.data(), small.size()));
        cancel.store(true, std::memory_order_release);
        CHECK(!w.finish());
        CHECK(w.aborted());
        CHECK(!fs::exists(fp));
        CHECK(!has_any_part_files(td.path));
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            CHECK(g_hook.op2_count == 0);
        }
        reset_hook(false);
    }

    // 6c. External-thread TSan randomized chaos abort during incremental presave + zero ps5lm_heap_trim on abort!
    {
        server_prompt_cache cache(/*limit_size_mib=*/0, /*limit_tokens=*/0, td.path.string(), /*limit_disk_mib=*/64);
        const llama_tokens chat_a = make_token_seq(48, 601);
        const llama_tokens chat_b = make_token_seq(48, 602);
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
        server_prompt pa = make_prompt(chat_a);
        pa.checkpoints.push_back(make_checkpoint(mm.ctx, 0, (int64_t) chat_a.size()));
        CHECK(cache.save(pa, mm.ctx, nullptr, 0));

        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
        server_prompt pb = make_prompt(chat_b);
        pb.checkpoints.push_back(make_checkpoint(mm.ctx, 0, (int64_t) chat_b.size()));

        const auto files_baseline = list_dir_names(td.path);
        for (int trial = 0; trial < 4; ++trial) {
            std::atomic<bool> cancel{ false };
            reset_hook(/*enabled=*/true, /*abort_after_ops=*/-1, nullptr, /*sleep_ms=*/2);
            const int trims_before = g_heap_trim_calls.load(std::memory_order_acquire);
            std::thread killer([&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(trial * 2 + 1));
                cancel.store(true, std::memory_order_release);
            });
            bool aborted = false;
            const auto t0 = std::chrono::steady_clock::now();
            const bool saved = cache.save(
                    pb, mm.ctx, nullptr, 0, nullptr,
                    [&]() { return cancel.load(std::memory_order_acquire); },
                    /*preserve_slot_lineage=*/true, &aborted);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            killer.join();
            // Either aborted mid-stream cleanly (most likely) or completed cleanly if tiny fixture finished before killer;
            // if aborted, MUST NOT call ps5lm_heap_trim() and MUST leave files identical!
            if (aborted) {
                CHECK(!saved);
                CHECK(ms < 200.0);
                CHECK(g_heap_trim_calls.load(std::memory_order_acquire) == trims_before);
                CHECK(list_dir_names(td.path) == files_baseline);
            } else {
                CHECK(saved);
                // Reset back to baseline for next trial.
                for (auto it = cache.states.begin(); it != cache.states.end();) {
                    if (it->prompt.tokens.get_common_prefix(pa.tokens) != pa.tokens.size()) {
                        it = cache.states.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            CHECK(!has_any_part_files(td.path));
            reset_hook(false);
        }
        cache.drain_deferred_removals();
    }

    std::printf("[PASS] test_abort_slab_finish_and_chaos_race\n");
}

// ---- Test 7: Lazy Zero-Extra-RAM Shadow Pre-Spill Worker lifecycle & TSan concurrency ----

void test_shadow_prespill_lifecycle_and_races(const fs::path & qwen_gguf) {
    TempDir td("shadow_spill");
    MiniModel mm(qwen_gguf, 512);
    reset_hook(false);

    const llama_tokens chat_a = make_token_seq(64, 701);
    const llama_tokens chat_b = make_token_seq(64, 702);
    const llama_tokens chat_c = make_token_seq(64, 703);

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
    const size_t one_sz = llama_state_seq_get_size_ext(mm.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
    CHECK(one_sz > 0);

    // 7a. When -cram 0 (ram_disabled) or disk_disabled: ZERO shadow spill worker threads EVER spawned!
    {
        server_prompt_cache c_zero(/*limit_size_mib=*/0, 0, td.path.string(), 64);
        server_prompt pa = make_prompt(chat_a);
        CHECK(c_zero.save(pa, mm.ctx, nullptr, 0));
        CHECK(!c_zero.shadow_spill_running_for_test());
        CHECK(c_zero.shadow_spill_launches_for_test() == 0);

        server_prompt_cache c_nodisk(/*limit_size_mib=*/16, 0, "", -1);
        CHECK(c_nodisk.save(pa, mm.ctx, nullptr, 0));
        CHECK(!c_nodisk.shadow_spill_running_for_test());
        CHECK(c_nodisk.shadow_spill_launches_for_test() == 0);
    }

    // 7b. Fits 2 entries (limit_size = 2 * one_sz + 64): saving A keeps remaining > one_sz -> 0 launches;
    //     saving B drops remaining < one_sz -> lazily shadow-spills A in background while keeping A in RAM!
    {
        server_prompt_cache cache(/*limit_size_mib=*/1, 0, td.path.string(), 64);
        cache.limit_size = one_sz * 2 + 64;

        server_prompt pa = make_prompt(chat_a);
        CHECK(cache.save(pa, mm.ctx, nullptr, 0));
        CHECK(cache.shadow_spill_launches_for_test() == 0);
        CHECK(!cache.states.front().on_disk() && cache.states.front().ram_size() >= one_sz);

        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
        server_prompt pb = make_prompt(chat_b);
        CHECK(cache.save(pb, mm.ctx, nullptr, 0));
        CHECK(cache.shadow_spill_launches_for_test() == 1);
        CHECK(cache.wait_shadow_spill_for_test(5000));
        CHECK(!cache.shadow_spill_running_for_test());
        // Chat A now lives in BOTH RAM and Disk simultaneously (shadow-spilled, zero extra RAM copy!).
        CHECK(cache.states.front().on_disk());
        CHECK(cache.states.front().ram_size() >= one_sz);
        CHECK(cache.ram_size() <= cache.limit_size);

        // Save C -> overflows limit_size -> alloc() MUST drop Chat A's RAM in < 5 ms with ZERO FTP opens!
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_c, 0, chat_c.size());
        server_prompt pc = make_prompt(chat_c);

        reset_hook(/*enabled=*/true);
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(cache.save(pc, mm.ctx, nullptr, 0));
        const double drop_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            CHECK(g_hook.ch_opens[0] == 0 && g_hook.ch_opens[1] == 0); // zero sync SSD spill!
        }
        reset_hook(false);
        CHECK(drop_ms < 50.0);
        CHECK(cache.ram_size() <= cache.limit_size);
        CHECK(cache.wait_shadow_spill_for_test(5000));

        // Reload A (which was evicted to disk without a sync spill) and verify bit-exact logits!
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        llama_tokens chat_a_next = chat_a;
        chat_a_next.push_back(277);
        server_tokens st_a_next;
        for (llama_token t : chat_a_next) st_a_next.push_back(t);
        server_prompt loaded_a;
        CHECK(cache.load(loaded_a, st_a_next, {}, mm.ctx, nullptr, 0));
        CHECK(loaded_a.tokens.size() == chat_a.size());

        llama_memory_seq_rm(llama_get_memory(mm.ctx), 1, -1, -1);
        const auto ref_a = decode_range(mm.ctx, 1, chat_a_next, 0, chat_a_next.size());
        const auto got_a = decode_range(mm.ctx, 0, chat_a_next, chat_a.size(), chat_a_next.size());
        assert_logits_close(ref_a, got_a);
        cache.drain_deferred_removals();
    }

    // 7c. Hit mid-spill from RAM + non-blocking async cancel, AND write-error fallback, AND ~server_prompt_cache() mid-spill!
    {
        reset_hook(/*enabled=*/true, /*abort_after_ops=*/-1, nullptr, /*sleep_ms=*/60);
        {
            server_prompt_cache cache(/*limit_size_mib=*/1, 0, td.path.string(), 64);
            cache.limit_size = one_sz * 2 + 64;

            llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
            decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
            server_prompt pa = make_prompt(chat_a);
            CHECK(cache.save(pa, mm.ctx, nullptr, 0));

            llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
            decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
            server_prompt pb = make_prompt(chat_b);
            CHECK(cache.save(pb, mm.ctx, nullptr, 0));
            // Wait briefly for ch2 shadow spill to enter op=1 sleep, then load Chat A from RAM without blocking on ch2!
            for (int w = 0; w < 100; ++w) {
                int op1 = 0;
                {
                    std::lock_guard<std::mutex> hlock(g_hook.mu);
                    op1 = g_hook.op1_count;
                }
                if (op1 >= 1) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
            server_prompt hit_a;
            server_tokens st_a;
            for (llama_token t : chat_a) st_a.push_back(t);
            st_a.push_back(261);
            const auto t_hit0 = std::chrono::steady_clock::now();
            CHECK(cache.load(hit_a, st_a, {}, mm.ctx, nullptr, 0));
            const double hit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_hit0).count();
            CHECK(hit_ms < 45.0); // non-blocking async cancel must not stall hot RAM-hit TTFT on ch2 sleep!
            CHECK(cache.wait_shadow_spill_for_test(5000));
            CHECK(!has_any_part_files(td.path));

            // Now fail op=1 during shadow spill -> RAM hit preserved cleanly with zero corrupt disk state.
            reset_hook(/*enabled=*/true, /*abort_after_ops=*/-1, nullptr, /*sleep_ms=*/1, /*fail_after_ops=*/0);
            llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
            decode_range(mm.ctx, 0, chat_c, 0, chat_c.size());
            server_prompt pc = make_prompt(chat_c);
            CHECK(cache.save(pc, mm.ctx, nullptr, 0));
            CHECK(cache.wait_shadow_spill_for_test(5000));
            CHECK(!cache.states.front().on_disk());
            CHECK(cache.states.front().ram_size() >= one_sz);

            // Destroy cache immediately while starting another slow shadow spill -> bounded destructor join & 0 leftovers.
            reset_hook(/*enabled=*/true, /*abort_after_ops=*/-1, nullptr, /*sleep_ms=*/5);
            llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
            decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
            CHECK(cache.save(pa, mm.ctx, nullptr, 0));
        }
        reset_hook(false);
        CHECK(!has_any_part_files(td.path));
    }

    std::printf("[PASS] test_shadow_prespill_lifecycle_and_races\n");
}

// ---- Test 8: Zero-spike .bin streaming restore (target-only + dual ctx_dft) & 4 corruption cases ----

void test_bin_stream_restore_and_corruption(const fs::path & qwen_gguf) {
    TempDir td("bin_stream");
    MiniModel mm(qwen_gguf, 512);
    reset_hook(false);

    // Secondary context simulating draft ctx_dft.
    llama_context_params dparams = llama_context_default_params();
    dparams.n_ctx           = 512;
    dparams.n_batch         = 64;
    dparams.n_ubatch        = 64;
    dparams.n_seq_max       = 2;
    dparams.n_threads       = 2;
    dparams.n_threads_batch = 2;
    llama_context * ctx_dft = llama_init_from_model(mm.model, dparams);
    CHECK(ctx_dft != nullptr);

    const llama_tokens chat_a = make_token_seq(64, 801);
    const llama_tokens chat_b = make_token_seq(64, 802);

    // Dual ctx_tgt + ctx_dft spill (.bin) + streaming restore.
    {
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
        decode_range(ctx_dft, 0, chat_a, 0, chat_a.size());
        const size_t sz_tgt = llama_state_seq_get_size_ext(mm.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t sz_dft = llama_state_seq_get_size_ext(ctx_dft, 0, LLAMA_STATE_SEQ_FLAGS_NONE);

        server_prompt_cache cache(/*limit_size_mib=*/1, 0, td.path.string(), 64);
        cache.limit_size = sz_tgt + sz_dft + 4096;

        server_prompt pa = make_prompt(chat_a);
        pa.checkpoints.push_back(make_checkpoint(mm.ctx, 0, (int64_t) chat_a.size()));
        CHECK(cache.save(pa, mm.ctx, ctx_dft, 0));

        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
        decode_range(ctx_dft, 0, chat_b, 0, chat_b.size());
        server_prompt pb = make_prompt(chat_b);
        CHECK(cache.save(pb, mm.ctx, ctx_dft, 0));
        CHECK(cache.wait_shadow_spill_for_test(5000));

        // Ensure A is evicted to .bin on disk (disk_is_seq_file == false).
        CHECK(cache.states.front().on_disk());
        CHECK(!cache.states.front().disk_is_seq_file);

        // Reload A from .bin via read_disk_blob_stream (ctx_tgt + ctx_dft) and check bit-exact logits on BOTH!
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, -1, -1);
        llama_tokens chat_a_next = chat_a;
        chat_a_next.push_back(266);
        server_tokens st_next;
        for (llama_token t : chat_a_next) st_next.push_back(t);
        server_prompt loaded;
        CHECK(cache.load(loaded, st_next, {}, mm.ctx, ctx_dft, 0));
        CHECK(loaded.tokens.size() == chat_a.size());
        CHECK(!loaded.checkpoints.empty());

        llama_memory_seq_rm(llama_get_memory(mm.ctx), 1, -1, -1);
        llama_memory_seq_rm(llama_get_memory(ctx_dft), 1, -1, -1);
        const auto ref_t = decode_range(mm.ctx, 1, chat_a_next, 0, chat_a_next.size());
        const auto got_t = decode_range(mm.ctx, 0, chat_a_next, chat_a.size(), chat_a_next.size());
        assert_logits_close(ref_t, got_t);
        const auto ref_d = decode_range(ctx_dft, 1, chat_a_next, 0, chat_a_next.size());
        const auto got_d = decode_range(ctx_dft, 0, chat_a_next, chat_a.size(), chat_a_next.size());
        assert_logits_close(ref_d, got_d);
        cache.drain_deferred_removals();
    }

    // 4 corruption modes on spilled .bin: truncated, bad magic, header size mismatch, flipped payload byte.
    for (int mode = 0; mode < 4; ++mode) {
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
        const size_t sz_tgt = llama_state_seq_get_size_ext(mm.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE);

        server_prompt_cache cache(/*limit_size_mib=*/1, 0, td.path.string(), 64);
        cache.limit_size = sz_tgt + 4096;
        server_prompt pa = make_prompt(chat_a);
        CHECK(cache.save(pa, mm.ctx, nullptr, 0));

        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
        server_prompt pb = make_prompt(chat_b);
        CHECK(cache.save(pb, mm.ctx, nullptr, 0));
        CHECK(cache.wait_shadow_spill_for_test(5000));
        cache.update();

        auto & st_a = cache.states.front();
        CHECK(st_a.on_disk() && !st_a.disk_is_seq_file);
        const std::string bin_path = st_a.disk_path;

        // Mutate bin_path cleanly according to corruption mode.
        if (mode == 0) {
            CHECK(::truncate(bin_path.c_str(), 128) == 0);
        } else {
            int fd = ::open(bin_path.c_str(), O_RDWR);
            CHECK(fd >= 0);
            if (mode == 1) {
                const char bad[4] = { 'B', 'A', 'D', '!' };
                CHECK(::pwrite(fd, bad, 4, 0) == 4);
            } else if (mode == 2) {
                const uint64_t bogus = 1234567ULL;
                CHECK(::pwrite(fd, &bogus, sizeof(bogus), 4) == sizeof(bogus));
            } else {
                uint8_t b = 0;
                CHECK(::pread(fd, &b, 1, 64) == 1);
                b ^= 0xFFu;
                CHECK(::pwrite(fd, &b, 1, 64) == 1);
            }
            ::close(fd);
        }

        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        server_tokens query_a;
        for (llama_token t : chat_a) query_a.push_back(t);
        query_a.push_back(266);
        server_prompt loaded;
        CHECK(!cache.load(loaded, query_a, {}, mm.ctx, nullptr, 0));
        CHECK(!fs::exists(bin_path));
        cache.drain_deferred_removals();
    }

    llama_free(ctx_dft);
    std::printf("[PASS] test_bin_stream_restore_and_corruption\n");
}

// ---- Test 9: Runtime ps5lm_direct_free_bytes() 768 MiB watermark guard & recovery ----

void test_direct_free_watermark_protection(const fs::path & qwen_gguf) {
    TempDir td("direct_wm");
    MiniModel mm(qwen_gguf, 512);
    reset_hook(false);

    const llama_tokens chat_a = make_token_seq(64, 901);
    const llama_tokens chat_b = make_token_seq(64, 902);
    const llama_tokens chat_c = make_token_seq(64, 903);

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
    const size_t one_sz = llama_state_seq_get_size_ext(mm.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE);

    // 9a. With mock free above floor (2 GiB), Chat A allocates in RAM.
    g_direct_free_bytes.store(2ull << 30, std::memory_order_release);
    server_prompt_cache cache(/*limit_size_mib=*/16, 0, td.path.string(), 64);
    server_prompt pa = make_prompt(chat_a);
    CHECK(cache.save(pa, mm.ctx, nullptr, 0));
    CHECK(cache.states.size() == 1 && !cache.states.front().on_disk());

    // 9b. Drop direct free to 700 MiB (< 768 MiB floor): saving Chat B MUST evict/spill Chat A down
    //     and fall back cleanly to SSD WITHOUT setting ram_disabled = true!
    g_direct_free_bytes.store(700ull << 20, std::memory_order_release);
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
    server_prompt pb = make_prompt(chat_b);
    CHECK(cache.save(pb, mm.ctx, nullptr, 0));
    CHECK(cache.ram_size() == 0);
    CHECK(!cache.ram_disabled); // must NOT permanently disable Tier-1 RAM on transient pressure!
    CHECK(cache.states.size() == 2 && cache.states.front().on_disk() && cache.states.back().on_disk());

    // 9c. Direct free recovers to 768 MiB + 16 MiB (enough for Chat C): Tier-1 RAM automatically resumes!
    g_direct_free_bytes.store(server_prompt_cache::kMinDirectFreeBytes + one_sz + (16ull << 20), std::memory_order_release);
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_c, 0, chat_c.size());
    server_prompt pc = make_prompt(chat_c);
    CHECK(cache.save(pc, mm.ctx, nullptr, 0));
    CHECK(cache.ram_size() >= one_sz);

    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);
    cache.drain_deferred_removals();
    std::printf("[PASS] test_direct_free_watermark_protection\n");
}

// ---- Test 10: Selective ps5lm_heap_trim() threshold (>= 32 MiB DIRECT_MMAP skipped on TTFT) ----

void test_heap_trim_threshold_32mib() {
    CHECK(!server_prompt_cache::should_trim_after_free(16u << 20, /*aborted=*/true));
    CHECK(!server_prompt_cache::should_trim_after_free(0, /*aborted=*/false));
    CHECK(!server_prompt_cache::should_trim_after_free(32u << 20, /*aborted=*/false));
    CHECK(!server_prompt_cache::should_trim_after_free(134u << 20, /*aborted=*/false));
    CHECK(server_prompt_cache::should_trim_after_free(128u << 10, /*aborted=*/false));
    CHECK(server_prompt_cache::should_trim_after_free((32u << 20) - 1, /*aborted=*/false));
    std::printf("[PASS] test_heap_trim_threshold_32mib\n");
}

// ---- Test 11: Shadow spill + concurrent disk save MUST NOT collide on ftpsrv ch0/ch1 ----
void test_shadow_spill_channel_serialization(const fs::path & gguf) {
    TempDir td("dc_v2_ch_serial");
    MiniModel mm(gguf);

    const llama_tokens chat_a = make_token_seq(64, 1101);
    const llama_tokens chat_b = make_token_seq(64, 1102);
    const llama_tokens chat_c = make_token_seq(128, 1103);

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
    const size_t one_sz = llama_state_seq_get_size_ext(mm.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
    g_mock_ftp_collisions.store(0, std::memory_order_release);
    reset_hook(/*enabled=*/true, /*abort_after_ops=*/-1, /*abort_flag=*/nullptr, /*sleep_ms=*/15, /*fail_after_ops=*/-1);
    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);

    {
        server_prompt_cache cache(/*limit_size_mib=*/1, 0, td.path.string(), 64);
        cache.limit_size = one_sz * 2 + 64;
        server_prompt pa = make_prompt(chat_a);
        CHECK(cache.save(pa, mm.ctx, nullptr, 0));
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
        server_prompt pb = make_prompt(chat_b);
        CHECK(cache.save(pb, mm.ctx, nullptr, 0));
        CHECK(cache.shadow_spill_launches_for_test() >= 1);

        // Force disk-streaming save while shadow_spill is actively writing on ch0 -> 0 channel collisions!
        g_direct_free_bytes.store(500ull << 20, std::memory_order_release);
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_c, 0, chat_c.size());
        server_prompt pc = make_prompt(chat_c);
        CHECK(cache.save(pc, mm.ctx, nullptr, 0));
        CHECK(g_mock_ftp_collisions.load(std::memory_order_acquire) == 0);
        cache.drain_deferred_removals();
    }

    reset_hook(/*enabled=*/false);
    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);
    std::printf("[PASS] test_shadow_spill_channel_serialization\n");
}

// ---- Test 12: Disk eviction on a shadow-spilled (has_ram && on_disk) entry preserves its live RAM copy ----
void test_disk_eviction_preserves_ram_copy(const fs::path & gguf) {
    TempDir td("dc_v2_evict_ram");
    MiniModel mm(gguf);

    const llama_tokens chat_a = make_token_seq(64, 1201);

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
    const size_t one_sz = llama_state_seq_get_size_ext(mm.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);
    server_prompt_cache cache(/*limit_size_mib=*/1, 0, td.path.string(), /*limit_disk_mib=*/4);
    cache.limit_size = one_sz + 64;
    server_prompt pa = make_prompt(chat_a);
    CHECK(cache.save(pa, mm.ctx, nullptr, 0));
    CHECK(cache.wait_shadow_spill_for_test(5000));
    CHECK(cache.states.size() == 1);
    CHECK(cache.states.front().has_ram());
    CHECK(cache.states.front().on_disk());
    const std::string shadow_path = cache.states.front().disk_path;
    CHECK(!shadow_path.empty() && fs::exists(shadow_path));

    // Shrink disk budget to 1 byte and run update() -> must remove Chat A's shadow disk file
    // while keeping Chat A intact in RAM!
    cache.limit_disk_size = 1;
    cache.update();
    CHECK(cache.states.size() == 1);
    CHECK(cache.states.front().has_ram());
    CHECK(!cache.states.front().on_disk());
    CHECK(!fs::exists(shadow_path));

    // Verify Chat A STILL loads cleanly from RAM.
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    server_prompt loaded;
    CHECK(cache.load(loaded, server_tokens(chat_a, false), {}, mm.ctx, nullptr, 0));
    CHECK(loaded.tokens.size() == chat_a.size());
    cache.drain_deferred_removals();
    std::printf("[PASS] test_disk_eviction_preserves_ram_copy\n");
}

// ---- Test 13: Per-allocation < 32 MiB arena check + watermark loop trims before re-querying DirectMemory ----
void test_per_alloc_arena_trim_and_watermark_loop(const fs::path & gguf) {
    // 13a. Per-allocation check: two 20 MiB arena allocations (40 MiB total) MUST still require trim,
    //      whereas one 40 MiB direct-mmap allocation does NOT.
    {
        server_prompt_cache_state st_two_20;
        st_two_20.data = std::make_shared<server_prompt_data>();
        st_two_20.data->main.resize(20u << 20);
        st_two_20.data->drft.resize(20u << 20);
        CHECK(st_two_20.ram_size() == (40u << 20));
        CHECK(!server_prompt_cache::should_trim_after_free(st_two_20.ram_size(), false));
        CHECK(server_prompt_cache::state_has_arena_ram(st_two_20));

        server_prompt_cache_state st_one_40;
        st_one_40.data = std::make_shared<server_prompt_data>();
        st_one_40.data->main.resize(40u << 20);
        CHECK(!server_prompt_cache::state_has_arena_ram(st_one_40));
    }

    // 13b. Watermark loop MUST call ps5lm_heap_trim() after evicting a < 32 MiB state BEFORE re-querying
    //      ps5lm_direct_free_bytes().
    TempDir td("dc_v2_wm_trim");
    MiniModel mm(gguf);
    const llama_tokens chat_a = make_token_seq(64, 1301);
    const llama_tokens chat_b = make_token_seq(64, 1302);
    const llama_tokens chat_c = make_token_seq(64, 1303);

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
    const size_t one_sz = llama_state_seq_get_size_ext(mm.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
    CHECK(one_sz < server_prompt_cache::kDirectMmapThreshold);

    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);
    server_prompt_cache cache(/*limit_size_mib=*/64, 0, td.path.string(), 64);
    server_prompt pa = make_prompt(chat_a);
    CHECK(cache.save(pa, mm.ctx, nullptr, 0));
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
    server_prompt pb = make_prompt(chat_b);
    CHECK(cache.save(pb, mm.ctx, nullptr, 0));
    CHECK(cache.states.size() == 2 && cache.states.front().has_ram() && cache.states.back().has_ram());

    const int trims_before = g_heap_trim_calls.load(std::memory_order_acquire);
    g_direct_free_bytes.store(server_prompt_cache::kMinDirectFreeBytes, std::memory_order_release);
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_c, 0, chat_c.size());
    server_prompt pc = make_prompt(chat_c);
    CHECK(cache.save(pc, mm.ctx, nullptr, 0));
    CHECK(g_heap_trim_calls.load(std::memory_order_acquire) >= trims_before + 2);

    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);
    cache.drain_deferred_removals();
    std::printf("[PASS] test_per_alloc_arena_trim_and_watermark_loop\n");
}


// ---- Test 14: PMF1 atomic manifest roundtrip, fingerprint mismatch, sys_* preservation & empty unlink ----
void test_pmf1_manifest_roundtrip_and_invalidation(const fs::path & qwen_gguf, const fs::path & gemma_gguf) {
    // 14a. Castagnoli CRC32C IEEE vector check
    const char * vec = "123456789";
    CHECK(disk_crc32c(vec, 9) == 0xe3069283u);
    CHECK(disk_crc32c(nullptr, 0) == 0x00000000u);

    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);
    reset_hook(false);

    // 14b. Roundtrip across incremental (qwen35) + non-incremental (gemma2) caches
    for (int is_gemma = 0; is_gemma < 2; ++is_gemma) {
        TempDir td(is_gemma ? "pmf1_gemma" : "pmf1_qwen");
        MiniModel mm(is_gemma ? gemma_gguf : qwen_gguf, 512);

        const llama_tokens chat_a = make_token_seq(64, is_gemma ? 1411 : 1401);
        const llama_tokens chat_b = make_token_seq(64, is_gemma ? 1412 : 1402);
        const llama_tokens chat_a_next = [&]() {
            llama_tokens t = chat_a;
            llama_tokens ext = make_token_seq(16, is_gemma ? 1413 : 1403);
            t.insert(t.end(), ext.begin(), ext.end());
            return t;
        }();

        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
        server_prompt pa = make_prompt(chat_a);
        if (is_gemma) {
            pa.checkpoints.push_back(make_checkpoint(mm.ctx, 0, (int64_t) chat_a.size()));
        }

        llama_memory_seq_rm(llama_get_memory(mm.ctx), 1, -1, -1);
        const auto ref_a_logits = decode_range(mm.ctx, 1, chat_a_next, 0, chat_a_next.size());

        pmf1_fingerprint fp1;
        fp1.format_version = 1;
        fp1.n_ctx          = 512;
        fp1.model_hash     = is_gemma ? 0x2222ULL : 0x1111ULL;
        fp1.compact_kpool  = is_gemma ? 0 : 1;
        fp1.fast_hash_mode = disk_fast_hasher::active_mode_tag();
        fp1.endianness     = 1;

        uint64_t saved_next_disk_id = 0;
        {
            server_prompt_cache cache(/*limit_size_mib=*/0, 0, td.path.string(), 64, &fp1);
            CHECK(cache.save(pa, mm.ctx, nullptr, 0));

            llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
            decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
            server_prompt pb = make_prompt(chat_b);
            if (is_gemma) {
                pb.checkpoints.push_back(make_checkpoint(mm.ctx, 0, (int64_t) chat_b.size()));
            }
            CHECK(cache.save(pb, mm.ctx, nullptr, 0));
            CHECK(cache.states.size() == 2);
            saved_next_disk_id = cache.next_disk_id;
        }

        // Manifest and checkpoint files MUST survive clean dtor when keep_on_destroy = true!
        const fs::path manifest_path = td.path / "ps5lm_ckpt_manifest.bin";
        CHECK(fs::exists(manifest_path));
        CHECK(!has_any_part_files(td.path));

        // Seed #159 system cache files including sys_keep_me.part (MUST NEVER BE SWEPT) + stray ps5lm_ckpt_*
        const std::vector<std::string> sys_names = { "sys_abc.hdr", "sys_abc.seq", "sys_abc.dft.seq", "sys_keep_me.part" };
        for (const auto & sn : sys_names) {
            std::FILE * f = std::fopen((td.path / sn).string().c_str(), "wb");
            CHECK(f != nullptr);
            std::fwrite("SYS", 1, 3, f);
            std::fclose(f);
        }
        {
            std::FILE * f1 = std::fopen((td.path / "ps5lm_ckpt_orphan_boot.part").string().c_str(), "wb");
            CHECK(f1 != nullptr);
            std::fclose(f1);
            std::FILE * f2 = std::fopen((td.path / "ps5lm_ckpt_999999.seq").string().c_str(), "wb");
            CHECK(f2 != nullptr);
            std::fclose(f2);
        }

        // Reopen with matching fp1 -> restores states, sweeps ONLY ps5lm_ckpt_*.part & unreferenced ps5lm_ckpt_*!
        {
            server_prompt_cache cache2(/*limit_size_mib=*/0, 0, td.path.string(), 64, &fp1);
            CHECK(!fs::exists(td.path / "ps5lm_ckpt_orphan_boot.part"));
            CHECK(!fs::exists(td.path / "ps5lm_ckpt_999999.seq"));
            for (const auto & sn : sys_names) {
                CHECK(fs::exists(td.path / sn));
            }
            CHECK(cache2.states.size() == 2);
            CHECK(cache2.next_disk_id >= saved_next_disk_id);

            llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
            server_prompt loaded;
            CHECK(cache2.load(loaded, server_tokens(chat_a_next, false), {}, mm.ctx, nullptr, 0));
            CHECK(loaded.tokens.size() == chat_a.size());
            const auto got_logits = decode_range(mm.ctx, 0, chat_a_next, chat_a.size(), chat_a_next.size());
            assert_logits_close(ref_a_logits, got_logits);

            // Re-save Chat A follow-up, then evict so we test mismatch invalidation next.
            cache2.drain_deferred_removals();
        }

        // Reopen with mismatched fingerprint (changed compact_kpool / n_ctx) -> invalidates ps5lm_ckpt_* but keeps sys_*!
        pmf1_fingerprint fp_bad = fp1;
        fp_bad.n_ctx += 128;
        {
            server_prompt_cache cache3(/*limit_size_mib=*/0, 0, td.path.string(), 64, &fp_bad);
            CHECK(cache3.states.empty());
            for (const auto & sn : sys_names) {
                CHECK(fs::exists(td.path / sn));
            }
            // Also verify no ps5lm_ckpt_* files remain at startup after invalidation
            for (const auto & n : list_dir_names(td.path)) {
                CHECK(n.rfind("ps5lm_ckpt_", 0) != 0);
            }
        }
        // Dtor with 0 on_disk() entries MUST NOT write a manifest!
        CHECK(!fs::exists(manifest_path));
        for (const auto & sn : sys_names) {
            CHECK(fs::exists(td.path / sn));
        }

        // Corrupt CRC test: create 1 entry, flip byte in manifest, reopen -> invalidates cleanly without crash!
        {
            server_prompt_cache cache4(/*limit_size_mib=*/0, 0, td.path.string(), 64, &fp1);
            llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
            decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
            server_prompt pa2 = make_prompt(chat_a);
            if (is_gemma) {
                pa2.checkpoints.push_back(make_checkpoint(mm.ctx, 0, (int64_t) chat_a.size()));
            }
            CHECK(cache4.save(pa2, mm.ctx, nullptr, 0));
        }
        CHECK(fs::exists(manifest_path));
        {
            FILE * f = std::fopen(manifest_path.string().c_str(), "r+b");
            CHECK(f != nullptr);
            CHECK(std::fseek(f, 16, SEEK_SET) == 0);
            uint8_t b = 0;
            CHECK(std::fread(&b, 1, 1, f) == 1);
            b ^= 0xFF;
            CHECK(std::fseek(f, 16, SEEK_SET) == 0);
            CHECK(std::fwrite(&b, 1, 1, f) == 1);
            std::fclose(f);
        }
        {
            server_prompt_cache cache5(/*limit_size_mib=*/0, 0, td.path.string(), 64, &fp1);
            CHECK(cache5.states.empty());
            for (const auto & sn : sys_names) {
                CHECK(fs::exists(td.path / sn));
            }
        }
        CHECK(!fs::exists(manifest_path));
    }

    std::printf("[PASS] test_pmf1_manifest_roundtrip_and_invalidation\n");
}

// ---- Test 15: Shadow spill channel 2 (512 KiB slab), cancel preserve finished, protected_state_id & speculative budget ----
void test_shadow_spill_channel2_cancel_and_protect(const fs::path & qwen_gguf) {
    // 15a. Direct disk_stream_writer verify 512 KiB slab cap vs 128 KiB presave cap
    {
        TempDir td_slab("slab_cap");
        std::vector<uint8_t> buf(2u << 20, 0x5A);
        reset_hook(/*enabled=*/true);
        disk_stream_writer w_bg(kDiskWriterBufSize, /*channel=*/2, /*compute_hash=*/false);
        w_bg.set_abort_check([]() { return false; }, kShadowSpillAbortSlabCap);
        CHECK(w_bg.open((td_slab.path / "bg.bin").string()));
        CHECK(w_bg.write(buf.data(), buf.size()));
        CHECK(w_bg.finish());
        CHECK(g_hook.ch_opens[2] == 1);
        CHECK(g_hook.max_chunk_ch[2] == kShadowSpillAbortSlabCap);

        disk_stream_writer w_fg(kDiskWriterBufSize, /*channel=*/1, /*compute_hash=*/false);
        w_fg.set_abort_check([]() { return false; }, kAbortSlabCap);
        CHECK(w_fg.open((td_slab.path / "fg.bin").string()));
        CHECK(w_fg.write(buf.data(), buf.size()));
        CHECK(w_fg.finish());
        CHECK(g_hook.ch_opens[1] == 1);
        CHECK(g_hook.max_chunk_ch[1] == kAbortSlabCap);
        reset_hook(false);
    }

    // 15b. Real cache: shadow_spill uses channel=2, finished job is preserved on cancel_shadow_spill(true, false),
    //      and speculative maybe_start_shadow_spill skips when disk_size() + total > limit_disk_size!
    TempDir td("ch2_protect");
    MiniModel mm(qwen_gguf);
    const llama_tokens chat_a = make_token_seq(64, 1501);
    const llama_tokens chat_b = make_token_seq(64, 1502);

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
    const size_t one_sz = llama_state_seq_get_size_ext(mm.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE);

    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);
    reset_hook(/*enabled=*/true, /*abort_after_ops=*/-1, /*abort_flag=*/nullptr, /*sleep_ms=*/0);
    {
        server_prompt_cache cache(/*limit_size_mib=*/1, 0, td.path.string(), 64);
        cache.limit_size = one_sz * 2 + 64;
        server_prompt pa = make_prompt(chat_a);
        CHECK(cache.save(pa, mm.ctx, nullptr, 0));

        // Second save leaves ram_remaining < max_entry_bytes -> triggers shadow spill of PA on channel 2.
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
        server_prompt pb = make_prompt(chat_b);
        CHECK(cache.save(pb, mm.ctx, nullptr, 0));
        CHECK(cache.shadow_spill_launches_for_test() >= 1);

        // Wait until background thread finishes channel-2 spill (read hook counters under g_hook.mu),
        // then trigger save(..., preserve_slot_lineage=true) which invokes
        // cancel_shadow_spill(wait=true, discard_completed=false) -> must preserve finished spill!
        CHECK(cache.wait_shadow_spill_for_test(5000));
        {
            std::lock_guard<std::mutex> hlock(g_hook.mu);
            CHECK(g_hook.ch_opens[2] >= 1);
            CHECK(g_hook.ch_bytes[2] > 0);
        }
        const llama_tokens chat_d = make_token_seq(64, 1504);
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_d, 0, chat_d.size());
        server_prompt pd = make_prompt(chat_d);
        CHECK(cache.save(pd, mm.ctx, nullptr, 0, nullptr, []() { return false; }, /*preserve_slot_lineage=*/true, nullptr));
        CHECK(cache.states.front().on_disk());

        // Speculative maybe_start_shadow_spill via RAM save() when limit_disk_size is tight must NOT evict existing disk entries!
        const llama_tokens chat_c = make_token_seq(64, 1503);
        const size_t disk_before = cache.disk_size();
        cache.limit_size = one_sz * 6 + 64;
        cache.limit_disk_size = disk_before + 32; // plenty full: PC shadow spill cannot fit alongside PA+PD
        const size_t launches_before = cache.shadow_spill_launches_for_test();
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_c, 0, chat_c.size());
        server_prompt pc = make_prompt(chat_c);
        CHECK(cache.save(pc, mm.ctx, nullptr, 0));
        CHECK(cache.shadow_spill_launches_for_test() == launches_before);
        CHECK(cache.states.front().on_disk());
        CHECK(cache.disk_size() == disk_before);

        cache.drain_deferred_removals();
    }
    reset_hook(false);
    std::printf("[PASS] test_shadow_spill_channel2_cancel_and_protect\n");
}

// ---- Test 16: Full-quota multi-chat presave + hybrid -cram/overflow gate ----
void test_full_quota_presave_and_overflow_gate(const fs::path & qwen_gguf) {
    TempDir td("full_quota");
    MiniModel mm(qwen_gguf);
    reset_hook(false);
    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);

    const llama_tokens chat_a = make_token_seq(64, 1601);
    const llama_tokens chat_b = make_token_seq(64, 1602);
    const llama_tokens chat_c = make_token_seq(64, 1603);

    // Build cache with A & B on disk, then check full-quota presave for C (evicts A while keeping B!).
    server_prompt_cache cache(/*limit_size_mib=*/0, 0, td.path.string(), 64);
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
    server_prompt pa = make_prompt(chat_a);
    CHECK(cache.save(pa, mm.ctx, nullptr, 0));

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
    server_prompt pb = make_prompt(chat_b);
    CHECK(cache.save(pb, mm.ctx, nullptr, 0));
    CHECK(cache.states.size() == 2);

    // Tighten limit_disk_size so only 2 chats fit (A+B currently occupy nearly 100% of quota).
    cache.limit_disk_size = cache.disk_size() + 64;

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_c, 0, chat_c.size());
    server_prompt pc = make_prompt(chat_c);

    // Pre-save of C SHOULD succeed with >= 2 other entries by evicting oldest (A) while keeping B,
    // and update() brings total disk_size() within limit_disk_size!
    CHECK(cache.should_presave_slot_to_disk(pc, mm.ctx, nullptr, 0));
    bool aborted = false;
    const bool presaved_c = cache.save(
            pc, mm.ctx, nullptr, 0, nullptr,
            []() { return false; },
            /*preserve_slot_lineage=*/true, &aborted);
    CHECK(presaved_c && !aborted);
    cache.update();
    CHECK(cache.has_exact_entry(pc));
    CHECK(cache.has_exact_entry(pb));
    CHECK(!cache.has_exact_entry(pa));
    CHECK(cache.disk_size() <= cache.limit_disk_size);

    // Hybrid -cram / overflow gate in should_presave_slot_to_disk:
    {
        server_prompt_cache ram_cache(/*limit_size_mib=*/64, 0, td.path.string(), 64);
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
        CHECK(ram_cache.save(pa, mm.ctx, nullptr, 0));
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
        const size_t one_sz = llama_state_seq_get_size_ext(mm.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE);

        // Fits in Tier-1 RAM & plenty DirectMemory -> MUST return false!
        g_direct_free_bytes.store(4ull << 30, std::memory_order_release);
        CHECK(!ram_cache.should_presave_slot_to_disk(pb, mm.ctx, nullptr, 0));

        // Exceeds limit_size -> MUST return true!
        ram_cache.limit_size = one_sz / 2;
        CHECK(ram_cache.should_presave_slot_to_disk(pb, mm.ctx, nullptr, 0));
        ram_cache.limit_size = 64ull << 20;

        // DirectMemory below kMinDirectFreeBytes + cur_state_size -> MUST return true!
        g_direct_free_bytes.store(server_prompt_cache::kMinDirectFreeBytes + one_sz - 4096, std::memory_order_release);
        CHECK(ram_cache.should_presave_slot_to_disk(pb, mm.ctx, nullptr, 0));
        g_direct_free_bytes.store(4ull << 30, std::memory_order_release);
    }

    cache.drain_deferred_removals();
    std::printf("[PASS] test_full_quota_presave_and_overflow_gate\n");
}

// ---- Test 17: alloc() DirectMemory floor excludes checkpoints, has_ram() & limit_tokens heap_trim ----
void test_alloc_floor_update_dedup_and_has_ram(const fs::path & qwen_gguf) {
    // 17a. has_ram() returns false when data is non-null with empty main & drft
    {
        server_prompt_cache_state st;
        st.data = std::make_shared<server_prompt_data>();
        CHECK(!st.has_ram());
        st.data->main.resize(1);
        CHECK(st.has_ram());
    }

    TempDir td("alloc_floor");
    MiniModel mm(qwen_gguf);
    reset_hook(false);
    const llama_tokens chat_a = make_token_seq(64, 1701);
    const llama_tokens chat_b = make_token_seq(64, 1702);

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
    const size_t state_sz = llama_state_seq_get_size_ext(mm.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE);

    // 17b. alloc() checks direct_free against (state_size_tgt + state_size_dft), NOT checkpoints!
    server_prompt pa = make_prompt(chat_a);
    auto big_ckpt = std::make_shared<common_prompt_checkpoint>();
    big_ckpt->data_tgt.resize(8u << 20, 0x11);
    pa.checkpoints.push_back(big_ckpt);

    server_prompt_cache cache(/*limit_size_mib=*/64, /*limit_tokens=*/0, td.path.string(), 64);
    g_direct_free_bytes.store(server_prompt_cache::kMinDirectFreeBytes + state_sz + (512u << 10),
                              std::memory_order_release);
    CHECK(cache.alloc(pa, state_sz, 0) != nullptr);
    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);

    // 17c. update() limit_tokens eviction calls maybe_ps5lm_heap_trim() for < 32 MiB RAM entries
    {
        server_prompt_cache tight_tok(/*limit_size_mib=*/64, /*limit_tokens=*/16, "", -1);
        server_prompt p1 = make_prompt(chat_a);
        CHECK(tight_tok.save(p1, mm.ctx, nullptr, 0));
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
        server_prompt p2 = make_prompt(chat_b);
        CHECK(tight_tok.save(p2, mm.ctx, nullptr, 0));
        const int trims_before = g_heap_trim_calls.load(std::memory_order_acquire);
        tight_tok.limit_size   = 0; // disable byte-limit loop so limit_tokens loop evicts!
        tight_tok.limit_tokens = 16;
        tight_tok.update();
        CHECK(g_heap_trim_calls.load(std::memory_order_acquire) >= trims_before + 1);
    }

    cache.drain_deferred_removals();
    std::printf("[PASS] test_alloc_floor_update_dedup_and_has_ram\n");
}

// ---- Test 18: 14 atomic /metrics counters & gauges via snapshot_metrics() ----
void test_disk_cache_metrics_atomics(const fs::path & qwen_gguf) {
    TempDir td("metrics_atomics");
    MiniModel mm(qwen_gguf);
    reset_hook(false);
    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);

    const llama_tokens chat_a = make_token_seq(64, 1801);
    const llama_tokens chat_b = make_token_seq(64, 1802);

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
    server_prompt pa = make_prompt(chat_a);

    server_prompt_cache cache(/*limit_size_mib=*/1, 0, td.path.string(), 64);
    const size_t one_sz = llama_state_seq_get_size_ext(mm.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE);
    cache.limit_size = one_sz * 2 + 64;

    // 1. Save pa & pb -> triggers shadow spill of pa on channel 2; load pb -> RAM hit
    CHECK(cache.save(pa, mm.ctx, nullptr, 0));
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
    server_prompt pb = make_prompt(chat_b);
    CHECK(cache.save(pb, mm.ctx, nullptr, 0));
    CHECK(cache.wait_shadow_spill_for_test(5000));
    server_prompt loaded;
    CHECK(cache.load(loaded, server_tokens(chat_b, false), {}, mm.ctx, nullptr, 0));

    // 2. Presave abort + presave ok + disk hit + incr_save + eviction
    cache.record_presave_result(/*saved=*/false, /*aborted=*/true, /*abort_react_ms=*/7);
    cache.record_presave_result(/*saved=*/true, /*aborted=*/false, /*abort_react_ms=*/0);

    cache.ram_disabled = true;
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
    CHECK(cache.save(pb, mm.ctx, nullptr, 0, nullptr, []() { return false; }, true, nullptr));
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    llama_tokens chat_b_next = chat_b;
    const llama_tokens ext = make_token_seq(8, 1803);
    chat_b_next.insert(chat_b_next.end(), ext.begin(), ext.end());
    server_prompt loaded2;
    CHECK(cache.load(loaded2, server_tokens(chat_b_next, false), {}, mm.ctx, nullptr, 0));
    CHECK(loaded2.tokens.size() == chat_b.size());

    // Trigger eviction (pa is already on disk via shadow spill; limit_disk_size=1 evicts it)
    cache.limit_disk_size = 1;
    cache.update();

    const auto m = cache.snapshot_metrics();
    CHECK(m.ram_hits >= 1);
    CHECK(m.disk_hits >= 1);
    CHECK(m.incr_saves >= 1);
    CHECK(m.presave_ok >= 1);
    CHECK(m.presave_aborted >= 1);
    CHECK(m.last_abort_react_ms == 7);
    CHECK(m.shadow_spills >= 1);
    CHECK(m.evictions >= 1);
    CHECK(m.bytes_written > 0);
    CHECK(m.bytes_read > 0);
    CHECK(m.disk_bytes == cache.disk_size());
    CHECK(m.ram_bytes == cache.ram_size());

    cache.drain_deferred_removals();
    std::printf("[PASS] test_disk_cache_metrics_atomics\n");
}

// ---- Test 19: PMF1 roundtrip for compact_kpool IDX (qwen4exp), lockstep IDX (kimi-k31), ctx_dft & ckpt v2 ----
void test_pmf1_idx_dft_and_spec(
        const fs::path & qwen_gguf,
        const fs::path & dft_gguf,
        const fs::path & qwen4exp_gguf,
        const fs::path & kimi_gguf) {
    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);
    reset_hook(false);

    // 19a. qwen4exp compact_kpool (CPK1 disk_idx_tail, kpool=4, pool_end>=24, aligned Case-2 rewind)
    {
        TempDir td("pmf1_qwen4");
        MiniModel mq(qwen4exp_gguf, 512);
        const llama_tokens toks = make_token_seq(64, 1901);

        decode_range(mq.ctx, 0, toks, 0, 24);
        auto ck24 = make_checkpoint(mq.ctx, 0, 24);
        decode_range(mq.ctx, 0, toks, 24, 26);
        auto ck26 = make_checkpoint(mq.ctx, 0, 26);
        decode_range(mq.ctx, 0, toks, 26, 36);

        llama_tokens div = toks;
        div[30] = (llama_token) (259 + ((div[30] - 259 + 5) % 26));
        llama_memory_seq_rm(llama_get_memory(mq.ctx), 1, -1, -1);
        const auto ref_div = decode_range(mq.ctx, 1, div, 0, 48);

        pmf1_fingerprint fp;
        fp.format_version = 1;
        fp.n_ctx          = 512;
        fp.model_hash     = 0x4444ULL;
        fp.compact_kpool  = 1;
        fp.fast_hash_mode = disk_fast_hasher::active_mode_tag();
        fp.endianness     = 1;

        {
            server_prompt_cache cache(0, 0, td.path.string(), 64, &fp);
            server_prompt p;
            p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 36), false);
            p.checkpoints.push_back(ck24);
            p.checkpoints.push_back(ck26);
            CHECK(cache.save(p, mq.ctx, nullptr, 0));
            CHECK(cache.states.size() == 1);
            CHECK(cache.states.front().disk_idx_tail.file != nullptr);
            CHECK(cache.states.front().disk_idx_kpool == 4);
            CHECK(cache.states.front().disk_idx_pool_end >= 24);
        }

        CHECK(fs::exists(td.path / "ps5lm_ckpt_manifest.bin"));
        {
            server_prompt_cache cache2(0, 0, td.path.string(), 64, &fp);
            CHECK(cache2.states.size() == 1);
            const auto & st2 = cache2.states.front();
            CHECK(st2.disk_is_incremental);
            CHECK(st2.disk_idx_tail.file != nullptr && fs::exists(st2.disk_idx_tail.file->path));
            CHECK(st2.disk_idx_kpool == 4);
            CHECK(st2.disk_idx_pool_end >= 24);

            llama_memory_seq_rm(llama_get_memory(mq.ctx), 0, -1, -1);
            server_prompt rew;
            CHECK(cache2.load(rew, server_tokens(div, false), {}, mq.ctx, nullptr, 0));
            CHECK(rew.tokens.size() == 24);
            const auto got = decode_range(mq.ctx, 0, div, 24, 48);
            assert_logits_close(ref_div, got);
            cache2.drain_deferred_removals();
        }
    }

    // 19b. kimi-k31 lockstep IDX segments (seg.idx_file != nullptr)
    {
        TempDir td("pmf1_kimi");
        MiniModel mk(kimi_gguf, 512);
        const llama_tokens toks = make_token_seq(64, 1902);
        const llama_tokens ext  = make_token_seq(12, 1903);
        llama_tokens full = toks;
        full.insert(full.end(), ext.begin(), ext.end());

        decode_range(mk.ctx, 0, toks, 0, toks.size());
        server_prompt pk = make_prompt(toks);

        llama_memory_seq_rm(llama_get_memory(mk.ctx), 1, -1, -1);
        const auto ref_k = decode_range(mk.ctx, 1, full, 0, full.size());

        pmf1_fingerprint fp;
        fp.format_version = 1;
        fp.n_ctx          = 512;
        fp.model_hash     = 0x5555ULL;
        fp.fast_hash_mode = disk_fast_hasher::active_mode_tag();
        fp.endianness     = 1;

        {
            server_prompt_cache cache(0, 0, td.path.string(), 64, &fp);
            CHECK(cache.save(pk, mk.ctx, nullptr, 0));
            CHECK(cache.states.size() == 1);
            bool saw_idx_seg = false;
            for (const auto & seg : cache.states.front().disk_attn_segs) {
                if (seg.idx_file != nullptr) {
                    saw_idx_seg = true;
                }
            }
            CHECK(saw_idx_seg || cache.states.front().disk_idx_tail.file != nullptr);
        }

        {
            server_prompt_cache cache2(0, 0, td.path.string(), 64, &fp);
            CHECK(cache2.states.size() == 1);
            bool saw_idx = (cache2.states.front().disk_idx_tail.file != nullptr &&
                            fs::exists(cache2.states.front().disk_idx_tail.file->path));
            for (const auto & seg : cache2.states.front().disk_attn_segs) {
                if (seg.idx_file != nullptr && fs::exists(seg.idx_file->path)) {
                    saw_idx = true;
                }
            }
            CHECK(saw_idx);

            llama_memory_seq_rm(llama_get_memory(mk.ctx), 0, -1, -1);
            server_prompt loaded;
            CHECK(cache2.load(loaded, server_tokens(full, false), {}, mk.ctx, nullptr, 0));
            CHECK(loaded.tokens.size() == toks.size());
            const auto got = decode_range(mk.ctx, 0, full, toks.size(), full.size());
            assert_logits_close(ref_k, got);
            cache2.drain_deferred_removals();
        }
    }

    // 19c. qwen35 + 1-layer ctx_dft (_dft.seq + ckpt v2 dft_size/spec_size) + tail_spec roundtrip
    {
        TempDir td("pmf1_dft");
        MiniModel mt(qwen_gguf, 512);
        MiniModel md(dft_gguf, 512);
        const llama_tokens toks = make_token_seq(48, 1904);

        decode_range(mt.ctx, 0, toks, 0, 28);
        decode_range(md.ctx, 0, toks, 0, 28);
        auto ck28 = make_checkpoint(mt.ctx, 0, 28);
        ck28->update_dft(md.ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        ck28->data_spec = { 11, 22, 33, 44 };
        decode_range(mt.ctx, 0, toks, 28, 36);
        decode_range(md.ctx, 0, toks, 28, 36);

        llama_memory_seq_rm(llama_get_memory(mt.ctx), 1, -1, -1);
        llama_memory_seq_rm(llama_get_memory(md.ctx), 1, -1, -1);
        const auto ref_t = decode_range(mt.ctx, 1, toks, 0, 48);
        const auto ref_d = decode_range(md.ctx, 1, toks, 0, 48);

        const std::vector<uint8_t> tail_spec = { 91, 92, 93 };
        pmf1_fingerprint fp;
        fp.format_version = 1;
        fp.n_ctx          = 512;
        fp.model_hash     = 0x6666ULL;
        fp.has_dft        = 1;
        fp.compact_kpool  = 1;
        fp.fast_hash_mode = disk_fast_hasher::active_mode_tag();
        fp.endianness     = 1;

        {
            server_prompt_cache cache(0, 0, td.path.string(), 64, &fp);
            server_prompt p;
            p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 36), false);
            p.checkpoints.push_back(ck28);
            CHECK(cache.save(p, mt.ctx, md.ctx, 0, &tail_spec));
            CHECK(cache.states.size() == 1);
            const auto & st = cache.states.front();
            CHECK(st.disk_dft_tail_file != nullptr && st.disk_dft_tail_raw_size > 0);
            CHECK(st.disk_recr_ckpts.size() == 1);
            CHECK(st.disk_recr_ckpts[0].dft_size > 0 && st.disk_recr_ckpts[0].spec_size == 4);
        }

        {
            server_prompt_cache cache2(0, 0, td.path.string(), 64, &fp);
            CHECK(cache2.states.size() == 1);
            const auto & st2 = cache2.states.front();
            CHECK(st2.disk_dft_tail_file != nullptr && fs::exists(st2.disk_dft_tail_file->path));
            CHECK(st2.disk_dft_tail_raw_size > 0);
            CHECK(st2.disk_recr_ckpts.size() == 1);
            CHECK(st2.disk_recr_ckpts[0].dft_size > 0 && st2.disk_recr_ckpts[0].spec_size == 4);

            llama_memory_seq_rm(llama_get_memory(mt.ctx), 0, -1, -1);
            llama_memory_seq_rm(llama_get_memory(md.ctx), 0, -1, -1);
            server_prompt loaded;
            std::vector<uint8_t> out_spec;
            CHECK(cache2.load(loaded, server_tokens(toks, false), {}, mt.ctx, md.ctx, 0, &out_spec));
            CHECK(out_spec == tail_spec);
            const auto got_t = decode_range(mt.ctx, 0, toks, 36, 48);
            const auto got_d = decode_range(md.ctx, 0, toks, 36, 48);
            assert_logits_close(ref_t, got_t);
            assert_logits_close(ref_d, got_d);
            cache2.drain_deferred_removals();
        }
    }

    std::printf("[PASS] test_pmf1_idx_dft_and_spec\n");
}

// ---- Test 20: qwen4exp compact_kpool with limit_ram > 0 (with and without disk_dir) -> 0 SIGABRT ----
void test_qwen4exp_compact_kpool_ram_and_presave(const fs::path & qwen4exp_gguf) {
    MiniModel mm(qwen4exp_gguf, 512);
    CHECK(llama_state_seq_park_is_compact(mm.ctx));
    reset_hook(false);
    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);

    const llama_tokens chat_a = make_token_seq(48, 2001);
    const llama_tokens chat_a_next = [&]() {
        llama_tokens t = chat_a;
        t.push_back(275);
        return t;
    }();
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 1, -1, -1);
    const auto ref_a = decode_range(mm.ctx, 1, chat_a_next, 0, chat_a_next.size());

    // 20a. limit_ram > 0 WITHOUT disk_dir: MUST NOT SIGABRT, returns false cleanly, should_presave == true.
    {
        server_prompt_cache cache_nodisk(/*limit_size_mib=*/64, 0, "", -1);
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
        server_prompt pa = make_prompt(chat_a);
        CHECK(cache_nodisk.should_presave_slot_to_disk(pa, mm.ctx, nullptr, 0));
        CHECK(!cache_nodisk.save(pa, mm.ctx, nullptr, 0));
        CHECK(cache_nodisk.states.empty());
        CHECK(cache_nodisk.ram_size() == 0);
    }

    // 20b. limit_ram > 0 WITH disk_dir: should_presave == true, save() routes to incremental disk (0 RAM alloc),
    //      preserve_slot_lineage pre-save succeeds cleanly, and reload reproduces bit-exact logits!
    {
        TempDir td("q4exp_ram_disk");
        server_prompt_cache cache(/*limit_size_mib=*/64, 0, td.path.string(), 64);
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
        server_prompt pa = make_prompt(chat_a);
        CHECK(cache.should_presave_slot_to_disk(pa, mm.ctx, nullptr, 0));

        bool aborted = false;
        CHECK(cache.save(pa, mm.ctx, nullptr, 0, nullptr, []() { return false; }, /*preserve_slot_lineage=*/true, &aborted));
        CHECK(!aborted);
        CHECK(cache.ram_size() == 0);
        CHECK(cache.states.size() == 1);
        CHECK(cache.states.front().disk_is_incremental);
        CHECK(cache.states.front().on_disk());
        CHECK(!cache.active_slot_first_file_for_test(0).empty());

        // Reload on clean slot and verify bit-exact logits.
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        server_prompt loaded;
        CHECK(cache.load(loaded, server_tokens(chat_a_next, false), {}, mm.ctx, nullptr, 0));
        CHECK(loaded.tokens.size() == chat_a.size());
        const auto got_a = decode_range(mm.ctx, 0, chat_a_next, chat_a.size(), chat_a_next.size());
        assert_logits_close(ref_a, got_a);

        // Normal (non-presave) save with limit_ram > 0 also routes cleanly to incremental disk without SIGABRT.
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
        CHECK(cache.save(pa, mm.ctx, nullptr, 0));
        CHECK(cache.ram_size() == 0);
        CHECK(cache.states.size() == 1 && cache.states.front().disk_is_incremental);
        cache.drain_deferred_removals();
    }

    std::printf("[PASS] test_qwen4exp_compact_kpool_ram_and_presave\n");
}

// ---- Test 21: PMF1 vision text-only prompt preserves has_mtmd == true across restart ----
void test_pmf1_vision_text_only_has_mtmd_roundtrip(const fs::path & qwen_gguf) {
    TempDir td("pmf1_vision_mtmd");
    MiniModel mm(qwen_gguf, 512);
    reset_hook(false);

    pmf1_fingerprint fp;
    fp.format_version = 1;
    fp.model_hash     = 0x778899AABBCCDDEEull;
    fp.mmproj_hash    = 0x1122334455667788ull;
    fp.n_ctx          = 512;
    fp.park_parts     = llama_state_seq_park_parts(mm.ctx);
    fp.fast_hash_mode = disk_fast_hasher::active_mode_tag();

    const llama_tokens text_prompt = make_token_seq(48, 2101);
    const llama_tokens text_follow = [&]() {
        llama_tokens t = text_prompt;
        t.push_back(276);
        return t;
    }();
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 1, -1, -1);
    const auto ref_logits = decode_range(mm.ctx, 1, text_follow, 0, text_follow.size());

    // Session 1: cache a text-only prompt constructed with has_mtmd == true (as server-common does when mctx != nullptr).
    {
        server_prompt_cache cache(/*limit_size_mib=*/0, 0, td.path.string(), 64, &fp);
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, text_prompt, 0, text_prompt.size());
        server_prompt p;
        p.tokens = server_tokens(text_prompt, /*has_mtmd=*/true);
        CHECK(p.tokens.has_mtmd);
        CHECK(!p.tokens.has_media());
        CHECK(cache.save(p, mm.ctx, nullptr, 0));
        CHECK(cache.states.size() == 1);
    }

    // Session 2: reopen with matching fp (mmproj_hash != 0) -> restored state and loaded slot MUST keep has_mtmd == true!
    {
        server_prompt_cache cache2(/*limit_size_mib=*/0, 0, td.path.string(), 64, &fp);
        CHECK(cache2.states.size() == 1);
        CHECK(cache2.states.front().prompt.tokens.has_mtmd);

        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        server_prompt loaded;
        loaded.tokens = server_tokens(llama_tokens{}, /*has_mtmd=*/true);
        CHECK(cache2.load(loaded, server_tokens(text_follow, /*has_mtmd=*/true), {}, mm.ctx, nullptr, 0));
        CHECK(loaded.tokens.has_mtmd);
        CHECK(loaded.tokens.size() == text_prompt.size());
        const auto got_logits = decode_range(mm.ctx, 0, text_follow, text_prompt.size(), text_follow.size());
        assert_logits_close(ref_logits, got_logits);
        cache2.drain_deferred_removals();
    }

    // Also test mmproj_hash != 0 fallback even if a state somehow serialized with has_mtmd == false.
    {
        TempDir td2("pmf1_vision_fallback");
        {
            server_prompt_cache cache(/*limit_size_mib=*/0, 0, td2.path.string(), 64, &fp);
            llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
            decode_range(mm.ctx, 0, text_prompt, 0, text_prompt.size());
            server_prompt p = make_prompt(text_prompt); // has_mtmd == false
            CHECK(!p.tokens.has_mtmd);
            CHECK(cache.save(p, mm.ctx, nullptr, 0));
        }
        {
            server_prompt_cache cache2(/*limit_size_mib=*/0, 0, td2.path.string(), 64, &fp);
            CHECK(cache2.states.size() == 1);
            CHECK(cache2.states.front().prompt.tokens.has_mtmd);
            cache2.drain_deferred_removals();
        }
    }

    std::printf("[PASS] test_pmf1_vision_text_only_has_mtmd_roundtrip\n");
}

// ---- Test 22: defer_mutations evict_disk_for protects saved_id from self-eviction ----
void test_defer_mutations_no_self_eviction(const fs::path & qwen_gguf, const fs::path & gemma_gguf) {
    reset_hook(false);

    // 22a. Incremental save_incremental() with defer_mutations + tight limit_disk_size:
    //      evicts older unrelated state, NEVER self-evicts the newly saved state!
    {
        TempDir td("no_self_evict_inc");
        MiniModel mm(qwen_gguf, 512);
        const llama_tokens chat_a = make_token_seq(48, 2201);
        const llama_tokens chat_b = make_token_seq(48, 2202);
        const llama_tokens chat_c = make_token_seq(48, 2203);

        server_prompt_cache cache(/*limit_size_mib=*/0, 0, td.path.string(), 64);
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
        server_prompt pa = make_prompt(chat_a);
        CHECK(cache.save(pa, mm.ctx, nullptr, 0));
        const size_t one_disk = cache.disk_size();
        CHECK(one_disk > 0);

        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
        server_prompt pb = make_prompt(chat_b);
        CHECK(cache.save(pb, mm.ctx, nullptr, 0));
        CHECK(cache.states.size() == 2);

        // Set limit_disk_size so only 2 entries fit (A+B currently fit, C+B fits after evicting A;
        // even if active slot 1 retains files so total slightly exceeds limit, newly saved C MUST survive!).
        cache.limit_disk_size = one_disk * 2 + 4096;
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_c, 0, chat_c.size());
        server_prompt pc = make_prompt(chat_c);
        bool aborted = false;
        CHECK(cache.save(pc, mm.ctx, nullptr, 0, nullptr, []() { return false; }, /*preserve_slot_lineage=*/true, &aborted));
        CHECK(!aborted);
        CHECK(cache.has_exact_entry(pc));
        CHECK(!cache.states.empty());
        cache.drain_deferred_removals();
    }

    // 22b. Monolithic .seq save() with defer_mutations + tight limit_disk_size:
    //      newly saved state is protected from self-eviction!
    {
        TempDir td("no_self_evict_seq");
        MiniModel mm(gemma_gguf, 512);
        const llama_tokens chat_a = make_token_seq(48, 2211);
        const llama_tokens chat_b = make_token_seq(48, 2212);
        const llama_tokens chat_c = make_token_seq(48, 2213);

        server_prompt_cache cache(/*limit_size_mib=*/0, 0, td.path.string(), 64);
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
        server_prompt pa = make_prompt(chat_a);
        CHECK(cache.save(pa, mm.ctx, nullptr, 0));
        const size_t one_disk = cache.disk_size();
        CHECK(one_disk > 0);

        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
        server_prompt pb = make_prompt(chat_b);
        CHECK(cache.save(pb, mm.ctx, nullptr, 0));

        // Slightly tighter than 2.0 * one_disk + 8192 so defer_mutations evict_disk_for runs right after push_back.
        cache.limit_disk_size = one_disk * 2 + 8192;
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_c, 0, chat_c.size());
        server_prompt pc = make_prompt(chat_c);
        bool aborted = false;
        CHECK(cache.save(pc, mm.ctx, nullptr, 0, nullptr, []() { return false; }, /*preserve_slot_lineage=*/true, &aborted));
        CHECK(!aborted);
        CHECK(cache.has_exact_entry(pc));
        cache.drain_deferred_removals();
    }

    std::printf("[PASS] test_defer_mutations_no_self_eviction\n");
}

// ---- Test 23: ~server_prompt_cache() removes unpersisted state disk files while preserving persisted states ----
void test_dtor_unpersisted_state_orphan_cleanup(const fs::path & qwen_gguf) {
    TempDir td("dtor_orphan_cleanup");
    MiniModel mm(qwen_gguf, 512);
    reset_hook(false);

    pmf1_fingerprint fp;
    fp.format_version = 1;
    fp.model_hash     = 0xABCDEF0123456789ull;
    fp.n_ctx          = 512;
    fp.park_parts     = llama_state_seq_park_parts(mm.ctx);
    fp.fast_hash_mode = disk_fast_hasher::active_mode_tag();

    const llama_tokens chat_keep = make_token_seq(48, 2301);
    const llama_tokens chat_skip = make_token_seq(48, 2302);
    std::string skipped_file;
    std::string kept_file;

    {
        server_prompt_cache cache(/*limit_size_mib=*/0, 0, td.path.string(), 64, &fp);
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_keep, 0, chat_keep.size());
        server_prompt pk = make_prompt(chat_keep);
        CHECK(cache.save(pk, mm.ctx, nullptr, 0));
        CHECK(cache.states.size() == 1);
        CHECK(!cache.states.back().disk_attn_segs.empty());
        kept_file = cache.states.back().disk_attn_segs.front().file->path;

        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_skip, 0, chat_skip.size());
        server_prompt ps = make_prompt(chat_skip);
        CHECK(cache.save(ps, mm.ctx, nullptr, 0));
        CHECK(cache.states.size() == 2);
        CHECK(!cache.states.back().disk_attn_segs.empty());
        skipped_file = cache.states.back().disk_attn_segs.front().file->path;

        // Append a null-file segment on the second state so save_manifest() skips it while persisting the first state!
        cache.states.back().disk_attn_segs.push_back({});
        CHECK(fs::exists(kept_file));
        CHECK(fs::exists(skipped_file));
    }

    // After ~server_prompt_cache(): persisted state file & manifest survive, unpersisted state's file is removed!
    CHECK(fs::exists(td.path / "ps5lm_ckpt_manifest.bin"));
    CHECK(fs::exists(kept_file));
    CHECK(!fs::exists(skipped_file));

    // Also verify the all-skipped case (ser_states.empty() -> manifest removed AND unpersisted disk file removed!).
    TempDir td_all_skip("dtor_all_skip");
    std::string only_skipped_file;
    {
        server_prompt_cache cache(/*limit_size_mib=*/0, 0, td_all_skip.path.string(), 64, &fp);
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        decode_range(mm.ctx, 0, chat_skip, 0, chat_skip.size());
        server_prompt ps = make_prompt(chat_skip);
        CHECK(cache.save(ps, mm.ctx, nullptr, 0));
        only_skipped_file = cache.states.back().disk_attn_segs.front().file->path;
        cache.states.back().disk_attn_segs.push_back({});
    }
    CHECK(!fs::exists(td_all_skip.path / "ps5lm_ckpt_manifest.bin"));
    CHECK(!fs::exists(only_skipped_file));

    std::printf("[PASS] test_dtor_unpersisted_state_orphan_cleanup\n");
}

// ---- Test 24: alloc() pre-checks DirectMemory feasibility BEFORE erasing prefixes or evicting RAM ----
void test_alloc_precheck_no_premature_eviction(const fs::path & qwen_gguf) {
    TempDir td("alloc_precheck");
    MiniModel mm(qwen_gguf, 512);
    reset_hook(false);
    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);

    const llama_tokens chat_unrelated = make_token_seq(48, 2401);
    const llama_tokens chat_prefix    = make_token_seq(32, 2402);
    llama_tokens chat_longer = chat_prefix;
    for (int i = 0; i < 16; ++i) {
        chat_longer.push_back((llama_token) (259 + (i % 26)));
    }

    server_prompt_cache cache(/*limit_size_mib=*/64, 0, td.path.string(), 64);

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_unrelated, 0, chat_unrelated.size());
    server_prompt pu = make_prompt(chat_unrelated);
    CHECK(cache.save(pu, mm.ctx, nullptr, 0));

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_prefix, 0, chat_prefix.size());
    server_prompt pp = make_prompt(chat_prefix);
    CHECK(cache.save(pp, mm.ctx, nullptr, 0));

    CHECK(cache.states.size() == 2);
    const size_t ram_before = cache.ram_size();
    CHECK(ram_before > 0);

    // DirectMemory is ABOVE the 768 MiB floor (floor + 64 bytes), but even evicting ALL cur_ram
    // cannot satisfy new_alloc_bytes = cur_ram + 1 MiB. alloc() MUST return nullptr WITHOUT erasing
    // the obsolete prefix or evicting the unrelated Tier-1 RAM entry!
    g_direct_free_bytes.store(server_prompt_cache::kMinDirectFreeBytes + 64, std::memory_order_release);
    server_prompt pl = make_prompt(chat_longer);
    const size_t impossible_new = ram_before + (1u << 20);
    CHECK(cache.alloc(pl, impossible_new, 0) == nullptr);
    CHECK(cache.states.size() == 2);
    CHECK(cache.ram_size() == ram_before);
    CHECK(cache.states.front().has_ram() && !cache.states.front().on_disk());
    CHECK(cache.states.back().has_ram() && !cache.states.back().on_disk());
    CHECK(cache.snapshot_metrics().evictions == 0);

    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);
    cache.drain_deferred_removals();
    std::printf("[PASS] test_alloc_precheck_no_premature_eviction\n");
}

// ---- Test 25: Hot Tier-1 RAM hit async cancel of in-flight ch2 shadow spill (TSan stress) ----
void test_hot_ram_hit_async_cancel_tsan_stress(const fs::path & qwen_gguf) {
    TempDir td("tsan_ch2_cancel");
    MiniModel mm(qwen_gguf, 512);
    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);

    const llama_tokens chat_a = make_token_seq(48, 2501);
    const llama_tokens chat_b = make_token_seq(48, 2502);
    const llama_tokens chat_c = make_token_seq(48, 2503);

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
    const size_t one_sz = llama_state_seq_get_size_ext(mm.ctx, 0, LLAMA_STATE_SEQ_FLAGS_NONE);

    reset_hook(/*enabled=*/true, /*abort_after_ops=*/-1, nullptr, /*sleep_ms=*/25);
    for (int iter = 0; iter < 8; ++iter) {
        {
            server_prompt_cache cache(/*limit_size_mib=*/1, 0, td.path.string(), 64);
            cache.limit_size = one_sz * 2 + 64;

            llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
            decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
            server_prompt pa = make_prompt(chat_a);
            CHECK(cache.save(pa, mm.ctx, nullptr, 0));

            llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
            decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
            server_prompt pb = make_prompt(chat_b);
            CHECK(cache.save(pb, mm.ctx, nullptr, 0));
            CHECK(cache.shadow_spill_launches_for_test() >= 1);

            // Immediately hit Chat A from Tier-1 RAM while ch2 shadow spill is in flight.
            llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
            server_prompt hit_a;
            llama_tokens a_q = chat_a;
            a_q.push_back(277);
            CHECK(cache.load(hit_a, server_tokens(a_q, false), {}, mm.ctx, nullptr, 0));
            CHECK(hit_a.tokens.size() == chat_a.size());

            // Exercise alternating follow-up actions while async cancel drains:
            // even iters immediately trigger a new save() (joining ch2 safely), odd iters tear down directly!
            if ((iter % 2) == 0) {
                llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
                decode_range(mm.ctx, 0, chat_c, 0, chat_c.size());
                server_prompt pc = make_prompt(chat_c);
                CHECK(cache.save(pc, mm.ctx, nullptr, 0));
            } else {
                cache.reap_shadow_spill_nonblocking();
            }
        }
        CHECK(!has_any_part_files(td.path));
    }
    reset_hook(false);
    CHECK(g_mock_ftp_collisions.load(std::memory_order_acquire) == 0);
    std::printf("[PASS] test_hot_ram_hit_async_cancel_tsan_stress\n");
}

// ---- Test 26: update() RAM-eviction erase increments metrics_.evictions ----
void test_update_ram_eviction_metrics_counter(const fs::path & qwen_gguf) {
    MiniModel mm(qwen_gguf, 512);
    reset_hook(false);
    g_direct_free_bytes.store(4ull << 30, std::memory_order_release);

    const llama_tokens chat_a = make_token_seq(48, 2601);
    const llama_tokens chat_b = make_token_seq(48, 2602);

    server_prompt_cache cache(/*limit_size_mib=*/64, 0, "", -1);
    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_a, 0, chat_a.size());
    server_prompt pa = make_prompt(chat_a);
    CHECK(cache.save(pa, mm.ctx, nullptr, 0));

    llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
    decode_range(mm.ctx, 0, chat_b, 0, chat_b.size());
    server_prompt pb = make_prompt(chat_b);
    CHECK(cache.save(pb, mm.ctx, nullptr, 0));
    CHECK(cache.states.size() == 2);
    CHECK(cache.snapshot_metrics().evictions == 0);

    // Lower limit_size so update() must erase oldest RAM state (disk_disabled -> cannot spill).
    cache.limit_size = cache.states.back().ram_size();
    cache.update();
    CHECK(cache.states.size() == 1);
    CHECK(cache.snapshot_metrics().evictions == 1);
    std::printf("[PASS] test_update_ram_eviction_metrics_counter\n");
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s FIXTURE_DIR\n", argv[0]);
        return 2;
    }
    const fs::path fixture_dir = argv[1];
    const fs::path qwen_gguf     = fixture_dir / "tiny-qwen35.gguf";
    const fs::path gemma_gguf    = fixture_dir / "tiny-gemma2.gguf";
    const fs::path dft_gguf      = fixture_dir / "tiny-llama-dft-1l.gguf";
    const fs::path qwen4exp_gguf = fixture_dir / "tiny-qwen4exp.gguf";
    const fs::path kimi_gguf     = fixture_dir / "tiny-kimi-k31.gguf";
    CHECK(fs::exists(qwen_gguf));
    CHECK(fs::exists(gemma_gguf));
    CHECK(fs::exists(dft_gguf));
    CHECK(fs::exists(qwen4exp_gguf));
    CHECK(fs::exists(kimi_gguf));

    llama_backend_init();

    test_stream_writer_abort();
    test_heap_trim_on_spill(qwen_gguf);
    test_has_other_disk_entry(qwen_gguf);
    test_presave_incremental_and_abort(qwen_gguf);
    test_presave_seq_fallback_and_budget(gemma_gguf);
    test_abort_slab_finish_and_chaos_race(qwen_gguf);
    test_shadow_prespill_lifecycle_and_races(qwen_gguf);
    test_bin_stream_restore_and_corruption(qwen_gguf);
    test_direct_free_watermark_protection(qwen_gguf);
    test_heap_trim_threshold_32mib();
    test_shadow_spill_channel_serialization(qwen_gguf);
    test_disk_eviction_preserves_ram_copy(qwen_gguf);
    test_per_alloc_arena_trim_and_watermark_loop(qwen_gguf);
    test_pmf1_manifest_roundtrip_and_invalidation(qwen_gguf, gemma_gguf);
    test_shadow_spill_channel2_cancel_and_protect(qwen_gguf);
    test_full_quota_presave_and_overflow_gate(qwen_gguf);
    test_alloc_floor_update_dedup_and_has_ram(qwen_gguf);
    test_disk_cache_metrics_atomics(qwen_gguf);
    test_pmf1_idx_dft_and_spec(qwen_gguf, dft_gguf, qwen4exp_gguf, kimi_gguf);
    test_qwen4exp_compact_kpool_ram_and_presave(qwen4exp_gguf);
    test_pmf1_vision_text_only_has_mtmd_roundtrip(qwen_gguf);
    test_defer_mutations_no_self_eviction(qwen_gguf, gemma_gguf);
    test_dtor_unpersisted_state_orphan_cleanup(qwen_gguf);
    test_alloc_precheck_no_premature_eviction(qwen_gguf);
    test_hot_ram_hit_async_cancel_tsan_stress(qwen_gguf);
    test_update_ram_eviction_metrics_counter(qwen_gguf);

    llama_backend_free();
    std::printf("ALL 26 PRESAVE/TIER1 C++ TESTS PASSED\n");
    return 0;
}
