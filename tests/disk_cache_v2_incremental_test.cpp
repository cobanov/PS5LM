// Host TDD test suite for Disk Cache v2 Incremental (patches/0027).
// Exercises BOTH the compact WC-safe I/O primitives (read_chunks, async_disk_stream_writer,
// prefetch_disk_stream_reader 2-file overlapped pipeline, dst_is_cached=false WC safety)
// AND real server_prompt_cache save/load against tiny synthetic GGUF models
// (qwen35 hybrid park_parts=3, llama attn park_parts=1,
// mamba recr park_parts=2, gemma2 iSWA park_parts=0).
//
// SPDX-License-Identifier: GPL-3.0-or-later
#include "common.h"
#include "llama.h"
#include "server-disk-io.h"
#include "server-slot-sched.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

// ---- Mock 2-channel ps5lm_prompt_cache_write_ex hook (overrides weak symbol) ----

struct HookState {
    std::mutex              mu;
    std::condition_variable cv;
    bool                    enabled          = false;
    int                     require_parallel = 0;  // >=2 enforces barrier in op=1 across ch0 & ch1
    int                     in_flight        = 0;
    int                     max_parallel     = 0;
    bool                    parallel_met     = false;
    int                     fail_channel     = -1;
    int                     ch_fds[2]        = { -1, -1 };
    std::string             ch_paths[2];
    size_t                  ch_bytes[2]      = { 0, 0 };
    int                     ch_opens[2]      = { 0, 0 };
};

HookState g_hook;

void reset_hook(bool enabled = false, int require_parallel = 0, int fail_channel = -1) {
    std::lock_guard<std::mutex> lock(g_hook.mu);
    for (int c = 0; c < 2; ++c) {
        if (g_hook.ch_fds[c] >= 0) {
            ::close(g_hook.ch_fds[c]);
            g_hook.ch_fds[c] = -1;
        }
        g_hook.ch_paths[c].clear();
        g_hook.ch_bytes[c] = 0;
        g_hook.ch_opens[c] = 0;
    }
    g_hook.enabled          = enabled;
    g_hook.require_parallel = require_parallel;
    g_hook.in_flight        = 0;
    g_hook.max_parallel     = 0;
    g_hook.parallel_met     = false;
    g_hook.fail_channel     = fail_channel;
}

}  // namespace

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
        g_hook.ch_fds[channel]   = fd;
        g_hook.ch_paths[channel] = path;
        g_hook.ch_opens[channel]++;
        return 1;
    }
    if (op == 1) {
        const int fd = g_hook.ch_fds[channel];
        if (fd < 0) {
            return 0;
        }
        g_hook.in_flight++;
        if (g_hook.in_flight > g_hook.max_parallel) {
            g_hook.max_parallel = g_hook.in_flight;
        }
        if (g_hook.require_parallel >= 2 && !g_hook.parallel_met) {
            if (g_hook.in_flight >= g_hook.require_parallel) {
                g_hook.parallel_met = true;
                g_hook.cv.notify_all();
            } else {
                g_hook.cv.wait_for(lock, std::chrono::seconds(3), [&]() {
                    return g_hook.parallel_met || g_hook.in_flight >= g_hook.require_parallel;
                });
                if (g_hook.in_flight >= g_hook.require_parallel) {
                    g_hook.parallel_met = true;
                }
            }
        }
        const bool inject_fail = (g_hook.fail_channel == channel);
        lock.unlock();

        bool ok = !inject_fail;
        if (ok && size > 0) {
            ok = server_disk_io_detail::posix_write_all(fd, data, size);
        }

        lock.lock();
        g_hook.in_flight--;
        if (ok) {
            g_hook.ch_bytes[channel] += size;
        }
        return ok ? 1 : 0;
    }
    if (op == 2) {
        const int fd = g_hook.ch_fds[channel];
        g_hook.ch_fds[channel] = -1;
        lock.unlock();
        return (fd >= 0 && ::close(fd) == 0) ? 1 : 0;
    }
    if (op == 3) {
        const int fd = g_hook.ch_fds[channel];
        const std::string p = g_hook.ch_paths[channel];
        g_hook.ch_fds[channel] = -1;
        lock.unlock();
        if (fd >= 0) {
            ::close(fd);
        }
        if (!p.empty()) {
            std::remove(p.c_str());
        }
        return 1;
    }
    return 0;
}

namespace {

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

struct TempDir {
    fs::path path;
    explicit TempDir(const char * tag) {
        std::string tmpl = std::string("/tmp/ps5lm_incr_test_") + tag + "_XXXXXX";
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

ino_t file_inode(const std::string & p) {
    struct stat st {};
    CHECK(::stat(p.c_str(), &st) == 0);
    return st.st_ino;
}

size_t count_ckpt_files(const fs::path & dir) {
    size_t n = 0;
    std::error_code ec;
    for (const auto & e : fs::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().string();
        if (name.rfind("ps5lm_ckpt_", 0) == 0) {
            ++n;
        }
    }
    return n;
}

size_t sum_ckpt_bytes_on_disk(const fs::path & dir) {
    size_t total = 0;
    std::error_code ec;
    for (const auto & e : fs::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().string();
        if (name.rfind("ps5lm_ckpt_", 0) == 0 && e.is_regular_file(ec)) {
            total += e.file_size(ec);
        }
    }
    return total;
}

void flip_byte_in_file(const std::string & p, size_t offset) {
    std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
    CHECK(f.good());
    f.seekg((std::streamoff) offset);
    char b = 0;
    f.read(&b, 1);
    CHECK(f.gcount() == 1);
    b ^= 0x5A;
    f.seekp((std::streamoff) offset);
    f.write(&b, 1);
    f.flush();
    CHECK(f.good());
}

void truncate_file_by(const std::string & p, size_t drop_bytes) {
    const auto sz = fs::file_size(p);
    CHECK(sz > drop_bytes);
    fs::resize_file(p, sz - drop_bytes);
}

// ---- Model / Context helper ----

struct MiniModel {
    llama_model *   model = nullptr;
    llama_context * ctx   = nullptr;

    explicit MiniModel(const fs::path & gguf_path, uint32_t n_ctx = 512) {
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0;
        model = llama_model_load_from_file(gguf_path.c_str(), mparams);
        CHECK(model != nullptr);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx        = n_ctx;
        cparams.n_batch      = 64;
        cparams.n_ubatch     = 64;
        cparams.n_seq_max    = 2;
        cparams.n_threads    = 2;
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

// Decode tokens[start .. end) at positions [start .. end) into seq_id.
// Sets logits on the final token and returns a copy of its logits vector.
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
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        CHECK(rc == 0);
    }
    llama_batch_ext_free(batch);
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const int n_vocab = llama_vocab_n_tokens(vocab);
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
        const float d = std::fabs(a[i] - b[i]);
        if (d > max_diff) {
            max_diff = d;
        }
    }
    if (max_diff > eps) {
        std::fprintf(stderr, "LOGITS MISMATCH: max_diff=%g (eps=%g)\n", max_diff, eps);
        CHECK(false);
    }
}

llama_tokens make_token_seq(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    llama_tokens toks;
    toks.reserve(n);
    toks.push_back(1);  // BOS
    for (size_t i = 1; i < n; ++i) {
        toks.push_back((llama_token) (259 + (rng() % 26)));  // a..z tokens
    }
    return toks;
}

std::vector<float> reference_logits(llama_context * ctx, const llama_tokens & toks) {
    llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1);
    auto out = decode_range(ctx, 1, toks, 0, toks.size());
    llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1);
    return out;
}

// ---- Test 1: Low-level read_chunks + async_disk_stream_writer ----

void test_async_io_primitives() {
    std::printf("[1/11] test_async_io_primitives...\n");
    TempDir tmp("io");
    const std::string p1 = (tmp.path / "f1.bin").string();
    const std::string p2 = (tmp.path / "f2.bin").string();

    // Generate 5 MiB deterministic payload
    std::vector<uint8_t> payload(5u << 20);
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xffu);
    }

    // Write via async_disk_stream_writer (channel 0) in parallel with disk_stream_writer (channel 1)
    reset_hook(/*enabled=*/true, /*require_parallel=*/2, /*fail_channel=*/-1);
    uint64_t h1 = 0, h2 = 0;
    {
        async_disk_stream_writer aw(1u << 20, /*channel=*/0);
        CHECK(aw.open(p1));
        CHECK(aw.write(payload.data(), payload.size()));
        h1 = aw.checksum();
        CHECK(aw.finish_async());

        disk_stream_writer sw(1u << 20, /*channel=*/1);
        CHECK(sw.open(p2));
        CHECK(sw.write(payload.data(), payload.size()));
        h2 = sw.checksum();
        CHECK(sw.finish());

        CHECK(aw.wait_finish());
        CHECK(aw.bytes_written() == payload.size());
        CHECK(sw.bytes_written() == payload.size());
    }
    CHECK(g_hook.parallel_met);
    CHECK(g_hook.max_parallel >= 2);
    CHECK(h1 == h2 && h1 == fast_hash64(payload.data(), payload.size()));
    reset_hook(false);

    // Read back via synchronous WC-safe disk_stream_reader::read_chunks and read(dst_is_cached=false)
    {
        disk_stream_reader reader(kDiskReaderBufSize, /*dst_is_cached=*/false);
        CHECK(reader.open(p1));
        std::vector<uint8_t> got;
        got.reserve(payload.size());
        CHECK(reader.read_chunks(payload.size(), [&](const uint8_t * ptr, size_t n) -> bool {
            got.insert(got.end(), ptr, ptr + n);
            return true;
        }));
        CHECK(reader.at_eof());
        CHECK(reader.bytes_read() == payload.size());
        CHECK(reader.direct_read_bytes() == 0);
        CHECK(reader.buffered_read_bytes() == payload.size());
        CHECK(reader.checksum() == h1);
        CHECK(got == payload);
        reader.close();
    }
    {
        // dst_is_cached=false MUST keep direct_read_bytes == 0 even for >1 MiB single read()
        disk_stream_reader reader(kDiskReaderBufSize, /*dst_is_cached=*/false);
        CHECK(reader.open(p1));
        std::vector<uint8_t> got(payload.size());
        CHECK(reader.read(got.data(), got.size()));
        CHECK(reader.at_eof());
        CHECK(reader.direct_read_bytes() == 0);
        CHECK(reader.buffered_read_bytes() == payload.size());
        CHECK(reader.checksum() == h1);
        CHECK(got == payload);
        reader.close();
    }

    // Read back via compact WC-safe prefetch_disk_stream_reader (read_chunks, read, and early close)
    {
        prefetch_disk_stream_reader reader(1u << 20);
        CHECK(reader.open(p1));
        std::vector<uint8_t> got;
        got.reserve(payload.size());
        CHECK(reader.read_chunks(payload.size(), [&](const uint8_t * ptr, size_t n) -> bool {
            got.insert(got.end(), ptr, ptr + n);
            return true;
        }));
        CHECK(reader.at_eof());
        CHECK(reader.bytes_read() == payload.size());
        CHECK(reader.direct_read_bytes() == 0);
        CHECK(reader.buffered_read_bytes() == payload.size());
        CHECK(reader.checksum() == h1);
        CHECK(got == payload);
        reader.close();
    }
    {
        prefetch_disk_stream_reader reader(1u << 20);
        CHECK(reader.open(p1));
        std::vector<uint8_t> got(payload.size());
        CHECK(reader.read(got.data(), got.size()));
        CHECK(reader.at_eof());
        CHECK(reader.direct_read_bytes() == 0);
        CHECK(reader.buffered_read_bytes() == payload.size());
        CHECK(reader.checksum() == h1);
        CHECK(got == payload);
        reader.close();
    }
    {
        // Early close mid-stream must join background reader cleanly without hanging
        prefetch_disk_stream_reader reader(256u << 10);
        CHECK(reader.open(p1));
        uint8_t head[64] = {};
        CHECK(reader.read(head, sizeof(head)));
        CHECK(std::memcmp(head, payload.data(), sizeof(head)) == 0);
        reader.close();
    }

    // 2-file overlapped prefetch_disk_stream_reader pipeline over 4 files using compact rings
    {
        std::string paths[4] = { p1, p2, (tmp.path / "f3.bin").string(), (tmp.path / "f4.bin").string() };
        for (int i = 2; i < 4; ++i) {
            disk_stream_writer sw(1u << 20, 0);
            CHECK(sw.open(paths[i]));
            CHECK(sw.write(payload.data(), payload.size()));
            CHECK(sw.finish());
        }
        auto open_r = [](const std::string & p) {
            auto r = std::make_unique<prefetch_disk_stream_reader>(1u << 20);
            CHECK(r->open(p));
            return r;
        };
        auto cur  = open_r(paths[0]);
        auto next = open_r(paths[1]);
        for (int i = 0; i < 4; ++i) {
            size_t total = 0;
            CHECK(cur->read_chunks(payload.size(), [&](const uint8_t * ptr, size_t n) -> bool {
                CHECK(std::memcmp(ptr, payload.data() + total, n) == 0);
                total += n;
                return true;
            }));
            CHECK(total == payload.size());
            CHECK(cur->at_eof());
            CHECK(cur->direct_read_bytes() == 0);
            CHECK(cur->checksum() == h1);
            cur->close();
            cur = std::move(next);
            if (i + 2 < 4) {
                next = open_r(paths[i + 2]);
            }
        }
    }

    // Error injection on async_disk_stream_writer cleans up .part cleanly
    const std::string p_fail = (tmp.path / "fail.bin").string();
    reset_hook(/*enabled=*/true, /*require_parallel=*/0, /*fail_channel=*/0);
    {
        async_disk_stream_writer aw(256u << 10, /*channel=*/0);
        CHECK(aw.open(p_fail));
        (void) aw.write(payload.data(), 1u << 20);
        (void) aw.finish_async();
        CHECK(!aw.wait_finish());
    }
    CHECK(!fs::exists(p_fail));
    CHECK(!fs::exists(p_fail + ".part"));
    reset_hook(false);
    std::printf("  PASS\n");
}

// ---- Test 2: Append-only KV growth on Hybrid Qwen3.5 (park_parts == 3) ----

void test_hybrid_append_only_growth(const fs::path & qwen35_path) {
    std::printf("[2/11] test_hybrid_append_only_growth...\n");
    MiniModel m(qwen35_path);
    const uint32_t parts = llama_state_seq_park_parts(m.ctx);
    CHECK(parts == ((1u << LLAMA_STATE_PARK_ATTN) | (1u << LLAMA_STATE_PARK_RECR)));

    TempDir tmp("append");
    server_prompt_cache cache(/*limit_size_mib=*/0, /*limit_tokens=*/0, tmp.path.string(), /*limit_disk_mib=*/64);

    // Turn 1: decode [0..32), checkpoint at 28
    llama_tokens toks = make_token_seq(64, 1001);
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    decode_range(m.ctx, 0, toks, 0, 28);
    auto ckpt1 = make_checkpoint(m.ctx, 0, 28);
    decode_range(m.ctx, 0, toks, 28, 32);

    server_prompt p1;
    p1.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 32), false);
    p1.checkpoints.push_back(ckpt1);

    CHECK(cache.save(p1, m.ctx, nullptr, 0));
    CHECK(cache.states.size() == 1);
    const auto & s1 = cache.states.back();
    CHECK(s1.disk_is_incremental);
    CHECK(!s1.disk_is_seq_file);
    CHECK(s1.disk_attn_segs.size() == 1);
    CHECK(s1.disk_attn_segs[0].kv_begin == 0 && s1.disk_attn_segs[0].kv_end == 32);
    CHECK(s1.disk_recr_tail.file != nullptr);
    CHECK(s1.disk_recr_ckpts.size() == 1);
    const std::string seg0_path = s1.disk_attn_segs[0].file->path;
    const ino_t seg0_ino = file_inode(seg0_path);

    // Clear slot 0, then Load Turn 1 for Turn 2 (tokens [0..48) -> Case 1 full match!)
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt loaded;
    server_tokens req2(llama_tokens(toks.begin(), toks.begin() + 48), false);
    CHECK(cache.load(loaded, req2, {}, m.ctx, nullptr, 0));
    CHECK(loaded.tokens.size() == 32);
    CHECK(loaded.checkpoints.empty());  // Case 1 MUST skip .chk (0 MiB RAM alloc!)
    CHECK(fs::exists(seg0_path));       // seg0 retained for append-only growth!

    // Decode [32..44), checkpoint at 44, decode [44..48)
    decode_range(m.ctx, 0, toks, 32, 44);
    auto ckpt2 = make_checkpoint(m.ctx, 0, 44);
    auto logits_t2 = decode_range(m.ctx, 0, toks, 44, 48);
    assert_logits_close(logits_t2, reference_logits(m.ctx, llama_tokens(toks.begin(), toks.begin() + 48)));

    loaded.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 48), false);
    loaded.checkpoints.push_back(ckpt2);

    // Save Turn 2: MUST reuse seg0 (same path + inode, 0 bytes rewritten for [0..32)) and append seg1 [32..48)!
    CHECK(cache.save(loaded, m.ctx, nullptr, 0));
    CHECK(cache.states.size() == 1);
    const auto & s2 = cache.states.back();
    CHECK(s2.disk_is_incremental);
    CHECK(s2.disk_attn_segs.size() == 2);
    CHECK(s2.disk_attn_segs[0].kv_begin == 0 && s2.disk_attn_segs[0].kv_end == 32);
    CHECK(s2.disk_attn_segs[0].file->path == seg0_path);
    CHECK(file_inode(s2.disk_attn_segs[0].file->path) == seg0_ino);
    CHECK(s2.disk_attn_segs[1].kv_begin == 32 && s2.disk_attn_segs[1].kv_end == 48);
    CHECK(s2.disk_attn_segs[1].file->path != seg0_path);

    // Load Turn 2 (2 attn_segs + recr_tail -> exercises 2-file parallel reader!) & decode [48..64)
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt loaded2;
    server_tokens req3(toks, false);
    CHECK(cache.load(loaded2, req3, {}, m.ctx, nullptr, 0));
    CHECK(loaded2.tokens.size() == 48);
    auto logits_t3 = decode_range(m.ctx, 0, toks, 48, 64);
    assert_logits_close(logits_t3, reference_logits(m.ctx, toks));
    std::printf("  PASS\n");
}

// ---- Test 3: Mid-chat divergence rewrite (keeps prefix seg0, rewrites only suffix seg1) ----

void test_mid_chat_divergence_rewrite(const fs::path & llama_path) {
    std::printf("[3/11] test_mid_chat_divergence_rewrite...\n");
    MiniModel m(llama_path);
    CHECK(llama_state_seq_park_parts(m.ctx) == (1u << LLAMA_STATE_PARK_ATTN));

    TempDir tmp("diverge");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    llama_tokens base = make_token_seq(64, 2002);
    // Save [0..24) as seg0
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    decode_range(m.ctx, 0, base, 0, 24);
    server_prompt p1;
    p1.tokens = server_tokens(llama_tokens(base.begin(), base.begin() + 24), false);
    CHECK(cache.save(p1, m.ctx, nullptr, 0));
    const std::string seg0_path = cache.states.back().disk_attn_segs[0].file->path;
    const ino_t seg0_ino = file_inode(seg0_path);

    // Load and grow to [0..48) -> seg0=[0..24), seg1=[24..48)
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt p2;
    CHECK(cache.load(p2, server_tokens(llama_tokens(base.begin(), base.begin() + 48), false), {}, m.ctx, nullptr, 0));
    decode_range(m.ctx, 0, base, 24, 48);
    p2.tokens = server_tokens(llama_tokens(base.begin(), base.begin() + 48), false);
    CHECK(cache.save(p2, m.ctx, nullptr, 0));
    CHECK(cache.states.back().disk_attn_segs.size() == 2);
    const std::string old_seg1_path = cache.states.back().disk_attn_segs[1].file->path;

    // Diverge at token 30 (strictly after seg0=[0..24), inside seg1=[24..48)!)
    llama_tokens div = base;
    for (size_t i = 30; i < 52; ++i) {
        div[i] = (llama_token) (259 + ((div[i] - 259 + 7) % 26));
    }
    div.resize(52);

    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt p3;
    CHECK(cache.load(p3, server_tokens(div, false), {}, m.ctx, nullptr, 0));
    CHECK(p3.tokens.size() == 30);  // pure ATTN trims to lcp=30!
    // Decode diverged suffix [30..52)
    decode_range(m.ctx, 0, div, 30, 52);
    p3.tokens = server_tokens(div, false);
    CHECK(cache.save(p3, m.ctx, nullptr, 0));

    // Verify seg0 REUSED, old_seg1 UNLINKED, new seg1 covers [24..52)!
    CHECK(cache.states.size() == 1);
    const auto & s3 = cache.states.back();
    CHECK(s3.disk_attn_segs.size() == 2);
    CHECK(s3.disk_attn_segs[0].file->path == seg0_path);
    CHECK(file_inode(s3.disk_attn_segs[0].file->path) == seg0_ino);
    CHECK(s3.disk_attn_segs[1].kv_begin == 24 && s3.disk_attn_segs[1].kv_end == 52);
    CHECK(s3.disk_attn_segs[1].file->path != old_seg1_path);
    cache.drain_deferred_removals();
    CHECK(!fs::exists(old_seg1_path));

    // Restore p3 and verify bit-exact logits against fresh decode of div + 4 tokens!
    llama_tokens div_ext = div;
    div_ext.push_back(260);
    div_ext.push_back(261);
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt p4;
    CHECK(cache.load(p4, server_tokens(div_ext, false), {}, m.ctx, nullptr, 0));
    CHECK(p4.tokens.size() == 52);
    auto got = decode_range(m.ctx, 0, div_ext, 52, 54);
    assert_logits_close(got, reference_logits(m.ctx, div_ext));

    // Now diverge BEFORE seg0.kv_end (at token 10 < 24): full rewrite!
    llama_tokens early_div = base;
    for (size_t i = 10; i < 28; ++i) {
        early_div[i] = (llama_token) (259 + ((early_div[i] - 259 + 11) % 26));
    }
    early_div.resize(28);
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    decode_range(m.ctx, 0, early_div, 0, 28);
    server_prompt p5;
    p5.tokens = server_tokens(early_div, false);
    CHECK(cache.save(p5, m.ctx, nullptr, 0));
    CHECK(cache.states.back().disk_attn_segs.size() == 1);
    CHECK(cache.states.back().disk_attn_segs[0].kv_begin == 0 && cache.states.back().disk_attn_segs[0].kv_end == 28);
    CHECK(cache.states.back().disk_attn_segs[0].file->path != seg0_path);
    std::printf("  PASS\n");
}

// ---- Test 4: .chk deduplication + 2-channel parallel write (attn_delta + recr_tail) ----

void test_chk_dedup_and_parallel_write(const fs::path & qwen35_path) {
    std::printf("[4/11] test_chk_dedup_and_parallel_write...\n");
    MiniModel m(qwen35_path);
    TempDir tmp("dedup");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    llama_tokens toks = make_token_seq(64, 3003);
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    decode_range(m.ctx, 0, toks, 0, 28);
    auto ckpt1 = make_checkpoint(m.ctx, 0, 28);
    decode_range(m.ctx, 0, toks, 28, 32);

    server_prompt p1;
    p1.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 32), false);
    p1.checkpoints.push_back(ckpt1);

    // Save 1 with 2-channel hook barrier: ch0 (attn+recr_tail) overlaps ch1 (new recr_ckpt)!
    reset_hook(/*enabled=*/true, /*require_parallel=*/2, /*fail_channel=*/-1);
    CHECK(cache.save(p1, m.ctx, nullptr, 0));
    CHECK(g_hook.parallel_met);
    CHECK(g_hook.ch_opens[0] >= 2 && g_hook.ch_opens[1] == 1);
    reset_hook(false);

    const std::string chk1_path = cache.states.back().disk_recr_ckpts[0].file->path;
    const ino_t chk1_ino = file_inode(chk1_path);

    // Load Case 1, advance to 48 tokens, KEEP THE SAME ckpt1 -> save MUST dedup .chk (0 bytes written for .chk)
    // AND overlap ch0 (attn_delta) with ch1 (recr_tail)!
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt p2;
    CHECK(cache.load(p2, server_tokens(llama_tokens(toks.begin(), toks.begin() + 48), false), {}, m.ctx, nullptr, 0));
    decode_range(m.ctx, 0, toks, 32, 48);
    p2.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 48), false);
    p2.checkpoints.push_back(ckpt1);

    reset_hook(/*enabled=*/true, /*require_parallel=*/2, /*fail_channel=*/-1);
    CHECK(cache.save(p2, m.ctx, nullptr, 0));
    CHECK(g_hook.parallel_met);
    // Only 2 files written total (attn_delta on ch0 + recr_tail on ch1; 0 chk writes!)
    CHECK(g_hook.ch_opens[0] == 1 && g_hook.ch_opens[1] == 1);
    reset_hook(false);

    CHECK(cache.states.back().disk_recr_ckpts.size() == 1);
    CHECK(cache.states.back().disk_recr_ckpts[0].file->path == chk1_path);
    CHECK(file_inode(cache.states.back().disk_recr_ckpts[0].file->path) == chk1_ino);

    // Now advance with a DIFFERENT checkpoint ckpt2(44) -> new chk file MUST be written and old chk1 unlinked!
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt p3;
    CHECK(cache.load(p3, server_tokens(toks, false), {}, m.ctx, nullptr, 0));
    decode_range(m.ctx, 0, toks, 48, 56);
    auto ckpt2 = make_checkpoint(m.ctx, 0, 56);
    decode_range(m.ctx, 0, toks, 56, 64);
    p3.tokens = server_tokens(toks, false);
    p3.checkpoints.push_back(ckpt2);
    CHECK(cache.save(p3, m.ctx, nullptr, 0));
    cache.drain_deferred_removals();
    CHECK(cache.states.back().disk_recr_ckpts[0].file->path != chk1_path);
    CHECK(!fs::exists(chk1_path));
    std::printf("  PASS\n");
}

// ---- Test 5: Case 1 Full Match skips recr_ckpt completely ----

void test_case1_skips_chk(const fs::path & qwen35_path) {
    std::printf("[5/11] test_case1_skips_chk...\n");
    MiniModel m(qwen35_path);
    TempDir tmp("case1");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    llama_tokens toks = make_token_seq(48, 4004);
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    decode_range(m.ctx, 0, toks, 0, 28);
    auto ckpt1 = make_checkpoint(m.ctx, 0, 28);
    decode_range(m.ctx, 0, toks, 28, 32);

    server_prompt p1;
    p1.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 32), false);
    p1.checkpoints.push_back(ckpt1);
    CHECK(cache.save(p1, m.ctx, nullptr, 0));

    // PROVE .chk is NOT read in Case 1 by deleting the .chk file on disk before load!
    const std::string chk_path = cache.states.back().disk_recr_ckpts[0].file->path;
    CHECK(std::remove(chk_path.c_str()) == 0);
    CHECK(!fs::exists(chk_path));

    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt loaded;
    CHECK(cache.load(loaded, server_tokens(toks, false), {}, m.ctx, nullptr, 0));
    CHECK(loaded.tokens.size() == 32);
    CHECK(loaded.checkpoints.empty());
    auto got = decode_range(m.ctx, 0, toks, 32, 48);
    assert_logits_close(got, reference_logits(m.ctx, toks));
    std::printf("  PASS\n");
}

// ---- Test 6: Case 2 Rewind skips recr_tail + later attn_segs, 0 MiB chk RAM, exact token trim ----

void test_case2_rewind_skips_recr_tail_and_later_segs(const fs::path & qwen35_path) {
    std::printf("[6/11] test_case2_rewind_skips_recr_tail_and_later_segs...\n");
    MiniModel m(qwen35_path);
    TempDir tmp("case2");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    llama_tokens toks = make_token_seq(64, 5005);

    // Turn 1: [0..32) with ckpt at 28
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    decode_range(m.ctx, 0, toks, 0, 28);
    auto ckpt28 = make_checkpoint(m.ctx, 0, 28);
    decode_range(m.ctx, 0, toks, 28, 32);
    server_prompt p1;
    p1.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 32), false);
    p1.checkpoints.push_back(ckpt28);
    CHECK(cache.save(p1, m.ctx, nullptr, 0));

    // Turn 2: load Case 1, extend to [0..64) keeping ckpt28 so we have seg0=[0..32), seg1=[32..64), ckpt at 28!
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt p2;
    CHECK(cache.load(p2, server_tokens(toks, false), {}, m.ctx, nullptr, 0));
    decode_range(m.ctx, 0, toks, 32, 64);
    p2.tokens = server_tokens(toks, false);
    p2.checkpoints.push_back(ckpt28);
    CHECK(cache.save(p2, m.ctx, nullptr, 0));
    CHECK(cache.states.back().disk_attn_segs.size() == 2);

    // PROVE Case 2 skips BOTH recr_tail AND seg1 ([32..64)) by deleting BOTH on disk!
    const std::string tail_path = cache.states.back().disk_recr_tail.file->path;
    const std::string seg1_path = cache.states.back().disk_attn_segs[1].file->path;
    CHECK(std::remove(tail_path.c_str()) == 0);
    CHECK(std::remove(seg1_path.c_str()) == 0);

    // Diverged request matching [0..40) then changing [40..50) -> lcp=40 < 64 -> Case 2 rewind to ckpt28!
    llama_tokens req = toks;
    req.resize(50);
    for (size_t i = 40; i < 50; ++i) {
        req[i] = (llama_token) (259 + ((req[i] - 259 + 5) % 26));
    }

    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt loaded;
    CHECK(cache.load(loaded, server_tokens(req, false), {}, m.ctx, nullptr, 0));

    // Verify exact token trim + 0 MiB .chk RAM + exact GPU memory positions + direct get_reuse!
    CHECK(loaded.tokens.size() == 28);
    CHECK(loaded.checkpoints.empty());
    const llama_pos pmin = llama_memory_seq_pos_min(llama_get_memory(m.ctx), 0);
    const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(m.ctx), 0);
    CHECK(pmin == 27 && pmax == 27);
    const auto reuse = loaded.get_reuse(28, /*has_new_tokens=*/true, /*n_swa=*/0, pmin);
    CHECK(reuse.n_past == 28 && reuse.pos_next == 28 && reuse.ckpt == nullptr);

    // Decode [28..50) and assert bit-exact match with fresh decode of req!
    auto got = decode_range(m.ctx, 0, req, 28, 50);
    assert_logits_close(got, reference_logits(m.ctx, req));

    // Also verify exact-replay edge case (tokens_new == cached_tokens, has_new_tokens == false)
    // triggers Case 2 rewind (cannot use recr_tail because [TAG_PROMPT_LOGITS] needs >= 1 token to eval!)
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    decode_range(m.ctx, 0, toks, 0, 28);
    auto ckpt_r = make_checkpoint(m.ctx, 0, 28);
    decode_range(m.ctx, 0, toks, 28, 32);
    server_prompt pr;
    pr.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 32), false);
    pr.checkpoints.push_back(ckpt_r);
    CHECK(cache.save(pr, m.ctx, nullptr, 0));
    CHECK(std::remove(cache.states.back().disk_recr_tail.file->path.c_str()) == 0);

    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt loaded_replay;
    CHECK(cache.load(loaded_replay, server_tokens(llama_tokens(toks.begin(), toks.begin() + 32), false), {}, m.ctx, nullptr, 0));
    CHECK(loaded_replay.tokens.size() == 28);
    CHECK(loaded_replay.checkpoints.empty());
    auto got_replay = decode_range(m.ctx, 0, toks, 28, 32);
    assert_logits_close(got_replay, reference_logits(m.ctx, llama_tokens(toks.begin(), toks.begin() + 32)));
    std::printf("  PASS\n");
}

// ---- Test 7: Bit-flip & truncation detection on attn_seg, recr_tail, and recr_ckpt ----

void test_corruption_and_truncation_fallback(const fs::path & qwen35_path) {
    std::printf("[7/11] test_corruption_and_truncation_fallback...\n");
    MiniModel m(qwen35_path);
    TempDir tmp("corrupt");

    llama_tokens toks = make_token_seq(48, 6006);
    auto save_entry = [&](server_prompt_cache & cache) {
        llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
        decode_range(m.ctx, 0, toks, 0, 28);
        auto ckpt = make_checkpoint(m.ctx, 0, 28);
        decode_range(m.ctx, 0, toks, 28, 32);
        server_prompt p;
        p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 32), false);
        p.checkpoints.push_back(ckpt);
        CHECK(cache.save(p, m.ctx, nullptr, 0));
    };

    // 7a. 1-byte bit-flip in attn_0
    {
        server_prompt_cache cache(0, 0, tmp.path.string(), 64);
        save_entry(cache);
        flip_byte_in_file(cache.states.back().disk_attn_segs[0].file->path, 48);
        server_prompt loaded;
        CHECK(!cache.load(loaded, server_tokens(toks, false), {}, m.ctx, nullptr, 0));
        CHECK(cache.states.empty());
        CHECK(llama_memory_seq_pos_max(llama_get_memory(m.ctx), 0) == -1);
    }

    // 7b. Truncated recr_tail in Case 1
    {
        server_prompt_cache cache(0, 0, tmp.path.string(), 64);
        save_entry(cache);
        truncate_file_by(cache.states.back().disk_recr_tail.file->path, 3);
        server_prompt loaded;
        CHECK(!cache.load(loaded, server_tokens(toks, false), {}, m.ctx, nullptr, 0));
        CHECK(cache.states.empty());
        CHECK(llama_memory_seq_pos_max(llama_get_memory(m.ctx), 0) == -1);
    }

    // 7c. 1-byte bit-flip in recr_ckpt in Case 2
    {
        server_prompt_cache cache(0, 0, tmp.path.string(), 64);
        save_entry(cache);
        flip_byte_in_file(cache.states.back().disk_recr_ckpts[0].file->path, 64);
        llama_tokens div = toks;
        div[30] = (llama_token) (259 + ((div[30] - 259 + 3) % 26));
        server_prompt loaded;
        CHECK(!cache.load(loaded, server_tokens(div, false), {}, m.ctx, nullptr, 0));
        CHECK(cache.states.empty());
        CHECK(llama_memory_seq_pos_max(llama_get_memory(m.ctx), 0) == -1);
    }
    std::printf("  PASS\n");
}

// ---- Test 8: Safe fallbacks (iSWA Gemma2 park_parts==0, draft ctx_dft!=nullptr, vision has_mtmd) ----

void test_safe_fallbacks(const fs::path & gemma2_path, const fs::path & llama_path, const fs::path & mamba_path) {
    std::printf("[8/11] test_safe_fallbacks...\n");

    // 8a. Gemma2 iSWA -> park_parts == 0 -> falls back seamlessly to PR A .seq+.chk!
    {
        MiniModel mg(gemma2_path);
        CHECK(llama_state_seq_park_parts(mg.ctx) == 0);
        TempDir tmp("gemma2");
        server_prompt_cache cache(0, 0, tmp.path.string(), 64);

        llama_tokens toks = make_token_seq(40, 7007);
        llama_memory_seq_rm(llama_get_memory(mg.ctx), 0, -1, -1);
        decode_range(mg.ctx, 0, toks, 0, 28);
        server_prompt p;
        p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 28), false);
        CHECK(cache.save(p, mg.ctx, nullptr, 0));
        CHECK(cache.states.size() == 1);
        CHECK(cache.states.back().disk_is_seq_file);
        CHECK(!cache.states.back().disk_is_incremental);

        llama_memory_seq_rm(llama_get_memory(mg.ctx), 0, -1, -1);
        server_prompt loaded;
        CHECK(cache.load(loaded, server_tokens(toks, false), {}, mg.ctx, nullptr, 0));
        auto got = decode_range(mg.ctx, 0, toks, 28, 40);
        assert_logits_close(got, reference_logits(mg.ctx, toks));
    }

    // 8b. Draft context present -> falls back to PR A .seq!
    {
        MiniModel m_tgt(llama_path);
        MiniModel m_dft(llama_path);
        TempDir tmp("draft");
        server_prompt_cache cache(0, 0, tmp.path.string(), 64);

        llama_tokens toks = make_token_seq(32, 7008);
        decode_range(m_tgt.ctx, 0, toks, 0, 24);
        decode_range(m_dft.ctx, 0, toks, 0, 24);
        server_prompt p;
        p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 24), false);
        CHECK(cache.save(p, m_tgt.ctx, m_dft.ctx, 0));
        CHECK(cache.states.back().disk_is_seq_file);
        CHECK(!cache.states.back().disk_is_incremental);
    }

    // 8c. Vision / mtmd prompt -> falls back to PR A .seq!
    {
        MiniModel ml(llama_path);
        TempDir tmp("mtmd");
        server_prompt_cache cache(0, 0, tmp.path.string(), 64);

        llama_tokens toks = make_token_seq(32, 7009);
        decode_range(ml.ctx, 0, toks, 0, 24);
        server_prompt p;
        p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 24), true);
        CHECK(p.tokens.has_mtmd);
        CHECK(cache.save(p, ml.ctx, nullptr, 0));
        CHECK(cache.states.back().disk_is_seq_file);
        CHECK(!cache.states.back().disk_is_incremental);
    }

    // 8d. Pure recurrent Mamba (park_parts == 2, no ATTN!) works in incremental mode (Case 1 + Case 2)!
    {
        MiniModel mm(mamba_path);
        CHECK(llama_state_seq_park_parts(mm.ctx) == (1u << LLAMA_STATE_PARK_RECR));
        TempDir tmp("mamba");
        server_prompt_cache cache(0, 0, tmp.path.string(), 64);

        llama_tokens toks = make_token_seq(48, 7010);
        decode_range(mm.ctx, 0, toks, 0, 24);
        auto ckpt = make_checkpoint(mm.ctx, 0, 24);
        decode_range(mm.ctx, 0, toks, 24, 32);
        server_prompt p;
        p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 32), false);
        p.checkpoints.push_back(ckpt);
        CHECK(cache.save(p, mm.ctx, nullptr, 0));
        CHECK(cache.states.back().disk_is_incremental);
        CHECK(cache.states.back().disk_attn_segs.empty());
        CHECK(cache.states.back().disk_recr_tail.file != nullptr);

        // Case 2 rewind on pure recurrent Mamba!
        CHECK(std::remove(cache.states.back().disk_recr_tail.file->path.c_str()) == 0);
        llama_tokens div = toks;
        div[28] = (llama_token) (259 + ((div[28] - 259 + 4) % 26));
        llama_memory_seq_rm(llama_get_memory(mm.ctx), 0, -1, -1);
        server_prompt loaded;
        CHECK(cache.load(loaded, server_tokens(div, false), {}, mm.ctx, nullptr, 0));
        CHECK(loaded.tokens.size() == 24);
        CHECK(loaded.checkpoints.empty());
        auto got = decode_range(mm.ctx, 0, div, 24, 48);
        assert_logits_close(got, reference_logits(mm.ctx, div));
    }
    std::printf("  PASS\n");
}

// ---- Test 9: Strict --cache-disk-mib accounting (incl. retained active_slots) & sweep ----

void test_disk_budget_and_sweep(const fs::path & qwen35_path) {
    std::printf("[9/11] test_disk_budget_and_sweep...\n");
    MiniModel m(qwen35_path);
    TempDir tmp("budget");

    // Plant stale incremental files before constructing server_prompt_cache
    for (const char * name : {
             "ps5lm_ckpt_1_attn_0.bin", "ps5lm_ckpt_1_recr.bin",
             "ps5lm_ckpt_1_chk_0.bin", "ps5lm_ckpt_1_attn_0.bin.part" }) {
        std::ofstream(tmp.path / name) << "stale";
    }
    CHECK(count_ckpt_files(tmp.path) == 4);

    {
        server_prompt_cache cache(0, 0, tmp.path.string(), /*limit_disk_mib=*/1);
        // Constructor sweep cleared all 4 stale files
        CHECK(count_ckpt_files(tmp.path) == 0);
        CHECK(cache.disk_size() == 0);

        llama_tokens toks_a = make_token_seq(40, 8001);
        llama_tokens toks_b = make_token_seq(40, 8002);
        llama_tokens toks_c = make_token_seq(40, 8003);

        auto save_chat = [&](const llama_tokens & toks, int slot) {
            llama_memory_seq_rm(llama_get_memory(m.ctx), slot, -1, -1);
            decode_range(m.ctx, slot, toks, 0, 28);
            auto ckpt = make_checkpoint(m.ctx, slot, 28);
            decode_range(m.ctx, slot, toks, 28, 32);
            server_prompt p;
            p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 32), false);
            p.checkpoints.push_back(ckpt);
            CHECK(cache.save(p, m.ctx, nullptr, slot));
        };

        save_chat(toks_a, 0);
        const size_t size_after_a = cache.disk_size();
        CHECK(size_after_a > 0);
        CHECK(size_after_a == sum_ckpt_bytes_on_disk(tmp.path));

        // Load A into slot 0 -> A's retained attn_0 + chk_0 MUST STILL be counted by cache.disk_size()!
        llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
        server_prompt loaded_a;
        CHECK(cache.load(loaded_a, server_tokens(toks_a, false), {}, m.ctx, nullptr, 0));
        cache.drain_deferred_removals();
        CHECK(cache.states.empty());
        CHECK(cache.disk_size() > 0);
        CHECK(cache.disk_size() == sum_ckpt_bytes_on_disk(tmp.path));

        // Tight byte budget: set limit_disk_size slightly above 1 entry so saving B and C forces eviction
        cache.limit_disk_size = size_after_a + (size_after_a / 2);
        save_chat(toks_b, 1);
        cache.drain_deferred_removals();
        CHECK(cache.disk_size() <= cache.limit_disk_size);
        CHECK(cache.disk_size() == sum_ckpt_bytes_on_disk(tmp.path));

        save_chat(toks_c, 1);
        cache.drain_deferred_removals();
        CHECK(cache.disk_size() <= cache.limit_disk_size);
        CHECK(cache.disk_size() == sum_ckpt_bytes_on_disk(tmp.path));
    }

    // Destructor must unlink ALL files (both states and retained active_slots)
    CHECK(count_ckpt_files(tmp.path) == 0);
    std::printf("  PASS\n");
}

// ---- Test 10: Case 2 rewind trims & reuses seg0, then appends seg1 with bit-exact reload ----

void test_case2_rewind_trims_and_reuses_seg0(const fs::path & qwen35_path) {
    std::printf("[10/11] test_case2_rewind_trims_and_reuses_seg0...\n");
    MiniModel m(qwen35_path);
    TempDir tmp("trim_reuse");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    // Turn 1: 96 tokens with checkpoint at 88 (wasted tail = 8 <= 32, kept = 88 >= 64 -> trim-and-reuse!)
    llama_tokens t1 = make_token_seq(96, 9001);
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    decode_range(m.ctx, 0, t1, 0, 88);
    auto ckpt88 = make_checkpoint(m.ctx, 0, 88);
    decode_range(m.ctx, 0, t1, 88, 96);

    server_prompt p1;
    p1.tokens = server_tokens(t1, false);
    p1.checkpoints.push_back(ckpt88);
    CHECK(cache.save(p1, m.ctx, nullptr, 0));
    const std::string seg0_path = cache.states.back().disk_attn_segs[0].file->path;
    const ino_t seg0_ino = file_inode(seg0_path);

    // Turn 2: diverges at token 90 -> Case 2 rewinds to ckpt88, skips recr_tail, trims seg0 [0..88)
    llama_tokens t2 = t1;
    t2.resize(128);
    for (size_t i = 88; i < 128; ++i) {
        t2[i] = (llama_token) (259 + ((i * 13 + 7) % 26));
    }
    CHECK(std::remove(cache.states.back().disk_recr_tail.file->path.c_str()) == 0);

    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt loaded1;
    CHECK(cache.load(loaded1, server_tokens(t2, false), {}, m.ctx, nullptr, 0));
    CHECK(loaded1.tokens.size() == 88);
    CHECK(loaded1.checkpoints.empty());
    CHECK(fs::exists(seg0_path));  // seg0 retained via trim-and-reuse!

    decode_range(m.ctx, 0, t2, 88, 120);
    auto ckpt120 = make_checkpoint(m.ctx, 0, 120);
    auto logits_t2 = decode_range(m.ctx, 0, t2, 120, 128);
    assert_logits_close(logits_t2, reference_logits(m.ctx, t2));

    loaded1.tokens = server_tokens(t2, false);
    loaded1.checkpoints.push_back(ckpt120);
    CHECK(cache.save(loaded1, m.ctx, nullptr, 0));

    // Verify seg0 REUSED with kv_end=88, file_kv_end=96, same path+inode, AND seg1=[88..128)!
    CHECK(cache.states.size() == 1);
    const auto & s2 = cache.states.back();
    CHECK(s2.disk_attn_segs.size() == 2);
    CHECK(s2.disk_attn_segs[0].kv_begin == 0 && s2.disk_attn_segs[0].kv_end == 88 && s2.disk_attn_segs[0].file_kv_end == 96);
    CHECK(s2.disk_attn_segs[0].file->path == seg0_path);
    CHECK(file_inode(s2.disk_attn_segs[0].file->path) == seg0_ino);
    CHECK(s2.disk_attn_segs[1].kv_begin == 88 && s2.disk_attn_segs[1].kv_end == 128 && s2.disk_attn_segs[1].file_kv_end == 128);

    // Turn 3: reload Turn 2 (restores seg0 [0..96) -> trims [88..96) -> appends seg1 [88..128) -> recr_tail)
    // and verify bit-exact logits after decoding [128..144)!
    llama_tokens t3 = t2;
    for (size_t i = 0; i < 16; ++i) {
        t3.push_back((llama_token) (259 + ((i * 5 + 3) % 26)));
    }
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt loaded2;
    CHECK(cache.load(loaded2, server_tokens(t3, false), {}, m.ctx, nullptr, 0));
    CHECK(loaded2.tokens.size() == 128);
    auto logits_t3 = decode_range(m.ctx, 0, t3, 128, 144);
    assert_logits_close(logits_t3, reference_logits(m.ctx, t3));
    std::printf("  PASS\n");
}


// ---- Test 11: Exact-position recr_tail == recr_ckpt dedup skips redundant _recr.bin ----

void test_exact_position_recr_tail_dedup(const fs::path & qwen35_path) {
    std::printf("[11/11] test_exact_position_recr_tail_dedup...\n");
    MiniModel m(qwen35_path);
    TempDir tmp("exact_pos_dedup");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    llama_tokens toks = make_token_seq(64, 4242);
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    decode_range(m.ctx, 0, toks, 0, 48);
    // Checkpoint created right at the exact tail position (n_tokens=48, pos_max=47).
    auto ckpt48 = make_checkpoint(m.ctx, 0, 48);

    server_prompt p1;
    p1.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 48), false);
    p1.checkpoints.push_back(ckpt48);

    CHECK(cache.save(p1, m.ctx, nullptr, 0));
    CHECK(cache.states.size() == 1);
    const auto & s1 = cache.states.back();
    CHECK(s1.disk_is_incremental);
    CHECK(s1.disk_recr_tail.file == nullptr);
    CHECK(s1.disk_recr_ckpts.size() == 1);
    CHECK(s1.disk_attn_segs.size() == 1);
    // Strictly 2 files on disk: attn_0 + chk_0 (no duplicate _recr.bin).
    CHECK(count_ckpt_files(tmp.path) == 2);
    for (const auto & e : fs::directory_iterator(tmp.path)) {
        CHECK(e.path().filename().string().find("_recr.bin") == std::string::npos);
    }

    // Follow-up turn resolves via case2_ckpt at 100% prefix match (48 tokens) with bit-exact logits.
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt loaded;
    CHECK(cache.load(loaded, server_tokens(toks, false), {}, m.ctx, nullptr, 0));
    CHECK(loaded.tokens.size() == 48);
    auto logits = decode_range(m.ctx, 0, toks, 48, 64);
    assert_logits_close(logits, reference_logits(m.ctx, toks));
    std::printf("  PASS\n");
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <fixtures_dir>\n", argv[0]);
        return 2;
    }
    const fs::path fdir = argv[1];
    llama_backend_init();

    test_async_io_primitives();
    test_hybrid_append_only_growth(fdir / "tiny-qwen35.gguf");
    test_mid_chat_divergence_rewrite(fdir / "tiny-llama.gguf");
    test_chk_dedup_and_parallel_write(fdir / "tiny-qwen35.gguf");
    test_case1_skips_chk(fdir / "tiny-qwen35.gguf");
    test_case2_rewind_skips_recr_tail_and_later_segs(fdir / "tiny-qwen35.gguf");
    test_corruption_and_truncation_fallback(fdir / "tiny-qwen35.gguf");
    test_safe_fallbacks(fdir / "tiny-gemma2.gguf", fdir / "tiny-llama.gguf", fdir / "tiny-mamba.gguf");
    test_disk_budget_and_sweep(fdir / "tiny-qwen35.gguf");
    test_case2_rewind_trims_and_reuses_seg0(fdir / "tiny-qwen35.gguf");
    test_exact_position_recr_tail_dedup(fdir / "tiny-qwen35.gguf");

    llama_backend_free();
    std::printf("disk_cache_v2_incremental_test: ALL 11 TESTS PASSED\n");
    return 0;
}
