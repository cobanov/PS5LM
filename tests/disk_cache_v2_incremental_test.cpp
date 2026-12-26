// Host TDD test suite for Disk Cache v2 Incremental (patches/0044).
// Exercises BOTH the compact WC-safe I/O primitives (read_chunks, async_disk_stream_writer,
// queued_prefetch_disk_stream_reader, prefetch_disk_stream_reader, dst_is_cached=false WC safety)
// AND real server_prompt_cache save/load against tiny synthetic GGUF models
// (qwen35, qwen4exp compact_kpool, kimi-k31 lockstep idx, llama, llama 1-layer ctx_dft, mamba, gemma2).
//
// SPDX-License-Identifier: GPL-3.0-or-later
#include "common.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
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

#ifdef __GLIBC__
#include <dlfcn.h>
#include <sys/statvfs.h>

// What std::filesystem::space() sees, to test a full drive without filling one.
static std::atomic<uint64_t> g_drive_free{ UINT64_MAX };  // UINT64_MAX: what the drive really has

template <class T> static int fake_statvfs(const char * name, const char * path, T * out) {
    const auto real = (int (*)(const char *, T *)) dlsym(RTLD_NEXT, name);
    const int  rc   = real(path, out);
    if (rc == 0 && g_drive_free != UINT64_MAX) {
        out->f_bavail = out->f_bfree = g_drive_free / out->f_frsize;
    }
    return rc;
}
extern "C" int statvfs(const char * path, struct statvfs * out) noexcept { return fake_statvfs("statvfs", path, out); }
extern "C" int statvfs64(const char * path, struct statvfs64 * out) noexcept { return fake_statvfs("statvfs64", path, out); }
#endif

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

    explicit MiniModel(const fs::path & gguf_path, uint32_t n_ctx = 512, uint32_t n_seq_max = 2) {
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0;
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;
        mparams.use_extra_bufts = false;
        model = llama_model_load_from_file(gguf_path.c_str(), mparams);
        CHECK(model != nullptr);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx        = n_ctx;
        cparams.n_batch      = 64;
        cparams.n_ubatch     = 64;
        cparams.n_seq_max    = n_seq_max;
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
        async_disk_stream_writer aw(1u << 20, /*max_slots=*/2, /*channel=*/0);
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
        CHECK(aw.ring_capacity_bytes() == 0);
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

    // Read back via compact WC-safe prefetch_disk_stream_reader::read + early close + queued_prefetch_disk_stream_reader::read_chunks
    {
        prefetch_disk_stream_reader reader(1u << 20, /*max_slots=*/2, /*dst_is_cached=*/false);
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
    {
        // Single-thread queued_prefetch_disk_stream_reader pipeline over 4 files (<= 2 MiB transient)
        std::string paths[4] = { p1, p2, (tmp.path / "f3.bin").string(), (tmp.path / "f4.bin").string() };
        for (int i = 2; i < 4; ++i) {
            async_disk_stream_writer sw(1u << 20, /*max_slots=*/2, /*channel=*/0);
            CHECK(sw.open(paths[i]));
            CHECK(sw.is_open());
            CHECK(sw.write(payload.data(), payload.size()));
            CHECK(sw.checksum() == h1);
            CHECK(sw.finish());
            CHECK(!sw.is_open());
        }
        queued_prefetch_disk_stream_reader qr(1u << 20);
        std::vector<queued_prefetch_disk_stream_reader::QueueEntry> entries;
        for (const auto & p : paths) {
            entries.push_back({ p, payload.size(), payload.size() });
        }
        CHECK(qr.open_queue(entries));
        CHECK(qr.thread_spawn_count() == 1);
        CHECK(qr.active_buffer_bytes() <= (2u << 20));
        for (size_t i = 0; i < 4; ++i) {
            CHECK(qr.advance_job(i));
            size_t total = 0;
            CHECK(qr.read_chunks(payload.size(), [&](const uint8_t * ptr, size_t n) -> bool {
                CHECK(std::memcmp(ptr, payload.data() + total, n) == 0);
                total += n;
                return true;
            }));
            CHECK(total == payload.size());
            CHECK(qr.at_eof());
            CHECK(qr.direct_read_bytes() == 0);
            CHECK(qr.checksum() == h1);
        }
        qr.close();
        CHECK(qr.active_buffer_bytes() == 0);
    }

    // Error injection on async_disk_stream_writer cleans up .part cleanly
    const std::string p_fail = (tmp.path / "fail.bin").string();
    reset_hook(/*enabled=*/true, /*require_parallel=*/0, /*fail_channel=*/0);
    {
        async_disk_stream_writer aw(256u << 10, /*max_slots=*/2, /*channel=*/0);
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

void test_safe_fallbacks(const fs::path & gemma2_path, const fs::path & llama_path, const fs::path & dft_1l_path, const fs::path & mamba_path, const fs::path & kimi_k31_path) {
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

    // 8b. Draft context present (non-SWA 1-layer llama) -> uses incremental _dft.seq + rejects SWA draft!
    {
        MiniModel m_tgt(llama_path);
        MiniModel m_dft(dft_1l_path);
        TempDir tmp("draft");
        server_prompt_cache cache(0, 0, tmp.path.string(), 64);

        llama_tokens toks = make_token_seq(32, 7008);
        decode_range(m_tgt.ctx, 0, toks, 0, 24);
        decode_range(m_dft.ctx, 0, toks, 0, 24);
        server_prompt p;
        p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 24), false);
        CHECK(cache.save(p, m_tgt.ctx, m_dft.ctx, 0));
        CHECK(cache.states.back().disk_is_incremental);
        CHECK(!cache.states.back().disk_is_seq_file);
        CHECK(cache.states.back().disk_dft_tail_file != nullptr);

        llama_memory_seq_rm(llama_get_memory(m_tgt.ctx), 0, -1, -1);
        llama_memory_seq_rm(llama_get_memory(m_dft.ctx), 0, -1, -1);
        server_prompt loaded;
        // Loading an entry with dft_raw_size > 0 while ctx_dft == nullptr safely skips!
        CHECK(cache.load(loaded, server_tokens(toks, false), {}, m_tgt.ctx, nullptr, 0));
        CHECK(cache.states.size() == 1);
        CHECK(cache.load(loaded, server_tokens(toks, false), {}, m_tgt.ctx, m_dft.ctx, 0));
        auto got_tgt = decode_range(m_tgt.ctx, 0, toks, 24, 32);
        auto got_dft = decode_range(m_dft.ctx, 0, toks, 24, 32);
        assert_logits_close(got_tgt, reference_logits(m_tgt.ctx, toks));
        assert_logits_close(got_dft, reference_logits(m_dft.ctx, toks));

        // SWA draft model still falls back safely to .seq
        MiniModel m_dft_swa(gemma2_path);
        llama_memory_seq_rm(llama_get_memory(m_tgt.ctx), 0, -1, -1);
        decode_range(m_tgt.ctx, 0, toks, 0, 24);
        decode_range(m_dft_swa.ctx, 0, toks, 0, 24);
        CHECK(cache.save(p, m_tgt.ctx, m_dft_swa.ctx, 0));
        CHECK(cache.states.back().disk_is_seq_file);
        CHECK(!cache.states.back().disk_is_incremental);
    }

    // 8c. Fix has_mtmd false gate: text-only prompt with has_mtmd==true uses incremental; real media falls back to .seq!
    {
        MiniModel ml(llama_path, 1024, 2);
        TempDir tmp("mtmd");
        server_prompt_cache cache(0, 0, tmp.path.string(), 64);

        llama_tokens toks = make_token_seq(32, 7009);
        decode_range(ml.ctx, 0, toks, 0, 24);
        server_prompt p_text_only;
        p_text_only.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 24), true);
        CHECK(p_text_only.tokens.has_mtmd);
        CHECK(!p_text_only.tokens.has_media());
        CHECK(cache.save(p_text_only, ml.ctx, nullptr, 0));
        CHECK(cache.states.back().disk_is_incremental);
        CHECK(!cache.states.back().disk_is_seq_file);

        mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
        const mtmd_input_chunk * image = chunks[1];
        const size_t n_image = mtmd_input_chunk_get_n_tokens(image);
        server_tokens st_media(llama_tokens(toks.begin(), toks.begin() + 10), true);
        st_media.push_back(image);
        CHECK(st_media.has_media());
        CHECK(!st_media.has_media_before(10));
        CHECK(st_media.has_media_before(11));
        CHECK(st_media.has_media_before(10 + n_image));
        server_prompt p_media;
        p_media.tokens = std::move(st_media);
        CHECK(!cache.rewind_active_slot_from_disk(p_media, ml.ctx, 0, 12));
        llama_memory_seq_rm(llama_get_memory(ml.ctx), 0, -1, -1);
        llama_tokens img_dummy_toks = make_token_seq(p_media.tokens.size(), 7019);
        decode_range(ml.ctx, 0, img_dummy_toks, 0, img_dummy_toks.size());
        CHECK(!cache.should_skip_prefill_checkpoint(0, p_media.tokens, {}, (int64_t) p_media.tokens.size(), 1, ml.ctx));
        CHECK(cache.retained_disk_ckpt_pos_max(0, p_media.tokens, {}) == -1);
        CHECK(cache.save(p_media, ml.ctx, nullptr, 0));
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

    // 8e. Kimi-K3.1 hybrid_idx (!compact_kpool): supports ATTN|RECR|IDX lockstep split-part parking!
    {
        MiniModel mk(kimi_k31_path);
        CHECK(llama_state_seq_park_parts(mk.ctx) ==
              ((1u << LLAMA_STATE_PARK_ATTN) | (1u << LLAMA_STATE_PARK_RECR) | (1u << LLAMA_STATE_PARK_IDX)));
        CHECK(!llama_state_seq_park_is_compact(mk.ctx));
        TempDir tmp("kimi_k31");
        server_prompt_cache cache(0, 0, tmp.path.string(), 64);

        llama_tokens toks = make_token_seq(56, 7011);
        llama_memory_seq_rm(llama_get_memory(mk.ctx), 0, -1, -1);
        decode_range(mk.ctx, 0, toks, 0, 20);
        auto ck20 = make_checkpoint(mk.ctx, 0, 20);
        decode_range(mk.ctx, 0, toks, 20, 28);
        server_prompt p;
        p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 28), false);
        p.checkpoints.push_back(ck20);
        CHECK(cache.save(p, mk.ctx, nullptr, 0));
        CHECK(cache.states.size() == 1);
        CHECK(cache.states.back().disk_is_incremental);
        CHECK(!cache.states.back().disk_is_seq_file);
        CHECK(cache.states.back().disk_attn_segs.size() == 1);
        CHECK(cache.states.back().disk_attn_segs[0].idx_file != nullptr);
        CHECK(cache.states.back().disk_idx_tail.file == nullptr);

        // Case 1 reload + append-only _idx_1.bin growth
        llama_memory_seq_rm(llama_get_memory(mk.ctx), 0, -1, -1);
        server_prompt loaded;
        CHECK(cache.load(loaded, server_tokens(llama_tokens(toks.begin(), toks.begin() + 40), false), {}, mk.ctx, nullptr, 0));
        decode_range(mk.ctx, 0, toks, 28, 40);
        loaded.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 40), false);
        CHECK(cache.save(loaded, mk.ctx, nullptr, 0));
        CHECK(cache.states.back().disk_attn_segs.size() == 2);
        CHECK(cache.states.back().disk_attn_segs[1].idx_file != nullptr);

        // Case 2 rewind trims ATTN + lockstep IDX to ck20 and reproduces exact logits
        llama_tokens div = toks;
        div[24] = (llama_token) (259 + ((div[24] - 259 + 3) % 26));
        llama_memory_seq_rm(llama_get_memory(mk.ctx), 0, -1, -1);
        server_prompt rew;
        CHECK(cache.load(rew, server_tokens(div, false), {}, mk.ctx, nullptr, 0));
        CHECK(rew.tokens.size() == 20);
        auto got = decode_range(mk.ctx, 0, div, 20, 56);
        assert_logits_close(got, reference_logits(mk.ctx, div));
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

// ---- Test 9b: a drive too full even without this cache keeps the entries there are ----
void test_full_drive_keeps_entries(const fs::path & qwen35_path) {
#ifdef __GLIBC__
    std::printf("[9b] test_full_drive_keeps_entries...\n");
    MiniModel m(qwen35_path);
    TempDir tmp("full");
    server_prompt_cache cache(0, 0, tmp.path.string(), /*limit_disk_mib=*/64);
    const auto save_chat = [&](int seed) {
        const llama_tokens toks = make_token_seq(40, seed);
        llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
        decode_range(m.ctx, 0, toks, 0, 28);
        auto ckpt = make_checkpoint(m.ctx, 0, 28);
        decode_range(m.ctx, 0, toks, 28, 32);
        server_prompt p;
        p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 32), false);
        p.checkpoints.push_back(ckpt);
        cache.save(p, m.ctx, nullptr, 0);
        cache.drain_deferred_removals();
    };
    save_chat(8101);
    save_chat(8102);
    const size_t before = sum_ckpt_bytes_on_disk(tmp.path);
    CHECK(before > 0);

    g_drive_free = 1ull << 20;
    std::error_code ec;
    CHECK(fs::space(tmp.path, ec).available <= 1ull << 20);
    save_chat(8103);
    g_drive_free = UINT64_MAX;
    CHECK(sum_ckpt_bytes_on_disk(tmp.path) == before);
    std::printf("  PASS\n");
#else
    (void) qwen35_path;
#endif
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

// ---- Test 12: Persistent single-ring queued_prefetch_disk_stream_reader & producer hashing ----

void test_queued_prefetch_pipeline_and_hash_in_producer(const fs::path & qwen35_path) {
    std::printf("[12/18] test_queued_prefetch_pipeline_and_hash_in_producer...\n");
    TempDir tmp("qprefetch");

    const std::vector<size_t> sizes = { 40, 12345, 1u << 20, (2u << 20) + 524291 };
    std::vector<queued_prefetch_disk_stream_reader::QueueEntry> entries;
    std::vector<std::vector<uint8_t>> payloads(sizes.size());
    std::vector<uint64_t> expected_hashes(sizes.size());

    for (size_t i = 0; i < sizes.size(); ++i) {
        const std::string p = (tmp.path / ("q_" + std::to_string(i) + ".bin")).string();
        payloads[i].resize(sizes[i]);
        for (size_t k = 0; k < sizes[i]; ++k) {
            payloads[i][k] = static_cast<uint8_t>((k * 73u + i * 19u + 5u) & 0xffu);
        }
        const size_t hash_len = sizes[i] - sizeof(uint64_t);
        const uint64_t fh = fast_hash64(payloads[i].data(), hash_len);
        std::memcpy(payloads[i].data() + hash_len, &fh, sizeof(fh));
        expected_hashes[i] = fh;

        std::ofstream out(p, std::ios::binary);
        out.write(reinterpret_cast<const char *>(payloads[i].data()), static_cast<std::streamsize>(payloads[i].size()));
        CHECK(out.good());
        entries.push_back({ p, hash_len });
    }

    {
        queued_prefetch_disk_stream_reader qreader(1u << 20);
        CHECK(qreader.open_queue(entries));
        CHECK(qreader.active_buffer_bytes() <= (2u << 20));
        CHECK(qreader.thread_spawn_count() == 1);

        for (size_t i = 0; i < sizes.size(); ++i) {
            CHECK(qreader.advance_job(i));
            const size_t hash_len = sizes[i] - sizeof(uint64_t);
            std::vector<uint8_t> got_body;
            got_body.reserve(hash_len);
            if (i % 2 == 0) {
                got_body.resize(hash_len);
                CHECK(qreader.read(got_body.data(), got_body.size()));
            } else {
                CHECK(qreader.read_chunks(hash_len, [&](const uint8_t * ptr, size_t take) -> bool {
                    got_body.insert(got_body.end(), ptr, ptr + take);
                    return true;
                }));
            }
            CHECK(got_body.size() == hash_len);
            CHECK(std::memcmp(got_body.data(), payloads[i].data(), hash_len) == 0);
            CHECK(qreader.checksum() == expected_hashes[i]);
            uint64_t tail_hash = 0;
            CHECK(qreader.read(&tail_hash, sizeof(tail_hash)));
            CHECK(tail_hash == expected_hashes[i]);
            CHECK(qreader.bytes_read() == sizes[i]);
            CHECK(qreader.at_eof());
        }
        CHECK(qreader.hashed_bytes() > 0);
        qreader.close();
        CHECK(qreader.active_buffer_bytes() == 0);
    }

    // Corrupt header fields in PRT1 load: bad magic, bad version, bad kind, adversarial meta_size, truncated footer
    {
        MiniModel m(qwen35_path);
        TempDir ctmp("corrupt_hdr");
        server_prompt_cache cache(0, 0, ctmp.path.string(), 64);
        llama_tokens toks = make_token_seq(48, 12001);
        decode_range(m.ctx, 0, toks, 0, 28);
        auto ckpt = make_checkpoint(m.ctx, 0, 28);
        decode_range(m.ctx, 0, toks, 28, 32);
        server_prompt p;
        p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 32), false);
        p.checkpoints.push_back(ckpt);

        auto corrupt_and_verify = [&](size_t off, uint64_t val, size_t drop_tail) {
            llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
            decode_range(m.ctx, 0, toks, 0, 32);
            CHECK(cache.save(p, m.ctx, nullptr, 0));
            CHECK(cache.states.back().disk_is_incremental);
            const std::string apath = cache.states.back().disk_attn_segs[0].file->path;
            if (drop_tail > 0) {
                truncate_file_by(apath, drop_tail);
            } else {
                std::fstream f(apath, std::ios::in | std::ios::out | std::ios::binary);
                f.seekp((std::streamoff) off);
                f.write(reinterpret_cast<const char *>(&val), 4);
                f.flush();
            }
            server_prompt loaded;
            CHECK(!cache.load(loaded, server_tokens(toks, false), {}, m.ctx, nullptr, 0));
            CHECK(cache.states.empty());
        };
        corrupt_and_verify(0, 0xdeadbeefULL, 0);   // bad magic
        corrupt_and_verify(4, 99, 0);              // bad version
        corrupt_and_verify(8, 9, 0);               // bad kind
        corrupt_and_verify(28, 0x7fffffffULL, 0);  // adversarial meta_size
        corrupt_and_verify(0, 0, 12);              // truncated before footer
    }
    std::printf("  PASS\n");
}

// ---- Test 13: P2 park_tensor_write_cb batched ggml_backend_tensor_get_n & host_ptr fast path ----

void test_park_batched_dma_and_cached_host_ptr(const fs::path & qwen35_path) {
    std::printf("[13/18] test_park_batched_dma_and_cached_host_ptr...\n");
    MiniModel m(qwen35_path);
    llama_tokens toks = make_token_seq(32, 13001);
    decode_range(m.ctx, 0, toks, 0, 32);

    size_t tensor_bytes = 0;
    const size_t meta_sz = llama_state_seq_park_get(
            m.ctx, 0, LLAMA_STATE_PARK_RECR, 0, nullptr, 0, nullptr, nullptr, &tensor_bytes);
    CHECK(meta_sz > 0 && tensor_bytes > 0);

    TempDir tmp("dma_batch");
    const std::string p_ref   = (tmp.path / "ref.bin").string();
    const std::string p_batch = (tmp.path / "batch.bin").string();

    {
        disk_stream_writer w(1u << 20, 0);
        CHECK(w.open(p_ref));
        park_tensor_write_ctx<disk_stream_writer> wctx;
        wctx.writer = &w;
        std::vector<uint8_t> meta(meta_sz);
        CHECK(llama_state_seq_park_get(
                m.ctx, 0, LLAMA_STATE_PARK_RECR, 0, meta.data(), meta.size(),
                park_tensor_write_cb<disk_stream_writer>, &wctx, nullptr) == meta_sz);
        CHECK(flush_park_tensor_write_ctx(wctx));
        CHECK(wctx.bytes_fed == tensor_bytes);
        CHECK(wctx.host_ptr_calls > 0);
        CHECK(wctx.staging.capacity() == 0);
        CHECK(w.finish());
    }

    {
        disk_stream_writer w(1u << 20, 0);
        CHECK(w.open(p_batch));
        park_tensor_write_ctx<disk_stream_writer> wctx;
        wctx.writer                  = &w;
        wctx.force_uncached_for_test = true;
        wctx.gpu_batch_cap           = std::max<size_t>(tensor_bytes, 64u << 10);
        std::vector<uint8_t> meta(meta_sz);
        CHECK(llama_state_seq_park_get(
                m.ctx, 0, LLAMA_STATE_PARK_RECR, 0, meta.data(), meta.size(),
                park_tensor_write_cb<disk_stream_writer>, &wctx, nullptr) == meta_sz);
        CHECK(flush_park_tensor_write_ctx(wctx));
        CHECK(wctx.bytes_fed == tensor_bytes);
        CHECK(wctx.get_n_calls > 0 || wctx.get_1_calls > 0);
        CHECK(wctx.host_ptr_calls == 0);
        CHECK(wctx.staging.capacity() == 0);
        CHECK(w.finish());
    }

    CHECK(fs::file_size(p_ref) == fs::file_size(p_batch));
    std::ifstream f1(p_ref, std::ios::binary), f2(p_batch, std::ios::binary);
    std::vector<uint8_t> b1((std::istreambuf_iterator<char>(f1)), {}), b2((std::istreambuf_iterator<char>(f2)), {});
    CHECK(b1 == b2);
    std::printf("  PASS\n");
}

// ---- Test 14: P4 disk_stream_writer(compute_hash=false) & single-pass chk hashing ----

void test_disk_stream_writer_no_hash_and_single_chk_hash(const fs::path & qwen35_path) {
    std::printf("[14/18] test_disk_stream_writer_no_hash_and_single_chk_hash...\n");
    TempDir tmp("nohash");
    const std::string p1 = (tmp.path / "h1.bin").string();
    std::vector<uint8_t> buf(512u << 10, 0x3c);
    {
        disk_stream_writer w(64u << 10, 0, /*compute_hash=*/false);
        CHECK(w.open(p1));
        CHECK(w.write(buf.data(), buf.size()));
        CHECK(w.checksum() == 0);
        CHECK(w.finish());
        CHECK(fs::file_size(p1) == buf.size());
    }

    MiniModel m(qwen35_path);
    llama_tokens toks = make_token_seq(32, 14001);
    decode_range(m.ctx, 0, toks, 0, 28);
    auto ckpt = make_checkpoint(m.ctx, 0, 28);

    const std::string p_std = (tmp.path / "chk_std.bin").string();
    const std::string p_pre = (tmp.path / "chk_pre.bin").string();
    size_t b_std = 0, b_pre = 0;
    uint64_t fh_std = 0, rh_std = 0, fh_pre = 0, rh_pre = 0;
    CHECK(write_recr_ckpt_part_file(p_std, *ckpt, 0, &b_std, &fh_std, &rh_std));
    const uint64_t pre_fh = compute_recr_ckpt_file_hash(*ckpt);
    CHECK(pre_fh == fh_std);
    CHECK(write_recr_ckpt_part_file(p_pre, *ckpt, 0, &b_pre, &fh_pre, &rh_pre, pre_fh));
    CHECK(b_std == b_pre && fh_std == fh_pre);

    std::ifstream fs1(p_std, std::ios::binary), fs2(p_pre, std::ios::binary);
    std::vector<uint8_t> d1((std::istreambuf_iterator<char>(fs1)), {}), d2((std::istreambuf_iterator<char>(fs2)), {});
    CHECK(d1 == d2);
    std::printf("  PASS\n");
}

// ---- Test 15: P1 incremental checkpoint stride skips redundant prefill chk <= 256 tok ----

void test_p1_incremental_ckpt_stride_and_skip_prefill(const fs::path & qwen35_path) {
    std::printf("[15/18] test_p1_incremental_ckpt_stride_and_skip_prefill...\n");
    MiniModel m(qwen35_path, /*n_ctx=*/512);
    TempDir tmp("p1_stride");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    llama_tokens toks = make_token_seq(360, 15001);
    server_tokens st_32(llama_tokens(toks.begin(), toks.begin() + 32), false);
    CHECK(cache.retained_disk_ckpt_pos_max(0, st_32, {}) == -1);
    CHECK(!cache.should_skip_prefill_checkpoint(0, st_32, {}, 32, /*n_ctx_checkpoints=*/1, m.ctx));

    decode_range(m.ctx, 0, toks, 0, 28);
    auto ckpt28 = make_checkpoint(m.ctx, 0, 28);
    decode_range(m.ctx, 0, toks, 28, 32);
    server_prompt p1;
    p1.tokens = st_32.clone();
    p1.checkpoints.push_back(ckpt28);
    CHECK(cache.save(p1, m.ctx, nullptr, 0));
    const ino_t chk28_ino = file_inode(cache.states.back().disk_recr_ckpts[0].file->path);

    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt loaded;
    server_tokens st_64(llama_tokens(toks.begin(), toks.begin() + 64), false);
    CHECK(cache.load(loaded, st_64, {}, m.ctx, nullptr, 0));
    CHECK(cache.retained_disk_ckpt_pos_max(0, st_64, {}) == 27);
    CHECK(cache.should_skip_prefill_checkpoint(0, st_64, {}, 64, 1, m.ctx));
    CHECK(!cache.should_skip_prefill_checkpoint(0, st_64, {}, 64, 2, m.ctx));
    server_tokens st_300(llama_tokens(toks.begin(), toks.begin() + 300), false);
    CHECK(!cache.should_skip_prefill_checkpoint(0, st_300, {}, 300, 1, m.ctx));

    decode_range(m.ctx, 0, toks, 32, 64);
    loaded.tokens = st_64.clone();
    reset_hook(/*enabled=*/true, /*require_parallel=*/2, /*fail_channel=*/-1);
    CHECK(cache.save(loaded, m.ctx, nullptr, 0));
    CHECK(g_hook.ch_opens[0] == 1 && g_hook.ch_opens[1] == 1);
    reset_hook(false);
    CHECK(cache.states.back().disk_recr_ckpts.size() == 1);
    CHECK(file_inode(cache.states.back().disk_recr_ckpts[0].file->path) == chk28_ino);
    std::printf("  PASS\n");
}

// ---- Test 16: P5 save atomicity on budget/IO fail + unlink drain + LRU slot eviction ----

void test_p5_save_atomicity_lru_and_unlink_drain(const fs::path & qwen35_path) {
    std::printf("[16/18] test_p5_save_atomicity_lru_and_unlink_drain...\n");
    MiniModel m(qwen35_path);
    TempDir tmp("atomicity");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    llama_tokens toks_a = make_token_seq(64, 16001);
    llama_tokens toks_b = make_token_seq(64, 16002);
    llama_tokens toks_c = make_token_seq(64, 16003);

    decode_range(m.ctx, 0, toks_a, 0, 28);
    auto ck_a = make_checkpoint(m.ctx, 0, 28);
    decode_range(m.ctx, 0, toks_a, 28, 32);
    server_prompt p_a1;
    p_a1.tokens = server_tokens(llama_tokens(toks_a.begin(), toks_a.begin() + 32), false);
    p_a1.checkpoints.push_back(ck_a);
    CHECK(cache.save(p_a1, m.ctx, nullptr, 0));

    const size_t a1_bytes = cache.disk_size();
    const std::string a1_seg0 = cache.states.back().disk_attn_segs[0].file->path;
    const std::string a1_chk0 = cache.states.back().disk_recr_ckpts[0].file->path;

    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt loaded_a;
    CHECK(cache.load(loaded_a, server_tokens(llama_tokens(toks_a.begin(), toks_a.begin() + 48), false), {}, m.ctx, nullptr, 0));
    decode_range(m.ctx, 0, toks_a, 32, 48);
    loaded_a.tokens = server_tokens(llama_tokens(toks_a.begin(), toks_a.begin() + 48), false);
    loaded_a.checkpoints.push_back(ck_a);

    reset_hook(/*enabled=*/true, /*require_parallel=*/0, /*fail_channel=*/1);
    CHECK(!cache.save(loaded_a, m.ctx, nullptr, 0));
    reset_hook(false);

    CHECK(fs::exists(a1_seg0) && fs::exists(a1_chk0));
    for (const auto & e : fs::directory_iterator(tmp.path)) {
        CHECK(e.path().extension() != ".part");
    }
    cache.limit_disk_size = 1;
    CHECK(!cache.save(loaded_a, m.ctx, nullptr, 0));
    CHECK(fs::exists(a1_seg0) && fs::exists(a1_chk0));
    CHECK(cache.disk_size() > 0);

    // 16b. True LRU slot eviction (-np 3): populate slot 0 FIRST (LRU), then slot 1 SECOND (MRU), then save slot 2.
    MiniModel m2(qwen35_path, /*n_ctx=*/768, /*n_seq_max=*/3);
    TempDir tmp_lru("lru");
    server_prompt_cache lru_cache(0, 0, tmp_lru.path.string(), 64);
    auto load_slot = [&](int slot, const llama_tokens & toks) {
        llama_memory_seq_rm(llama_get_memory(m2.ctx), slot, -1, -1);
        decode_range(m2.ctx, slot, toks, 0, 28);
        auto ck = make_checkpoint(m2.ctx, slot, 28);
        decode_range(m2.ctx, slot, toks, 28, 32);
        server_prompt ps;
        ps.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 32), false);
        ps.checkpoints.push_back(ck);
        CHECK(lru_cache.save(ps, m2.ctx, nullptr, slot));
        llama_memory_seq_rm(llama_get_memory(m2.ctx), slot, -1, -1);
        server_prompt l;
        CHECK(lru_cache.load(l, server_tokens(toks, false), {}, m2.ctx, nullptr, slot));
    };
    load_slot(0, toks_a);
    const std::string slot0_seg = lru_cache.active_slot_first_file_for_test(0);
    load_slot(1, toks_b);
    const std::string slot1_seg = lru_cache.active_slot_first_file_for_test(1);
    const size_t two_slots_bytes = lru_cache.disk_size();
    CHECK(two_slots_bytes > a1_bytes / 2);

    // Measure slot1 + fresh C entry accurately so C + slot1 <= limit < slot0 + slot1 + C
    const size_t slot1_only_bytes = two_slots_bytes / 2;
    lru_cache.limit_disk_size = slot1_only_bytes + a1_bytes + 4096;
    llama_memory_seq_rm(llama_get_memory(m2.ctx), 2, -1, -1);
    decode_range(m2.ctx, 2, toks_c, 0, 28);
    auto ck_c = make_checkpoint(m2.ctx, 2, 28);
    decode_range(m2.ctx, 2, toks_c, 28, 32);
    server_prompt p_c;
    p_c.tokens = server_tokens(llama_tokens(toks_c.begin(), toks_c.begin() + 32), false);
    p_c.checkpoints.push_back(ck_c);
    CHECK(lru_cache.save(p_c, m2.ctx, nullptr, /*id_slot=*/2));
    lru_cache.drain_deferred_removals();
    CHECK(!fs::exists(slot0_seg));
    CHECK(fs::exists(slot1_seg));
    std::printf("  PASS\n");
}

// ---- Test 17: P5 corrupt shared ref purges all siblings & load() falls back to shorter match ----

void test_p5_corrupt_shared_ref_and_candidate_fallback(const fs::path & llama_path) {
    std::printf("[17/18] test_p5_corrupt_shared_ref_and_candidate_fallback...\n");
    MiniModel m(llama_path);
    TempDir tmp("corrupt_fb");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    llama_tokens toks = make_token_seq(64, 17001);
    llama_tokens s_toks(toks.begin(), toks.begin() + 21);
    s_toks[20] = (llama_token) (259 + ((s_toks[20] - 259 + 1) % 26));
    decode_range(m.ctx, 0, s_toks, 0, 21);
    server_prompt p_short;
    p_short.tokens = server_tokens(s_toks, false);
    CHECK(cache.save(p_short, m.ctx, nullptr, 0));

    llama_tokens b_toks = toks;
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    decode_range(m.ctx, 0, b_toks, 0, 32);
    server_prompt p_b1;
    p_b1.tokens = server_tokens(llama_tokens(b_toks.begin(), b_toks.begin() + 32), false);
    CHECK(cache.save(p_b1, m.ctx, nullptr, 0));
    const std::string shared_seg0 = cache.states.back().disk_attn_segs[0].file->path;

    // Load B1 into slot 0 -> save B2a [0..40) reusing shared_seg0, then simulate a second sibling
    // branch B2b in states (sharing shared_seg0 via shared_ptr, e.g. from non-destructive save/branching).
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt tmp_l;
    CHECK(cache.load(tmp_l, server_tokens(llama_tokens(b_toks.begin(), b_toks.begin() + 40), false), {}, m.ctx, nullptr, 0));
    decode_range(m.ctx, 0, b_toks, 32, 40);
    tmp_l.tokens = server_tokens(llama_tokens(b_toks.begin(), b_toks.begin() + 40), false);
    CHECK(cache.save(tmp_l, m.ctx, nullptr, 0));
    CHECK(cache.states.back().disk_attn_segs[0].file->path == shared_seg0);

    // Add divergent sibling branch B2b sharing the exact same shared_seg0 disk_file_ref
    {
        server_prompt_cache_state sib;
        llama_tokens b2b = b_toks;
        b2b[34] = 282;
        b2b.resize(38);
        sib.prompt.tokens       = server_tokens(b2b, false);
        sib.prompt.lora         = cache.states.back().prompt.lora;
        sib.disk_is_incremental = true;
        sib.disk_park_parts     = cache.states.back().disk_park_parts;
        sib.disk_n_kv           = 38;
        sib.disk_attn_segs.push_back(cache.states.back().disk_attn_segs[0]);
        cache.states.push_back(std::move(sib));
    }
    CHECK(cache.states.size() == 3); // S_short, B2a, B2b

    flip_byte_in_file(shared_seg0, 48);
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt loaded;
    CHECK(cache.load(loaded, server_tokens(b_toks, false), {}, m.ctx, nullptr, 0));
    // Verify BOTH corrupted B2 entries sharing shared_seg0 were purged and fallback loaded S_short!
    CHECK(cache.states.empty());
    CHECK(loaded.tokens.size() == 20);
    CHECK(!fs::exists(shared_seg0));
    auto got = decode_range(m.ctx, 0, b_toks, 20, 64);
    assert_logits_close(got, reference_logits(m.ctx, b_toks));
    std::printf("  PASS\n");
}

// ---- Test 18: P6 smart ATTN segment compaction (>32 segs preserves seg0) & wide trim (>512 wasted) ----

void test_p6_attn_compaction_and_wide_trim(const fs::path & llama_path) {
    std::printf("[18/18] test_p6_attn_compaction_and_wide_trim...\n");
    MiniModel m(llama_path, /*n_ctx=*/512);
    TempDir tmp("p6_compact");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    llama_tokens toks = make_token_seq(200, 18001);
    decode_range(m.ctx, 0, toks, 0, 32);
    server_prompt p;
    p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 32), false);
    CHECK(cache.save(p, m.ctx, nullptr, 0));
    const std::string seg0_path = cache.states.back().disk_attn_segs[0].file->path;
    const ino_t seg0_ino = file_inode(seg0_path);

    size_t pos = 32;
    for (int t = 0; t < 34; ++t) {
        llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
        server_prompt loaded;
        CHECK(cache.load(loaded, server_tokens(llama_tokens(toks.begin(), toks.begin() + pos + 4), false), {}, m.ctx, nullptr, 0));
        decode_range(m.ctx, 0, toks, pos, pos + 4);
        pos += 4;
        loaded.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + pos), false);
        CHECK(cache.save(loaded, m.ctx, nullptr, 0));
    }

    const auto & final_st = cache.states.back();
    CHECK(final_st.disk_attn_segs.size() < 32);
    CHECK(final_st.disk_attn_segs[0].file->path == seg0_path);
    CHECK(file_inode(final_st.disk_attn_segs[0].file->path) == seg0_ino);
    llama_pos prev_end = 0;
    for (const auto & s : final_st.disk_attn_segs) {
        CHECK(s.kv_begin == prev_end && s.kv_end > s.kv_begin);
        prev_end = s.kv_end;
    }
    CHECK(prev_end == (llama_pos) pos);

    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt final_loaded;
    CHECK(cache.load(final_loaded, server_tokens(toks, false), {}, m.ctx, nullptr, 0));
    auto got = decode_range(m.ctx, 0, toks, pos, 200);
    assert_logits_close(got, reference_logits(m.ctx, toks));

    CHECK(!can_trim_reuse_seg_for_test(0, 2000, 1300));   // wasted=700 <= 2048, kept=1300 < 2*700 -> false
    CHECK(can_trim_reuse_seg_for_test(0, 2200, 1600));    // wasted=600 <= 2048, kept=1600 >= 1200 -> true
    CHECK(!can_trim_reuse_seg_for_test(0, 3000, 900));    // wasted=2100 > 2048 -> false
    std::printf("  PASS\n");
}

}  // namespace

// ---- Test 19: queued_prefetch boundary sizes (0, 7, 8, slot_cap+{4,8,12}, truncated) ----
static void test_queued_prefetch_edge_boundaries() {
    TempDir td("dc_v2_qedge");
    const size_t kSlotCap = 64u << 10;
    const std::vector<size_t> sizes = {
        0u, 7u, 8u, 16u, kSlotCap - 4u, kSlotCap, kSlotCap + 4u, kSlotCap + 8u, kSlotCap + 12u
    };
    std::vector<queued_prefetch_disk_stream_reader::QueueEntry> entries;
    std::vector<std::vector<uint8_t>> payloads;
    std::vector<uint64_t> expected_hashes;

    for (size_t i = 0; i < sizes.size(); ++i) {
        const size_t sz = sizes[i];
        std::vector<uint8_t> buf(sz);
        for (size_t j = 0; j < sz; ++j) {
            buf[j] = static_cast<uint8_t>((i * 37u + j * 131u + 9u) & 0xFFu);
        }
        const fs::path p = td.path / ("edge_" + std::to_string(i) + ".bin");
        {
            std::ofstream ofs(p, std::ios::binary);
            if (!buf.empty()) {
                ofs.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
            }
            CHECK(ofs.good());
        }
        const size_t hprefix = (sz > sizeof(uint64_t)) ? (sz - sizeof(uint64_t)) : 0u;
        disk_fast_hasher h;
        if (hprefix > 0) {
            h.update(buf.data(), hprefix);
        }
        expected_hashes.push_back(h.checksum());
        payloads.push_back(std::move(buf));
        entries.push_back({ p.string(), hprefix, sz });
    }

    queued_prefetch_disk_stream_reader qr(kSlotCap);
    CHECK(qr.open_queue(entries));
    CHECK(qr.thread_spawn_count() == 1);
    CHECK(qr.active_buffer_bytes() <= (2u * kSlotCap));

    for (size_t i = 0; i < sizes.size(); ++i) {
        CHECK(qr.advance_job(i));
        std::vector<uint8_t> got(sizes[i]);
        if (!got.empty()) {
            CHECK(qr.read(got.data(), got.size()));
        }
        CHECK(qr.at_eof());
        CHECK(got == payloads[i]);
        CHECK(qr.bytes_read() == sizes[i]);
        CHECK(qr.checksum() == expected_hashes[i]);
    }
    qr.close();
    CHECK(qr.active_buffer_bytes() == 0);

    // Explicit EOF-slot stall regression check: interleaved & consecutive 0-byte files + missing file error isolation.
    {
        TempDir td2("dc_v2_qzero");
        const std::vector<size_t> sizes2 = { 0u, 0u, 17u, 0u, 64u, 0u, 7u };
        std::vector<queued_prefetch_disk_stream_reader::QueueEntry> entries2;
        std::vector<std::vector<uint8_t>> payloads2;
        for (size_t i = 0; i < sizes2.size(); ++i) {
            std::vector<uint8_t> buf(sizes2[i], static_cast<uint8_t>(0x40 + i));
            const fs::path p = td2.path / ("z_" + std::to_string(i) + ".bin");
            std::ofstream ofs(p, std::ios::binary);
            if (!buf.empty()) {
                ofs.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
            }
            CHECK(ofs.good());
            payloads2.push_back(std::move(buf));
            entries2.push_back({ p.string(), sizes2[i], sizes2[i] });
        }
        queued_prefetch_disk_stream_reader qr2(4096);
        CHECK(qr2.open_queue(entries2));
        for (size_t i = 0; i < sizes2.size(); ++i) {
            CHECK(qr2.advance_job(i));
            std::vector<uint8_t> got(sizes2[i]);
            if (!got.empty()) {
                CHECK(qr2.read(got.data(), got.size()));
            }
            CHECK(qr2.at_eof());
            CHECK(got == payloads2[i]);
        }
        qr2.close();

        // Missing 2nd file MUST NOT fail 0-byte job 0; job 1 reports error cleanly.
        const std::string p_ok0 = (td2.path / "z_0.bin").string();
        const std::string p_missing = (td2.path / "does_not_exist.bin").string();
        queued_prefetch_disk_stream_reader qr_err(4096);
        CHECK(qr_err.open_queue({ { p_ok0, 0, 0 }, { p_missing, 16, 16 } }));
        CHECK(qr_err.advance_job(0));
        CHECK(qr_err.at_eof());
        CHECK(qr_err.advance_job(1));
        uint8_t dummy = 0;
        CHECK(!qr_err.read(&dummy, 1));
        qr_err.close();
    }

    // Exercise copy_to_dst AVX2 NT 64 KiB boundary sizes (dst_is_cached=false default & true) + unaligned dst.
    {
        TempDir td3("dc_v2_qnt");
        const std::vector<size_t> nt_sizes = { 65535u, 65536u, 65537u, 131091u };
        std::vector<queued_prefetch_disk_stream_reader::QueueEntry> entries3;
        std::vector<std::vector<uint8_t>> payloads3;
        std::vector<uint64_t> hashes3;
        for (size_t i = 0; i < nt_sizes.size(); ++i) {
            const size_t sz = nt_sizes[i];
            std::vector<uint8_t> buf(sz);
            for (size_t j = 0; j < sz; ++j) {
                buf[j] = static_cast<uint8_t>((i * 53u + j * 97u + 19u) & 0xFFu);
            }
            const fs::path p = td3.path / ("nt_" + std::to_string(i) + ".bin");
            std::ofstream ofs(p, std::ios::binary);
            ofs.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
            CHECK(ofs.good());
            hashes3.push_back(fast_hash64(buf.data(), buf.size()));
            payloads3.push_back(std::move(buf));
            entries3.push_back({ p.string(), sz, sz });
        }
        for (const bool cached : { false, true }) {
            queued_prefetch_disk_stream_reader qr3(256u << 10);
            CHECK(!qr3.dst_is_cached());
            qr3.set_dst_is_cached(cached);
            CHECK(qr3.dst_is_cached() == cached);
            CHECK(qr3.open_queue(entries3));
            CHECK(qr3.active_buffer_bytes() <= (512u << 10));
            for (size_t i = 0; i < nt_sizes.size(); ++i) {
                CHECK(qr3.advance_job(i));
                // Offset by 3 bytes to test head-alignment + AVX2 NT loop + tail bytes.
                std::vector<uint8_t> padded(nt_sizes[i] + 35u, 0xCC);
                CHECK(qr3.read(padded.data() + 3u, nt_sizes[i]));
                CHECK(qr3.at_eof());
                CHECK(std::memcmp(padded.data() + 3u, payloads3[i].data(), nt_sizes[i]) == 0);
                CHECK(padded[0] == 0xCC && padded[2] == 0xCC && padded[nt_sizes[i] + 3u] == 0xCC);
                CHECK(qr3.checksum() == hashes3[i]);
            }
            qr3.close();
            CHECK(qr3.active_buffer_bytes() == 0);
        }
    }
    std::printf("[PASS] test_queued_prefetch_edge_boundaries\n");
}

// ---- Test 20: P1 Turn-3 in-slot rewind_active_slot_from_disk() ----

static void test_p1_in_slot_rewind_from_disk(const fs::path & qwen35_path) {
    std::printf("[20/26] test_p1_in_slot_rewind_from_disk...\n");
    MiniModel m(qwen35_path, /*n_ctx=*/512);
    TempDir tmp("p1_rewind");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    llama_tokens toks_a = make_token_seq(64, 20001);
    decode_range(m.ctx, 0, toks_a, 0, 28);
    auto ck28 = make_checkpoint(m.ctx, 0, 28);
    decode_range(m.ctx, 0, toks_a, 28, 40);
    server_prompt p1;
    p1.tokens = server_tokens(llama_tokens(toks_a.begin(), toks_a.begin() + 40), false);
    p1.checkpoints.push_back(ck28);
    CHECK(cache.save(p1, m.ctx, nullptr, 0));

    // Turn 2: load into slot 0 -> continue decoding 40..56 (without creating a new RAM ckpt, mimicking should_skip_prefill_checkpoint)
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt slot_prompt;
    CHECK(cache.load(slot_prompt, server_tokens(llama_tokens(toks_a.begin(), toks_a.begin() + 56), false), {}, m.ctx, nullptr, 0));
    CHECK(slot_prompt.checkpoints.empty());
    decode_range(m.ctx, 0, toks_a, 40, 56);
    slot_prompt.tokens = server_tokens(llama_tokens(toks_a.begin(), toks_a.begin() + 56), false);

    // Turn 3 diverges at token 36 while still in slot 0 -> get_reuse() returns n_past == 0, ckpt == nullptr -> P1 rewind!
    llama_tokens toks_rew = toks_a;
    toks_rew[36] = (llama_token) (259 + ((toks_rew[36] - 259 + 7) % 26));
    const llama_pos pmin = llama_memory_seq_pos_min(llama_get_memory(m.ctx), 0);
    const auto reuse = slot_prompt.get_reuse(36, /*has_new_tokens=*/true, /*n_swa=*/0, pmin);
    CHECK(reuse.n_past == 0 && reuse.ckpt == nullptr);

    llama_pos out_pos = 0;
    int32_t   out_np  = 0;
    CHECK(cache.rewind_active_slot_from_disk(slot_prompt, m.ctx, 0, 36, true, 0, nullptr, &out_pos, &out_np, nullptr));
    CHECK(out_pos == 28 && out_np == 28);
    CHECK(slot_prompt.tokens.size() == 28);
    CHECK(llama_memory_seq_pos_max(llama_get_memory(m.ctx), 0) == 27);

    auto got = decode_range(m.ctx, 0, toks_rew, 28, 64);
    assert_logits_close(got, reference_logits(m.ctx, toks_rew));
    std::printf("  PASS\n");
}

// ---- Test 21: Qwen4exp compact_kpool (CPK1 v2, unaligned trim guard, atomic state_drop rollback) ----

static void test_qwen4exp_compact_kpool_and_atomic_rollback(const fs::path & qwen4exp_path) {
    std::printf("[21/26] test_qwen4exp_compact_kpool_and_atomic_rollback...\n");
    MiniModel mq(qwen4exp_path, /*n_ctx=*/512, /*n_seq_max=*/2);
    CHECK(llama_state_seq_park_parts(mq.ctx) ==
          ((1u << LLAMA_STATE_PARK_ATTN) | (1u << LLAMA_STATE_PARK_RECR) | (1u << LLAMA_STATE_PARK_IDX)));
    CHECK(llama_state_seq_park_is_compact(mq.ctx));

    TempDir tmp("qwen4");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);
    llama_tokens toks = make_token_seq(64, 21001);

    // kpool == 4: ckpt@24 is kpool-aligned, ckpt@26 is unaligned (< pool_end)
    decode_range(mq.ctx, 0, toks, 0, 24);
    auto ck24 = make_checkpoint(mq.ctx, 0, 24);
    decode_range(mq.ctx, 0, toks, 24, 26);
    auto ck26 = make_checkpoint(mq.ctx, 0, 26);
    decode_range(mq.ctx, 0, toks, 26, 36);

    server_prompt p;
    p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 36), false);
    p.checkpoints.push_back(ck24);
    p.checkpoints.push_back(ck26);
    CHECK(cache.save(p, mq.ctx, nullptr, 0));
    CHECK(cache.states.size() == 1);
    const auto & st = cache.states.back();
    CHECK(st.disk_is_incremental);
    CHECK(st.disk_idx_tail.file != nullptr);
    CHECK(st.disk_idx_kpool == 4);
    CHECK(st.disk_idx_pool_end >= 24);

    // Case 2 rewind to prefix 30 (< 36): must skip unaligned ck26 and pick kpool-aligned ck24!
    llama_tokens div = toks;
    div[30] = (llama_token) (259 + ((div[30] - 259 + 5) % 26));
    llama_memory_seq_rm(llama_get_memory(mq.ctx), 0, -1, -1);
    server_prompt rew;
    CHECK(cache.load(rew, server_tokens(div, false), {}, mq.ctx, nullptr, 0));
    CHECK(rew.tokens.size() == 24);
    CHECK(llama_state_seq_park_can_trim(mq.ctx, 0, 24));
    CHECK(!llama_state_seq_park_can_trim(mq.ctx, 0, 22));
    CHECK(!llama_memory_seq_rm(llama_get_memory(mq.ctx), 0, 22, -1));
    auto got = decode_range(mq.ctx, 0, div, 24, 48);
    assert_logits_close(got, reference_logits(mq.ctx, llama_tokens(div.begin(), div.begin() + 48)));

    // Re-save clean state and test atomic state_drop rollback on corrupted CPK1 _idx.bin
    decode_range(mq.ctx, 0, div, 48, 52);
    rew.tokens = server_tokens(llama_tokens(div.begin(), div.begin() + 52), false);
    cache.states.clear();
    CHECK(cache.save(rew, mq.ctx, nullptr, 0));
    const std::string bad_idx = cache.states.back().disk_idx_tail.file->path;
    const size_t idx_sz = fs::file_size(bad_idx);
    flip_byte_in_file(bad_idx, idx_sz - 12);
    llama_memory_seq_rm(llama_get_memory(mq.ctx), 0, -1, -1);
    server_prompt fail_l;
    CHECK(!cache.load(fail_l, server_tokens(div, false), {}, mq.ctx, nullptr, 0));
    // Atomic rollback MUST leave zero dangling cells in seq 0!
    CHECK(llama_memory_seq_pos_max(llama_get_memory(mq.ctx), 0) < 0);

    // 21b. Mid-CPK1 truncation rollback: triggers state_park_sync_from_cache() populating no_alloc mem_idx,
    // then throws mid-park_compact_read_rows() -> state_drop() -> mem_idx->state_clear() (must NOT SIGABRT!).
    decode_range(mq.ctx, 0, div, 0, 52);
    server_prompt p_trunc;
    p_trunc.tokens = server_tokens(llama_tokens(div.begin(), div.begin() + 52), false);
    cache.states.clear();
    CHECK(cache.save(p_trunc, mq.ctx, nullptr, 0));
    const std::string trunc_idx = cache.states.back().disk_idx_tail.file->path;
    CHECK(fs::file_size(trunc_idx) > 40 + 16);
    fs::resize_file(trunc_idx, 40 + 16);
    llama_memory_seq_rm(llama_get_memory(mq.ctx), 0, -1, -1);
    server_prompt fail_trunc;
    CHECK(!cache.load(fail_trunc, server_tokens(div, false), {}, mq.ctx, nullptr, 0));
    CHECK(llama_memory_seq_pos_max(llama_get_memory(mq.ctx), 0) < 0);

    // 21c. Direct CPK1 restore onto non-empty mem_idx (state_park_sync_from_cache -> state_clear)
    // and CPK1 header corruption rollback on populated mem_idx (state_drop -> state_clear).
    decode_range(mq.ctx, 0, div, 0, 36);
    auto collect_cb = [](void * ud, struct ggml_tensor * t, size_t off, size_t sz, size_t) -> bool {
        auto * out = static_cast<std::vector<uint8_t> *>(ud);
        const size_t cur = out->size();
        out->resize(cur + sz);
        ggml_backend_tensor_get(t, out->data() + cur, off, sz);
        return true;
    };
    struct FeedBuf {
        const std::vector<uint8_t> * buf = nullptr;
        size_t off = 0;
    };
    auto feed_cb = [](void * ud, struct ggml_tensor * t, size_t off, size_t sz, size_t) -> bool {
        auto * f = static_cast<FeedBuf *>(ud);
        if (f->off + sz > f->buf->size()) {
            return false;
        }
        if (t != nullptr) {
            ggml_backend_tensor_set(t, f->buf->data() + f->off, off, sz);
        }
        f->off += sz;
        return true;
    };

    size_t attn_tbytes = 0;
    const size_t attn_meta_sz = llama_state_seq_park_get(
            mq.ctx, 0, LLAMA_STATE_PARK_ATTN, 0, nullptr, 0, nullptr, nullptr, &attn_tbytes);
    CHECK(attn_meta_sz > 0 && attn_tbytes > 0);
    std::vector<uint8_t> attn_meta(attn_meta_sz), attn_payload;
    attn_payload.reserve(attn_tbytes);
    CHECK(llama_state_seq_park_get(
            mq.ctx, 0, LLAMA_STATE_PARK_ATTN, 0, attn_meta.data(), attn_meta.size(),
            collect_cb, &attn_payload, nullptr) == attn_meta_sz);

    size_t idx_tbytes = 0;
    const size_t idx_meta_sz = llama_state_seq_park_get(
            mq.ctx, 0, LLAMA_STATE_PARK_IDX, 0, nullptr, 0, nullptr, nullptr, &idx_tbytes);
    CHECK(idx_meta_sz >= 44 && idx_tbytes > 0);
    std::vector<uint8_t> idx_meta(idx_meta_sz), idx_payload;
    idx_payload.reserve(idx_tbytes);
    CHECK(llama_state_seq_park_get(
            mq.ctx, 0, LLAMA_STATE_PARK_IDX, 0, idx_meta.data(), idx_meta.size(),
            collect_cb, &idx_payload, nullptr) == idx_meta_sz);
    CHECK(idx_payload.size() == idx_tbytes);

    // Park-set ATTN (populates park_sinfos[0] while leaving mem_idx STILL populated with 36 cells!),
    // then park-set valid CPK1 IDX onto non-empty mem_idx -> exercises state_park_sync_from_cache -> state_clear!
    FeedBuf feed_attn{ &attn_payload, 0 };
    CHECK(llama_state_seq_park_set(
            mq.ctx, 0, LLAMA_STATE_PARK_ATTN, false, attn_meta.data(), attn_meta.size(),
            feed_cb, &feed_attn) == attn_meta_sz);
    FeedBuf feed_ok{ &idx_payload, 0 };
    CHECK(llama_state_seq_park_set(
            mq.ctx, 0, LLAMA_STATE_PARK_IDX, false, idx_meta.data(), idx_meta.size(),
            feed_cb, &feed_ok) == idx_meta_sz);
    CHECK(feed_ok.off == idx_tbytes);

    // Corrupt CPK1 header magic while mem_idx is STILL populated -> triggers state_drop -> mem_idx->state_clear!
    std::vector<uint8_t> bad_meta = idx_meta;
    bad_meta[bad_meta.size() - 44] ^= 0xFF;
    FeedBuf feed_bad{ &idx_payload, 0 };
    CHECK(llama_state_seq_park_set(
            mq.ctx, 0, LLAMA_STATE_PARK_IDX, false, bad_meta.data(), bad_meta.size(),
            feed_cb, &feed_bad) == 0);
    CHECK(llama_memory_seq_pos_max(llama_get_memory(mq.ctx), 0) < 0);

    // Verify clean decode still works right after atomic rollback.
    auto got_after = decode_range(mq.ctx, 0, div, 0, 48);
    assert_logits_close(got_after, reference_logits(mq.ctx, llama_tokens(div.begin(), div.begin() + 48)));
    std::printf("  PASS\n");
}

// ---- Test 22: 1-layer ctx_dft + ckpt v2 (data_dft + data_spec) + P1 rewind ----

static void test_ctx_dft_ckpt_v2_and_spec(
        const fs::path & qwen35_path, const fs::path & llama_path, const fs::path & dft_1l_path) {
    std::printf("[22/26] test_ctx_dft_ckpt_v2_and_spec...\n");
    MiniModel mt(qwen35_path);
    MiniModel md(dft_1l_path);
    TempDir tmp("dft_v2");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    llama_tokens toks = make_token_seq(48, 22001);
    decode_range(mt.ctx, 0, toks, 0, 28);
    decode_range(md.ctx, 0, toks, 0, 28);
    auto ck28 = make_checkpoint(mt.ctx, 0, 28);
    ck28->update_dft(md.ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    ck28->data_spec = { 11, 22, 33, 44 };
    decode_range(mt.ctx, 0, toks, 28, 36);
    decode_range(md.ctx, 0, toks, 28, 36);

    server_prompt p;
    p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 36), false);
    p.checkpoints.push_back(ck28);
    const std::vector<uint8_t> tail_spec = { 91, 92, 93 };
    CHECK(cache.save(p, mt.ctx, md.ctx, 0, &tail_spec));
    CHECK(cache.states.size() == 1);
    const auto & st = cache.states.back();
    CHECK(st.disk_is_incremental);
    CHECK(st.disk_dft_tail_file != nullptr && st.disk_dft_tail_raw_size > 0);
    CHECK(st.disk_recr_ckpts.size() == 1);
    CHECK(st.disk_recr_ckpts[0].dft_size > 0 && st.disk_recr_ckpts[0].spec_size == 4);

    // Case 1 reload restores tail_spec + BOTH target and draft KV
    llama_memory_seq_rm(llama_get_memory(mt.ctx), 0, -1, -1);
    llama_memory_seq_rm(llama_get_memory(md.ctx), 0, -1, -1);
    server_prompt l1;
    std::vector<uint8_t> out_spec;
    CHECK(cache.load(l1, server_tokens(toks, false), {}, mt.ctx, md.ctx, 0, &out_spec));
    CHECK(out_spec == tail_spec);
    auto got_t1 = decode_range(mt.ctx, 0, toks, 36, 48);
    auto got_d1 = decode_range(md.ctx, 0, toks, 36, 48);
    assert_logits_close(got_t1, reference_logits(mt.ctx, toks));
    assert_logits_close(got_d1, reference_logits(md.ctx, toks));

    // P1 in-slot rewind restores ck28 data_dft + data_spec!
    llama_tokens div = toks;
    div[32] = (llama_token) (259 + ((div[32] - 259 + 6) % 26));
    std::vector<uint8_t> rew_spec;
    llama_pos rew_pos = 0;
    int32_t   rew_np  = 0;
    l1.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 48), false);
    CHECK(cache.rewind_active_slot_from_disk(l1, mt.ctx, 0, 32, true, 0, md.ctx, &rew_pos, &rew_np, &rew_spec));
    CHECK(rew_pos == 28 && rew_np == 28);
    CHECK(rew_spec == (std::vector<uint8_t>{ 11, 22, 33, 44 }));
    auto got_t2 = decode_range(mt.ctx, 0, div, 28, 48);
    auto got_d2 = decode_range(md.ctx, 0, div, 28, 48);
    assert_logits_close(got_t2, reference_logits(mt.ctx, div));
    assert_logits_close(got_d2, reference_logits(md.ctx, div));

    // 22b. Case 2 disk restore (case2_ckpt) with ctx_dft != nullptr restores ck28 data_dft + data_spec (not tail_spec).
    llama_memory_seq_rm(llama_get_memory(mt.ctx), 0, -1, -1);
    llama_memory_seq_rm(llama_get_memory(md.ctx), 0, -1, -1);
    decode_range(mt.ctx, 0, toks, 0, 36);
    decode_range(md.ctx, 0, toks, 0, 36);
    cache.states.clear();
    cache.release_slot_lineage(0, false);
    CHECK(cache.save(p, mt.ctx, md.ctx, 0, &tail_spec));
    llama_memory_seq_rm(llama_get_memory(mt.ctx), 0, -1, -1);
    llama_memory_seq_rm(llama_get_memory(md.ctx), 0, -1, -1);
    server_prompt l_c2;
    std::vector<uint8_t> c2_spec = { 0xEE };
    CHECK(cache.load(l_c2, server_tokens(div, false), {}, mt.ctx, md.ctx, 0, &c2_spec));
    CHECK(l_c2.tokens.size() == 28);
    CHECK(c2_spec == (std::vector<uint8_t>{ 11, 22, 33, 44 }));
    CHECK(llama_memory_seq_pos_max(llama_get_memory(mt.ctx), 0) == 27);
    CHECK(llama_memory_seq_pos_max(llama_get_memory(md.ctx), 0) == 27);
    auto got_tc2 = decode_range(mt.ctx, 0, div, 28, 48);
    auto got_dc2 = decode_range(md.ctx, 0, div, 28, 48);
    assert_logits_close(got_tc2, reference_logits(mt.ctx, div));
    assert_logits_close(got_dc2, reference_logits(md.ctx, div));

    // 22c. Exact-tail ckpt MUST NOT suppress disk_recr_tail when need_dft is true (has_exact_tail_ckpt && !need_dft).
    llama_memory_seq_rm(llama_get_memory(mt.ctx), 0, -1, -1);
    llama_memory_seq_rm(llama_get_memory(md.ctx), 0, -1, -1);
    decode_range(mt.ctx, 0, toks, 0, 36);
    decode_range(md.ctx, 0, toks, 0, 36);
    auto ck36 = make_checkpoint(mt.ctx, 0, 36);
    ck36->update_dft(md.ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    ck36->data_spec = { 51, 52 };
    server_prompt p_exact;
    p_exact.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 36), false);
    p_exact.checkpoints.push_back(ck36);
    const std::vector<uint8_t> exact_tail_spec = { 71, 72, 73 };
    cache.states.clear();
    cache.release_slot_lineage(0, false);
    CHECK(cache.save(p_exact, mt.ctx, md.ctx, 0, &exact_tail_spec));
    CHECK(cache.states.back().disk_recr_tail.file != nullptr);
    llama_memory_seq_rm(llama_get_memory(mt.ctx), 0, -1, -1);
    llama_memory_seq_rm(llama_get_memory(md.ctx), 0, -1, -1);
    server_prompt l_exact;
    std::vector<uint8_t> out_exact_spec;
    CHECK(cache.load(l_exact, server_tokens(toks, false), {}, mt.ctx, md.ctx, 0, &out_exact_spec));
    CHECK(l_exact.tokens.size() == 36);
    CHECK(out_exact_spec == exact_tail_spec);
    auto got_te = decode_range(mt.ctx, 0, toks, 36, 48);
    auto got_de = decode_range(md.ctx, 0, toks, 36, 48);
    assert_logits_close(got_te, reference_logits(mt.ctx, toks));
    assert_logits_close(got_de, reference_logits(md.ctx, toks));

    // 22d. attn_only partial match with ctx_dft != nullptr MUST NOT restore mismatched tail out_spec.
    {
        MiniModel ml(llama_path);
        TempDir tmp_attn("dft_attn_only");
        server_prompt_cache acache(0, 0, tmp_attn.path.string(), 64);
        llama_memory_seq_rm(llama_get_memory(md.ctx), 0, -1, -1);
        decode_range(ml.ctx, 0, toks, 0, 36);
        decode_range(md.ctx, 0, toks, 0, 36);
        server_prompt pa;
        pa.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 36), false);
        const std::vector<uint8_t> attn_tail_spec = { 81, 82, 83 };
        CHECK(acache.save(pa, ml.ctx, md.ctx, 0, &attn_tail_spec));

        llama_tokens div24 = toks;
        div24[24] = (llama_token) (259 + ((div24[24] - 259 + 9) % 26));
        llama_memory_seq_rm(llama_get_memory(ml.ctx), 0, -1, -1);
        llama_memory_seq_rm(llama_get_memory(md.ctx), 0, -1, -1);
        server_prompt lp;
        std::vector<uint8_t> part_spec = { 0xDD };
        CHECK(acache.load(lp, server_tokens(div24, false), {}, ml.ctx, md.ctx, 0, &part_spec));
        CHECK(lp.tokens.size() == 24);
        CHECK(part_spec.empty());
        CHECK(llama_memory_seq_pos_max(llama_get_memory(ml.ctx), 0) == 23);
        CHECK(llama_memory_seq_pos_max(llama_get_memory(md.ctx), 0) == 23);
        auto got_lp = decode_range(ml.ctx, 0, div24, 24, 48);
        auto got_dp = decode_range(md.ctx, 0, div24, 24, 48);
        assert_logits_close(got_lp, reference_logits(ml.ctx, div24));
        assert_logits_close(got_dp, reference_logits(md.ctx, div24));

        // Full match on attn_only MUST still restore attn_tail_spec.
        llama_memory_seq_rm(llama_get_memory(ml.ctx), 0, -1, -1);
        llama_memory_seq_rm(llama_get_memory(md.ctx), 0, -1, -1);
        decode_range(ml.ctx, 0, toks, 0, 36);
        decode_range(md.ctx, 0, toks, 0, 36);
        acache.states.clear();
        acache.release_slot_lineage(0, false);
        CHECK(acache.save(pa, ml.ctx, md.ctx, 0, &attn_tail_spec));
        llama_memory_seq_rm(llama_get_memory(ml.ctx), 0, -1, -1);
        llama_memory_seq_rm(llama_get_memory(md.ctx), 0, -1, -1);
        server_prompt lf;
        std::vector<uint8_t> full_spec;
        CHECK(acache.load(lf, server_tokens(toks, false), {}, ml.ctx, md.ctx, 0, &full_spec));
        CHECK(lf.tokens.size() == 36);
        CHECK(full_spec == attn_tail_spec);
    }
    std::printf("  PASS\n");
}

// ---- Test 23: alora reject, release_slot_lineage leaks, retained-ckpt fallback & real before-after eviction ----

static void test_alora_reject_release_leaks_retained_fallback_and_eviction(const fs::path & qwen35_path) {
    std::printf("[23/26] test_alora_reject_release_leaks_retained_fallback_and_eviction...\n");
    MiniModel m(qwen35_path);
    TempDir tmp("alora_evict");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    // 23a. lora_all_alora rejected from incremental path and P1 helpers (real GGUF via public llama_adapter_lora_init)
    const std::string alora_path = (tmp.path / "test_alora.gguf").string();
    {
        struct gguf_context * g = gguf_init_empty();
        CHECK(g != nullptr);
        gguf_set_val_str(g, "general.type", "adapter");
        gguf_set_val_str(g, "general.architecture", "qwen35");
        gguf_set_val_str(g, "adapter.type", "lora");
        gguf_set_val_f32(g, "adapter.lora.alpha", 1.0f);
        const uint32_t inv_tok = 42;
        gguf_set_arr_data(g, "adapter.alora.invocation_tokens", GGUF_TYPE_UINT32, &inv_tok, 1);
        CHECK(gguf_write_to_file(g, alora_path.c_str(), /*only_meta=*/false));
        gguf_free(g);
    }
    llama_adapter_lora * al_adapter = llama_adapter_lora_init(m.model, alora_path.c_str());
    CHECK(al_adapter != nullptr);
    CHECK(llama_adapter_get_alora_n_invocation_tokens(al_adapter) == 1);
    std::vector<common_adapter_lora_info> alora = { { alora_path, 1.0f, "", "", al_adapter } };

    llama_tokens toks = make_token_seq(48, 23001);
    decode_range(m.ctx, 0, toks, 0, 28);
    auto ck28 = make_checkpoint(m.ctx, 0, 28);
    decode_range(m.ctx, 0, toks, 28, 36);

    server_prompt p_al;
    p_al.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 36), false);
    p_al.lora   = alora;
    CHECK(!cache.should_skip_prefill_checkpoint(0, p_al.tokens, p_al.lora, 36, 1, m.ctx));
    CHECK(cache.retained_disk_ckpt_pos_max(0, p_al.tokens, p_al.lora) == -1);
    CHECK(!cache.rewind_active_slot_from_disk(p_al, m.ctx, 0, 32));
    CHECK(cache.save(p_al, m.ctx, nullptr, 0));
    CHECK(cache.states.back().disk_is_seq_file && !cache.states.back().disk_is_incremental);
    cache.states.clear();

    // 23b. Retained-ckpt fallback when prompt.checkpoints is non-empty with ONLY out-of-range invalid entry + release_slot_lineage unlinks
    server_prompt p1;
    p1.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 36), false);
    p1.checkpoints.push_back(ck28);
    CHECK(cache.save(p1, m.ctx, nullptr, 0));
    const ino_t ck28_ino = file_inode(cache.states.back().disk_recr_ckpts[0].file->path);

    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt l1;
    CHECK(cache.load(l1, server_tokens(llama_tokens(toks.begin(), toks.begin() + 44), false), {}, m.ctx, nullptr, 0));
    const std::string slot0_file = cache.active_slot_first_file_for_test(0);
    CHECK(!slot0_file.empty() && fs::exists(slot0_file));

    decode_range(m.ctx, 0, toks, 36, 44);
    l1.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 44), false);
    auto invalid_ck = std::make_shared<common_prompt_checkpoint>();
    invalid_ck->n_tokens = 100;
    invalid_ck->pos_min  = 0;
    invalid_ck->pos_max  = 99;
    invalid_ck->data_tgt = { 1, 2, 3 };
    l1.checkpoints.push_back(invalid_ck); // non-empty prompt.checkpoints, but invalid!
    CHECK(cache.save(l1, m.ctx, nullptr, 0));
    CHECK(cache.states.back().disk_recr_ckpts.size() == 1);
    CHECK(file_inode(cache.states.back().disk_recr_ckpts[0].file->path) == ck28_ino);

    // Reload to put lineage back in active_slots[0], then release_slot_lineage unlinks it cleanly
    llama_memory_seq_rm(llama_get_memory(m.ctx), 0, -1, -1);
    server_prompt l2;
    CHECK(cache.load(l2, server_tokens(toks, false), {}, m.ctx, nullptr, 0));
    const std::string active_p = cache.active_slot_first_file_for_test(0);
    CHECK(!active_p.empty() && fs::exists(active_p));
    cache.release_slot_lineage(0, /*defer=*/true);
    cache.drain_deferred_removals();
    CHECK(!fs::exists(active_p));
    CHECK(cache.disk_size() == 0);
    std::printf("  PASS\n");
}

// ---- Test 24: compact_kpool save() guards for limit_ram > 0 (with & without disk_dir) & non-incremental fallback ----

static void test_qwen4exp_compact_kpool_save_ram_and_fallback_guards(const fs::path & qwen4exp_path) {
    std::printf("[24/26] test_qwen4exp_compact_kpool_save_ram_and_fallback_guards...\n");
    MiniModel mq(qwen4exp_path, /*n_ctx=*/512, /*n_seq_max=*/2);
    CHECK(llama_state_seq_park_is_compact(mq.ctx));

    llama_tokens toks = make_token_seq(48, 24001);
    decode_range(mq.ctx, 0, toks, 0, 24);
    auto ck24 = make_checkpoint(mq.ctx, 0, 24);
    decode_range(mq.ctx, 0, toks, 24, 36);

    server_prompt p;
    p.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 36), false);
    p.checkpoints.push_back(ck24);

    // 24a. limit_ram > 0 WITH disk_dir: must bypass RAM alloc & save incrementally without SIGABRT.
    TempDir tmp("q4_cram");
    server_prompt_cache cache_ram_disk(/*limit_size_mib=*/64, 0, tmp.path.string(), 64);
    CHECK(!cache_ram_disk.ram_disabled && !cache_ram_disk.disk_disabled);
    CHECK(cache_ram_disk.save(p, mq.ctx, nullptr, 0));
    CHECK(cache_ram_disk.states.size() == 1);
    CHECK(cache_ram_disk.states.back().disk_is_incremental);
    CHECK(cache_ram_disk.ram_size() == 0);
    CHECK(cache_ram_disk.disk_size() > 0);

    // Verify incremental reload from limit_ram > 0 cache matches reference logits.
    llama_memory_seq_rm(llama_get_memory(mq.ctx), 0, -1, -1);
    server_prompt loaded;
    CHECK(cache_ram_disk.load(loaded, server_tokens(toks, false), {}, mq.ctx, nullptr, 0));
    CHECK(loaded.tokens.size() == 36);
    auto got = decode_range(mq.ctx, 0, toks, 36, 48);
    assert_logits_close(got, reference_logits(mq.ctx, toks));

    // 24b. limit_ram > 0 WITHOUT disk_dir: must return false cleanly without SIGABRT.
    llama_memory_seq_rm(llama_get_memory(mq.ctx), 0, -1, -1);
    decode_range(mq.ctx, 0, toks, 0, 36);
    server_prompt_cache cache_ram_only(/*limit_size_mib=*/64, 0, "", -1);
    CHECK(!cache_ram_only.ram_disabled && cache_ram_only.disk_disabled);
    CHECK(!cache_ram_only.save(p, mq.ctx, nullptr, 0));
    CHECK(cache_ram_only.states.empty());

    // 24c. Non-incremental fallback (e.g. mismatched token length so can_use_incremental_disk()==false)
    // with disk_dir (both limit_ram > 0 and limit_ram == 0) must return false without monolithic .seq SIGABRT!
    server_prompt p_non_incr;
    p_non_incr.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 30), false); // pos_max+1 == 36 != 30
    CHECK(!cache_ram_disk.save(p_non_incr, mq.ctx, nullptr, 0));
    TempDir tmp2("q4_fb");
    server_prompt_cache cache_disk_only(0, 0, tmp2.path.string(), 64);
    CHECK(!cache_disk_only.save(p_non_incr, mq.ctx, nullptr, 0));
    CHECK(cache_disk_only.states.empty());
    std::printf("  PASS\n");
}

// ---- Test 25: compact_kpool retained_disk_ckpt_pos_max() / should_skip_prefill_checkpoint() alignment ----

static void test_qwen4exp_retained_disk_ckpt_kpool_alignment(const fs::path & qwen4exp_path) {
    std::printf("[25/26] test_qwen4exp_retained_disk_ckpt_kpool_alignment...\n");
    MiniModel mq(qwen4exp_path, /*n_ctx=*/512, /*n_seq_max=*/2);
    CHECK(llama_state_seq_park_is_compact(mq.ctx));
    TempDir tmp("q4_align");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    llama_tokens toks = make_token_seq(320, 25001);
    // kpool == 4: ck24 (pos_max=23) is kpool-aligned; ck26 (pos_max=25) is unaligned (< pool_end=36).
    decode_range(mq.ctx, 0, toks, 0, 24);
    auto ck24 = make_checkpoint(mq.ctx, 0, 24);
    decode_range(mq.ctx, 0, toks, 24, 26);
    auto ck26 = make_checkpoint(mq.ctx, 0, 26);
    decode_range(mq.ctx, 0, toks, 26, 36);

    server_tokens st_40(llama_tokens(toks.begin(), toks.begin() + 40), false);
    server_tokens st_280(llama_tokens(toks.begin(), toks.begin() + 280), false);
    server_tokens st_282(llama_tokens(toks.begin(), toks.begin() + 282), false);

    // 25a. states with ONLY unaligned ck26 must skip it (return -1, do NOT skip prefill checkpoint).
    server_prompt p_unaligned;
    p_unaligned.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 36), false);
    p_unaligned.checkpoints.push_back(ck26);
    CHECK(cache.save(p_unaligned, mq.ctx, nullptr, 0));
    CHECK(cache.states.size() == 1);
    CHECK(cache.states.back().disk_idx_kpool == 4 && cache.states.back().disk_idx_pool_end == 36);
    CHECK(cache.retained_disk_ckpt_pos_max(0, st_40, {}, mq.ctx) == -1);
    CHECK(!cache.should_skip_prefill_checkpoint(0, st_40, {}, 40, 1, mq.ctx));

    // 25b. states with BOTH ck24 & ck26 must return pos_max=23 (ck24) and skip unaligned ck26 (pos_max=25).
    cache.states.clear();
    server_prompt p_both;
    p_both.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 36), false);
    p_both.checkpoints.push_back(ck24);
    p_both.checkpoints.push_back(ck26);
    CHECK(cache.save(p_both, mq.ctx, nullptr, 0));
    CHECK(cache.retained_disk_ckpt_pos_max(0, st_40, {}, mq.ctx) == 23);
    CHECK(cache.should_skip_prefill_checkpoint(0, st_280, {}, 280, 1, mq.ctx));   // 280 - 24 == 256 <= 256
    CHECK(!cache.should_skip_prefill_checkpoint(0, st_282, {}, 282, 1, mq.ctx));  // 282 - 24 == 258 > 256 (ck26 would falsely give 256!)

    // 25c. active_slots after Case 1 load into slot 0: can_trim(0, 26) == false -> must still skip ck26!
    llama_memory_seq_rm(llama_get_memory(mq.ctx), 0, -1, -1);
    server_prompt loaded;
    CHECK(cache.load(loaded, st_40, {}, mq.ctx, nullptr, 0));
    CHECK(cache.states.empty());
    CHECK(!llama_state_seq_park_can_trim(mq.ctx, 0, 26));
    CHECK(llama_state_seq_park_can_trim(mq.ctx, 0, 24));
    CHECK(cache.retained_disk_ckpt_pos_max(0, st_40, {}, mq.ctx) == 23);
    CHECK(cache.should_skip_prefill_checkpoint(0, st_280, {}, 280, 1, mq.ctx));
    CHECK(!cache.should_skip_prefill_checkpoint(0, st_282, {}, 282, 1, mq.ctx));
    std::printf("  PASS\n");
}

// ---- Test 26: compact_kpool LIFO reverse release preserves coalesced ascending [0..N-1] slots across 4 restores ----

static void test_qwen4exp_coalesced_ascending_slots_4_restores(const fs::path & qwen4exp_path) {
    std::printf("[26/26] test_qwen4exp_coalesced_ascending_slots_4_restores...\n");
    MiniModel mq(qwen4exp_path, /*n_ctx=*/512, /*n_seq_max=*/2);
    CHECK(llama_state_seq_park_is_compact(mq.ctx));
    TempDir tmp("q4_coal4");
    server_prompt_cache cache(0, 0, tmp.path.string(), 64);

    // 36 tokens with kpool == 4 -> exactly 9 pools (0..8), 0 tail rows.
    llama_tokens toks = make_token_seq(48, 26001);

    decode_range(mq.ctx, 0, toks, 0, 36);
    server_prompt p0;
    p0.tokens = server_tokens(llama_tokens(toks.begin(), toks.begin() + 36), false);
    CHECK(cache.save(p0, mq.ctx, nullptr, 0));

    // Measure baseline number of QSA pool layers & row size on the fresh initial layout.
    struct CoalesceProbe {
        size_t pool_calls = 0;
        size_t raw_calls  = 0;
        size_t expected_pool_bytes = 0;
        bool   all_offset_zero     = true;
        bool   all_full_size       = true;
    };
    auto probe_cb = [](void * ud, struct ggml_tensor * t, size_t off, size_t sz, size_t) -> bool {
        auto * pr = static_cast<CoalesceProbe *>(ud);
        if (t && std::strncmp(t->name, "idx_pool_k_l", 12) == 0) {
            pr->pool_calls++;
            const size_t row_sz = ggml_row_size(t->type, t->ne[0]);
            const size_t exp_sz = 9u * row_sz;
            if (pr->expected_pool_bytes == 0) {
                pr->expected_pool_bytes = exp_sz;
            }
            if (off != 0) {
                pr->all_offset_zero = false;
            }
            if (sz != exp_sz) {
                pr->all_full_size = false;
            }
        } else if (t && std::strncmp(t->name, "idx_raw_k_l", 11) == 0) {
            pr->raw_calls++;
        }
        return true;
    };

    size_t init_meta_sz = llama_state_seq_park_get(
            mq.ctx, 0, LLAMA_STATE_PARK_IDX, 0, nullptr, 0, nullptr, nullptr, nullptr);
    std::vector<uint8_t> meta_buf(init_meta_sz);
    CoalesceProbe init_probe;
    CHECK(llama_state_seq_park_get(
            mq.ctx, 0, LLAMA_STATE_PARK_IDX, 0, meta_buf.data(), meta_buf.size(),
            probe_cb, &init_probe, nullptr) == init_meta_sz);
    CHECK(init_probe.pool_calls > 0 && init_probe.raw_calls == 0);
    CHECK(init_probe.all_offset_zero && init_probe.all_full_size);
    const size_t n_qsa_layers = init_probe.pool_calls;

    // Perform 4 consecutive restores (1st, 2nd, 3rd, 4th) interleaved with growing to 48 tokens (12 pools)
    // and clearing seq 0: EVERY restore (especially even #2 and #4) must keep ascending [0..8] coalesced!
    std::vector<std::vector<float>> got_restores;
    got_restores.reserve(4);
    for (int r = 1; r <= 4; ++r) {
        llama_memory_seq_rm(llama_get_memory(mq.ctx), 0, -1, -1);
        server_prompt loaded;
        CHECK(cache.load(loaded, server_tokens(toks, false), {}, mq.ctx, nullptr, 0));
        CHECK(loaded.tokens.size() == 36);

        const size_t msz = llama_state_seq_park_get(
                mq.ctx, 0, LLAMA_STATE_PARK_IDX, 0, nullptr, 0, nullptr, nullptr, nullptr);
        meta_buf.resize(msz);
        CoalesceProbe pr;
        CHECK(llama_state_seq_park_get(
                mq.ctx, 0, LLAMA_STATE_PARK_IDX, 0, meta_buf.data(), meta_buf.size(),
                probe_cb, &pr, nullptr) == msz);
        CHECK(pr.pool_calls == n_qsa_layers);
        CHECK(pr.raw_calls == 0);
        CHECK(pr.all_offset_zero);
        CHECK(pr.all_full_size);

        if (r < 4) {
            CHECK(cache.save(loaded, mq.ctx, nullptr, 0));
        }

        // Grow to 48 tokens (12 pools) and capture logits to verify exact parity across all 4 restores.
        got_restores.push_back(decode_range(mq.ctx, 0, toks, 36, 48));
    }
    const auto ref_48 = reference_logits(mq.ctx, toks);
    for (const auto & got : got_restores) {
        assert_logits_close(got, ref_48);
    }
    std::printf("  PASS\n");
}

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
    test_safe_fallbacks(fdir / "tiny-gemma2.gguf", fdir / "tiny-llama.gguf", fdir / "tiny-llama-dft-1l.gguf", fdir / "tiny-mamba.gguf", fdir / "tiny-kimi-k31.gguf");
    test_disk_budget_and_sweep(fdir / "tiny-qwen35.gguf");
    test_full_drive_keeps_entries(fdir / "tiny-qwen35.gguf");
    test_case2_rewind_trims_and_reuses_seg0(fdir / "tiny-qwen35.gguf");
    test_exact_position_recr_tail_dedup(fdir / "tiny-qwen35.gguf");
    test_queued_prefetch_pipeline_and_hash_in_producer(fdir / "tiny-qwen35.gguf");
    test_park_batched_dma_and_cached_host_ptr(fdir / "tiny-qwen35.gguf");
    test_disk_stream_writer_no_hash_and_single_chk_hash(fdir / "tiny-qwen35.gguf");
    test_p1_incremental_ckpt_stride_and_skip_prefill(fdir / "tiny-qwen35.gguf");
    test_p5_save_atomicity_lru_and_unlink_drain(fdir / "tiny-qwen35.gguf");
    test_p5_corrupt_shared_ref_and_candidate_fallback(fdir / "tiny-llama.gguf");
    test_p6_attn_compaction_and_wide_trim(fdir / "tiny-llama.gguf");
    test_queued_prefetch_edge_boundaries();
    test_p1_in_slot_rewind_from_disk(fdir / "tiny-qwen35.gguf");
    test_qwen4exp_compact_kpool_and_atomic_rollback(fdir / "tiny-qwen4exp.gguf");
    test_ctx_dft_ckpt_v2_and_spec(fdir / "tiny-qwen35.gguf", fdir / "tiny-llama.gguf", fdir / "tiny-llama-dft-1l.gguf");
    test_alora_reject_release_leaks_retained_fallback_and_eviction(fdir / "tiny-qwen35.gguf");
    test_qwen4exp_compact_kpool_save_ram_and_fallback_guards(fdir / "tiny-qwen4exp.gguf");
    test_qwen4exp_retained_disk_ckpt_kpool_alignment(fdir / "tiny-qwen4exp.gguf");
    test_qwen4exp_coalesced_ascending_slots_4_restores(fdir / "tiny-qwen4exp.gguf");

    llama_backend_free();
    std::printf("disk_cache_v2_incremental_test: ALL 26 TESTS PASSED\n");
    return 0;
}
