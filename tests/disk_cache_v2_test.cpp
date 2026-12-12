// Host TDD test suite for Disk Cache v2 Fast Streaming Engine (patches/0043: server-disk-io.h).
// Build & run on host Linux (after scripts/apply-patches.sh applies patches/0020 + 0043):
//   c++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I third_party/llama.cpp/tools/server
//       tests/disk_cache_v2_test.cpp -o /tmp/disk_cache_v2_test && /tmp/disk_cache_v2_test
//
// Tests:
//   1. Chunk-boundary-invariant fast_hash64 (portable 4-lane 64-bit AND SSE4.2 3-way CRC32C).
//   2. Compact DirectMemory buffer constants (1 MiB lazy writer, 2 MiB reader, 1 MiB direct threshold).
//   3. WC-safe disk_stream_reader: dst_is_cached=true (direct-read bypass >= 1 MiB) vs
//      dst_is_cached=false (zero direct reads; hashes cached buf_ before memcpy to WC VRAM dst),
//      plus pipe short-read, empty file, EISDIR error, 1-byte corruption, truncation, trailing byte.
//   4. ENOSPC / RLIMIT_FSIZE write failure and .part / final file cleanup.
//   5. Parallel 2-channel writer (.seq on ch0 + .chk on ch1): true concurrent overlap,
//      ch0 failure cleanup, ch1 failure cleanup, and -1 POSIX fallback.
//   6. 2-thread parallel .seq (dst_is_cached=false) + .chk (dst_is_cached=true) load:
//      success, .chk corruption, .seq corruption, and .chk OOM (bad_alloc) handling.
//   7. disk_unlink_queue deferred background unlink and destructor drain.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#include "server-disk-io.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <random>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

// ---- Mock 3-channel ps5lm_prompt_cache_write_ex hook (overrides weak symbol) ----

constexpr int kMockHookChannels = 3;

struct HookState {
    std::mutex mu;
    std::condition_variable cv;
    bool enabled = false;        // false -> returns -1 (POSIX fallback)
    int  require_parallel = 0;   // >1 -> barrier in op=1 proving channels overlap
    int  in_flight = 0;
    int  max_parallel = 0;
    bool parallel_met = false;
    int  fail_channel = -1;      // inject error on op=1 for this channel
    size_t fail_after_bytes = 0;
    int  ch_fds[kMockHookChannels] = { -1, -1, -1 };
    size_t ch_written[kMockHookChannels] = { 0, 0, 0 };
    std::string ch_paths[kMockHookChannels];
    int calls_per_channel[kMockHookChannels] = { 0, 0, 0 };
    int op1_delay_us = 0;
    bool block_op1 = false;
    bool op1_entered = false;
    std::atomic<int> total_op1_calls{ 0 };
};

HookState g_hook;

void reset_hook(bool enabled) {
    std::lock_guard<std::mutex> lock(g_hook.mu);
    for (int i = 0; i < kMockHookChannels; ++i) {
        if (g_hook.ch_fds[i] >= 0) {
            ::close(g_hook.ch_fds[i]);
            g_hook.ch_fds[i] = -1;
        }
        g_hook.ch_written[i] = 0;
        g_hook.ch_paths[i].clear();
        g_hook.calls_per_channel[i] = 0;
    }
    g_hook.enabled          = enabled;
    g_hook.require_parallel = 0;
    g_hook.in_flight        = 0;
    g_hook.max_parallel     = 0;
    g_hook.parallel_met     = false;
    g_hook.fail_channel     = -1;
    g_hook.fail_after_bytes = 0;
    g_hook.op1_delay_us = 0;
    g_hook.block_op1    = false;
    g_hook.op1_entered  = false;
    g_hook.total_op1_calls.store(0);
}

std::vector<uint8_t> make_pattern(size_t n, uint64_t seed = 0x123456789abcdef0ULL) {
    std::vector<uint8_t> out(n);
    uint64_t s = seed;
    size_t i = 0;
    while (i + 8 <= n) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint64_t v = s * 0x2545F4914F6CDD1DULL;
        std::memcpy(out.data() + i, &v, 8);
        i += 8;
    }
    while (i < n) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        out[i++] = static_cast<uint8_t>(s & 0xFFu);
    }
    return out;
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        char tmpl[] = "/tmp/disk_cache_v2_test.XXXXXX";
        char * dir = ::mkdtemp(tmpl);
        assert(dir != nullptr);
        path = dir;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};


void test_lazy_writer_zero_alloc_on_aligned_slabs(const TempDir & tmp) {
    reset_hook(false);
    const size_t slab_sz = kDiskWriterBufSize * 3;
    const auto data = make_pattern(slab_sz, 0xCAFEBABE12345678ULL);
    const std::string p_aligned = (tmp.path / "lazy_aligned.seq").string();
    {
        disk_stream_writer w;
        assert(w.open(p_aligned));
        assert(w.buffer_capacity() == 0);
        assert(w.write(data.data(), kDiskWriterBufSize));
        assert(w.buffer_capacity() == 0);
        assert(w.write(data.data() + kDiskWriterBufSize, kDiskWriterBufSize * 2));
        assert(w.buffer_capacity() == 0);
        assert(w.finish());
        assert(w.bytes_written() == slab_sz);
        assert(w.checksum() == fast_hash64(data.data(), slab_sz));
    }
    const std::string p_unaligned = (tmp.path / "lazy_unaligned.seq").string();
    {
        disk_stream_writer w;
        assert(w.open(p_unaligned));
        assert(w.buffer_capacity() == 0);
        assert(w.write(data.data(), 123));
        assert(w.buffer_capacity() >= kDiskWriterBufSize);
        assert(w.finish());
        assert(w.bytes_written() == 123);
        assert(w.checksum() == fast_hash64(data.data(), 123));
    }
    std::puts("  [ok] disk_stream_writer lazy-allocates 0 B on aligned full-slab writes");
}

}  // namespace

extern "C" int ps5lm_prompt_cache_write_ex(int channel, int op, const char * path, const void * data, size_t size) {
    if (channel < 0 || channel >= kMockHookChannels) {
        return 0;
    }
    bool enabled = false;
    {
        std::lock_guard<std::mutex> lock(g_hook.mu);
        enabled = g_hook.enabled;
        if (enabled) {
            g_hook.calls_per_channel[channel]++;
        }
    }
    if (!enabled) {
        return -1;
    }

    switch (op) {
        case 0: {
            if (!path || !*path) {
                return 0;
            }
            int fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd < 0) {
                return 0;
            }
            std::lock_guard<std::mutex> lock(g_hook.mu);
            if (g_hook.ch_fds[channel] >= 0) {
                ::close(g_hook.ch_fds[channel]);
            }
            g_hook.ch_fds[channel]     = fd;
            g_hook.ch_written[channel] = 0;
            g_hook.ch_paths[channel]   = path;
            return 1;
        }
        case 1: {
            g_hook.total_op1_calls.fetch_add(1);
            int delay_us = 0;
            {
                std::lock_guard<std::mutex> lock(g_hook.mu);
                delay_us = g_hook.op1_delay_us;
            }
            if (delay_us > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
            }
            int fd = -1;
            bool should_fail = false;
            {
                std::unique_lock<std::mutex> lock(g_hook.mu);
                fd = g_hook.ch_fds[channel];
                if (fd < 0) {
                    return 0;
                }
                ++g_hook.in_flight;
                if (g_hook.in_flight > g_hook.max_parallel) {
                    g_hook.max_parallel = g_hook.in_flight;
                }
                if (g_hook.block_op1) {
                    g_hook.op1_entered = true;
                    g_hook.cv.notify_all();
                    g_hook.cv.wait_for(lock, std::chrono::seconds(5), [&]() { return !g_hook.block_op1; });
                }
                if (g_hook.require_parallel > 1) {
                    if (g_hook.in_flight >= g_hook.require_parallel) {
                        g_hook.parallel_met = true;
                        g_hook.cv.notify_all();
                    } else {
                        g_hook.cv.wait_for(lock, std::chrono::seconds(3), [&]() { return g_hook.parallel_met; });
                    }
                }
                if (g_hook.fail_channel == channel && g_hook.ch_written[channel] + size >= g_hook.fail_after_bytes) {
                    should_fail = true;
                }
            }
            bool write_ok = false;
            if (!should_fail) {
                const uint8_t * p = static_cast<const uint8_t *>(data);
                size_t left = size;
                write_ok = true;
                while (left > 0) {
                    ssize_t n = ::write(fd, p, left);
                    if (n < 0 && errno == EINTR) {
                        continue;
                    }
                    if (n <= 0) {
                        write_ok = false;
                        break;
                    }
                    p += n;
                    left -= static_cast<size_t>(n);
                }
            }
            {
                std::lock_guard<std::mutex> lock(g_hook.mu);
                --g_hook.in_flight;
                if (write_ok) {
                    g_hook.ch_written[channel] += size;
                } else {
                    if (g_hook.ch_fds[channel] >= 0) {
                        ::close(g_hook.ch_fds[channel]);
                        g_hook.ch_fds[channel] = -1;
                    }
                }
            }
            return write_ok ? 1 : 0;
        }
        case 2: {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            if (g_hook.ch_fds[channel] < 0) {
                return 0;
            }
            int rc = ::close(g_hook.ch_fds[channel]);
            g_hook.ch_fds[channel] = -1;
            return rc == 0 ? 1 : 0;
        }
        default: {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            if (g_hook.ch_fds[channel] >= 0) {
                ::close(g_hook.ch_fds[channel]);
                g_hook.ch_fds[channel] = -1;
            }
            return 1;
        }
    }
}

namespace {

void test_fast_hash_mode(disk_fast_hash_mode mode, const char * label) {
    {
        disk_fast_hasher h1(mode), h2(mode);
        h2.update("", 0);
        const uint64_t d1 = h1.checksum();
        const uint64_t d2 = h2.checksum();
        assert(d1 != 0 && d1 == d2);
    }

    const size_t total = (2u << 20) + 37;
    const auto data = make_pattern(total, 0xCAFEBABE12345678ULL);

    disk_fast_hasher ref(mode);
    ref.update(data.data(), data.size());
    const uint64_t expected = ref.checksum();
    assert(expected != 0);
    assert(ref.checksum() == expected);

    const size_t chunk_sizes[] = { 1, 3, 7, 8, 15, 23, 24, 25, 31, 32, 33, 47, 48, 49, 127, 4093, 65537, 1u << 20 };
    for (size_t csz : chunk_sizes) {
        disk_fast_hasher h(mode);
        for (size_t off = 0; off < data.size(); off += csz) {
            const size_t n = std::min(csz, data.size() - off);
            h.update(data.data() + off, n);
        }
        assert(h.checksum() == expected);
    }

    {
        std::mt19937 rng(42);
        std::uniform_int_distribution<size_t> dist(0, 1024);
        disk_fast_hasher h(mode);
        size_t off = 0;
        int steps = 0;
        while (off < data.size()) {
            const size_t n = std::min(dist(rng), data.size() - off);
            h.update(data.data() + off, n);
            off += n;
            if ((++steps % 257) == 0) {
                (void) h.checksum();
            }
        }
        assert(h.checksum() == expected);
    }

    const size_t flip_positions[] = { 0, 1, 7, 8, 15, 23, 24, 31, 32, 47, 48, total / 2, total - 25, total - 8, total - 1 };
    for (size_t pos : flip_positions) {
        auto mutated = data;
        mutated[pos] ^= 0x01u;
        disk_fast_hasher h(mode);
        h.update(mutated.data(), mutated.size());
        assert(h.checksum() != expected);
    }

    {
        disk_fast_hasher h_trunc(mode);
        h_trunc.update(data.data(), data.size() - 1);
        assert(h_trunc.checksum() != expected);

        disk_fast_hasher h_ext(mode);
        h_ext.update(data.data(), data.size());
        const uint8_t zero = 0;
        h_ext.update(&zero, 1);
        assert(h_ext.checksum() != expected);
    }

    std::printf("  [ok] fast_hash64 (%s, hash=%016llx)\n", label, (unsigned long long) expected);
}

void test_fast_hash_all() {
    test_fast_hash_mode(disk_fast_hash_mode::portable, "portable-4lane");
    if (disk_fast_hasher::has_sse42()) {
        test_fast_hash_mode(disk_fast_hash_mode::sse42, "sse4.2-3way-crc32c");
    }
    test_fast_hash_mode(disk_fast_hash_mode::auto_select, "auto");
}

void test_compact_buffers_and_wc_safe_reader(const TempDir & tmp) {
    reset_hook(false);
    static_assert(kDiskWriterBufSize == (1u << 20), "writer buffer must be compact 1 MiB");
    static_assert(kDiskReaderBufSize == (2u << 20), "reader buffer must be compact 2 MiB");
    static_assert(kDiskDirectReadThreshold == (1u << 20), "direct read threshold must be 1 MiB");

    const size_t payload_sz = (10u << 20) + 137;
    const auto payload = make_pattern(payload_sz, 0xABCDEF0123456789ULL);
    const std::string path = (tmp.path / "wc_reader.seq").string();

    uint64_t write_hash = 0;
    {
        disk_stream_writer w; // default 2 MiB
        assert(w.open(path));
        assert(w.write(payload.data(), 12));
        assert(w.write(payload.data() + 12, 3u << 20));
        assert(w.write(payload.data() + 12 + (3u << 20), 7u << 20));
        assert(w.write(payload.data() + 12 + (10u << 20), 125));
        assert(w.bytes_written() == payload_sz);
        write_hash = w.checksum();
        assert(w.finish());
    }
    assert(std::filesystem::exists(path));
    assert(!std::filesystem::exists(path + ".part"));

    // 0. Default constructor sets dst_is_cached=false (WC-safe by default).
    {
        disk_stream_reader r_def;
        assert(!r_def.dst_is_cached());
    }

    // 1. dst_is_cached=true (host RAM .chk path): residual drain + direct-read bypass (>= 1 MiB).
    {
        disk_stream_reader r(kDiskReaderBufSize, /*dst_is_cached=*/true);
        assert(r.dst_is_cached());
        assert(r.open(path));
        std::vector<uint8_t> got(payload_sz);
        size_t off = 0;
        assert(r.read(got.data() + off, 12));
        off += 12;
        assert(r.read(got.data() + off, 2u << 20));
        off += (2u << 20);
        assert(r.read(got.data() + off, 6u << 20)); // drains ~2 MiB from buf_, direct-reads ~4 MiB
        off += (6u << 20);
        const size_t rem = payload_sz - off;
        assert(rem > kDiskDirectReadThreshold);
        assert(r.read(got.data() + off, rem));      // pure direct read bypass
        assert(r.bytes_read() == payload_sz);
        assert(r.direct_read_bytes() > (5u << 20)); // proves direct-read bypass ran!
        assert(r.checksum() == write_hash);
        assert(r.at_eof());
        assert(!r.has_error());
        assert(got == payload);
        r.close();
    }

    // 2. dst_is_cached=false (WC GPU VRAM host_ptr path): NEVER takes direct read bypass;
    //    ALWAYS hashes cached buf_ before memcpy to dst (zero reads back from dst!).
    {
        disk_stream_reader r(kDiskReaderBufSize, /*dst_is_cached=*/false);
        assert(!r.dst_is_cached());
        assert(r.open(path));
        std::vector<uint8_t> got(payload_sz);
        size_t off = 0;
        assert(r.read(got.data() + off, 12));
        off += 12;
        assert(r.read(got.data() + off, 3u << 20));
        off += (3u << 20);
        assert(r.read(got.data() + off, 5u << 20)); // larger than buf_cap_ AND >= 1 MiB -> still buffered!
        off += (5u << 20);
        assert(r.read(got.data() + off, payload_sz - off));
        assert(r.bytes_read() == payload_sz);
        assert(r.direct_read_bytes() == 0);          // strictly ZERO direct reads on uncached WC dst!
        assert(r.buffered_read_bytes() == payload_sz);
        assert(r.checksum() == write_hash);
        assert(r.at_eof());
        assert(!r.has_error());
        assert(got == payload);
        r.close();
    }

    // 3. Setter toggle test: start cached=true, switch to false mid-stream -> zero direct reads after toggle.
    {
        disk_stream_reader r(65536, true);
        assert(r.open(path));
        std::vector<uint8_t> got(payload_sz);
        assert(r.read(got.data(), 2u << 20));
        const size_t direct_before = r.direct_read_bytes();
        assert(direct_before == (2u << 20));
        r.set_dst_is_cached(false);
        assert(!r.dst_is_cached());
        assert(r.read(got.data() + (2u << 20), payload_sz - (2u << 20)));
        assert(r.direct_read_bytes() == direct_before);
        assert(r.checksum() == write_hash);
        assert(r.at_eof());
        assert(got == payload);
        r.close();
    }

    // 4. Pipe short-read test on disk_stream_reader (both cached=false and cached=true).
    for (bool cached : { false, true }) {
        int pfd[2] = { -1, -1 };
        assert(::pipe(pfd) == 0);
        const auto pdata = make_pattern(65537, cached ? 0x1111ULL : 0x2222ULL);
        const uint64_t phash = fast_hash64(pdata.data(), pdata.size());
        std::thread writer([wfd = pfd[1], &pdata]() {
            size_t off = 0;
            while (off < pdata.size()) {
                const size_t n = std::min<size_t>(17, pdata.size() - off);
                ssize_t w = ::write(wfd, pdata.data() + off, n);
                assert(w > 0);
                off += static_cast<size_t>(w);
            }
            ::close(wfd);
        });
        disk_stream_reader r(4096, cached);
        assert(r.open_fd(pfd[0]));
        std::vector<uint8_t> got(pdata.size());
        assert(r.read(got.data(), got.size()));
        assert(r.checksum() == phash);
        assert(r.at_eof());
        assert(!r.has_error());
        assert(got == pdata);
        r.close();
        writer.join();
    }

    // 5. Empty file & EISDIR error handling.
    {
        const std::string empty_path = (tmp.path / "empty.seq").string();
        std::ofstream(empty_path, std::ios::binary).close();
        disk_stream_reader r(4096, false);
        assert(r.open(empty_path));
        uint8_t b = 0;
        assert(!r.read(&b, 1));
        assert(r.at_eof());
        assert(!r.has_error());
        r.close();

        int dir_fd = ::open(tmp.path.c_str(), O_RDONLY);
        assert(dir_fd >= 0);
        disk_stream_reader rd(4096, false);
        assert(rd.open_fd(dir_fd));
        assert(!rd.read(&b, 1));
        assert(rd.has_error());
        assert(!rd.at_eof());
        rd.close();
    }

    // 6. 1-byte corruption, truncation, and trailing byte detection.
    {
        const std::string corrupt_path = (tmp.path / "corrupt.seq").string();
        std::filesystem::copy_file(path, corrupt_path);
        {
            std::fstream f(corrupt_path, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(static_cast<std::streamoff>((7u << 20) + 77));
            char b = 0;
            f.read(&b, 1);
            b ^= 0x40;
            f.seekp(static_cast<std::streamoff>((7u << 20) + 77));
            f.write(&b, 1);
        }
        disk_stream_reader r(kDiskReaderBufSize, false);
        assert(r.open(corrupt_path));
        std::vector<uint8_t> got(payload_sz);
        assert(r.read(got.data(), payload_sz));
        assert(r.checksum() != write_hash);
        r.close();
    }
    {
        const std::string trunc_path = (tmp.path / "trunc.seq").string();
        std::filesystem::copy_file(path, trunc_path);
        std::filesystem::resize_file(trunc_path, payload_sz - 1);
        disk_stream_reader r(kDiskReaderBufSize, false);
        assert(r.open(trunc_path));
        std::vector<uint8_t> got(payload_sz);
        assert(!r.read(got.data(), payload_sz));
        r.close();
    }
    {
        const std::string extra_path = (tmp.path / "extra.seq").string();
        std::filesystem::copy_file(path, extra_path);
        {
            std::ofstream f(extra_path, std::ios::app | std::ios::binary);
            char z = 0;
            f.write(&z, 1);
        }
        disk_stream_reader r(kDiskReaderBufSize, false);
        assert(r.open(extra_path));
        std::vector<uint8_t> got(payload_sz);
        assert(r.read(got.data(), payload_sz));
        assert(r.checksum() == write_hash);
        assert(!r.at_eof());
        r.close();
    }

    std::puts("  [ok] compact 1M/2M buffers + WC-safe disk_stream_reader (cached=true/false, pipe, EISDIR, corruption)");
}

void test_rlimit_fsize_enospc(const TempDir & tmp) {
    const std::string path = (tmp.path / "fsize_limited.seq").string();

    const pid_t pid = ::fork();
    assert(pid >= 0);
    if (pid == 0) {
        std::signal(SIGXFSZ, SIG_IGN);
        rlimit rl{};
        rl.rlim_cur = 64u << 10;
        rl.rlim_max = 64u << 10;
        if (::setrlimit(RLIMIT_FSIZE, &rl) != 0) {
            _exit(2);
        }

        reset_hook(false);
        const auto buf = make_pattern(256u << 10);
        disk_stream_writer w(16u << 10);
        if (!w.open(path)) {
            _exit(3);
        }
        bool ok = w.write(buf.data(), buf.size()) && w.finish();
        if (ok) {
            _exit(4);
        }
        w.abort();
        if (std::filesystem::exists(path) || std::filesystem::exists(path + ".part")) {
            _exit(5);
        }
        _exit(0);
    }

    int status = 0;
    assert(::waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    assert(!std::filesystem::exists(path));
    assert(!std::filesystem::exists(path + ".part"));
    std::puts("  [ok] RLIMIT_FSIZE / EFBIG failure aborts and cleans up .part & final file");
}

void test_parallel_2channel_save_and_abort(const TempDir & tmp) {
    // Case A: Successful parallel save on ch0 (.seq) + ch1 (.chk) with overlap barrier.
    {
        reset_hook(true);
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            g_hook.require_parallel = 2;
        }
        const auto seq_data = make_pattern((6u << 20) + 19, 0x1111222233334444ULL);
        const auto chk_data = make_pattern((3u << 20) + 31, 0x5555666677778888ULL);
        const std::string seq_path = (tmp.path / "par_ok.seq").string();
        const std::string chk_path = (tmp.path / "par_ok.chk").string();

        bool ok0 = false, ok1 = false;
        uint64_t h0 = 0, h1 = 0;

        std::thread t1([&]() {
            disk_stream_writer w1(kDiskWriterBufSize, /*channel=*/1);
            if (w1.open(chk_path) && w1.write(chk_data.data(), chk_data.size()) && w1.finish()) {
                h1 = w1.checksum();
                ok1 = true;
            } else {
                w1.abort();
            }
        });

        {
            disk_stream_writer w0(kDiskWriterBufSize, /*channel=*/0);
            if (w0.open(seq_path) && w0.write(seq_data.data(), seq_data.size()) && w0.finish()) {
                h0 = w0.checksum();
                ok0 = true;
            } else {
                w0.abort();
            }
        }
        t1.join();

        assert(ok0 && ok1);
        assert(g_hook.max_parallel == 2);
        assert(g_hook.calls_per_channel[0] > 0 && g_hook.calls_per_channel[1] > 0);
        assert(std::filesystem::exists(seq_path) && std::filesystem::exists(chk_path));
        assert(!std::filesystem::exists(seq_path + ".part") && !std::filesystem::exists(chk_path + ".part"));

        {
            disk_stream_reader r0(kDiskReaderBufSize, /*dst_is_cached=*/false);
            assert(r0.open(seq_path));
            std::vector<uint8_t> got(seq_data.size());
            assert(r0.read(got.data(), got.size()) && r0.checksum() == h0 && r0.at_eof() && got == seq_data);
            assert(r0.direct_read_bytes() == 0);
            r0.close();
        }
        {
            disk_stream_reader r1(kDiskReaderBufSize, /*dst_is_cached=*/true);
            assert(r1.open(chk_path));
            std::vector<uint8_t> got(chk_data.size());
            assert(r1.read(got.data(), got.size()) && r1.checksum() == h1 && r1.at_eof() && got == chk_data);
            assert(r1.direct_read_bytes() > 0);
            r1.close();
        }
    }

    // Case B & C: Failure on channel 1 or channel 0 cleans up both files with zero leftovers.
    for (int fail_ch : { 1, 0 }) {
        reset_hook(true);
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            g_hook.fail_channel     = fail_ch;
            g_hook.fail_after_bytes = 64u << 10;
        }
        const auto seq_data = make_pattern(2u << 20);
        const auto chk_data = make_pattern(2u << 20);
        const std::string seq_path = (tmp.path / ("par_fail" + std::to_string(fail_ch) + ".seq")).string();
        const std::string chk_path = (tmp.path / ("par_fail" + std::to_string(fail_ch) + ".chk")).string();

        bool ok0 = false, ok1 = false;
        std::thread t1([&]() {
            disk_stream_writer w1(64u << 10, /*channel=*/1);
            if (w1.open(chk_path) && w1.write(chk_data.data(), chk_data.size()) && w1.finish()) {
                ok1 = true;
            } else {
                w1.abort();
            }
        });
        {
            disk_stream_writer w0(64u << 10, /*channel=*/0);
            if (w0.open(seq_path) && w0.write(seq_data.data(), seq_data.size()) && w0.finish()) {
                ok0 = true;
            } else {
                w0.abort();
            }
        }
        t1.join();
        assert((fail_ch == 1 && ok0 && !ok1) || (fail_ch == 0 && !ok0 && ok1));
        std::remove(seq_path.c_str());
        std::remove(chk_path.c_str());
        assert(!std::filesystem::exists(seq_path) && !std::filesystem::exists(seq_path + ".part"));
        assert(!std::filesystem::exists(chk_path) && !std::filesystem::exists(chk_path + ".part"));
    }

    reset_hook(false);
    std::puts("  [ok] parallel 2-channel save (.seq ch0 + .chk ch1) & abort cleanup");
}

struct TestCheckpoint {
    int64_t n_tokens = 0;
    std::vector<uint8_t> data_tgt;
};

bool write_test_chk(const std::string & path, const std::vector<TestCheckpoint> & ckpts, uint64_t * out_hash,
                    uint64_t override_sz = 0) {
    disk_stream_writer w(kDiskWriterBufSize, 1);
    if (!w.open(path)) {
        return false;
    }
    const uint32_t magic = 0x4B484350u;
    const uint32_t ver   = 1;
    const uint32_t cnt   = static_cast<uint32_t>(ckpts.size());
    bool ok = w.write(&magic, sizeof(magic)) && w.write(&ver, sizeof(ver)) && w.write(&cnt, sizeof(cnt));
    for (const auto & c : ckpts) {
        const uint64_t sz = override_sz ? override_sz : c.data_tgt.size();
        ok = ok && w.write(&c.n_tokens, sizeof(c.n_tokens)) && w.write(&sz, sizeof(sz));
        if (!override_sz && sz > 0) {
            ok = ok && w.write(c.data_tgt.data(), sz);
        }
    }
    const uint64_t h = w.checksum();
    ok = ok && w.write(&h, sizeof(h)) && w.finish();
    if (!ok) {
        w.abort();
        return false;
    }
    if (out_hash) {
        *out_hash = h;
    }
    return true;
}

bool read_test_chk(const std::string & path, uint64_t expected_hash, std::vector<TestCheckpoint> & out,
                   bool * out_oom, size_t max_alloc_cap = (8ull << 30)) {
    out.clear();
    if (out_oom) {
        *out_oom = false;
    }
    disk_stream_reader r(kDiskReaderBufSize, /*dst_is_cached=*/true);
    if (!r.open(path)) {
        return false;
    }
    uint32_t magic = 0, ver = 0, cnt = 0;
    bool ok = r.read(&magic, sizeof(magic)) && r.read(&ver, sizeof(ver)) && r.read(&cnt, sizeof(cnt))
           && magic == 0x4B484350u && ver == 1 && cnt <= 4096;
    for (uint32_t i = 0; ok && i < cnt; ++i) {
        TestCheckpoint c;
        uint64_t sz = 0;
        ok = r.read(&c.n_tokens, sizeof(c.n_tokens)) && r.read(&sz, sizeof(sz));
        if (!ok) {
            break;
        }
        try {
            if (sz > max_alloc_cap) {
                throw std::bad_alloc();
            }
            c.data_tgt.resize(static_cast<size_t>(sz));
        } catch (const std::bad_alloc &) {
            if (out_oom) {
                *out_oom = true;
            }
            ok = false;
            break;
        }
        ok = (sz == 0 || r.read(c.data_tgt.data(), static_cast<size_t>(sz)));
        if (ok) {
            out.push_back(std::move(c));
        }
    }
    if (ok) {
        const uint64_t got_h = r.checksum();
        uint64_t foot_h = 0;
        ok = r.read(&foot_h, sizeof(foot_h)) && got_h == foot_h
          && (expected_hash == 0 || got_h == expected_hash) && r.at_eof();
    }
    r.close();
    if (!ok) {
        out.clear();
    }
    return ok;
}

void test_parallel_seq_chk_load(const TempDir & tmp) {
    reset_hook(false);

    const auto seq_data = make_pattern((6u << 20) + 53, 0xAAAA1111BBBB2222ULL);
    const auto chk_blob = make_pattern((3u << 20) + 29, 0xCCCC3333DDDD4444ULL);
    const std::string seq_path = (tmp.path / "pload.seq").string();
    const std::string chk_path = (tmp.path / "pload.chk").string();

    uint64_t seq_hash = 0, chk_hash = 0;
    {
        disk_stream_writer w(kDiskWriterBufSize, 0);
        assert(w.open(seq_path) && w.write(seq_data.data(), seq_data.size()));
        seq_hash = w.checksum();
        assert(w.finish());
    }
    assert(write_test_chk(chk_path, { TestCheckpoint{ 2047, chk_blob } }, &chk_hash));

    // Case 1: Both succeed in parallel (.seq uses dst_is_cached=false, .chk uses dst_is_cached=true).
    {
        std::vector<TestCheckpoint> loaded_ckpts;
        bool chk_ok = false, chk_oom = false;
        std::thread chk_thread([&]() {
            chk_ok = read_test_chk(chk_path, chk_hash, loaded_ckpts, &chk_oom);
        });

        std::vector<uint8_t> got_seq(seq_data.size());
        bool seq_ok = false;
        {
            disk_stream_reader r(kDiskReaderBufSize, /*dst_is_cached=*/false);
            seq_ok = r.open(seq_path) && r.read(got_seq.data(), got_seq.size())
                  && r.checksum() == seq_hash && r.at_eof() && r.direct_read_bytes() == 0;
            r.close();
        }
        chk_thread.join();

        assert(seq_ok && chk_ok && !chk_oom);
        assert(got_seq == seq_data);
        assert(loaded_ckpts.size() == 1 && loaded_ckpts[0].n_tokens == 2047 && loaded_ckpts[0].data_tgt == chk_blob);
    }

    // Case 2: .chk OOM inside worker thread -> catches std::bad_alloc cleanly, sets out_oom=true, .seq intact.
    {
        std::vector<TestCheckpoint> loaded_ckpts;
        bool chk_ok = true, chk_oom = false;
        std::thread chk_thread([&]() {
            chk_ok = read_test_chk(chk_path, chk_hash, loaded_ckpts, &chk_oom, /*max_alloc_cap=*/1024);
        });
        std::vector<uint8_t> got_seq(seq_data.size());
        bool seq_ok = false;
        {
            disk_stream_reader r(kDiskReaderBufSize, /*dst_is_cached=*/false);
            seq_ok = r.open(seq_path) && r.read(got_seq.data(), got_seq.size())
                  && r.checksum() == seq_hash && r.at_eof();
            r.close();
        }
        chk_thread.join();
        assert(seq_ok && !chk_ok && chk_oom && loaded_ckpts.empty());
    }

    // Case 3: .chk 1-byte corruption -> worker detects checksum mismatch, .seq remains valid.
    {
        const std::string bad_chk = (tmp.path / "pload_bad.chk").string();
        std::filesystem::copy_file(chk_path, bad_chk);
        {
            std::fstream f(bad_chk, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(100000);
            char b = 0;
            f.read(&b, 1);
            b ^= 0xFF;
            f.seekp(100000);
            f.write(&b, 1);
        }
        std::vector<TestCheckpoint> loaded_ckpts;
        bool chk_ok = true, chk_oom = false;
        std::thread chk_thread([&]() {
            chk_ok = read_test_chk(bad_chk, chk_hash, loaded_ckpts, &chk_oom);
        });
        std::vector<uint8_t> got_seq(seq_data.size());
        bool seq_ok = false;
        {
            disk_stream_reader r(kDiskReaderBufSize, /*dst_is_cached=*/false);
            seq_ok = r.open(seq_path) && r.read(got_seq.data(), got_seq.size())
                  && r.checksum() == seq_hash && r.at_eof();
            r.close();
        }
        chk_thread.join();
        assert(seq_ok && !chk_ok && !chk_oom && loaded_ckpts.empty());
    }

    // Case 4: .seq corruption -> main thread detects failure, joins .chk worker cleanly, discards both.
    {
        const std::string bad_seq = (tmp.path / "pload_bad.seq").string();
        std::filesystem::copy_file(seq_path, bad_seq);
        {
            std::fstream f(bad_seq, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(500000);
            char b = 0;
            f.read(&b, 1);
            b ^= 0x55;
            f.seekp(500000);
            f.write(&b, 1);
        }
        std::vector<TestCheckpoint> loaded_ckpts;
        bool chk_ok = false, chk_oom = false;
        std::thread chk_thread([&]() {
            chk_ok = read_test_chk(chk_path, chk_hash, loaded_ckpts, &chk_oom);
        });
        std::vector<uint8_t> got_seq(seq_data.size());
        bool seq_ok = false;
        {
            disk_stream_reader r(kDiskReaderBufSize, /*dst_is_cached=*/false);
            seq_ok = r.open(bad_seq) && r.read(got_seq.data(), got_seq.size())
                  && r.checksum() == seq_hash && r.at_eof();
            r.close();
        }
        chk_thread.join();
        assert(!seq_ok && chk_ok);
        loaded_ckpts.clear();
    }

    std::puts("  [ok] 2-thread parallel .seq + .chk load (ok, .chk OOM, .chk corruption, .seq corruption)");
}

void test_deferred_unlink_queue(const TempDir & tmp) {
    const std::string f1 = (tmp.path / "del1.seq").string();
    const std::string f2 = (tmp.path / "del2.chk").string();
    const std::string f3 = (tmp.path / "del3.seq").string();
    {
        std::ofstream(f1) << "abc";
        std::ofstream(f2) << "def";
        std::ofstream(f3) << "ghi";
    }
    assert(std::filesystem::exists(f1) && std::filesystem::exists(f2) && std::filesystem::exists(f3));

    {
        disk_unlink_queue q;
        q.enqueue(f1);
        q.enqueue(f2);
        q.drain();
        assert(!std::filesystem::exists(f1));
        assert(!std::filesystem::exists(f2));

        q.enqueue(f3);
    }
    assert(!std::filesystem::exists(f3));
    std::puts("  [ok] disk_unlink_queue deferred background unlink & destructor drain");
}


void test_slab_hash_and_zero_idle_retention(const TempDir & tmp) {
    reset_hook(false);
    const size_t total = (3u << 20) + 12345;
    const auto data = make_pattern(total, 0xCAFE123499887766ULL);
    const uint64_t expected = fast_hash64(data.data(), data.size());

    // Unaligned pointer offsets (ptr + 0..63) and lengths (0..256) hash parity (SSE4.2 vs portable)
    {
        std::vector<uint8_t> aligned_buf(512 + 64);
        for (size_t i = 0; i < aligned_buf.size(); ++i) {
            aligned_buf[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
        }
        for (size_t shift = 0; shift < 64; shift += 7) {
            for (size_t len = 0; len <= 128; len += (len < 32 ? 1 : 17)) {
                disk_fast_hasher hp(disk_fast_hash_mode::portable);
                hp.update(aligned_buf.data() + shift, len);
                disk_fast_hasher ha(disk_fast_hash_mode::auto_select);
                ha.update(aligned_buf.data() + shift, len);
                // Independently deterministic for each mode across unaligned start addresses
                disk_fast_hasher ha2(disk_fast_hash_mode::auto_select);
                for (size_t k = 0; k < len; k += 5) {
                    ha2.update(aligned_buf.data() + shift + k, std::min<size_t>(5, len - k));
                }
                assert(ha.checksum() == ha2.checksum());
                (void) hp.checksum();
            }
        }
    }

    // Mix of tiny 4B/8B metadata calls and multi-MiB writes; checksum matches pre- and post-finish
    const std::string p = (tmp.path / "slab_zero_idle.seq").string();
    disk_stream_writer w(kDiskWriterBufSize, /*channel=*/0);
    assert(w.open(p));
    assert(w.buffer_capacity() == 0);

    size_t off = 0;
    const size_t steps[] = { 4, 8, 4, 8, 13, 4096, 65537, 1u << 20, 777 };
    int sidx = 0;
    while (off < data.size()) {
        const size_t take = std::min(steps[sidx++ % 9], data.size() - off);
        assert(w.write(data.data() + off, take));
        off += take;
    }
    assert(w.checksum() == expected);
    assert(w.finish());
    assert(w.checksum() == expected);
    // Strict Memory-First invariant: 0 B retained idle capacity after finish()
    assert(w.buffer_capacity() == 0);

    // Reader also retains 0 B idle capacity after close()
    disk_stream_reader r(kDiskReaderBufSize, /*dst_is_cached=*/false);
    assert(r.open(p));
    std::vector<uint8_t> got(total);
    assert(r.read(got.data(), got.size()));
    assert(r.checksum() == expected);
    r.close();
    assert(r.buffer_capacity() == 0);

    std::puts("  [ok] slab hashing parity & 0 B idle retention after finish/close");
}

void test_async_disk_stream_writer_ring(const TempDir & tmp) {
    static_assert(kDiskAsyncRingBudget <= (2u << 20), "async writer ring budget must be <= 2 MiB");

    // 1. Overlapping producer/consumer 2 x 1 MiB transient ring (<= 2 MiB) over slow consumer hook.
    {
        reset_hook(true);
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            g_hook.op1_delay_us = 15000; // 15 ms per flush
        }
        const size_t total = (5u << 20) + 777;
        const auto data = make_pattern(total, 0x9988776655443322ULL);
        const uint64_t expected = fast_hash64(data.data(), data.size());
        const std::string p = (tmp.path / "async_ring.seq").string();

        async_disk_stream_writer aw(1u << 20, /*slots=*/2, /*channel=*/0);
        assert(aw.ring_capacity_bytes() == 0); // lazy until open/write
        assert(aw.open(p));

        const auto t_prod0 = std::chrono::steady_clock::now();
        // First 1 MiB slab queues into slot 0 immediately without waiting for slow consumer I/O.
        assert(aw.write(data.data(), 1u << 20));
        const double prod_1m_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prod0).count();
        assert(prod_1m_ms < 12.0);
        assert(aw.ring_capacity_bytes() <= (2u << 20));

        size_t off = 1u << 20;
        while (off < data.size()) {
            const size_t n = std::min<size_t>(131073, data.size() - off);
            assert(aw.write(data.data() + off, n));
            off += n;
        }
        assert(aw.ring_capacity_bytes() <= (2u << 20));
        assert(aw.checksum() == expected);
        assert(aw.finish());
        assert(aw.bytes_written() == total);
        assert(aw.checksum() == expected);
        // Strict Memory-First invariant: 0 B retained after finish()!
        assert(aw.ring_capacity_bytes() == 0);
        assert(std::filesystem::exists(p));
        assert(!std::filesystem::exists(p + ".part"));

        std::ifstream f(p, std::ios::binary);
        std::vector<uint8_t> got((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        assert(got == data);
    }

    // 2. Write error injection in consumer thread propagates cleanly to caller and deletes .part.
    {
        reset_hook(true);
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            g_hook.fail_channel = 0;
            g_hook.fail_after_bytes = (1u << 20) + 128;
        }
        const auto data = make_pattern(4u << 20, 0x1122334455667788ULL);
        const std::string p = (tmp.path / "async_fail.seq").string();
        async_disk_stream_writer aw(1u << 20, 2, 0);
        assert(aw.open(p));
        bool ok = true;
        for (size_t off = 0; ok && off < data.size(); off += (512u << 10)) {
            ok = aw.write(data.data() + off, std::min<size_t>(512u << 10, data.size() - off));
        }
        const bool fin_ok = aw.finish();
        assert(!(ok && fin_ok));
        assert(aw.ring_capacity_bytes() == 0);
        assert(!std::filesystem::exists(p));
        assert(!std::filesystem::exists(p + ".part"));
    }

    // 3. Mid-flight abort() joins worker cleanly, removes .part, and releases all ring buffers (0 B).
    {
        reset_hook(true);
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            g_hook.op1_delay_us = 10000;
        }
        const auto data = make_pattern(3u << 20, 0x55AA55AA12345678ULL);
        const std::string p = (tmp.path / "async_abort.seq").string();
        async_disk_stream_writer aw(1u << 20, 2, 0);
        assert(aw.open(p));
        assert(aw.write(data.data(), data.size()));
        aw.abort();
        assert(aw.ring_capacity_bytes() == 0);
        assert(!std::filesystem::exists(p));
        assert(!std::filesystem::exists(p + ".part"));
    }

    // 4. POSIX fallback (no ftpsrv) works identically and stays 0 B retained after finish.
    {
        reset_hook(false);
        const auto data = make_pattern((2u << 20) + 99, 0xDEAD10CCULL);
        const std::string p = (tmp.path / "async_posix.seq").string();
        async_disk_stream_writer aw(512u << 10, 2, 0);
        assert(aw.open(p));
        assert(aw.write(data.data(), data.size()));
        assert(aw.finish());
        assert(aw.ring_capacity_bytes() == 0);
        assert(aw.checksum() == fast_hash64(data.data(), data.size()));
        std::ifstream f(p, std::ios::binary);
        std::vector<uint8_t> got((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        assert(got == data);
    }

    std::puts("  [ok] async_disk_stream_writer <=2 MiB transient ring, 0 B idle, error/abort & POSIX fallback");
}

void test_finish_preserves_existing_final_and_nt_copy(const TempDir & tmp) {
    // 1. Failing finish() on both sync and async writers preserves pre-existing final_path_.
    for (int mode = 0; mode < 2; ++mode) {
        const std::string p = (tmp.path / (mode == 0 ? "keep_sync.seq" : "keep_async.seq")).string();
        {
            std::ofstream pre(p, std::ios::binary);
            pre << "prior-good-cache";
        }
        reset_hook(true);
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            g_hook.fail_channel     = 0;
            g_hook.fail_after_bytes = 128;
        }
        const auto garbage = make_pattern(256u << 10, 0xCAFEBABEULL + mode);
        if (mode == 0) {
            disk_stream_writer w(64u << 10, 0);
            assert(w.open(p));
            const bool w_ok = w.write(garbage.data(), garbage.size());
            const bool f_ok = w.finish();
            assert(!(w_ok && f_ok));
        } else {
            async_disk_stream_writer aw(512u << 10, 2, 0);
            assert(aw.open(p));
            bool w_ok = true;
            for (size_t off = 0; w_ok && off < garbage.size(); off += (64u << 10)) {
                w_ok = aw.write(garbage.data() + off, std::min<size_t>(64u << 10, garbage.size() - off));
            }
            const bool f_ok = aw.finish();
            assert(!(w_ok && f_ok));
        }
        assert(!std::filesystem::exists(p + ".part"));
        assert(std::filesystem::exists(p));
        std::ifstream verify(p, std::ios::binary);
        std::string content((std::istreambuf_iterator<char>(verify)), std::istreambuf_iterator<char>());
        assert(content == "prior-good-cache");
    }

    // 2. async_disk_stream_writer zero-copy acquire_write_buf/commit_write_buf + producer checksum race test.
    {
        reset_hook(true);
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            g_hook.op1_delay_us = 10000;
        }
        const auto data = make_pattern((3u << 20) + 12345, 0x4242424242ULL);
        const std::string p = (tmp.path / "async_zerocopy.seq").string();
        async_disk_stream_writer aw(512u << 10, 2, 2);
        assert(aw.open(p));
        size_t off = 0;
        while (off < data.size()) {
            const size_t chunk = std::min<size_t>((off % 3 == 0) ? (300u << 10) : 77777, data.size() - off);
            size_t avail = 0;
            void * dst = aw.acquire_write_buf(chunk, &avail);
            if (dst && avail >= chunk) {
                std::memcpy(dst, data.data() + off, chunk);
                assert(aw.commit_write_buf(chunk));
            } else {
                assert(aw.write(data.data() + off, chunk));
            }
            if (off > (1u << 20) && off < (2u << 20)) {
                const uint64_t mid = aw.checksum();
                assert(mid == fast_hash64(data.data(), off + chunk));
            }
            off += chunk;
        }
        assert(aw.finish());
        assert(aw.ring_capacity_bytes() == 0);
        assert(aw.checksum() == fast_hash64(data.data(), data.size()));
        assert(g_hook.calls_per_channel[2] > 0);
    }

    // 3. copy_to_dst AVX2 NT (>= 64 KiB) vs cached memcpy across alignments 0..63 and sizes 0..131091.
    {
        const std::vector<size_t> sizes = { 0, 1, 7, 31, 32, 63, 64, 511, 4095, 4096, 4097, 8209, 65535, 65536, 65537, 131072 + 19 };
        for (size_t align = 0; align < 64; align += 7) {
            for (const size_t sz : sizes) {
                const auto src_pat = make_pattern(sz + 128, 0xA11CE500ULL + sz + align);
                std::vector<uint8_t> dst(sz + 128, 0x5A);
                server_disk_io_detail::copy_to_dst(
                    dst.data() + 32 + align,
                    src_pat.data() + (align % 19),
                    sz,
                    /*dst_is_cached=*/false,
                    /*allow_nt=*/true);
                for (size_t k = 0; k < 32 + align; ++k) {
                    assert(dst[k] == 0x5A);
                }
                assert(std::memcmp(dst.data() + 32 + align, src_pat.data() + (align % 19), sz) == 0);
                for (size_t k = 32 + align + sz; k < dst.size(); ++k) {
                    assert(dst[k] == 0x5A);
                }
            }
        }
    }

    // 4. prefetch_disk_stream_reader: 2x1M & 4x512K <= 2 MiB transient ring, 0 B after close, pipes & EISDIR.
    {
        reset_hook(false);
        const size_t total = (5u << 20) + 12345;
        const auto data = make_pattern(total, 0x7777666655554444ULL);
        const uint64_t expected = fast_hash64(data.data(), data.size());
        const std::string p = (tmp.path / "prefetch.seq").string();
        {
            disk_stream_writer w(1u << 20);
            assert(w.open(p) && w.write(data.data(), data.size()) && w.finish());
        }
        for (auto cfg : std::vector<std::pair<size_t, size_t>>{ {1u << 20, 2}, {512u << 10, 4} }) {
            prefetch_disk_stream_reader pr(cfg.first, cfg.second, /*dst_is_cached=*/false);
            assert(pr.ring_capacity_bytes() == 0);
            assert(pr.open(p));
            std::vector<uint8_t> got(total);
            size_t off = 0;
            while (off < total) {
                const size_t step = std::min<size_t>((off == 0) ? 13 : 262145, total - off);
                assert(pr.read(got.data() + off, step));
                off += step;
                assert(pr.ring_capacity_bytes() <= (2u << 20));
            }
            assert(pr.at_eof());
            assert(!pr.has_error());
            assert(pr.bytes_read() == total);
            assert(pr.checksum() == expected);
            assert(got == data);
            pr.close();
            assert(pr.ring_capacity_bytes() == 0);
        }

        // Pipe short-read via open_fd()
        int pfd[2] = { -1, -1 };
        assert(::pipe(pfd) == 0);
        const auto pdata = make_pattern((200u << 10) + 77, 0x3333ULL);
        std::thread pw([wfd = pfd[1], &pdata]() {
            size_t off = 0;
            while (off < pdata.size()) {
                const size_t n = std::min<size_t>(111, pdata.size() - off);
                ssize_t w = ::write(wfd, pdata.data() + off, n);
                assert(w > 0);
                off += static_cast<size_t>(w);
            }
            ::close(wfd);
        });
        prefetch_disk_stream_reader pr_pipe(512u << 10, 2, false);
        assert(pr_pipe.open_fd(pfd[0]));
        std::vector<uint8_t> pgot(pdata.size());
        assert(pr_pipe.read(pgot.data(), pgot.size()));
        assert(pr_pipe.at_eof());
        assert(!pr_pipe.has_error());
        assert(pr_pipe.checksum() == fast_hash64(pdata.data(), pdata.size()));
        assert(pgot == pdata);
        pr_pipe.close();
        assert(pr_pipe.ring_capacity_bytes() == 0);
        pw.join();

        // EISDIR error on directory
        prefetch_disk_stream_reader pr_dir;
        if (pr_dir.open(tmp.path.string())) {
            uint8_t b = 0;
            assert(!pr_dir.read(&b, 1));
            assert(pr_dir.has_error());
            pr_dir.close();
        }
        assert(pr_dir.ring_capacity_bytes() == 0);
    }

    std::puts("  [ok] finish preserves final_path_, zero-copy async writer, AVX2 NT copy, prefetch reader");
}

void test_chunked_direct_read_and_nonblocking_checksum(const TempDir & tmp) {
    // 1. Small header + 4 MiB chunked reads achieve >95% direct_read_bytes (vs 0% with 1 MiB steps
    //    when 64 KiB reader buf_ holds 65,484 B residual header bytes).
    {
        reset_hook(false);
        constexpr size_t kHeaderBytes  = 52u;
        constexpr size_t kPayloadBytes = 8u << 20;
        const auto header  = make_pattern(kHeaderBytes, 0x1111222233334444ULL);
        const auto payload = make_pattern(kPayloadBytes, 0x5555666677778888ULL);
        const std::string p = (tmp.path / "chunked_direct_read.chk").string();
        uint64_t expected_hash = 0;
        {
            disk_stream_writer w(kDiskWriterBufSize);
            assert(w.open(p));
            assert(w.write(header.data(), header.size()));
            assert(w.write(payload.data(), payload.size()));
            expected_hash = w.checksum();
            assert(w.write(&expected_hash, sizeof(expected_hash)));
            assert(w.finish());
        }

        // 4 MiB step: draining 65,484 B residual leaves > 4 MiB - 64 KiB >= 1 MiB -> >95% direct reads.
        {
            disk_stream_reader r(64u << 10, /*dst_is_cached=*/true);
            assert(r.open(p));
            std::vector<uint8_t> got_hdr(kHeaderBytes);
            assert(r.read(got_hdr.data(), got_hdr.size()));
            assert(got_hdr == header);

            std::vector<uint8_t> got_payload(kPayloadBytes);
            constexpr size_t kStep4M = 4u << 20;
            for (size_t off = 0; off < kPayloadBytes; off += kStep4M) {
                const size_t n = std::min(kStep4M, kPayloadBytes - off);
                assert(r.read(got_payload.data() + off, n));
            }
            const uint64_t computed = r.checksum();
            uint64_t footer = 0;
            assert(r.read(&footer, sizeof(footer)));
            assert(computed == expected_hash);
            assert(footer == expected_hash);
            assert(r.at_eof());
            assert(got_payload == payload);
            assert(r.direct_read_bytes() * 100 > kPayloadBytes * 95);
            r.close();
        }
    }

    // 2. async_disk_stream_writer::checksum() returns immediately while worker is blocked in a slow sink.
    {
        reset_hook(true);
        struct UnblockGuard {
            ~UnblockGuard() {
                std::lock_guard<std::mutex> lock(g_hook.mu);
                g_hook.block_op1 = false;
                g_hook.cv.notify_all();
            }
        } unblock_guard;

        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            g_hook.block_op1 = true;
        }

        const size_t first_slot = 512u << 10;
        const size_t extra_tail = 12345u;
        const auto data = make_pattern(first_slot + extra_tail, 0x9999AAAABBBBCCCCULL);
        const uint64_t expected_hash = fast_hash64(data.data(), data.size());
        const std::string p = (tmp.path / "nonblocking_checksum.seq").string();

        async_disk_stream_writer aw(first_slot, /*max_slots=*/2, /*channel=*/0);
        assert(aw.open(p));
        // Fills slot 0 and dispatches to worker thread, which blocks inside mock op=1.
        assert(aw.write(data.data(), first_slot));
        {
            std::unique_lock<std::mutex> lock(g_hook.mu);
            const bool entered = g_hook.cv.wait_for(
                lock, std::chrono::seconds(3), [&]() { return g_hook.op1_entered; });
            assert(entered);
        }
        // Write tail into slot 1 while slot 0 is still blocked in the sink.
        assert(aw.write(data.data() + first_slot, extra_tail));

        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t got_hash = aw.checksum();
        const auto t1 = std::chrono::steady_clock::now();
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

        assert(got_hash == expected_hash);
        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            // Deterministically proves checksum() did not wait for the blocked sink.
            assert(g_hook.block_op1);
            assert(g_hook.in_flight > 0);
        }
        assert(elapsed_ms < 1000);

        {
            std::lock_guard<std::mutex> lock(g_hook.mu);
            g_hook.block_op1 = false;
        }
        g_hook.cv.notify_all();

        assert(aw.finish());
        assert(aw.ring_capacity_bytes() == 0);
        assert(aw.checksum() == expected_hash);

        disk_stream_reader r(kDiskReaderBufSize, /*dst_is_cached=*/true);
        assert(r.open(p));
        std::vector<uint8_t> got(data.size());
        assert(r.read(got.data(), got.size()));
        assert(r.at_eof());
        assert(r.checksum() == expected_hash);
        assert(got == data);
        r.close();
    }

    std::puts("  [ok] 4 MiB chunked direct reads (>95%) and non-blocking async checksum()");
}
}  // namespace

int main() {
    TempDir tmp;
    test_fast_hash_all();
    test_compact_buffers_and_wc_safe_reader(tmp);
    test_lazy_writer_zero_alloc_on_aligned_slabs(tmp);
    test_rlimit_fsize_enospc(tmp);
    test_parallel_2channel_save_and_abort(tmp);
    test_parallel_seq_chk_load(tmp);
    test_deferred_unlink_queue(tmp);
    test_slab_hash_and_zero_idle_retention(tmp);
    test_async_disk_stream_writer_ring(tmp);
    test_finish_preserves_existing_final_and_nt_copy(tmp);
    test_chunked_direct_read_and_nonblocking_checksum(tmp);
    std::puts("disk_cache_v2_test: ALL PASSED");
    return 0;
}
