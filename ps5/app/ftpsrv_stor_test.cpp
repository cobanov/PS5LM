// Host E2E & fault-injection test suite against real third_party/ftpsrv + ftp_writer.cpp.
// Compile:
//   gcc -Wall -Werror -O2 -pthread -DVERSION_TAG=\"test\" -Ithird_party/ftpsrv -c ...
//   c++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread ps5/app/ftpsrv_stor_test.cpp ps5/app/ftp_writer.cpp <ftpsrv objs> -o build/ftpsrv_stor_test
// Optional fault-injection build:
//   add -DFTPSRV_FAULT_INJECT -Wl,--wrap=setsockopt,--wrap=write,--wrap=malloc
// SPDX-License-Identifier: GPL-3.0-or-later
#include "ftp_writer.hpp"

extern "C" {
#include "srv.h"
}

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <fcntl.h>
#if defined(__linux__) && defined(__GLIBC__)
#include <malloc.h>
#endif
#include <sys/resource.h>
#include <unistd.h>

#ifndef PS5W_IDLE_TRIM_MS
#define PS5W_IDLE_TRIM_MS 60000
#endif

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define PS5LM_TEST_HAS_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
#define PS5LM_TEST_HAS_SANITIZER 1
#endif
#endif

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#ifdef FTPSRV_FAULT_INJECT
extern "C" {
int __real_setsockopt(int fd, int level, int optname, const void * optval, socklen_t optlen);
ssize_t __real_write(int fd, const void * buf, size_t count);
void * __real_malloc(size_t size);

static std::atomic<int> g_write_hits{ 0 };

int __wrap_setsockopt(int fd, int level, int optname, const void * optval, socklen_t optlen) {
    static const char * enobufs_lim = std::getenv("PS5LM_TEST_ENOBUFS_OVER");
    if (enobufs_lim && level == SOL_SOCKET && (optname == SO_RCVBUF || optname == SO_SNDBUF) &&
        optval && optlen == sizeof(int)) {
        const int cap = std::atoi(enobufs_lim);
        const int req = *static_cast<const int *>(optval);
        if (req > cap) {
            errno = ENOBUFS;
            return -1;
        }
    }
    return __real_setsockopt(fd, level, optname, optval, optlen);
}

ssize_t __wrap_write(int fd, const void * buf, size_t count) {
    static const char * enospc_match = std::getenv("PS5LM_TEST_ENOSPC_BYTES");
    if (enospc_match && count >= (1u << 20)) {
        const int target_hit = std::atoi(enospc_match);
        const int hit        = g_write_hits.fetch_add(1) + 1;
        if (hit >= target_hit) {
            errno = ENOSPC;
            return -1;
        }
    }
    return __real_write(fd, buf, count);
}

void * __wrap_malloc(size_t size) {
    static const char * oom_ge = std::getenv("PS5LM_TEST_OOM_EXACT");
    if (oom_ge && size == static_cast<size_t>(std::strtoull(oom_ge, nullptr, 10))) {
        static std::atomic<int> nth{ 0 };
        const int cur = nth.fetch_add(1) + 1;
        // Fail second 4 MiB allocation (stor_buf2) while keeping xfer_buf alive.
        if (cur >= 2) {
            errno = ENOMEM;
            return nullptr;
        }
    }
    return __real_malloc(size);
}
}  // extern "C"
#endif

namespace {

std::function<bool(const char *, int)> g_send_payload_hook;

uint16_t pick_free_port() {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    const int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in sa{};
    sa.sin_family      = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port        = 0;
    assert(::bind(fd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) == 0);
    socklen_t len = sizeof(sa);
    assert(::getsockname(fd, reinterpret_cast<sockaddr *>(&sa), &len) == 0);
    const uint16_t port = ntohs(sa.sin_port);
    ::close(fd);
    return port;
}

void arm_child_watchdog(pid_t expected_ppid, unsigned secs = 30) {
#if defined(__linux__) && defined(PR_SET_PDEATHSIG)
    (void) ::prctl(PR_SET_PDEATHSIG, SIGKILL);
    if (::getppid() != expected_ppid) {
        ::_exit(1);
    }
#else
    (void) expected_ppid;
#endif
    ::alarm(secs);
}

void set_sock_timeouts(int fd, int secs = 5) {
    if (fd < 0) {
        return;
    }
    timeval tv{ secs, 0 };
    (void) setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void) setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

struct ChildGuard {
    pid_t pid = -1;

    ChildGuard() = default;
    explicit ChildGuard(pid_t p) : pid(p) {}
    ChildGuard(const ChildGuard &)             = delete;
    ChildGuard & operator=(const ChildGuard &) = delete;

    void reset(pid_t p = -1) {
        kill_and_reap(SIGKILL);
        pid = p;
    }

    int wait_reap() {
        if (pid <= 0) {
            return 0;
        }
        int st = 0;
        while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        pid = -1;
        return st;
    }

    void kill_and_reap(int sig = SIGKILL) {
        if (pid > 0) {
            ::kill(pid, sig);
            int st = 0;
            while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
            pid = -1;
        }
    }

    ~ChildGuard() { kill_and_reap(SIGKILL); }
};

bool wait_port_ready(uint16_t port, pid_t child_pid) {
    for (int i = 0; i < 200; ++i) {
        if (child_pid > 0) {
            int st = 0;
            if (::waitpid(child_pid, &st, WNOHANG) == child_pid) {
                return false;
            }
        }
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd >= 0) {
            set_sock_timeouts(fd, 5);
            sockaddr_in sa{};
            sa.sin_family      = AF_INET;
            sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            sa.sin_port        = htons(port);
            if (::connect(fd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) == 0) {
                ::close(fd);
                return true;
            }
            ::close(fd);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

#if defined(__linux__) && !defined(PS5LM_TEST_HAS_SANITIZER) && !defined(FTPSRV_FAULT_INJECT)
long read_proc_rss_kib(pid_t pid) {
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/%ld/status", static_cast<long>(pid));
    FILE * fp = std::fopen(path, "r");
    if (!fp) {
        return -1;
    }
    char line[256];
    long rss = -1;
    while (std::fgets(line, sizeof(line), fp)) {
        if (std::strncmp(line, "VmRSS:", 6) == 0) {
            rss = std::strtol(line + 6, nullptr, 10);
            break;
        }
    }
    std::fclose(fp);
    return rss;
}
#endif

struct RealFtpServer {
    ChildGuard child_guard;
    uint16_t   port = 0;

    bool start(unsigned watchdog_secs = 30) {
        port = pick_free_port();
        std::fflush(nullptr);
        const pid_t parent_pid = ::getpid();
        const pid_t child      = ::fork();
        assert(child >= 0);
        if (child == 0) {
            arm_child_watchdog(parent_pid, watchdog_secs);
            ::signal(SIGPIPE, SIG_IGN);
#if defined(__linux__) && defined(__GLIBC__) && !defined(PS5LM_TEST_HAS_SANITIZER) && !defined(FTPSRV_FAULT_INJECT)
            (void) ::mallopt(M_MMAP_THRESHOLD, 128 * 1024);
            (void) ::malloc_trim(0);
#endif
            ftp_serve(port, 0);
            _exit(0);
        }
        child_guard.pid = child;
        if (!wait_port_ready(port, child_guard.pid)) {
            stop();
            return false;
        }
        return true;
    }

    void stop() {
        child_guard.kill_and_reap(SIGKILL);
        port = 0;
    }

    ~RealFtpServer() { stop(); }
};

uint8_t pattern_byte(size_t idx) {
    return static_cast<uint8_t>((idx * 131u + (idx >> 8) * 17u + (idx >> 16) * 29u + 0x5Au) & 0xFFu);
}

std::vector<uint8_t> make_pattern(size_t n, uint8_t xor_mask = 0) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<uint8_t>(pattern_byte(i) ^ xor_mask);
    }
    return out;
}

std::vector<uint8_t> read_file_all(const std::string & path) {
    FILE * fp = std::fopen(path.c_str(), "rb");
    assert(fp != nullptr);
    assert(std::fseek(fp, 0, SEEK_END) == 0);
    const long sz = std::ftell(fp);
    assert(sz >= 0);
    assert(std::fseek(fp, 0, SEEK_SET) == 0);
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    if (!out.empty()) {
        assert(std::fread(out.data(), 1, out.size(), fp) == out.size());
    }
    std::fclose(fp);
    return out;
}

std::string make_temp_dir() {
    char tmpl[] = "/tmp/ftpsrv_stor_test.XXXXXX";
    char * d    = ::mkdtemp(tmpl);
    assert(d != nullptr);
    return std::string(d);
}

void cleanup_dir(const std::string & dir, const std::vector<std::string> & names) {
    for (const auto & n : names) {
        ::unlink((dir + "/" + n).c_str());
    }
    ::rmdir(dir.c_str());
}

#ifndef FTPSRV_FAULT_INJECT
void test_small_and_boundary_sizes_ftp() {
    RealFtpServer srv;
    assert(srv.start());
    const std::string dir = make_temp_dir();

    ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
    std::string      error;
    const size_t     sizes[] = {
        0u, 1u, 12345u, 2u * 1024u * 1024u, (4u << 20) - 1u, 4u << 20, (4u << 20) + 1u, 8u << 20, (12u << 20) + 7777u
    };
    std::vector<std::string> names;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        const std::string name = "file_" + std::to_string(i) + ".bin";
        const std::string path = dir + "/" + name;
        names.push_back(name);
        const std::vector<uint8_t> data = make_pattern(sizes[i], static_cast<uint8_t>(i));
        assert(ftp.begin(path, 0, error));
        size_t sent = 0;
        while (sent < data.size()) {
            const size_t step = std::min<size_t>(512u * 1024u + 333u, data.size() - sent);
            assert(ftp.send(reinterpret_cast<const char *>(data.data() + sent), step, error));
            sent += step;
        }
        assert(ftp.end(error));
        const std::vector<uint8_t> got = read_file_all(path);
        assert(got.size() == data.size());
        if (!data.empty()) {
            assert(std::memcmp(got.data(), data.data(), data.size()) == 0);
        }
    }
    ftp.close();
    cleanup_dir(dir, names);
}

void test_multiblock_double_buffer_and_rest_ftp() {
    RealFtpServer srv;
    assert(srv.start());
    const std::string dir  = make_temp_dir();
    const std::string path = dir + "/large.bin";

    ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
    std::string      error;
    const size_t     total = 17u * 1024u * 1024u + 54321u;
    const auto       p1    = make_pattern(total, 0x11u);
    assert(ftp.begin(path, 0, error));
    const size_t steps[] = { 19u * 1024u, 700u * 1024u, 2u * 1024u * 1024u + 13u, 5u * 1024u * 1024u };
    size_t       off     = 0;
    for (size_t ci = 0; off < total; ++ci) {
        const size_t n = std::min(steps[ci % 4], total - off);
        assert(ftp.send(reinterpret_cast<const char *>(p1.data() + off), n, error));
        off += n;
    }
    assert(ftp.end(error));

    // Overwrite tail starting at rest_off (shrinks file cleanly with ftruncate).
    const size_t rest_off  = 4u * 1024u * 1024u + 123u;
    const size_t tail_size = 5u * 1024u * 1024u + 999u;
    const auto   tail      = make_pattern(tail_size, 0xA5u);
    assert(ftp.write_at(path, rest_off, reinterpret_cast<const char *>(tail.data()), tail.size(), error));

    uint64_t fsz = 0;
    assert(ftp.size(path, fsz, error));
    assert(fsz == rest_off + tail_size);
    const std::string final_path = dir + "/large.renamed";
    assert(ftp.rename(path, final_path, error));
    ftp.close();

    const auto got = read_file_all(final_path);
    assert(got.size() == rest_off + tail_size);
    assert(std::memcmp(got.data(), p1.data(), rest_off) == 0);
    assert(std::memcmp(got.data() + rest_off, tail.data(), tail.size()) == 0);
    cleanup_dir(dir, { "large.bin", "large.renamed" });
}

void test_so_linger_abort_skips_dead_tail_real_ftpsrv() {
    RealFtpServer srv;
    assert(srv.start());
    const std::string dir  = make_temp_dir();
    const std::string path = dir + "/aborted.part";

    ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
    std::string      error;
    assert(ftp.begin(path, 0, error));
    // Send < 4 MiB (stays buffered inside ftpsrv's coalesce buffer), then RST abort.
    const std::vector<char> payload(1536u * 1024u, 'A');
    assert(ftp.send(payload.data(), payload.size(), error));
    ftp.abort();

    // Give ftpsrv a brief moment to process ECONNRESET on the aborted transfer.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto got = read_file_all(path);
    assert(got.size() == 0);  // Dead < 4 MiB tail was NOT flushed to disk.

    // Server must still serve new transfers cleanly.
    const std::string clean = "recovered";
    assert(ftp.write_at(path, 0, clean.data(), clean.size(), error));
    ftp.close();
    assert(read_file_all(path).size() == clean.size());
    cleanup_dir(dir, { "aborted.part" });
}

void test_ps5w_persistent_stream_real_ftpsrv() {
    RealFtpServer srv;
    assert(srv.start());
    const std::string dir = make_temp_dir();

    ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
    ftp.enable_fast_stream(true);
    std::string error;

    const size_t sizes[] = { 0u, 1u, 2u * 1024u * 1024u, 4u << 20, (12u << 20) + 4321u };
    std::vector<std::string> names;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        const std::string part  = dir + "/p_" + std::to_string(i) + ".part";
        const std::string fin   = dir + "/p_" + std::to_string(i) + ".bin";
        names.push_back("p_" + std::to_string(i) + ".part");
        names.push_back("p_" + std::to_string(i) + ".bin");

        const auto data = make_pattern(sizes[i], static_cast<uint8_t>(0x30u + i));
        assert(ftp.begin(part, 0, error));
        for (size_t off = 0; off < data.size();) {
            const size_t step = std::min<size_t>(1024u * 1024u + 17u, data.size() - off);
            assert(ftp.send(reinterpret_cast<const char *>(data.data() + off), step, error));
            off += step;
        }
        assert(ftp.end(error));
        assert(ftp.rename(part, fin, error));
        uint64_t fsz = 0;
        assert(ftp.size(fin, fsz, error));
        assert(fsz == data.size());

        const auto got = read_file_all(fin);
        assert(got.size() == data.size());
        if (!data.empty()) {
            assert(std::memcmp(got.data(), data.data(), data.size()) == 0);
        }
    }

    // Mid-transfer abort in PS5W mode keeps persistent connection alive and cleans up .part.
    const std::string abort_part = dir + "/aborted_ps5w.part";
    names.push_back("aborted_ps5w.part");
    assert(ftp.begin(abort_part, 0, error));
    const std::vector<char> dead(5u * 1024u * 1024u, 'Q');
    assert(ftp.send(dead.data(), dead.size(), error));
    ftp.abort();
    uint64_t abort_sz = 0;
    assert(!ftp.size(abort_part, abort_sz, error));
    struct stat st{};
    assert(::stat(abort_part.c_str(), &st) != 0);

    // Next transfer on the SAME FtpWriter must still work.
    const std::string ok_path = dir + "/after_abort.bin";
    names.push_back("after_abort.bin");
    const auto after = make_pattern(5u * 1024u * 1024u + 19u, 0x77u);
    assert(ftp.write_at(ok_path, 0, reinterpret_cast<const char *>(after.data()), after.size(), error));
    ftp.close();
    const auto got_after = read_file_all(ok_path);
    assert(got_after.size() == after.size());
    assert(std::memcmp(got_after.data(), after.data(), after.size()) == 0);

    cleanup_dir(dir, names);
}

void test_concurrent_two_channel_tsan() {
    RealFtpServer srv;
    assert(srv.start());
    const std::string dir = make_temp_dir();

    auto run_chan = [&](int ch, bool use_ps5w) {
        ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
        ftp.enable_fast_stream(use_ps5w);
        std::string error;
        for (int round = 0; round < 3; ++round) {
            const std::string p = dir + "/ch" + std::to_string(ch) + "_" + std::to_string(round) + ".bin";
            const size_t      sz = (9u << 20) + static_cast<size_t>(ch * 4096 + round * 777);
            const auto        data = make_pattern(sz, static_cast<uint8_t>(ch * 31 + round));
            assert(ftp.begin(p, 0, error));
            for (size_t off = 0; off < sz;) {
                const size_t step = std::min<size_t>(1024u * 1024u, sz - off);
                assert(ftp.send(reinterpret_cast<const char *>(data.data() + off), step, error));
                off += step;
            }
            assert(ftp.end(error));
            const auto got = read_file_all(p);
            assert(got.size() == data.size());
            assert(std::memcmp(got.data(), data.data(), data.size()) == 0);
        }
        ftp.close();
    };

    std::thread t0(run_chan, 0, true);
    std::thread t1(run_chan, 1, false);
    t0.join();
    t1.join();

    std::vector<std::string> names;
    for (int ch = 0; ch < 2; ++ch) {
        for (int round = 0; round < 3; ++round) {
            names.push_back("ch" + std::to_string(ch) + "_" + std::to_string(round) + ".bin");
        }
    }
    cleanup_dir(dir, names);
}

#endif
#ifdef FTPSRV_FAULT_INJECT
void test_fault_injection_enobufs_oom_enospc() {
    // 1. ENOBUFS over 512 KiB + malloc OOM on 2nd 4 MiB slot -> transfers still succeed cleanly.
    {
        std::fflush(nullptr);
        const pid_t parent_pid = ::getpid();
        const pid_t pid        = ::fork();
        assert(pid >= 0);
        if (pid == 0) {
            arm_child_watchdog(parent_pid, 30);
            ::setenv("PS5LM_TEST_ENOBUFS_OVER", "524288", 1);
            ::setenv("PS5LM_TEST_OOM_EXACT", "4194304", 1);
            {
                RealFtpServer srv;
                assert(srv.start());
                const std::string dir  = make_temp_dir();
                const std::string path = dir + "/fallback.bin";
                ps5lm::FtpWriter  ftp("127.0.0.1", srv.port);
                ftp.set_timeout(15);
                ftp.enable_fast_stream(true);
                std::string error;
                const auto  data = make_pattern(9u * 1024u * 1024u + 321u, 0x55u);
                assert(ftp.write_at(path, 0, reinterpret_cast<const char *>(data.data()), data.size(), error));
                ftp.close();
                srv.stop();
                const auto got = read_file_all(path);
                assert(got == data);
                cleanup_dir(dir, { "fallback.bin" });
            }
            ::_exit(0);
        }
        ChildGuard  fork_guard(pid);
        const int   st = fork_guard.wait_reap();
        assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    }

    // 2. ENOSPC during async double-buffered FTP STOR and PS5W -> propagates disk-full error cleanly.
    for (const bool use_ps5w : { false, true }) {
        std::fflush(nullptr);
        const pid_t parent_pid = ::getpid();
        const pid_t pid        = ::fork();
        assert(pid >= 0);
        if (pid == 0) {
            arm_child_watchdog(parent_pid, 30);
            ::setenv("PS5LM_TEST_ENOSPC_BYTES", "2", 1);
            {
                RealFtpServer srv;
                assert(srv.start());
                const std::string dir  = make_temp_dir();
                const std::string path = dir + "/full.bin";
                ps5lm::FtpWriter  ftp("127.0.0.1", srv.port);
                ftp.set_timeout(15);
                ftp.enable_fast_stream(use_ps5w);
                std::string error;
                const auto  data = make_pattern(16u * 1024u * 1024u, 0x22u);
                bool        ok   = ftp.begin(path, 0, error);
                if (ok) {
                    for (size_t off = 0; off < data.size(); off += (1u << 20)) {
                        if (!ftp.send(reinterpret_cast<const char *>(data.data() + off),
                                      std::min<size_t>(1u << 20, data.size() - off), error)) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) {
                        ok = ftp.end(error);
                    }
                }
                assert(!ok);
                assert(ps5lm::ftp_disk_full(error));
                ftp.close();
                srv.stop();
                cleanup_dir(dir, { "full.bin" });
            }
            ::_exit(0);
        }
        ChildGuard  fork_guard(pid);
        const int   st = fork_guard.wait_reap();
        assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    }
}
#endif

#ifndef FTPSRV_FAULT_INJECT
void test_ps5w_error_recovery_real_ftpsrv() {
    RealFtpServer srv;
    assert(srv.start());
    const std::string dir  = make_temp_dir();
    const std::string good = dir + "/recovered.bin";

    ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
    ftp.set_timeout(15);
    ftp.enable_fast_stream(true);
    std::string error;

    // 1. Valid initial PS5W write.
    assert(ftp.write_at(good, 0, "hello", 5, error));
    assert(ftp.fast_stream_active());

    // 2. Server-side ENOENT on OP_BEGIN -> abort() drops dead PS5W fd -> next write re-opens PS5W cleanly.
    assert(ftp.begin(dir + "/missing_sub/file.bin", 0, error));
    ftp.abort();
    assert(!ftp.fast_stream_active());

    error.clear();
    const auto payload = make_pattern(5u * 1024u * 1024u + 777u, 0x73u);
    assert(ftp.write_at(good, 0, reinterpret_cast<const char *>(payload.data()), payload.size(), error));
    assert(ftp.fast_stream_active());

    uint64_t sz = 0;
    assert(ftp.size(good, sz, error));
    assert(sz == payload.size());
    assert(read_file_all(good) == payload);

    // 3. Overlong path on real ftpsrv OP_SIZE / OP_RENAME returns clean error and does not hang.
    const std::string huge_path(5000, 'a');
    error.clear();
    assert(!ftp.size(huge_path, sz, error));
    assert(!error.empty());
    // Stream closed by server after protocol path error; next valid write re-establishes PS5W cleanly.
    error.clear();
    assert(ftp.write_at(good, 0, "ok", 2, error));
    assert(ftp.fast_stream_active());

    ftp.close();
    srv.stop();
    cleanup_dir(dir, { "recovered.bin" });
}

void test_ps5w_flags_validation_high_fd_and_idle_trim() {
    RealFtpServer srv;
    assert(srv.start());
    const std::string dir      = make_temp_dir();
    const std::string keep_fn  = dir + "/keep_resume.bin";
    const std::string bye_fn   = dir + "/bye_abort.part";
    const std::string ovf_fn   = dir + "/overflow.part";
    const std::string rec_fn   = dir + "/recreated.part";
    const std::string rec_new  = dir + "/recreated.new";
    const std::string big1_fn  = dir + "/big1.bin";
    const std::string big2_fn  = dir + "/big2.bin";
    const std::string high_fn  = dir + "/high_fd.bin";

    // 1. Directory size keeps PS5W alive; resume abort (flags=1 / offset>0) preserves existing file.
    {
        ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
        ftp.set_timeout(15);
        ftp.enable_fast_stream(true);
        std::string error;

        const std::string base(2048, 'K');
        assert(ftp.write_at(keep_fn, 0, base.data(), base.size(), error));
        assert(ftp.fast_stream_active());

        uint64_t dsz = 0;
        assert(!ftp.size(dir, dsz, error));
        assert(ftp.fast_stream_active());

        assert(ftp.begin(keep_fn, 1024, error));
        assert(ftp.send("PARTIAL", 7, error));
        ftp.abort();
        uint64_t got_sz = 0;
        assert(ftp.size(keep_fn, got_sz, error));
        struct stat st{};
        assert(::stat(keep_fn.c_str(), &st) == 0);
        ftp.close();
    }

    // 2. Raw PS5W protocol validation: embedded NUL path, OP_SIZE len2 != 0, OP_BYE mid-xfer unlink, OP_DATA overflow.
    {
        auto connect_raw_ps5w = [&](int & ctrl_fd_out) -> int {
            ctrl_fd_out = ::socket(AF_INET, SOCK_STREAM, 0);
            assert(ctrl_fd_out >= 0);
            set_sock_timeouts(ctrl_fd_out, 5);
            sockaddr_in sa{};
            sa.sin_family      = AF_INET;
            sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            sa.sin_port        = htons(srv.port);
            assert(::connect(ctrl_fd_out, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) == 0);
            std::string inbox;
            char        buf[512];
            auto        is_dig = [](char c) { return c >= '0' && c <= '9'; };
            auto        read_rep = [&]() -> std::string {
                std::string code;
                for (;;) {
                    size_t eol = std::string::npos;
                    while ((eol = inbox.find('\n')) == std::string::npos) {
                        ssize_t k = 0;
                        do {
                            k = ::recv(ctrl_fd_out, buf, sizeof(buf), 0);
                        } while (k < 0 && errno == EINTR);
                        assert(k > 0);
                        inbox.append(buf, static_cast<size_t>(k));
                    }
                    std::string line = inbox.substr(0, eol);
                    inbox.erase(0, eol + 1);
                    if (!line.empty() && line.back() == '\r') {
                        line.pop_back();
                    }
                    if (code.empty()) {
                        assert(line.size() >= 3 && is_dig(line[0]) && is_dig(line[1]) && is_dig(line[2]));
                        code = line.substr(0, 3);
                    }
                    if (line.size() >= 4 && line.compare(0, 3, code) == 0 && line[3] == ' ') {
                        return line;
                    }
                    if (line.size() == 3 && line == code) {
                        return line;
                    }
                }
            };
            auto send_cmd = [&](const std::string & cmd) {
                const std::string line = cmd + "\r\n";
                ssize_t off = 0;
                while (off < static_cast<ssize_t>(line.size())) {
                    const ssize_t k = ::send(ctrl_fd_out, line.data() + off, line.size() - off, 0);
                    assert(k > 0);
                    off += k;
                }
                return read_rep();
            };
            assert(read_rep().rfind("220 ", 0) == 0);
            assert(send_cmd("USER anonymous").find("230") != std::string::npos);
            const std::string ps5w = send_cmd("SITE PS5W");
            const size_t      pos  = ps5w.find("port=");
            assert(pos != std::string::npos);
            const int p = std::atoi(ps5w.c_str() + pos + 5);
            const int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
            assert(sfd >= 0);
            set_sock_timeouts(sfd, 5);
            sa.sin_port = htons(static_cast<uint16_t>(p));
            assert(::connect(sfd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) == 0);
            return sfd;
        };
        struct Req {
            uint32_t magic;
            uint8_t  ver, op;
            uint16_t flags;
            uint32_t len1, len2;
            uint64_t val64;
        };
        struct Rsp {
            uint32_t magic;
            int32_t  status;
            uint64_t val64;
        };

        // 2a. Embedded NUL in path rejected with EINVAL, val64=1.
        int cfd = -1;
        int sfd = connect_raw_ps5w(cfd);
        const std::string nul_path = dir + std::string("/a\0b", 4);
        Req               r1{ 0x57355350u, 1u, 6u, 0u, static_cast<uint32_t>(nul_path.size()), 0u, 0u };
        assert(::send(sfd, &r1, sizeof(r1), 0) == sizeof(r1));
        assert(::send(sfd, nul_path.data(), nul_path.size(), 0) == static_cast<ssize_t>(nul_path.size()));
        Rsp rsp{};
        assert(::recv(sfd, &rsp, sizeof(rsp), MSG_WAITALL) == sizeof(rsp));
        assert(rsp.magic == 0x52355350u && rsp.status == EINVAL && rsp.val64 == 1u);
        ::close(sfd);
        ::close(cfd);

        // 2b. OP_SIZE with len2 != 0 rejected with EINVAL, val64=1.
        sfd = connect_raw_ps5w(cfd);
        Req r2{ 0x57355350u, 1u, 6u, 0u, static_cast<uint32_t>(keep_fn.size()), 7u, 0u };
        assert(::send(sfd, &r2, sizeof(r2), 0) == sizeof(r2));
        assert(::recv(sfd, &rsp, sizeof(rsp), MSG_WAITALL) == sizeof(rsp));
        assert(rsp.magic == 0x52355350u && rsp.status == EINVAL && rsp.val64 == 1u);
        ::close(sfd);
        ::close(cfd);

        // 2c. OP_BYE mid-xfer unlinks partial offset=0 file.
        sfd = connect_raw_ps5w(cfd);
        Req rb{ 0x57355350u, 1u, 1u, 0u, static_cast<uint32_t>(bye_fn.size()), 0u, 0u };
        assert(::send(sfd, &rb, sizeof(rb), 0) == sizeof(rb));
        assert(::send(sfd, bye_fn.data(), bye_fn.size(), 0) == static_cast<ssize_t>(bye_fn.size()));
        Req rd{ 0x57355350u, 1u, 2u, 0u, 4u, 0u, 0u };
        assert(::send(sfd, &rd, sizeof(rd), 0) == sizeof(rd));
        assert(::send(sfd, "test", 4, 0) == 4);
        Req rbye{ 0x57355350u, 1u, 7u, 0u, 0u, 0u, 0u };
        assert(::send(sfd, &rbye, sizeof(rbye), 0) == sizeof(rbye));
        assert(::recv(sfd, &rsp, sizeof(rsp), MSG_WAITALL) == sizeof(rsp));
        assert(rsp.status == 0);
        ::close(sfd);
        ::close(cfd);
        struct stat st{};
        assert(::stat(bye_fn.c_str(), &st) != 0);

        // 2d. OP_DATA signed off_t overflow rejected cleanly & unlinks file.
        sfd = connect_raw_ps5w(cfd);
        rb.len1 = static_cast<uint32_t>(ovf_fn.size());
        assert(::send(sfd, &rb, sizeof(rb), 0) == sizeof(rb));
        assert(::send(sfd, ovf_fn.data(), ovf_fn.size(), 0) == static_cast<ssize_t>(ovf_fn.size()));
        Req rovf{ 0x57355350u, 1u, 2u, 0u, 0u, 0u, static_cast<uint64_t>(INT64_MAX) + 1ull };
        assert(::send(sfd, &rovf, sizeof(rovf), 0) == sizeof(rovf));
        assert(::recv(sfd, &rsp, sizeof(rsp), MSG_WAITALL) == sizeof(rsp));
        assert(rsp.status != 0);
        ::close(sfd);
        ::close(cfd);
        assert(::stat(ovf_fn.c_str(), &st) != 0);

        // 2e. Delayed abort must NOT unlink a newly recreated inode at the same path.
        sfd = connect_raw_ps5w(cfd);
        rb.len1 = static_cast<uint32_t>(rec_fn.size());
        assert(::send(sfd, &rb, sizeof(rb), 0) == sizeof(rb));
        assert(::send(sfd, rec_fn.data(), rec_fn.size(), 0) == static_cast<ssize_t>(rec_fn.size()));
        assert(::send(sfd, &rd, sizeof(rd), 0) == sizeof(rd));
        assert(::send(sfd, "old!", 4, 0) == 4);
        struct stat old_st{};
        bool        old_seen = false;
        for (int i = 0; i < 200; ++i) {
            if (::lstat(rec_fn.c_str(), &old_st) == 0) {
                old_seen = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        assert(old_seen);

        // Atomically replace rec_fn with a brand-new inode while old transfer is still open.
        const std::string keep_payload = "recreated_new_file_data";
        {
            const int nfd = ::open(rec_new.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            assert(nfd >= 0);
            assert(::write(nfd, keep_payload.data(), keep_payload.size()) ==
                   static_cast<ssize_t>(keep_payload.size()));
            ::close(nfd);
        }
        assert(::rename(rec_new.c_str(), rec_fn.c_str()) == 0);
        struct stat new_st{};
        assert(::lstat(rec_fn.c_str(), &new_st) == 0);
        assert(new_st.st_ino != old_st.st_ino);

        // Abort the old transfer; inode mismatch must preserve the newly created file.
        Req rabort{ 0x57355350u, 1u, 4u, 0u, 0u, 0u, 0u };
        assert(::send(sfd, &rabort, sizeof(rabort), 0) == sizeof(rabort));
        assert(::recv(sfd, &rsp, sizeof(rsp), MSG_WAITALL) == sizeof(rsp));
        assert(rsp.magic == 0x52355350u && rsp.status == 0);
        ::close(sfd);
        ::close(cfd);

        struct stat after_st{};
        assert(::lstat(rec_fn.c_str(), &after_st) == 0);
        assert(after_st.st_dev == new_st.st_dev && after_st.st_ino == new_st.st_ino);
        const auto kept = read_file_all(rec_fn);
        assert(kept.size() == keep_payload.size() &&
               std::memcmp(kept.data(), keep_payload.data(), keep_payload.size()) == 0);
    }

    srv.stop();

    // 3. High-FD (>= 1030) poll() safety + PS5W_IDLE_TRIM_MS stor_buf2 trim & multi-block reuse.
    {
        std::vector<int> dummy_fds;
        rlimit           rl{};
        if (::getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur < 2048 && rl.rlim_max >= 1200) {
            rl.rlim_cur = std::min<rlim_t>(rl.rlim_max, 2048);
            (void) ::setrlimit(RLIMIT_NOFILE, &rl);
        }
        if (::getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur >= 1100) {
            const int dev_null = ::open("/dev/null", O_RDONLY);
            if (dev_null >= 0) {
                dummy_fds.push_back(dev_null);
                while (dummy_fds.back() < 1030) {
                    const int d = ::dup(dev_null);
                    if (d < 0) {
                        break;
                    }
                    dummy_fds.push_back(d);
                }
                assert(dummy_fds.back() >= 1030);
            }
        }

        const unsigned idle_watchdog =
            std::max<unsigned>(30u, static_cast<unsigned>(PS5W_IDLE_TRIM_MS / 1000) + 30u);
        RealFtpServer srv_high;
        assert(srv_high.start(idle_watchdog));

        ps5lm::FtpWriter ftp("127.0.0.1", srv_high.port);
        ftp.set_timeout(15);
        ftp.enable_fast_stream(true);
        std::string error;

        // Write > 8 MiB so the full 4 MiB stor_buf2 is allocated and faulted into RSS.
        const auto big1 = make_pattern(9u * 1024u * 1024u + 111u, 0x11u);
        assert(ftp.write_at(big1_fn, 0, reinterpret_cast<const char *>(big1.data()), big1.size(), error));
        assert(ftp.fast_stream_active());
#if defined(__linux__) && !defined(PS5LM_TEST_HAS_SANITIZER)
        const long rss_before = read_proc_rss_kib(srv_high.child_guard.pid);
        assert(rss_before > 0);
#endif

        // Trigger PS5W_IDLE_TRIM_MS idle poll() timeout -> stor_buf2 freed and server
        // transitions to poll(..., -1); stream MUST stay open.
        std::this_thread::sleep_for(std::chrono::milliseconds(PS5W_IDLE_TRIM_MS + 300));
#if defined(__linux__) && !defined(PS5LM_TEST_HAS_SANITIZER)
        long rss_after = read_proc_rss_kib(srv_high.child_guard.pid);
        for (int i = 0; i < 50 && (rss_after < 0 || rss_before - rss_after < 2048); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            rss_after = read_proc_rss_kib(srv_high.child_guard.pid);
        }
        assert(rss_after > 0);
        assert(rss_before - rss_after >= 2048);
#endif

        // Subsequent > 8 MiB save must cleanly reallocate stor_buf2 on the same live stream.
        const auto big2 = make_pattern(9u * 1024u * 1024u + 222u, 0x22u);
        assert(ftp.write_at(big2_fn, 0, reinterpret_cast<const char *>(big2.data()), big2.size(), error));
        assert(ftp.fast_stream_active());
        assert(read_file_all(big2_fn) == big2);

        // Also test non-PS5W FTP fallback at high FDs (> 1024).
        ps5lm::FtpWriter ftp_legacy("127.0.0.1", srv_high.port);
        ftp_legacy.enable_fast_stream(false);
        assert(ftp_legacy.write_at(high_fn, 0, "highfd", 6, error));
        ftp_legacy.close();
        ftp.close();

        srv_high.stop();
        for (int dfd : dummy_fds) {
            ::close(dfd);
        }
    }

    cleanup_dir(dir, { "keep_resume.bin", "bye_abort.part", "overflow.part", "recreated.part", "recreated.new",
                       "big1.bin", "big2.bin", "high_fd.bin" });
}
#endif

}  // namespace

namespace ps5lm {
bool send_payload(const char * path, int port) {
    if (g_send_payload_hook) {
        return g_send_payload_hook(path, port);
    }
    return false;
}
}  // namespace ps5lm

int main() {
    ::signal(SIGPIPE, SIG_IGN);
#if defined(__linux__) && defined(__GLIBC__) && !defined(PS5LM_TEST_HAS_SANITIZER) && !defined(FTPSRV_FAULT_INJECT)
    // Keep 4 MiB ftpsrv staging buffers mmap-backed across fork() so idle trim is observable via VmRSS.
    (void) ::mallopt(M_MMAP_THRESHOLD, 128 * 1024);
#endif
#ifdef FTPSRV_FAULT_INJECT
    test_fault_injection_enobufs_oom_enospc();
    std::puts("ftpsrv_fault_test: ok");
#else
    test_small_and_boundary_sizes_ftp();
    test_multiblock_double_buffer_and_rest_ftp();
    test_so_linger_abort_skips_dead_tail_real_ftpsrv();
    test_ps5w_persistent_stream_real_ftpsrv();
    test_concurrent_two_channel_tsan();
    test_ps5w_error_recovery_real_ftpsrv();
    test_ps5w_flags_validation_high_fd_and_idle_trim();
    std::puts("ftpsrv_stor_test: ok");
#endif
    return 0;
}
