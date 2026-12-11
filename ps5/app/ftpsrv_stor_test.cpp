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
#include <unistd.h>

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

struct RealFtpServer {
    ChildGuard child_guard;
    uint16_t   port = 0;

    bool start() {
        port = pick_free_port();
        std::fflush(nullptr);
        const pid_t parent_pid = ::getpid();
        const pid_t child      = ::fork();
        assert(child >= 0);
        if (child == 0) {
            arm_child_watchdog(parent_pid, 30);
            ::signal(SIGPIPE, SIG_IGN);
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
    std::puts("ftpsrv_stor_test: ok");
#endif
    return 0;
}
