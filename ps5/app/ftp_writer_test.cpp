// Host check for ftp_writer.cpp:
//   c++ -std=c++17 -O1 ps5/app/ftp_writer_test.cpp ps5/app/ftp_writer.cpp -o build/ftp_writer_test
// (scripts/test-native-build.sh runs it in CI)
//   build/ftp_writer_test
// Covers path-injection refusal, connect_ftp_writer(prefer_own) port selection
// and fallback (2123 vs 2121 + elfldr launch), and large multi-chunk STOR
// integrity over loopback sockets.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "ftp_writer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

std::function<bool(const char *, int)> g_send_payload_hook;

bool refused(bool ok, const std::string & error) {
    return !ok && error.find("line break") != std::string::npos;
}

bool send_all_raw(int fd, const char * data, size_t n) {
    while (n > 0) {
        const ssize_t k = ::send(fd, data, n, 0);
        if (k < 0 && errno == EINTR) {
            continue;
        }
        if (k <= 0) {
            return false;
        }
        data += k;
        n -= static_cast<size_t>(k);
    }
    return true;
}

bool send_str(int fd, const std::string & s) {
    return send_all_raw(fd, s.data(), s.size());
}

bool write_best_effort(int fd, const void * data, size_t n) {
    return ::write(fd, data, n) == static_cast<ssize_t>(n);
}

bool read_line(int fd, std::string & inbox, std::string & out) {
    for (;;) {
        const size_t eol = inbox.find('\n');
        if (eol != std::string::npos) {
            out = inbox.substr(0, eol);
            inbox.erase(0, eol + 1);
            if (!out.empty() && out.back() == '\r') {
                out.pop_back();
            }
            return true;
        }
        char          buf[512];
        const ssize_t k = ::recv(fd, buf, sizeof(buf), 0);
        if (k < 0 && errno == EINTR) {
            continue;
        }
        if (k <= 0) {
            return false;
        }
        inbox.append(buf, static_cast<size_t>(k));
    }
}

int listen_loopback(uint16_t requested_port, uint16_t & actual_port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    const int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in sa{};
    sa.sin_family      = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port        = htons(requested_port);
    if (::bind(fd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) != 0 || ::listen(fd, 8) != 0) {
        ::close(fd);
        return -1;
    }
    socklen_t len = sizeof(sa);
    if (::getsockname(fd, reinterpret_cast<sockaddr *>(&sa), &len) != 0) {
        ::close(fd);
        return -1;
    }
    actual_port = ntohs(sa.sin_port);
    return fd;
}

// Minimal loopback FTP server in a child process. If capture_path is non-empty,
// STOR data is written to capture_path (respecting REST offset); otherwise STOR
// data is drained in memory so check writes to kFtpCheckFile need no /data dir.
struct MockFtpServer {
    pid_t    pid        = -1;
    uint16_t port       = 0;
    int      accept_rfd = -1;  // child writes 1 byte per accepted control connection

    bool start(uint16_t requested_port, const std::string & capture_path = "") {
        int ready_pipe[2]  = { -1, -1 };
        int accept_pipe[2] = { -1, -1 };
        if (::pipe(ready_pipe) != 0) {
            return false;
        }
        if (::pipe(accept_pipe) != 0) {
            ::close(ready_pipe[0]);
            ::close(ready_pipe[1]);
            return false;
        }
        const pid_t child = ::fork();
        if (child < 0) {
            ::close(ready_pipe[0]);
            ::close(ready_pipe[1]);
            ::close(accept_pipe[0]);
            ::close(accept_pipe[1]);
            return false;
        }
        if (child == 0) {
            ::close(ready_pipe[0]);
            ::close(accept_pipe[0]);
            uint16_t  bound_port = 0;
            const int lfd        = listen_loopback(requested_port, bound_port);
            if (lfd < 0) {
                bound_port = 0;
                (void) write_best_effort(ready_pipe[1], &bound_port, sizeof(bound_port));
                _exit(2);
            }
            (void) write_best_effort(ready_pipe[1], &bound_port, sizeof(bound_port));
            ::close(ready_pipe[1]);

            for (;;) {
                const int cfd = ::accept(lfd, nullptr, nullptr);
                if (cfd < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    break;
                }
                const char tick = 1;
                (void) write_best_effort(accept_pipe[1], &tick, 1);

                std::string inbox;
                int         pasv_fd  = -1;
                uint64_t    rest_off = 0;
                if (!send_str(cfd, "220 mock-ftpsrv ready\r\n")) {
                    ::close(cfd);
                    continue;
                }
                std::string line;
                while (read_line(cfd, inbox, line)) {
                    if (line.rfind("USER ", 0) == 0 || line == "USER") {
                        send_str(cfd, "230 Login ok\r\n");
                    } else if (line.rfind("PASS ", 0) == 0) {
                        send_str(cfd, "230 Login ok\r\n");
                    } else if (line.rfind("TYPE ", 0) == 0) {
                        send_str(cfd, "200 Type set\r\n");
                    } else if (line == "EPSV") {
                        if (pasv_fd >= 0) {
                            ::close(pasv_fd);
                        }
                        uint16_t dport = 0;
                        pasv_fd        = listen_loopback(0, dport);
                        if (pasv_fd < 0) {
                            send_str(cfd, "425 Cannot open passive socket\r\n");
                        } else {
                            send_str(cfd, "229 Entering Extended Passive Mode (|||" + std::to_string(dport) + "|)\r\n");
                        }
                    } else if (line.rfind("REST ", 0) == 0) {
                        rest_off = std::strtoull(line.c_str() + 5, nullptr, 10);
                        send_str(cfd, "350 Restart ok\r\n");
                    } else if (line.rfind("STOR ", 0) == 0) {
                        if (pasv_fd < 0) {
                            send_str(cfd, "425 Use EPSV first\r\n");
                            continue;
                        }
                        send_str(cfd, "150 Opening data transfer\r\n");
                        const int dfd = ::accept(pasv_fd, nullptr, nullptr);
                        ::close(pasv_fd);
                        pasv_fd = -1;
                        if (dfd < 0) {
                            send_str(cfd, "425 Data accept failed\r\n");
                            continue;
                        }
                        FILE * fp = nullptr;
                        if (!capture_path.empty()) {
                            fp = std::fopen(capture_path.c_str(), rest_off == 0 ? "wb" : "r+b");
                            if (!fp && rest_off > 0) {
                                fp = std::fopen(capture_path.c_str(), "wb");
                            }
                            if (fp) {
                                std::fseek(fp, static_cast<long>(rest_off), SEEK_SET);
                            }
                        }
                        char buf[65536];
                        bool ok = true;
                        for (;;) {
                            const ssize_t r = ::recv(dfd, buf, sizeof(buf), 0);
                            if (r < 0 && errno == EINTR) {
                                continue;
                            }
                            if (r < 0) {
                                ok = false;
                                break;
                            }
                            if (r == 0) {
                                break;
                            }
                            if (fp && std::fwrite(buf, 1, static_cast<size_t>(r), fp) != static_cast<size_t>(r)) {
                                ok = false;
                                break;
                            }
                        }
                        if (fp) {
                            const long end_pos = std::ftell(fp);
                            std::fflush(fp);
                            if (end_pos >= 0 && ::ftruncate(fileno(fp), static_cast<off_t>(end_pos)) != 0) {
                                ok = false;
                            }
                            std::fclose(fp);
                        }
                        ::close(dfd);
                        rest_off = 0;
                        send_str(cfd, ok ? "226 Data transfer complete\r\n" : "451 Write failed\r\n");
                    } else if (line == "QUIT") {
                        send_str(cfd, "221 Bye\r\n");
                        break;
                    } else {
                        send_str(cfd, "502 Not implemented\r\n");
                    }
                }
                if (pasv_fd >= 0) {
                    ::close(pasv_fd);
                }
                ::close(cfd);
            }
            ::close(lfd);
            _exit(0);
        }

        ::close(ready_pipe[1]);
        ::close(accept_pipe[1]);
        uint16_t      bound_port = 0;
        const ssize_t n          = ::read(ready_pipe[0], &bound_port, sizeof(bound_port));
        ::close(ready_pipe[0]);
        if (n != static_cast<ssize_t>(sizeof(bound_port)) || bound_port == 0) {
            ::close(accept_pipe[0]);
            ::kill(child, SIGTERM);
            int st = 0;
            ::waitpid(child, &st, 0);
            return false;
        }
        pid        = child;
        port       = bound_port;
        accept_rfd = accept_pipe[0];
        return true;
    }

    int accepted_count() const {
        if (accept_rfd < 0) {
            return 0;
        }
        int count = 0;
        for (;;) {
            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(accept_rfd, &rfds);
            timeval tv{};
            const int r = ::select(accept_rfd + 1, &rfds, nullptr, nullptr, &tv);
            if (r <= 0) {
                break;
            }
            char          buf[64];
            const ssize_t k = ::read(accept_rfd, buf, sizeof(buf));
            if (k <= 0) {
                break;
            }
            count += static_cast<int>(k);
        }
        return count;
    }

    void stop() {
        if (pid > 0) {
            ::kill(pid, SIGTERM);
            int st = 0;
            ::waitpid(pid, &st, 0);
            pid = -1;
        }
        if (accept_rfd >= 0) {
            ::close(accept_rfd);
            accept_rfd = -1;
        }
        port = 0;
    }

    ~MockFtpServer() { stop(); }
};

// Runs a test function in an isolated child process so static state inside
// connect_ftp_writer() / user_ftpsrv_works() starts fresh in each scenario.
void run_isolated(const char * name, const std::function<void()> & fn) {
    std::fflush(nullptr);
    const pid_t child = ::fork();
    assert(child >= 0);
    if (child == 0) {
        fn();
        _exit(0);
    }
    int status = 0;
    assert(::waitpid(child, &status, 0) == child);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::fprintf(stderr, "ftp_writer_test: scenario '%s' failed (status=%d)\n", name, status);
        std::abort();
    }
}

uint8_t pattern_byte(size_t idx) {
    return static_cast<uint8_t>((idx * 131u + (idx >> 8) * 17u + (idx >> 16) * 29u + 0x5Au) & 0xFFu);
}

std::vector<uint8_t> read_file_all(const char * path) {
    FILE * fp = std::fopen(path, "rb");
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

void test_line_break_refusal() {
    ps5lm::FtpWriter w;
    uint64_t         size = 0;
    for (const std::string & path : { std::string("x.gguf\r\nDELE /data/a"), std::string("x\n.gguf"),
                                      std::string("x\0.gguf", 7) }) {
        std::string error;
        assert(refused(w.write_at(path, 0, "x", 1, error), error));
        error.clear();
        assert(refused(w.size(path, size, error), error));
    }
    std::string error;
    assert(!refused(w.size("/data/PS5LM/models/x.gguf.part", size, error), error));
}

void test_prefer_own_picks_2123_over_2121() {
    MockFtpServer user_srv;
    MockFtpServer own_srv;
    assert(user_srv.start(ps5lm::kFtpsrvPort));
    assert(own_srv.start(ps5lm::kOwnFtpsrvPort));

    int launch_calls    = 0;
    g_send_payload_hook = [&](const char *, int) {
        ++launch_calls;
        return false;
    };

    ps5lm::FtpWriter ftp;
    std::string      error;
    const bool       ok = ps5lm::connect_ftp_writer(ftp, error, /*prefer_own=*/true);
    assert(ok);
    assert(launch_calls == 0);
    assert(ftp.port() == ps5lm::kOwnFtpsrvPort);
    assert(own_srv.accepted_count() == 1);
    assert(user_srv.accepted_count() == 0);
    ftp.close();
}

void test_prefer_own_launches_2123_via_elfldr_before_2121() {
    MockFtpServer user_srv;
    MockFtpServer own_srv;
    assert(user_srv.start(ps5lm::kFtpsrvPort));

    int launch_calls    = 0;
    g_send_payload_hook = [&](const char * path, int port) {
        ++launch_calls;
        assert(std::strcmp(path, ps5lm::kOwnFtpsrvElf) == 0);
        assert(port == ps5lm::kElfLoaderPort);
        return own_srv.start(ps5lm::kOwnFtpsrvPort);
    };

    ps5lm::FtpWriter ftp;
    std::string      error;
    const bool       ok = ps5lm::connect_ftp_writer(ftp, error, /*prefer_own=*/true);
    assert(ok);
    assert(launch_calls == 1);
    assert(ftp.port() == ps5lm::kOwnFtpsrvPort);
    assert(own_srv.accepted_count() == 1);
    assert(user_srv.accepted_count() == 0);
    ftp.close();
}

void test_prefer_own_falls_back_to_2121_when_2123_unavailable() {
    MockFtpServer user_srv;
    assert(user_srv.start(ps5lm::kFtpsrvPort));

    int launch_calls    = 0;
    g_send_payload_hook = [&](const char *, int) {
        ++launch_calls;
        return false;
    };

    ps5lm::FtpWriter ftp;
    std::string      error;
    const bool       ok = ps5lm::connect_ftp_writer(ftp, error, /*prefer_own=*/true);
    assert(ok);
    assert(launch_calls == 1);
    assert(ftp.port() == ps5lm::kFtpsrvPort);
    assert(user_srv.accepted_count() == 1);
    ftp.close();
}

void test_prefer_own_reports_failure_when_neither_server_available() {
    int launch_calls    = 0;
    g_send_payload_hook = [&](const char *, int) {
        ++launch_calls;
        return false;
    };

    ps5lm::FtpWriter ftp;
    std::string      error;
    const bool       ok = ps5lm::connect_ftp_writer(ftp, error, /*prefer_own=*/true);
    assert(!ok);
    assert(launch_calls == 1);
    assert(error.find("2123") != std::string::npos);
    assert(error.find("2121") != std::string::npos);
}

void test_default_prefers_2121_over_2123() {
    MockFtpServer user_srv;
    MockFtpServer own_srv;
    assert(user_srv.start(ps5lm::kFtpsrvPort));
    assert(own_srv.start(ps5lm::kOwnFtpsrvPort));

    ps5lm::FtpWriter ftp;
    std::string      error;
    // Backward-compatible 2-argument call defaults to prefer_own = false.
    const bool ok = ps5lm::connect_ftp_writer(ftp, error);
    assert(ok);
    assert(ftp.port() == ps5lm::kFtpsrvPort);
    assert(user_srv.accepted_count() == 1);
    assert(own_srv.accepted_count() == 0);
    ftp.close();
}

void test_large_multichunk_stor_integrity() {
    char      tmp_path[] = "/tmp/ftp_writer_test_stor.XXXXXX";
    const int tmp_fd     = ::mkstemp(tmp_path);
    assert(tmp_fd >= 0);
    ::close(tmp_fd);

    MockFtpServer srv;
    assert(srv.start(0, tmp_path));

    // > 10 MiB payload sent across irregular chunk sizes (spanning 8 MiB boundary).
    const size_t         total_size = 10u * 1024u * 1024u + 13579u;
    std::vector<uint8_t> payload(total_size);
    for (size_t i = 0; i < total_size; ++i) {
        payload[i] = pattern_byte(i);
    }

    ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
    std::string      error;
    assert(ftp.begin(tmp_path, 0, error));

    const size_t chunk_sizes[] = { 17u * 1024u + 3u, 512u * 1024u, 3u * 1024u * 1024u + 11u, 4u * 1024u * 1024u,
                                   1024u * 1024u + 99u };
    size_t       sent          = 0;
    size_t       ci            = 0;
    while (sent < total_size) {
        const size_t step =
            std::min(chunk_sizes[ci % (sizeof(chunk_sizes) / sizeof(chunk_sizes[0]))], total_size - sent);
        assert(ftp.send(reinterpret_cast<const char *>(payload.data() + sent), step, error));
        sent += step;
        ++ci;
    }
    assert(ftp.end(error));

    // Verify full 10 MiB+ payload byte-for-byte first.
    {
        const std::vector<uint8_t> got_full = read_file_all(tmp_path);
        assert(got_full.size() == total_size);
        assert(std::memcmp(got_full.data(), payload.data(), total_size) == 0);
    }

    // Also verify REST + multi-chunk STOR overwrite of the tail.
    const size_t         rest_off  = 4u * 1024u * 1024u + 777u;
    const size_t         tail_size = 5u * 1024u * 1024u + 54321u;
    std::vector<uint8_t> tail(tail_size);
    for (size_t i = 0; i < tail_size; ++i) {
        tail[i] = static_cast<uint8_t>(pattern_byte(i + 0x12345u) ^ 0xA5u);
    }
    assert(ftp.begin(tmp_path, rest_off, error));
    size_t tail_sent = 0;
    while (tail_sent < tail_size) {
        const size_t step = std::min<size_t>(700u * 1024u + 19u, tail_size - tail_sent);
        assert(ftp.send(reinterpret_cast<const char *>(tail.data() + tail_sent), step, error));
        tail_sent += step;
    }
    assert(ftp.end(error));
    ftp.close();

    const std::vector<uint8_t> got = read_file_all(tmp_path);
    ::unlink(tmp_path);
    assert(got.size() == rest_off + tail_size);
    assert(std::memcmp(got.data(), payload.data(), rest_off) == 0);
    assert(std::memcmp(got.data() + rest_off, tail.data(), tail_size) == 0);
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
    test_line_break_refusal();
    run_isolated("prefer_own_picks_2123_over_2121", test_prefer_own_picks_2123_over_2121);
    run_isolated("prefer_own_launches_2123_via_elfldr_before_2121",
                 test_prefer_own_launches_2123_via_elfldr_before_2121);
    run_isolated("prefer_own_falls_back_to_2121_when_2123_unavailable",
                 test_prefer_own_falls_back_to_2121_when_2123_unavailable);
    run_isolated("prefer_own_reports_failure_when_neither_server_available",
                 test_prefer_own_reports_failure_when_neither_server_available);
    run_isolated("default_prefers_2121_over_2123", test_default_prefers_2121_over_2123);
    run_isolated("large_multichunk_stor_integrity", test_large_multichunk_stor_integrity);
    std::puts("ftp_writer_test: ok");
}
