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
#include <fcntl.h>
#include <netinet/tcp.h>
#include <sys/stat.h>
#include <netinet/in.h>
#include <signal.h>
#include <poll.h>
#include <sys/socket.h>
#include <chrono>
#include <thread>
#include <sys/time.h>
#include <sys/wait.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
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

int listen_loopback(uint16_t requested_port, uint16_t & actual_port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    const int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    set_sock_timeouts(fd, 15);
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
    ChildGuard child_guard;
    uint16_t   port       = 0;
    int        accept_rfd = -1;  // child writes 1 byte per accepted control connection
    int        ps5w_bad_port_once    = 0;
    bool       ps5w_close_after_tx   = false;
    bool       ps5w_drop_ctrl_after  = false;

    bool start(uint16_t requested_port, const std::string & capture_path = "", bool support_ps5w = false) {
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
        std::fflush(nullptr);
        const pid_t parent_pid = ::getpid();
        const pid_t child      = ::fork();
        if (child < 0) {
            ::close(ready_pipe[0]);
            ::close(ready_pipe[1]);
            ::close(accept_pipe[0]);
            ::close(accept_pipe[1]);
            return false;
        }
        if (child == 0) {
            arm_child_watchdog(parent_pid, 30);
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
                if (cfd >= 0) { set_sock_timeouts(cfd, 5); }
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
                int         tx_num   = 0;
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
                        if (dfd >= 0) { set_sock_timeouts(dfd, 5); }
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
                            if (ok) {
                                const long end_pos = std::ftell(fp);
                                std::fflush(fp);
                                if (end_pos >= 0 && ::ftruncate(fileno(fp), static_cast<off_t>(end_pos)) != 0) {
                                    ok = false;
                                }
                            }
                            std::fclose(fp);
                        }
                        ::close(dfd);
                        rest_off = 0;
                        send_str(cfd, ok ? "226 Data transfer complete\r\n" : "451 Write failed\r\n");
                    } else if (support_ps5w && line == "SITE PS5W") {
                        if (ps5w_bad_port_once > 0) {
                            const int bp = ps5w_bad_port_once;
                            ps5w_bad_port_once = 0;
                            send_str(cfd, "200 PS5W v1 port=" + std::to_string(bp) + "\r\n");
                            continue;
                        }
                        uint16_t s_port = 0;
                        const int slfd = listen_loopback(0, s_port);
                        if (slfd < 0) {
                            send_str(cfd, "425 Cannot open PS5W listener\r\n");
                            continue;
                        }
                        send_str(cfd, "200 PS5W v1 port=" + std::to_string(s_port) + "\r\n");
                        const int sfd = ::accept(slfd, nullptr, nullptr);
                        if (sfd >= 0) { set_sock_timeouts(sfd, 5); }
                        ::close(slfd);
                        if (sfd < 0) {
                            continue;
                        }
                        struct Ps5wReqHdr {
                            uint32_t magic;
                            uint8_t  ver;
                            uint8_t  op;
                            uint16_t flags;
                            uint32_t len1;
                            uint32_t len2;
                            uint64_t val64;
                        };
                        struct Ps5wRspHdr {
                            uint32_t magic;
                            int32_t  status;
                            uint64_t val64;
                        };
                        auto read_exact = [&](void * dst, size_t n) -> bool {
                            char * out = static_cast<char *>(dst);
                            size_t got = 0;
                            while (got < n) {
                                const ssize_t k = ::recv(sfd, out + got, n - got, 0);
                                if (k < 0 && errno == EINTR) continue;
                                if (k <= 0) return false;
                                got += static_cast<size_t>(k);
                            }
                            return true;
                        };
                        auto drain_err = [&]() {
                            ::shutdown(sfd, SHUT_WR);
                            char trash[4096];
                            for (int i = 0; i < 4; ++i) {
                                pollfd pfd{ sfd, POLLIN, 0 };
                                if (::poll(&pfd, 1, 10) <= 0) break;
                                if (::recv(sfd, trash, sizeof(trash), 0) <= 0) break;
                            }
                        };
                        FILE *      fp = nullptr;
                        std::string cur_path;
                        uint64_t    written      = 0;
                        uint64_t    tx_off_start = 0;
                        uint16_t    tx_flags     = 0;
                        bool        tx_open      = false;
                        int         tx_err       = 0;
                        bool        drop_ctrl    = false;
                        for (;;) {
                            Ps5wReqHdr hdr{};
                            if (!read_exact(&hdr, sizeof(hdr))) {
                                break;
                            }
                            if (hdr.magic != 0x57355350u || hdr.ver != 1) {
                                break;
                            }
                            if (hdr.op == 1) {  // BEGIN
                                std::string path(hdr.len1, '\0');
                                if (hdr.len1 > 0 && !read_exact(&path[0], hdr.len1)) break;
                                cur_path     = path;
                                written      = 0;
                                tx_off_start = hdr.val64;
                                tx_flags     = hdr.flags;
                                tx_err       = 0;
                                if (fp) std::fclose(fp);
                                fp = std::fopen(cur_path.c_str(), hdr.val64 == 0 && (hdr.flags & 1u) == 0 ? "wb" : "r+b");
                                if (!fp) {
                                    tx_err = errno;
                                    Ps5wRspHdr rsp{ 0x52355350u, tx_err, 0 };
                                    send_all_raw(sfd, reinterpret_cast<const char *>(&rsp), sizeof(rsp));
                                    drain_err();
                                    break;
                                }
                                tx_open = true;
                                if (hdr.val64 > 0) {
                                    std::fseek(fp, static_cast<long>(hdr.val64), SEEK_SET);
                                }
                            } else if (hdr.op == 2) {  // DATA
                                std::vector<char> buf(hdr.len1);
                                if (hdr.len1 > 0 && !read_exact(buf.data(), hdr.len1)) break;
                                if (fp && std::fwrite(buf.data(), 1, buf.size(), fp) != buf.size()) {
                                    tx_err = errno ? errno : EIO;
                                    Ps5wRspHdr rsp{ 0x52355350u, tx_err, 0 };
                                    send_all_raw(sfd, reinterpret_cast<const char *>(&rsp), sizeof(rsp));
                                    break;
                                }
                                written += hdr.len1;
                            } else if (hdr.op == 3) {  // END
                                int st = tx_err;
                                if (fp) {
                                    const long end_pos = std::ftell(fp);
                                    std::fflush(fp);
                                    if (st == 0 && hdr.val64 == 0 && end_pos >= 0 &&
                                        ::ftruncate(fileno(fp), static_cast<off_t>(end_pos)) != 0) {
                                        st = errno;
                                    }
                                    std::fclose(fp);
                                    fp = nullptr;
                                }
                                tx_open = false;
                                ++tx_num;
                                Ps5wRspHdr rsp{ 0x52355350u, st, written };
                                if (!send_all_raw(sfd, reinterpret_cast<const char *>(&rsp), sizeof(rsp))) break;
                                if (ps5w_close_after_tx && tx_num == 1) {
                                    if (ps5w_drop_ctrl_after) drop_ctrl = true;
                                    break;
                                }
                            } else if (hdr.op == 4) {  // ABORT
                                if (fp) {
                                    std::fclose(fp);
                                    fp = nullptr;
                                }
                                if (tx_open && tx_off_start == 0 && !(tx_flags & 1u) && !cur_path.empty()) {
                                    ::unlink(cur_path.c_str());
                                }
                                tx_open = false;
                                Ps5wRspHdr rsp{ 0x52355350u, 0, 0 };
                                if (!send_all_raw(sfd, reinterpret_cast<const char *>(&rsp), sizeof(rsp))) break;
                            } else if (hdr.op == 5) {  // RENAME
                                std::string from(hdr.len1, '\0'), to(hdr.len2, '\0');
                                if ((hdr.len1 > 0 && !read_exact(&from[0], hdr.len1)) ||
                                    (hdr.len2 > 0 && !read_exact(&to[0], hdr.len2))) break;
                                int st = ::rename(from.c_str(), to.c_str()) == 0 ? 0 : errno;
                                Ps5wRspHdr rsp{ 0x52355350u, st, 0 };
                                if (!send_all_raw(sfd, reinterpret_cast<const char *>(&rsp), sizeof(rsp))) break;
                            } else if (hdr.op == 6) {  // SIZE
                                std::string path(hdr.len1, '\0');
                                if (hdr.len1 > 0 && !read_exact(&path[0], hdr.len1)) break;
                                struct stat st{};
                                int         err = ::stat(path.c_str(), &st) == 0 ? 0 : errno;
                                if (err == 0 && !S_ISREG(st.st_mode)) {
                                    err = EINVAL;
                                }
                                Ps5wRspHdr rsp{ 0x52355350u, err, err == 0 ? static_cast<uint64_t>(st.st_size) : 0 };
                                if (!send_all_raw(sfd, reinterpret_cast<const char *>(&rsp), sizeof(rsp))) break;
                            } else {
                                break;
                            }
                        }
                        if (fp) std::fclose(fp);
                        if (tx_open && tx_off_start == 0 && !(tx_flags & 1u) && !cur_path.empty()) {
                            ::unlink(cur_path.c_str());
                        }
                        ::close(sfd);
                        if (drop_ctrl) {
                            break;
                        }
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
        child_guard.pid = child;
        if (n != static_cast<ssize_t>(sizeof(bound_port)) || bound_port == 0) {
            ::close(accept_pipe[0]);
            stop();
            return false;
        }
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
        child_guard.kill_and_reap(SIGKILL);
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
    const pid_t parent_pid = ::getpid();
    const pid_t child      = ::fork();
    assert(child >= 0);
    if (child == 0) {
        arm_child_watchdog(parent_pid, 30);
        fn();
        ::_exit(0);
    }
    ChildGuard child_guard(child);
    const int  status = child_guard.wait_reap();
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

void test_try_own_ftpsrv_retries_after_send_payload_failure() {
    MockFtpServer own_srv;
    int launch_calls    = 0;
    g_send_payload_hook = [&](const char * path, int port) {
        ++launch_calls;
        assert(std::strcmp(path, ps5lm::kOwnFtpsrvElf) == 0);
        assert(port == ps5lm::kElfLoaderPort);
        if (launch_calls == 1) {
            return false;  // Simulate elfldr not ready yet on first attempt.
        }
        return own_srv.start(ps5lm::kOwnFtpsrvPort);
    };

    ps5lm::FtpWriter ftp1;
    std::string      error1;
    assert(!ps5lm::connect_ftp_writer(ftp1, error1, /*prefer_own=*/true));
    assert(launch_calls == 1);

    ps5lm::FtpWriter ftp2;
    std::string      error2;
    assert(ps5lm::connect_ftp_writer(ftp2, error2, /*prefer_own=*/true));
    assert(launch_calls == 2);
    assert(ftp2.port() == ps5lm::kOwnFtpsrvPort);
    ftp2.close();
}

void test_abort_sends_rst_on_data_socket() {
    char      tmp_path[] = "/tmp/ftp_writer_test_abort.XXXXXX";
    const int tmp_fd     = ::mkstemp(tmp_path);
    assert(tmp_fd >= 0);
    ::close(tmp_fd);

    MockFtpServer srv;
    assert(srv.start(0, tmp_path, /*support_ps5w=*/false));

    ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
    std::string      error;
    assert(ftp.begin(tmp_path, 0, error));
    std::vector<char> dead_data(128u * 1024u, 'Z');
    assert(ftp.send(dead_data.data(), dead_data.size(), error));
    ftp.abort();

    // Server remains healthy for a fresh connection after RST abort.
    std::string ok_data = "fresh-after-abort";
    assert(ftp.write_at(tmp_path, 0, ok_data.data(), ok_data.size(), error));
    ftp.close();
    const std::vector<uint8_t> got = read_file_all(tmp_path);
    ::unlink(tmp_path);
    assert(got.size() == ok_data.size());
    assert(std::memcmp(got.data(), ok_data.data(), ok_data.size()) == 0);
}

void test_ps5w_falls_back_to_ftp_when_502() {
    char      tmp_path[] = "/tmp/ftp_writer_test_502.XXXXXX";
    const int tmp_fd     = ::mkstemp(tmp_path);
    assert(tmp_fd >= 0);
    ::close(tmp_fd);

    MockFtpServer srv;
    assert(srv.start(0, tmp_path, /*support_ps5w=*/false));

    ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
    ftp.enable_fast_stream(true);
    std::string error;
    const std::string payload = "fallback-on-502-payload";
    assert(ftp.write_at(tmp_path, 0, payload.data(), payload.size(), error));
    ftp.close();
    const std::vector<uint8_t> got = read_file_all(tmp_path);
    ::unlink(tmp_path);
    assert(got.size() == payload.size());
    assert(std::memcmp(got.data(), payload.data(), payload.size()) == 0);
}

void test_ps5w_persistent_stream_and_abort() {
    char      tmp_path[] = "/tmp/ftp_writer_test_ps5w.XXXXXX";
    const int tmp_fd     = ::mkstemp(tmp_path);
    assert(tmp_fd >= 0);
    ::close(tmp_fd);
    const std::string part_path  = std::string(tmp_path) + ".part";
    const std::string final_path = std::string(tmp_path) + ".final";
    ::unlink(tmp_path);

    MockFtpServer srv;
    assert(srv.start(0, "", /*support_ps5w=*/true));

    ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
    ftp.enable_fast_stream(true);
    std::string error;

    // 1. Multi-chunk write > 5 MiB over persistent PS5W stream.
    const size_t         sz1 = 5u * 1024u * 1024u + 12345u;
    std::vector<uint8_t> p1(sz1);
    for (size_t i = 0; i < sz1; ++i) p1[i] = pattern_byte(i);
    assert(ftp.begin(part_path, 0, error));
    for (size_t off = 0; off < sz1;) {
        const size_t step = std::min<size_t>(1024u * 1024u + 77u, sz1 - off);
        assert(ftp.send(reinterpret_cast<const char *>(p1.data() + off), step, error));
        off += step;
    }
    assert(ftp.end(error));
    assert(ftp.rename(part_path, final_path, error));
    uint64_t got_sz = 0;
    assert(ftp.size(final_path, got_sz, error));
    assert(got_sz == sz1);

    // 2. Abort mid-transfer MUST send RST quickly (< 10 ms), serialize cleanup via ctrl_, and unlink part_path.
    assert(ftp.begin(part_path, 0, error));
    assert(ftp.send("aborted-bytes", 13, error));
    ftp.abort();
    uint64_t aborted_sz = 0;
    assert(!ftp.size(part_path, aborted_sz, error));
    struct stat st{};
    assert(::stat(part_path.c_str(), &st) != 0);

    // 3. Subsequent transfer + REST overwrite MUST reuse the same 1 control/stream session.
    assert(ftp.write_at(final_path, 4096, "PATCHED", 7, error));
    assert(srv.accepted_count() == 1);
    ftp.close();

    const std::vector<uint8_t> got = read_file_all(final_path.c_str());
    ::unlink(final_path.c_str());
    assert(got.size() == 4096u + 7u);
    assert(std::memcmp(got.data(), p1.data(), 4096) == 0);
    assert(std::memcmp(got.data() + 4096, "PATCHED", 7) == 0);
}

void test_ps5w_abort_nonzero_and_reestablish() {
    char      tmp_path[] = "/tmp/ftp_writer_test_ps5w_rec.XXXXXX";
    const int tmp_fd     = ::mkstemp(tmp_path);
    assert(tmp_fd >= 0);
    ::close(tmp_fd);
    const std::string good_path = std::string(tmp_path) + ".good";
    ::unlink(tmp_path);

    MockFtpServer srv;
    assert(srv.start(0, "", /*support_ps5w=*/true));

    ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
    ftp.enable_fast_stream(true);
    std::string error;

    // 1. Establish PS5W with a valid transfer first.
    assert(ftp.write_at(good_path, 0, "init", 4, error));
    assert(ftp.fast_stream_active());

    // 2. Trigger server-side OP_BEGIN ENOENT (server replies with non-zero status and closes PS5W).
    //    Calling abort() MUST notice rsp.status != 0 and close the dead ps5w_fd_ instead of keeping it open.
    assert(ftp.begin("/tmp/ps5lm_definitely_missing_dir_999999/bad.bin", 0, error));
    ftp.abort();
    assert(!ftp.fast_stream_active());

    // 3. Without calling close(), the next valid transfer on the SAME FtpWriter MUST automatically
    //    re-establish SITE PS5W on the live ctrl_ socket (not permanently degrade to legacy STOR).
    error.clear();
    assert(ftp.write_at(good_path, 0, "recovered-ps5w", 14, error));
    assert(ftp.fast_stream_active());
    assert(srv.accepted_count() == 1);

    // 4. Empty path on rename/size in PS5W mode fails cleanly without hanging or breaking the stream.
    uint64_t sz = 0;
    error.clear();
    assert(!ftp.size("", sz, error));
    error.clear();
    assert(!ftp.rename("", good_path, error));
    assert(ftp.fast_stream_active());

    ftp.close();
    const std::vector<uint8_t> got = read_file_all(good_path.c_str());
    ::unlink(good_path.c_str());
    assert(got.size() == 14 && std::memcmp(got.data(), "recovered-ps5w", 14) == 0);
}

void test_ps5w_size_dir_zero_abort_and_set_port() {
    char dir_tmpl[] = "/tmp/ftp_writer_test_dir.XXXXXX";
    char * dir_c    = ::mkdtemp(dir_tmpl);
    assert(dir_c != nullptr);
    const std::string dir_path(dir_c);
    const std::string part_path  = dir_path + "/zero.part";
    const std::string final_path = dir_path + "/ok.bin";

    MockFtpServer srv1;
    MockFtpServer srv2;
    assert(srv1.start(0, "", /*support_ps5w=*/true));
    assert(srv2.start(0, "", /*support_ps5w=*/true));

    ps5lm::FtpWriter ftp("127.0.0.1", srv1.port);
    ftp.enable_fast_stream(true);
    std::string error;

    // 1. Coalesced small write_at establishes PS5W.
    assert(ftp.write_at(final_path, 0, "abc", 3, error));
    assert(ftp.fast_stream_active());

    // 2. size() on directory returns EINVAL with val64=0 -> MUST keep PS5W open.
    uint64_t sz = 0;
    error.clear();
    assert(!ftp.size(dir_path, sz, error));
    assert(ftp.fast_stream_active());

    // 3. 0-byte abort sends graceful OP_ABORT -> keeps PS5W open and unlinks part_path.
    assert(ftp.begin(part_path, 0, error));
    ftp.abort();
    assert(ftp.fast_stream_active());
    struct stat st{};
    assert(::stat(part_path.c_str(), &st) != 0);

    // 4. set_port() to different port MUST disconnect old ctrl_ + ps5w_fd_.
    ftp.set_port(srv2.port);
    assert(!ftp.is_connected());
    assert(!ftp.fast_stream_active());
    assert(ftp.write_at(final_path, 0, "srv2", 4, error));
    assert(ftp.fast_stream_active());
    ftp.close();

    const auto got = read_file_all(final_path.c_str());
    assert(got.size() == 4 && std::memcmp(got.data(), "srv2", 4) == 0);
    ::unlink(final_path.c_str());
    ::rmdir(dir_path.c_str());
}

void test_ps5w_dial_failure_and_stale_recovery() {
    char      tmp_path[] = "/tmp/ftp_writer_test_stale.XXXXXX";
    const int tmp_fd     = ::mkstemp(tmp_path);
    assert(tmp_fd >= 0);
    ::close(tmp_fd);
    ::unlink(tmp_path);

    // Pick a closed port for simulated stream dial failure.
    uint16_t dead_port = 0;
    {
        const int lfd = listen_loopback(0, dead_port);
        assert(lfd >= 0);
        ::close(lfd);
    }

    // 1. Dial failure after 200 PS5W must close() cleanly and NOT latch ps5w_unsupported_.
    {
        MockFtpServer srv;
        srv.ps5w_bad_port_once = dead_port;
        assert(srv.start(0, "", /*support_ps5w=*/true));
        ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
        ftp.enable_fast_stream(true);
        std::string error;
        assert(!ftp.write_at(tmp_path, 0, "fail", 4, error));
        assert(!ftp.is_connected());
        assert(ftp.write_at(tmp_path, 0, "recovered", 9, error));
        assert(ftp.fast_stream_active());
        ftp.close();
        const auto got = read_file_all(tmp_path);
        ::unlink(tmp_path);
        assert(got.size() == 9 && std::memcmp(got.data(), "recovered", 9) == 0);
    }

    // 2. Idle FIN on ps5w_fd_ alone auto-recovers on same ctrl_ (accepted_count == 1).
    {
        MockFtpServer srv;
        srv.ps5w_close_after_tx = true;
        assert(srv.start(0, "", /*support_ps5w=*/true));
        ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
        ftp.enable_fast_stream(true);
        std::string error;
        assert(ftp.write_at(tmp_path, 0, "one", 3, error));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        assert(ftp.write_at(tmp_path, 0, "two", 3, error));
        assert(ftp.fast_stream_active());
        assert(srv.accepted_count() == 1);
        ftp.close();
        ::unlink(tmp_path);
    }

    // 3. Idle FIN on BOTH ps5w_fd_ and ctrl_ auto-recovers via reconnect.
    {
        MockFtpServer srv;
        srv.ps5w_close_after_tx  = true;
        srv.ps5w_drop_ctrl_after = true;
        assert(srv.start(0, "", /*support_ps5w=*/true));
        ps5lm::FtpWriter ftp("127.0.0.1", srv.port);
        ftp.enable_fast_stream(true);
        std::string error;
        assert(ftp.write_at(tmp_path, 0, "one", 3, error));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        assert(ftp.write_at(tmp_path, 0, "reconn", 6, error));
        assert(ftp.fast_stream_active());
        assert(srv.accepted_count() == 2);
        ftp.close();
        const auto got = read_file_all(tmp_path);
        ::unlink(tmp_path);
        assert(got.size() == 6 && std::memcmp(got.data(), "reconn", 6) == 0);
    }
}

void test_try_own_ftpsrv_cooldown_after_repeated_failures() {
    int launch_calls    = 0;
    g_send_payload_hook = [&](const char *, int) {
        ++launch_calls;
        return false;
    };
    ps5lm::FtpWriter f1, f2, f3;
    std::string      e1, e2, e3;
    assert(!ps5lm::connect_ftp_writer(f1, e1, /*prefer_own=*/true));
    assert(launch_calls == 1);
    assert(!ps5lm::connect_ftp_writer(f2, e2, /*prefer_own=*/true));
    assert(launch_calls == 2);
    assert(!ps5lm::connect_ftp_writer(f3, e3, /*prefer_own=*/true));
    assert(launch_calls == 2);
    assert(e3.find("cooldown") != std::string::npos);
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
    run_isolated("try_own_ftpsrv_retries_after_send_payload_failure",
                 test_try_own_ftpsrv_retries_after_send_payload_failure);
    run_isolated("abort_sends_rst_on_data_socket", test_abort_sends_rst_on_data_socket);
    run_isolated("ps5w_falls_back_to_ftp_when_502", test_ps5w_falls_back_to_ftp_when_502);
    run_isolated("ps5w_persistent_stream_and_abort", test_ps5w_persistent_stream_and_abort);
    run_isolated("ps5w_abort_nonzero_and_reestablish", test_ps5w_abort_nonzero_and_reestablish);
    run_isolated("ps5w_size_dir_zero_abort_and_set_port", test_ps5w_size_dir_zero_abort_and_set_port);
    run_isolated("ps5w_dial_failure_and_stale_recovery", test_ps5w_dial_failure_and_stale_recovery);
    run_isolated("try_own_ftpsrv_cooldown_after_repeated_failures",
                 test_try_own_ftpsrv_cooldown_after_repeated_failures);
    std::puts("ftp_writer_test: ok");
}
