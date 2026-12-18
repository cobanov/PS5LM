// Host TDD test for ps5/app/prompt_cache_writer.cpp (3-channel concurrent FTP writer).
// Build & run on host Linux:
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Dconnect_ftp_writer=real_connect_ftp_writer -c ps5/app/ftp_writer.cpp -o /tmp/ftp_w.o
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread ps5/app/prompt_cache_writer_test.cpp ps5/app/prompt_cache_writer.cpp /tmp/ftp_w.o -o /tmp/pcw_test
//   /tmp/pcw_test
//
// SPDX-License-Identifier: GPL-3.0-or-later
#include "ftp_writer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

extern "C" int ps5lm_prompt_cache_write(int op, const char * path, const void * data, size_t size);
extern "C" int ps5lm_prompt_cache_write_ex(int channel, int op, const char * path, const void * data, size_t size);

namespace {

// Minimal multi-connection loopback FTP server supporting USER/PASS/TYPE/EPSV/PASV/REST/STOR/QUIT.
class MockFtpServer {
public:
    MockFtpServer() = default;
    ~MockFtpServer() { stop(); }

    bool start() {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) {
            return false;
        }
        int one = 1;
        setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in sa{};
        sa.sin_family      = AF_INET;
        sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        sa.sin_port        = 0;
        if (::bind(listen_fd_, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) != 0) {
            return false;
        }
        socklen_t sl = sizeof(sa);
        if (::getsockname(listen_fd_, reinterpret_cast<sockaddr *>(&sa), &sl) != 0) {
            return false;
        }
        port_ = ntohs(sa.sin_port);
        if (::listen(listen_fd_, 8) != 0) {
            return false;
        }
        running_.store(true);
        accept_thread_ = std::thread([this]() { accept_loop(); });
        return true;
    }

    void stop() {
        if (!running_.exchange(false)) {
            return;
        }
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
        }
        if (accept_thread_.joinable()) {
            accept_thread_.join();
        }
        if (listen_fd_ >= 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lock(clients_mu_);
            for (int fd : client_fds_) {
                ::shutdown(fd, SHUT_RDWR);
            }
            to_join.swap(client_threads_);
        }
        for (auto & t : to_join) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    int port() const { return port_; }

    void set_require_parallel(int count) {
        std::lock_guard<std::mutex> lock(sync_mu_);
        require_parallel_ = count;
        in_stor_          = 0;
        max_parallel_     = 0;
        parallel_met_     = false;
    }

    int max_parallel() {
        std::lock_guard<std::mutex> lock(sync_mu_);
        return max_parallel_;
    }

    void set_fail_path(const std::string & path, const std::string & reply_line) {
        std::lock_guard<std::mutex> lock(store_mu_);
        fail_path_  = path;
        fail_reply_ = reply_line;
    }

    std::string file_bytes(const std::string & path) {
        std::lock_guard<std::mutex> lock(store_mu_);
        auto it = files_.find(path);
        return it == files_.end() ? std::string{} : it->second;
    }

    bool has_file(const std::string & path) {
        std::lock_guard<std::mutex> lock(store_mu_);
        return files_.count(path) > 0;
    }

private:
    static void tune_socket(int fd) {
        if (fd < 0) {
            return;
        }
#ifdef SO_NOSIGPIPE
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        timeval tv{ 5, 0 };
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }

    static bool send_str(int fd, const std::string & s) {
#ifdef MSG_NOSIGNAL
        constexpr int kSendFlags = MSG_NOSIGNAL;
#else
        constexpr int kSendFlags = 0;
#endif
        const char * p = s.data();
        size_t left = s.size();
        while (left > 0) {
            ssize_t n = ::send(fd, p, left, kSendFlags);
            if (n <= 0) {
                return false;
            }
            p += n;
            left -= static_cast<size_t>(n);
        }
        return true;
    }

    static bool recv_line(int fd, std::string & out) {
        out.clear();
        char c = 0;
        while (true) {
            ssize_t n = ::recv(fd, &c, 1, 0);
            if (n <= 0) {
                return false;
            }
            if (c == '\n') {
                if (!out.empty() && out.back() == '\r') {
                    out.pop_back();
                }
                return true;
            }
            out.push_back(c);
        }
    }

    void accept_loop() {
        while (running_.load()) {
            int cfd = ::accept(listen_fd_, nullptr, nullptr);
            if (cfd < 0) {
                break;
            }
            tune_socket(cfd);
            std::lock_guard<std::mutex> lock(clients_mu_);
            client_fds_.push_back(cfd);
            client_threads_.emplace_back([this, cfd]() { handle_client(cfd); });
        }
    }

    void handle_client(int cfd) {
        send_str(cfd, "220 mock-ftpsrv ready\r\n");
        int data_listen = -1;
        std::string line;
        while (recv_line(cfd, line)) {
            if (line.rfind("USER ", 0) == 0) {
                send_str(cfd, "331 ok\r\n");
            } else if (line.rfind("PASS ", 0) == 0) {
                send_str(cfd, "230 logged in\r\n");
            } else if (line.rfind("TYPE ", 0) == 0) {
                send_str(cfd, "200 binary\r\n");
            } else if (line.rfind("REST ", 0) == 0) {
                send_str(cfd, "350 rest ok\r\n");
            } else if (line == "EPSV") {
                if (data_listen >= 0) {
                    ::close(data_listen);
                }
                data_listen = ::socket(AF_INET, SOCK_STREAM, 0);
                sockaddr_in dsa{};
                dsa.sin_family      = AF_INET;
                dsa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                dsa.sin_port        = 0;
                ::bind(data_listen, reinterpret_cast<sockaddr *>(&dsa), sizeof(dsa));
                socklen_t sl = sizeof(dsa);
                ::getsockname(data_listen, reinterpret_cast<sockaddr *>(&dsa), &sl);
                ::listen(data_listen, 2);
                const int dport = ntohs(dsa.sin_port);
                send_str(cfd, "229 Entering Extended Passive Mode (|||" + std::to_string(dport) + "|)\r\n");
            } else if (line.rfind("STOR ", 0) == 0) {
                const std::string path = line.substr(5);
                std::string fail_reply;
                {
                    std::lock_guard<std::mutex> lock(store_mu_);
                    if (path == fail_path_) {
                        fail_reply = fail_reply_;
                    }
                }
                if (data_listen < 0) {
                    send_str(cfd, "425 no passive socket\r\n");
                    continue;
                }
                send_str(cfd, "150 Opening data connection\r\n");
                int dfd = ::accept(data_listen, nullptr, nullptr);
                ::close(data_listen);
                data_listen = -1;
                tune_socket(dfd);
                if (dfd < 0) {
                    send_str(cfd, "425 accept failed\r\n");
                    continue;
                }

                // Parallel overlap synchronization for concurrency test.
                {
                    std::unique_lock<std::mutex> lock(sync_mu_);
                    ++in_stor_;
                    if (in_stor_ > max_parallel_) {
                        max_parallel_ = in_stor_;
                    }
                    if (require_parallel_ > 1) {
                        if (in_stor_ >= require_parallel_) {
                            parallel_met_ = true;
                            sync_cv_.notify_all();
                        } else {
                            sync_cv_.wait_for(lock, std::chrono::seconds(3), [&]() { return parallel_met_; });
                        }
                    }
                }

                std::string data;
                char buf[16384];
                while (true) {
                    ssize_t n = ::recv(dfd, buf, sizeof(buf), 0);
                    if (n <= 0) {
                        break;
                    }
                    data.append(buf, static_cast<size_t>(n));
                }
                ::close(dfd);

                {
                    std::lock_guard<std::mutex> lock(sync_mu_);
                    --in_stor_;
                }

                if (!fail_reply.empty()) {
                    send_str(cfd, fail_reply + "\r\n");
                } else {
                    {
                        std::lock_guard<std::mutex> lock(store_mu_);
                        files_[path] = std::move(data);
                    }
                    send_str(cfd, "226 Transfer complete\r\n");
                }
            } else if (line == "QUIT") {
                send_str(cfd, "221 bye\r\n");
                break;
            } else {
                send_str(cfd, "502 unsupported\r\n");
            }
        }
        if (data_listen >= 0) {
            ::close(data_listen);
        }
        ::close(cfd);
    }

    int listen_fd_ = -1;
    int port_      = 0;
    std::atomic<bool> running_{ false };
    std::thread accept_thread_;

    std::mutex clients_mu_;
    std::vector<int> client_fds_;
    std::vector<std::thread> client_threads_;

    std::mutex store_mu_;
    std::map<std::string, std::string> files_;
    std::string fail_path_;
    std::string fail_reply_;

    std::mutex sync_mu_;
    std::condition_variable sync_cv_;
    int  require_parallel_ = 0;
    int  in_stor_          = 0;
    int  max_parallel_     = 0;
    bool parallel_met_     = false;
};

std::atomic<int>  g_mock_port{ 0 };
std::atomic<bool> g_mock_available{ true };

}  // namespace

namespace {
std::atomic<int> g_connect_calls{ 0 };
std::atomic<bool> g_last_prefer_own{ false };

bool mock_connect(ps5lm::FtpWriter & ftp, std::string & error, bool prefer_own) {
    g_connect_calls.fetch_add(1);
    g_last_prefer_own.store(prefer_own);
    if (!g_mock_available.load()) {
        error = "mock ftpsrv disabled";
        return false;
    }
    ftp.set_port(g_mock_port.load());
    ftp.enable_fast_stream(prefer_own);
    return ftp.connect(error);
}
}  // namespace

namespace ps5lm {

bool send_payload(const char *, int) {
    return false;
}

// Test hook replacing connect_ftp_writer (default prefer_own=false comes from ftp_writer.hpp).
bool connect_ftp_writer(FtpWriter & ftp, std::string & error, bool prefer_own) {
    return mock_connect(ftp, error, prefer_own);
}

}  // namespace ps5lm

int main() {
    ::alarm(45);
    MockFtpServer server;
    assert(server.start());
    g_mock_port.store(server.port());

    // 1. Out-of-range channel indices (valid: 0, 1, 2) and null/empty paths must fail safely with 0.
    assert(ps5lm_prompt_cache_write_ex(-1, 0, "/tmp/a", nullptr, 0) == 0);
    assert(ps5lm_prompt_cache_write_ex(3, 0, "/tmp/a", nullptr, 0) == 0);
    assert(ps5lm_prompt_cache_write_ex(99, 1, "/tmp/a", "x", 1) == 0);
    assert(ps5lm_prompt_cache_write_ex(0, 0, nullptr, nullptr, 0) == 0);
    assert(ps5lm_prompt_cache_write_ex(0, 0, "", nullptr, 0) == 0);

    // 2. When no ftpsrv is available, op=0 returns -1 (POSIX fallback signal).
    g_mock_available.store(false);
    assert(ps5lm_prompt_cache_write_ex(0, 0, "/cache/fallback.seq", nullptr, 0) == -1);
    assert(ps5lm_prompt_cache_write_ex(1, 0, "/cache/fallback.chk", nullptr, 0) == -1);
    assert(ps5lm_prompt_cache_write_ex(2, 0, "/cache/fallback.presave", nullptr, 0) == -1);
    g_mock_available.store(true);

    // 3. Legacy single-channel ps5lm_prompt_cache_write forwards to channel 0 cleanly.
    {
        const std::string payload = "legacy-channel-0-payload-0123456789";
        assert(ps5lm_prompt_cache_write(0, "/cache/legacy.seq", nullptr, 0) == 1);
        assert(ps5lm_prompt_cache_write(1, "/cache/legacy.seq", payload.data(), 10) == 1);
        assert(ps5lm_prompt_cache_write(1, "/cache/legacy.seq", payload.data() + 10, payload.size() - 10) == 1);
        assert(ps5lm_prompt_cache_write(2, "/cache/legacy.seq", nullptr, 0) == 1);
        assert(server.file_bytes("/cache/legacy.seq") == payload);
    }

    // 4. True 3-channel concurrency: ch0 (.seq), ch1 (.chk), and ch2 (.presave) stream
    //    simultaneously over three independent FtpWriter connections. Mock server enforces overlap.
    {
        std::string seq_data(2u << 20, '\0');
        std::string chk_data(1u << 20, '\0');
        std::string pre_data(768u << 10, '\0');
        for (size_t i = 0; i < seq_data.size(); ++i) {
            seq_data[i] = static_cast<char>((i * 131u + 7u) & 0xFFu);
        }
        for (size_t i = 0; i < chk_data.size(); ++i) {
            chk_data[i] = static_cast<char>((i * 197u + 3u) & 0xFFu);
        }
        for (size_t i = 0; i < pre_data.size(); ++i) {
            pre_data[i] = static_cast<char>((i * 223u + 11u) & 0xFFu);
        }

        server.set_require_parallel(3);
        std::atomic<bool> ok0{ false }, ok1{ false }, ok2{ false };

        std::thread t0([&]() {
            bool ok = (ps5lm_prompt_cache_write_ex(0, 0, "/cache/par.seq", nullptr, 0) == 1);
            for (size_t off = 0; ok && off < seq_data.size(); off += 65536) {
                const size_t n = std::min<size_t>(65536, seq_data.size() - off);
                ok = (ps5lm_prompt_cache_write_ex(0, 1, "/cache/par.seq", seq_data.data() + off, n) == 1);
            }
            ok = ok && (ps5lm_prompt_cache_write_ex(0, 2, "/cache/par.seq", nullptr, 0) == 1);
            ok0.store(ok);
        });

        std::thread t1([&]() {
            bool ok = (ps5lm_prompt_cache_write_ex(1, 0, "/cache/par.chk", nullptr, 0) == 1);
            for (size_t off = 0; ok && off < chk_data.size(); off += 65536) {
                const size_t n = std::min<size_t>(65536, chk_data.size() - off);
                ok = (ps5lm_prompt_cache_write_ex(1, 1, "/cache/par.chk", chk_data.data() + off, n) == 1);
            }
            ok = ok && (ps5lm_prompt_cache_write_ex(1, 2, "/cache/par.chk", nullptr, 0) == 1);
            ok1.store(ok);
        });

        std::thread t2([&]() {
            bool ok = (ps5lm_prompt_cache_write_ex(2, 0, "/cache/par.presave", nullptr, 0) == 1);
            for (size_t off = 0; ok && off < pre_data.size(); off += 65536) {
                const size_t n = std::min<size_t>(65536, pre_data.size() - off);
                ok = (ps5lm_prompt_cache_write_ex(2, 1, "/cache/par.presave", pre_data.data() + off, n) == 1);
            }
            ok = ok && (ps5lm_prompt_cache_write_ex(2, 2, "/cache/par.presave", nullptr, 0) == 1);
            ok2.store(ok);
        });

        t0.join();
        t1.join();
        t2.join();
        assert(ok0.load() && ok1.load() && ok2.load());
        assert(server.max_parallel() == 3);
        assert(server.file_bytes("/cache/par.seq") == seq_data);
        assert(server.file_bytes("/cache/par.chk") == chk_data);
        assert(server.file_bytes("/cache/par.presave") == pre_data);
        server.set_require_parallel(0);
    }

    // 5. Aborting channel 1 mid-transfer must NOT disturb an active transfer on channel 0.
    {
        assert(ps5lm_prompt_cache_write_ex(0, 0, "/cache/ch0_keep.seq", nullptr, 0) == 1);
        assert(ps5lm_prompt_cache_write_ex(0, 1, "/cache/ch0_keep.seq", "hello-", 6) == 1);

        assert(ps5lm_prompt_cache_write_ex(1, 0, "/cache/ch1_abort.chk", nullptr, 0) == 1);
        assert(ps5lm_prompt_cache_write_ex(1, 1, "/cache/ch1_abort.chk", "partial", 7) == 1);
        assert(ps5lm_prompt_cache_write_ex(1, 3, "/cache/ch1_abort.chk", nullptr, 0) == 1);

        assert(ps5lm_prompt_cache_write_ex(0, 1, "/cache/ch0_keep.seq", "world", 5) == 1);
        assert(ps5lm_prompt_cache_write_ex(0, 2, "/cache/ch0_keep.seq", nullptr, 0) == 1);
        assert(server.file_bytes("/cache/ch0_keep.seq") == "hello-world");
    }

    // 6. Server 552 disk-full error on op=2 returns 0, drops connection, and recovers on next write.
    {
        server.set_fail_path("/cache/full.chk", "552 No space left on device");
        assert(ps5lm_prompt_cache_write_ex(1, 0, "/cache/full.chk", nullptr, 0) == 1);
        assert(ps5lm_prompt_cache_write_ex(1, 1, "/cache/full.chk", "abc", 3) == 1);
        assert(ps5lm_prompt_cache_write_ex(1, 2, "/cache/full.chk", nullptr, 0) == 0);
        assert(!server.has_file("/cache/full.chk"));

        server.set_fail_path("", "");
        assert(ps5lm_prompt_cache_write_ex(1, 0, "/cache/recovered.chk", nullptr, 0) == 1);
        assert(ps5lm_prompt_cache_write_ex(1, 1, "/cache/recovered.chk", "recovered", 9) == 1);
        assert(ps5lm_prompt_cache_write_ex(1, 2, "/cache/recovered.chk", nullptr, 0) == 1);
        assert(server.file_bytes("/cache/recovered.chk") == "recovered");
    }

    // 6b. Channel contention returns -1 (POSIX fallback) after bounded 50 ms wait without
    //     clobbering or deadlocking the owner's in-flight transfer.
    {
        assert(ps5lm_prompt_cache_write_ex(2, 0, "/cache/owner.seq", nullptr, 0) == 1);
        assert(ps5lm_prompt_cache_write_ex(2, 1, "/cache/owner.seq", "head-", 5) == 1);

        std::atomic<int> contender_r{ -99 };
        std::atomic<int> contender_send_r{ -99 };
        std::atomic<int> contender_abort_r{ -99 };
        std::thread contender([&]() {
            contender_r.store(ps5lm_prompt_cache_write_ex(2, 0, "/cache/contender.seq", nullptr, 0));
            contender_send_r.store(ps5lm_prompt_cache_write_ex(2, 1, "/cache/contender.seq", "bad", 3));
            contender_abort_r.store(ps5lm_prompt_cache_write_ex(2, 3, "/cache/contender.seq", nullptr, 0));
        });
        contender.join();
        assert(contender_r.load() == -1);
        assert(contender_send_r.load() == 0);
        assert(contender_abort_r.load() == 0);

        assert(ps5lm_prompt_cache_write_ex(2, 1, "/cache/owner.seq", "tail", 4) == 1);
        assert(ps5lm_prompt_cache_write_ex(2, 2, "/cache/owner.seq", nullptr, 0) == 1);
        assert(server.file_bytes("/cache/owner.seq") == "head-tail");
        assert(!server.has_file("/cache/contender.seq"));

        // Once owner finishes, the next request immediately reuses channel 2 cleanly.
        assert(ps5lm_prompt_cache_write_ex(2, 0, "/cache/after_owner.seq", nullptr, 0) == 1);
        assert(ps5lm_prompt_cache_write_ex(2, 1, "/cache/after_owner.seq", "ok", 2) == 1);
        assert(ps5lm_prompt_cache_write_ex(2, 2, "/cache/after_owner.seq", nullptr, 0) == 1);
        assert(server.file_bytes("/cache/after_owner.seq") == "ok");
    }

    // Cleanly drop connections before stopping mock server.
    assert(ps5lm_prompt_cache_write_ex(0, 3, nullptr, nullptr, 0) == 1);
    assert(ps5lm_prompt_cache_write_ex(1, 3, nullptr, nullptr, 0) == 1);
    assert(ps5lm_prompt_cache_write_ex(2, 3, nullptr, nullptr, 0) == 1);

    // 7. Sandbox /download0 and /mnt/sandbox paths must return -1 immediately without dialing ftpsrv.
    {
        const int before = g_connect_calls.load();
        assert(ps5lm_prompt_cache_write_ex(0, 0, "/download0/PS5LM/cache/prompts/s.seq", nullptr, 0) == -1);
        assert(ps5lm_prompt_cache_write_ex(1, 0, "/mnt/sandbox/PPSA99575_000/download0/s.chk", nullptr, 0) == -1);
        assert(g_connect_calls.load() == before);
    }

    // 7b. Aborting an in-flight channel with op=3 must allow immediate subsequent op=0..2 transfer.
    {
        assert(ps5lm_prompt_cache_write_ex(0, 0, "/data/PS5LM/cache/prompts/abort_reuse.seq.part", nullptr, 0) == 1);
        assert(ps5lm_prompt_cache_write_ex(0, 1, "/data/PS5LM/cache/prompts/abort_reuse.seq.part", "partial", 7) == 1);
        assert(ps5lm_prompt_cache_write_ex(0, 3, "/data/PS5LM/cache/prompts/abort_reuse.seq.part", nullptr, 0) == 1);
        assert(ps5lm_prompt_cache_write_ex(0, 0, "/data/PS5LM/cache/prompts/after_abort.seq.part", nullptr, 0) == 1);
        assert(ps5lm_prompt_cache_write_ex(0, 1, "/data/PS5LM/cache/prompts/after_abort.seq.part", "fresh-ok", 8) == 1);
        assert(ps5lm_prompt_cache_write_ex(0, 2, "/data/PS5LM/cache/prompts/after_abort.seq.part", nullptr, 0) == 1);
        assert(server.file_bytes("/data/PS5LM/cache/prompts/after_abort.seq.part") == "fresh-ok");
    }

    // 8. prompt_cache_writer passes prefer_own=true and falls back cleanly when server returns 502 to SITE PS5W.
    {
        assert(ps5lm_prompt_cache_write_ex(0, 3, nullptr, nullptr, 0) == 1);
        g_last_prefer_own.store(false);
        assert(ps5lm_prompt_cache_write_ex(0, 0, "/cache/prefer_own.seq", nullptr, 0) == 1);
        assert(g_last_prefer_own.load());
        assert(ps5lm_prompt_cache_write_ex(0, 1, "/cache/prefer_own.seq", "prefer-own-ok", 13) == 1);
        assert(ps5lm_prompt_cache_write_ex(0, 2, "/cache/prefer_own.seq", nullptr, 0) == 1);
        assert(server.file_bytes("/cache/prefer_own.seq") == "prefer-own-ok");
        assert(ps5lm_prompt_cache_write_ex(0, 3, nullptr, nullptr, 0) == 1);
    }

    server.stop();

    std::puts("prompt_cache_writer_test: ok");
    return 0;
}
