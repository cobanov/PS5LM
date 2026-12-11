// Prompt cache spillover files (patches/0043), written through ftpsrv for the
// same reason as weight downloads and parked fleet states (rpc_park_writer.cpp):
// PS5 slows a title's own writes to /data to ~1.2 MB/s after the first 2 GB
// (#41, docs/CONSOLE.md). Three independent FtpWriter channels (each with its own
// socket, mutex, and active-transfer ownership) let .seq, .chk, and background
// Tier-1 presaves stream concurrently over loopback FTP connections without
// contending with each other, downloads, or fleet parking, falling back cleanly
// to POSIX title writes (-1) on contention past 50 ms.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#include "ftp_writer.hpp"
#include "log.hpp"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <string>

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kNumChannels = 3;
constexpr auto kContentionTimeout = std::chrono::milliseconds(50);

struct Channel {
    std::mutex              mu;
    std::condition_variable cv;
    ps5lm::FtpWriter        ftp;
    bool                    connected = false;
    bool                    in_xfer   = false;
    bool                    in_call   = false;
    std::string             active_path;
    Clock::time_point       began{};
    size_t                  bytes = 0;

    void finish_call_locked(bool keep_xfer, bool ftp_alive) {
        if (!ftp_alive) {
            connected = false;
        }
        if (!keep_xfer) {
            in_xfer = false;
            active_path.clear();
        }
        in_call = false;
        cv.notify_all();
    }
};

bool requires_title_posix_write(const char * path) {
    if (!path || !*path) {
        return false;
    }
    if (std::strncmp(path, "/download0/", 11) == 0 ||
        std::strncmp(path, "/mnt/sandbox/", 13) == 0) {
        return true;
    }
#ifdef __PROSPERO__
    if (std::strncmp(path, "/data/", 6) != 0) {
        return true;
    }
#endif
    return false;
}

Channel           g_channels[kNumChannels];
std::mutex        g_log_mu;
bool              g_said_used = false;
Clock::time_point g_said_none{};

// On standalone origin/main, connect_ftp_writer takes 2 args; when combined with
// PR B's coalesced ftpsrv (prefer_own parameter), automatically prefer PS5LM's
// bundled 4 MiB-coalesced ps5lm-ftpsrv on 127.0.0.1:2123.
template <typename Ftp>
bool connect_prompt_ftp(Ftp & ftp, std::string & error) {
    if constexpr (requires { ps5lm::connect_ftp_writer(ftp, error, true); }) {
        return ps5lm::connect_ftp_writer(ftp, error, true);
    } else {
        return ps5lm::connect_ftp_writer(ftp, error);
    }
}

template <typename Ftp>
void abort_prompt_ftp(Ftp & ftp, bool & connected) {
    if constexpr (requires { ftp.abort(); ftp.is_connected(); }) {
        ftp.abort();
        connected = ftp.is_connected();
    } else {
        ftp.close();
        connected = false;
    }
}

bool matches_active_path(const Channel & ch, const char * path) {
    if (!ch.in_xfer) {
        return false;
    }
    if (path && *path && ch.active_path != path) {
        return false;
    }
    return true;
}

}  // namespace

// channel: 0, 1, or 2. op: 0 begin (path), 1 data, 2 end, 3 abort.
// Returns 1 done, 0 failed, -1 no ftpsrv or contended channel (caller may fall back to POSIX write).
extern "C" int ps5lm_prompt_cache_write_ex(int channel, int op, const char * path, const void * data, size_t size) {
    if (channel < 0 || channel >= kNumChannels) {
        return 0;
    }
    Channel & ch = g_channels[channel];
    std::string error;

    if (op == 0) {
        if (!path || !*path) {
            return 0;
        }
        if (requires_title_posix_write(path)) {
            return -1;
        }
        const auto deadline = Clock::now() + kContentionTimeout;
        bool ftp_connected = false;
        {
            std::unique_lock<std::mutex> lock(ch.mu);
            if (ch.in_call || ch.in_xfer) {
                ch.cv.wait_until(lock, deadline, [&]() { return !ch.in_call && !ch.in_xfer; });
            }
            if (ch.in_call || ch.in_xfer) {
                return -1;
            }
            ch.in_call     = true;
            ch.active_path = path;
            ftp_connected  = ch.connected;
        }

        // Socket connect + STOR handshake run outside ch.mu so contended callers
        // still obey the bounded 50 ms wait.
        bool began_ok = false;
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!ftp_connected) {
                ftp_connected = connect_prompt_ftp(ch.ftp, error);
                if (!ftp_connected) {
                    bool should_log = false;
                    {
                        std::lock_guard<std::mutex> llock(g_log_mu);
                        const auto now = Clock::now();
                        if (g_said_none.time_since_epoch().count() == 0 ||
                            now - g_said_none > std::chrono::minutes(1)) {
                            g_said_none = now;
                            should_log  = true;
                        }
                    }
                    if (should_log) {
                        ps5lm::log_line("prompt-cache: no ftpsrv (%s); using title POSIX write\n", error.c_str());
                    }
                    std::lock_guard<std::mutex> lock(ch.mu);
                    ch.finish_call_locked(/*keep_xfer=*/false, /*ftp_alive=*/false);
                    return -1;
                }
            }
            {
                bool should_log = false;
                {
                    std::lock_guard<std::mutex> llock(g_log_mu);
                    if (!g_said_used) {
                        g_said_used = true;
                        should_log  = true;
                    }
                }
                if (should_log) {
                    ps5lm::log_line("prompt-cache: writing through ftpsrv on %d (3 channels)\n", ch.ftp.port());
                }
            }
            if (ch.ftp.begin(path, 0, error)) {
                began_ok = true;
                break;
            }
            ch.ftp.close();
            ftp_connected = false;
        }

        if (began_ok) {
            std::lock_guard<std::mutex> lock(ch.mu);
            ch.connected = true;
            ch.in_xfer   = true;
            ch.began     = Clock::now();
            ch.bytes     = 0;
            ch.in_call   = false;
            ch.cv.notify_all();
            return 1;
        }
        {
            std::lock_guard<std::mutex> lock(ch.mu);
            ch.finish_call_locked(/*keep_xfer=*/false, /*ftp_alive=*/false);
        }
        ps5lm::log_line("prompt-cache[ch%d]: could not begin %s through ftpsrv: %s\n", channel, path, error.c_str());
        return 0;
    }

    {
        std::unique_lock<std::mutex> lock(ch.mu);
        if (op == 1 || op == 2) {
            if (!matches_active_path(ch, path)) {
                return 0;
            }
            ch.cv.wait(lock, [&]() { return !ch.in_call; });
            if (!matches_active_path(ch, path)) {
                return 0;
            }
            if (op == 1 && size == 0) {
                return 1;
            }
            if (op == 1 && !data) {
                ch.in_call = true;
            } else {
                ch.in_call = true;
            }
        } else {
            if (ch.in_xfer && path && *path && ch.active_path != path) {
                return 0;
            }
            ch.cv.wait(lock, [&]() { return !ch.in_call; });
            if (ch.in_xfer && path && *path && ch.active_path != path) {
                return 0;
            }
            ch.in_call = true;
        }
    }

    switch (op) {
        case 1: {
            if (!data) {
                ch.ftp.close();
                std::lock_guard<std::mutex> lock(ch.mu);
                ch.finish_call_locked(/*keep_xfer=*/false, /*ftp_alive=*/false);
                return 0;
            }
            if (ch.ftp.send(static_cast<const char *>(data), size, error)) {
                std::lock_guard<std::mutex> lock(ch.mu);
                ch.bytes += size;
                ch.in_call = false;
                ch.cv.notify_all();
                return 1;
            }
            ch.ftp.close();
            {
                std::lock_guard<std::mutex> lock(ch.mu);
                ch.finish_call_locked(/*keep_xfer=*/false, /*ftp_alive=*/false);
            }
            ps5lm::log_line("prompt-cache[ch%d]: writing %s through ftpsrv failed: %s%s\n", channel,
                            path ? path : "(null)", error.c_str(),
                            ps5lm::ftp_disk_full(error) ? " (the disk is full)" : "");
            return 0;
        }
        case 2: {
            if (!ch.ftp.end(error)) {
                ch.ftp.close();
                {
                    std::lock_guard<std::mutex> lock(ch.mu);
                    ch.finish_call_locked(/*keep_xfer=*/false, /*ftp_alive=*/false);
                }
                ps5lm::log_line("prompt-cache[ch%d]: ftpsrv did not confirm %s: %s%s\n", channel,
                                path ? path : "(null)", error.c_str(),
                                ps5lm::ftp_disk_full(error) ? " (the disk is full)" : "");
                return 0;
            }
            const double s = std::chrono::duration<double>(Clock::now() - ch.began).count();
            if (ch.bytes >= (16u << 20)) {
                ps5lm::log_line("prompt-cache[ch%d]: wrote %.1f MiB in %.2f s (%.0f MB/s)\n", channel,
                                ch.bytes / 1048576.0, s, s > 0 ? ch.bytes / 1e6 / s : 0.0);
            }
            {
                std::lock_guard<std::mutex> lock(ch.mu);
                ch.connected = true;
                ch.finish_call_locked(/*keep_xfer=*/false, /*ftp_alive=*/true);
            }
            return 1;
        }
        case 3: {
            bool conn = false;
            abort_prompt_ftp(ch.ftp, conn);
            {
                std::lock_guard<std::mutex> lock(ch.mu);
                ch.connected = conn;
                ch.finish_call_locked(/*keep_xfer=*/false, /*ftp_alive=*/conn);
            }
            return 1;
        }
        default: {
            ch.ftp.close();
            {
                std::lock_guard<std::mutex> lock(ch.mu);
                ch.finish_call_locked(/*keep_xfer=*/false, /*ftp_alive=*/false);
            }
            return 1;
        }
    }
}

// Single-channel compatibility wrapper forwarding to channel 0.
extern "C" int ps5lm_prompt_cache_write(int op, const char * path, const void * data, size_t size) {
    return ps5lm_prompt_cache_write_ex(0, op, path, data, size);
}
