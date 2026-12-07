// Prompt cache spillover files (patches/0020), written through ftpsrv for the
// same reason as weight downloads and parked fleet states (rpc_park_writer.cpp):
// PS5 slows a title's own writes to /data to ~1.2 MB/s after the first 2 GB
// (#41, docs/CONSOLE.md). Two independent FtpWriter channels (each with its own
// socket + mutex) let .seq and .chk (or split segments) stream concurrently over
// two loopback FTP connections without contending with each other, downloads, or
// fleet parking.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#include "ftp_writer.hpp"
#include "log.hpp"

#include <chrono>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <string>

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kNumChannels = 2;

struct Channel {
    std::mutex        mu;
    ps5lm::FtpWriter  ftp;
    bool              connected = false;
    Clock::time_point began{};
    size_t            bytes = 0;

    void drop() {
        ftp.close();
        connected = false;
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
    if constexpr (requires { ftp.abort(); }) {
        ftp.abort();
    } else {
        ftp.close();
    }
    if constexpr (requires { ftp.fast_stream_active(); }) {
        connected = ftp.fast_stream_active();
    } else {
        connected = false;
    }
}

}  // namespace

// channel: 0 or 1. op: 0 begin (path), 1 data, 2 end, 3 abort.
// Returns 1 done, 0 failed, -1 no ftpsrv (caller may fall back to POSIX write).
extern "C" int ps5lm_prompt_cache_write_ex(int channel, int op, const char * path, const void * data, size_t size) {
    if (channel < 0 || channel >= kNumChannels) {
        return 0;
    }
    Channel & ch = g_channels[channel];
    std::lock_guard<std::mutex> lock(ch.mu);
    std::string error;
    switch (op) {
        case 0: {
            if (!path || !*path) {
                return 0;
            }
            if (requires_title_posix_write(path)) {
                return -1;
            }
            for (int attempt = 0; attempt < 2; ++attempt) {
                if (!ch.connected) {
                    ch.connected = connect_prompt_ftp(ch.ftp, error);
                    if (!ch.connected) {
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
                        ps5lm::log_line("prompt-cache: writing through ftpsrv on %d (2 channels)\n", ch.ftp.port());
                    }
                }
                if (ch.ftp.begin(path, 0, error)) {
                    ch.began = Clock::now();
                    ch.bytes = 0;
                    return 1;
                }
                ch.drop();
            }
            ps5lm::log_line("prompt-cache[ch%d]: could not begin %s through ftpsrv: %s\n", channel, path, error.c_str());
            return 0;
        }
        case 1:
            if (size == 0) {
                return 1;
            }
            if (!data) {
                ch.drop();
                return 0;
            }
            if (ch.ftp.send(static_cast<const char *>(data), size, error)) {
                ch.bytes += size;
                return 1;
            }
            ch.drop();
            ps5lm::log_line("prompt-cache[ch%d]: writing %s through ftpsrv failed: %s%s\n", channel,
                            path ? path : "(null)", error.c_str(),
                            ps5lm::ftp_disk_full(error) ? " (the disk is full)" : "");
            return 0;
        case 2: {
            if (!ch.ftp.end(error)) {
                ch.drop();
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
            return 1;
        }
        case 3:
            abort_prompt_ftp(ch.ftp, ch.connected);
            return 1;
        default:
            ch.drop();
            return 1;
    }
}

// Single-channel compatibility wrapper forwarding to channel 0.
extern "C" int ps5lm_prompt_cache_write(int op, const char * path, const void * data, size_t size) {
    return ps5lm_prompt_cache_write_ex(0, op, path, data, size);
}
