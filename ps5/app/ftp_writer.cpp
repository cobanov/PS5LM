// FtpWriter (ftp_writer.hpp): a minimal FTP client for the console's ftpsrv.
// Ported from PS5SD (Darkatek7/PS5SD, ps5/app/ftp_writer.cpp).
//
// SPDX-License-Identifier: GPL-3.0-or-later
#include "ftp_writer.hpp"
#include "log.hpp"

#include "stats.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <poll.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

namespace ps5lm {

namespace {

#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

constexpr uint32_t kPs5wReqMagic = 0x57355350u;
constexpr uint32_t kPs5wRspMagic = 0x52355350u;
constexpr uint8_t  kPs5wVer      = 1u;

enum Ps5wOp : uint8_t {
    kPs5wBegin  = 1,
    kPs5wData   = 2,
    kPs5wEnd    = 3,
    kPs5wAbort  = 4,
    kPs5wRename = 5,
    kPs5wSize   = 6,
};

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

static_assert(sizeof(Ps5wReqHdr) == 24, "Ps5wReqHdr size");
static_assert(sizeof(Ps5wRspHdr) == 16, "Ps5wRspHdr size");

std::string format_ps5w_status(int err) {
    if (err == ENOSPC) {
        return std::string("ftpsrv: 552 ") + std::strerror(err);
    }
    return std::string("ftpsrv: ") + std::strerror(err);
}

bool send_iovecs(int fd, struct iovec * iov, int cnt, std::string & error) {
    int idx = 0;
    while (idx < cnt) {
        if (iov[idx].iov_len == 0) {
            idx++;
            continue;
        }
        ssize_t k = 0;
#ifdef MSG_NOSIGNAL
        struct msghdr msg{};
        msg.msg_iov    = &iov[idx];
        msg.msg_iovlen = static_cast<decltype(msg.msg_iovlen)>(cnt - idx);
        k              = ::sendmsg(fd, &msg, kSendFlags);
#else
        k = ::writev(fd, &iov[idx], cnt - idx);
#endif
        if (k < 0 && errno == EINTR) {
            continue;
        }
        if (k <= 0) {
            error = std::string("send: ") + (k < 0 ? std::strerror(errno) : "connection closed");
            return false;
        }
        size_t adv = static_cast<size_t>(k);
        while (idx < cnt && adv > 0) {
            if (adv >= iov[idx].iov_len) {
                adv -= iov[idx].iov_len;
                idx++;
            } else {
                iov[idx].iov_base = static_cast<char *>(iov[idx].iov_base) + adv;
                iov[idx].iov_len -= adv;
                adv = 0;
            }
        }
    }
    return true;
}

}  // namespace

int FtpWriter::dial(int port, std::string & error, bool is_data) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        error = std::string("socket: ") + std::strerror(errno);
        return -1;
    }
    const int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    // Tune send buffer only on data sockets (2 MiB down to 128 KiB on
    // ENOBUFS); control sockets and receive paths keep defaults.
    if (is_data) {
        for (const int sz : { 2 * 1024 * 1024, 1 * 1024 * 1024, 512 * 1024, 256 * 1024, 128 * 1024 }) {
            if (setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, sizeof(sz)) == 0) {
                break;
            }
        }
    }
    timeval tv{};
    tv.tv_sec = timeout_;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    sockaddr_in sa{};
#ifdef __FreeBSD__
    sa.sin_len = sizeof(sa);
#endif
    sa.sin_family = AF_INET;
    sa.sin_port   = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host_.c_str(), &sa.sin_addr) != 1) {
        error = "bad address " + host_;
        ::close(fd);
        return -1;
    }
    if (::connect(fd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) != 0) {
        error = "connect to " + host_ + ":" + std::to_string(port) + ": " + std::strerror(errno);
        ::close(fd);
        return -1;
    }
    return fd;
}

bool FtpWriter::send_all(int fd, const char * data, size_t n, std::string & error) {
    while (n > 0) {
        const ssize_t k = ::send(fd, data, n, kSendFlags);
        if (k < 0 && errno == EINTR) {
            continue;
        }
        if (k <= 0) {
            error = std::string("send: ") + (k < 0 ? std::strerror(errno) : "connection closed");
            return false;
        }
        data += k;
        n -= static_cast<size_t>(k);
    }
    return true;
}

bool FtpWriter::sendv_all(int fd, const void * hdr, size_t hdr_n, const void * body, size_t body_n,
                          std::string & error) {
    struct iovec iov[2];
    iov[0].iov_base = const_cast<void *>(hdr);
    iov[0].iov_len  = hdr_n;
    iov[1].iov_base = const_cast<void *>(body);
    iov[1].iov_len  = body_n;
    return send_iovecs(fd, iov, 2, error);
}

bool FtpWriter::sendv2_all(int fd, const void * hdr, size_t hdr_n, const void * p1, size_t n1, const void * p2,
                           size_t n2, std::string & error) {
    struct iovec iov[3];
    iov[0].iov_base = const_cast<void *>(hdr);
    iov[0].iov_len  = hdr_n;
    iov[1].iov_base = const_cast<void *>(p1);
    iov[1].iov_len  = n1;
    iov[2].iov_base = const_cast<void *>(p2);
    iov[2].iov_len  = n2;
    return send_iovecs(fd, iov, 3, error);
}

// One reply: "ddd text", or "ddd-" lines up to the "ddd " that ends them.
bool FtpWriter::reply(int & code, std::string & text, std::string & error) {
    std::string first;
    for (;;) {
        size_t eol;
        while ((eol = inbox_.find('\n')) == std::string::npos) {
            char          buf[512];
            const ssize_t k = ::recv(ctrl_, buf, sizeof(buf), 0);
            if (k < 0 && errno == EINTR) {
                continue;
            }
            if (k <= 0) {
                error = std::string("ftpsrv: ") + (k < 0 ? std::strerror(errno) : "connection closed");
                return false;
            }
            inbox_.append(buf, static_cast<size_t>(k));
        }
        std::string line = inbox_.substr(0, eol);
        inbox_.erase(0, eol + 1);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (first.empty()) {
            if (line.size() < 3) {
                error = "ftpsrv: bad reply '" + line + "'";
                return false;
            }
            first = line;
        }
        // The last line of a reply repeats the code with a space after it.
        if (line.size() >= 4 && line.compare(0, 3, first, 0, 3) == 0 && line[3] == ' ') {
            code = std::atoi(first.substr(0, 3).c_str());
            text = line;
            return true;
        }
        if (line.size() == 3 && line == first.substr(0, 3)) {
            code = std::atoi(line.c_str());
            text = line;
            return true;
        }
    }
}

namespace {
// A path comes from a Hugging Face repo, and a git path may hold a line break:
// "x\r\nDELE ..." would be a second command to a payload that can write
// anywhere on the console.
bool refuse_line_break(const std::string & text, std::string & error) {
    if (text.find_first_of(std::string("\r\n\0", 3)) == std::string::npos) {
        return false;
    }
    error = "ftpsrv: refused a path with a line break in it";
    return true;
}
}  // namespace

bool FtpWriter::command(const std::string & line, int & code, std::string & text, std::string & error) {
    if (refuse_line_break(line, error)) {
        return false;
    }
    if (!send_all(ctrl_, (line + "\r\n").data(), line.size() + 2, error)) {
        error = "ftpsrv: " + error;
        return false;
    }
    return reply(code, text, error);
}

void FtpWriter::close_ps5w() {
    if (ps5w_fd_ >= 0) {
        ::close(ps5w_fd_);
        ps5w_fd_ = -1;
    }
    ps5w_in_xfer_         = false;
    ps5w_bytes_sent_      = 0;
    ps5w_last_peek_bytes_ = 0;
}

void FtpWriter::close() {
    close_ps5w();
    if (data_ >= 0) {
        ::close(data_);
        data_ = -1;
    }
    if (ctrl_ >= 0) {
        ::close(ctrl_);
        ctrl_ = -1;
    }
    ps5w_unsupported_ = false;
    inbox_.clear();
}

bool FtpWriter::ps5w_read_exact(void * dst, size_t n, std::string & error) {
    char * out = static_cast<char *>(dst);
    size_t got = 0;
    while (got < n) {
        const ssize_t k = ::recv(ps5w_fd_, out + got, n - got, 0);
        if (k < 0 && errno == EINTR) {
            continue;
        }
        if (k <= 0) {
            error = std::string("ftpsrv: ") + (k < 0 ? std::strerror(errno) : "connection closed");
            return false;
        }
        got += static_cast<size_t>(k);
    }
    return true;
}

bool FtpWriter::ps5w_check_early_reply(bool blocking, std::string & error) {
    if (ps5w_fd_ < 0) {
        return true;
    }
    if (blocking) {
        pollfd pfd{};
        pfd.fd     = ps5w_fd_;
        pfd.events = POLLIN;
        int pr     = 0;
        do {
            pr = ::poll(&pfd, 1, 200);
        } while (pr < 0 && errno == EINTR);
        if (pr <= 0) {
            return false;
        }
    }
    uint8_t peek_byte = 0;
    ssize_t k         = 0;
    for (;;) {
        k = ::recv(ps5w_fd_, &peek_byte, 1, MSG_PEEK | MSG_DONTWAIT);
        if (k < 0 && errno == EINTR) {
            continue;
        }
        break;
    }
    if (k < 0) {
        if (!blocking && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            return true;
        }
        if (!blocking) {
            error = std::string("ftpsrv: ") + std::strerror(errno);
            return false;
        }
        return false;
    }
    if (k == 0) {
        if (!blocking) {
            error = "ftpsrv: connection closed";
        }
        return false;
    }
    Ps5wRspHdr rsp{};
    std::string read_err;
    if (!ps5w_read_exact(&rsp, sizeof(rsp), read_err)) {
        error = read_err;
        return false;
    }
    if (rsp.magic != kPs5wRspMagic) {
        error = "ftpsrv: bad PS5W reply";
        return false;
    }
    if (rsp.status != 0) {
        error = format_ps5w_status(rsp.status);
        return false;
    }
    return true;
}

bool FtpWriter::ensure_ps5w(std::string & error) {
    if (!ps5w_allowed_ || ps5w_fd_ >= 0 || ps5w_unsupported_) {
        return true;
    }
    int         code = 0;
    std::string text;
    if (!command("SITE PS5W", code, text, error)) {
        close();
        if (!connect(error) || !command("SITE PS5W", code, text, error)) {
            close();
            return false;
        }
    }
    if (code == 500 || code == 502 || code == 504) {
        ps5w_unsupported_ = true;
        return true;
    }
    const size_t pos = text.find("port=");
    if (code != 200 || pos == std::string::npos) {
        ps5w_unsupported_ = true;
        return true;
    }
    const int stream_port = std::atoi(text.c_str() + pos + 5);
    if (stream_port <= 0 || stream_port > 65535) {
        ps5w_unsupported_ = true;
        return true;
    }
    std::string dial_err;
    const int sfd = dial(stream_port, dial_err, /*is_data=*/true);
    if (sfd < 0) {
        close();
        error = dial_err;
        return false;
    }
    ps5w_fd_ = sfd;
    return true;
}

bool FtpWriter::ensure_ps5w_live(std::string & error) {
    if (ps5w_fd_ >= 0 && !ps5w_in_xfer_) {
        pollfd pfd{};
        pfd.fd     = ps5w_fd_;
        pfd.events = POLLIN;
        int pr     = 0;
        do {
            pr = ::poll(&pfd, 1, 0);
        } while (pr < 0 && errno == EINTR);
        if (pr != 0) {
            close_ps5w();
        }
    }
    return ensure_ps5w(error);
}

bool FtpWriter::connect(std::string & error) {
    if (ctrl_ >= 0) {
        return true;
    }
    ctrl_    = dial(port_, error);
    refused_ = ctrl_ < 0;
    if (ctrl_ < 0) {
        return false;
    }
    int         code = 0;
    std::string text;
    if (!reply(code, text, error) || code != 220) {
        if (error.empty()) {
            error = "ftpsrv: " + text;
        }
        close();
        return false;
    }
    if (!command("USER anonymous", code, text, error)) {
        close();
        return false;
    }
    if (code == 331 && !command("PASS ps5lm", code, text, error)) {
        close();
        return false;
    }
    if (code != 230) {
        error = "ftpsrv: " + text;
        close();
        return false;
    }
    if (!command("TYPE I", code, text, error) || code != 200) {
        if (error.empty()) {
            error = "ftpsrv: " + text;
        }
        close();
        return false;
    }
    return true;
}

// EPSV: "229 Entering Extended Passive Mode (|||port|)"; or, for a server
// that does not know it (500, 502, 504), PASV: "227 Entering Passive Mode
// (h1,h2,h3,h4,p1,p2)". The address is the server's own, so only the port is
// taken.
bool FtpWriter::open_data(std::string & error) {
    int         code = 0;
    std::string text;
    if (!pasv_) {
        if (!command("EPSV", code, text, error)) {
            return false;
        }
        const size_t a = text.find("(|||");
        const size_t b = a == std::string::npos ? a : text.find('|', a + 4);
        if (code == 229 && b != std::string::npos) {
            data_ = dial(std::atoi(text.substr(a + 4, b - a - 4).c_str()), error, /*is_data=*/true);
            return data_ >= 0;
        }
        if (code != 500 && code != 502 && code != 504) {
            error = "ftpsrv: " + text;
            return false;
        }
        pasv_ = true;
    }
    if (!command("PASV", code, text, error)) {
        return false;
    }
    const size_t a = text.find('(');
    const size_t b = a == std::string::npos ? a : text.find(')', a);
    int          h[6];
    if (code != 227 || b == std::string::npos ||
        std::sscanf(text.c_str() + a + 1, "%d,%d,%d,%d,%d,%d", &h[0], &h[1], &h[2], &h[3], &h[4], &h[5]) != 6) {
        error = "ftpsrv: " + text;
        return false;
    }
    data_ = dial(h[4] * 256 + h[5], error, /*is_data=*/true);
    return data_ >= 0;
}

bool FtpWriter::begin(const std::string & path, uint64_t offset, std::string & error) {
    if (refuse_line_break(path, error) || !connect(error) || !ensure_ps5w_live(error)) {
        return false;
    }
    if (ps5w_fd_ >= 0) {
        if (ps5w_in_xfer_) {
            error = "ftpsrv: transfer already active";
            return false;
        }
        if (path.empty() || path.size() > UINT32_MAX) {
            error = "ftpsrv: invalid path length";
            return false;
        }
        Ps5wReqHdr hdr{};
        hdr.magic = kPs5wReqMagic;
        hdr.ver   = kPs5wVer;
        hdr.op    = kPs5wBegin;
        hdr.flags = offset > 0 ? 1u : 0u;
        hdr.len1  = static_cast<uint32_t>(path.size());
        hdr.val64 = offset;
        if (!sendv_all(ps5w_fd_, &hdr, sizeof(hdr), path.data(), path.size(), error)) {
            std::string reply_err;
            if (!ps5w_check_early_reply(true, reply_err) && !reply_err.empty()) {
                error = reply_err;
            } else {
                error = "ftpsrv: " + error;
            }
            close_ps5w();
            return false;
        }
        ps5w_in_xfer_         = true;
        ps5w_bytes_sent_      = 0;
        ps5w_last_peek_bytes_ = 0;
        return true;
    }
    int         code = 0;
    std::string text;
    const auto  fail = [&] {
        if (error.empty()) {
            error = "ftpsrv: " + text;
        }
        close();  // the control connection may be out of step now
        return false;
    };
    if (!command("REST " + std::to_string(offset), code, text, error) || code != 350) {
        return fail();
    }
    if (!open_data(error)) {
        return fail();
    }
    if (!command("STOR " + path, code, text, error) || (code != 150 && code != 125)) {
        return fail();
    }
    return true;
}

bool FtpWriter::send(const char * data, size_t n, std::string & error) {
    if (ps5w_fd_ >= 0) {
        if (!ps5w_in_xfer_) {
            error = "ftpsrv: no transfer";
            return false;
        }
        constexpr uint64_t kPeekInterval = 4ull * 1024ull * 1024ull;
        if (ps5w_bytes_sent_ == 0 || (ps5w_bytes_sent_ - ps5w_last_peek_bytes_) >= kPeekInterval) {
            if (!ps5w_check_early_reply(false, error)) {
                close_ps5w();
                return false;
            }
            ps5w_last_peek_bytes_ = ps5w_bytes_sent_;
        }
        constexpr size_t kMaxChunk = 64u * 1024u * 1024u;
        size_t off = 0;
        while (off < n) {
            const size_t chunk = (n - off) > kMaxChunk ? kMaxChunk : (n - off);
            Ps5wReqHdr   hdr{};
            hdr.magic = kPs5wReqMagic;
            hdr.ver   = kPs5wVer;
            hdr.op    = kPs5wData;
            hdr.len1  = static_cast<uint32_t>(chunk);
            if (!sendv_all(ps5w_fd_, &hdr, sizeof(hdr), data + off, chunk, error)) {
                std::string reply_err;
                if (!ps5w_check_early_reply(true, reply_err) && !reply_err.empty()) {
                    error = reply_err;
                } else {
                    error = "ftpsrv: " + error;
                }
                close_ps5w();
                return false;
            }
            ps5w_bytes_sent_ += chunk;
            off += chunk;
        }
        return true;
    }
    if (data_ < 0) {
        error = "ftpsrv: no transfer";
        return false;
    }
    if (!send_all(data_, data, n, error)) {
        std::string send_err = "ftpsrv: " + error;
        if (ctrl_ >= 0) {
            bool readable = !inbox_.empty();
            if (!readable) {
                pollfd pfd{};
                pfd.fd     = ctrl_;
                pfd.events = POLLIN;
                int sel    = 0;
                do {
                    sel = ::poll(&pfd, 1, 200);
                } while (sel < 0 && errno == EINTR);
                readable = sel > 0;
            }
            if (readable) {
                int         code = 0;
                std::string text;
                std::string rerr;
                if (reply(code, text, rerr) && !text.empty()) {
                    send_err = "ftpsrv: " + text;
                }
            }
        }
        error = send_err;
        close();
        return false;
    }
    return true;
}

bool FtpWriter::end(std::string & error) {
    if (ps5w_fd_ >= 0) {
        if (!ps5w_in_xfer_) {
            error = "ftpsrv: no transfer";
            return false;
        }
        Ps5wReqHdr hdr{};
        hdr.magic = kPs5wReqMagic;
        hdr.ver   = kPs5wVer;
        hdr.op    = kPs5wEnd;
        if (!send_all(ps5w_fd_, reinterpret_cast<const char *>(&hdr), sizeof(hdr), error)) {
            std::string reply_err;
            if (!ps5w_check_early_reply(true, reply_err) && !reply_err.empty()) {
                error = reply_err;
            } else {
                error = "ftpsrv: " + error;
            }
            close_ps5w();
            return false;
        }
        Ps5wRspHdr rsp{};
        const bool ok         = ps5w_read_exact(&rsp, sizeof(rsp), error);
        ps5w_in_xfer_         = false;
        ps5w_bytes_sent_      = 0;
        ps5w_last_peek_bytes_ = 0;
        if (!ok || rsp.magic != kPs5wRspMagic) {
            if (error.empty()) {
                error = "ftpsrv: bad PS5W reply";
            }
            close_ps5w();
            return false;
        }
        if (rsp.status != 0) {
            error = format_ps5w_status(rsp.status);
            close_ps5w();
            return false;
        }
        return true;
    }
    if (data_ < 0) {
        error = "ftpsrv: no transfer";
        return false;
    }
    ::close(data_);
    data_ = -1;
    int         code = 0;
    std::string text;
    if (!reply(code, text, error) || code != 226) {
        if (error.empty()) {
            error = "ftpsrv: " + text;
        }
        close();
        return false;
    }
    return true;
}

void FtpWriter::abort() {
    if (ps5w_fd_ >= 0) {
        if (ps5w_in_xfer_) {
            if (ps5w_bytes_sent_ > 0) {
                struct linger lg{};
                lg.l_onoff  = 1;
                lg.l_linger = 0;
                (void) setsockopt(ps5w_fd_, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
                close_ps5w();
                return;
            }
            std::string err;
            if (!ps5w_check_early_reply(false, err)) {
                close_ps5w();
                return;
            }
            Ps5wReqHdr hdr{};
            hdr.magic = kPs5wReqMagic;
            hdr.ver   = kPs5wVer;
            hdr.op    = kPs5wAbort;
            Ps5wRspHdr rsp{};
            if (!send_all(ps5w_fd_, reinterpret_cast<const char *>(&hdr), sizeof(hdr), err) ||
                !ps5w_read_exact(&rsp, sizeof(rsp), err) || rsp.magic != kPs5wRspMagic) {
                struct linger lg{};
                lg.l_onoff  = 1;
                lg.l_linger = 0;
                (void) setsockopt(ps5w_fd_, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
                close();
                return;
            }
            if (rsp.status != 0) {
                close_ps5w();
                return;
            }
            ps5w_in_xfer_         = false;
            ps5w_bytes_sent_      = 0;
            ps5w_last_peek_bytes_ = 0;
        }
        return;
    }
    if (data_ >= 0) {
        // Send immediate TCP RST so ftpsrv sees recv() < 0 and drops any
        // buffered < 4 MiB tail instead of writing an incomplete transfer.
        struct linger lg{};
        lg.l_onoff  = 1;
        lg.l_linger = 0;
        (void) setsockopt(data_, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
    }
    close();
}

bool FtpWriter::write_at(const std::string & path, uint64_t offset, const char * data, size_t n,
                         std::string & error) {
    if (refuse_line_break(path, error)) {
        return false;
    }
    constexpr size_t kPs5wCoalesceMax = 4u * 1024u * 1024u;
    if (n <= kPs5wCoalesceMax) {
        if (!connect(error) || !ensure_ps5w_live(error)) {
            return false;
        }
        if (ps5w_fd_ >= 0) {
            if (ps5w_in_xfer_) {
                error = "ftpsrv: transfer already active";
                return false;
            }
            if (path.empty() || path.size() > UINT32_MAX) {
                error = "ftpsrv: invalid path length";
                return false;
            }
            Ps5wReqHdr begin_hdr{};
            begin_hdr.magic = kPs5wReqMagic;
            begin_hdr.ver   = kPs5wVer;
            begin_hdr.op    = kPs5wBegin;
            begin_hdr.flags = offset > 0 ? 1u : 0u;
            begin_hdr.len1  = static_cast<uint32_t>(path.size());
            begin_hdr.val64 = offset;

            Ps5wReqHdr data_hdr{};
            data_hdr.magic = kPs5wReqMagic;
            data_hdr.ver   = kPs5wVer;
            data_hdr.op    = kPs5wData;
            data_hdr.len1  = static_cast<uint32_t>(n);

            Ps5wReqHdr end_hdr{};
            end_hdr.magic = kPs5wReqMagic;
            end_hdr.ver   = kPs5wVer;
            end_hdr.op    = kPs5wEnd;

            struct iovec iov[5];
            int          cnt = 0;
            iov[cnt].iov_base = &begin_hdr;
            iov[cnt].iov_len  = sizeof(begin_hdr);
            cnt++;
            iov[cnt].iov_base = const_cast<char *>(path.data());
            iov[cnt].iov_len  = path.size();
            cnt++;
            if (n > 0) {
                iov[cnt].iov_base = &data_hdr;
                iov[cnt].iov_len  = sizeof(data_hdr);
                cnt++;
                iov[cnt].iov_base = const_cast<char *>(data);
                iov[cnt].iov_len  = n;
                cnt++;
            }
            iov[cnt].iov_base = &end_hdr;
            iov[cnt].iov_len  = sizeof(end_hdr);
            cnt++;

            if (!send_iovecs(ps5w_fd_, iov, cnt, error)) {
                std::string reply_err;
                if (!ps5w_check_early_reply(true, reply_err) && !reply_err.empty()) {
                    error = reply_err;
                } else {
                    error = "ftpsrv: " + error;
                }
                close_ps5w();
                return false;
            }
            Ps5wRspHdr rsp{};
            if (!ps5w_read_exact(&rsp, sizeof(rsp), error) || rsp.magic != kPs5wRspMagic) {
                if (error.empty()) {
                    error = "ftpsrv: bad PS5W reply";
                }
                close_ps5w();
                return false;
            }
            if (rsp.status != 0) {
                error = format_ps5w_status(rsp.status);
                close_ps5w();
                return false;
            }
            return true;
        }
    }
    return begin(path, offset, error) && send(data, n, error) && end(error);
}

bool FtpWriter::rename(const std::string & from, const std::string & to, std::string & error) {
    if (refuse_line_break(from, error) || refuse_line_break(to, error) || !connect(error) || !ensure_ps5w_live(error)) {
        return false;
    }
    if (ps5w_fd_ >= 0) {
        if (ps5w_in_xfer_) {
            error = "ftpsrv: transfer already active";
            return false;
        }
        if (from.empty() || to.empty() || from.size() > UINT32_MAX || to.size() > UINT32_MAX) {
            error = "ftpsrv: invalid path length";
            return false;
        }
        Ps5wReqHdr hdr{};
        hdr.magic = kPs5wReqMagic;
        hdr.ver   = kPs5wVer;
        hdr.op    = kPs5wRename;
        hdr.len1  = static_cast<uint32_t>(from.size());
        hdr.len2  = static_cast<uint32_t>(to.size());
        Ps5wRspHdr rsp{};
        if (!sendv2_all(ps5w_fd_, &hdr, sizeof(hdr), from.data(), from.size(), to.data(), to.size(), error) ||
            !ps5w_read_exact(&rsp, sizeof(rsp), error) || rsp.magic != kPs5wRspMagic) {
            if (error.empty()) {
                error = "ftpsrv: bad PS5W reply";
            } else if (error.rfind("ftpsrv:", 0) != 0) {
                error = "ftpsrv: " + error;
            }
            close_ps5w();
            return false;
        }
        if (rsp.status != 0) {
            if (rsp.val64 != 0) {
                close_ps5w();
            }
            error = format_ps5w_status(rsp.status);
            return false;
        }
        return true;
    }
    int         code = 0;
    std::string text;
    // RNTO: 250, or 226 from ftpsrv up to 0.15
    if (!command("RNFR " + from, code, text, error) || code != 350 || !command("RNTO " + to, code, text, error) ||
        code / 100 != 2) {
        if (error.empty()) {
            error = "ftpsrv: " + text;
        }
        return false;
    }
    return true;
}

bool FtpWriter::size(const std::string & path, uint64_t & out, std::string & error) {
    if (refuse_line_break(path, error) || !connect(error) || !ensure_ps5w_live(error)) {
        return false;
    }
    if (ps5w_fd_ >= 0) {
        if (ps5w_in_xfer_) {
            error = "ftpsrv: transfer already active";
            return false;
        }
        if (path.empty() || path.size() > UINT32_MAX) {
            error = "ftpsrv: invalid path length";
            return false;
        }
        Ps5wReqHdr hdr{};
        hdr.magic = kPs5wReqMagic;
        hdr.ver   = kPs5wVer;
        hdr.op    = kPs5wSize;
        hdr.len1  = static_cast<uint32_t>(path.size());
        Ps5wRspHdr rsp{};
        if (!sendv_all(ps5w_fd_, &hdr, sizeof(hdr), path.data(), path.size(), error) ||
            !ps5w_read_exact(&rsp, sizeof(rsp), error) || rsp.magic != kPs5wRspMagic) {
            if (error.empty()) {
                error = "ftpsrv: bad PS5W reply";
            } else if (error.rfind("ftpsrv:", 0) != 0) {
                error = "ftpsrv: " + error;
            }
            close_ps5w();
            return false;
        }
        if (rsp.status != 0) {
            if (rsp.val64 != 0) {
                close_ps5w();
            }
            error = format_ps5w_status(rsp.status);
            return false;
        }
        out = rsp.val64;
        return true;
    }
    int         code = 0;
    std::string text;
    if (!command("SIZE " + path, code, text, error)) {
        close();
        return false;
    }
    if (code != 213 || text.size() < 5) {
        error = "ftpsrv: " + text;
        return false;
    }
    out = std::strtoull(text.c_str() + 4, nullptr, 10);
    return true;
}

namespace {

// One byte through the user's ftpsrv, once per run: a server without a command
// PS5LM needs (an old ftpsrv answers 502) fails here instead of in every piece
// of a download.
bool user_ftpsrv_works(FtpWriter & ftp, std::string & error) {
    static std::mutex m;
    static int        works = -1;  // not checked yet
    std::lock_guard<std::mutex> lock(m);
    if (works < 0) {
        std::string check_error;
        works = ftp.write_at(kFtpCheckFile, 0, "x", 1, check_error) ? 1 : 0;
        ::unlink(kFtpCheckFile);
        if (works) {
            ps5lm::log_line("ftpsrv: the one on %d works\n", kFtpsrvPort);
        } else {
            error = check_error;
            ps5lm::log_line("ftpsrv: the one on %d cannot write for PS5LM (%s); using PS5LM's own copy on %d\n",
                        kFtpsrvPort, check_error.c_str(), kOwnFtpsrvPort);
        }
    }
    if (!works && error.empty()) {
        error = "it failed a test write";
    }
    return works == 1;
}

bool try_user_ftpsrv(FtpWriter & ftp, std::string & error) {
    ftp.enable_fast_stream(false);
    ftp.set_port(kFtpsrvPort);
    if (ftp.connect(error)) {
        if (user_ftpsrv_works(ftp, error) && ftp.connect(error)) {
            return true;
        }
        ftp.close();
    }
    return false;
}

bool try_own_ftpsrv(FtpWriter & ftp, std::string & error) {
    static std::mutex                              m;
    static bool                                    sent = false;
    static int                                     fail_streak = 0;
    static std::chrono::steady_clock::time_point   cooldown_until{};
    ftp.set_port(kOwnFtpsrvPort);
    ftp.enable_fast_stream(true);
    if (ftp.connect(error)) {
        return true;
    }
    std::lock_guard<std::mutex> lock(m);
    if (sent) {
        // Sent by this run already, maybe by another thread a moment ago.
        return ftp.connect(error);
    }
    if (fail_streak >= 2 && std::chrono::steady_clock::now() < cooldown_until) {
        error += "; elfldr retry cooldown active";
        return false;
    }
    if (!ftp.refused()) {
        // Something listens on 2123 and does not answer: a copy that is busy,
        // not one to start again on top of it.
        return false;
    }
    // The ELF loader runs what it read once the connection ends. Only latch sent
    // after send_payload() succeeds, and back off for 30 s after repeated failures.
    if (!send_payload(kOwnFtpsrvElf, kElfLoaderPort)) {
        ++fail_streak;
        if (fail_streak >= 2) {
            cooldown_until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        }
        ps5lm::log_line("ftpsrv: could not send %s to elfldr on %d\n", kOwnFtpsrvElf, kElfLoaderPort);
        error += "; not started: no elfldr on " + std::to_string(kElfLoaderPort) + " took it";
        return false;
    }
    fail_streak = 0;
    sent = true;
    ps5lm::log_line("ftpsrv: sent %s to the ELF loader on %d\n", kOwnFtpsrvElf, kElfLoaderPort);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 25; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        if (ftp.connect(error)) {
            ps5lm::log_line("ftpsrv: PS5LM's own copy answers on %d after %.1f s\n", kOwnFtpsrvPort,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            return true;
        }
    }
    ps5lm::log_line("ftpsrv: PS5LM's own copy does not answer on %d: %s\n", kOwnFtpsrvPort, error.c_str());
    error += "; sent to the ELF loader, but it did not start within 5 s";
    return false;
}

}  // namespace

bool connect_ftp_writer(FtpWriter & ftp, std::string & error, bool prefer_own) {
    std::string error_2121, error_2123;
    if (prefer_own) {
        if (try_own_ftpsrv(ftp, error_2123)) {
            return true;
        }
        ftp.close();
        if (try_user_ftpsrv(ftp, error_2121)) {
            return true;
        }
        error = "no ftpsrv on 2123 (" + error_2123 + ") or 2121 (" + error_2121 + ")";
        return false;
    }
    if (try_user_ftpsrv(ftp, error_2121)) {
        return true;
    }
    if (try_own_ftpsrv(ftp, error_2123)) {
        return true;
    }
    error = "no ftpsrv on 2121 (" + error_2121 + ") or 2123 (" + error_2123 + ")";
    return false;
}

bool ftp_disk_full(const std::string & error) {
    return error.find(" 552 ") != std::string::npos || error.find(" 452 ") != std::string::npos ||
           error.find("No space") != std::string::npos;
}

}  // namespace ps5lm
