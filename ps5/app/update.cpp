// SPDX-License-Identifier: GPL-3.0-or-later
#include "update.hpp"
#include "fetch.hpp"
#include "storage.hpp"

#include <miniz.h>
#include <nlohmann/json.hpp>
extern "C" {
#include "hash/sha256/sha256.h"
}

#include <array>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ps5lm {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Version = std::array<unsigned, 3>;
constexpr char latest[] = "https://api.github.com/repos/cobanov/PS5LM/releases/latest";
constexpr char releases[] = "https://github.com/cobanov/PS5LM/releases/download/";
constexpr char title[] = "PPSA99575";

UpdateView failed(const char * why) { return { UpdateState::failed, {}, std::string("Failed: ") + why }; }

// Only canonical stable tags, within the limits of release-app.sh's contentVersion.
bool parse_version(const std::string & s, Version & v) {
    size_t pos = 0;
    for (unsigned & part : v) {
        if (pos && (pos >= s.size() || s[pos++] != '.')) return false;
        const size_t start = pos;
        part = 0;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            if (pos - start >= 3) return false;
            part = part * 10 + (s[pos++] - '0');
        }
        if (pos == start || (pos - start > 1 && s[start] == '0')) return false;
    }
    return pos == s.size() && v[0] < 99;
}

bool matches(const fs::path & folder, const Version & v) {
    char content[32];
    std::snprintf(content, sizeof(content), "%02u.%03u.%03u", v[0] + 1, v[1], v[2]);
    const auto param = folder / "sce_sys/param.json";
    if (!fs::is_regular_file(param) || fs::file_size(param) > 65536) return false;
    std::ifstream in(param);
    const Json j = Json::parse(in, nullptr, false);
    return j.is_object() && j.contains("titleId") && j["titleId"] == title &&
           j.contains("contentVersion") && j["contentVersion"] == content;
}

bool asset_url(const std::string & url) {
    return url.starts_with(releases) || url.starts_with("https://release-assets.githubusercontent.com/");
}

struct File {
    int fd;
    ~File() { if (fd >= 0) ::close(fd); }
    bool finish() {
        // Some console filesystems do not support fsync. Treat genuine I/O
        // errors (including a late full disk) as failures before switching.
        if (::fsync(fd) != 0 && errno != EINVAL && errno != EOPNOTSUPP) return false;
        const int rc = ::close(fd);
        fd = -1;
        return rc == 0;
    }
};

bool write_all(int fd, const char * p, size_t n) {
    while (n) {
        const ssize_t count = ::write(fd, p, n);
        if (count <= 0) return false;
        p += count;
        n -= count;
    }
    return true;
}

// Hash the stored bytes, then let miniz read the very same file descriptor.
bool verified(int fd, uint64_t size, const std::string & expected) {
    sha256_t h;
    sha256_init(&h);
    std::vector<unsigned char> buf(256u << 10);
    uint64_t total = 0;
    for (;;) {
        const ssize_t n = ::pread(fd, buf.data(), buf.size(), (off_t) total);
        if (n < 0) return false;
        if (!n) break;
        total += n;
        if (total > size) return false;
        sha256_update(&h, buf.data(), n);
    }
    unsigned char digest[32];
    sha256_final(&h, digest);
    char hex[65];
    for (int i = 0; i < 32; ++i) std::snprintf(hex + 2 * i, 3, "%02x", digest[i]);
    return total == size && hex == expected;
}

struct Archive {
    mz_zip_archive zip{};
    ~Archive() { if (zip.m_pState) mz_zip_reader_end(&zip); }
};

// Extract only regular files and directories under the single expected title.
// Never trust archive paths, permissions, or expanded sizes. Write in chunks
// instead of keeping either the ZIP or the executable in memory.
bool unpack(int fd, uint64_t size, const fs::path & stage, const Version & version) {
    Archive archive;
    auto * z = &archive.zip;
    z->m_pIO_opaque = &fd;
    z->m_pRead = [](void * arg, mz_uint64 offset, void * p, size_t n) -> size_t {
        const ssize_t got = ::pread(*static_cast<int *>(arg), p, n, (off_t) offset);
        return got < 0 ? 0 : (size_t) got;
    };
    if (!mz_zip_reader_init(z, size, 0) || z->m_total_files > 512) return false;
    uint64_t left = 384ull << 20;
    std::set<std::string> seen;
    for (mz_uint i = 0; i < z->m_total_files; ++i) {
        mz_zip_archive_file_stat entry{};
        if (!mz_zip_reader_file_stat(z, i, &entry) || entry.m_is_encrypted || !entry.m_is_supported ||
            entry.m_uncomp_size > left) return false;
        left -= entry.m_uncomp_size;
        std::string name = entry.m_filename;
        if (name.size() > 240 || name.size() + 1 != mz_zip_reader_get_filename(z, i, nullptr, 0) ||
            !name.starts_with("PPSA99575/") || name.find_first_of(":\\") != std::string::npos ||
            name.find("//") != std::string::npos || !seen.insert(name).second) return false;
        const unsigned type = (entry.m_external_attr >> 16) & 0170000;
        if (type && type != (entry.m_is_directory ? 0040000u : 0100000u)) return false;
        const fs::path rel(name);
        for (const auto & part : rel) if (part == ".." || part == ".") return false;
        const auto path = stage / rel;
        if (entry.m_is_directory) {
            fs::create_directories(path);
            continue;
        }
        fs::create_directories(path.parent_path());
        const int mode = name.ends_with(".bin") || name.ends_with(".prx") ? 0755 : 0644;
        File out{ ::open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY, mode) };
        struct Sink { int fd; uint64_t written, limit; } sink{ out.fd, 0, entry.m_uncomp_size };
        auto write_chunk = [](void * arg, mz_uint64 offset, const void * p, size_t n) -> size_t {
            auto & s = *static_cast<Sink *>(arg);
            if (s.written != offset || n > s.limit - s.written || !write_all(s.fd, (const char *) p, n)) return 0;
            s.written += n;
            return n;
        };
        if (out.fd < 0 || !mz_zip_reader_extract_to_callback(z, i, write_chunk, &sink, 0) ||
            sink.written != sink.limit || !out.finish()) return false;
        // A restrictive umask can silently strip the execute bits the launcher needs.
        if (mode == 0755 && (fs::status(path).permissions() & fs::perms::all) != static_cast<fs::perms>(0755)) {
            if (::chmod(path.c_str(), 0755) != 0) return false;
        }
    }
    const auto root = stage / title;
    for (auto file : { "eboot.bin", "sce_module/libc.prx", "sce_sys/icon0.png", "assets/fonts/manrope-500.huifont" }) {
        if (!fs::is_regular_file(root / file) || !fs::file_size(root / file)) return false;
    }
    return matches(root, version);
}

// Only clean a staging directory created by this attempt. The previous title
// lives beside it, outside the home screen's scan path, even on rollback failure.
struct Staging {
    fs::path path;
    ~Staging() {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::remove(path.parent_path(), ec);  // only if empty
    }
};
}  // namespace

UpdateView AppUpdater::check_release() {
    std::string text;
    bool overflow = false;
    const auto r = https_get(latest, "", [&](const char * p, size_t n) {
        if (text.size() + n > (512u << 10)) { overflow = true; return false; }
        text.append(p, n);
        return true;
    }, -1, 64u << 10, [](const std::string & url) { return url == latest; });
    if (overflow || r.status != 200 || !r.error.empty()) return failed("Could not check GitHub. Try again later.");
    const Json j = Json::parse(text, nullptr, false);
    if (!j.is_object() || !j.contains("draft") || j["draft"] != false || !j.contains("prerelease") ||
        j["prerelease"] != false || !j.contains("tag_name") || !j["tag_name"].is_string()) {
        return failed("Invalid release information");
    }
    auto tag = j["tag_name"].get<std::string>();
    Version current, remote;
    if (!tag.starts_with('v') || !parse_version(tag.substr(1), remote) || !parse_version(current_, current)) {
        return failed("Invalid release version");
    }
    if (remote <= current) return { UpdateState::current, {}, "PS5LM " + current_ + " is up to date" };
    const std::string name = "ps5lm-app-" + tag + ".zip";
    if (j.contains("assets") && j["assets"].is_array()) {
        for (const auto & a : j["assets"]) {
            if (!a.is_object() || !a.contains("name") || a["name"] != name ||
                !a.contains("size") || !a["size"].is_number_unsigned() ||
                !a.contains("digest") || !a["digest"].is_string()) continue;
            const auto digest = a["digest"].get<std::string>();
            const auto bytes = a["size"].get<uint64_t>();
            if (!bytes || bytes > (128ull << 20) || digest.size() != 71 || !digest.starts_with("sha256:") ||
                digest.find_first_not_of("0123456789abcdef", 7) != std::string::npos) continue;
            bytes_ = bytes;
            digest_ = digest.substr(7);
            return { UpdateState::available, tag.substr(1), "Select again to review the update" };
        }
    }
    return failed("No verified app ZIP for this release");
}

UpdateView AppUpdater::install_release() {
    Version current, remote;
    const auto & version = view_.version;
    const fs::path data(data_root()), home = data.parent_path() / "homebrew", app = home / title;
    const fs::path mounted = sandbox_path("/app0");
    if (app_storage() || !parse_version(current_, current) || !parse_version(version, remote) || remote <= current ||
        fs::is_symlink(data) || fs::is_symlink(home) || fs::is_symlink(app) || !matches(app, current) ||
        !matches(mounted, current) || fs::file_size(app / "eboot.bin") != fs::file_size(mounted / "eboot.bin") ||
        ::access(home.c_str(), W_OK) != 0) return failed("Needs a writable /data/homebrew/PPSA99575 installation");

    const auto updates = data / "updates", work = updates / ("v" + current_), stage = work / "stage";
    const auto backup = work / "previous", next = stage / title, zip = stage / "release.zip";
    if (fs::is_symlink(updates)) return failed("Invalid update folder");
    fs::create_directory(updates);
    if (!fs::create_directory(work)) return failed("Check the previous update in /data/PS5LM/updates first");
    if (!fs::create_directory(stage)) return failed("Cannot stage this update");
    Staging cleanup{ stage };
    const auto tag = "v" + version;
    const auto url = releases + tag + "/ps5lm-app-" + tag + ".zip";
    File file{ ::open(zip.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600) };
    if (file.fd < 0) return failed("Cannot save this update");
    uint64_t written = 0;
    bool stopped = false;
    const auto r = https_get(url, "", [&](const char * p, size_t n) {
        if (n > bytes_ - written || !write_all(file.fd, p, n)) { stopped = true; return false; }
        written += n;
        return true;
    }, -1, 256u << 10, asset_url);
    if (stopped || r.status != 200 || !r.error.empty() || written != bytes_) return failed("Download incomplete. Check space and network.");
    if (!verified(file.fd, bytes_, digest_)) return failed("The update did not match its SHA-256");
    if (!unpack(file.fd, bytes_, stage, remote) || !file.finish()) return failed("Cannot unpack or validate this update");

    // Prepare every path and message before the two renames. Never copy over
    // the running executable. A mounted or read-only title may refuse the move.
    UpdateView success{ UpdateState::installed, version, "Installed " + tag + ". Close PS5LM and reopen it from Home." };
    if (!matches(app, current) || ::rename(app.c_str(), backup.c_str()) != 0) {
        return failed("Cannot move this install. Update manually.");
    }
    if (::rename(next.c_str(), app.c_str()) != 0) {
        if (::rename(backup.c_str(), app.c_str()) != 0) return failed("Restore previous from /data/PS5LM/updates");
        return failed("Could not install. Previous version restored.");
    }
    return success;
}

AppUpdater::~AppUpdater() { if (worker_.joinable()) worker_.join(); }

void AppUpdater::check() {
    if (worker_.joinable() || view_.state == UpdateState::installed) return;
    view_ = { UpdateState::checking, {}, "Checking GitHub for a newer release..." };
    start(false);
}

void AppUpdater::install(const std::string & confirmed_version) {
    if (worker_.joinable() || view_.state != UpdateState::available || confirmed_version != view_.version) return;
    view_.state = UpdateState::installing;
    view_.note = "Downloading and verifying PS5LM " + view_.version;
    start(true);
}

void AppUpdater::start(bool install) {
    done_ = false;
    try {
        worker_ = std::thread([this, install] {
            try {
                result_ = install ? install_release() : check_release();
            } catch (const std::exception &) {
                result_ = failed(install ? "Check free space and app folder permissions" : "Could not read this release");
            }
            done_ = true;
        });
    } catch (const std::exception &) {
        view_ = failed("Could not start the updater");
    }
}

bool AppUpdater::poll() {
    if (!done_) return false;
    worker_.join();
    done_ = false;
    view_ = std::move(result_);
    return true;
}
}  // namespace ps5lm
