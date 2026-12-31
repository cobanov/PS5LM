// SPDX-License-Identifier: GPL-3.0-or-later
#include "settings.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <unistd.h>

namespace ps5lm {

namespace {

void read_bool(const nlohmann::json & j, const char * key, bool & out) {
    const auto it = j.find(key);
    if (it != j.end() && it->is_boolean()) {
        out = it->get<bool>();
    }
}

void read_u32(const nlohmann::json & j, const char * key, uint32_t & out) {
    const auto it = j.find(key);
    if (it == j.end()) {
        return;
    }
    if (it->is_number_unsigned()) {
        const uint64_t v = it->get<uint64_t>();
        if (v <= std::numeric_limits<uint32_t>::max()) {
            out = (uint32_t) v;
        }
    } else if (it->is_number_integer()) {
        const int64_t v = it->get<int64_t>();
        if (v >= 0 && (uint64_t) v <= std::numeric_limits<uint32_t>::max()) {
            out = (uint32_t) v;
        }
    }
}

void read_string(const nlohmann::json & j, const char * key, std::string & out) {
    const auto it = j.find(key);
    if (it != j.end() && it->is_string()) {
        out = it->get<std::string>();
    }
}

}  // namespace

std::string make_api_key() {
    static const char letters[] = "abcdefghijkmnpqrstuvwxyz23456789";  // 32: no l, o, 0 or 1
    std::string key;
    try {
        std::random_device random;
        while (key.size() < 24) {
            key += letters[random() % 32];
        }
    } catch (const std::exception &) {
        return {};
    }
    // The same number each time is not a key.
    return key.find_first_not_of(key[0]) == std::string::npos ? std::string() : key;
}

std::string own_api_key(const Settings & s, const std::vector<std::string> & args, const std::string & env) {
    std::string keys = s.api_key;
    for (size_t i = 0; keys.empty() && i + 1 < args.size(); ++i) {
        if (args[i] == "--api-key") {
            keys = args[i + 1];
        }
    }
    if (keys.empty()) {
        keys = env;
    }
    return keys.substr(0, keys.find(','));
}

Settings load_settings(const char * path) {
    Settings      s;
    std::ifstream in(path);
    if (!in) {
        return s;
    }
    const nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
    if (!j.is_object()) {
        return s;
    }
    read_bool(j, "auto_load", s.auto_load);
    read_bool(j, "check_updates", s.check_updates);
    read_string(j, "default_model", s.default_model);
    read_u32(j, "ctx_cap", s.ctx_cap);
    read_string(j, "kv_type", s.kv_type);
    read_string(j, "disk_cache", s.disk_cache);
    read_u32(j, "disk_cache_mib", s.disk_cache_mib);
    read_bool(j, "sounds", s.sounds);
    read_bool(j, "tools", s.tools);
    read_string(j, "api_key", s.api_key);
    read_bool(j, "introspect", s.introspect);
    read_u32(j, "scratch_limit_gib", s.scratch_limit_gib);
    read_string(j, "download_dir", s.download_dir);
    read_bool(j, "report_kernel_log", s.report_kernel_log);
    read_bool(j, "report_explained", s.report_explained);

    const Settings defaults;
    if (s.ctx_cap == 0) {
        s.ctx_cap = defaults.ctx_cap;
    } else {
        s.ctx_cap = std::clamp<uint32_t>(s.ctx_cap, 4096u, 262144u);
    }
    s.disk_cache_mib    = std::clamp<uint32_t>(s.disk_cache_mib, 2048u, 32768u);
    s.scratch_limit_gib = std::max<uint32_t>(1u, s.scratch_limit_gib);
    if (s.kv_type != "auto" && s.kv_type != "f16" && s.kv_type != "q8_0" &&
        s.kv_type != "q8_0/q4_0" && s.kv_type != "q4_0") {
        s.kv_type = defaults.kv_type;
    }
    if (s.disk_cache != "off" && s.disk_cache != "auto" && s.disk_cache != "on") {
        s.disk_cache = defaults.disk_cache;
    }
    // One typed into the file: only what a header and the server's list of keys can hold.
    std::erase_if(s.api_key, [](char c) { return c <= ' ' || c > '~' || c == ',' || c == '"'; });
    if (s.download_dir.empty()) {
        s.download_dir = defaults.download_dir;
    }
    return s;
}

bool save_settings(const char * path, const Settings & s) {
    const nlohmann::json j = {
        { "auto_load", s.auto_load }, { "default_model", s.default_model }, { "ctx_cap", s.ctx_cap },
        { "check_updates", s.check_updates },
        { "kv_type", s.kv_type },     { "disk_cache", s.disk_cache }, { "disk_cache_mib", s.disk_cache_mib },
        { "sounds", s.sounds },       { "tools", s.tools },
        { "api_key", s.api_key },     { "introspect", s.introspect },
        { "scratch_limit_gib", s.scratch_limit_gib }, { "download_dir", s.download_dir },
        { "report_kernel_log", s.report_kernel_log }, { "report_explained", s.report_explained },
    };
    // A file name that is not UTF-8 gets replacement characters: dump() would throw.
    return write_whole(path, j.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) + "\n");
}

bool write_whole(const std::string & path, const std::string & text) {
    const std::string part = path + ".tmp";
    std::FILE * f = std::fopen(part.c_str(), "wb");
    bool ok = f && std::fwrite(text.data(), 1, text.size(), f) == text.size();
    // On the drive before the rename, or a power loss could leave the new name empty.
    ok = f && std::fflush(f) == 0 && fsync(fileno(f)) == 0 && ok;
    ok = f && std::fclose(f) == 0 && ok;
    if (!ok) {
        std::remove(part.c_str());
        return false;
    }
    if (std::rename(part.c_str(), path.c_str()) == 0) {
        return true;
    }
    // A drive that does not rename over a file: written in place, as before.
    std::remove(part.c_str());
    std::ofstream out(path, std::ios::binary);
    out << text;
    out.close();
    return (bool) out;
}

}  // namespace ps5lm
