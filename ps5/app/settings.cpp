// SPDX-License-Identifier: GPL-3.0-or-later
#include "settings.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <limits>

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
    read_string(j, "default_model", s.default_model);
    read_u32(j, "ctx_cap", s.ctx_cap);
    read_string(j, "kv_type", s.kv_type);
    read_string(j, "disk_cache", s.disk_cache);
    read_u32(j, "disk_cache_mib", s.disk_cache_mib);
    read_bool(j, "sounds", s.sounds);
    read_bool(j, "tools", s.tools);
    read_bool(j, "introspect", s.introspect);
    read_u32(j, "scratch_limit_gib", s.scratch_limit_gib);
    read_string(j, "download_dir", s.download_dir);
    read_bool(j, "report_kernel_log", s.report_kernel_log);
    read_bool(j, "report_explained", s.report_explained);
    return s;
}

bool save_settings(const char * path, const Settings & s) {
    const nlohmann::json j = {
        { "auto_load", s.auto_load }, { "default_model", s.default_model }, { "ctx_cap", s.ctx_cap },
        { "kv_type", s.kv_type },     { "disk_cache", s.disk_cache }, { "disk_cache_mib", s.disk_cache_mib },
        { "sounds", s.sounds },       { "tools", s.tools },
        { "introspect", s.introspect },
        { "scratch_limit_gib", s.scratch_limit_gib }, { "download_dir", s.download_dir },
        { "report_kernel_log", s.report_kernel_log }, { "report_explained", s.report_explained },
    };
    std::ofstream out(path);
    out << j.dump(2) << "\n";
    return (bool) out;
}

}  // namespace ps5lm
