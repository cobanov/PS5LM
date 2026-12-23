// What the user can change on the Settings page, kept in
// /data/PS5LM/settings.json. Unknown or missing keys keep their defaults, so
// an old file still loads after a new setting is added.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>

namespace ps5lm {

struct Settings {
    bool        auto_load = false;  // load default_model at launch
    std::string default_model;      // a path from the library, or empty
    uint32_t    ctx_cap   = 65536;  // the planner's longest context
    std::string kv_type   = "auto"; // "auto", "f16", "q8_0", "q8_0/q4_0" or "q4_0"
    std::string disk_cache = "off"; // "off", "auto", or "on"
    uint32_t    disk_cache_mib = 4096; // SSD prompt cache limit (MiB)
    bool        sounds    = true;
    bool        tools     = true;   // file tools in the browser chat, inside the scratch folder
    bool        introspect = false;  // POST /v1/introspect: raw logits and activations (off by default)
    uint32_t    scratch_limit_gib = 2;  // warn when the scratch folder grows past this
    std::string download_dir = "/data/PS5LM/models";  // where the market saves models
    bool        report_kernel_log = false;  // the debug report includes the kernel log
    bool        report_explained  = false;  // what a debug report holds was shown before the first

    bool operator==(const Settings &) const = default;
};

Settings load_settings(const char * path);
bool     save_settings(const char * path, const Settings & s);

// Writes a small file as a whole: a new file beside it first, then a rename, so
// a crash or a full drive leaves the old one and never half of the new one.
bool write_whole(const std::string & path, const std::string & text);

}  // namespace ps5lm
