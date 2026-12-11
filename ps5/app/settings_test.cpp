// Host check for settings.cpp: malformed JSON types/overflows never crash load_settings().
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -I third_party/llama.cpp/vendor \
//       ps5/app/settings_test.cpp ps5/app/settings.cpp -o build/settings_test
// SPDX-License-Identifier: GPL-3.0-or-later
#include "settings.hpp"

#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>
#include <unistd.h>

int main() {
    char dir[] = "/tmp/settings_test.XXXXXX";
    assert(mkdtemp(dir));
    const std::string path = std::string(dir) + "/settings.json";

    const ps5lm::Settings defaults;

    // 1. Missing file returns defaults cleanly.
    assert(ps5lm::load_settings(path.c_str()) == defaults);

    // 2. Roundtrip including asymmetric q8_0/q4_0 KV setting.
    ps5lm::Settings custom;
    custom.auto_load         = true;
    custom.default_model     = "/data/PS5LM/models/Qwen3.5-9B.gguf";
    custom.ctx_cap           = 24576;
    custom.kv_type           = "q8_0/q4_0";
    custom.disk_cache        = "auto";
    custom.disk_cache_mib    = 8192;
    custom.sounds            = false;
    custom.tools             = false;
    custom.introspect        = true;
    custom.scratch_limit_gib = 10;
    custom.download_dir      = "/mnt/usb0/models";
    custom.report_kernel_log = true;
    custom.report_explained  = true;
    assert(ps5lm::save_settings(path.c_str(), custom));
    assert(ps5lm::load_settings(path.c_str()) == custom);

    // 3. Corrupt JSON text returns defaults.
    {
        std::ofstream out(path);
        out << "{ not valid json !!!";
    }
    assert(ps5lm::load_settings(path.c_str()) == defaults);

    // 4. Non-object top-level JSON returns defaults.
    {
        std::ofstream out(path);
        out << "[1, 2, 3]";
    }
    assert(ps5lm::load_settings(path.c_str()) == defaults);

    // 5. Wrong field types, nulls, negative ints, floats, and uint32 overflow never throw or corrupt defaults.
    {
        std::ofstream out(path);
        out << R"({
            "auto_load": "yes",
            "default_model": 42,
            "ctx_cap": -1,
            "kv_type": null,
            "disk_cache": false,
            "disk_cache_mib": 4294967296,
            "sounds": 1,
            "tools": [true],
            "introspect": "true",
            "scratch_limit_gib": 3.5,
            "download_dir": {"path": "/data"},
            "report_kernel_log": null,
            "report_explained": 0
        })";
    }
    assert(ps5lm::load_settings(path.c_str()) == defaults);

    // 6. Partial valid fields apply while invalid siblings keep their defaults.
    {
        std::ofstream out(path);
        out << R"({
            "auto_load": true,
            "ctx_cap": 49152,
            "kv_type": "q8_0/q4_0",
            "disk_cache_mib": "bad",
            "sounds": false
        })";
    }
    const ps5lm::Settings partial = ps5lm::load_settings(path.c_str());
    assert(partial.auto_load == true);
    assert(partial.ctx_cap == 49152);
    assert(partial.kv_type == "q8_0/q4_0");
    assert(partial.disk_cache_mib == defaults.disk_cache_mib);
    assert(partial.sounds == false);
    assert(partial.download_dir == defaults.download_dir);

    unlink(path.c_str());
    rmdir(dir);
    std::puts("settings_test: ok");
    return 0;
}
