// Host check for settings.cpp: malformed JSON types/overflows never crash load_settings().
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -I third_party/llama.cpp/vendor ps5/app/settings_test.cpp ps5/app/settings.cpp -o build/settings_test
// SPDX-License-Identifier: GPL-3.0-or-later
#include "settings.hpp"

#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

int main() {
    char dir[] = "/tmp/settings_test.XXXXXX";
    assert(mkdtemp(dir));
    const std::string path = std::string(dir) + "/settings.json";

    const ps5lm::Settings defaults;
    assert(!defaults.check_updates);

    // 1. Missing file returns defaults cleanly.
    assert(ps5lm::load_settings(path.c_str()) == defaults);

    // 2. Roundtrip including asymmetric q8_0/q4_0 KV setting.
    ps5lm::Settings custom;
    custom.auto_load         = true;
    custom.check_updates     = true;
    custom.default_model     = "/data/PS5LM/models/Qwen3.5-9B.gguf";
    custom.ctx_cap           = 24576;
    custom.kv_type           = "q8_0/q4_0";
    custom.disk_cache        = "auto";
    custom.disk_cache_mib    = 8192;
    custom.sounds            = false;
    custom.tools             = false;
    custom.api_key           = "abcdefghijkmnpqrstuvwxyz";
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
            "check_updates": "true",
            "default_model": 42,
            "ctx_cap": -1,
            "kv_type": null,
            "disk_cache": false,
            "disk_cache_mib": 4294967296,
            "sounds": 1,
            "tools": [true],
            "introspect": "true",
            "api_key": 12345678,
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

    // 7. Semantic clamping and allowlisting on load.
    {
        std::ofstream out(path);
        out << R"({
            "ctx_cap": 0,
            "disk_cache_mib": 0,
            "scratch_limit_gib": 0,
            "kv_type": "bogus",
            "disk_cache": "bogus",
            "download_dir": ""
        })";
    }
    const ps5lm::Settings clamped_low = ps5lm::load_settings(path.c_str());
    assert(clamped_low.ctx_cap == defaults.ctx_cap);  // 0 -> default 65536
    assert(clamped_low.disk_cache_mib == 2048);
    assert(clamped_low.scratch_limit_gib == 1);
    assert(clamped_low.kv_type == "auto");
    assert(clamped_low.disk_cache == "off");
    assert(clamped_low.download_dir == defaults.download_dir);

    {
        std::ofstream out(path);
        out << R"({
            "ctx_cap": 1024,
            "disk_cache_mib": 65536,
            "scratch_limit_gib": 4,
            "kv_type": "",
            "disk_cache": ""
        })";
    }
    const ps5lm::Settings clamped_bounds = ps5lm::load_settings(path.c_str());
    assert(clamped_bounds.ctx_cap == 4096);
    assert(clamped_bounds.disk_cache_mib == 32768);
    assert(clamped_bounds.scratch_limit_gib == 4);
    assert(clamped_bounds.kv_type == "auto");
    assert(clamped_bounds.disk_cache == "off");

    {
        std::ofstream out(path);
        out << R"({
            "ctx_cap": 524288,
            "disk_cache_mib": 16384,
            "kv_type": "q4_0",
            "disk_cache": "on"
        })";
    }
    const ps5lm::Settings clamped_hi = ps5lm::load_settings(path.c_str());
    assert(clamped_hi.ctx_cap == 262144);
    assert(clamped_hi.disk_cache_mib == 16384);
    assert(clamped_hi.kv_type == "q4_0");
    assert(clamped_hi.disk_cache == "on");

    // A key somebody typed keeps only what a header can carry; the screen shows the same.
    {
        std::ofstream out(path);
        out << R"({ "api_key": " my,ke\"y\r\nX-Evil: 1\u00e9 " })";
    }
    assert(ps5lm::load_settings(path.c_str()).api_key == "mykeyX-Evil:1");

    // A new key: 24 characters, another one each time.
    const std::string key = ps5lm::make_api_key();
    assert(key.size() == 24 && key != ps5lm::make_api_key());
    assert(key.find_first_not_of("abcdefghijkmnpqrstuvwxyz23456789") == std::string::npos);

    // Which key the dashboard's own requests send.
    const std::vector<std::string> args = { "-c", "4096", "--api-key", "from-args,second" };
    assert(ps5lm::own_api_key(custom, args, "from-env") == custom.api_key);
    assert(ps5lm::own_api_key(defaults, args, "from-env") == "from-args");
    assert(ps5lm::own_api_key(defaults, { "--api-key" }, "from-env,second") == "from-env");
    assert(ps5lm::own_api_key(defaults, {}, "").empty());

    // A model file name that is not UTF-8 is saved with replacement characters; the
    // other settings stay. It threw after emptying the file.
    ps5lm::Settings odd = custom;
    odd.default_model   = "/mnt/usb0/mod\xE8le.gguf";
    assert(ps5lm::save_settings(path.c_str(), odd));
    const ps5lm::Settings back = ps5lm::load_settings(path.c_str());
    assert(back.ctx_cap == custom.ctx_cap && back.kv_type == custom.kv_type && !back.sounds);
    assert(back.default_model.find("/mnt/usb0/mod") == 0);

    // A save that cannot be written keeps the settings there were: the new file's
    // place is taken by a folder.
    const std::string part = path + ".tmp";
    assert(access(part.c_str(), F_OK) != 0);
    assert(mkdir(part.c_str(), 0755) == 0);
    assert(!ps5lm::save_settings(path.c_str(), defaults));
    assert(ps5lm::load_settings(path.c_str()).ctx_cap == custom.ctx_cap);
    rmdir(part.c_str());

    unlink(path.c_str());
    rmdir(dir);
    std::puts("settings_test: ok");
    return 0;
}
