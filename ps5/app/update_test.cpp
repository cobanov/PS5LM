// Host tests, run through tests/app_update_test.py. Network and storage are local fixtures.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "update.hpp"
#include "fetch.hpp"
#include "storage.hpp"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sys/stat.h>

using namespace ps5lm;
using namespace std::chrono_literals;
namespace fs = std::filesystem;
static fs::path root, app, archive;
static std::string data, metadata;
static int downloads = 0, checks = 0;
static bool restricted = false, fail_swap = false, fail_restore = false;

extern "C" int __real_rename(const char *, const char *);
extern "C" int __wrap_rename(const char * from, const char * to) {
    if (fail_swap && std::string(from).ends_with("stage/PPSA99575")) return -1;
    if (fail_restore && std::string(from).ends_with("/previous")) return -1;
    return __real_rename(from, to);
}

namespace ps5lm {
const std::string & data_root() { return data; }
bool app_storage() { return restricted; }
std::string sandbox_path(const std::string & name) { assert(name == "/app0"); return app.string(); }

FetchResult https_get(const std::string & url, const std::string &, const std::function<bool(const char *, size_t)> & sink,
                      int, size_t, UrlCheck allowed) {
    assert(allowed && allowed(url) && !allowed("http://github.com/") && !allowed("https://github.com.example.org/"));
    FetchResult r;
    r.status = 200;
    if (url == "https://api.github.com/repos/cobanov/PS5LM/releases/latest") {
        ++checks;
        assert(!allowed("https://release-assets.githubusercontent.com/redirect"));
        sink(metadata.data(), metadata.size());
    } else {
        assert(url == "https://github.com/cobanov/PS5LM/releases/download/v0.13.0/ps5lm-app-v0.13.0.zip");
        assert(allowed("https://release-assets.githubusercontent.com/file"));
        ++downloads;
        std::ifstream in(archive, std::ios::binary);
        char buf[8192];
        while (in.read(buf, sizeof(buf)) || in.gcount()) if (!sink(buf, in.gcount())) break;
    }
    return r;
}
}  // namespace ps5lm

static void wait_for(AppUpdater & updater, UpdateState state) {
    const auto end = std::chrono::steady_clock::now() + 30s;
    while (!updater.poll()) {
        assert(std::chrono::steady_clock::now() < end);
        std::this_thread::sleep_for(1ms);
    }
    if (updater.view().state != state) std::fprintf(stderr, "%s\n", updater.view().note.c_str());
    assert(updater.view().state == state && !updater.poll());
}

static nlohmann::json release(const std::string & fixture) {
    archive = root / (fixture + ".zip");
    std::string digest;
    std::ifstream(root / (fixture + ".sha")) >> digest;
    nlohmann::json asset = { { "name", "ps5lm-app-v0.13.0.zip" }, { "size", fs::file_size(archive) },
                             { "digest", "sha256:" + digest } };
    return { { "tag_name", "v0.13.0" }, { "draft", false }, { "prerelease", false }, { "assets", { asset } } };
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    root = argv[1];
    data = (root / "PS5LM").string();
    app = root / "homebrew/PPSA99575";
    const auto work = root / "PS5LM/updates/v0.9.0";
    fs::create_directories(app / "sce_sys");
    fs::create_directories(root / "PS5LM/models");
    std::ofstream(app / "sce_sys/param.json") << R"({"titleId":"PPSA99575","contentVersion":"01.009.000"})";
    std::ofstream(app / "eboot.bin") << "old";
    std::ofstream(root / "PS5LM/models/keep.gguf") << "keep";

    UpdatePrompt prompt;
    const auto t = UpdatePrompt::Clock::now();
    assert(!prompt.answer(true, false, t));
    prompt.open(t);
    assert(prompt.remaining(t) == 60 && prompt.remaining(t + 59999ms) == 1);
    assert(!prompt.answer(true, false, t + 60s) && !prompt.visible());
    prompt.open(t);
    assert(!prompt.answer(false, false, t + 61s) && !prompt.visible());
    prompt.open(t);
    assert(!prompt.answer(false, true, t + 1s) && !prompt.visible());
    prompt.open(t);
    assert(prompt.answer(true, false, t + 59999ms) && !prompt.visible());

    AppUpdater updater("0.9.0");
    updater.install("0.13.0");
    assert(checks == 0 && downloads == 0);
    auto check = [&](const nlohmann::json & j, UpdateState state) {
        metadata = j.dump();
        const int before = checks;
        updater.check();
        updater.check();
        wait_for(updater, state);
        assert(checks == before + 1);
    };
    auto good = release("good");
    for (const auto & tag : { "v0.9.0", "v0.8.99", "v0.10.0-beta", "v01.2.3", "v1.2", "v999999.0.0" }) {
        auto j = good;
        j["tag_name"] = tag;
        check(j, std::string(tag).starts_with("v0.9") || std::string(tag).starts_with("v0.8") ? UpdateState::current : UpdateState::failed);
    }
    for (auto key : { "draft", "prerelease" }) {
        auto j = good;
        j[key] = true;
        check(j, UpdateState::failed);
    }
    auto missing = good;
    missing["assets"][0].erase("digest");
    check(missing, UpdateState::failed);
    check(good, UpdateState::available);
    updater.install("0.14.0");
    assert(updater.view().state == UpdateState::available && downloads == 0);
    restricted = true;
    updater.install("0.13.0");
    wait_for(updater, UpdateState::failed);
    restricted = false;
    assert(downloads == 0);

    for (std::string name : { "broken", "traversal", "link", "old", "wrong", "hash", "size", "rollback" }) {
        fail_swap = name == "rollback";
        auto j = release(fail_swap || name == "hash" || name == "size" ? "good" : name);
        if (name == "hash") j["assets"][0]["digest"] = "sha256:" + std::string(64, '0');
        if (name == "size") j["assets"][0]["size"] = 1;
        check(j, UpdateState::available);
        updater.install("0.13.0");
        wait_for(updater, UpdateState::failed);
        assert(!fs::exists(work) && fs::file_size(app / "eboot.bin") == 3);
        assert(!fs::exists(root / "outside") && !fs::exists(root / "PS5LM/updates/outside"));
    }
    // If even rollback fails, leave the complete original available for recovery.
    fail_restore = true;
    check(release("good"), UpdateState::available);
    updater.install("0.13.0");
    wait_for(updater, UpdateState::failed);
    assert(!fs::exists(app) && !fs::exists(work / "stage") && fs::file_size(work / "previous/eboot.bin") == 3);
    fail_swap = fail_restore = false;
    fs::rename(work / "previous", app);
    fs::remove(work);
    check(release("good"), UpdateState::available);
    const auto mask = umask(0077);
    updater.install("0.13.0");
    wait_for(updater, UpdateState::installed);
    umask(mask);
    assert(fs::file_size(app / "eboot.bin") > 3 && fs::file_size(work / "previous/eboot.bin") == 3);
    assert(!fs::exists(work / "stage") && fs::file_size(root / "PS5LM/models/keep.gguf") == 4);
    for (const auto file : { "eboot.bin", "sce_module/libc.prx" }) {
        assert((fs::status(app / file).permissions() & fs::perms::all) == static_cast<fs::perms>(0755));
    }
    std::puts("update_test: ok");
}
