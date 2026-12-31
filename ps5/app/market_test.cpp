// Host check for market.cpp: split GGUF sibling summing, oversized candidate retention,
// cached ModelInfo planning, and Market::replan() without network refetch.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "fetch.hpp"
#include "ftp_writer.hpp"
#include "market.hpp"
#include "storage.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

struct Gguf {
    std::string kvs;
    uint64_t    n = 0;
    template <class T> static std::string raw(T v) { return std::string((const char *) &v, sizeof(v)); }
    static std::string str(const std::string & v) { return raw<uint64_t>(v.size()) + v; }
    Gguf & kv(const std::string & k, const std::string & v) { kvs += str(k) + raw<uint32_t>(8) + str(v); n++; return *this; }
    Gguf & kv(const std::string & k, uint32_t v) { kvs += str(k) + raw<uint32_t>(4) + raw(v); n++; return *this; }
    std::string bytes() const { return "GGUF" + raw<uint32_t>(3) + raw<uint64_t>(0) + raw(n) + kvs; }
};

std::atomic<int> g_http_calls{ 0 };
std::string      g_tree_json;
std::string      g_head_bytes;
std::string      g_search_json = R"([{"id":"test/split-moe","downloads":100}])";
std::string      g_last_url;       // of a file, read once the threads are done
std::string      g_payload;        // what a "payload" file holds
std::function<void()> g_on_payload;  // run once its bytes were handed over
std::atomic<bool> g_hold_search{ false };

}  // namespace

namespace ps5lm {

int https_template() { return 0; }

void FtpWriter::close() {}
bool FtpWriter::write_at(const std::string &, uint64_t, const char *, size_t, std::string &) { return false; }
bool connect_ftp_writer(FtpWriter &, std::string &, bool) { return false; }
bool ftp_disk_full(const std::string &) { return false; }

FetchResult https_get(const std::string & url, const std::string & /*range*/,
                      const std::function<bool(const char *, size_t)> & sink, int /*tmpl*/, size_t /*buffer*/, UrlCheck) {
    g_http_calls.fetch_add(1);
    FetchResult r;
    std::string body;
    if (url.find("/api/models?filter=gguf") != std::string::npos) {
        while (g_hold_search) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        body = g_search_json;
    } else if (url.find("/tree/main") != std::string::npos) {
        body = g_tree_json;
    } else if (url.find("payload") != std::string::npos) {
        g_last_url = url;
        r.status = 206;
        r.bytes  = g_payload.size();
        sink(g_payload.data(), g_payload.size());
        if (g_on_payload) {
            g_on_payload();
        }
        return r;
    } else if (url.find("/resolve/main/") != std::string::npos) {
        body = g_head_bytes;
    } else {
        r.status = 404;
        return r;
    }
    r.status = 200;
    r.length = (int64_t) body.size();
    r.bytes  = body.size();
    if (!body.empty()) {
        sink(body.data(), body.size());
    }
    return r;
}

}  // namespace ps5lm

int main() {
    char tmpdir[] = "/tmp/market_test.XXXXXX";
    assert(mkdtemp(tmpdir));
    ps5lm::set_data_root(tmpdir);

    // 1. parse_tree(): sum sibling split GGUF shards in arbitrary order while preserving shard 1 `bytes`,
    // ignoring mmproj, and NOT pre-rejecting oversized candidates before header inspection.
    const uint64_t gib = 1073741824ull;
    g_tree_json = std::string(R"([
        {"path":"Q4_K_M/Split-Q4_K_M-00002-of-00003.gguf","size":300,"lfs":{"oid":"b","size":)") +
                  std::to_string(4ull * gib) + R"(}},
        {"path":"Q4_K_M/Split-Q4_K_M-00001-of-00003.gguf","size":300,"lfs":{"oid":"a","size":)" +
                  std::to_string(2ull * gib) + R"(}},
        {"path":"Q4_K_M/Split-Q4_K_M-00003-of-00003.gguf","size":300,"lfs":{"oid":"c","size":)" +
                  std::to_string(2ull * gib) + R"(}},
        {"path":"mmproj-Split-F16.gguf","size":100,"lfs":{"oid":"d","size":500000000}},
        {"path":"Big-MoE-Q4_K_M.gguf","size":100,"lfs":{"oid":"e","size":)" +
                  std::to_string(20ull * gib) + R"(}}
    ])";

    const auto parsed = ps5lm::Market::parse_tree(g_tree_json);
    assert(parsed.size() == 2);
    assert(parsed[0].name == "Q4_K_M/Split-Q4_K_M-00001-of-00003.gguf");
    assert(parsed[0].sha256 == "a");
    assert(parsed[0].bytes == 2ull * gib);
    assert(parsed[0].total_bytes == 8ull * gib);
    assert(parsed[0].fits == -1);
    assert(parsed[0].shards.size() == 3);
    assert(parsed[0].split_parts_found == 3 && parsed[0].split_parts_total == 3);
    assert(parsed[0].shards[0].path == "Q4_K_M/Split-Q4_K_M-00001-of-00003.gguf" &&
           parsed[0].shards[0].name == "Split-Q4_K_M-00001-of-00003.gguf" &&
           parsed[0].shards[0].sha == "a" && parsed[0].shards[0].bytes == 2ull * gib);
    assert(parsed[0].shards[1].path == "Q4_K_M/Split-Q4_K_M-00002-of-00003.gguf" &&
           parsed[0].shards[1].name == "Split-Q4_K_M-00002-of-00003.gguf" &&
           parsed[0].shards[1].sha == "b" && parsed[0].shards[1].bytes == 4ull * gib);
    assert(parsed[0].shards[2].path == "Q4_K_M/Split-Q4_K_M-00003-of-00003.gguf" &&
           parsed[0].shards[2].name == "Split-Q4_K_M-00003-of-00003.gguf" &&
           parsed[0].shards[2].sha == "c" && parsed[0].shards[2].bytes == 2ull * gib);
    assert(parsed[1].name == "Big-MoE-Q4_K_M.gguf");
    assert(parsed[1].bytes == 20ull * gib && parsed[1].total_bytes == 20ull * gib);
    assert(parsed[1].shards.empty());
    assert(parsed[1].fits == -1);  // oversized MoE candidate is NOT pre-rejected pre-header

    // Case-insensitive -OF- / .GGUF group normalization and of == 0 underflow guard:
    const std::string ci_tree = std::string(R"([
        {"path":"Sub/Mix-00002-OF-00002.GGUF","size":100,"lfs":{"oid":"s2","size":)") +
                                std::to_string(3ull * gib) + R"(}},
        {"path":"sub/mix-00001-of-00002.gguf","size":100,"lfs":{"oid":"s1","size":)" +
                                std::to_string(2ull * gib) + R"(}},
        {"path":"-of-00002.gguf","size":100,"lfs":{"oid":"bad","size":1024}}
    ])";
    const auto ci_parsed = ps5lm::Market::parse_tree(ci_tree);
    assert(ci_parsed.size() == 2);
    assert(ci_parsed[0].name == "sub/mix-00001-of-00002.gguf");
    assert(ci_parsed[0].bytes == 2ull * gib && ci_parsed[0].total_bytes == 5ull * gib);
    assert(ci_parsed[0].shards.size() == 2);
    assert(ci_parsed[0].shards[0].sha == "s1" && ci_parsed[0].shards[1].sha == "s2");
    assert(ci_parsed[1].name == "-of-00002.gguf" && ci_parsed[1].shards.empty());

    // jobs_for() produces all shards in order for split GGUFs and 1 job for single files:
    const auto split_jobs = ps5lm::Market::jobs_for("test/split-moe", parsed[0], tmpdir);
    assert(split_jobs.size() == 3);
    assert(split_jobs[0].file == "Q4_K_M/Split-Q4_K_M-00001-of-00003.gguf" && split_jobs[0].bytes == 2ull * gib);
    assert(split_jobs[1].file == "Q4_K_M/Split-Q4_K_M-00002-of-00003.gguf" && split_jobs[1].bytes == 4ull * gib);
    assert(split_jobs[2].file == "Q4_K_M/Split-Q4_K_M-00003-of-00003.gguf" && split_jobs[2].bytes == 2ull * gib);
    const auto single_jobs = ps5lm::Market::jobs_for("test/split-moe", parsed[1], tmpdir);
    assert(single_jobs.size() == 1 && single_jobs[0].file == "Big-MoE-Q4_K_M.gguf" && single_jobs[0].bytes == 20ull * gib);

    // Incomplete remote split set (missing middle shard 00002-of-00003, with duplicate 00001 and stray 00002-of-00004):
    // must be marked fits == 0 with an incomplete split message, and jobs_for() must refuse to download it.
    const std::string inc_tree = std::string(R"([
        {"path":"Q4/Part-00001-of-00003.gguf","size":100,"lfs":{"oid":"p1","size":)") +
                                 std::to_string(2ull * gib) + R"(}},
        {"path":"q4/part-00001-OF-00003.GGUF","size":100,"lfs":{"oid":"p1dup","size":)" +
                                 std::to_string(9ull * gib) + R"(}},
        {"path":"Q4/Part-00002-of-00004.gguf","size":100,"lfs":{"oid":"p2stray","size":)" +
                                 std::to_string(2ull * gib) + R"(}},
        {"path":"Q4/Part-00003-of-00003.gguf","size":100,"lfs":{"oid":"p3","size":)" +
                                 std::to_string(3ull * gib) + R"(}}
    ])";
    const auto inc_parsed = ps5lm::Market::parse_tree(inc_tree);
    assert(inc_parsed.size() == 1);
    assert(inc_parsed[0].split_parts_found == 2 && inc_parsed[0].split_parts_total == 3);
    assert(inc_parsed[0].total_bytes == 5ull * gib);
    assert(inc_parsed[0].fits == 0);
    assert(inc_parsed[0].plan == "incomplete split model (2 of 3 shards)");
    assert(ps5lm::Market::jobs_for("test/incomplete", inc_parsed[0], tmpdir).empty());

    // 2. End-to-end search -> open_repo -> plan_file -> replan(settings) with zero network refetch:
    Gguf g;
    g.kv("general.architecture", "llama").kv("general.name", "Split-8B")
        .kv("llama.block_count", 32u).kv("llama.attention.head_count", 32u)
        .kv("llama.attention.head_count_kv", 8u).kv("llama.embedding_length", 4096u)
        .kv("llama.context_length", 65536u);
    g_head_bytes = g.bytes();

    ps5lm::Settings s;
    s.ctx_cap        = 32768;
    s.kv_type        = "q8_0/q4_0";
    s.disk_cache     = "off";
    s.disk_cache_mib = 4096;

    {
        ps5lm::Market mkt;
        mkt.start(11.38, s, std::string(tmpdir) + "/prompts");
        mkt.search("split");
        for (int i = 0; i < 200; ++i) {
            const auto v = mkt.snapshot();
            if (!v.busy && !v.repos.empty()) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        mkt.open_repo(0);
        for (int i = 0; i < 200; ++i) {
            const auto v = mkt.snapshot();
            if (!v.busy && !v.repos.empty() && !v.repos[0].files.empty()) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        mkt.plan_file(0, 0);
        for (int i = 0; i < 200; ++i) {
            const auto v = mkt.snapshot();
            if (!v.repos[0].files[0].checking && v.repos[0].files[0].fits != -1) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const auto v1 = mkt.snapshot();
        assert(v1.repos[0].files[0].has_info && v1.repos[0].files[0].info.ok);
        assert(v1.repos[0].files[0].info.file_bytes == 8ull * gib);  // planned with summed total_bytes
        assert(v1.repos[0].files[0].fits == 1);
        assert(v1.repos[0].files[0].plan.find("32k context") != std::string::npos);
        assert(v1.repos[0].files[0].plan.find("q8_0/q4_0 cache") != std::string::npos);

        // Market::job() preserves shard 1 bytes for Range download; Market::jobs() expands all 3 shards.
        ps5lm::MarketJob job;
        assert(mkt.job(0, 0, tmpdir, &job) && job.bytes == 2ull * gib);
        std::vector<ps5lm::MarketJob> all_jobs;
        assert(mkt.jobs(0, 0, tmpdir, &all_jobs) && all_jobs.size() == 3);
        assert(all_jobs[0].bytes == 2ull * gib && all_jobs[1].bytes == 4ull * gib && all_jobs[2].bytes == 2ull * gib);

        // Multi-shard space check rejects when total (8 GiB + 1 GiB spare) exceeds free space (5 GiB),
        // even though shard 1 alone (2 GiB) would have fit.
        assert(!mkt.enqueue(all_jobs, 5.0));
        assert(mkt.snapshot().downloads.empty());
        assert(mkt.snapshot().note.find("split parts") != std::string::npos);

        const int calls_before_replan = g_http_calls.load();
        ps5lm::Settings s2 = s;
        s2.ctx_cap = 16384;
        s2.kv_type = "f16";
        mkt.replan(s2);
        const auto v2 = mkt.snapshot();
        assert(g_http_calls.load() == calls_before_replan);
        assert(v2.repos[0].files[0].fits == 1);
        assert(v2.repos[0].files[0].plan.find("16k context") != std::string::npos);
        assert(v2.repos[0].files[0].plan.find("f16 cache") != std::string::npos);

        // With 12 GiB free, all 3 shards enqueue atomically and ~Market() cleanly stops + joins worker without sleep.
        assert(mkt.enqueue(all_jobs, 12.0));
        const auto vq = mkt.snapshot();
        assert(vq.downloads.size() == 3);
        assert(vq.downloads[0].file == "Q4_K_M/Split-Q4_K_M-00001-of-00003.gguf");
        assert(vq.downloads[1].file == "Q4_K_M/Split-Q4_K_M-00002-of-00003.gguf");
        assert(vq.downloads[2].file == "Q4_K_M/Split-Q4_K_M-00003-of-00003.gguf");
    }  // ~Market() joins browse/plan/worker threads deterministically (no sleep_for needed).

    const std::string queue = std::string(tmpdir) + "/downloads.json";
    const auto settle = [](ps5lm::Market & m, const std::function<bool(const ps5lm::MarketView &)> & done) {
        for (int i = 0; i < 500 && !done(m.snapshot()); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return m.snapshot();
    };
    // A queue file with fields of the wrong type: those entries are read as far
    // as they go, and the app starts.
    {
        std::ofstream(queue) << R"([7, null, {"repo":null,"file":3}, {"repo":"a/b","file":"x.gguf","bytes":"9","state":5,)"
                                R"("note":null,"resume":-1,"state":"paused"}])";
        ps5lm::Market mkt;
        mkt.start(11.38, s, tmpdir);
        mkt.load_queue();
        const auto v = mkt.snapshot();
        assert(v.downloads.size() == 1 && v.downloads[0].repo == "a/b" && v.downloads[0].bytes == 0);
    }
    // Search results with fields of the wrong type; and a second search while
    // the first still runs is not lost.
    {
        ps5lm::Market mkt;
        mkt.start(11.38, s, tmpdir);
        g_search_json = R"([3, {"id":null}, {"id":"a/b","downloads":null}])";
        g_hold_search = true;
        mkt.search("first");
        mkt.search("second");
        g_hold_search = false;
        const auto v = settle(mkt, [](const ps5lm::MarketView & x) { return !x.busy && !x.repos.empty(); });
        assert(v.query == "second" && v.repos.size() == 1 && v.repos[0].id == "a/b");
        assert(v.status.empty() && !v.busy);
    }
    // A file that cannot be read back for its check is kept, not called wrong and
    // deleted: here a folder takes its place. Its name reaches the server whole.
    {
        const std::string part = std::string(tmpdir) + "/payload #1.gguf.part";
        g_payload    = "0123456789";
        g_on_payload = [part] {
            unlink(part.c_str());
            assert(mkdir(part.c_str(), 0755) == 0);
        };
        std::ofstream(queue) << R"([{"repo":"a/b","file":"q/payload #1.gguf","bytes":10,"state":"queued","sha256":"00","dir":")" << tmpdir << R"("}])";
        ps5lm::Market mkt;
        mkt.start(11.38, s, tmpdir);
        mkt.load_queue();
        const auto v = settle(mkt, [](const ps5lm::MarketView & x) {
            return !x.downloads.empty() && x.downloads[0].state == ps5lm::DownloadState::failed;
        });
        assert(v.downloads.size() == 1 && v.downloads[0].note.find("could not be read") != std::string::npos);
        assert(v.downloads[0].resume == 10);
        assert(g_last_url.find("/a/b/resolve/main/q/payload%20%231.gguf") != std::string::npos);
        assert(access(part.c_str(), F_OK) == 0);
        rmdir(part.c_str());
        // Cut short on the drive: what is there stays, the rest is asked for again.
        g_on_payload = [part] { assert(truncate(part.c_str(), 4) == 0); };
    }
    {
        const std::string part = std::string(tmpdir) + "/payload #1.gguf.part";
        ps5lm::Market mkt;
        mkt.start(11.38, s, tmpdir);
        std::ofstream(queue) << R"([{"repo":"a/b","file":"payload #1.gguf","bytes":10,"state":"queued","sha256":"00","dir":")" << tmpdir << R"("}])";
        mkt.load_queue();
        const auto v = settle(mkt, [](const ps5lm::MarketView & x) {
            return !x.downloads.empty() && x.downloads[0].state == ps5lm::DownloadState::failed;
        });
        assert(v.downloads.size() == 1 && v.downloads[0].resume == 4 && access(part.c_str(), F_OK) == 0);
        unlink(part.c_str());
    }

    // Clean up any temp files created by Market::save_queue / worker fetch.
    unlink((std::string(tmpdir) + "/downloads.json").c_str());
    unlink((std::string(tmpdir) + "/Split-Q4_K_M-00001-of-00003.gguf.part").c_str());
    unlink((std::string(tmpdir) + "/Split-Q4_K_M-00002-of-00003.gguf.part").c_str());
    unlink((std::string(tmpdir) + "/Split-Q4_K_M-00003-of-00003.gguf.part").c_str());
    rmdir(tmpdir);
    std::puts("market_test: ok");
    return 0;
}
