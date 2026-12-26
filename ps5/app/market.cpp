// SPDX-License-Identifier: GPL-3.0-or-later
#include "market.hpp"
#include "log.hpp"

#include "fetch.hpp"
#include "ftp_writer.hpp"
#include "model_plan.hpp"
#include "storage.hpp"
#include "suggested.hpp"

#include <nlohmann/json.hpp>

extern "C" {
#include "hash/sha256/sha256.h"
}

#include <cctype>
#include <cerrno>
#include <cstdio>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

namespace ps5lm {

namespace {

constexpr const char * kHub = "https://huggingface.co";

std::string url_encode(const std::string & s) {
    std::string out;
    char hex[4];
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out += (char) c;
        } else {
            std::snprintf(hex, sizeof(hex), "%%%02X", c);
            out += hex;
        }
    }
    return out;
}

// A file's path in a repository: its folders stay, "#", "?" and spaces do not.
std::string url_path(const std::string & s) {
    std::string out;
    for (size_t at = 0; at <= s.size();) {
        const size_t slash = std::min(s.find('/', at), s.size());
        out += url_encode(s.substr(at, slash - at));
        if (slash < s.size()) {
            out += '/';
        }
        at = slash + 1;
    }
    return out;
}

// A field of an object from a file or a server, or `none` when it is missing or
// of another type: json's value() throws on those.
std::string field(const nlohmann::json & j, const char * key) {
    const auto it = j.is_object() ? j.find(key) : j.end();
    return it != j.end() && it->is_string() ? it->get<std::string>() : std::string();
}

uint64_t field(const nlohmann::json & j, const char * key, uint64_t none) {
    const auto it = j.is_object() ? j.find(key) : j.end();
    return it != j.end() && it->is_number_unsigned() ? it->get<uint64_t>() : none;
}

// A whole response as a string, or empty with `error` set.
std::string get_text(const std::string & url, const std::string & range, std::string * error, size_t limit = 64u << 20) {
    std::string body;
    const FetchResult r = https_get(url, range, [&](const char * p, size_t n) {
        body.append(p, n);
        return body.size() < limit;
    });
    if (r.status < 200 || r.status >= 300) {
        char text[160];
        std::snprintf(text, sizeof(text), "HTTP %d%s%s", r.status, r.error.empty() ? "" : ": ", r.error.c_str());
        *error = text;
        return {};
    }
    return body;
}

bool ends_with_gguf_ci(const std::string & s) {
    if (s.size() <= 5) {
        return false;
    }
    const char * tail = s.c_str() + (s.size() - 5);
    return (tail[0] == '.') &&
           (std::tolower((unsigned char) tail[1]) == 'g') &&
           (std::tolower((unsigned char) tail[2]) == 'g') &&
           (std::tolower((unsigned char) tail[3]) == 'u') &&
           (std::tolower((unsigned char) tail[4]) == 'f');
}

bool contains_ci(const std::string & s, const char * needle) {
    std::string low;
    low.reserve(s.size());
    for (unsigned char c : s) {
        low.push_back((char) std::tolower(c));
    }
    return low.find(needle) != std::string::npos;
}

// Identifies sibling split GGUF parts such as "...-00001-of-00004.gguf" (case-insensitive -of- & .gguf).
// Returns true if `path` is a split shard; sets lowercase `group_key`, 1-based `part_num`, and `total_num`.
bool split_gguf_shard(const std::string & path, std::string * group_key, uint64_t * part_num_out, uint64_t * total_num_out) {
    if (!ends_with_gguf_ci(path)) {
        return false;
    }
    std::string low;
    low.reserve(path.size());
    for (unsigned char c : path) {
        low.push_back((char) std::tolower(c));
    }
    const size_t stem_end = low.size() - 5;
    const size_t of       = low.rfind("-of-");
    if (of == std::string::npos || of == 0 || of + 4 >= stem_end) {
        return false;
    }
    const size_t dash = low.rfind('-', of - 1);
    if (dash == std::string::npos || dash == 0 || dash + 1 >= of) {
        return false;
    }
    const size_t part_len = of - (dash + 1);
    const size_t tot_len  = stem_end - (of + 4);
    if (part_len > 9 || tot_len > 9) {
        return false;
    }
    uint64_t part_num = 0;
    for (size_t i = dash + 1; i < of; ++i) {
        if (!std::isdigit((unsigned char) low[i])) {
            return false;
        }
        part_num = part_num * 10 + (uint64_t) (low[i] - '0');
    }
    uint64_t total_num = 0;
    for (size_t i = of + 4; i < stem_end; ++i) {
        if (!std::isdigit((unsigned char) low[i])) {
            return false;
        }
        total_num = total_num * 10 + (uint64_t) (low[i] - '0');
    }
    if (part_num == 0 || total_num == 0 || part_num > total_num) {
        return false;
    }
    *part_num_out  = part_num;
    *total_num_out = total_num;
    *group_key     = low.substr(0, dash) + "-of-" + low.substr(of + 4);
    return true;
}

Plan plan_with_settings(const ModelInfo & m, double budget_gib, const Settings & s, const std::string & cache_dir) {
    const char * kv = (s.kv_type.empty() || s.kv_type == "auto") ? nullptr : s.kv_type.c_str();
    return plan_model(m, budget_gib, s.ctx_cap, kv, kPromptUbatchAuto,
                      s.disk_cache.c_str(), s.disk_cache_mib, cache_dir.c_str());
}

}  // namespace

Market::~Market() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        shutting_down_ = true;
        stop_          = 1;
        plans_.clear();
    }
    std::thread browse_t, plan_t, worker_t;
    {
        std::lock_guard<std::mutex> tlock(thread_mu_);
        browse_t = std::move(browse_thread_);
        plan_t   = std::move(plan_thread_);
        worker_t = std::move(worker_thread_);
    }
    if (browse_t.joinable()) {
        browse_t.join();
    }
    if (plan_t.joinable()) {
        plan_t.join();
    }
    if (worker_t.joinable()) {
        worker_t.join();
    }
}

void Market::start(double budget_gib, const Settings & settings, const std::string & cache_dir) {
    std::lock_guard<std::mutex> lock(mutex_);
    budget_gib_ = budget_gib;
    settings_   = settings;
    cache_dir_  = cache_dir.empty() ? std::string("/data/PS5LM/cache/prompts") : cache_dir;
}

void Market::replan(const Settings & settings) {
    std::lock_guard<std::mutex> lock(mutex_);
    settings_ = settings;
    for (auto & r : view_.repos) {
        for (auto & f : r.files) {
            if (f.has_info && f.info.ok) {
                const Plan p = plan_with_settings(f.info, budget_gib_, settings_, cache_dir_);
                f.fits = p.fits ? 1 : 0;
                f.plan = p.why;
            }
        }
    }
}

std::vector<MarketFile> Market::parse_tree(const std::string & json_body) {
    const nlohmann::json j = nlohmann::json::parse(json_body, nullptr, false);
    std::vector<MarketFile> files;
    if (!j.is_array()) {
        return files;
    }
    struct ShardEntry {
        uint64_t    part = 0;
        MarketShard shard;
    };
    struct GroupData {
        std::string             key;
        uint64_t                total = 0;
        uint64_t                expected_parts = 0;
        std::vector<ShardEntry> shards;
    };
    std::vector<GroupData>   groups;
    std::vector<std::string> file_groups;
    auto add_shard = [&](const std::string & key, uint64_t part, uint64_t expected_parts, const MarketShard & sh) -> bool {
        for (auto & g : groups) {
            if (g.key == key) {
                for (const auto & existing : g.shards) {
                    if (existing.part == part) {
                        return false;
                    }
                }
                g.total += sh.bytes;
                g.shards.push_back({ part, sh });
                return true;
            }
        }
        groups.push_back({ key, sh.bytes, expected_parts, { { part, sh } } });
        return true;
    };
    auto find_group = [&](const std::string & key) -> GroupData * {
        for (auto & g : groups) {
            if (g.key == key) {
                return &g;
            }
        }
        return nullptr;
    };
    for (const auto & e : j) {
        if (!e.is_object()) {
            continue;
        }
        const auto p_it = e.find("path");
        if (p_it == e.end() || !p_it->is_string()) {
            continue;
        }
        const std::string path = p_it->get<std::string>();
        if (!ends_with_gguf_ci(path) || contains_ci(path, "mmproj")) {
            continue;
        }
        uint64_t sz = 0;
        if (const auto s_it = e.find("size"); s_it != e.end() && s_it->is_number_unsigned()) {
            sz = s_it->get<uint64_t>();
        }
        std::string sha;
        if (const auto lfs_it = e.find("lfs"); lfs_it != e.end() && lfs_it->is_object()) {
            if (const auto oid = lfs_it->find("oid"); oid != lfs_it->end() && oid->is_string()) {
                sha = oid->get<std::string>();
            }
            if (const auto lsz = lfs_it->find("size"); lsz != lfs_it->end() && lsz->is_number_unsigned()) {
                sz = lsz->get<uint64_t>();
            }
        }
        std::string group_key;
        uint64_t    part_num  = 0;
        uint64_t    total_num = 0;
        const bool  is_split  = split_gguf_shard(path, &group_key, &part_num, &total_num) && total_num > 1;
        if (is_split) {
            const size_t      slash = path.find_last_of('/');
            const std::string base  = slash == std::string::npos ? path : path.substr(slash + 1);
            const bool        added = add_shard(group_key, part_num, total_num, { path, base, sha, sz });
            if (!added || part_num != 1) {
                continue;
            }
        }
        MarketFile f;
        f.name        = path;
        f.sha256      = sha;
        f.bytes       = sz;
        f.total_bytes = sz;
        // Leave fits = -1 until header inspection so oversized MoE/hybrid candidates remain checkable (#151).
        f.fits        = -1;
        files.push_back(std::move(f));
        file_groups.push_back(is_split ? group_key : std::string());
    }
    for (size_t i = 0; i < files.size(); ++i) {
        if (!file_groups[i].empty()) {
            if (GroupData * g = find_group(file_groups[i])) {
                std::sort(g->shards.begin(), g->shards.end(), [](const ShardEntry & a, const ShardEntry & b) {
                    return a.part != b.part ? a.part < b.part : a.shard.path < b.shard.path;
                });
                files[i].shards.reserve(g->shards.size());
                for (const auto & se : g->shards) {
                    files[i].shards.push_back(se.shard);
                }
                if (g->total > files[i].bytes) {
                    files[i].total_bytes = g->total;
                }
                files[i].split_parts_found = (uint32_t) g->shards.size();
                files[i].split_parts_total = (uint32_t) g->expected_parts;
                if (g->expected_parts > 1 && g->shards.size() < g->expected_parts) {
                    files[i].fits = 0;
                    files[i].plan = "incomplete split model (" + std::to_string(g->shards.size()) + " of " +
                                    std::to_string(g->expected_parts) + " shards)";
                }
            }
        }
    }
    return files;
}

std::vector<MarketJob> Market::jobs_for(const std::string & repo, const MarketFile & f, const std::string & dir) {
    std::vector<MarketJob> out;
    if (f.split_parts_total > 0 && f.split_parts_found < f.split_parts_total) {
        return out;
    }
    if (!f.shards.empty()) {
        out.reserve(f.shards.size());
        for (const auto & sh : f.shards) {
            out.push_back({ repo, sh.path, sh.sha, dir, sh.bytes, {}, {} });
        }
    } else if (!f.name.empty()) {
        out.push_back({ repo, f.name, f.sha256, dir, f.bytes, {}, {} });
    }
    return out;
}

MarketView Market::snapshot() {
    std::lock_guard<std::mutex> lock(mutex_);
    MarketView v = view_;
    v.busy = browsing_;
    return v;
}

void Market::run(std::atomic<bool> & flag, std::function<void()> job) {
    std::lock_guard<std::mutex> tlock(thread_mu_);
    if (shutting_down_) {
        return;
    }
    if (flag) {
        next_browse_ = std::move(job);  // one at a time: the newest asked for runs next
        return;
    }
    flag = true;
    if (browse_thread_.joinable()) {
        browse_thread_.join();
    }
    browse_thread_ = std::thread([this, &flag, job = std::move(job)]() mutable {
        while (job) {
            job();
            std::lock_guard<std::mutex> lock(thread_mu_);
            job = shutting_down_ ? nullptr : std::move(next_browse_);
            next_browse_ = nullptr;
            if (!job) {
                flag = false;
            }
        }
    });
}

void Market::ensure_worker() {
    if (shutting_down_ || working_.exchange(true)) {
        return;
    }
    std::lock_guard<std::mutex> tlock(thread_mu_);
    if (shutting_down_) {
        working_ = false;
        return;
    }
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
    worker_thread_ = std::thread([this] { worker(); });
}

void Market::search(const std::string & query) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        view_.query = query;
        view_.status = "Searching";
    }
    run(browsing_, [this, query] {
        std::string error;
        const std::string body = get_text(std::string(kHub) + "/api/models?filter=gguf&sort=downloads&direction=-1&limit=30" +
                                              (query.empty() ? "" : "&search=" + url_encode(query)),
                                          "", &error);
        const nlohmann::json j = nlohmann::json::parse(body, nullptr, false);
        std::vector<MarketRepo> repos;
        if (j.is_array()) {
            for (const auto & m : j) {
                MarketRepo r;
                r.id = field(m, "id");
                r.downloads = field(m, "downloads", 0);
                if (!r.id.empty()) {
                    repos.push_back(r);
                }
            }
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (view_.query != query) {
            return;  // a newer search replaced this one
        }
        view_.repos = repos;
        view_.open = -1;
        view_.status = !error.empty() ? error : repos.empty() ? "Nothing found" : "";
    });
}

void Market::open_repo(int index) {
    std::string id;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (index < 0 || index >= (int) view_.repos.size()) {
            return;
        }
        id = view_.repos[(size_t) index].id;
        view_.open = index;
        view_.status = "Listing files";
    }
    run(browsing_, [this, index, id] {
        std::string error;
        const std::string body = get_text(std::string(kHub) + "/api/models/" + url_path(id) + "/tree/main", "", &error);
        std::vector<MarketFile> files = parse_tree(body);
        std::lock_guard<std::mutex> lock(mutex_);
        if (view_.open != index || index >= (int) view_.repos.size() || view_.repos[(size_t) index].id != id) {
            return;  // another list or repository by now
        }
        view_.repos[(size_t) index].files = files;
        view_.status = !error.empty() ? error : files.empty() ? "No GGUF files in this repository" : "";
    });
}

// Checks wait in a queue and run one at a time on their own thread, so one
// asked for while another (or a search) runs is not lost. They are kept by
// repository and file name: the lists can change while one waits.
void Market::plan_file(int repo, int file) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (repo < 0 || repo >= (int) view_.repos.size() || file < 0 ||
            file >= (int) view_.repos[(size_t) repo].files.size()) {
            return;
        }
        MarketFile & f = view_.repos[(size_t) repo].files[(size_t) file];
        if (f.has_info && f.info.ok) {
            const Plan p = plan_with_settings(f.info, budget_gib_, settings_, cache_dir_);
            f.fits = p.fits ? 1 : 0;
            f.plan = p.why;
            return;
        }
        if ((f.fits != -1 && f.fits != -2) || f.checking) {
            return;  // planned already or waiting
        }
        f.checking = true;
        plans_.push_back({ view_.repos[(size_t) repo].id, f.name, f.bytes, f.total_bytes });
    }
    if (shutting_down_ || planning_.exchange(true)) {
        return;  // the running thread takes it
    }
    std::lock_guard<std::mutex> tlock(thread_mu_);
    if (shutting_down_) {
        planning_ = false;
        return;
    }
    if (plan_thread_.joinable()) {
        plan_thread_.join();
    }
    plan_thread_ = std::thread([this] {
        for (;;) {
            PlanJob job;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (shutting_down_ || plans_.empty()) {
                    planning_ = false;
                    return;
                }
                job = plans_.back();  // the newest first: what the cursor is on
                plans_.pop_back();
            }
            std::string error;
            const std::string head = get_text(std::string(kHub) + "/" + url_path(job.repo) + "/resolve/main/" + url_path(job.file),
                                              "bytes=0-16777215", &error, 16u << 20);
            const uint64_t total_sz = job.total_bytes ? job.total_bytes : job.bytes;
            const ModelInfo m = read_model_header(job.file, head, total_sz);
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto & r : view_.repos) {
                for (auto & f : r.files) {
                    if (r.id == job.repo && f.name == job.file) {
                        f.info     = m;
                        f.has_info = m.ok;
                        f.checking = false;
                        if (m.ok) {
                            const Plan p = plan_with_settings(m, budget_gib_, settings_, cache_dir_);
                            f.fits = p.fits ? 1 : 0;
                            f.plan = p.why;
                        } else {
                            f.fits = -2;
                            f.plan = !error.empty() ? error : m.error;
                        }
                    }
                }
            }
        }
    });
}

bool Market::job(int repo, int file, const std::string & dir, MarketJob * out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (repo < 0 || repo >= (int) view_.repos.size() || file < 0 || file >= (int) view_.repos[(size_t) repo].files.size()) {
        return false;
    }
    const MarketFile & f = view_.repos[(size_t) repo].files[(size_t) file];
    if (f.split_parts_total > 0 && f.split_parts_found < f.split_parts_total) {
        return false;
    }
    *out = { view_.repos[(size_t) repo].id, f.name, f.sha256, dir, f.bytes, {}, {} };
    return true;
}

bool Market::jobs(int repo, int file, const std::string & dir, std::vector<MarketJob> * out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (repo < 0 || repo >= (int) view_.repos.size() || file < 0 || file >= (int) view_.repos[(size_t) repo].files.size()) {
        return false;
    }
    const MarketFile & f = view_.repos[(size_t) repo].files[(size_t) file];
    *out = jobs_for(view_.repos[(size_t) repo].id, f, dir);
    return !out->empty();
}

namespace {


// Pieces at once, each on its own template (made once, one after the
// other). Measured on the console (CHANGELOG 0.8.0): one connection gets 3
// to 6 MB/s and more do not add much, but two never hurt, and the library's
// four requests leave two for Get models while a download runs.
constexpr int kConnections = 2;
FetchResult kGet(int worker, const std::string & url, const std::string & range,
                 const std::function<bool(const char *, size_t)> & sink) {
    static const int tmpl[kConnections] = { https_template(), https_template() };
    return https_get(url, range, sink, tmpl[worker % kConnections] >= 0 ? tmpl[worker % kConnections] : -1, 4u << 20);
}

const char * state_name(DownloadState s) {
    switch (s) {
        case DownloadState::queued: return "queued";
        case DownloadState::running: return "running";
        case DownloadState::retrying: return "retrying";
        case DownloadState::paused: return "paused";
        case DownloadState::failed: return "failed";
        case DownloadState::done: return "done";
    }
    return "queued";
}

std::string part_path(const Download & d) {
    const size_t slash = d.file.find_last_of('/');
    return d.dir + "/" + (d.save_as.empty() ? d.file.substr(slash == std::string::npos ? 0 : slash + 1) : d.save_as) + ".part";
}

uint64_t file_size(const std::string & path) {
    struct stat st = {};
    return stat(path.c_str(), &st) == 0 ? (uint64_t) st.st_size : 0;
}

}  // namespace

void Market::save_queue() {
    nlohmann::json j = nlohmann::json::array();
    for (const auto & d : view_.downloads) {
        j.push_back({ { "repo", d.repo }, { "file", d.file }, { "sha256", d.sha256 }, { "dir", d.dir }, { "bytes", d.bytes },
                      { "state", state_name(d.state) }, { "note", d.note }, { "resume", d.resume }, { "save_as", d.save_as },
                      { "revision", d.revision } });
    }
    write_whole(data_path("downloads.json"), j.dump(1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n");
}

void Market::load_queue() {
    std::ifstream in(data_path("downloads.json"));
    const nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
    if (!j.is_array()) {
        return;
    }
    bool has_queued = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto & e : j) {
            Download d;
            d.repo = field(e, "repo");
            d.file = field(e, "file");
            d.sha256 = field(e, "sha256");
            d.dir = field(e, "dir");
            d.bytes = field(e, "bytes", 0);
            d.note = field(e, "note");
            d.save_as = field(e, "save_as");
            d.revision = field(e, "revision");
            // Queued before Suggested entries were pinned: a file of one of them
            // goes to its revision, so the resumed download gets the pinned file.
            if (d.revision.empty()) {
                for (const Suggestion & s : kSuggestions) {
                    for (const SuggestedFile * f : { &s.model, &s.mmproj }) {
                        if (f->file && d.repo == s.repo && d.file == f->file && d.sha256 == f->sha256) {
                            d.revision = s.revision;
                        }
                    }
                }
            }
            const std::string st = field(e, "state");
            // Running when the app stopped: carry on.
            d.state = st == "paused" ? DownloadState::paused : st == "failed" ? DownloadState::failed
                    : st == "done" ? DownloadState::done : DownloadState::queued;
            // v0.7 queues had no "resume": their partial files were written in order.
            d.resume = field(e, "resume", file_size(part_path(d)));
            d.done = d.state == DownloadState::done ? d.bytes : d.resume;
            if (!d.repo.empty() && !d.file.empty()) {
                if (d.state == DownloadState::queued) {
                    has_queued = true;
                }
                view_.downloads.push_back(d);
            }
        }
    }
    if (has_queued) {
        ensure_worker();
    }
}

bool Market::enqueue(const MarketJob & job, double free) { return enqueue(std::vector<MarketJob>{ job }, free); }

bool Market::enqueue(const std::vector<MarketJob> & jobs, double free) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (jobs.empty()) {
            return false;
        }
        for (const auto & job : jobs) {
            for (const auto & d : view_.downloads) {
                if (d.repo == job.repo && d.file == job.file && d.state != DownloadState::done) {
                    view_.note = job.file + " is in Downloads already";
                    return false;
                }
            }
        }
        // Room for the files, the downloads queued to the same drive before them,
        // and 1 GiB to spare, so a download never fills a drive (a full /data
        // upsets the system, not only this app) and never stops halfway for want
        // of room. A model and its image projector (or split GGUF shards) are checked together.
        const std::string & dir = jobs[0].dir;
        double need = 0, queued = 0;
        for (const auto & job : jobs) {
            need += job.bytes / 1073741824.0;
        }
        for (const auto & d : view_.downloads) {
            if (d.dir == dir && d.state != DownloadState::done) {
                queued += (double) (d.bytes - std::min(d.done, d.bytes)) / 1073741824.0;
            }
        }
        const bool has_mmproj = jobs.size() == 2 && contains_ci(jobs[1].file, "mmproj");
        if (free >= 0 && free - queued < need + 1.0) {
            const char * extra = jobs.size() <= 1 ? "" : has_mmproj ? " and its image projector" : " and its split parts";
            char text[320];
            std::snprintf(text, sizeof(text), "Not enough space: %s%s needs %.1f GiB and 1 GiB spare, %s has %.1f GiB free%s",
                          jobs[0].file.c_str(), extra, need, drive_name(dir).c_str(),
                          std::max(0.0, free - queued), queued > 0 ? " after the downloads queued there" : "");
            view_.note = text;
            ps5lm::log_line("download %s/%s: %s\n", jobs[0].repo.c_str(), jobs[0].file.c_str(), text);
            return false;
        }
        for (const auto & job : jobs) {
            Download d;
            static_cast<MarketJob &>(d) = job;
            d.resume = d.done = 0;  // ponytail: a stray partial file is fetched again, its progress is not known
            view_.downloads.push_back(d);
        }
        view_.note = jobs[0].file + (jobs.size() > 1 && !has_mmproj ? " (" + std::to_string(jobs.size()) + " parts)" : "") +
                     " added to Downloads";
        save_queue();
    }
    ensure_worker();
    return true;
}

void Market::pause(int i) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (i < 0 || i >= (int) view_.downloads.size()) {
        return;
    }
    Download & d = view_.downloads[(size_t) i];
    if (d.state == DownloadState::running || d.state == DownloadState::retrying) {
        stop_ = 1;  // the worker marks it paused
    } else if (d.state == DownloadState::queued) {
        d.state = DownloadState::paused;
        save_queue();
    }
}

void Market::resume(int i) {
    bool start_worker = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (i < 0 || i >= (int) view_.downloads.size()) {
            return;
        }
        Download & d = view_.downloads[(size_t) i];
        if (d.state == DownloadState::paused || d.state == DownloadState::failed) {
            d.state = DownloadState::queued;
            d.attempt = 0;
            d.note.clear();
            save_queue();
            start_worker = true;
        }
    }
    if (start_worker) {
        ensure_worker();
    }
}

void Market::remove(int i) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (i < 0 || i >= (int) view_.downloads.size()) {
        return;
    }
    Download & d = view_.downloads[(size_t) i];
    if (d.state == DownloadState::running || d.state == DownloadState::retrying) {
        stop_ = 2;  // the worker deletes the partial file and the entry
        return;
    }
    if (d.state != DownloadState::done) {
        unlink(part_path(d).c_str());
    }
    view_.downloads.erase(view_.downloads.begin() + i);
    save_queue();
}

void Market::worker() {
    for (;;) {
        Download d;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (shutting_down_) {
                working_ = false;
                return;
            }
            auto it = std::find_if(view_.downloads.begin(), view_.downloads.end(),
                                   [](const Download & x) { return x.state == DownloadState::queued; });
            if (it == view_.downloads.end()) {
                working_ = false;
                return;
            }
            it->state = DownloadState::running;
            d = *it;
            stop_ = 0;
        }
        fetch(d);
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = std::find_if(view_.downloads.begin(), view_.downloads.end(),
                               [&](const Download & x) { return x.repo == d.repo && x.file == d.file; });
        if (stop_ == 2) {
            unlink(part_path(d).c_str());
            if (it != view_.downloads.end()) {
                view_.downloads.erase(it);
            }
        } else if (it != view_.downloads.end()) {
            *it = d;
            if (d.state == DownloadState::done) {
                ++view_.saved;
                view_.note = d.note;
            }
        }
        stop_ = 0;
        save_queue();
    }
}

// Several connections at once, each fetching 32 MiB pieces of the file and
// writing them in place: one connection on the console tops out far below
// the line's speed. What is done from the start of the file (`resume`) is
// saved with the queue, so a dropped connection, a pause or a restart costs
// at most the pieces in flight. The SHA-256 is checked once it is whole.
//
// The pieces go through ftpsrv when one answers (ftp_writer.hpp): the
// title's own writes slow to about 1.2 MB/s after 2.2 GB, a payload's do not
// (#41). Each piece is then held in memory until the ones before it are
// written, and is written with REST/STOR at its place, so the file only
// grows at its end; the first STOR, at `resume`, cuts off what lies past it.
bool Market::fetch(Download & d) {
    constexpr uint64_t kPiece = 32ull << 20;
    const std::string part = part_path(d);
    const std::string to = part.substr(0, part.size() - 5);
    const std::string url = std::string(kHub) + "/" + url_path(d.repo) + "/resolve/" +
                            (d.revision.empty() ? "main" : d.revision) + "/" + url_path(d.file);
    std::error_code ec;
    std::filesystem::create_directories(d.dir, ec);
    const auto publish = [&](bool save) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto & x : view_.downloads) {
            if (x.repo == d.repo && x.file == d.file) {
                x.state = d.state;
                x.done = d.done;
                x.resume = d.resume;
                x.mbps = d.mbps;
                x.attempt = d.attempt;
                x.note = d.note;
            }
        }
        if (save) {
            save_queue();
        }
    };
    if (d.bytes == 0) {
        d.state = DownloadState::failed;
        d.note = "Failed: the repository does not give this file's size";
        publish(true);
        return false;
    }
    if (d.resume > d.bytes || d.resume > file_size(part)) {
        d.resume = 0;  // not this file, or the partial file is gone
    }
    FtpWriter ftp;
    std::string ftp_error;
    // The app's own storage (/download0) exists only in its sandbox; a payload
    // writing that path would write somewhere else.
    const bool own_storage = d.dir.rfind("/download0", 0) == 0;
    if (own_storage) {
        ftp_error = "the app's own storage is not visible to ftpsrv";
    }
    const bool via_ftp = !own_storage && connect_ftp_writer(ftp, ftp_error, /*prefer_own=*/true);
    const std::string direct_note = via_ftp ? "" : "written without ftpsrv, slower after about 2 GB";
    if (!via_ftp) {
        ps5lm::log_line("download %s: the app writes the file itself, which gets slow after about 2.2 GB (%s)\n",
                    d.file.c_str(), ftp_error.c_str());
    }
    const int fd = open(part.c_str(), O_WRONLY | O_CREAT, 0666);
    if (fd < 0) {
        d.state = DownloadState::failed;
        d.note = "Failed: cannot write to " + d.dir;
        publish(true);
        return false;
    }
    const uint64_t base = d.resume;
    const size_t   pieces = (size_t) ((d.bytes - base + kPiece - 1) / kPiece);
    std::vector<uint8_t> state(pieces, 0);  // 0 to fetch, 1 in flight, 2 written
    std::mutex   m;
    std::mutex   write_mutex;              // one STOR at a time
    std::condition_variable written;       // a piece became 2
    std::atomic<uint64_t> received{ base };
    std::atomic<int>      failures{ 0 };   // in a row, across connections
    std::atomic<int>      waiting{ 0 };    // connections waiting to try again
    std::atomic<bool>     fatal{ false };
    std::atomic<int>      write_errno{ 0 };  // a write refused for want of room ends the download
    std::string           last_error;
    // Through ftpsrv: once the pieces before k are written, k at its place. A
    // piece counts once ftpsrv confirmed it (226); a failed one is cut off by
    // the next STOR at its start. One more try on a new connection (ftpsrv
    // may have dropped an idle one), unless the disk is full.
    const auto write_piece = [&](size_t k, uint64_t off, const std::vector<char> & buf, std::string & error) {
        {
            std::unique_lock<std::mutex> lock(m);
            while (!std::all_of(state.begin(), state.begin() + (long) k, [](uint8_t s) { return s == 2; })) {
                if (stop_ != 0 || fatal) {
                    return false;
                }
                written.wait_for(lock, std::chrono::milliseconds(250));
            }
        }
        std::lock_guard<std::mutex> lock(write_mutex);
        if (ftp.write_at(part, off, buf.data(), buf.size(), error)) {
            return true;
        }
        if (ftp_disk_full(error)) {
            return false;
        }
        ps5lm::log_line("download %s: piece at %llu: %s, writing it again\n", d.file.c_str(),
                    (unsigned long long) off, error.c_str());
        error.clear();
        return ftp.write_at(part, off, buf.data(), buf.size(), error);
    };
    const auto worker = [&](int id) {
        std::vector<char> buf;  // the piece, until ftpsrv has it
        for (;;) {
            size_t k = pieces;
            {
                std::lock_guard<std::mutex> lock(m);
                for (size_t i = 0; i < pieces; ++i) {
                    if (state[i] == 0) {
                        k = i;
                        state[i] = 1;
                        break;
                    }
                }
            }
            if (k == pieces || stop_ != 0 || fatal) {
                return;
            }
            const uint64_t off = base + k * kPiece, len = std::min(kPiece, d.bytes - off);
            char range[64];
            std::snprintf(range, sizeof(range), "bytes=%llu-%llu", (unsigned long long) off, (unsigned long long) (off + len - 1));
            uint64_t got = 0;
            buf.clear();
            if (via_ftp) {
                buf.reserve(len);
            }
            const FetchResult r = kGet(id, url, range, [&](const char * p, size_t n) {
                if (stop_ != 0 || got + n > len) {
                    return false;
                }
                if (via_ftp) {
                    buf.insert(buf.end(), p, p + n);
                } else if (pwrite(fd, p, n, (off_t) (off + got)) != (ssize_t) n) {
                    write_errno = errno;
                    return false;
                }
                got += n;
                received += n;
                return true;
            });
            std::string write_error;
            const bool fetched = got == len && r.status == 206;
            const bool wrote = fetched && (!via_ftp || write_piece(k, off, buf, write_error));
            std::lock_guard<std::mutex> lock(m);
            if (wrote) {
                state[k] = 2;
                failures = 0;
                written.notify_all();
                continue;
            }
            state[k] = 0;  // again, from its start
            received -= got;
            if (stop_ != 0 || fatal) {
                return;
            }
            char text[200];
            if (fetched) {
                std::snprintf(text, sizeof(text), "%s", write_error.c_str());
            } else {
                std::snprintf(text, sizeof(text), "%s%s%s", r.status > 0 ? ("HTTP " + std::to_string(r.status)).c_str() : "",
                              r.status > 0 && !r.error.empty() ? ", " : "", r.error.c_str());
            }
            last_error = text;
            const int f = ++failures;
            ps5lm::log_line("download %s: piece at %llu stopped after %llu bytes: %s\n", d.file.c_str(),
                            (unsigned long long) off, (unsigned long long) got, text);
            const int werr = write_errno;
            if (werr == ENOSPC || werr == EDQUOT || werr == EFBIG) {
                last_error = drive_name(d.dir) + " is full";
                fatal = true;
                return;
            }
            // A 4xx other than 408/429 will not get better by asking again.
            if ((r.status >= 400 && r.status < 500 && r.status != 408 && r.status != 429) || r.status == 200 || f > 20 ||
                (fetched && ftp_disk_full(write_error))) {
                fatal = true;
                return;
            }
            const int wait = std::min(60, 2 << std::min(f, 5));  // 4, 8, 16, 32, 60 s
            ++waiting;
            m.unlock();
            for (int s = 0; s < wait * 4 && stop_ == 0; ++s) {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
            m.lock();
            --waiting;
        }
    };
    std::vector<std::thread> threads;
    for (int i = 0; i < kConnections && i < (int) pieces; ++i) {
        threads.emplace_back(worker, i);
    }
    // Progress once a second, the queue saved every ten.
    auto window_t = std::chrono::steady_clock::now();
    uint64_t window_bytes = received;
    for (int tick = 0;; ++tick) {
        bool running = false;
        {
            std::lock_guard<std::mutex> lock(m);
            size_t prefix = 0;
            while (prefix < pieces && state[prefix] == 2) {
                ++prefix;
            }
            d.resume = std::min(d.bytes, base + prefix * kPiece);
            for (uint8_t s : state) {
                running = running || s != 2;
            }
            running = running && !fatal;
            d.done = received;
            d.attempt = failures;
            if (waiting > 0 && waiting >= (int) threads.size()) {
                d.state = DownloadState::retrying;
                d.note = "Connection lost (" + last_error + "); trying again, attempt " + std::to_string((int) failures);
            } else {
                d.state = DownloadState::running;
                d.note = direct_note;
            }
        }
        const auto now = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(now - window_t).count();
        if (s >= 3.0) {
            d.mbps = (d.done - window_bytes) / 1e6 / s;
            window_t = now;
            window_bytes = d.done;
        }
        if (!running || stop_ != 0 || shutting_down_) {
            break;
        }
        publish(tick % 10 == 0);
        for (int s = 0; s < 20 && stop_ == 0 && !shutting_down_; ++s) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    for (auto & t : threads) {
        t.join();
    }
    fsync(fd);
    close(fd);
    ftp.close();
    d.mbps = 0;
    if (stop_ != 0 || fatal) {
        d.state = stop_ == 1 ? DownloadState::paused : DownloadState::failed;
        d.note = stop_ == 1 ? "Paused" : stop_ == 2 ? "" : "Failed: " + last_error + "  \xC2\xB7  Cross tries again";
        d.done = d.resume;  // what a restart keeps
        publish(true);
        return false;
    }
    // Whole: check it. The queue is saved first, with `resume` at the file's
    // size, so a restart during the check repeats only the check, not the last
    // piece; and the row says how far the check has read (#30).
    d.note = "Checking the SHA-256";
    publish(true);
    sha256_t h;
    sha256_init(&h);
    uint64_t checked = 0;
    bool readable = false;
    if (FILE * in = std::fopen(part.c_str(), "rb")) {
        std::vector<unsigned char> buf(8u << 20);
        auto shown = std::chrono::steady_clock::now();
        for (size_t n; (n = std::fread(buf.data(), 1, buf.size(), in)) > 0;) {
            sha256_update(&h, buf.data(), n);
            checked += n;
            const auto now = std::chrono::steady_clock::now();
            if (now - shown >= std::chrono::seconds(1)) {
                shown = now;
                d.note = "Checking the SHA-256, " + std::to_string((int) (100.0 * (double) checked / (double) d.bytes)) + "%";
                publish(false);
            }
        }
        readable = std::ferror(in) == 0;
        std::fclose(in);
    }
    unsigned char digest[32];
    sha256_final(&h, digest);
    char hex[65];
    for (int i = 0; i < 32; ++i) {
        std::snprintf(hex + 2 * i, 3, "%02x", digest[i]);
    }
    if (!readable || checked < d.bytes) {
        // Not a wrong file, one that could not be read back: it stays, and
        // trying again checks it again (or gets what is missing of it).
        d.resume = d.done = readable ? checked : d.bytes;
        d.state = DownloadState::failed;
        d.note = "Failed: the file could not be read to check it; Cross tries again";
    } else if (!d.sha256.empty() && d.sha256 != hex) {
        unlink(part.c_str());
        d.resume = d.done = 0;
        d.state = DownloadState::failed;
        d.note = "Failed: the checksum does not match; Cross downloads it again";
    } else if (std::rename(part.c_str(), to.c_str()) != 0) {
        d.state = DownloadState::failed;
        d.note = "Failed: could not rename the file";
    } else {
        d.state = DownloadState::done;
        d.note = "Saved to " + to;
    }
    ps5lm::log_line("download %s/%s: %s\n", d.repo.c_str(), d.file.c_str(), d.note.c_str());
    publish(true);
    return d.state == DownloadState::done;
}

}  // namespace ps5lm
