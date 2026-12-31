// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>

namespace ps5lm {

enum class UpdateState { idle, checking, available, current, installing, installed, failed };

struct UpdateView {
    UpdateState state = UpdateState::idle;
    std::string version, note;
};

// Count real time, including stalled frames. A late Yes must never win the race.
class UpdatePrompt {
  public:
    using Clock = std::chrono::steady_clock;
    void open(Clock::time_point now) { deadline_ = now + std::chrono::seconds(60); }
    bool visible() const { return deadline_ != Clock::time_point{}; }
    int remaining(Clock::time_point now) const {
        return now < deadline_ ? (int) std::chrono::ceil<std::chrono::seconds>(deadline_ - now).count() : 0;
    }
    bool answer(bool yes, bool no, Clock::time_point now) {
        if (!visible()) return false;
        const bool expired = now >= deadline_;
        if (expired || no || yes) deadline_ = {};
        return yes && !no && !expired;
    }
  private:
    Clock::time_point deadline_{};
};

// The dashboard only sees the version. Download details stay with the worker,
// and a confirmation applies only to the version the dashboard showed.
class AppUpdater {
  public:
    explicit AppUpdater(const std::string & current) : current_(current) {}
    ~AppUpdater();
    void check();
    void install(const std::string & confirmed_version);
    bool poll();  // collect a finished worker on the dashboard thread
    const UpdateView & view() const { return view_; }

  private:
    void start(bool install);
    UpdateView check_release();
    UpdateView install_release();
    UpdateView view_, result_;
    std::thread worker_;
    std::atomic<bool> done_{false};
    const std::string current_;
    std::string digest_;
    uint64_t bytes_ = 0;
};

}  // namespace ps5lm
