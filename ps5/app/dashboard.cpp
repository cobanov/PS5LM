// SPDX-License-Identifier: GPL-3.0-or-later
//
// PS5LM's screen. One idea runs through it: the model is the thing, and the
// network is where it goes. Home shows the model and how fast it runs on the
// left, the address other devices use on the right, and nothing else large;
// the console's temperature and power sit in the status line, where a car
// shows the weather. Colour means state only: blue is what is active or
// chosen, green a model that serves, red a fault. Everything else is grey.
//
// Sound works the same way: one sound for each kind of thing, on every page,
// always at the same pitch, so the ear learns them (PocketVibe's set, in
// assets/audio/sfx, named after the cue):
//   focus        the highlight moved
//   error        it cannot: the end of a list, a model too big
//   tab          another page, or another view of one (search, log, range)
//   select       went in, or did it: a section, a choice, a download, a pause
//   back         came out, or cancelled
//   modal_open   a question or a list of choices opened
//   modal_close  ... and closed without an answer
//   toggle       a switch flipped
//   launch       a model starts loading
//   notify       a model is ready (not from a button)
//   complete     a download is saved (not from a button)
#include "dashboard.hpp"
#include "suggested.hpp"
#include "version.hpp"

#include "ui/glyphs.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>

namespace ps5lm {

using hui::Action;
using hui::Direction;
using hui::gfx::Color;
using hui::gfx::Rect;
namespace gfx   = hui::gfx;
namespace ui    = hui::ui;
namespace tween = hui::tween;
using Cue = hui::audio::Cue;

namespace {

// ---- the design language -------------------------------------------------------

const Color kBase    = Color::rgb(0x121314);
const Color kSurface = Color::rgb(0x1c1d1f);  // sheets and panels
const Color kRaised  = Color::rgb(0x28292c);  // the focused row
const Color kHair    = Color::rgb(0x2c2e31);  // dividers
const Color kInk     = Color::rgb(0xf4f4f5);
const Color kInk2    = Color::rgb(0xa3a5aa);
const Color kInk3    = Color::rgb(0x6b6e74);
const Color kBlue    = Color::rgb(0x3e6ae1);
const Color kRed     = Color::rgb(0xe5484d);
const Color kGreen   = Color::rgb(0x3dbe7a);
const Color kBlack   = Color::rgb(0x000000);

constexpr float kLeft = 96.0f, kRight = 1824.0f;
constexpr float kTitleY = 182.0f;                 // page titles' baseline
constexpr float kDockY = 966.0f;                  // the dock's top edge
constexpr float kRailW = 330.0f, kRailPitch = 76.0f, kRailH = 64.0f;
constexpr float kListX = 486.0f, kListY = 236.0f, kRowPitch = 92.0f, kRowH = 80.0f;
constexpr int   kVisibleRows = 7;
constexpr float kTau = 6.2831853f;
constexpr const char * kDash = "\xE2\x80\x93";  // an en dash: nothing to show

constexpr const char * kPageNames[Dashboard::kPages] = { "Home", "Models", "API", "Console", "Settings" };
constexpr const char * kSectionNames[Dashboard::kSections] = { "On this PS5", "Suggested", "Search", "Downloads" };

// The market's searches, switched with L2/R2: Hugging Face's most downloaded
// GGUF repositories, then the families the presets know.
constexpr const char * kMarketChips[] = { "Popular", "Qwen", "Gemma", "Llama", "Mistral", "Phi", "Granite" };
constexpr int          kMarketChipCount = 7;

// ---- Settings -------------------------------------------------------------------

enum class Setting : int { auto_load, default_model, ctx_cap, kv_type, disk_cache, disk_cache_mib, sounds, tools, introspect, scratch_limit, clear_scratch, download_dir, api_key,
                           storage, debug_report, report_kernel_log, check_update, check_updates };

struct SettingRow {
    Setting      id;
    const char * label;
    const char * help;
};

struct SettingCategory {
    const char * name;
    SettingRow   rows[4];
    int          count;
};

constexpr SettingCategory kCategories[] = {
    { "Startup",
      { { Setting::auto_load, "Load a model at launch", "Off: the app opens and waits for a choice" },
        { Setting::default_model, "Model to load", "One of the models on this PS5" } },
      2 },
    { "Model",
      { { Setting::ctx_cap, "Longest context", "The longest that fits, up to this; applies at the next load" },
        { Setting::kv_type, "Context cache", "Auto picks the best that fits; a fixed type trades length for quality" },
        { Setting::disk_cache, "Disk cache spillover", "Spill prompt cache to SSD and expand context when VRAM is tight" },
        { Setting::disk_cache_mib, "Disk cache limit", "SSD space reserved for saved prompt cache files (2 GB - 32 GB)" } },
      4 },
    { "Chat",
      { { Setting::tools, "File tools", "The browser chat may read and write files in /data/PS5LM/scratch" },
        { Setting::scratch_limit, "Warn above", "A notification when that folder grows past this" },
        { Setting::clear_scratch, "Clear the scratch folder", "Deletes everything the chat's tools wrote" },
        { Setting::api_key, "API key", "The chat page and every client must send it. A change restarts the model" } },
      4 },
    { "Sound and storage",
      { { Setting::sounds, "Sounds", "Interface sounds on the TV" },
        { Setting::download_dir, "Save downloads to", "Internal storage, or PS5LM/models on an M.2 or USB drive" },
        { Setting::storage, "Where PS5LM keeps its files", "Full storage, or its own while the HEN keeps /data closed" } },
      3 },
    { "Developer",
      { { Setting::introspect, "Logits and activations API",
          "Off: /v1/introspect is closed. On: the raw numbers. A change restarts the model" } },
      1 },
    { "Debug report",
      { { Setting::debug_report, "Create a debug report", "One file to attach to a GitHub issue, with no keys or tokens in it" },
        { Setting::report_kernel_log, "Include the kernel log", "Its last 1 MiB, read from klogsrv; off unless you switch it on" } },
      2 },
    { "Updates",
      { { Setting::check_update, "Check for updates", "Look for a newer PS5LM release on GitHub" },
        { Setting::check_updates, "Check automatically at startup", "Ask before downloading. No answer in 60 seconds skips the update." } },
      2 },
    { "Diagnostics", {}, 0 },
};
constexpr int kCategoryCount = std::size(kCategories);
constexpr int kDiagnostics = kCategoryCount - 1;

const Rect kUpdateSheet{ 460, 360, 1000, 360 };
const ui::Hint kUpdateHints[] = { { ui::Button::circle, "No" }, { ui::Button::cross, "Yes, update" } };
ui::HintLayout update_layout() {
    ui::HintLayout layout;
    layout.size = 32;
    layout.text_size = 22;
    layout.cy = kUpdateSheet.y + kUpdateSheet.h - 56;
    return layout;
}

constexpr uint32_t     kCtxSteps[] = { 4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 196608, 262144 };
constexpr const char * kKvSteps[] = { "auto", "f16", "q8_0", "q8_0/q4_0", "q4_0" };
constexpr const char * kDiskCacheSteps[] = { "off", "auto", "on" };
constexpr uint32_t     kDiskCacheMibSteps[] = { 2048, 4096, 8192, 16384, 32768 };
constexpr uint32_t     kScratchSteps[] = { 1, 2, 5, 10, 20 };

constexpr int   kLogLines = 20;
constexpr float kLogLineH = 29.0f;

// ---- small helpers ----------------------------------------------------------------

float put(gfx::DrawList & l, const ui::FontRef & f, std::string_view v, float x, float y, float size, Color c,
           gfx::Align a = gfx::Align::left) {
    return ui::text(l, f, v, x, y, size, c, a);
}

std::string format(const char * fmt, double v) {
    char t[48];
    std::snprintf(t, sizeof(t), fmt, v);
    return t;
}

// "9,120"
std::string thousands(uint64_t v) {
    std::string s = std::to_string(v);
    for (int i = (int) s.size() - 3; i > 0; i -= 3) {
        s.insert((size_t) i, ",");
    }
    return s;
}

// Sizes as the console's own screens give them: binary gigabytes, called GB.
std::string gb(double gib) { return format("%.1f GB", gib); }
std::string gb_text(std::string s) {
    for (size_t at = s.find("GiB"); at != std::string::npos; at = s.find("GiB", at)) {
        s.replace(at, 3, "GB");
    }
    return s;
}

// "Qwen3.8-27B-UD-IQ2_XXS" -> "Qwen3.8 27B" and "UD-IQ2_XXS": the build starts
// at the first part that names a quantization.
bool quant_part(const std::string & p) {
    std::string u = p;
    std::transform(u.begin(), u.end(), u.begin(), [](unsigned char c) { return (char) std::toupper(c); });
    const auto starts = [&](const char * s) { return u.rfind(s, 0) == 0; };
    return u == "UD" || u == "BF16" || u == "F16" || u == "F32" || starts("MXFP") || u.find("_K") != std::string::npos ||
           (u.size() > 1 && (u[0] == 'Q' || starts("IQ") || starts("TQ") || starts("PQ")) &&
            std::isdigit((unsigned char) u[u[0] == 'Q' ? 1 : 2]));
}

void split_name(const std::string & label, std::string * name, std::string * build) {
    std::vector<std::string> parts;
    size_t at = 0;
    while (at <= label.size()) {
        const size_t dash = label.find('-', at);
        parts.push_back(label.substr(at, dash == std::string::npos ? std::string::npos : dash - at));
        if (dash == std::string::npos) {
            break;
        }
        at = dash + 1;
    }
    name->clear();
    build->clear();
    bool in_build = false;
    for (const auto & p : parts) {
        in_build = in_build || quant_part(p);
        std::string & to = in_build ? *build : *name;
        if (!in_build && (p == "it" || p == "Instruct" || p == "GGUF")) {
            continue;
        }
        to += (to.empty() ? "" : in_build ? "-" : " ") + p;
    }
    if (name->empty()) {
        *name = label;
    }
}

// A slim bar: the track, and the share filled.
void meter(gfx::DrawList & l, float x, float y, float w, float share, Color c) {
    l.rounded_rect({ x, y, w, 4 }, 2, kHair);
    if (share > 0.002f) {
        l.rounded_rect({ x, y, std::max(4.0f, w * tween::clamp01(share)), 4 }, 2, c);
    }
}

// The model's speed over the last two minutes as one line, newest on the
// right, on a faint floor; Tesla's energy graph, not a dashboard chart.
// A series of up to 120 points between lo and hi, newest at the right edge.
void plot(gfx::DrawList & l, const std::vector<float> & v, const Rect & g, Color c, float lo, float hi) {
    if (v.size() < 2 || hi <= lo) {
        return;
    }
    const float step = g.w / 119.0f;
    const auto at = [&](float x) { return g.y + g.h - tween::clamp01((x - lo) / (hi - lo)) * g.h; };
    float lx = 0, ly = 0;
    for (size_t age = 0; age < v.size(); ++age) {
        const float x = g.x + g.w - (float) age * step;
        const float y = at(v[v.size() - 1 - age]);
        if (age > 0) {
            l.line(lx, ly, x, y, 2.0f, c);
        }
        lx = x;
        ly = y;
    }
    l.circle(g.x + g.w, at(v.back()), 5, c);
}

void trace(gfx::DrawList & l, const std::vector<float> & v, const Rect & g, Color c) {
    l.line(g.x, g.y + g.h, g.x + g.w, g.y + g.h, 1.5f, kHair);
    float top = 1.0f;
    for (float x : v) {
        top = std::max(top, x);
    }
    plot(l, v, g, c, 0, top * 1.15f);
}

// The dock's line icons, 32 px, drawn with strokes like the rest.
void icon(gfx::DrawList & l, int page, float cx, float cy, Color c) {
    const float w = 2.6f;
    switch (page) {
        case Dashboard::kHomePage:
            l.line(cx - 16, cy - 1, cx, cy - 14, w, c);
            l.line(cx, cy - 14, cx + 16, cy - 1, w, c);
            l.line(cx - 11, cy - 5, cx - 11, cy + 13, w, c);
            l.line(cx + 11, cy - 5, cx + 11, cy + 13, w, c);
            l.line(cx - 11, cy + 13, cx + 11, cy + 13, w, c);
            l.line(cx - 3, cy + 13, cx - 3, cy + 4, w, c);
            l.line(cx + 3, cy + 13, cx + 3, cy + 4, w, c);
            l.line(cx - 3, cy + 4, cx + 3, cy + 4, w, c);
            break;
        case Dashboard::kModelsPage: {
            // A cube: the hexagon and the three edges that meet in front.
            const float r = 15, h = 13;
            const float px[] = { cx, cx + h, cx + h, cx, cx - h, cx - h };
            const float py[] = { cy - r, cy - r / 2, cy + r / 2, cy + r, cy + r / 2, cy - r / 2 };
            for (int i = 0; i < 6; ++i) {
                l.line(px[i], py[i], px[(i + 1) % 6], py[(i + 1) % 6], w, c);
            }
            l.line(cx, cy, cx - h, cy - r / 2, w, c);
            l.line(cx, cy, cx + h, cy - r / 2, w, c);
            l.line(cx, cy, cx, cy + r, w, c);
            break;
        }
        case Dashboard::kApiPage:
            l.line(cx - 7, cy - 10, cx - 16, cy, w, c);
            l.line(cx - 16, cy, cx - 7, cy + 10, w, c);
            l.line(cx + 7, cy - 10, cx + 16, cy, w, c);
            l.line(cx + 16, cy, cx + 7, cy + 10, w, c);
            l.line(cx + 3, cy - 13, cx - 3, cy + 13, w, c);
            break;
        case Dashboard::kConsolePage: {
            // A pulse: the line a monitor draws.
            const float px[] = { cx - 17, cx - 8, cx - 3, cx + 3, cx + 8, cx + 17 };
            const float py[] = { cy + 2, cy + 2, cy - 12, cy + 13, cy, cy };
            for (int i = 0; i < 5; ++i) {
                l.line(px[i], py[i], px[i + 1], py[i + 1], w, c);
            }
            break;
        }
        default: {
            const float knobs[] = { -6, 7, -1 };
            for (int i = 0; i < 3; ++i) {
                const float y = cy - 10 + 10.0f * (float) i;
                l.line(cx - 16, y, cx + 16, y, w, c);
                l.circle(cx + knobs[i], y, 5.5f, kBase);
                l.ring(cx + knobs[i], y, 5.0f, w, c);
            }
            break;
        }
    }
}

// A Tesla-style switch: a pill, blue and knob right when on.
void toggle_switch(gfx::DrawList & l, float right, float cy, bool on) {
    const Rect r{ right - 64, cy - 18, 64, 36 };
    l.rounded_rect(r, 18, on ? kBlue : kHair);
    l.circle(on ? r.x + r.w - 18 : r.x + 18, cy, 14, on ? kInk : kInk2);
}

// Greedy word wrap to `width`; a word longer than a line is cut.
std::vector<std::string> wrap(const ui::FontRef & f, const std::string & raw, float size, float width) {
    std::string text = raw;  // line breaks and tabs have no glyph: spaces
    std::replace_if(text.begin(), text.end(), [](char c) { return c == '\n' || c == '\r' || c == '\t'; }, ' ');
    std::vector<std::string> lines;
    std::string line;
    size_t at = 0;
    while (at < text.size()) {
        size_t end = text.find(' ', at);
        if (end == std::string::npos) {
            end = text.size();
        }
        const std::string word = text.substr(at, end - at);
        const std::string next = line.empty() ? word : line + " " + word;
        if (!line.empty() && f.measure(next, size) > width) {
            lines.push_back(line);
            line = word;
        } else {
            line = next;
        }
        at = end + 1;
    }
    if (!line.empty()) {
        lines.push_back(line);
    }
    for (auto & l : lines) {
        l = f.font->fit(l, size, width);
    }
    return lines;
}

int first_visible(int cursor, int rows) {
    return std::clamp(cursor - kVisibleRows / 2, 0, std::max(0, rows - kVisibleRows));
}

bool in_rect(float x, float y, const Rect & r) {
    return x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h;
}

// Mirrors hui::ui::draw_hints() right-aligned layout.
int controller_hint_hit(float px, float py, const ui::Fonts & fonts, const ui::Hint * hints, int count, float right_x,
                        const ui::HintLayout & layout) {
    if (count <= 0 || py < layout.cy - 28.0f || py > layout.cy + 28.0f) {
        return -1;
    }
    const ui::FontRef & face   = layout.font ? *layout.font : fonts.regular;
    float               cursor = right_x - ui::measure_hints(fonts, hints, count, layout);
    for (int i = 0; i < count; ++i) {
        const ui::Hint & h = hints[i];
        float w = ui::button_width(h.button, layout.size);
        if (h.second != ui::Button::none) {
            w += 6.0f + ui::button_width(h.second, layout.size);
        }
        w += 12.0f + face.measure(h.label, layout.text_size);
        if (px >= cursor - 10.0f && px <= cursor + w + 10.0f) {
            return i;
        }
        cursor += w + layout.item_gap;
    }
    return -1;
}

const char * kbm_cap_label(const ui::Hint & h) {
    if (h.button == ui::Button::l1 && h.second == ui::Button::r1) {
        return "Tab";
    }
    if (h.button == ui::Button::l2 && h.second == ui::Button::r2) {
        return "Q / E";
    }
    switch (h.button) {
        case ui::Button::cross: return "Enter";
        case ui::Button::circle: return "Esc";
        case ui::Button::square: return "X";
        case ui::Button::triangle: return "T";
        case ui::Button::l1: return "[";
        case ui::Button::r1: return "]";
        case ui::Button::l2: return "Q";
        case ui::Button::r2: return "E";
        case ui::Button::dpad: return h.label && std::strcmp(h.label, "Scroll") == 0 ? "Wheel" : "Arrows";
        case ui::Button::options: return "F10";
        default: return "";
    }
}

void measure_kbm_item(const ui::Fonts & fonts, const ui::Hint & h, const ui::HintLayout & layout,
                      float * out_cap_w, float * out_label_w, float * out_total_w) {
    const ui::FontRef & face     = layout.font ? *layout.font : fonts.regular;
    const char *        cap_txt  = kbm_cap_label(h);
    const float         cap_size = layout.text_size * 0.85f;
    const float         cap_text = fonts.semibold.measure(cap_txt, cap_size);
    const float         cap_w    = cap_txt[0] == '\0' ? 0.0f : std::max(layout.size, cap_text + 22.0f);
    const float         lbl_w    = h.label ? face.measure(h.label, layout.text_size) : 0.0f;
    if (out_cap_w) *out_cap_w = cap_w;
    if (out_label_w) *out_label_w = lbl_w;
    if (out_total_w) *out_total_w = cap_w + (cap_w > 0.0f ? 10.0f : 0.0f) + lbl_w;
}

float measure_kbm_total(const ui::Fonts & fonts, const ui::Hint * hints, int count, const ui::HintLayout & layout) {
    float total = 0.0f;
    for (int i = 0; i < count; ++i) {
        float item_w = 0.0f;
        measure_kbm_item(fonts, hints[i], layout, nullptr, nullptr, &item_w);
        total += item_w;
        if (i + 1 < count) {
            total += layout.item_gap;
        }
    }
    return total;
}

// Mirrors Dashboard::draw_action_hints() KBM cap-and-label layout.
int kbm_hint_hit(float px, float py, const ui::Fonts & fonts, const ui::Hint * hints, int count, float right_x,
                 const ui::HintLayout & layout) {
    if (count <= 0 || py < layout.cy - 28.0f || py > layout.cy + 28.0f) {
        return -1;
    }
    float cursor = right_x - measure_kbm_total(fonts, hints, count, layout);
    for (int i = 0; i < count; ++i) {
        float item_w = 0.0f;
        measure_kbm_item(fonts, hints[i], layout, nullptr, nullptr, &item_w);
        if (px >= cursor - 10.0f && px <= cursor + item_w + 10.0f) {
            return i;
        }
        cursor += item_w + layout.item_gap;
    }
    return -1;
}

// 2 error, 1 warning, 0 neither. llama.cpp marks its lines " E " and " W ";
// the rest is matched by words, so "failures=0" is not an error.
int log_level(const std::string & line) {
    std::string low = line;
    std::transform(low.begin(), low.end(), low.begin(), [](unsigned char ch) { return (char) std::tolower(ch); });
    const auto has = [&](const char * w) { return low.find(w) != std::string::npos; };
    if (line.find(" E ") != std::string::npos || has("error") || has("failed") || has("exception") || has("fatal") ||
        has("abort")) {
        return 2;
    }
    if (line.find(" W ") != std::string::npos || has("warn")) {
        return 1;
    }
    return 0;
}

// "2.1 of 10.4 GB, 3.8 MB/s, 37 min left", or the note of one that waits.
std::string download_line(const Download & d) {
    char t[200];
    const double done = d.done / 1073741824.0, all = d.bytes / 1073741824.0;
    if (d.state == DownloadState::running && d.mbps > 0.05) {
        const double left_s = (double) (d.bytes - std::min(d.done, d.bytes)) / (d.mbps * 1e6);
        if (left_s >= 3600) {
            std::snprintf(t, sizeof(t), "%.1f of %.1f GB, %.1f MB/s, %.0f h %02.0f min left", done, all, d.mbps,
                          std::floor(left_s / 3600), std::fmod(left_s / 60, 60));
        } else {
            std::snprintf(t, sizeof(t), "%.1f of %.1f GB, %.1f MB/s, %.0f min left", done, all, d.mbps, std::ceil(left_s / 60));
        }
        return d.note.empty() ? std::string(t) : std::string(t) + ", " + d.note;  // the note: written without ftpsrv
    }
    std::snprintf(t, sizeof(t), "%.1f of %.1f GB", done, all);
    if (d.state == DownloadState::running) {
        // No speed: starting, or every piece is in and the note says the SHA-256 check's progress (#30).
        return std::string(t) + ", " + (d.note.empty() ? "starting" : d.note);
    }
    if (d.state == DownloadState::done) {
        return d.note;
    }
    if (!d.note.empty()) {
        return std::string(t) + ", " + d.note;
    }
    return d.state == DownloadState::queued ? std::string(t) + ", waiting its turn" : t;
}

// The value of a setting as its row shows it, and one step of it.
std::string setting_text(const Settings & s, Setting id, const std::vector<ModelRow> & models,
                         const std::vector<Drive> & drives) {
    switch (id) {
        case Setting::default_model: {
            if (s.default_model.empty()) {
                return "None";
            }
            for (const auto & m : models) {
                if (m.file == s.default_model) {
                    std::string name, build;
                    split_name(m.label, &name, &build);
                    return name + "  " + build;
                }
            }
            return "Missing";
        }
        case Setting::ctx_cap: return format("%.0fk tokens", s.ctx_cap / 1024.0);
        case Setting::kv_type: return s.kv_type == "auto" ? "Auto" : s.kv_type;
        case Setting::disk_cache:
            return s.disk_cache == "on" ? "Always on" : (s.disk_cache == "auto" ? "Auto (when near full)" : "Off");
        case Setting::disk_cache_mib: return format("%.0f GB", s.disk_cache_mib / 1024.0);
        case Setting::scratch_limit: return format("%.0f GB", (double) s.scratch_limit_gib);
        case Setting::api_key: return s.api_key.empty() ? "Off" : s.api_key;
        case Setting::download_dir: {
            for (const auto & d : drives) {
                if (d.models == s.download_dir) {
                    return d.name;
                }
            }
            return drive_name(s.download_dir) + ", not found";
        }
        default: return "";
    }
}

bool is_toggle(Setting id) {
    return id == Setting::auto_load || id == Setting::sounds || id == Setting::tools || id == Setting::introspect
        || id == Setting::report_kernel_log || id == Setting::check_updates;
}

bool & toggle_ref(Settings & s, Setting id) {
    switch (id) {
        case Setting::auto_load:         return s.auto_load;
        case Setting::check_updates:     return s.check_updates;
        case Setting::sounds:            return s.sounds;
        case Setting::introspect:        return s.introspect;
        case Setting::report_kernel_log: return s.report_kernel_log;
        default:                         return s.tools;
    }
}

bool toggle_value(const Settings & s, Setting id) {
    return is_toggle(id) && toggle_ref(const_cast<Settings &>(s), id);
}

// A row that does something when pressed, with no value of its own.
bool is_action(Setting id) { return id == Setting::clear_scratch || id == Setting::debug_report || id == Setting::check_update; }

// Used and whole size of the app's storage, from its drive, as the row shows it.
std::string app_storage_text(const std::vector<Drive> & drives, double size_gib) {
    for (const auto & d : drives) {
        if (d.name == "App storage" && d.total > 0) {
            return format("App storage, %.1f", d.total - d.free) + format(" of %.0f GB used", d.total);
        }
    }
    return format("App storage, %.0f GB", size_gib);
}

// A row's choices, for the list X opens under it: each with the settings it
// would make, and whether it is the one set now.
struct Choice {
    std::string label, note;
    Settings    value;
    bool        current = false;
};

std::vector<Choice> choices_of(const Settings & s, Setting id, const std::vector<ModelRow> & models,
                               const std::vector<Drive> & drives) {
    std::vector<Choice> out;
    const auto add = [&](std::string label, std::string note, bool current, auto set) {
        Choice c{ std::move(label), std::move(note), s, current };
        set(c.value);
        out.push_back(std::move(c));
    };
    switch (id) {
        case Setting::default_model:
            add("None", "Wait for a choice", s.default_model.empty(), [](Settings & v) { v.default_model.clear(); });
            for (const auto & m : models) {
                if (m.fits) {
                    std::string name, build;
                    split_name(m.label, &name, &build);
                    add(name + "  " + build, gb(m.size_gib), m.file == s.default_model,
                        [&](Settings & v) { v.default_model = m.file; });
                }
            }
            break;
        case Setting::ctx_cap:
            for (uint32_t c : kCtxSteps) {
                add(format("%.0fk tokens", c / 1024.0), "", s.ctx_cap == c, [c](Settings & v) { v.ctx_cap = c; });
            }
            break;
        case Setting::kv_type: {
            const char * notes[] = {
                "Best that fits",
                "Full quality, most VRAM",
                "Near full, half VRAM",
                "Q8 keys, Q4 values",
                "Smallest, quarter VRAM",
            };
            for (size_t i = 0; i < std::size(kKvSteps); ++i) {
                const std::string t = kKvSteps[i];
                add(i == 0 ? "Auto" : t, notes[i], s.kv_type == t, [&](Settings & v) { v.kv_type = t; });
            }
            break;
        }
        case Setting::disk_cache: {
            const char * labels[] = { "Off", "Auto (when near full)", "Always on" };
            const char * notes[] = {
                "RAM only, no spillover",
                "Spill when headroom low",
                "Always use SSD cache",
            };
            for (size_t i = 0; i < std::size(kDiskCacheSteps); ++i) {
                const std::string mode = kDiskCacheSteps[i];
                add(labels[i], notes[i], s.disk_cache == mode, [mode](Settings & v) { v.disk_cache = mode; });
            }
            break;
        }
        case Setting::disk_cache_mib:
            for (uint32_t m : kDiskCacheMibSteps) {
                add(format("%.0f GB", m / 1024.0), "", s.disk_cache_mib == m, [m](Settings & v) { v.disk_cache_mib = m; });
            }
            break;
        case Setting::scratch_limit:
            for (uint32_t g : kScratchSteps) {
                add(format("%.0f GB", (double) g), "", s.scratch_limit_gib == g, [g](Settings & v) { v.scratch_limit_gib = g; });
            }
            break;
        case Setting::api_key:
            add("Off", "Anyone on this network", s.api_key.empty(), [](Settings & v) { v.api_key.clear(); });
            if (!s.api_key.empty()) {
                add(s.api_key, "In use", true, [](Settings &) {});
            }
            add("Make a new key", s.api_key.empty() ? "" : "The old one stops working", false,
                [](Settings & v) { v.api_key = kMakeApiKey; });
            break;
        case Setting::download_dir:
            for (const auto & d : drives) {
                add(d.name, d.total > 0 ? gb(d.free) + " free" : "", d.models == s.download_dir,
                    [&](Settings & v) { v.download_dir = d.models; });
            }
            break;
        default: break;
    }
    return out;
}

// The base name a suggestion's model file has on the console.
const char * local_name(const SuggestedFile & f) { return f.save_as ? f.save_as : f.file; }

// What Square sends from Home, in turn: something to show the model off with.
constexpr const char * kChatDemos[] = {
    "In two sentences, how can a PS5 run a language model?",
    "Write a haiku about a game console that dreams in tokens.",
    "Give me three names for a home AI server that lives under the TV.",
    "What is 17 times 23? Show the steps in one line.",
};
constexpr const char * kDecisionDemos[] = {
    "I was charged twice this month. Refund me or I cancel.",
    "Love the new update, everything is so much faster now!",
    "Where can I find the invoice for last month?",
    "Third time asking. Cancel my subscription today.",
};
constexpr int kDemos = 4;

}  // namespace

// ---- state ------------------------------------------------------------------------

Dashboard::Dashboard(const ui::Fonts & fonts) : fonts_(fonts) {
    // The message prompt in the dashboard's own colours, with Turkish letters
    // over the space bar.
    ui::Theme & t = prompt_.style.theme;
    t.page = kBase;
    t.surface = kSurface;
    t.surface_high = kRaised;
    t.text = t.page_text = kInk;
    t.text_muted = t.page_text_muted = kInk2;
    t.primary = t.accent = kBlue;
    t.on_primary = t.on_secondary = kInk;
    t.secondary = kRaised;
    t.outline = kHair;
    t.focus = kBlue;
    t.heading = ui::FontRole::semibold;
    t.radius = 14;
    t.radius_card = 24;
    prompt_.style.frosted = false;
    prompt_.style.width = 1100;
    prompt_.style.max_length = 400;
    prompt_.keyboard.style.bindings = ui::KeyboardBindings::standard();
    prompt_.keyboard.style.pitch_by_column = false;
    prompt_.keyboard.style.erase = Cue::type;
    ui::KeyboardLayout letters = ui::KeyboardLayout::letters();
    const char * tr[][2] = { { "\xC3\xA7", "\xC3\x87" }, { "\xC4\x9F", "\xC4\x9E" }, { "\xC4\xB1", "I" },
                             { "\xC4\xB0", "\xC4\xB0" }, { "\xC3\xB6", "\xC3\x96" }, { "\xC5\x9F", "\xC5\x9E" },
                             { "\xC3\xBC", "\xC3\x9C" } };
    std::vector<ui::KeyboardKey> row;
    for (const auto & k : tr) {
        row.push_back({ ui::KeyKind::character, k[0], k[1] });
    }
    letters.rows.insert(letters.rows.end() - 1, row);
    prompt_.keyboard.set_layouts({ letters, ui::KeyboardLayout::symbols() });
}

void Dashboard::open_library() {
    page_from_ = page_;
    page_ = kModelsPage;
    page_age_ = 0;
    section_ = kLocal;
    in_list_ = true;
    local_cursor_ = 0;
    for (int i = 0; i < (int) live_.models.size(); ++i) {
        if (live_.models[(size_t) i].current) {
            local_cursor_ = i;
        }
    }
}

void Dashboard::show_downloads() {
    go_to(kModelsPage, nullptr);
    section_ = kDownloads;
    in_list_ = true;
}

bool Dashboard::wants_logs() const { return page_ == kSettingsPage && setting_category_ == kDiagnostics; }

void Dashboard::go_to(int page, ui::Feedback * feedback) {
    page_from_ = page_;
    page_ = page;
    page_age_ = 0;
    if (feedback) {
        feedback->play(Cue::tab);
    }
}

void Dashboard::set_logs(std::vector<std::string> app, std::vector<std::string> llama) {
    app_log_ = std::move(app);
    llama_log_ = std::move(llama);
    refilter_logs();
}

void Dashboard::refilter_logs() {
    const auto keep = [&](const std::string & line) { return !log_errors_ || log_level(line) > 0; };
    app_view_.clear();
    llama_view_.clear();
    std::copy_if(app_log_.begin(), app_log_.end(), std::back_inserter(app_view_), keep);
    std::copy_if(llama_log_.begin(), llama_log_.end(), std::back_inserter(llama_view_), keep);
    log_scroll_ = std::min(log_scroll_, std::max(0, (int) log_view().size() - kLogLines));
}

// ---- input ------------------------------------------------------------------------

void Dashboard::update(const hui::InputFrame & raw, float dt, ui::Feedback & feedback,
                       const TextInput & text, const PointerInput & pointer, const InputActivity & activity) {
    pointer_ = pointer;
    if (activity.pad_active) {
        input_mode_ = InputMode::controller;
    } else if (activity.usb_active) {
        input_mode_ = InputMode::keyboard_mouse;
    } else if (!activity.pad_connected && activity.usb_connected) {
        input_mode_ = InputMode::keyboard_mouse;
    }
    prompt_.keyboard.style.binding_glyphs = (input_mode_ == InputMode::controller);

    const hui::InputFrame none{};
    const bool dialog = market_confirm_ || market_space_ || picker_ || report_dialog_ || storage_dialog_;
    hui::InputFrame input = busy() ? none : raw;  // busy: the screen says so, buttons wait
    age_ += dt;
    clock_ += dt;
    page_age_ += dt;

    // The load's share moves on every frame, not once a second as it is measured.
    const float load = live_.state == ServerState::loading ? std::max(0.0f, live_.load_progress) : 0.0f;
    load_shown_ = load < load_shown_ ? load : load_shown_ + (load - load_shown_) * std::min(1.0f, dt * 2.5f);

    // Two sounds come from events, not buttons: a model ready, a download saved.
    const bool serving = live_.state == ServerState::ready || live_.state == ServerState::generating;
    if (serving && !was_serving_) {
        feedback.play(Cue::notify);
    }
    was_serving_ = serving;
    std::vector<std::string> unfinished;
    for (const auto & d : market_.downloads) {
        if (d.state != DownloadState::done) {
            unfinished.push_back(d.file);
        } else if (std::find(unfinished_.begin(), unfinished_.end(), d.file) != unfinished_.end()) {
            feedback.play(Cue::complete);
        }
    }
    unfinished_ = std::move(unfinished);

    // Wait for any other question to close. Consume the opening frame so an
    // unrelated press cannot approve an offer that has yet to be drawn.
    if (offer_update_ && !settings_.check_updates) offer_update_ = false;
    if (offer_update_ && !busy() && !dialog && !prompt_.visible()) {
        offer_update_ = false;
        update_prompt_.open(UpdatePrompt::Clock::now());
        feedback.play(Cue::modal_open);
        return;
    }
    if (!busy()) {
        if (prompt_.is_open() && !text.empty()) {
            update_prompt_text(text, feedback);
        }
        handle_pointer(pointer, &input, feedback);
    }

    if (update_prompt_.visible()) {
        if (update_prompt_.answer(input.is_pressed(Action::confirm), input.is_pressed(Action::back), UpdatePrompt::Clock::now())) {
            request_ = { Request::install_update, update_.version };
            feedback.play(Cue::select);
        } else if (!update_prompt_.visible()) {
            feedback.play(Cue::modal_close);
        }
        return;
    }

    // L1/R1 walk the dock, unless a question is open. A message being typed
    // takes every button until it is sent or dropped.
    const int step = input.is_pressed(Action::page_next) ? 1 : input.is_pressed(Action::page_prev) ? -1 : 0;
    if (storage_dialog_) {
        update_storage_dialog(input, feedback);
    } else if (prompt_.is_open()) {
        if (prompt_.handle(input, feedback) == ui::Event::activated) {
            request_ = { Request::ask, prompt_.text() };
        }
    } else if (step != 0 && !dialog) {
        if (input_mode_ == InputMode::keyboard_mouse) {
            go_to((page_ + step + kPages) % kPages, &feedback);
        } else {
            const int next = page_ + step;
            if (next >= 0 && next < kPages) {
                go_to(next, &feedback);
            } else {
                feedback.play(Cue::error);
            }
        }
    } else if (page_ == kHomePage) {
        update_home(input, feedback);
    } else if (page_ == kModelsPage) {
        update_models(input, feedback);
    } else if (page_ == kConsolePage) {
        // L2 the last two minutes, R2 the last hour.
        const int to = input.is_pressed(Action::jump_next) ? 1 : input.is_pressed(Action::jump_prev) ? 0 : -1;
        if (to >= 0 && (to == 1) != console_hour_) {
            console_hour_ = to == 1;
            feedback.play(Cue::tab);
        } else if (to >= 0) {
            feedback.play(Cue::error);
        }
    } else if (page_ == kSettingsPage) {
        update_settings(input, feedback);
    }
    if (prompt_.is_open()) {
        prompt_.field.set_helper(
            input_mode_ == InputMode::keyboard_mouse
                ? "Type on your keyboard or click keys  \xC2\xB7  Enter to send  \xC2\xB7  Esc to cancel"
                : "");
    }
    prompt_.update(dt);

    // Where the highlight goes: a section or a row on Models, a category or a
    // row on Settings.
    float target = kListY;
    if (page_ == kModelsPage) {
        int row = section_;
        if (in_list_) {
            const int cursor = section_ == kLocal ? local_cursor_ : section_ == kSuggested ? suggested_cursor_
                             : section_ == kDownloads ? dl_cursor_ : market_files_ ? market_file_ : market_repo_;
            const int count = section_ == kLocal ? (int) live_.models.size() : section_ == kSuggested ? kSuggestionCount
                            : section_ == kDownloads ? (int) market_.downloads.size()
                            : market_files_ && market_.open >= 0 && market_.open < (int) market_.repos.size()
                                ? (int) market_.repos[(size_t) market_.open].files.size() : (int) market_.repos.size();
            row = cursor - first_visible(cursor, count);
            target = kListY + (section_ == kSearch ? 72.0f : 0.0f) + (float) row * kRowPitch;
        } else {
            target = kListY + (float) row * kRailPitch;
        }
    } else if (page_ == kSettingsPage) {
        target = in_rows_ && setting_category_ != kDiagnostics ? kListY + (float) setting_row_ * kRowPitch
                                                              : kListY + (float) setting_category_ * kRailPitch;
    }
    if (age_ <= dt) {
        rows_y_.snap(target);
    }
    rows_y_.target = target;
    rows_y_.update(dt, 22.0f);
    dock_x_.target = (float) page_;
    dock_x_.update(dt, 18.0f);
}

void Dashboard::update_home(const hui::InputFrame & input, ui::Feedback & feedback) {
    const bool decision = !live_.decision.empty();
    const bool serving = live_.state == ServerState::ready || live_.state == ServerState::generating;
    if (input.is_pressed(Action::confirm)) {
        open_library();
        feedback.play(Cue::select);
    } else if ((input.is_pressed(Action::west) || input.is_pressed(Action::north)) && !serving) {
        feedback.play(Cue::error);  // nothing answers yet
    } else if (input.is_pressed(Action::west)) {
        request_ = { Request::ask, (decision ? kDecisionDemos : kChatDemos)[demo_++ % kDemos] };
        feedback.play(Cue::select);
    } else if (input.is_pressed(Action::north)) {
        prompt_.set_title(decision ? "Text to decide on" : "Message");
        prompt_.field.set_placeholder(decision ? "A customer message, a review, a ticket" : "Ask anything");
        prompt_.open(feedback);
    }
}

void Dashboard::update_models(const hui::InputFrame & input, ui::Feedback & feedback) {
    if (market_confirm_ || market_space_) {
        update_market(input, feedback);
        return;
    }
    if (!in_list_) {
        if (input.nav == Direction::up || input.nav == Direction::down) {
            const int next = section_ + (input.nav == Direction::down ? 1 : -1);
            if (next >= 0 && next < kSections) {
                section_ = next;
                feedback.play(Cue::focus);
                if (section_ == kSearch && !market_searched_) {
                    market_searched_ = true;
                    request_ = { Request::market_search, "" };
                }
            } else if (!input.nav_repeat) {
                feedback.play(Cue::error);
            }
        }
        if (input.nav == Direction::right || input.is_pressed(Action::confirm)) {
            in_list_ = true;
            feedback.play(Cue::select);
        }
        return;
    }
    // Left from a list's top level, or Circle there, goes back to the sections.
    const bool top = !(section_ == kSearch && market_files_);
    if (top && (input.nav == Direction::left || input.is_pressed(Action::back))) {
        in_list_ = false;
        dl_confirm_ = -1;
        feedback.play(Cue::back);
        return;
    }
    switch (section_) {
        case kLocal: update_local(input, feedback); break;
        case kSuggested: update_suggested(input, feedback); break;
        case kSearch: update_market(input, feedback); break;
        default: update_downloads(input, feedback); break;
    }
}

namespace {

// Up and down through a list: true when the cursor moved.
bool walk(const hui::InputFrame & input, int & cursor, int count, ui::Feedback & feedback) {
    if (input.nav != Direction::up && input.nav != Direction::down) {
        return false;
    }
    const int next = cursor + (input.nav == Direction::down ? 1 : -1);
    if (next >= 0 && next < count) {
        cursor = next;
        feedback.play(Cue::focus);
        return true;
    }
    if (!input.nav_repeat) {
        feedback.play(Cue::error);
    }
    return false;
}

}  // namespace

void Dashboard::update_local(const hui::InputFrame & input, ui::Feedback & feedback) {
    const int rows = (int) live_.models.size();
    local_cursor_ = std::clamp(local_cursor_, 0, std::max(0, rows - 1));
    walk(input, local_cursor_, rows, feedback);
    if (input.is_pressed(Action::confirm) && rows > 0) {
        const ModelRow & m = live_.models[(size_t) local_cursor_];
        if (m.current) {
            request_ = { Request::unload, m.file };
            feedback.play(Cue::select);
        } else if (m.fits) {
            request_ = { Request::load, m.file };
            feedback.play(Cue::launch);
        } else {
            feedback.play(Cue::error);
        }
    }
}

void Dashboard::update_suggested(const hui::InputFrame & input, ui::Feedback & feedback) {
    walk(input, suggested_cursor_, kSuggestionCount, feedback);
    if (input.is_pressed(Action::confirm)) {
        const Suggestion & s = kSuggestions[suggested_cursor_];
        bool here = false;
        for (const auto & m : live_.models) {
            here = here || m.label + ".gguf" == local_name(s.model);
        }
        if (here) {
            feedback.play(Cue::error);
        } else {
            request_ = { Request::suggested_download, settings_.download_dir, suggested_cursor_ };
            feedback.play(Cue::select);
        }
    }
}

// After the space check: ask about a loaded model first, or start.
void Dashboard::start_download(ui::Feedback & feedback) {
    if (!live_.model_label.empty() && live_.free_gib < 2.0) {
        market_confirm_ = true;  // a model holds the memory: ask first
        feedback.play(Cue::modal_open);
    } else {
        request_ = { Request::market_download, market_dir_, market_.open, market_file_ };
        feedback.play(Cue::select);
    }
}

void Dashboard::update_market(const hui::InputFrame & input, ui::Feedback & feedback) {
    // The download does not fit where it would go.
    if (market_space_) {
        if (input.is_pressed(Action::confirm) && !market_dir_.empty()) {
            market_space_ = false;
            start_download(feedback);
        } else if (input.is_pressed(Action::back)) {
            market_space_ = false;
            feedback.play(Cue::modal_close);
        }
        return;
    }
    // The question before a download while a model holds the memory.
    if (market_confirm_) {
        if (input.is_pressed(Action::north)) {
            request_ = { Request::market_download_unload, market_dir_, market_.open, market_file_ };
            market_confirm_ = false;
            feedback.play(Cue::select);
        } else if (input.is_pressed(Action::confirm)) {
            request_ = { Request::market_download, market_dir_, market_.open, market_file_ };
            market_confirm_ = false;
            feedback.play(Cue::select);
        } else if (input.is_pressed(Action::back)) {
            market_confirm_ = false;
            feedback.play(Cue::modal_close);
        }
        return;
    }
    const int chip = input.is_pressed(Action::jump_next) ? 1 : input.is_pressed(Action::jump_prev) ? -1 : 0;
    if (chip != 0) {
        const int next = market_chip_ + chip;
        if (next >= 0 && next < kMarketChipCount) {
            market_chip_ = next;
            market_repo_ = 0;
            market_files_ = false;
            request_ = { Request::market_search, next == 0 ? std::string() : std::string(kMarketChips[next]) };
            feedback.play(Cue::tab);
        } else {
            feedback.play(Cue::error);
        }
        return;
    }
    const int repos = (int) market_.repos.size();
    const MarketRepo * open = market_.open >= 0 && market_.open < repos ? &market_.repos[(size_t) market_.open] : nullptr;
    const int files = open ? (int) open->files.size() : 0;
    int & cursor = market_files_ ? market_file_ : market_repo_;
    if (walk(input, cursor, market_files_ ? files : repos, feedback) && market_files_) {
        request_ = { Request::market_plan, "", market_.open, cursor };
    }
    if (input.is_pressed(Action::confirm)) {
        if (!market_files_ && cursor < repos) {
            request_ = { Request::market_open, "", cursor, -1 };
            market_files_ = true;
            market_file_ = 0;
            feedback.play(Cue::select);
        } else if (market_files_ && open && cursor < files) {
            const MarketFile & f = open->files[(size_t) cursor];
            const double need = (f.total_bytes ? f.total_bytes : f.bytes) / 1073741824.0 + 1.0;  // and 1 GiB spare, as Market::download wants
            const Drive * to = nullptr;
            const Drive * other = nullptr;  // the roomiest other drive it fits on
            for (const auto & d : live_.drives) {
                if (d.models == settings_.download_dir) {
                    to = &d;
                } else if (d.free >= need && (!other || d.free > other->free)) {
                    other = &d;
                }
            }
            market_dir_.clear();
            if (f.fits == 0) {
                feedback.play(Cue::error);  // too big
            } else if (!to || (to->total > 0 && to->free < need)) {  // unknown space (no exporter) does not block
                market_space_ = true;
                market_dir_ = other ? other->models : "";
                feedback.play(Cue::modal_open);
            } else {
                start_download(feedback);
            }
        }
    }
    // Square: read this file's header now and say whether it fits.
    if (input.is_pressed(Action::west) && market_files_ && open && cursor < files) {
        const MarketFile & f = open->files[(size_t) cursor];
        if (f.fits == -1 || f.fits == -2) {
            request_ = { Request::market_plan, "", market_.open, cursor };
            feedback.play(Cue::select);
        } else {
            feedback.play(Cue::error);  // checked already
        }
    }
    if (input.is_pressed(Action::back) && market_files_) {
        market_files_ = false;
        feedback.play(Cue::back);
    }
    // The first file of a freshly opened repository gets planned too.
    if (request_.kind == Request::none && market_files_ && files > 0 && market_file_ == 0 && open->files[0].fits == -1 &&
        !open->files[0].checking && !market_.busy) {
        request_ = { Request::market_plan, "", market_.open, 0 };
    }
}

void Dashboard::update_downloads(const hui::InputFrame & input, ui::Feedback & feedback) {
    const int rows = (int) market_.downloads.size();
    dl_cursor_ = std::clamp(dl_cursor_, 0, std::max(0, rows - 1));
    if (walk(input, dl_cursor_, rows, feedback)) {
        dl_confirm_ = -1;
    }
    if (rows == 0) {
        return;
    }
    const Download & d = market_.downloads[(size_t) dl_cursor_];
    if (input.is_pressed(Action::confirm)) {
        if (d.state == DownloadState::running || d.state == DownloadState::retrying || d.state == DownloadState::queued) {
            request_ = { Request::download_pause, "", dl_cursor_ };
            feedback.play(Cue::select);
        } else if (d.state == DownloadState::paused || d.state == DownloadState::failed) {
            request_ = { Request::download_resume, "", dl_cursor_ };
            feedback.play(Cue::select);
        } else {
            feedback.play(Cue::error);
        }
    }
    // Square: a finished one leaves the list; any other is cancelled and its
    // partial file deleted, after a second press.
    if (input.is_pressed(Action::west)) {
        if (d.state == DownloadState::done || dl_confirm_ == dl_cursor_) {
            request_ = { Request::download_remove, "", dl_cursor_ };
            dl_confirm_ = -1;
            feedback.play(Cue::select);
        } else {
            dl_confirm_ = dl_cursor_;
            feedback.play(Cue::modal_open);
        }
    }
}

void Dashboard::update_settings(const hui::InputFrame & input, ui::Feedback & feedback) {
    if (picker_) {
        update_picker(input, feedback);
        return;
    }
    // What a debug report holds, before the first one.
    if (report_dialog_) {
        if (input.is_pressed(Action::confirm)) {
            report_dialog_ = false;
            request_ = { Request::debug_report, "" };
            feedback.play(Cue::select);
        } else if (input.is_pressed(Action::back)) {
            report_dialog_ = false;
            feedback.play(Cue::modal_close);
        }
        return;
    }
    if (!in_rows_) {
        if (input.nav == Direction::up || input.nav == Direction::down) {
            const int next = setting_category_ + (input.nav == Direction::down ? 1 : -1);
            if (next >= 0 && next < kCategoryCount) {
                setting_category_ = next;
                setting_row_ = 0;
                log_scroll_ = 0;
                feedback.play(Cue::focus);
            } else if (!input.nav_repeat) {
                feedback.play(Cue::error);
            }
        }
        if (input.nav == Direction::right || input.is_pressed(Action::confirm)) {
            in_rows_ = true;
            feedback.play(Cue::select);
        }
        return;
    }
    if (input.is_pressed(Action::back) || input.nav == Direction::left) {
        in_rows_ = false;
        feedback.play(Cue::back);
        return;
    }
    if (setting_category_ == kDiagnostics) {
        update_logs(input, feedback);
        return;
    }
    const SettingCategory & c = kCategories[setting_category_];
    walk(input, setting_row_, c.count, feedback);
    const Setting id = c.rows[setting_row_].id;
    if (!input.is_pressed(Action::confirm)) {
        return;
    }
    // Cross does what the row is: clears, flips a switch, or opens its choices.
    if (id == Setting::clear_scratch) {
        request_ = { Request::clear_scratch, "" };
        feedback.play(Cue::select);
    } else if (id == Setting::storage) {
        if (full_storage_) {
            feedback.play(Cue::error);  // nothing to choose
        } else {
            storage_dialog_ = true;
            storage_howto_ = false;
            feedback.play(Cue::modal_open);
        }
    } else if (id == Setting::check_update) {
        if (update_.state == UpdateState::available) {
            offer_update_ = false;
            update_prompt_.open(UpdatePrompt::Clock::now());
            feedback.play(Cue::modal_open);
        } else if (update_.state == UpdateState::checking || update_.state == UpdateState::installed) {
            feedback.play(Cue::error);
        } else {
            request_ = { Request::check_update, "" };
            feedback.play(Cue::select);
        }
    } else if (id == Setting::debug_report) {
        if (report_busy_) {
            feedback.play(Cue::error);  // one is being written
        } else if (!settings_.report_explained) {
            report_dialog_ = true;
            feedback.play(Cue::modal_open);
        } else {
            request_ = { Request::debug_report, "" };
            feedback.play(Cue::select);
        }
    } else if (is_toggle(id)) {
        bool & on = toggle_ref(settings_, id);
        on = !on;
        request_ = { Request::settings, "" };
        feedback.play(Cue::toggle);
    } else {
        const auto all = choices_of(settings_, id, live_.models, live_.drives);
        picker_ = true;
        picker_cursor_ = 0;
        for (int i = 0; i < (int) all.size(); ++i) {
            picker_cursor_ = all[(size_t) i].current ? i : picker_cursor_;
        }
        feedback.play(Cue::modal_open);
    }
}

void Dashboard::update_picker(const hui::InputFrame & input, ui::Feedback & feedback) {
    const auto all = choices_of(settings_, kCategories[setting_category_].rows[setting_row_].id, live_.models, live_.drives);
    picker_cursor_ = std::clamp(picker_cursor_, 0, std::max(0, (int) all.size() - 1));
    walk(input, picker_cursor_, (int) all.size(), feedback);
    if (input.is_pressed(Action::confirm) && !all.empty()) {
        settings_ = all[(size_t) picker_cursor_].value;
        request_ = { Request::settings, "" };
        picker_ = false;
        feedback.play(Cue::select);
    } else if (input.is_pressed(Action::back)) {
        picker_ = false;
        feedback.play(Cue::modal_close);
    }
}

void Dashboard::update_logs(const hui::InputFrame & input, ui::Feedback & feedback) {
    const int most = std::max(0, (int) log_view().size() - kLogLines);
    if (input.nav == Direction::up || input.nav == Direction::down) {
        const int next = std::clamp(log_scroll_ + (input.nav == Direction::up ? 3 : -3), 0, most);
        if (next != log_scroll_) {
            log_scroll_ = next;
            feedback.play(Cue::focus);
        } else if (!input.nav_repeat) {
            feedback.play(Cue::error);
        }
    }
    if (input.is_pressed(Action::west)) {
        log_llama_ = !log_llama_;
        log_scroll_ = 0;
        feedback.play(Cue::tab);
    }
    if (input.is_pressed(Action::north)) {
        log_errors_ = !log_errors_;
        refilter_logs();
        log_scroll_ = 0;
        feedback.play(Cue::toggle);
    }
    if (input.is_pressed(Action::confirm)) {
        log_scroll_ = 0;  // back to the newest
        feedback.play(Cue::select);
    }
}

// ---- drawing: the frame ---------------------------------------------------------------

void Dashboard::draw(DashboardFrame & frame) const {
    frame.backdrop.mode = gfx::BackdropMode::gradient;
    frame.backdrop.colors[0] = Color::rgb(0x151618);
    frame.backdrop.colors[1] = kBase;
    frame.backdrop.colors[2] = kBase;
    frame.backdrop.time = clock_;

    gfx::DrawList & scene = frame.scene;
    // A page fades in and settles from a little below, the way a card rises
    // out of a car's dock.
    const float in = tween::cubic_out(tween::clamp01(page_age_ / 0.32f));
    scene.push_transform(1.0f, 960, 540, 0, 18.0f * (1.0f - in));
    scene.push_opacity(in);
    switch (page_) {
        case kHomePage: draw_home(scene); break;
        case kModelsPage: draw_models(scene); break;
        case kApiPage: draw_api(scene); break;
        case kConsolePage: draw_console(scene); break;
        default: draw_settings(scene); break;
    }
    scene.pop_opacity();
    scene.pop_transform();
    draw_status(scene);
    draw_dock(scene);
    draw_hints(scene);
    draw_dialogs(frame.overlay);
    if (picker_ && page_ == kSettingsPage) {
        draw_picker(frame.overlay);
    }
    if (prompt_.visible()) {
        ui::Canvas canvas{ frame.overlay, fonts_, 0, clock_ };
        prompt_.draw(canvas);
    }
    if (busy()) {
        draw_busy(frame.overlay);
    } else if (pointer_.visible) {
        draw_cursor(frame.overlay);
    }
}

void Dashboard::draw_status(gfx::DrawList & l) const {
    const ui::Fonts & f = fonts_;
    const float y = 72;
    float w = put(l, f.semibold, "PS5", kLeft, y, 28, kInk);
    put(l, f.semibold, "LM", kLeft + w, y, 28, kBlue);
    // Right to left: how long it has been up, power, temperature.
    std::vector<std::string> items;
    if (live_.soc_temp > -100) {
        items.push_back(format("%.0f\xC2\xB0" "C", live_.soc_temp));
    }
    if (live_.soc_power_w > 0) {
        items.push_back(format("%.0f W", live_.soc_power_w));
    }
    if (live_.uptime_s > 0) {
        const double m = live_.uptime_s / 60.0;
        items.push_back(m < 60 ? format("Up %.0f min", std::floor(m)) : format("Up %.1f h", m / 60.0));
    }
    float x = kRight;
    for (auto it = items.rbegin(); it != items.rend(); ++it) {
        x -= put(l, f.regular, *it, x, y, 22, kInk2, gfx::Align::right) + 40;
    }
    put(l, f.regular, "v" PS5LM_VERSION, x, y, 22, kInk3, gfx::Align::right);
}

void Dashboard::draw_dock(gfx::DrawList & l) const {
    const ui::Fonts & f = fonts_;
    l.line(kLeft, kDockY, kRight, kDockY, 1.5f, kHair);
    constexpr float pitch = 168;
    for (int i = 0; i < kPages; ++i) {
        const float cx = kLeft + 44 + pitch * (float) i;
        const float lit = tween::clamp01(1.0f - std::fabs(dock_x_.value - (float) i));
        const Color c = gfx::mix(kInk3, kInk, lit);
        icon(l, i, cx, 1004, c);
        put(l, f.regular, kPageNames[i], cx, 1056, 20, c, gfx::Align::center);
    }
    // The current tab's marker slides between them.
    const float mx = kLeft + 44 + pitch * dock_x_.value;
    l.rounded_rect({ mx - 18, 1068, 36, 4 }, 2, kBlue);
}

std::vector<Dashboard::ActionHint> Dashboard::current_hints() const {
    if (market_confirm_ || market_space_ || report_dialog_ || storage_dialog_ || prompt_.visible() || update_prompt_.visible()) {
        return {};  // the dialog has its own
    }
    std::vector<ActionHint> h;
    if (picker_ && page_ == kSettingsPage) {
        h = { { { ui::Button::circle, "Cancel" }, Action::back },
              { { ui::Button::cross, "Choose" }, Action::confirm } };
    } else if (page_ == kHomePage) {
        h = { { { ui::Button::l1, "Pages", ui::Button::r1 }, Action::page_next } };
        if (live_.state == ServerState::ready || live_.state == ServerState::generating) {
            h.push_back({ { ui::Button::square, "Demo" }, Action::west });
            h.push_back({ { ui::Button::triangle, "Message" }, Action::north });
        }
        h.push_back({ { ui::Button::cross, live_.model_label.empty() ? "Choose a model" : "Change model" },
                      Action::confirm });
    } else if (page_ == kConsolePage) {
        h = { { { ui::Button::l1, "Pages", ui::Button::r1 }, Action::page_next },
              { { ui::Button::l2, "Range", ui::Button::r2 }, console_hour_ ? Action::jump_prev : Action::jump_next } };
    } else if (page_ == kModelsPage) {
        if (!in_list_) {
            if (input_mode_ == InputMode::keyboard_mouse) {
                h.push_back({ { ui::Button::l1, "Pages", ui::Button::r1 }, Action::page_next });
            }
            h.push_back({ { ui::Button::dpad, "Choose" }, Action::count });
            h.push_back({ { ui::Button::cross, "Open" }, Action::confirm });
        } else if (section_ == kLocal) {
            const ModelRow * m =
                local_cursor_ < (int) live_.models.size() ? &live_.models[(size_t) local_cursor_] : nullptr;
            h = { { { ui::Button::circle, "Back" }, Action::back } };
            if (m && (m->current || m->fits)) {
                h.push_back({ { ui::Button::cross, m->current ? "Unload" : "Load" }, Action::confirm });
            }
        } else if (section_ == kSuggested) {
            h = { { { ui::Button::circle, "Back" }, Action::back },
                  { { ui::Button::cross, "Download" }, Action::confirm } };
        } else if (section_ == kSearch) {
            if (market_files_) {
                h = { { { ui::Button::circle, "Back" }, Action::back },
                      { { ui::Button::square, "Check fit" }, Action::west },
                      { { ui::Button::cross, "Download" }, Action::confirm } };
            } else {
                h = { { { ui::Button::l2, "Search", ui::Button::r2 }, Action::jump_next },
                      { { ui::Button::circle, "Back" }, Action::back },
                      { { ui::Button::cross, "Open" }, Action::confirm } };
            }
        } else {
            const Download * d =
                dl_cursor_ < (int) market_.downloads.size() ? &market_.downloads[(size_t) dl_cursor_] : nullptr;
            h = { { { ui::Button::circle, "Back" }, Action::back } };
            if (d) {
                const bool runs = d->state == DownloadState::running || d->state == DownloadState::retrying ||
                                  d->state == DownloadState::queued;
                h.push_back({ { ui::Button::square, d->state == DownloadState::done   ? "Clear"
                                                  : dl_confirm_ == dl_cursor_ ? "Yes, delete it"
                                                                              : "Cancel" },
                              Action::west });
                if (d->state != DownloadState::done) {
                    h.push_back({ { ui::Button::cross, runs                        ? "Pause"
                                                     : d->state == DownloadState::failed ? "Try again"
                                                                                       : "Resume" },
                                  Action::confirm });
                }
            }
        }
    } else if (page_ == kApiPage) {
        h = { { { ui::Button::l1, "Pages", ui::Button::r1 }, Action::page_next } };
    } else if (!in_rows_) {
        if (input_mode_ == InputMode::keyboard_mouse) {
            h.push_back({ { ui::Button::l1, "Pages", ui::Button::r1 }, Action::page_next });
        }
        h.push_back({ { ui::Button::dpad, "Choose" }, Action::count });
        h.push_back({ { ui::Button::cross, "Open" }, Action::confirm });
    } else if (setting_category_ == kDiagnostics) {
        h = { { { ui::Button::dpad, "Scroll" }, Action::count },
              { { ui::Button::square, log_llama_ ? "App log" : "Server log" }, Action::west },
              { { ui::Button::triangle, log_errors_ ? "All lines" : "Errors only" }, Action::north } };
    } else {
        const Setting id = kCategories[setting_category_].rows[setting_row_].id;
        if (id == Setting::clear_scratch) {
            h = { { { ui::Button::circle, "Back" }, Action::back },
                  { { ui::Button::cross, "Clear" }, Action::confirm } };
        } else if (id == Setting::check_update) {
            h = { { { ui::Button::circle, "Back" }, Action::back } };
            if (update_.state != UpdateState::checking && update_.state != UpdateState::installed) {
                h.push_back({ { ui::Button::cross, update_.state == UpdateState::available ? "Update" : "Check" }, Action::confirm });
            }
        } else if (id == Setting::debug_report) {
            h = { { { ui::Button::circle, "Back" }, Action::back },
                  { { ui::Button::cross, report_busy_ ? "Writing it" : "Create" }, Action::confirm } };
        } else if (id == Setting::storage) {
            h = { { { ui::Button::circle, "Back" }, Action::back } };
            if (!full_storage_) {
                h.push_back({ { ui::Button::cross, "Options" }, Action::confirm });
            }
        } else if (is_toggle(id)) {
            h = { { { ui::Button::circle, "Back" }, Action::back },
                  { { ui::Button::cross, "Switch" }, Action::confirm } };
        } else {
            h = { { { ui::Button::circle, "Back" }, Action::back },
                  { { ui::Button::cross, "Change" }, Action::confirm } };
        }
    }
    return h;
}

void Dashboard::draw_action_hints(gfx::DrawList & l, const ui::Hint * hints, int count, float right_x,
                                  const ui::HintLayout & layout) const {
    if (count <= 0) {
        return;
    }
    if (input_mode_ == InputMode::controller) {
        ui::GlyphStyle style = ui::GlyphStyle::dark();
        style.label          = kInk2;
        ui::draw_hints(l, fonts_, style, hints, count, right_x, true, layout);
        return;
    }

    const ui::FontRef & face     = layout.font ? *layout.font : fonts_.regular;
    const float         cap_size = layout.text_size * 0.85f;
    const float         kh       = layout.size * 0.88f;
    float               cursor   = right_x - measure_kbm_total(fonts_, hints, count, layout);
    for (int i = 0; i < count; ++i) {
        const ui::Hint & h      = hints[i];
        float            cap_w  = 0.0f;
        float            lbl_w  = 0.0f;
        float            item_w = 0.0f;
        measure_kbm_item(fonts_, h, layout, &cap_w, &lbl_w, &item_w);
        const bool hovered = pointer_.visible && !busy() && pointer_.y >= layout.cy - 28.0f &&
                             pointer_.y <= layout.cy + 28.0f && pointer_.x >= cursor - 10.0f &&
                             pointer_.x <= cursor + item_w + 10.0f;
        if (cap_w > 0.0f) {
            const Rect cap{ cursor, layout.cy - kh * 0.5f, cap_w, kh };
            l.bordered_rect(cap, 7.0f, kRaised, 1.5f, hovered ? kInk3 : kHair);
            put(l, fonts_.semibold, kbm_cap_label(h), cap.cx(), layout.cy + cap_size * 0.35f, cap_size, kInk,
                gfx::Align::center);
            cursor += cap_w + 10.0f;
        }
        put(l, face, h.label, cursor, layout.cy + layout.text_size * 0.35f, layout.text_size, hovered ? kInk : kInk2);
        cursor += lbl_w + layout.item_gap;
    }
}

int Dashboard::hit_action_hints(float px, float py, const ui::Hint * hints, int count, float right_x,
                                const ui::HintLayout & layout) const {
    if (input_mode_ == InputMode::controller) {
        return controller_hint_hit(px, py, fonts_, hints, count, right_x, layout);
    }
    return kbm_hint_hit(px, py, fonts_, hints, count, right_x, layout);
}

void Dashboard::draw_hints(gfx::DrawList & l) const {
    const auto items = current_hints();
    if (items.empty()) {
        return;
    }
    std::vector<ui::Hint> raw;
    raw.reserve(items.size());
    for (const ActionHint & it : items) {
        raw.push_back(it.hint);
    }
    ui::HintLayout layout;
    layout.size      = 32;
    layout.text_size = 20;
    layout.cy        = 1018;
    layout.item_gap  = 36;
    draw_action_hints(l, raw.data(), (int) raw.size(), kRight, layout);
}

// ---- drawing: Home -------------------------------------------------------------------

void Dashboard::draw_home(gfx::DrawList & l) const {
    const ui::Fonts & f = fonts_;
    const bool loaded = !live_.model_label.empty();
    const bool decision = !live_.decision.empty();

    // Left: the model.
    if (!loaded || live_.state == ServerState::no_model) {
        put(l, f.regular, "Nothing is loaded", kLeft, 260, 26, kInk2);
        put(l, f.regular, "Choose a model", kLeft, 340, 64, kInk);
        put(l, f.regular, "It runs on the PS5's GPU and answers every device on your network.", kLeft, 400, 24, kInk2);
        put(l, f.regular, format("%.0f models on this PS5", (double) live_.models.size()), kLeft, 444, 24, kInk3);
        if (!live_.address.empty()) {
            put(l, f.regular, "On your network", kLeft, 540, 22, kInk3);
            put(l, f.regular, "http://" + live_.address, kLeft, 586, 32, kInk2);
        }
    } else {
        std::string name, build;
        split_name(live_.model_label, &name, &build);
        put(l, f.regular, !live_.phase.empty() ? "Starting" : decision ? "Decision model" : "Language model", kLeft, 250, 26,
            kInk2);
        put(l, f.regular, f.regular.font->fit(name, 64, 860), kLeft, 326, 64, kInk);
        std::string detail = build;
        if (live_.ctx > 0) {
            detail += (detail.empty() ? "" : "    ") + format("%.0fk context", live_.ctx / 1024.0);
        }
        if (live_.model_gib > 0) {
            detail += (detail.empty() ? "" : "    ") + gb(live_.model_gib);
        }
        put(l, f.regular, detail, kLeft, 372, 24, kInk3);

        // The state, as a car shows its gear: one word, coloured only when it matters.
        const char * word = live_.state == ServerState::loading ? "Loading"
                          : live_.state == ServerState::generating ? (decision ? "Deciding" : "Generating")
                          : live_.state == ServerState::failed ? "Stopped" : "Ready";
        const Color dot = live_.state == ServerState::failed ? kRed
                        : live_.state == ServerState::generating ? kBlue
                        : live_.state == ServerState::loading ? kInk2.with_alpha(0.5f + 0.5f * std::sin(clock_ * 4.0f)) : kGreen;
        l.circle(kLeft + 7, 432, 7, dot);
        put(l, f.regular, word, kLeft + 26, 441, 26, kInk);
        // Where the network reaches it, on the same line.
        if (!live_.address.empty()) {
            put(l, f.regular, "http://" + live_.address, kLeft + 860, 441, 26, kInk2, gfx::Align::right);
        }

        // The large number: speed while serving, progress while loading.
        float big = 0;
        std::string unit;
        bool known = true;
        if (live_.state == ServerState::loading) {
            big = load_shown_ * 100.0f;
            unit = "% on the GPU";
        } else if (decision) {
            // Time per decision (one question answered) over the latest requests:
            // what a decision model is judged by, as Ollaya reports it.
            double seconds = 0;
            int decisions = 0;
            for (const auto & e : live_.activity) {
                if (e.status == 200 && e.questions > 0) {
                    seconds += e.seconds;
                    decisions += e.questions;
                }
            }
            big = decisions ? (float) (1000.0 * seconds / decisions) : 0;
            unit = "ms per decision";
            known = decisions > 0;
        } else {
            big = live_.gen_tps;
            unit = "tokens per second";
            known = live_.gen_tps > 0;
            if (!known) {
                // Idle: the last reply's speed, quieter.
                for (auto it = live_.gen_history.rbegin(); it != live_.gen_history.rend(); ++it) {
                    if (*it > 0) {
                        big = *it;
                        unit = "tokens per second, last reply";
                        known = true;
                        break;
                    }
                }
            }
        }
        const bool quiet = live_.state != ServerState::generating && live_.state != ServerState::loading;
        const std::string number = !known ? kDash : big >= 100 || live_.state == ServerState::loading ? format("%.0f", big) : format("%.1f", big);
        const float nw = put(l, f.display, number, kLeft - 8, 660, 232, quiet ? kInk2 : kInk);
        put(l, f.regular, unit, kLeft + nw + 12, 660, 26, kInk2);

        if (live_.state == ServerState::loading) {
            // The model's memory as cells filling column by column, the newest
            // lit and a slow wave over the rest; before the load starts, a light
            // sweeping the empty ones. It never looks stopped.
            constexpr int cols = 60, rows = 4;
            const float cw = (860.0f - 3.0f * (cols - 1)) / cols, ch = 18;
            const int filled = (int) (load_shown_ * cols * rows);
            const float sweep = (0.5f + 0.5f * std::sin(clock_ * 1.7f)) * (cols - 1);
            for (int c = 0; c < cols; ++c) {
                for (int r = 0; r < rows; ++r) {
                    const int i = c * rows + r;
                    const Color cell = i < filled ? kInk.with_alpha(0.45f + 0.4f * (0.5f + 0.5f * std::sin(clock_ * 3.0f - (float) c * 0.22f)))
                                     : i == filled ? kBlue.with_alpha(0.6f + 0.4f * std::sin(clock_ * 8.0f))
                                     : filled == 0 ? gfx::mix(kHair, kInk3, std::max(0.0f, 1.0f - std::fabs((float) c - sweep) / 4.0f))
                                                   : kHair;
                    l.rounded_rect({ kLeft + (cw + 3) * (float) c, 700 + (ch + 3) * (float) r, cw, ch }, 3, cell);
                }
            }
            const double total = live_.model_gib + live_.kv_gib;
            put(l, f.regular,
                !live_.phase.empty() ? live_.phase
                : live_.load_progress < 0.985f ? std::string("Copying the weights into GPU memory") : std::string("Preparing the context"),
                kLeft, 822, 22, kInk2);
            if (total > 0) {
                put(l, f.regular, format("%.1f", load_shown_ * total) + " of " + gb(total), kLeft + 860, 822, 22, kInk3,
                    gfx::Align::right);
            }
        } else if (!decision) {
            trace(l, live_.gen_history, { kLeft, 702, 860, 100 }, kInk.with_alpha(0.75f));
        }

        // Two quiet meters: what the model holds, and how much of its context is used.
        const double used = live_.pool_gib - live_.free_gib;
        const float my = 868;
        put(l, f.regular, "Memory", kLeft, my, 22, kInk2);
        put(l, f.regular, format("%.1f", used) + " of " + gb(live_.pool_gib), kLeft + 400, my, 22, kInk,
             gfx::Align::right);
        meter(l, kLeft, my + 16, 400, live_.pool_gib > 0 ? (float) (used / live_.pool_gib) : 0, kInk.with_alpha(0.8f));
        put(l, f.regular, "Context", kLeft + 460, my, 22, kInk2);
        put(l, f.regular, thousands(live_.ctx_used) + " of " + format("%.0fk", live_.ctx / 1024.0), kLeft + 860, my, 22, kInk,
             gfx::Align::right);
        meter(l, kLeft + 460, my + 16, 400, live_.ctx > 0 ? (float) live_.ctx_used / (float) live_.ctx : 0, kInk.with_alpha(0.8f));
    }

    // Right: what the network asks of it, as it happens. A single panel, as a
    // car gives the map, with what it has done since it started at the top,
    // like a trip meter.
    const Rect p{ 1056, 196, kRight - 1056, 728 };
    l.rounded_rect(p, 24, kSurface);
    const float x = p.x + 56, w = p.w - 112;
    put(l, f.regular, "Requests", x, p.y + 62, 22, kInk2);
    std::string trip = thousands(live_.served) + " answered    " + thousands(live_.prompt_tokens) + " tokens in";
    if (!decision) {
        trip += "    " + thousands(live_.tokens) + " out";
    }
    put(l, f.regular, trip, x + w, p.y + 62, 20, kInk3, gfx::Align::right);
    l.line(x, p.y + 90, x + w, p.y + 90, 1.5f, kHair);

    // The conversation: what each device asked, on the right as a message
    // sent, and the model's answer under it on the left, newest at the bottom
    // as in any chat.
    struct Turn {
        const Exchange *         e;
        std::vector<std::string> asked, answered;
        float                    h;
    };
    const float bubble = w * 0.78f;  // the widest a request's bubble gets
    const auto clip = [&](std::vector<std::string> & lines, size_t keep, bool tail, float width) {
        if (lines.size() <= keep) {
            return;
        }
        if (tail) {
            lines.erase(lines.begin(), lines.end() - (long) keep);  // streaming: the newest lines
        } else {
            lines.resize(keep);
            lines.back() = f.regular.font->fit(lines.back() + " \xE2\x80\xA6", 22, width);
        }
    };
    const float top = p.y + 112, bottom = p.y + p.h - 30;
    std::vector<Turn> turns;
    float total = 0;
    for (auto it = live_.activity.rbegin(); it != live_.activity.rend(); ++it) {
        const bool newest = it == live_.activity.rbegin();
        Turn t{ &*it, wrap(f.regular, it->asked.empty() ? std::string(kDash) : it->asked, 22, bubble - 40),
                wrap(f.regular, it->answered, 22, w), 0 };
        clip(t.asked, newest ? 3 : 2, false, bubble - 40);
        clip(t.answered, newest ? 6 : 3, it->status == 0, w);
        t.h = 26 + (float) t.asked.size() * 30 + 20 + 14 + (float) std::max<size_t>(1, t.answered.size()) * 31 + 34 + 26;
        total += t.h;
        turns.push_back(std::move(t));
        if (total > bottom - top) {
            break;  // the oldest shown runs off the top, as a chat scrolls
        }
    }
    if (turns.empty()) {
        put(l, f.regular, "Requests from other devices appear here, as a chat.", x, top + 40, 22, kInk3);
        if (live_.state == ServerState::ready || live_.state == ServerState::generating) {
            put(l, f.regular,
                input_mode_ == InputMode::keyboard_mouse
                    ? "Press X for a demo, or click here / press T to send a message."
                    : "Square sends a demo, Triangle a message of your own.",
                x, top + 76, 22, kInk3);
        }
    }
    float y = bottom - total;
    for (auto t = turns.rbegin(); t != turns.rend(); ++t) {
        const Exchange & e = *t->e;
        const bool running = e.status == 0;
        const bool fault = e.status >= 400;
        const std::string who = e.client.rfind("127.0.0.1", 0) == 0 ? std::string("This PS5") : e.client;
        if (y >= top) {
            put(l, f.regular, who + "    " + e.path, x + w, y + 18, 17, kInk3, gfx::Align::right);
        }
        y += 26;
        float bw = 0;
        for (const auto & s : t->asked) {
            bw = std::max(bw, f.regular.measure(s, 22));
        }
        bw += 40;
        const float bh = (float) t->asked.size() * 30 + 20;
        if (y >= top) {
            l.rounded_rect({ x + w - bw, y, bw, bh }, 20, kBlue);
            for (size_t i = 0; i < t->asked.size(); ++i) {
                put(l, f.regular, t->asked[i], x + w - bw + 20, y + 32 + 30.0f * (float) i, 22, kInk);
            }
        }
        y += bh + 14;
        if (t->answered.empty() && running) {
            // Nothing yet: three dots, as a chat shows the other side typing.
            for (int i = 0; i < 3; ++i) {
                l.circle(x + 8 + 20.0f * (float) i, y + 14, 5, kInk2.with_alpha(0.35f + 0.65f * (0.5f + 0.5f * std::sin(clock_ * 6.0f - (float) i))));
            }
        }
        for (size_t i = 0; i < t->answered.size(); ++i) {
            if (y + 31.0f * (float) i >= top) {
                put(l, f.regular, t->answered[i], x, y + 22 + 31.0f * (float) i, 22, fault ? kRed : kInk);
            }
        }
        if (t->answered.empty() && !running && y >= top) {
            put(l, f.regular, kDash, x, y + 22, 22, kInk3);
        }
        y += (float) std::max<size_t>(1, t->answered.size()) * 31 + 6;
        std::string meta = running ? "Answering" : fault ? format("Error %.0f", (double) e.status)
                                                         : format(e.seconds < 10 ? "%.1f s" : "%.0f s", e.seconds);
        if (!running && !fault && e.questions > 0) {
            meta += format(", %.0f ms per decision", 1000.0 * e.seconds / e.questions);
        }
        if (y >= top) {
            put(l, f.regular, meta, x, y + 22, 17, fault ? kRed : kInk3);
        }
        y += 28 + 26;
    }
}

// ---- drawing: Models ------------------------------------------------------------------

void Dashboard::draw_models(gfx::DrawList & l) const {
    const ui::Fonts & f = fonts_;
    put(l, f.semibold, "Models", kLeft, kTitleY, 44, kInk);

    // The highlight: on a section, or on a row of the list.
    const float hx = in_list_ ? kListX : kLeft - 20;
    const float hw = in_list_ ? kRight - kListX : kRailW;
    const float hh = in_list_ ? kRowH : kRailH;
    l.rounded_rect({ hx, rows_y_.value, hw, hh }, 14, kRaised);

    for (int i = 0; i < kSections; ++i) {
        const float y = kListY + kRailPitch * (float) i;
        const bool on = i == section_;
        if (on) {
            l.rounded_rect({ kLeft - 20, y + 16, 4, kRailH - 32 }, 2, kBlue);
        }
        put(l, f.regular, kSectionNames[i], kLeft, y + 42, 26, on ? kInk : kInk2);
        std::string count;
        if (i == kLocal) {
            count = std::to_string(live_.models.size());
        } else if (i == kDownloads && !market_.downloads.empty()) {
            int active = 0;
            for (const auto & d : market_.downloads) {
                active += d.state != DownloadState::done;
            }
            count = active ? std::to_string(active) : "";
        }
        put(l, f.regular, count, kLeft + kRailW - 44, y + 42, 22, kInk3, gfx::Align::right);
    }

    const Rect area{ kListX, kListY, kRight - kListX, kDockY - 40 - kListY };
    switch (section_) {
        case kLocal: draw_local(l, area); break;
        case kSuggested: draw_suggested(l, area); break;
        case kSearch: draw_market(l, area); break;
        default: draw_downloads(l, area); break;
    }
}

void Dashboard::draw_local(gfx::DrawList & l, const Rect & a) const {
    const ui::Fonts & f = fonts_;
    const int rows = (int) live_.models.size();
    if (rows == 0) {
        put(l, f.regular, "No models yet", a.x + 28, a.y + 46, 30, kInk);
        put(l, f.regular, "Get one from Suggested, or copy a .gguf to /data/PS5LM/models.", a.x + 28, a.y + 90, 22, kInk2);
        return;
    }
    const int first = first_visible(local_cursor_, rows);
    for (int i = first; i < std::min(rows, first + kVisibleRows); ++i) {
        const ModelRow & m = live_.models[(size_t) i];
        const float y = a.y + kRowPitch * (float) (i - first);
        std::string name, build;
        split_name(m.label, &name, &build);
        const float nw = put(l, f.regular, f.regular.font->fit(name, 26, 640), a.x + 28, y + 36, 26, m.fits ? kInk : kInk3);
        put(l, f.regular, build, a.x + 28 + nw + 14, y + 36, 21, kInk3);
        std::string meta = (m.decision.empty() ? "Language" : "Decision") + std::string("    ") + gb(m.size_gib);
        if (m.drive != "Internal storage" && !m.drive.empty()) {
            meta += "    " + m.drive;
        }
        std::string plan = gb_text(m.plan);
        if (plan.rfind("decision model (", 0) == 0 && plan.find("), ") != std::string::npos) {
            plan = plan.substr(plan.find("), ") + 3);  // the kind is said already
        }
        meta += "    " + plan;
        put(l, f.regular, f.regular.font->fit(meta, 20, a.w - 260), a.x + 28, y + 66, 20, kInk3);
        const char * state = m.current ? "Running" : m.fits ? "" : "Too big";
        put(l, f.semibold, state, a.x + a.w - 28, y + 50, 22, m.current ? kBlue : kInk3, gfx::Align::right);
    }
}

void Dashboard::draw_suggested(gfx::DrawList & l, const Rect & a) const {
    const ui::Fonts & f = fonts_;
    const int first = first_visible(suggested_cursor_, kSuggestionCount);
    for (int i = first; i < std::min(kSuggestionCount, first + kVisibleRows); ++i) {
        const Suggestion & s = kSuggestions[i];
        const float y = a.y + kRowPitch * (float) (i - first);
        const float nw = put(l, f.regular, s.name, a.x + 28, y + 36, 26, kInk);
        const double bytes = (double) s.model.bytes + (double) (s.mmproj.file ? s.mmproj.bytes : 0);
        put(l, f.regular, format("%.1f GB", bytes / 1073741824.0), a.x + 28 + nw + 14, y + 36, 21, kInk3);
        std::string about = s.decision ? "Decision" : s.mmproj.file ? "Language, images" : "Language";
        if (s.tps > 0) {
            about += format("    %.0f tokens a second here", s.tps);
        }
        about += std::string("    ") + s.about;
        put(l, f.regular, f.regular.font->fit(about, 20, a.w - 260), a.x + 28, y + 66, 20, kInk3);
        // On the console already, on its way, or ready to get.
        std::string state;
        Color c = kInk3;
        for (const auto & m : live_.models) {
            if (m.label + ".gguf" == local_name(s.model)) {
                state = m.current ? "Running" : "On this PS5";
                c = m.current ? kBlue : kInk3;
            }
        }
        for (const auto & d : market_.downloads) {
            if (state.empty() && d.repo == s.repo && d.file == s.model.file && d.state != DownloadState::done) {
                state = d.bytes ? format("%.0f%%", 100.0 * (double) d.done / (double) d.bytes) : "Waiting";
                c = kInk2;
            }
        }
        if (state.empty() && in_list_ && i == suggested_cursor_) {
            state = "Get";
            c = kBlue;
        }
        put(l, f.semibold, state, a.x + a.w - 28, y + 50, 22, c, gfx::Align::right);
    }
}

void Dashboard::draw_market(gfx::DrawList & l, const Rect & a) const {
    const ui::Fonts & f = fonts_;
    // The searches, as tabs.
    float x = a.x + 28;
    for (int i = 0; i < kMarketChipCount; ++i) {
        const bool on = i == market_chip_;
        const float w = put(l, f.regular, kMarketChips[i], x, a.y + 34, 22, on ? kInk : kInk3);
        if (on) {
            l.rounded_rect({ x, a.y + 48, w, 3 }, 1.5f, kBlue);
        }
        x += w + 36;
    }
    put(l, f.regular, market_.busy ? "Searching" : market_.status, a.x + a.w - 28, a.y + 34, 20, kInk3, gfx::Align::right);
    const float top = a.y + 72;
    const int repos = (int) market_.repos.size();
    const MarketRepo * open = market_.open >= 0 && market_.open < repos ? &market_.repos[(size_t) market_.open] : nullptr;
    if (!market_files_) {
        const int first = first_visible(market_repo_, repos);
        for (int i = first; i < std::min(repos, first + kVisibleRows); ++i) {
            const MarketRepo & r = market_.repos[(size_t) i];
            const float y = top + kRowPitch * (float) (i - first);
            const size_t slash = r.id.find('/');
            put(l, f.regular, f.regular.font->fit(slash == std::string::npos ? r.id : r.id.substr(slash + 1), 26, a.w - 300), a.x + 28,
                 y + 36, 26, kInk);
            put(l, f.regular, (slash == std::string::npos ? std::string() : r.id.substr(0, slash)) + "    " +
                                   thousands(r.downloads) + " downloads", a.x + 28, y + 66, 20, kInk3);
        }
        if (repos == 0 && !market_.busy) {
            put(l, f.regular, "Nothing found", a.x + 28, top + 46, 26, kInk2);
        }
        return;
    }
    if (!open) {
        return;
    }
    put(l, f.regular, open->id, a.x + a.w - 28, top - 4, 20, kInk2, gfx::Align::right);
    const int files = (int) open->files.size();
    const int first = first_visible(market_file_, files);
    for (int i = first; i < std::min(files, first + kVisibleRows); ++i) {
        const MarketFile & m = open->files[(size_t) i];
        const float y = top + kRowPitch * (float) (i - first);
        put(l, f.regular, f.regular.font->fit(m.name, 26, a.w - 300), a.x + 28, y + 36, 26, m.fits == 0 ? kInk3 : kInk);
        const std::string plan = m.checking  ? "Reading its header"
                                 : m.fits == -1 ? (input_mode_ == InputMode::keyboard_mouse
                                                       ? "Press X or middle-click to check whether it fits"
                                                       : "Square checks whether it fits")
                                                : m.plan;
        put(l, f.regular, f.regular.font->fit(format("%.1f GB", (m.total_bytes ? m.total_bytes : m.bytes) / 1073741824.0) + "    " + gb_text(plan), 20, a.w - 300), a.x + 28, y + 66,
             20, kInk3);
        const bool incomplete = m.split_parts_total > 0 && m.split_parts_found < m.split_parts_total;
        put(l, f.semibold, m.fits == 1 ? "Fits" : m.fits == 0 ? (incomplete ? "Incomplete" : "Too big") : "", a.x + a.w - 28, y + 50, 22,
             m.fits == 1 ? kInk2 : kInk3, gfx::Align::right);
    }
}

void Dashboard::draw_downloads(gfx::DrawList & l, const Rect & a) const {
    const ui::Fonts & f = fonts_;
    const int rows = (int) market_.downloads.size();
    if (rows == 0) {
        put(l, f.regular, "No downloads", a.x + 28, a.y + 46, 30, kInk);
        put(l, f.regular, "Models you get from Suggested or Search wait here until they are saved.", a.x + 28, a.y + 90, 22, kInk2);
        return;
    }
    const int first = first_visible(dl_cursor_, rows);
    for (int i = first; i < std::min(rows, first + kVisibleRows); ++i) {
        const Download & d = market_.downloads[(size_t) i];
        const float y = a.y + kRowPitch * (float) (i - first);
        put(l, f.regular, f.regular.font->fit(d.file, 26, a.w - 320), a.x + 28, y + 34, 26,
             d.state == DownloadState::done ? kInk2 : kInk);
        const bool fault = d.state == DownloadState::failed;
        put(l, f.regular, f.regular.font->fit(download_line(d), 20, a.w - 320), a.x + 28, y + 64, 20, fault ? kRed : kInk3);
        const char * state = d.state == DownloadState::running ? "" : d.state == DownloadState::paused ? "Paused"
                           : d.state == DownloadState::failed ? "Failed" : d.state == DownloadState::done ? "Saved"
                           : d.state == DownloadState::retrying ? "Retrying" : "Waiting";
        if (d.state == DownloadState::running && d.bytes) {
            const float share = (float) ((double) d.done / (double) d.bytes);
            meter(l, a.x + a.w - 248, y + 42, 220, share, kBlue);
        } else {
            put(l, f.semibold, state, a.x + a.w - 28, y + 50, 22, fault ? kRed : kInk3, gfx::Align::right);
        }
    }
}

// ---- drawing: API -----------------------------------------------------------------

void Dashboard::draw_api(gfx::DrawList & l) const {
    const ui::Fonts & f = fonts_;
    const bool decision = !live_.decision.empty();
    const bool loaded = !live_.model_label.empty();
    put(l, f.semibold, "API", kLeft, kTitleY, 44, kInk);
    const std::string base = live_.address.empty() ? std::string("http://<PS5 address>:8081") : "http://" + live_.address;
    put(l, f.regular, "Base address", kLeft, 262, 24, kInk2);
    put(l, f.regular, base + "/v1", kLeft, 316, 44, kInk);
    const std::string & key = settings_.api_key;
    put(l, f.regular, key.empty() ? "Any device on this network can call it, with any model name: the loaded one answers."
                                  : "Any model name works, the loaded one answers. Every request needs this API key:",
         kLeft, 360, 22, kInk3);
    put(l, f.mono, key, kLeft, 402, 26, kInk);

    struct Ep { const char * method; const char * path; const char * about; bool decision; };
    const Ep all[] = {
        { "POST", "/v1/chat/completions", "OpenAI chat, streaming and tools", false },
        { "POST", "/v1/responses", "OpenAI Responses, for Codex and the Agents SDK", false },
        { "POST", "/v1/messages", "Anthropic Messages, for Claude Code and its SDKs", false },
        { "POST", "/v1/completions", "Plain text completion", false },
        { "POST", "/v1/systemone", "TypeSafe decisions: choice, score and yes-or-no questions", true },
        { "GET", "/v1/models", "The loaded model", false },
        { "GET", "/health", "Ready or loading", false },
    };
    float y = 452;
    for (const auto & e : all) {
        const bool here = loaded && (e.decision == decision || std::string(e.method) == "GET");
        put(l, f.mono, e.method, kLeft, y, 24, kInk3);
        put(l, f.mono, e.path, kLeft + 96, y, 24, here ? kInk : kInk3);
        put(l, f.regular, e.about, kLeft + 96, y + 34, 20, here ? kInk2 : kInk3);
        y += 72;
    }

    // An example for what is loaded, in a quiet panel.
    const Rect p{ 1000, 236, kRight - 1000, 688 };
    l.rounded_rect(p, 24, kSurface);
    put(l, f.regular, "Try it", p.x + 48, p.y + 68, 24, kInk2);
    std::vector<std::string> code;
    if (decision) {
        code = { "curl " + base + "/v1/systemone \\", "  -H 'Content-Type: application/json' \\", "  -d '{", "    \"state\": \"Refund me now or I cancel.\",",
                 "    \"questions\": {", "      \"angry\": {", "        \"type\": \"noul\",", "        \"instructions\": \"Is the customer angry?\"",
                 "      }", "    }", "  }'" };
    } else {
        code = { "curl " + base + "/v1/chat/completions \\", "  -H 'Content-Type: application/json' \\", "  -d '{", "    \"messages\": [",
                 "      {\"role\": \"user\",", "       \"content\": \"Hello from my PS5\"}", "    ]", "  }'" };
    }
    if (!key.empty()) {
        code.insert(code.begin() + 1, "  -H 'Authorization: Bearer " + key + "' \\");
    }
    float cy = p.y + 130;
    for (const auto & line : code) {
        put(l, f.mono, f.mono.font->fit(line, 21, p.w - 96), p.x + 48, cy, 21, kInk);
        cy += 34;
    }
    l.line(p.x + 48, p.y + p.h - 150, p.x + p.w - 48, p.y + p.h - 150, 1.5f, kHair);
    put(l, f.regular, decision ? "Ollaya and TypeSafe clients:" : "OpenAI SDKs:", p.x + 48, p.y + p.h - 100, 22, kInk2);
    put(l, f.mono, decision ? "base_url=" + base : "base_url=" + base + "/v1", p.x + 48 + (decision ? 300 : 170), p.y + p.h - 100, 21, kInk);
    put(l, f.regular, decision ? "" : "Claude Code:", p.x + 48, p.y + p.h - 56, 22, kInk2);
    put(l, f.mono, decision ? "" : "ANTHROPIC_BASE_URL=" + base, p.x + 218, p.y + p.h - 56, 21, kInk);
}

// ---- drawing: Console -----------------------------------------------------------------

// Four charts on the left, the instruments' readings now on the right, as a
// car shows its energy page: the line first, the numbers beside it.
void Dashboard::draw_console(gfx::DrawList & l) const {
    const ui::Fonts & f = fonts_;
    put(l, f.semibold, "Console", kLeft, kTitleY, 44, kInk);
    const char * ranges[] = { "Last 2 minutes", "Last hour" };
    float rx = 1224;
    for (int i = 1; i >= 0; --i) {
        const bool on = (i == 1) == console_hour_;
        rx -= f.regular.measure(ranges[i], 22);
        const float tw = put(l, f.regular, ranges[i], rx, kTitleY - 8, 22, on ? kInk : kInk3);
        if (on) {
            l.rounded_rect({ rx, kTitleY + 6, tw, 3 }, 1.5f, kBlue);
        }
        rx -= 40;
    }

    struct Chart {
        const char *               name;
        const std::vector<float> & v;
        const char *               unit;
        bool                       share;   // 0..1, shown as a percentage
        bool                       sensor;  // read through ps5-exporter
    };
    const bool hour = console_hour_;
    const Chart charts[] = {
        { "Temperature", hour ? live_.temp_hour : live_.temp_history, "\xC2\xB0" "C", false, true },
        { "Power", hour ? live_.power_hour : live_.power_history, " W", false, true },
        { "GPU", hour ? live_.gpu_hour : live_.gpu_history, "%", true, false },
        { "CPU", hour ? live_.cpu_hour : live_.cpu_history, "%", true, false },
    };
    const float cw = (1224 - kLeft - 32) / 2, ch = (926 - kListY - 32) / 2;
    for (int i = 0; i < 4; ++i) {
        const Chart & c = charts[i];
        const Rect r{ kLeft + (cw + 32) * (float) (i % 2), kListY + (ch + 32) * (float) (i / 2), cw, ch };
        l.rounded_rect(r, 20, kSurface);
        put(l, f.regular, c.name, r.x + 32, r.y + 50, 22, kInk2);
        if (c.v.empty()) {
            put(l, f.regular, hour ? "The first point comes after 30 seconds" : c.sensor ? "Not read" : kDash, r.x + 32,
                r.y + r.h * 0.5f + 8, 22, kInk3);
            if (c.sensor && !hour) {
                put(l, f.regular, "With elfldr running, the app loads ps5-exporter to read it", r.x + 32, r.y + r.h * 0.5f + 44,
                    19, kInk3);
            }
            continue;
        }
        float lo = c.v[0], hi = c.v[0], sum = 0;
        for (float x : c.v) {
            lo = std::min(lo, x);
            hi = std::max(hi, x);
            sum += x;
        }
        const auto show = [&](float x) { return c.share ? format("%.0f%%", 100.0 * x) : format("%.0f", x) + c.unit; };
        put(l, f.regular, show(c.v.back()), r.x + r.w - 32, r.y + 54, 34, kInk, gfx::Align::right);
        // The scale: a share runs 0 to 100%; the rest a little past what was seen, in fives.
        const float pad = std::max(4.0f, (hi - lo) * 0.25f);
        const float bot = c.share ? 0.0f : std::max(0.0f, std::floor((lo - pad) / 5) * 5);
        const float top = c.share ? 1.0f : std::ceil((hi + pad) / 5) * 5;
        const Rect g{ r.x + 100, r.y + 96, r.w - 132, r.h - 96 - 70 };
        for (int k = 0; k < 3; ++k) {
            const float gy = g.y + g.h * (float) k * 0.5f;
            l.line(g.x, gy, g.x + g.w, gy, 1.0f, kHair);
            put(l, f.regular, show(top - (top - bot) * 0.5f * (float) k), g.x - 14, gy + 6, 16, kInk3, gfx::Align::right);
        }
        plot(l, c.v, g, kInk.with_alpha(0.85f), bot, top);
        put(l, f.regular, "Low " + show(lo) + "    Average " + show(sum / (float) c.v.size()) + "    High " + show(hi),
            r.x + 32, r.y + r.h - 26, 19, kInk3);
    }

    // The readings now, as a table.
    const Rect p{ 1264, kListY, kRight - 1264, 926 - kListY };
    l.rounded_rect(p, 24, kSurface);
    put(l, f.regular, "Now", p.x + 40, p.y + 52, 22, kInk2);
    const auto deg = [&](float t) { return t > -100 ? format("%.0f\xC2\xB0" "C", t) : std::string(kDash); };
    float soc_lo = 1000, soc_hi = -1000;
    for (const auto & [name, t] : live_.temps) {
        if (name.rfind("soc", 0) == 0) {
            soc_lo = std::min(soc_lo, t);
            soc_hi = std::max(soc_hi, t);
        }
    }
    std::vector<std::pair<std::string, std::string>> rows = {
        { "SoC", deg(live_.soc_temp) },
        { "CPU", deg(live_.cpu_temp) },
        { "SoC sensors", soc_hi > -100 ? format("%.0f", soc_lo) + " to " + deg(soc_hi) : std::string(kDash) },
        { "Fan", live_.fan >= 0 ? format("%.0f%%", 100.0 * live_.fan) : std::string(kDash) },
        { "", "" },
        { "Power", live_.soc_power_w > 0 ? format("%.0f W", live_.soc_power_w) : std::string(kDash) },
        { "Energy since start", format("%.1f Wh", live_.energy_wh) },
        { "CPU clock", live_.cpu_ghz > 0 ? format("%.1f GHz", live_.cpu_ghz) : std::string(kDash) },
        { "", "" },
        { "GPU busy", format("%.0f%%", 100.0 * live_.gpu_busy) },
        { "CPU use", format("%.0f%%", 100.0 * live_.cpu_use) },
        { "Memory", format("%.1f", live_.pool_gib - live_.free_gib) + " of " + gb(live_.pool_gib) },
        { "", "" },
    };
    for (const auto & d : live_.drives) {
        rows.push_back({ d.name, d.total > 0 ? format("%.0f", d.free) + " of " + format("%.0f GB free", d.total) : std::string(kDash) });
    }
    float y = p.y + 104;
    for (const auto & [name, value] : rows) {
        if (name.empty()) {
            l.line(p.x + 40, y - 14, p.x + p.w - 40, y - 14, 1.0f, kHair);
            y += 14;
            continue;
        }
        put(l, f.regular, name, p.x + 40, y, 20, kInk2);
        put(l, f.regular, value, p.x + p.w - 40, y, 20, kInk, gfx::Align::right);
        y += 38;
    }
}

// ---- drawing: Settings ----------------------------------------------------------------

void Dashboard::draw_settings(gfx::DrawList & l) const {
    const ui::Fonts & f = fonts_;
    put(l, f.semibold, "Settings", kLeft, kTitleY, 44, kInk);
    const bool rows = in_rows_ && setting_category_ != kDiagnostics;
    l.rounded_rect({ rows ? kListX : kLeft - 20, rows_y_.value, rows ? kRight - kListX : kRailW, rows ? kRowH : kRailH }, 14,
                   in_rows_ && setting_category_ == kDiagnostics ? kSurface : kRaised);
    for (int i = 0; i < kCategoryCount; ++i) {
        const float y = kListY + kRailPitch * (float) i;
        const bool on = i == setting_category_;
        if (on) {
            l.rounded_rect({ kLeft - 20, y + 16, 4, kRailH - 32 }, 2, kBlue);
        }
        put(l, f.regular, kCategories[i].name, kLeft, y + 42, 26, on ? kInk : kInk2);
    }
    if (setting_category_ == kDiagnostics) {
        draw_logs(l, { kListX, kListY, kRight - kListX, kDockY - 40 - kListY });
        return;
    }
    const SettingCategory & c = kCategories[setting_category_];
    for (int i = 0; i < c.count; ++i) {
        const SettingRow & r = c.rows[i];
        const float y = kListY + kRowPitch * (float) i;
        if (r.id == Setting::check_update) {
            const bool found = update_.state == UpdateState::available;
            put(l, f.regular, found ? "Update to PS5LM " + update_.version : std::string(r.label), kListX + 28, y + 36, 26, kInk);
            put(l, f.regular, update_.note.empty() ? std::string(r.help) : update_.note, kListX + 28, y + 66, 20,
                update_.state == UpdateState::failed ? kRed : found ? kGreen : kInk2);
            continue;
        }
        put(l, f.regular, r.label, kListX + 28, y + 36, 26, kInk);
        // The debug report's row says where the last one went, in place of its help.
        const bool status = r.id == Setting::debug_report && !report_status_.empty();
        put(l, f.regular, f.regular.font->fit(status ? report_status_ : std::string(r.help), 20, kRight - kListX - 140),
             kListX + 28, y + 66, 20, status && report_status_.rfind("Failed", 0) == 0 ? kRed : status ? kInk2 : kInk3);
        const float cy = y + kRowH * 0.5f;
        if (is_toggle(r.id)) {
            toggle_switch(l, kRight - 28, cy, toggle_value(settings_, r.id));
        } else if (r.id == Setting::storage) {
            put(l, f.regular, full_storage_ ? "Full storage, /data/PS5LM" : app_storage_text(live_.drives, app_storage_gib_),
                 kRight - 28, y + 50, 24, in_rows_ && i == setting_row_ ? kInk : kInk2, gfx::Align::right);
        } else if (!is_action(r.id)) {
            const bool focus = in_rows_ && i == setting_row_;
            const Color c = focus ? kInk : kInk2;
            put(l, f.regular, setting_text(settings_, r.id, live_.models, live_.drives), kRight - 68, y + 50, 24, c,
                 gfx::Align::right);
            // A chevron down: X opens a list of the choices.
            l.line(kRight - 44, cy - 4, kRight - 36, cy + 4, 2.4f, c);
            l.line(kRight - 36, cy + 4, kRight - 28, cy - 4, 2.4f, c);
        } else if (live_.scratch_gib > 0) {
            put(l, f.regular, format("%.1f GB in it", live_.scratch_gib), kRight - 28, y + 50, 22, kInk2,
                 gfx::Align::right);
        }
    }
}

// A row's choices in a list that drops from it, the one set now ticked.
void Dashboard::draw_picker(gfx::DrawList & l) const {
    const ui::Fonts & f = fonts_;
    const auto all = choices_of(settings_, kCategories[setting_category_].rows[setting_row_].id, live_.models, live_.drives);
    const int   n = (int) all.size(), shown = std::min(n, 7);
    const float pitch = 64, w = 700, h = (float) shown * pitch + 24;
    const float below = kListY + kRowPitch * (float) setting_row_ + kRowH + 8;
    const Rect  r{ kRight - w, std::min(below, kDockY - 24 - h), w, h };
    l.shadow({ r.x, r.y + 12, r.w, r.h }, 20, 40, kBlack.with_alpha(0.55f));
    l.rounded_rect({ r.x - 1.5f, r.y - 1.5f, r.w + 3, r.h + 3 }, 21.5f, kHair);
    l.rounded_rect(r, 20, kSurface);
    const int first = std::clamp(picker_cursor_ - shown / 2, 0, std::max(0, n - shown));
    for (int i = first; i < first + shown; ++i) {
        const Choice & c = all[(size_t) i];
        const float y = r.y + 12 + pitch * (float) (i - first);
        if (i == picker_cursor_) {
            l.rounded_rect({ r.x + 10, y, r.w - 20, pitch }, 14, kRaised);
        }
        put(l, f.regular, f.regular.font->fit(c.label, 24, r.w - 330), r.x + 32, y + 41, 24, kInk);
        put(l, f.regular, f.regular.font->fit(c.note, 19, 260), r.x + r.w - 76, y + 40, 19, kInk3, gfx::Align::right);
        if (c.current) {
            const float cx = r.x + r.w - 46, cy = y + pitch * 0.5f;
            l.line(cx - 9, cy, cx - 3, cy + 7, 2.6f, kBlue);
            l.line(cx - 3, cy + 7, cx + 9, cy - 7, 2.6f, kBlue);
        }
    }
    if (n > shown) {
        // How far down the list is, as a thin bar.
        const float track = h - 32, thumb = track * (float) shown / (float) n;
        l.rounded_rect({ r.x + r.w - 8, r.y + 16, 3, track }, 1.5f, kHair);
        l.rounded_rect({ r.x + r.w - 8, r.y + 16 + (track - thumb) * (float) first / (float) (n - shown), 3, thumb }, 1.5f, kInk3);
    }
}

void Dashboard::draw_logs(gfx::DrawList & l, const Rect & a) const {
    const ui::Fonts & f = fonts_;
    float x = a.x + 28;
    const char * tabs[] = { "App", "Server" };
    for (int i = 0; i < 2; ++i) {
        const bool on = (i == 1) == log_llama_;
        const float w = put(l, f.regular, tabs[i], x, a.y + 40, 24, on ? kInk : kInk3);
        if (on) {
            l.rounded_rect({ x, a.y + 54, w, 3 }, 1.5f, kBlue);
        }
        x += w + 36;
    }
    put(l, f.regular, log_errors_ ? "Errors and warnings only" : "Every line", a.x + a.w - 28, a.y + 40, 20, kInk3,
         gfx::Align::right);
    const auto & v = log_view();
    const int last = (int) v.size() - log_scroll_;
    const int first = std::max(0, last - kLogLines);
    float y = a.y + 96;
    for (int i = first; i < last; ++i) {
        const int level = log_level(v[(size_t) i]);
        put(l, f.mono, f.mono.font->fit(v[(size_t) i], 18, a.w - 56), a.x + 28, y, 18,
             level == 2 ? kRed : level == 1 ? kInk : kInk2);
        y += kLogLineH;
    }
    if (v.empty()) {
        put(l, f.regular, "Nothing here yet", a.x + 28, a.y + 120, 24, kInk3);
    }
}

// ---- drawing: dialogs and the busy sheet -------------------------------------------------

namespace {

void sheet(gfx::DrawList & l, const Rect & r) {
    l.rounded_rect({ 0, 0, 1920, 1080 }, 0, kBlack.with_alpha(0.62f));
    l.shadow({ r.x, r.y + 16, r.w, r.h }, 24, 48, kBlack.with_alpha(0.5f));
    l.rounded_rect(r, 24, kSurface);
}

}  // namespace

void Dashboard::draw_dialogs(gfx::DrawList & l) const {
    if (update_prompt_.visible()) {
        const Rect & r = kUpdateSheet;
        sheet(l, r);
        put(l, fonts_.semibold, "Update PS5LM to " + update_.version + "?", r.x + 56, r.y + 82, 36, kInk);
        put(l, fonts_.regular, "You have " PS5LM_VERSION ". Your models, downloads and settings will stay in place.",
            r.x + 56, r.y + 138, 22, kInk2);
        put(l, fonts_.regular, "After installation, close PS5LM and reopen it from Home.", r.x + 56, r.y + 176, 22, kInk2);
        const int left = update_prompt_.remaining(UpdatePrompt::Clock::now());
        put(l, fonts_.regular, format("Skipping in %.0f s", left), r.x + 56, r.y + r.h - 48, 22, kInk2);
        l.rounded_rect({ r.x + 56, r.y + 234, (r.w - 112) * left / 60.0f, 4 }, 2, kBlue);
        draw_action_hints(l, kUpdateHints, 2, r.x + r.w - 56, update_layout());
        return;
    }
    if (storage_dialog_) {
        draw_storage_dialog(l);
        return;
    }
    if (page_ == kSettingsPage && report_dialog_) {
        draw_report_dialog(l);
        return;
    }
    if (!(page_ == kModelsPage && (market_confirm_ || market_space_))) {
        return;
    }
    const ui::Fonts & f = fonts_;
    const Rect r{ 960 - 440, 540 - 170, 880, 340 };
    sheet(l, r);
    ui::HintLayout layout;
    layout.size = 32;
    layout.text_size = 22;
    layout.cy = r.y + r.h - 56;
    if (market_confirm_) {
        put(l, f.semibold, "Unload the model first?", r.x + 56, r.y + 86, 34, kInk);
        put(l, f.regular, "The download is faster with the memory free. The model can load again after.", r.x + 56, r.y + 136, 22, kInk2);
        const ui::Hint h[] = { { ui::Button::circle, "Cancel" }, { ui::Button::cross, "Keep it loaded" }, { ui::Button::triangle, "Unload and download" } };
        draw_action_hints(l, h, 3, r.x + r.w - 56, layout);
    } else {
        put(l, f.semibold, "Not enough space there", r.x + 56, r.y + 86, 34, kInk);
        put(l, f.regular, market_dir_.empty() ? "No drive has room for it. Free some space and try again."
                                               : "It fits on " + drive_name(market_dir_) + ".",
             r.x + 56, r.y + 136, 22, kInk2);
        const ui::Hint h[] = { { ui::Button::circle, "Cancel" }, { ui::Button::cross, "Save it there" } };
        draw_action_hints(l, h, market_dir_.empty() ? 1 : 2, r.x + r.w - 56, layout);
    }
}

// Full storage closed: the app's own storage, or how to open /data to it.
void Dashboard::update_storage_dialog(const hui::InputFrame & input, ui::Feedback & feedback) {
    if (!storage_howto_) {
        if (input.is_pressed(Action::confirm)) {
            storage_dialog_ = false;
            request_ = { Request::storage_app, "" };
            feedback.play(Cue::select);
        } else if (input.is_pressed(Action::north)) {
            storage_howto_ = true;
            feedback.play(Cue::tab);
        } else if (input.is_pressed(Action::back)) {
            storage_dialog_ = false;  // asked again at the next start
            feedback.play(Cue::modal_close);
        }
        return;
    }
    if (input.is_pressed(Action::confirm)) {
        storage_dialog_ = false;
        request_ = { Request::restart, "" };
        feedback.play(Cue::launch);
    } else if (input.is_pressed(Action::back)) {
        storage_howto_ = false;
        feedback.play(Cue::back);
    }
}

void Dashboard::draw_storage_dialog(gfx::DrawList & l) const {
    const ui::Fonts & f = fonts_;
    const Rect r{ 960 - 580, 540 - 300, 1160, 600 };
    sheet(l, r);
    const float text_w = r.w - 112;
    float y = r.y + 150;
    const auto para = [&](const std::string & text, Color c) {
        for (const auto & line : wrap(f.regular, text, 23, text_w)) {
            put(l, f.regular, line, r.x + 56, y, 23, c);
            y += 34;
        }
        y += 18;
    };
    std::vector<ui::Hint> h;
    if (!storage_howto_) {
        put(l, f.semibold, "Full storage is closed to PS5LM", r.x + 56, r.y + 86, 34, kInk);
        para("The HEN did not open the console's storage (/data) to the app, so PS5LM cannot keep its models, "
             "settings and logs there.", kInk2);
        para("It can use its own storage instead: up to " + format("%.0f GB", app_storage_gib_) +
             ", enough for one large model or a few small ones. Downloads that do not fit are refused before they start.",
             kInk2);
        para("Or open full storage to it and start again; models saved in the app's storage stay in the library.", kInk3);
        h = { { ui::Button::circle, "Not now" }, { ui::Button::triangle, "How to open it" },
              { ui::Button::cross, "Use the app's storage" } };
    } else {
        put(l, f.semibold, "Open full storage to PS5LM", r.x + 56, r.y + 86, 34, kInk);
        para("OnionHEN: over FTP, add PPSA99575 to exact_title_ids in the [app_jailbreak] section of "
             "/data/OnionHEN/config.ini.", kInk2);
        para("etaHEN opens /data to homebrew before it starts; if it did not, load etaHEN again, up to date.", kInk2);
        para("Other HENs: allow PPSA99575 in their app jailbreak list.", kInk2);
        para("Then start PS5LM again: it asks the HEN for /data at every start.", kInk3);
        h = { { ui::Button::circle, "Back" }, { ui::Button::cross, "Start again" } };
    }
    ui::HintLayout layout;
    layout.size = 32;
    layout.text_size = 22;
    layout.cy = r.y + r.h - 56;
    draw_action_hints(l, h.data(), (int) h.size(), r.x + r.w - 56, layout);
}

// Before the first debug report: what goes in it, and what never does.
void Dashboard::draw_report_dialog(gfx::DrawList & l) const {
    const ui::Fonts & f = fonts_;
    const Rect r{ 960 - 560, 540 - 330, 1120, 660 };
    sheet(l, r);
    put(l, f.semibold, "What a debug report holds", r.x + 56, r.y + 86, 34, kInk);
    const char * items[] = {
        "The app's version and the console's system software",
        "Where PS5LM keeps its files, the drives and their free space",
        "The models on this PS5, their plans, and the downloads",
        "Your settings and the server's arguments",
        "The last 256 KiB of app.log and of llama.log",
        "Which payload ports answer on this console (ELF loader, FTP, kernel log, ...)",
    };
    float y = r.y + 150;
    for (const char * it : items) {
        l.circle(r.x + 66, y - 8, 4, kInk3);
        put(l, f.regular, it, r.x + 86, y, 22, kInk2);
        y += 40;
    }
    put(l, f.regular, settings_.report_kernel_log ? "And the last 1 MiB of the kernel log, as you switched on."
                                                   : "Not the kernel log, unless you switch it on below.",
         r.x + 86, y, 22, kInk2);
    y += 56;
    for (const auto & line : wrap(f.regular, "API keys and tokens are taken out. The logs can still name your models and the "
                                             "addresses of the devices that used the server; read the file before you post it.",
                                  22, r.w - 112)) {
        put(l, f.regular, line, r.x + 56, y, 22, kInk3);
        y += 32;
    }
    ui::HintLayout layout;
    layout.size = 32;
    layout.text_size = 22;
    layout.cy = r.y + r.h - 56;
    const ui::Hint h[] = { { ui::Button::circle, "Cancel" }, { ui::Button::cross, "Create the report" } };
    draw_action_hints(l, h, 2, r.x + r.w - 56, layout);
}

// Slow work, often the app restarting for a model: the whole screen, the
// name and what is happening, and a bar that keeps moving so a pause never
// looks like a hang.
void Dashboard::draw_busy(gfx::DrawList & l) const {
    const ui::Fonts & f = fonts_;
    l.rounded_rect({ 0, 0, 1920, 1080 }, 0, kBase);
    const float ps5 = f.semibold.measure("PS5", 120), lm = f.semibold.measure("LM", 120);
    const float x = 960 - (ps5 + lm) * 0.5f;
    put(l, f.semibold, "PS5", x, 500, 120, kInk);
    put(l, f.semibold, "LM", x + ps5, 500, 120, kBlue);
    put(l, f.regular, f.regular.font->fit(busy_title_, 32, 1400), 960, 600, 32, kInk, gfx::Align::center);
    put(l, f.regular, f.regular.font->fit(busy_text_, 24, 1400), 960, 646, 24, kInk2, gfx::Align::center);
    const float track = 360, seg = 96;
    const float t = 0.5f + 0.5f * std::sin(clock_ * 2.4f);
    l.rounded_rect({ 960 - track * 0.5f, 700, track, 3 }, 1.5f, kHair);
    l.rounded_rect({ 960 - track * 0.5f + (track - seg) * t, 700, seg, 3 }, 1.5f, kInk);
}

void Dashboard::update_prompt_text(const TextInput & text, ui::Feedback & feedback) {
    if (!prompt_.is_open() || text.empty()) {
        return;
    }
    if (text.cancel) {
        prompt_.close(feedback);
        return;
    }
    bool edited = false;
    for (int i = 0; i < text.backspaces; ++i) {
        if (prompt_.field.backspace(feedback) == ui::Event::changed) {
            edited = true;
        }
    }
    for (std::size_t at = 0; at < text.typed.size();) {
        std::size_t next = at + 1;
        while (next < text.typed.size() && (static_cast<unsigned char>(text.typed[next]) & 0xC0u) == 0x80u) {
            ++next;
        }
        const std::string_view cp(text.typed.data() + at, next - at);
        if (prompt_.field.insert(cp)) {
            edited = true;
            const float along = prompt_.field.style.max_length > 0
                                    ? static_cast<float>(prompt_.field.length()) /
                                          static_cast<float>(prompt_.field.style.max_length)
                                    : 0.5f;
            feedback.play(Cue::type, tween::lerp(0.96f, 1.08f, tween::clamp01(along)));
        } else {
            feedback.play(Cue::error);
            break;
        }
        at = next;
    }
    if (edited) {
        prompt_.field.set_error("");
        prompt_.keyboard.set_length(prompt_.field.length());
    }
    if (text.submit) {
        if (prompt_.style.trim) {
            while (!prompt_.field.text().empty() && prompt_.field.text().back() == ' ') {
                prompt_.field.backspace();
            }
        }
        if (prompt_.field.text().empty() && !prompt_.style.allow_empty) {
            prompt_.field.set_error(prompt_.style.empty_error);
            feedback.play(Cue::error);
            return;
        }
        request_ = { Request::ask, prompt_.text() };
        feedback.play(Cue::select);
        prompt_.dismiss();
    }
}

void Dashboard::handle_pointer(const PointerInput & pointer, hui::InputFrame * input, ui::Feedback & feedback) {
    const bool has_pointer = pointer.visible || pointer.moved || pointer.left_pressed || pointer.middle_pressed ||
                             pointer.wheel != 0;
    if (!has_pointer) {
        return;
    }

    const float px     = pointer.x;
    const float py     = pointer.y;
    const auto  press  = [&](Action a) {
        input->connected = true;
        input->pressed |= hui::action_bit(a);
    };

    if (update_prompt_.visible()) {
        if (pointer.left_pressed) {
            const int hit = hit_action_hints(px, py, kUpdateHints, 2, kUpdateSheet.x + kUpdateSheet.w - 56, update_layout());
            if (hit == 1) press(Action::confirm);
            else if (hit == 0 || !in_rect(px, py, kUpdateSheet)) press(Action::back);
        }
        return;
    }
    if (storage_dialog_) {
        if (!pointer.left_pressed) {
            return;
        }
        // Mirrors draw_storage_dialog() rect and action hints.
        const Rect r{ 960.0f - 580.0f, 540.0f - 300.0f, 1160.0f, 600.0f };
        if (!in_rect(px, py, r)) {
            press(Action::back);
            return;
        }
        ui::HintLayout layout;
        layout.size      = 32.0f;
        layout.text_size = 22.0f;
        layout.cy        = r.y + r.h - 56.0f;
        if (!storage_howto_) {
            const ui::Hint h[] = { { ui::Button::circle, "Not now" },
                                   { ui::Button::triangle, "How to open it" },
                                   { ui::Button::cross, "Use the app's storage" } };
            const int      hit = hit_action_hints(px, py, h, 3, r.x + r.w - 56.0f, layout);
            if (hit == 0) press(Action::back);
            else if (hit == 1) press(Action::north);
            else if (hit == 2) press(Action::confirm);
        } else {
            const ui::Hint h[] = { { ui::Button::circle, "Back" }, { ui::Button::cross, "Start again" } };
            const int      hit = hit_action_hints(px, py, h, 2, r.x + r.w - 56.0f, layout);
            if (hit == 0) press(Action::back);
            else if (hit == 1) press(Action::confirm);
        }
        return;
    }

    if (prompt_.is_open()) {
        const Rect panel = prompt_.panel_rect();
        if (pointer.left_pressed && !in_rect(px, py, panel)) {
            prompt_.close(feedback);
            return;
        }
        if (prompt_.style.buttons && pointer.left_pressed) {
            // Mirrors hui::ui::InputPrompt::button_rect() (private in ps5-homebrew-ui).
            const float inner = panel.w - 2.0f * prompt_.style.padding;
            const float bw    = std::min(prompt_.style.button_width, (inner - prompt_.style.button_gap) * 0.5f);
            const float total = 2.0f * bw + prompt_.style.button_gap;
            const float bx0   = panel.x + panel.w - prompt_.style.padding - total;
            const float by    = panel.y + panel.h - prompt_.style.padding - prompt_.style.button_height;
            const Rect  cancel_r{ bx0, by, bw, prompt_.style.button_height };
            const Rect  done_r{ bx0 + bw + prompt_.style.button_gap, by, bw, prompt_.style.button_height };
            if (in_rect(px, py, cancel_r)) {
                prompt_.close(feedback);
                return;
            }
            if (in_rect(px, py, done_r)) {
                TextInput sub;
                sub.submit = true;
                update_prompt_text(sub, feedback);
                return;
            }
        }
        const int    lay     = prompt_.keyboard.layout();
        const auto & layouts = prompt_.keyboard.layouts();
        if (lay >= 0 && lay < (int) layouts.size()) {
            const auto & rows = layouts[(size_t) lay].rows;
            for (int r = 0; r < (int) rows.size(); ++r) {
                for (int k = 0; k < (int) rows[(size_t) r].size(); ++k) {
                    if (!in_rect(px, py, prompt_.keyboard.key_rect(r, k))) {
                        continue;
                    }
                    if (!pointer.left_pressed) {
                        if (pointer.moved && !prompt_.on_buttons() &&
                            (prompt_.keyboard.focus_row() != r || prompt_.keyboard.focus_key() != k)) {
                            prompt_.keyboard.set_focus(r, k, false);
                            feedback.play(Cue::focus);
                        }
                        return;
                    }
                    if (!prompt_.on_buttons()) {
                        prompt_.keyboard.set_focus(r, k, false);
                        press(Action::confirm);
                        return;
                    }
                    const ui::KeyboardKey & key = rows[(size_t) r][(size_t) k];
                    switch (key.kind) {
                        case ui::KeyKind::character: {
                            const bool          has_shift = !key.shifted.empty() && key.shifted != key.text;
                            const bool          cap       = has_shift && prompt_.keyboard.shift() != ui::KeyboardShift::off;
                            const std::string & val       = cap ? key.shifted : key.text;
                            if (prompt_.field.insert(std::string_view(val))) {
                                prompt_.field.set_error("");
                                prompt_.keyboard.set_length(prompt_.field.length());
                                feedback.play(Cue::type);
                            } else {
                                feedback.play(Cue::error);
                            }
                            if (has_shift && prompt_.keyboard.shift() == ui::KeyboardShift::once) {
                                prompt_.keyboard.set_shift(ui::KeyboardShift::off);
                            }
                            break;
                        }
                        case ui::KeyKind::space:
                            if (prompt_.field.insert(' ', feedback) == ui::Event::changed) {
                                prompt_.field.set_error("");
                                prompt_.keyboard.set_length(prompt_.field.length());
                            }
                            break;
                        case ui::KeyKind::backspace:
                            if (prompt_.field.backspace(feedback) == ui::Event::changed) {
                                prompt_.field.set_error("");
                                prompt_.keyboard.set_length(prompt_.field.length());
                            }
                            break;
                        case ui::KeyKind::shift: prompt_.keyboard.toggle_shift(feedback); break;
                        case ui::KeyKind::layout: prompt_.keyboard.cycle_layout(feedback); break;
                        case ui::KeyKind::done: {
                            TextInput sub;
                            sub.submit = true;
                            update_prompt_text(sub, feedback);
                            break;
                        }
                    }
                    return;
                }
            }
        }
        return;
    }

    if (picker_ && page_ == kSettingsPage) {
        // Mirrors draw_picker() dropdown geometry and row pitch.
        const auto  all   = choices_of(settings_, kCategories[setting_category_].rows[setting_row_].id, live_.models,
                                       live_.drives);
        const int   n     = (int) all.size();
        const int   shown = std::min(n, 7);
        const float pitch = 64.0f;
        const float w     = 700.0f;
        const float h     = (float) shown * pitch + 24.0f;
        const float below = kListY + kRowPitch * (float) setting_row_ + kRowH + 8.0f;
        const Rect  r{ kRight - w, std::min(below, kDockY - 24.0f - h), w, h };

        if (pointer.wheel != 0 && n > 0) {
            const int next = std::clamp(picker_cursor_ + (pointer.wheel > 0 ? -1 : 1), 0, n - 1);
            if (next != picker_cursor_) {
                picker_cursor_ = next;
                feedback.play(Cue::focus);
            }
        }
        if (pointer.left_pressed) {
            // Mirrors draw_hints() bar geometry.
            const auto items = current_hints();
            if (!items.empty()) {
                std::vector<ui::Hint> raw;
                raw.reserve(items.size());
                for (const ActionHint & it : items) {
                    raw.push_back(it.hint);
                }
                ui::HintLayout layout;
                layout.size      = 32.0f;
                layout.text_size = 20.0f;
                layout.cy        = 1018.0f;
                layout.item_gap  = 36.0f;
                const int hit    = hit_action_hints(px, py, raw.data(), (int) raw.size(), kRight, layout);
                if (hit >= 0 && items[(size_t) hit].action != Action::count) {
                    press(items[(size_t) hit].action);
                    return;
                }
            }
            if (!in_rect(px, py, r)) {
                press(Action::back);
                return;
            }
        }
        const int first = std::clamp(picker_cursor_ - shown / 2, 0, std::max(0, n - shown));
        for (int i = first; i < first + shown; ++i) {
            const float y   = r.y + 12.0f + pitch * (float) (i - first);
            const Rect  row = { r.x + 10.0f, y, r.w - 20.0f, pitch };
            if (!in_rect(px, py, row)) {
                continue;
            }
            if (pointer.moved && picker_cursor_ != i &&
                std::clamp(i - shown / 2, 0, std::max(0, n - shown)) == first) {
                picker_cursor_ = i;
                feedback.play(Cue::focus);
            }
            if (pointer.left_pressed) {
                picker_cursor_ = i;
                press(Action::confirm);
            }
            return;
        }
        return;
    }

    if (page_ == kSettingsPage && report_dialog_) {
        if (!pointer.left_pressed) {
            return;
        }
        // Mirrors draw_report_dialog() rect and action hints.
        const Rect r{ 960.0f - 560.0f, 540.0f - 330.0f, 1120.0f, 660.0f };
        if (!in_rect(px, py, r)) {
            press(Action::back);
            return;
        }
        ui::HintLayout layout;
        layout.size      = 32.0f;
        layout.text_size = 22.0f;
        layout.cy        = r.y + r.h - 56.0f;
        const ui::Hint h[] = { { ui::Button::circle, "Cancel" }, { ui::Button::cross, "Create the report" } };
        const int      hit = hit_action_hints(px, py, h, 2, r.x + r.w - 56.0f, layout);
        if (hit == 0) press(Action::back);
        else if (hit == 1) press(Action::confirm);
        return;
    }

    if (page_ == kModelsPage && (market_confirm_ || market_space_)) {
        if (!pointer.left_pressed) {
            return;
        }
        // Mirrors draw_dialogs() rect and action hints.
        const Rect r{ 960.0f - 440.0f, 540.0f - 170.0f, 880.0f, 340.0f };
        if (!in_rect(px, py, r)) {
            press(Action::back);
            return;
        }
        ui::HintLayout layout;
        layout.size      = 32.0f;
        layout.text_size = 22.0f;
        layout.cy        = r.y + r.h - 56.0f;
        if (market_confirm_) {
            const ui::Hint h[] = { { ui::Button::circle, "Cancel" },
                                   { ui::Button::cross, "Keep it loaded" },
                                   { ui::Button::triangle, "Unload and download" } };
            const int      hit = hit_action_hints(px, py, h, 3, r.x + r.w - 56.0f, layout);
            if (hit == 0) press(Action::back);
            else if (hit == 1) press(Action::confirm);
            else if (hit == 2) press(Action::north);
        } else {
            const ui::Hint h[] = { { ui::Button::circle, "Cancel" }, { ui::Button::cross, "Save it there" } };
            const int      hit = hit_action_hints(px, py, h, market_dir_.empty() ? 1 : 2, r.x + r.w - 56.0f, layout);
            if (hit == 0) press(Action::back);
            else if (hit == 1 && !market_dir_.empty()) press(Action::confirm);
        }
        return;
    }

    // Dock page switcher along the bottom bar (mirrors draw_dock() tab pitch and bounds).
    if (pointer.left_pressed && py >= kDockY) {
        constexpr float pitch = 168.0f;
        for (int i = 0; i < kPages; ++i) {
            const float cx = kLeft + 44.0f + pitch * (float) i;
            const Rect  tab{ cx - 72.0f, kDockY + 4.0f, 144.0f, 1080.0f - kDockY - 4.0f };
            if (in_rect(px, py, tab)) {
                if (i != page_) {
                    go_to(i, &feedback);
                }
                return;
            }
        }
    }

    if (pointer.left_pressed) {
        // Mirrors draw_hints() bar geometry.
        const auto items = current_hints();
        if (!items.empty()) {
            std::vector<ui::Hint> raw;
            raw.reserve(items.size());
            for (const ActionHint & it : items) {
                raw.push_back(it.hint);
            }
            ui::HintLayout layout;
            layout.size      = 32.0f;
            layout.text_size = 20.0f;
            layout.cy        = 1018.0f;
            layout.item_gap  = 36.0f;
            const int hit    = hit_action_hints(px, py, raw.data(), (int) raw.size(), kRight, layout);
            if (hit >= 0) {
                if (items[(size_t) hit].action != Action::count) {
                    press(items[(size_t) hit].action);
                }
                return;
            }
        }
    }

    if (page_ == kHomePage) {
        if (!pointer.left_pressed) {
            return;
        }
        // Mirrors draw_home() right-column card bounds.
        const bool serving = live_.state == ServerState::ready || live_.state == ServerState::generating;
        if (serving && in_rect(px, py, { 1056.0f, 196.0f, kRight - 1056.0f, 728.0f })) {
            press(Action::north);
        }
        return;
    }

    if (page_ == kModelsPage) {
        // Mirrors draw_models() section rail.
        for (int i = 0; i < kSections; ++i) {
            const Rect sec{ kLeft - 20.0f, kListY + kRailPitch * (float) i, kRailW, kRailH };
            if (pointer.left_pressed && in_rect(px, py, sec)) {
                section_      = i;
                in_list_      = true;
                dl_confirm_   = -1;
                market_files_ = false;
                feedback.play(Cue::select);
                if (section_ == kSearch && !market_searched_) {
                    market_searched_ = true;
                    request_         = { Request::market_search, "" };
                }
                return;
            }
        }

        // Mirrors draw_market() filter chips row.
        const Rect area{ kListX, kListY, kRight - kListX, kDockY - 40.0f - kListY };
        if (section_ == kSearch && pointer.left_pressed && py >= area.y && py < area.y + 56.0f) {
            float x = area.x + 28.0f;
            for (int i = 0; i < kMarketChipCount; ++i) {
                const float w = fonts_.regular.measure(kMarketChips[i], 22.0f);
                if (px >= x - 12.0f && px <= x + w + 12.0f) {
                    market_chip_     = i;
                    market_repo_     = 0;
                    market_files_    = false;
                    market_searched_ = true;
                    request_         = { Request::market_search, i == 0 ? std::string() : std::string(kMarketChips[i]) };
                    feedback.play(Cue::tab);
                    return;
                }
                x += w + 36.0f;
            }
        }

        const int repos = (int) market_.repos.size();
        const MarketRepo * open = market_.open >= 0 && market_.open < repos ? &market_.repos[(size_t) market_.open] : nullptr;
        int * cursor = section_ == kLocal     ? &local_cursor_
                     : section_ == kSuggested ? &suggested_cursor_
                     : section_ == kDownloads ? &dl_cursor_
                     : market_files_          ? &market_file_
                                              : &market_repo_;
        const int count = section_ == kLocal     ? (int) live_.models.size()
                        : section_ == kSuggested ? kSuggestionCount
                        : section_ == kDownloads ? (int) market_.downloads.size()
                        : market_files_          ? (open ? (int) open->files.size() : 0)
                                                 : repos;
        if (count <= 0) {
            return;
        }
        *cursor = std::clamp(*cursor, 0, count - 1);

        if (pointer.wheel != 0 && (in_rect(px, py, area) || in_list_)) {
            const int next = std::clamp(*cursor + (pointer.wheel > 0 ? -1 : 1), 0, count - 1);
            if (next != *cursor) {
                *cursor     = next;
                in_list_    = true;
                dl_confirm_ = -1;
                feedback.play(Cue::focus);
                if (section_ == kSearch && market_files_) {
                    request_ = { Request::market_plan, "", market_.open, *cursor };
                }
            }
        }

        // Mirrors draw_local(), draw_suggested(), draw_market(), and draw_downloads() list rows.
        const float top   = area.y + (section_ == kSearch ? 72.0f : 0.0f);
        const int   first = first_visible(*cursor, count);
        for (int i = first; i < std::min(count, first + kVisibleRows); ++i) {
            const Rect row{ area.x, top + kRowPitch * (float) (i - first), area.w, kRowH };
            if (!in_rect(px, py, row)) {
                continue;
            }
            if (pointer.moved && (*cursor != i || !in_list_) && first_visible(i, count) == first) {
                in_list_    = true;
                *cursor     = i;
                dl_confirm_ = -1;
                feedback.play(Cue::focus);
                if (section_ == kSearch && market_files_) {
                    request_ = { Request::market_plan, "", market_.open, i };
                }
            }
            if (pointer.left_pressed) {
                in_list_ = true;
                *cursor  = i;
                press(Action::confirm);
            } else if (pointer.middle_pressed &&
                       ((section_ == kSearch && market_files_) || section_ == kDownloads)) {
                in_list_ = true;
                *cursor  = i;
                press(Action::west);
            }
            return;
        }
        return;
    }

    if (page_ == kConsolePage) {
        // Mirrors draw_console() time-range tabs.
        if (pointer.left_pressed && py >= kTitleY - 38.0f && py <= kTitleY + 18.0f) {
            const char * ranges[] = { "Last 2 minutes", "Last hour" };
            float        rx       = 1224.0f;
            for (int i = 1; i >= 0; --i) {
                const float w = fonts_.regular.measure(ranges[i], 22.0f);
                rx -= w;
                if (px >= rx - 12.0f && px <= rx + w + 12.0f) {
                    if ((i == 1) != console_hour_) {
                        console_hour_ = (i == 1);
                        feedback.play(Cue::tab);
                    }
                    return;
                }
                rx -= 40.0f;
            }
        }
        return;
    }

    if (page_ == kSettingsPage) {
        // Mirrors draw_settings() category rail.
        for (int i = 0; i < kCategoryCount; ++i) {
            const Rect cat{ kLeft - 20.0f, kListY + kRailPitch * (float) i, kRailW, kRailH };
            if (pointer.left_pressed && in_rect(px, py, cat)) {
                setting_category_ = i;
                setting_row_      = 0;
                log_scroll_       = 0;
                in_rows_          = true;
                feedback.play(Cue::select);
                return;
            }
        }
        const Rect area{ kListX, kListY, kRight - kListX, kDockY - 40.0f - kListY };
        if (setting_category_ == kDiagnostics) {
            // Mirrors draw_logs() tab strip and Errors-only toggle.
            if (pointer.left_pressed && py >= area.y + 8.0f && py <= area.y + 62.0f) {
                const char * tabs[] = { "App", "Server" };
                float        x      = area.x + 28.0f;
                for (int i = 0; i < 2; ++i) {
                    const float w = fonts_.regular.measure(tabs[i], 24.0f);
                    if (px >= x - 12.0f && px <= x + w + 12.0f) {
                        in_rows_ = true;
                        if (log_llama_ != (i == 1)) {
                            log_llama_  = (i == 1);
                            log_scroll_ = 0;
                            feedback.play(Cue::tab);
                        }
                        return;
                    }
                    x += w + 36.0f;
                }
                if (px >= area.x + area.w - 300.0f && px <= area.x + area.w) {
                    in_rows_    = true;
                    log_errors_ = !log_errors_;
                    refilter_logs();
                    log_scroll_ = 0;
                    feedback.play(Cue::toggle);
                    return;
                }
            }
            if (pointer.wheel != 0 && in_rect(px, py, area)) {
                const int most = std::max(0, (int) log_view().size() - kLogLines);
                const int next = std::clamp(log_scroll_ + (pointer.wheel > 0 ? 3 : -3), 0, most);
                if (next != log_scroll_) {
                    in_rows_    = true;
                    log_scroll_ = next;
                    feedback.play(Cue::focus);
                }
            }
            return;
        }

        // Mirrors draw_settings() row list.
        const SettingCategory & c = kCategories[setting_category_];
        for (int i = 0; i < c.count; ++i) {
            const Rect row{ kListX, kListY + kRowPitch * (float) i, kRight - kListX, kRowH };
            if (!in_rect(px, py, row)) {
                continue;
            }
            if (pointer.moved && (!in_rows_ || setting_row_ != i)) {
                in_rows_     = true;
                setting_row_ = i;
                feedback.play(Cue::focus);
            }
            if (pointer.left_pressed) {
                in_rows_     = true;
                setting_row_ = i;
                press(Action::confirm);
            }
            return;
        }
    }
}

void Dashboard::draw_cursor(gfx::DrawList & l) const {
    const float x = pointer_.x;
    const float y = pointer_.y;
    const float shadow[] = {
        x + 2.0f, y + 3.0f,
        x + 2.0f, y + 25.0f,
        x + 7.5f, y + 20.0f,
        x + 12.0f, y + 29.0f,
        x + 15.0f, y + 27.5f,
        x + 10.5f, y + 18.5f,
        x + 18.0f, y + 18.5f,
    };
    const float body[] = {
        x, y,
        x, y + 22.0f,
        x + 5.5f, y + 17.0f,
        x + 10.0f, y + 26.0f,
        x + 13.0f, y + 24.5f,
        x + 8.5f, y + 15.5f,
        x + 16.0f, y + 15.5f,
    };
    l.polygon(shadow, 7, kBlack.with_alpha(0.45f));
    const Color rim = kBlack.with_alpha(0.9f);
    for (int i = 0; i < 7; ++i) {
        const int j = (i + 1) % 7;
        l.line(body[i * 2], body[i * 2 + 1], body[j * 2], body[j * 2 + 1], 2.5f, rim);
    }
    l.polygon(body, 7, kInk);
}

}  // namespace ps5lm
