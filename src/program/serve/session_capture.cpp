// src/program/serve/session_capture.cpp - a session server request's capture read (capture_adapter=1 / hid= / clef=): its prompt
// through the model's prompt path, and its rows written out or its head's logits sent in place of a decode.
#include "basalt/platform/file.hpp"
#include "session_runtime.hpp"

#include <cstdio>

namespace basalt::program::serve {

// Alone a capture read is one part (the model chunks it itself); beside decoding slots it goes in the model's
// between-rounds chunks (prefill_window_rows), the slots' windows running between them as for an admission's read, each
// chunk's hidden rows appended in order.  No checkpoint, no yield, no window read: the slot's state after it is not a
// conversation.
Flow SessionRequest::read_capture(int64_t to) {
    hidden_.clear();
    const bool clef = !req_clef.empty();
    head_ = basalt::model::PrefillRequest::Head{};
    if (clef) {
        head_.spec = req_clef_spec;
        head_.ids = ids32.data();
        head_.rows = n;
    }
    if (at < to && !rt_.pool_yield_read(rt_.active_slot(), n - at)) return Flow::error;
    while (at < to) {
        const int64_t win = rt_.session().prefill_window_rows();
        const bool between = rt_.batch_running() && win > 0 && to - at > win;
        const int64_t end = between ? std::min(to, (at / win + 1) * win) : to;
        basalt::model::PrefillRequest pr;
        pr.tokens = ids32.data() + at;
        pr.n_tokens = (int) (end - at);
        pr.pos = at;
        // the read's last row is the prompt's last token (n - 1): a model's read finds the prompt's end at pos + total_tokens
        pr.total_tokens = (int) (n - 1 - at);
        pr.rows_after = to - end;
        pr.more = end < to;
        pr.between = between;
        pr.others = rt_.batch_running();
        pr.adapter = req_capture_adapter;
        pr.hidden = clef ? nullptr : &hidden_;
        pr.head = clef ? &head_ : nullptr;
        const int64_t base = at;
        pr.progress = [this, base](int k) {
            runtime_.pp_reached = std::max(runtime_.pp_reached, base + k);
            progress_line("PP", base + k);
            basalt::core::progress_beat();
        };
        pr.live = [this, base](int k) {
            basalt::core::progress_beat();
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
            if (ms - live_ms_ < 500.0 && ms >= live_ms_) return;
            live_ms_ = ms;
            progress_line("PL", base + k);
        };
        pr.stop = [this] { return runtime_.halted(); };
        const auto start = Clock::now();
        basalt::model::Result r;
        {
            const basalt::core::trace::Scope cs(basalt::core::trace::Site::prefill_chunk);
            r = rt_.session().prefill_chunk(pr);
        }
        // refused (no room, or a capture the model cannot run: it drained the card and zeroed the slot): the engine
        // serves on.  Any other failure is the device's, as for a prompt read.
        if (r.status == basalt::model::Status::Refused) {
            rt_.session().end_prompt();
            basalt::log::warn("basalt serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        if (!r.ok()) {
            basalt::log::error("basalt serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::error;
        }
        if (runtime_.halted()) {
            cancelled = true;
            return Flow::quit;
        }
        at = end;
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
        if (at < to && between) {   // the running slots' windows, with the chunk's loan back in the expert cache
            if (!prompt_decode_windows(start, [&] { return rt_.read_window_ready(); }, [&] { return rt_.next_batch_window(); }))
                return Flow::error;
            if (!rt_.drain_split_pipeline()) return Flow::error;
            if (runtime_.halted()) {
                cancelled = true;
                return Flow::quit;
            }
        }
    }
    return Flow::proceed;
}

// The HID1 file: u32 magic 'HID1', u32 rows, u32 width, u32 0, then rows x width FP32, written to <path>.part and renamed,
// so a reader never sees half of it.  "H <rows> <width>" then says it is there; DONE follows (0 generated).
Flow SessionRequest::capture_finish() {
    d0 = Clock::now();
    rt_.finish_park_prefault(true);
    produced_n = 0;
    windows = 0;
    finish = cancelled ? "cancel" : "stop";
    if (cancelled) return Flow::proceed;
    if (!req_clef.empty()) {   // "J <question> <logit> ..." per question, in the spec's order
        if (head_.logits.empty()) {
            std::printf("ERR clef: the read gave the head no logits\n");
            return Flow::next;
        }
        std::string line;
        char num[32];
        for (size_t q = 0; q < head_.logits.size(); ++q) {
            line = "J " + std::to_string(q);
            for (const float v : head_.logits[q]) {
                std::snprintf(num, sizeof num, " %.9g", (double) v);
                line += num;
            }
            std::printf("%s\n", line.c_str());
        }
        head_ = basalt::model::PrefillRequest::Head{};
        std::fflush(stdout);
        return Flow::proceed;
    }
    constexpr uint32_t kHidMagic = 0x31444948u;   // "HID1" little-endian
    const int64_t width = rt_.desc().n_embd;
    if (width <= 0 || (int64_t) hidden_.size() != n * width) {
        std::printf("ERR hid: the read captured %lld values, not %lld rows of %lld\n", (long long) hidden_.size(),
                    (long long) n, (long long) width);
        return Flow::next;
    }
    const std::string part = req_hid + ".part";
    std::FILE* f = basalt::platform::open_file_utf8(part, "wb");
    bool ok = f != nullptr;
    if (ok) {
        const uint32_t head[4] = {kHidMagic, (uint32_t) n, (uint32_t) width, 0u};
        ok = std::fwrite(head, sizeof head, 1, f) == 1 &&
             std::fwrite(hidden_.data(), sizeof(float), hidden_.size(), f) == hidden_.size();
        ok = std::fclose(f) == 0 && ok;
    }
    ok = ok && basalt::platform::rename_replace(part, req_hid);
    if (!ok) {
        (void) basalt::platform::remove_file(part);
        std::printf("ERR hid: cannot write %s\n", req_hid.c_str());
        return Flow::next;
    }
    hidden_.clear();
    hidden_.shrink_to_fit();
    std::printf("H %lld %lld\n", (long long) n, (long long) width);
    std::fflush(stdout);
    return Flow::proceed;
}

}  // namespace basalt::program::serve
