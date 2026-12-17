// src/models/qwen4exp/prefill/clef_head.cpp - the host side of Clef-2's head that needs no device: the question spec and
// the head's config (include/basalt/models/qwen4exp/prefill/clef_head.hpp).  The head itself is clef_head.cu.
#include "basalt/models/qwen4exp/prefill/clef_head.hpp"

#include "basalt/core/model_file.hpp"

#include <limits>
#include <utility>

namespace basalt::prefill {

namespace {

using basalt::core::Json;

constexpr int kQuestionTypes = 3;   // noul, choice, score: the rows of type_embedding

bool int_value(const Json* v, int64_t& out) {
    if (v == nullptr || v->type != Json::Type::Int) return false;
    if (v->u > (uint64_t) std::numeric_limits<int32_t>::max()) return false;
    out = v->neg ? -(int64_t) v->u : (int64_t) v->u;
    return true;
}

// The parser keeps an array's first Json::kJsonArrayKeep items and counts the rest: a longer list is refused here rather
// than read short.
bool whole_array(const Json* v, const std::string& what, std::string& err) {
    if (v == nullptr || !v->is_array()) {
        err = what + ": expected an array";
        return false;
    }
    if (v->count != v->items.size()) {
        err = what + ": " + std::to_string(v->count) + " items, at most " + std::to_string(Json::kJsonArrayKeep);
        return false;
    }
    return true;
}

bool span_value(const Json* v, const std::string& what, ClefSpan& out, std::string& err) {
    int64_t a = 0, b = 0;
    if (v == nullptr || !v->is_array() || v->count != 2 || v->items.size() != 2 || !int_value(&v->items[0], a) ||
        !int_value(&v->items[1], b)) {
        err = what + ": expected [begin, end]";
        return false;
    }
    out.begin = (int32_t) a;
    out.end = (int32_t) b;
    return true;
}

}  // namespace

int64_t ClefSpec::option_count() const {
    int64_t n = 0;
    for (const ClefQuestion& q : questions) n += (int64_t) q.options.size();
    return n;
}

bool parse_clef_spec(const char* text, size_t n, ClefSpec& out, std::string& err) {
    out = ClefSpec{};
    Json doc;
    if (!basalt::core::parse_json(text, n, doc, err)) {
        err = "clef spec: " + err;
        return false;
    }
    return clef_spec_from_json(doc, out, err);
}

bool clef_spec_from_json(const Json& doc, ClefSpec& out, std::string& err) {
    out = ClefSpec{};
    if (!doc.is_object()) {
        err = "clef spec: expected an object";
        return false;
    }
    const Json* qs = doc.get("questions");
    if (!whole_array(qs, "clef spec: questions", err)) return false;
    out.questions.reserve(qs->items.size());
    for (size_t qi = 0; qi < qs->items.size(); ++qi) {
        const Json& q = qs->items[qi];
        const std::string at = "clef spec: questions[" + std::to_string(qi) + "]";
        if (!q.is_object()) {
            err = at + ": expected an object";
            return false;
        }
        ClefQuestion cq;
        int64_t type = 0;
        if (!int_value(q.get("type"), type)) {
            err = at + ".type: expected an integer";
            return false;
        }
        cq.type = (int) type;
        if (!span_value(q.get("span"), at + ".span", cq.span, err)) return false;
        const Json* opts = q.get("options");
        if (!whole_array(opts, at + ".options", err)) return false;
        cq.options.resize(opts->items.size());
        for (size_t oi = 0; oi < opts->items.size(); ++oi)
            if (!span_value(&opts->items[oi], at + ".options[" + std::to_string(oi) + "]", cq.options[oi], err))
                return false;
        out.questions.push_back(std::move(cq));
    }
    return true;
}

bool check_clef_spec(const ClefSpec& spec, int64_t rows, std::string& err) {
    if (spec.questions.empty()) {
        err = "clef spec: no questions";
        return false;
    }
    const auto inside = [rows](const ClefSpan& s) { return s.begin >= 0 && s.begin < s.end && s.end <= rows; };
    const auto show = [](const ClefSpan& s) {
        return "[" + std::to_string(s.begin) + ", " + std::to_string(s.end) + ")";
    };
    for (size_t qi = 0; qi < spec.questions.size(); ++qi) {
        const ClefQuestion& q = spec.questions[qi];
        const std::string at = "clef spec: question " + std::to_string(qi);
        if (q.type < 0 || q.type >= kQuestionTypes) {
            err = at + ": type " + std::to_string(q.type) + " (0 noul, 1 choice, 2 score)";
            return false;
        }
        if (!inside(q.span)) {
            err = at + ": span " + show(q.span) + " is empty or outside the " + std::to_string(rows) + " rows";
            return false;
        }
        if (q.options.empty()) {
            err = at + ": no options";
            return false;
        }
        for (size_t oi = 0; oi < q.options.size(); ++oi)
            if (!inside(q.options[oi])) {
                err = at + ": option " + std::to_string(oi) + " " + show(q.options[oi]) + " is empty or outside the " +
                      std::to_string(rows) + " rows";
                return false;
            }
    }
    return true;
}

bool parse_clef_config(const char* text, size_t n, ClefConfig& out, std::string& err) {
    out = ClefConfig{};
    Json doc;
    if (!basalt::core::parse_json(text, n, doc, err)) return false;
    if (!doc.is_object()) {
        err = "clef config: expected an object";
        return false;
    }
    const struct {
        const char* key;
        int64_t* dst;
    } fields[] = {{"hidden_size", &out.hidden}, {"width", &out.width},           {"heads", &out.heads},
                  {"feedforward", &out.feedforward}, {"routing_layers", &out.routing_layers}, {"layers", &out.layers}};
    for (const auto& f : fields)
        if (!int_value(doc.get(f.key), *f.dst) || *f.dst <= 0) {
            err = std::string("clef config: ") + f.key + ": expected a positive integer";
            return false;
        }
    if (out.width % out.heads != 0) {
        err = "clef config: width " + std::to_string(out.width) + " is not a multiple of heads " + std::to_string(out.heads);
        return false;
    }
    return true;
}

namespace {
std::unique_ptr<ClefHead>& head_slot() {
    static std::unique_ptr<ClefHead> head;
    return head;
}
}  // namespace

ClefHead* clef_head() { return head_slot().get(); }
void set_clef_head(std::unique_ptr<ClefHead> head) { head_slot() = std::move(head); }

}  // namespace basalt::prefill