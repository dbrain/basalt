// tests/models/qwen4exp/prefill/clef_head_test.cpp - Clef-2's joint schema head (prefill/clef_head.hpp).
//
//   clef_head_test --spec   the question spec's parsing and checks, and the head config's (CPU, no files)
//   clef_head_test          the head on the GPU against the FP32 reference's logits, with timings: CLEF_DIR is the head's
//                           directory (joint_head.safetensors, joint_head_config.json, lm_head.bf16), CLEF_FIXTURES one
//                           holding fixtures.json and caseN.hid.f32 [n][hidden] / caseN.ids.i32 [n] per case.  Exits 77
//                           (skipped) when either is unset or there is no GPU.
//
// The fixtures' logits come from a NumPy port of the head, itself within 1e-6 of Cloudflare's torch JointSchemaHead.  The bound is on the largest absolute logit difference; every question's argmax must agree.
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/prefill/clef_head.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using basalt::prefill::ClefConfig;
using basalt::prefill::ClefHead;
using basalt::prefill::ClefSpec;

namespace {

constexpr double kTolerance = 0.05;
constexpr int kTimedRuns = 20;

int g_fail = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

bool parses(const std::string& text, ClefSpec& spec, std::string& err) {
    return basalt::prefill::parse_clef_spec(text.data(), text.size(), spec, err);
}

void spec_tests() {
    ClefSpec s;
    std::string err;
    const std::string good = R"({"questions": [{"type": 2, "span": [40, 48], "options": [[50, 57], [59, 66]]},
                                               {"type": 0, "span": [70, 72], "options": [[73, 80]]}]})";
    expect(parses(good, s, err), "a well-formed spec parses: " + err);
    expect(s.questions.size() == 2 && s.option_count() == 3, "two questions, three options");
    expect(s.questions[0].type == 2 && s.questions[0].span.begin == 40 && s.questions[0].span.end == 48,
           "the first question's type and span");
    expect(s.questions[0].options[1].begin == 59 && s.questions[0].options[1].end == 66, "an option's span");
    expect(basalt::prefill::check_clef_spec(s, 81, err), "inside 81 rows: " + err);
    expect(!basalt::prefill::check_clef_spec(s, 79, err) && err.find("question 1: option 0") != std::string::npos,
           "an option ending past the rows is refused: " + err);

    const struct {
        const char* text;
        const char* why;
    } malformed[] = {
        {"[]", "not an object"},
        {R"({"q": []})", "no questions member"},
        {R"({"questions": [{"span": [1, 2], "options": [[3, 4]]}]})", "no type"},
        {R"({"questions": [{"type": 1.5, "span": [1, 2], "options": [[3, 4]]}]})", "a fractional type"},
        {R"({"questions": [{"type": 1, "span": [1], "options": [[3, 4]]}]})", "a span of one number"},
        {R"({"questions": [{"type": 1, "span": [1, 2], "options": [3, 4]}]})", "options not spans"},
        {R"({"questions": [{"type": 1, "span": [1, "2"], "options": [[3, 4]]}]})", "a string in a span"},
        {R"({"questions": [{"type": 1, "span": [1, 2], "options": [[3, 4]]}])", "a syntax error"},
        {R"({"questions": [{"type": 1, "span": [1, 4294967297], "options": [[3, 4]]}]})", "a span past int32"},
    };
    for (const auto& m : malformed) expect(!parses(m.text, s, err), std::string("refused: ") + m.why);

    // the parser keeps an array's first 64 items: a longer list is refused, never read short
    std::string many = R"({"questions": [{"type": 1, "span": [0, 1], "options": [)";
    for (int i = 0; i < 65; ++i) many += (i ? "," : "") + std::string("[1, 2]");
    many += "]}]}";
    expect(!parses(many, s, err) && err.find("at most") != std::string::npos, "65 options refused: " + err);

    const auto checks = [&](const std::string& text, int64_t rows) {
        return parses(text, s, err) && basalt::prefill::check_clef_spec(s, rows, err);
    };
    expect(!checks(R"({"questions": []})", 10), "no questions");
    expect(!checks(R"({"questions": [{"type": 3, "span": [1, 2], "options": [[3, 4]]}]})", 10), "type 3");
    expect(!checks(R"({"questions": [{"type": -1, "span": [1, 2], "options": [[3, 4]]}]})", 10), "type -1");
    expect(!checks(R"({"questions": [{"type": 1, "span": [2, 2], "options": [[3, 4]]}]})", 10), "an empty span");
    expect(!checks(R"({"questions": [{"type": 1, "span": [-1, 2], "options": [[3, 4]]}]})", 10), "a negative span");
    expect(!checks(R"({"questions": [{"type": 1, "span": [1, 2], "options": []}]})", 10), "no options");
    expect(!checks(R"({"questions": [{"type": 1, "span": [1, 2], "options": [[4, 3]]}]})", 10), "a reversed option");
    expect(!checks(R"({"questions": [{"type": 1, "span": [1, 11], "options": [[3, 4]]}]})", 10), "a span past the rows");
    expect(checks(R"({"questions": [{"type": 1, "span": [0, 10], "options": [[9, 10]]}]})", 10), "spans at both ends");

    ClefConfig c;
    const std::string cfg =
        R"({"dropout": 0.1, "feedforward": 4096, "heads": 16, "hidden_size": 2048, "layers": 4, "routing_layers": 2, "width": 1024})";
    expect(basalt::prefill::parse_clef_config(cfg.data(), cfg.size(), c, err), "the release config parses: " + err);
    expect(c.hidden == 2048 && c.width == 1024 && c.heads == 16 && c.feedforward == 4096 && c.routing_layers == 2 &&
               c.layers == 4,
           "the release config's values");
    const std::string odd = R"({"feedforward": 4096, "heads": 6, "hidden_size": 2048, "layers": 4, "routing_layers": 2, "width": 1024})";
    expect(!basalt::prefill::parse_clef_config(odd.data(), odd.size(), c, err), "width not a multiple of heads");
    const std::string missing = R"({"feedforward": 4096, "heads": 16, "layers": 4, "routing_layers": 2, "width": 1024})";
    expect(!basalt::prefill::parse_clef_config(missing.data(), missing.size(), c, err), "no hidden_size");
}

template <class T> bool read_file(const std::string& path, std::vector<T>& out, size_t count) {
    std::ifstream f(path, std::ios::binary);
    out.resize(count);
    return f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) (count * sizeof(T))) &&
           f.peek() == std::char_traits<char>::eof();
}

int parity_tests() {
    const char* dir = std::getenv("CLEF_DIR");
    const char* fix = std::getenv("CLEF_FIXTURES");
    int ndev = 0;
    if (dir == nullptr || fix == nullptr || cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("CLEF_DIR, CLEF_FIXTURES or a CUDA device missing: skipped\n");
        return 77;
    }
    std::string err;
    auto head = ClefHead::load(dir, 0, err);
    if (!head) {
        std::printf("FAIL: load: %s\n", err.c_str());
        return 1;
    }
    std::printf("head: %.1f MiB of weights, vocabulary %lld\n", (double) head->weight_bytes() / (1 << 20),
                (long long) head->vocab());
    const int64_t Dh = head->config().hidden;

    std::ifstream jf(std::string(fix) + "/fixtures.json", std::ios::binary);
    std::stringstream ss;
    ss << jf.rdbuf();
    const std::string text = ss.str();
    basalt::core::Json doc;
    if (!basalt::core::parse_json(text.data(), text.size(), doc, err) || doc.get("cases") == nullptr) {
        std::printf("FAIL: fixtures.json: %s\n", err.c_str());
        return 1;
    }
    cudaStream_t stream;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    std::printf("%5s %3s %4s %12s %7s %9s %9s %10s\n", "rows", "q", "opts", "max|diff|", "argmax", "mean ms", "min ms",
                "work MiB");
    const auto& cases = doc.get("cases")->items;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const basalt::core::Json& cs = cases[ci];
        const int64_t n = cs.get("n")->i64();
        ClefSpec spec;
        if (!basalt::prefill::clef_spec_from_json(cs, spec, err)) {
            std::printf("FAIL: case %zu: %s\n", ci, err.c_str());
            return 1;
        }
        std::vector<float> hid;
        std::vector<int32_t> ids;
        const std::string stem = std::string(fix) + "/case" + std::to_string(ci);
        if (!read_file(stem + ".hid.f32", hid, (size_t) (n * Dh)) || !read_file(stem + ".ids.i32", ids, (size_t) n)) {
            std::printf("FAIL: case %zu: %s.{hid.f32,ids.i32} are not %lld rows\n", ci, stem.c_str(), (long long) n);
            return 1;
        }
        float* dhid = nullptr;
        cudaMalloc(&dhid, hid.size() * 4);
        cudaMemcpy(dhid, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice);

        std::vector<std::vector<float>> logits;
        // the first run loads cuBLAS's kernels for this row count; it is checked, not timed
        const bool ok = head->run(stream, dhid, n, ids.data(), spec, logits, err);
        expect(ok, "case " + std::to_string(ci) + ": run: " + err);
        if (!ok) {
            cudaFree(dhid);
            continue;
        }
        const auto& want = cs.get("logits")->items;
        double worst = 0;
        int agree = 0;
        for (size_t q = 0; q < spec.questions.size(); ++q) {
            const auto& wq = want[q].items;
            expect(logits[q].size() == wq.size(), "case " + std::to_string(ci) + ": question " + std::to_string(q) +
                                                      ": option count");
            size_t best_got = 0, best_want = 0;
            for (size_t o = 0; o < wq.size() && o < logits[q].size(); ++o) {
                worst = std::max(worst, std::fabs((double) logits[q][o] - wq[o].num()));
                if (logits[q][o] > logits[q][best_got]) best_got = o;
                if (wq[o].num() > wq[best_want].num()) best_want = o;
            }
            agree += best_got == best_want;
        }
        float total = 0, best = 1e30f;
        for (int i = 0; i < kTimedRuns; ++i) {
            cudaEventRecord(t0, stream);
            head->run(stream, dhid, n, ids.data(), spec, logits, err);
            cudaEventRecord(t1, stream);
            cudaEventSynchronize(t1);
            float ms = 0;
            cudaEventElapsedTime(&ms, t0, t1);
            total += ms;
            best = std::min(best, ms);
        }
        const size_t work = head->workspace_bytes(n, (int64_t) spec.questions.size(), spec.option_count());
        std::printf("%5lld %3zu %4lld %12.3e %4d/%-2zu %9.3f %9.3f %10.1f\n", (long long) n, spec.questions.size(),
                    (long long) spec.option_count(), worst, agree, spec.questions.size(), total / kTimedRuns, best,
                    (double) work / (1 << 20));
        expect(worst < kTolerance, "case " + std::to_string(ci) + ": max |logit diff| " + std::to_string(worst));
        expect(agree == (int) spec.questions.size(), "case " + std::to_string(ci) + ": argmax agreement");

        // the same read in chunks through one reused buffer, as the prompt path hands them over
        {
            constexpr int64_t kChunk = 512;
            float* chunk = nullptr;
            cudaMalloc(&chunk, (size_t) (kChunk * Dh * 4));
            std::vector<std::vector<float>> chunked;
            bool cok = head->begin(stream, n, ids.data(), spec, err);
            for (int64_t r0 = 0; cok && r0 < n; r0 += kChunk) {
                const int64_t t = std::min(kChunk, n - r0);
                cudaMemcpyAsync(chunk, dhid + r0 * Dh, (size_t) (t * Dh * 4), cudaMemcpyDeviceToDevice, stream);
                cok = head->add_rows(stream, chunk, r0, t, err);
            }
            cok = cok && head->finish(stream, chunked, err);
            expect(cok, "case " + std::to_string(ci) + ": chunked: " + err);
            double cd = 0;
            for (size_t q = 0; cok && q < chunked.size(); ++q)
                for (size_t o = 0; o < chunked[q].size(); ++o)
                    cd = std::max(cd, std::fabs((double) chunked[q][o] - logits[q][o]));
            // only the memory products' row counts differ (cuBLAS may pick another kernel for them)
            expect(cd < 1e-3, "case " + std::to_string(ci) + ": chunked against whole: " + std::to_string(cd));
            cudaFree(chunk);
        }

        // refusals: a span past the rows, an option token outside the vocabulary, rows out of order or missing
        if (ci == 0) {
            ClefSpec bad = spec;
            bad.questions[0].options[0].end = (int32_t) n + 1;
            expect(!head->run(stream, dhid, n, ids.data(), bad, logits, err), "a span past the rows is refused");
            std::vector<int32_t> bad_ids = ids;
            bad_ids[(size_t) spec.questions[0].options[0].begin] = (int32_t) head->vocab();
            expect(!head->run(stream, dhid, n, bad_ids.data(), spec, logits, err) &&
                       err.find("vocabulary") != std::string::npos,
                   "an option token outside the vocabulary is refused: " + err);
            expect(head->begin(stream, n, ids.data(), spec, err) && !head->add_rows(stream, dhid, 1, n - 1, err),
                   "rows out of order are refused");
            expect(!head->finish(stream, logits, err), "a refused read is over");
            expect(head->begin(stream, n, ids.data(), spec, err) && head->add_rows(stream, dhid, 0, n - 1, err) &&
                       !head->finish(stream, logits, err),
                   "a read missing its last row is refused");
            expect(head->run(stream, dhid, n, ids.data(), spec, logits, err), "the head runs on after a refusal: " + err);
        }
        cudaFree(dhid);
    }
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaStreamDestroy(stream);
    return g_fail == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--spec") == 0) {
        spec_tests();
        if (g_fail == 0)
            std::printf("clef spec: ok\n");
        else
            std::printf("clef spec: %d failed\n", g_fail);
        return g_fail == 0 ? 0 : 1;
    }
    const int rc = parity_tests();
    if (rc == 0) std::printf("clef head: ok\n");
    return rc;
}