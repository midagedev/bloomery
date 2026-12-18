// tokbench-llama — the rows of `bloomery-tokbench`, run through llama.cpp's own tokenizer, so the
// two tables compare on one text and one set of ids can be checked against the other.
//
//   g++ -O2 -std=c++17 -I$LLAMA/include -I$LLAMA/ggml/include tokbench-llama.cpp \
//       -L$LLAMA/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin -o tokbench-llama
//   tokbench-llama -m <gguf> -f <docs> [--rows N] [--reps R] [--threads T] [--depths 4096,65536]
//                  [--ids-out FILE] [--no-parse-special]
//
// Run it with CUDA_VISIBLE_DEVICES= so that loading the library opens no card.
// The documents are NUL-separated, as `tools/tokbench-corpus.py` writes them. The call is the
// server's, `llama_tokenize(vocab, text, len, ids, max, add_special=false, parse_special=true)`.
// The output lines are `bloomery-tokbench`'s.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "llama.h"

using Clock = std::chrono::steady_clock;
using Doc = std::pair<const char *, size_t>;

static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

static size_t encode_len(const llama_vocab *vocab, const char *p, size_t n, bool parse_special,
                         std::vector<llama_token> &ids) {
    ids.resize(n + 16);
    int32_t k = llama_tokenize(vocab, p, (int32_t) n, ids.data(), (int32_t) ids.size(), false, parse_special);
    if (k < 0) {
        ids.resize((size_t) -k);
        k = llama_tokenize(vocab, p, (int32_t) n, ids.data(), (int32_t) ids.size(), false, parse_special);
    }
    if (k < 0) {
        std::fprintf(stderr, "tokbench-llama: llama_tokenize failed (%d)\n", k);
        std::exit(1);
    }
    ids.resize((size_t) k);
    return (size_t) k;
}

static size_t pass(const llama_vocab *vocab, const std::vector<Doc> &docs, int threads, bool parse_special) {
    std::vector<size_t> counts(threads, 0);
    std::vector<std::thread> workers;
    for (int k = 0; k < threads; k++) {
        workers.emplace_back([&, k] {
            std::vector<llama_token> ids;
            for (size_t i = (size_t) k; i < docs.size(); i += (size_t) threads) {
                counts[k] += encode_len(vocab, docs[i].first, docs[i].second, parse_special, ids);
            }
        });
    }
    for (auto &w : workers) w.join();
    size_t total = 0;
    for (size_t c : counts) total += c;
    return total;
}

int main(int argc, char **argv) {
    std::string model, file, ids_out;
    size_t rows = SIZE_MAX;
    int reps = 3, threads = 1;
    bool parse_special = true;
    std::vector<size_t> depths;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s requires an argument\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "-m") model = next();
        else if (a == "-f") file = next();
        else if (a == "--rows") rows = std::stoul(next());
        else if (a == "--reps") reps = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--ids-out") ids_out = next();
        else if (a == "--no-parse-special") parse_special = false;
        else if (a == "--depths") {
            std::string s = next();
            size_t at = 0;
            while (at < s.size()) {
                size_t c = s.find(',', at);
                depths.push_back(std::stoul(s.substr(at, c == std::string::npos ? c : c - at)));
                if (c == std::string::npos) break;
                at = c + 1;
            }
        } else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (model.empty() || file.empty()) { std::fprintf(stderr, "must specify -m and -f\n"); return 2; }

    std::ifstream in(file, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<Doc> docs;
    size_t total = 0;
    for (size_t at = 0; at < bytes.size() && docs.size() < rows;) {
        size_t end = bytes.find('\0', at);
        if (end == std::string::npos) end = bytes.size();
        if (end > at) { docs.emplace_back(bytes.data() + at, end - at); total += end - at; }
        at = end + 1;
    }
    if (docs.empty()) { std::fprintf(stderr, "%s holds no document\n", file.c_str()); return 1; }

    // The library logs the whole header and looks for a card; the rows need neither.
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto t = Clock::now();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model *m = llama_model_load_from_file(model.c_str(), mp);
    if (!m) { std::fprintf(stderr, "cannot load %s\n", model.c_str()); return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(m);
    std::printf("load_ms=%.1f\n", ms_since(t));
    std::printf("corpus docs=%zu bytes=%zu\n", docs.size(), total);

    std::vector<llama_token> ids;
    t = Clock::now();
    size_t first = encode_len(vocab, docs[0].first, docs[0].second, parse_special, ids);
    std::printf("first_call_us=%.0f doc_bytes=%zu tokens=%zu\n", ms_since(t) * 1e3, docs[0].second, first);

    for (int rep = 0; rep <= reps; rep++) {
        t = Clock::now();
        size_t tokens = pass(vocab, docs, threads, parse_special);
        double ms = ms_since(t);
        std::printf("pass=%s threads=%d ms=%.2f tokens=%zu mtok_s=%.3f mb_s=%.3f\n", rep == 0 ? "cold" : "warm",
                    threads, ms, tokens, tokens / ms / 1e3, total / ms / 1e3);
    }

    for (size_t target : depths) {
        std::string text;
        size_t tokens = 0;
        bool reached = false;
        for (auto &d : docs) {
            if (!text.empty()) text += "\n\n";
            text.append(d.first, d.second);
            tokens += encode_len(vocab, d.first, d.second, parse_special, ids);
            if (tokens >= target) { reached = true; break; }
        }
        if (!reached) { std::printf("depth=%zu unreachable: the corpus holds fewer tokens\n", target); continue; }
        double cold = 0, warm = 1e30;
        size_t n = 0;
        for (int rep = 0; rep <= reps; rep++) {
            t = Clock::now();
            n = encode_len(vocab, text.data(), text.size(), parse_special, ids);
            double ms = ms_since(t);
            if (rep == 0) cold = ms; else if (ms < warm) warm = ms;
        }
        std::printf("depth=%zu bytes=%zu tokens=%zu cold_ms=%.2f warm_min_ms=%.2f warm_mb_s=%.3f\n", target,
                    text.size(), n, cold, warm, text.size() / warm / 1e3);
    }

    if (!ids_out.empty()) {
        std::ofstream out(ids_out, std::ios::binary);
        for (auto &d : docs) {
            encode_len(vocab, d.first, d.second, parse_special, ids);
            uint32_t count = (uint32_t) ids.size();
            out.write((const char *) &count, 4);
            for (llama_token id : ids) { uint32_t u = (uint32_t) id; out.write((const char *) &u, 4); }
        }
    }
    llama_model_free(m);
    return 0;
}
