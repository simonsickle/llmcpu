// Test-only binary stream. The Python checker hashes each entire logit
// vector, compares every top token, and retains no generated text.
#include "llama.h"
#include "llama-vocab.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifndef LLMCPU_REFERENCE_ONLY
#include "llama-grammar.h"
#include "../src/desktop/structured.hpp"
#include "../src/desktop/rows.h"
#endif
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
constexpr int chunks[] = {1, 3, 4, 7, 8, 17, 32, 128, 256};

bool send(const void * data, size_t bytes) {
    return std::fwrite(data, 1, bytes, stdout) == bytes;
}

// Emit a length-delimited stream for hashing, then discard every piece.
// The load timer excludes this validation and the output pipe.
int check_vocab(const char * path) {
    auto options = llama_model_default_params();
    options.n_gpu_layers = 0;
    options.vocab_only = true;
    const auto start = std::chrono::steady_clock::now();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path, options), llama_model_free);
    if (!model) return 3;
    const auto loaded = std::chrono::steady_clock::now();
    const int64_t micros = std::chrono::duration_cast<std::chrono::microseconds>(loaded-start).count();
    const auto * vocab = llama_model_get_vocab(model.get());
    const auto merges = vocab->get_bpe_merges();
    const int n = llama_vocab_n_tokens(vocab);
    const int32_t header[] = {0x4c43564f, n, int32_t(merges.size())};
    if (!send(header, sizeof header) || !send(&micros, sizeof micros)) return 4;
    auto write = [](const std::string & text) {
        const uint32_t len = uint32_t(text.size());
        return send(&len, sizeof len) && send(text.data(), len);
    };
    for (int i = 0; i < n; ++i) {
        const auto & data = vocab->get_token_data(i);
        if (!write(data.text) || !write(vocab->token_to_piece(i)) ||
            !send(&data.attr, sizeof data.attr) || !send(&data.score, sizeof data.score)) return 5;
    }
    for (const auto & pair : merges) if (!write(pair)) return 6;
    return std::fflush(stdout) ? 7 : 0;
}

#ifndef LLMCPU_REFERENCE_ONLY
#include "grammar.inc"
#endif

// Preparation can request the head inputs for a fixed offline passage.
// This mode takes no user text. Only the checker contains this callback.
struct HeadSamples {
    int64_t width = 0;
    std::vector<float> data;
};

bool collect_samples(ggml_tensor * t, bool ask, void * opaque) {
    if (ask) return t->op == GGML_OP_MUL_MAT && t->src[0] && t->src[1] &&
        !std::strcmp(ggml_get_name(t->src[0]), "output.weight");
    auto & samples = *static_cast<HeadSamples *>(opaque);
    auto * x = t->src[1];
    const int64_t k = x->ne[0], n = x->ne[1];
    if (x->type != GGML_TYPE_F32 || !ggml_is_matrix(x) || !ggml_is_contiguous(x) ||
        k < 256 || k > 8192 || n < 1 || n > 256 || (samples.width && samples.width != k) ||
        samples.data.size()+k*n > size_t(k)*256) return false;
    samples.width = k;
    const size_t base = samples.data.size();
    samples.data.resize(base+k*n);
    ggml_backend_tensor_get(x,samples.data.data()+base,0,k*n*sizeof(float));
    return true;
}

constexpr const char * calibration_text =
    "The wooden clock above the workshop door loses three seconds a week. Its owner checks it on Fridays. "
    "Why does the pendulum move more slowly after a warm afternoon? Longer pendulums take longer to swing.\n"
    "A map key uses a dashed line for a walking path and blue shading for the marsh. Directions: "
    "Go north from the library, cross the park, then turn left at the yellow wall.\n"
    "def mean(xs):\n    if not xs:\n        return None\n    return sum(xs) / len(xs)\n"
    "The monthly totals are 41, 22 and 51. Their sum is 114 and their mean is 38. "
    "Over coffee, the two musicians worked on a new tune. The first four bars came quickly, "
    "but they spent an hour on the ending. What will they call the song?\n"
    "Un tren sale al amanecer. La ville est encore calme. Der Weg endet am Fluss.\n";

using Pool = std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)>;

Pool replay_pool(int threads, const char * mask, bool batch) {
    auto p = ggml_threadpool_params_default(threads);
    if (mask) {
        char * tail = nullptr;
        const auto bits = std::strtoull(mask, &tail, 0);
        if (!bits || !tail || *tail) return {nullptr, ggml_threadpool_free};
        for (int i=0; i<std::min(64, GGML_MAX_N_THREADS); ++i) p.cpumask[i] = (bits >> i) & 1;
    }
    p.poll = 0; // match the two-server neural predictor
    p.strict_cpu = batch && std::getenv("LLMCPU_REPLAY_STRICT");
    p.paused = !batch;
    return {ggml_threadpool_new(&p), ggml_threadpool_free};
}

int check(const char * path, int threads, int batch_threads, int verify, int prefix, int continuation,
          bool calibrate, bool replay) {
    auto model_options = llama_model_default_params();
    model_options.n_gpu_layers = 0;
    model_options.load_mode = LLAMA_LOAD_MODE_MMAP;
    model_options.lazy_mode = LLAMA_LAZY_MODE_AUTO;
    // Match --no-repack when checking the original, row-major GGUF layout.
    model_options.use_extra_bufts = !std::getenv("LLMCPU_CHECK_ROW_MAJOR");
    if (!model_options.use_extra_bufts) std::fprintf(stderr, "llmcpu checker repack disabled\n");
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path, model_options), llama_model_free);
    if (!model) return 3;
    auto params = llama_context_default_params();
    // Long prefixes exercise changes in the QSA pool set at 2,048
    // visible cells. Keep the original allocation for shorter probes.
    params.n_ctx = std::max(1024, prefix+continuation);
    params.n_batch = params.n_ubatch = continuation > 256 ? 512 : 256;
    params.n_threads = threads;
    params.n_threads_batch = batch_threads;
    HeadSamples samples;
    if (calibrate) {
        params.cb_eval = collect_samples;
        params.cb_eval_user_data = &samples;
    }
    if (verify) params.n_rs_seq = std::min(verify-1, 31);
    Pool decode_pool(nullptr, ggml_threadpool_free), batch_pool(nullptr, ggml_threadpool_free);
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), params), llama_free);
    if (!ctx) return 4;
    if (replay) {
        batch_pool = replay_pool(batch_threads, std::getenv("LLMCPU_REPLAY_BATCH_MASK"), true);
        decode_pool = replay_pool(threads, std::getenv("LLMCPU_REPLAY_MASK"), false);
        if (!batch_pool || !decode_pool) return 4;
        llama_attach_threadpool(ctx.get(), decode_pool.get(), batch_pool.get());
    }
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) return 5;
    std::string input =
        "How can a local database avoid rescanning an index? Look for repeat visits and verify the plan.\n"
        "def count(rows):\n    return sum(1 for row in rows if row['active'])\n"
        "Find the difference between the longest and shortest query in the following log.\n";
    for (int i=1; i<=(prefix ? std::max(192, (prefix+continuation)/4) : 64); ++i)
        input += "Query " + std::to_string(i) + " used " + std::to_string(47*i%101) + " milliseconds.\n";
    if (calibrate) input = calibration_text;
    const auto * vocab = llama_model_get_vocab(model.get());
    const int32_t width = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> ids(input.size()+16);
    int n;
    if (replay) {
        n = prefix+continuation;
        ids.resize(n);
        if (std::fread(ids.data(), sizeof(llama_token), n, stdin) != size_t(n) ||
                std::fgetc(stdin) != EOF || std::ferror(stdin)) return 6;
        for (auto id : ids) if (id < 0 || id >= width) return 6;
        std::fprintf(stderr, "llmcpu replay %d %d\n", prefix, continuation);
    } else {
        n = llama_tokenize(vocab, input.data(), int(input.size()), ids.data(), int(ids.size()), true, false);
    }
    std::vector<int> steps;
    if (calibrate) {
        if (n < 32) return 6;
        steps.push_back(std::min(n,192));
    } else if (verify) {
        // Explicit prefixes simulate normal prompt processing. Only the
        // last token per chunk produces logits and no prefix is timed
        // as part of verification. Preserve the original 96-row stream
        // for callers which don't specify a prefix.
        for (int left=prefix ? prefix : 32; left>0; left-=256)
            steps.push_back(std::min(256, left));
        for (int left=continuation; left>0; left-=verify) steps.push_back(std::min(verify, left));
    } else {
        for (int size : chunks) steps.push_back(size);
    }
    int32_t count = 0;
    for (int size : steps) count += size;
    if (n < count || width < 1) return 6;
    if (prefix && !send(ids.data(), prefix*sizeof(llama_token))) return 7;
    const int32_t header[] = {0x4c435055, width, count-prefix};
    if (!calibrate && !send(header, sizeof header)) return 7;
    const bool clock_groups = prefix && std::getenv("LLMCPU_CHECK_TIME");
    const bool warm_replay = replay && std::getenv("LLMCPU_REPLAY_WARM");
    // The checker normally launches once per width. With just one wide
    // group, faulting in every newly selected expert can dominate the
    // entire interval. Visit the same graph and weights, then discard the
    // sequence, including the prompt. Never emit scores from the warm-up.
    auto fill_batch = [&](int position, int length) {
        llama_batch_ext_clear(batch.get());
        for (int i=0; i<length; ++i) {
            const int index = llama_batch_ext_add_token(batch.get(), 0, ids[position+i]);
            const llama_pos pos = position+i;
            if (index != i || !llama_batch_ext_set_pos(batch.get(), index, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), index, position >= prefix || i == length-1)) return 8;
        }
        return 0;
    };
    if (warm_replay) {
        int pos = 0;
        for (int length : steps) {
            if (fill_batch(pos, length)) return 8;
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) return 9;
            pos += length;
        }
        llama_synchronize(ctx.get());
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        std::fprintf(stderr, "llmcpu replay warm %d %d\n", prefix, continuation);
    }
    int position = 0;
    for (int length : steps) {
        if (fill_batch(position, length)) return 8;
        const auto begin = std::chrono::steady_clock::now();
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) return 9;
        if (calibrate) {
            llama_synchronize(ctx.get());
            const int32_t info[] = {0x4c435343, int32_t(samples.width), length};
            if (samples.width < 1 || samples.data.size() != size_t(samples.width)*length) return 14;
            if (!send(info, sizeof info) || !send(samples.data.data(),samples.data.size()*sizeof(float))) return 15;
            return std::fflush(stdout) ? 16 : 0;
        }
        if (clock_groups && position >= prefix) {
            llama_synchronize(ctx.get());
            const auto us = std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin);
            std::fprintf(stderr, "llmcpu verification group %d %d %.3f\n", position, length, us.count());
        }
        for (int i=0; position >= prefix && i<length; ++i) {
            const auto * row = llama_get_logits_ith(ctx.get(), i);
            if (!row) return 10;
            int32_t top = 0;
            for (int j=0; j<width; ++j) {
                if (!std::isfinite(row[j])) return 11;
                if (row[j] > row[top]) top = j;
            }
            const int32_t meta[] = {ids[position+i], top};
            if (!send(meta, sizeof meta) || !send(row, width*sizeof(float))) return 12;
        }
        position += length;
    }
    return std::fflush(stdout) ? 13 : 0;
}
} // namespace

int main(int argc, char ** argv) {
    const bool replay = argc == 8 && !std::strcmp(argv[7], "--replay");
    const bool calibrate = argc == 5 && !std::strcmp(argv[4], "--screen-basis");
    const bool grammar = argc == 3 && !std::strcmp(argv[2],"--grammar");
    const bool vocab = grammar || (argc == 3 && !std::strcmp(argv[2], "--vocab"));
    if (argc != 4 && argc != 5 && argc != 6 && argc != 7 && !vocab && !replay) {
        std::fprintf(stderr, "usage: check-desktop-logits MODEL.gguf (THREADS BATCH_THREADS [VERIFY_WIDTH [PREFIX [CONTINUATION [--replay]]] | --screen-basis] | --vocab | --grammar)\n");
        return 2;
    }
#ifdef _WIN32
    if (_setmode(_fileno(stdout), _O_BINARY) == -1) return 2;
    if (replay && _setmode(_fileno(stdin), _O_BINARY) == -1) return 2;
#endif
    const int threads = vocab ? 1 : std::atoi(argv[2]);
    const int batch = vocab ? 1 : std::atoi(argv[3]);
    const int verify = argc >= 5 && !calibrate ? std::atoi(argv[4]) : 0;
    const int prefix = argc >= 6 ? std::atoi(argv[5]) : 0;
    const int continuation = argc >= 7 ? std::atoi(argv[6]) : 64;
    if (continuation < 1 || continuation > 512 || (argc >= 5 && !calibrate && (verify < 1 || verify > continuation)) ||
        (argc >= 6 && (prefix < 1 || prefix > 8192-continuation))) return 2;
    if (threads < 1 || threads > 256 || batch < 1 || batch > 256) return 2;
    llama_backend_init();
    ggml_backend_load_all();
#ifdef LLMCPU_REFERENCE_ONLY
    std::fprintf(stderr,"llmcpu checker upstream b13171\n");
    const int code = grammar ? 2 :
#else
    const int code = grammar ? check_grammar(argv[1]) :
#endif
        vocab ? check_vocab(argv[1]) : check(argv[1], threads, batch, verify, prefix, continuation, calibrate, replay);
    llama_backend_free();
    return code;
}
