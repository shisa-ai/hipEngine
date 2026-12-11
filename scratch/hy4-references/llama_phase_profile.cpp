// Diagnostic driver for the pinned llama.cpp Hy4 library, not a serving benchmark.
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

extern "C" int roctxRangePushA(const char *);
extern "C" int roctxRangePop();

using Clock = std::chrono::steady_clock;

void check(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

struct Phase {
    explicit Phase(const char * name) {
        check(roctxRangePushA(name) >= 0, "cannot start profiling range");
        start = Clock::now();
    }
    ~Phase() { roctxRangePop(); }
    int64_t elapsed_ns() const {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    }
    Clock::time_point start;
};

struct Batch {
    explicit Batch(int width) : value(llama_batch_init(width, 0, 1)) {}
    ~Batch() { llama_batch_free(value); }
    llama_batch value;
};

int main(int argc, char ** argv) try {
    check(argc == 5, "usage: llama-phase-profile MODEL TOKENS WIDTH OUTPUT");
    const int width = std::stoi(argv[3]);
    check(width == 32 || width == 512, "expected width 32 or 512");
    std::ifstream input(argv[2]);
    std::vector<llama_token> tokens(512);
    for (auto & token : tokens) check(bool(input >> token), "missing prompt token");
    int extra;
    check(!(input >> extra) && input.eof(), "unexpected prompt data");

    llama_backend_init();
    struct BackendGuard { ~BackendGuard() { llama_backend_free(); } } backend;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.load_mtp = false;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    check(bool(model), "could not load Hy4 model");
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = cp.n_ubatch = width;
    cp.n_threads = cp.n_threads_batch = 16;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    check(bool(ctx), "could not initialize Hy4 context");
    check(llama_n_batch(ctx.get()) == width && llama_n_ubatch(ctx.get()) == width, "unexpected batch geometry");
    const auto vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    Batch owner(width);
    auto & batch = owner.value;

    auto decode = [&](const llama_token * ids, int pos, int count, bool last_logits) {
        batch.n_tokens = count;
        for (int i = 0; i < count; ++i) {
            batch.token[i] = ids[i];
            batch.pos[i] = pos + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = last_logits && i == count - 1;
        }
        check(llama_decode(ctx.get(), batch) == 0, "llama_decode failed");
    };
    auto greedy = [&]() -> llama_token {
        const auto * logits = llama_get_logits_ith(ctx.get(), -1);
        check(logits != nullptr, "missing logits");
        return std::max_element(logits, logits + vocab) - logits;
    };
    auto prefill = [&]() {
        for (int pos = 0; pos < int(tokens.size()); pos += width) {
            const int count = std::min(width, int(tokens.size()) - pos);
            decode(tokens.data() + pos, pos, count, pos + count == int(tokens.size()));
        }
        return greedy();
    };
    auto first = prefill();
    decode(&first, int(tokens.size()), 1, true);
    (void) greedy();
    llama_synchronize(ctx.get());
    llama_memory_clear(llama_get_memory(ctx.get()), false);
    llama_synchronize(ctx.get());

    std::vector<llama_token> output;
    output.reserve(9);
    int64_t prefill_ns, decode_ns;
    {
        Phase phase("prefill");
        output.push_back(prefill());
        llama_synchronize(ctx.get());
        prefill_ns = phase.elapsed_ns();
    }
    {
        Phase phase("decode");
        for (int i = 0; i < 8; ++i) {
            decode(&output.back(), int(tokens.size()) + i, 1, true);
            output.push_back(greedy());
        }
        llama_synchronize(ctx.get());
        decode_ns = phase.elapsed_ns();
    }
    std::ofstream out(argv[4]);
    out << "{\"case\":\"general_en_plan-p512\",\"prompt_tokens\":512,\"batch_width\":" << width
        << ",\"decode_transitions\":8,\"wall_ns\":{\"prefill\":" << prefill_ns
        << ",\"decode\":" << decode_ns << "},\"output_ids\":[";
    for (size_t i = 0; i < output.size(); ++i) out << (i ? "," : "") << output[i];
    out << "]}\n";
    check(bool(out), "could not write profiling result");
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
