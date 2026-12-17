#include "../nano.hpp"
#include <llama.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;

static int32_t argmax(span<const float> logits) {
    return int32_t(max_element(logits.begin(), logits.end()) - logits.begin());
}

static double ms_since(Clock::time_point t0) {
    return chrono::duration<double, milli>(Clock::now() - t0).count();
}

int main(int argc, char **argv) try {
    if (argc != 3) {
        cerr << "usage: probe-mtp <trunk.gguf> <mtp.gguf>\n";
        return 2;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) throw runtime_error("Failed to load vocab");
    auto *vocab = llama_model_get_vocab(model);

    string prompt =
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]"
        "[INST]Write a concise Python function merge_sort(arr) that sorts a list in ascending order using merge sort, with no markdown.[/INST]";
    vector<int32_t> prompt_ids(512);
    int n = llama_tokenize(vocab, prompt.data(), prompt.size(), prompt_ids.data(), prompt_ids.size(), false, true);
    if (n <= 0) throw runtime_error("tokenize failed");
    prompt_ids.resize(n);
    cerr << "Prompt tokens: " << n << "\n";

    nano::Engine eng(argv[1], 4096, argv[2]);
    const int gen_target = 80;

    // 1. Trunk-only greedy baseline (using step() one token at a time)
    eng.step(prompt_ids);
    vector<int32_t> ref_tokens;
    auto t_base = Clock::now();
    for (int i = 0; i < gen_target; i++) {
        int32_t tok = argmax(eng.logits());
        ref_tokens.push_back(tok);
        if (llama_vocab_is_eog(vocab, tok)) break;
        eng.step({&tok, 1});
    }
    double base_ms = ms_since(t_base);
    cerr << "Baseline trunk-only: " << ref_tokens.size() << " tokens in " << base_ms
         << " ms (" << (ref_tokens.size() * 1000.0 / base_ms) << " tok/s)\n";

    // 2. Explicit GDP rollback verification across ALL acceptance lengths commit(1..4)
    for (size_t accept_count = 1; accept_count <= nano::max_draft + 1; accept_count++) {
        eng.reset();
        eng.step(prompt_ids);
        int32_t t0 = argmax(eng.logits());
        if (t0 != ref_tokens[0]) throw runtime_error("t0 mismatch after reset");
        eng.mtp_start(t0);

        // Place valid reference tokens in slots 0..accept_count-1 and deliberately
        // bogus tokens in any remaining slots accept_count..3 so verify() runs all 4
        // tokens and commit(accept_count) must rewind GDP + conv state cleanly.
        array<int32_t, nano::max_draft + 1> batch{};
        for (size_t j = 0; j < batch.size(); j++) {
            batch[j] = (j < accept_count) ? ref_tokens[j] : int32_t(42 + j);
        }
        eng.verify(batch);
        for (size_t j = 0; j < accept_count; j++) {
            if (argmax(eng.verify_logits(j)) != ref_tokens[j + 1]) {
                throw runtime_error("verify row mismatch for accept_count=" + to_string(accept_count) +
                                    " row=" + to_string(j));
            }
        }
        eng.commit(accept_count);
        if (eng.position() != size_t(n) + accept_count) {
            throw runtime_error("position mismatch after commit(" + to_string(accept_count) + ")");
        }
        if (argmax(eng.logits()) != ref_tokens[accept_count]) {
            throw runtime_error("post-commit logits mismatch for commit(" + to_string(accept_count) + ")");
        }
        // Advance two more single tokens via step() to prove committed GDP & conv state
        // matches the trunk-only trajectory (no lingering corruption from rejected tokens).
        for (size_t s = 0; s < 2; s++) {
            int32_t tok = ref_tokens[accept_count + s];
            eng.step({&tok, 1});
            if (argmax(eng.logits()) != ref_tokens[accept_count + s + 1]) {
                throw runtime_error("post-rollback step mismatch for commit(" + to_string(accept_count) +
                                    ") step=" + to_string(s));
            }
        }
        cerr << "Rollback commit(" << accept_count << ") PASSED (post-commit + 2 steps exact)\n";
    }

    // 3. Full MTP depth-3 speculative greedy decode
    eng.reset();
    eng.step(prompt_ids);
    vector<int32_t> mtp_tokens;
    size_t total_drafted = 0, total_accepted = 0, rounds = 0;
    double ms_draft = 0, ms_verify = 0, ms_commit = 0;
    auto t_mtp = Clock::now();

    while (mtp_tokens.size() < ref_tokens.size()) {
        int32_t t0 = argmax(eng.logits());
        mtp_tokens.push_back(t0);
        if (llama_vocab_is_eog(vocab, t0) || mtp_tokens.size() >= ref_tokens.size()) {
            eng.step({&t0, 1});
            break;
        }
        size_t rem = ref_tokens.size() - mtp_tokens.size();
        size_t d_count = min<size_t>(nano::max_draft, rem);

        auto td = Clock::now();
        int32_t cand[4];
        cand[0] = t0;
        cand[1] = argmax(eng.mtp_start(t0));
        for (size_t k = 1; k < d_count; k++) {
            cand[k + 1] = argmax(eng.mtp_next(cand[k]));
        }
        ms_draft += ms_since(td);

        auto tv = Clock::now();
        eng.verify(span<const int32_t>(cand, d_count + 1));
        ms_verify += ms_since(tv);

        size_t accepted = 0;
        for (size_t k = 0; k < d_count; k++) {
            int32_t target = argmax(eng.verify_logits(k));
            if (target == cand[k + 1]) {
                accepted++;
                mtp_tokens.push_back(target);
                if (llama_vocab_is_eog(vocab, target)) break;
            } else {
                break;
            }
        }
        total_drafted += d_count;
        total_accepted += accepted;
        rounds++;

        auto tc = Clock::now();
        eng.commit(accepted + 1);
        ms_commit += ms_since(tc);

        if (llama_vocab_is_eog(vocab, mtp_tokens.back())) break;
    }
    double mtp_ms = ms_since(t_mtp);

    // 4. Verify token-for-token exact match with baseline
    size_t mismatches = 0;
    for (size_t i = 0; i < min(ref_tokens.size(), mtp_tokens.size()); i++) {
        if (ref_tokens[i] != mtp_tokens[i]) {
            if (mismatches < 5)
                cerr << "MISMATCH at token " << i << ": ref=" << ref_tokens[i] << " mtp=" << mtp_tokens[i] << "\n";
            mismatches++;
        }
    }
    cerr << "MTP depth-3: " << mtp_tokens.size() << " tokens in " << mtp_ms << " ms ("
         << (mtp_tokens.size() * 1000.0 / mtp_ms) << " tok/s)\n";
    cerr << "  rounds=" << rounds << " drafted=" << total_drafted
         << " accepted=" << total_accepted
         << " accept_rate=" << (total_drafted ? 100.0 * total_accepted / total_drafted : 0.0) << "%"
         << " tokens/round=" << (rounds ? double(mtp_tokens.size()) / rounds : 0.0) << "\n";
    cerr << "  avg/round: draft=" << (ms_draft / rounds) << "ms verify=" << (ms_verify / rounds)
         << "ms commit=" << (ms_commit / rounds) << "ms\n";
    cerr << "  exact greedy token match vs baseline: "
         << (mismatches == 0 && ref_tokens.size() == mtp_tokens.size() ? "PASS" : "FAIL")
         << " (mismatches=" << mismatches << ")\n";

    // 5. Snapshot save/load test with MTP enabled
    vector<byte> snap(eng.state_bytes());
    eng.save(snap);
    size_t pos = eng.position();
    int32_t next_tok = argmax(eng.logits());
    auto d1_before = argmax(eng.mtp_start(next_tok));
    eng.load(snap, pos);
    auto d1_after = argmax(eng.mtp_start(next_tok));
    if (d1_before != d1_after) throw runtime_error("MTP snapshot replay mismatch");
    cerr << "MTP snapshot save/load replay PASSED\n";

    llama_model_free(model);
    return (mismatches == 0 && ref_tokens.size() == mtp_tokens.size()) ? 0 : 1;
} catch (const exception &e) {
    cerr << "ERROR: " << e.what() << "\n";
    return 1;
}
