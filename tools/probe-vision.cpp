#include "../nano.hpp"
#include <llama.h>
#include <mtmd.h>
#include <mtmd-helper.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

static int32_t argmax(std::span<const float> logits) {
    return int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

static std::vector<int32_t> tok(const llama_vocab *vocab, const std::string &s, bool special) {
    std::vector<int32_t> ids(s.size() + 8);
    int n = llama_tokenize(vocab, s.data(), s.size(), ids.data(), ids.size(), false, special);
    if (n < 0) throw std::runtime_error("tokenize failed");
    ids.resize(n);
    return ids;
}

static std::string detok(const llama_vocab *vocab, std::span<const int32_t> ids) {
    std::string out;
    char buf[4096];
    for (int32_t id : ids) {
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (n > 0) out.append(buf, n);
    }
    return out;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        std::cerr << "Usage: probe-vision <model.gguf> <mmproj.gguf> <mtp.gguf> <image.png> [n_gen]\n";
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string mmproj_path = argv[2];
    const std::string mtp_path = argv[3];
    const std::string img_path = argv[4];
    const int n_gen = argc > 5 ? std::atoi(argv[5]) : 48;

    auto t0 = std::chrono::steady_clock::now();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> vmodel(
        llama_model_load_from_file(model_path.c_str(), mp), llama_model_free);
    if (!vmodel) { std::cerr << "Failed to load vocab model\n"; return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(vmodel.get());

    auto vp = mtmd_context_params_default();
    vp.use_gpu = true;
    vp.warmup = false;
    vp.print_timings = false;
    vp.n_threads = 4;
    vp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> vision(
        mtmd_init_from_file(mmproj_path.c_str(), vmodel.get(), vp), mtmd_free);
    if (!vision || !mtmd_support_vision(vision.get())) {
        std::cerr << "Failed to init mtmd vision\n";
        return 1;
    }

    auto opt = mtmd_helper_init_opt_default();
    auto wrapped = mtmd_helper_bitmap_init_from_file(vision.get(), img_path.c_str(), false, opt);
    if (!wrapped.bitmap) { std::cerr << "Failed to load image\n"; return 1; }
    std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bm(wrapped.bitmap, mtmd_bitmap_free);
    std::cout << "Image: " << mtmd_bitmap_get_nx(bm.get()) << "x" << mtmd_bitmap_get_ny(bm.get())
              << " sha256=" << mtmd_bitmap_get_id(bm.get()) << "\n";

    mtmd_input_part part{};
    part.bitmap = bm.get();
    const mtmd_input_part *parts[1] = {&part};
    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
        mtmd_input_chunks_init(), mtmd_input_chunks_free);
    if (mtmd_tokenize_from_parts(vision.get(), chunks.get(), parts, 1, false) != 0) {
        std::cerr << "mtmd_tokenize_from_parts failed\n";
        return 1;
    }

    std::vector<float> img_embd;
    size_t n_img_tokens = 0;
    std::vector<int32_t> img_trail;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
        const auto *ch = mtmd_input_chunks_get(chunks.get(), i);
        auto ty = mtmd_input_chunk_get_type(ch);
        if (ty == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            n_img_tokens = mtmd_input_chunk_get_n_tokens(ch);
            auto te0 = std::chrono::steady_clock::now();
            if (mtmd_encode_chunk(vision.get(), ch) != 0) {
                std::cerr << "mtmd_encode_chunk failed\n";
                return 1;
            }
            auto te1 = std::chrono::steady_clock::now();
            double enc_ms = std::chrono::duration<double, std::milli>(te1 - te0).count();
            const float *out = mtmd_get_output_embd(vision.get());
            img_embd.assign(out, out + n_img_tokens * nano::hidden_dim);
            std::cout << "Encoded " << n_img_tokens << " image tokens in " << enc_ms << " ms\n";
        } else if (ty == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t nt = 0;
            const auto *t = mtmd_input_chunk_get_tokens_text(ch, &nt);
            img_trail.insert(img_trail.end(), t, t + nt);
        }
    }
    std::cout << "Trailing tokens after image chunk (" << img_trail.size() << "):";
    for (auto id : img_trail) std::cout << " " << id;
    std::cout << "\n";

    std::vector<int32_t> prefix;
    auto push = [&](const std::string &s, bool sp) {
        auto v = tok(vocab, s, sp);
        prefix.insert(prefix.end(), v.begin(), v.end());
    };
    push("<s>[MODEL_SETTINGS]", true);
    push("{\"reasoning_effort\": \"low\"}", false);
    push("[/MODEL_SETTINGS][INST]", true);

    std::vector<int32_t> suffix = img_trail;
    auto q = tok(vocab, "What are the three decode throughput numbers (in tok/s) shown on the right side of this chart? Be concise.", false);
    suffix.insert(suffix.end(), q.begin(), q.end());
    auto end_inst = tok(vocab, "[/INST]", true);
    suffix.insert(suffix.end(), end_inst.begin(), end_inst.end());

    auto prefill_engine = [&](nano::Engine &eng) {
        eng.reset();
        for (size_t off = 0; off < prefix.size(); off += nano::batch_size) {
            size_t n = std::min(size_t(nano::batch_size), prefix.size() - off);
            eng.step(std::span<const int32_t>(prefix.data() + off, n));
        }
        for (size_t off = 0; off < n_img_tokens; off += nano::batch_size) {
            size_t n = std::min(size_t(nano::batch_size), n_img_tokens - off);
            eng.step_embd(std::span<const float>(img_embd.data() + off * nano::hidden_dim, n * nano::hidden_dim));
        }
        for (size_t off = 0; off < suffix.size(); off += nano::batch_size) {
            size_t n = std::min(size_t(nano::batch_size), suffix.size() - off);
            eng.step(std::span<const int32_t>(suffix.data() + off, n));
        }
    };

    // 1. Trunk-only baseline
    std::vector<float> base_logits;
    std::vector<int32_t> base_tokens;
    {
        nano::Engine eng(model_path, 8192);
        auto tp0 = std::chrono::steady_clock::now();
        prefill_engine(eng);
        auto tp1 = std::chrono::steady_clock::now();
        base_logits.assign(eng.logits().begin(), eng.logits().end());
        auto tg0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n_gen; ++i) {
            int32_t next = argmax(eng.logits());
            base_tokens.push_back(next);
            if (llama_vocab_is_eog(vocab, next)) break;
            eng.step({&next, 1});
        }
        auto tg1 = std::chrono::steady_clock::now();
        double pp_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        double tg_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
        std::cout << "Trunk-only: prefill " << eng.position() - base_tokens.size() + 1 << " toks in " << pp_ms
                  << " ms, gen " << base_tokens.size() << " toks in " << tg_ms << " ms ("
                  << (base_tokens.size() * 1000.0 / tg_ms) << " tok/s)\n";
        std::cout << "Trunk text: " << detok(vocab, base_tokens) << "\n";
    }

    // 2. MTP depth-3 greedy verification after vision prefill
    {
        nano::Engine eng(model_path, 8192, mtp_path);
        auto tp0 = std::chrono::steady_clock::now();
        prefill_engine(eng);
        auto tp1 = std::chrono::steady_clock::now();
        // Verify initial post-image logits match trunk-only bitwise
        float max_diff = 0.0f;
        auto l = eng.logits();
        for (size_t i = 0; i < l.size(); ++i) max_diff = std::max(max_diff, std::fabs(l[i] - base_logits[i]));
        std::cout << "Post-image prefill logits max_diff (MTP vs trunk-only): " << max_diff << "\n";

        std::vector<int32_t> mtp_tokens;
        int rounds = 0, drafted = 0, accepted_total = 0;
        auto tg0 = std::chrono::steady_clock::now();
        while (int(mtp_tokens.size()) < n_gen) {
            int32_t t0_tok = argmax(eng.logits());
            mtp_tokens.push_back(t0_tok);
            if (llama_vocab_is_eog(vocab, t0_tok) || int(mtp_tokens.size()) >= n_gen) break;
            int d_count = std::min<int>(nano::max_draft, n_gen - int(mtp_tokens.size()));
            int32_t cand[nano::max_draft + 1];
            cand[0] = t0_tok;
            cand[1] = argmax(eng.mtp_start(cand[0]));
            for (int k = 1; k < d_count; ++k) cand[k + 1] = argmax(eng.mtp_next(cand[k]));
            eng.verify(std::span<const int32_t>(cand, d_count + 1));
            int acc = 0;
            bool hit_eog = false;
            for (int k = 0; k < d_count; ++k) {
                int32_t target = argmax(eng.verify_logits(k));
                if (target != cand[k + 1]) break;
                mtp_tokens.push_back(target);
                if (llama_vocab_is_eog(vocab, target)) { hit_eog = true; break; }
                acc++;
            }
            eng.commit(acc + 1);
            rounds++;
            drafted += d_count;
            accepted_total += acc;
            if (hit_eog) break;
        }
        auto tg1 = std::chrono::steady_clock::now();
        double pp_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        double tg_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
        int mismatches = 0;
        size_t cmp_len = std::min(base_tokens.size(), mtp_tokens.size());
        for (size_t i = 0; i < cmp_len; ++i) if (base_tokens[i] != mtp_tokens[i]) mismatches++;
        if (base_tokens.size() != mtp_tokens.size()) mismatches += int(std::abs(int(base_tokens.size()) - int(mtp_tokens.size())));
        std::cout << "MTP-3 vision: prefill " << pp_ms << " ms, gen " << mtp_tokens.size() << " toks in " << tg_ms
                  << " ms (" << (mtp_tokens.size() * 1000.0 / tg_ms) << " tok/s), accept="
                  << accepted_total << "/" << drafted << " (" << (100.0 * accepted_total / std::max(1, drafted))
                  << "%), greedy match vs trunk: " << (mismatches == 0 ? "PASS" : "FAIL")
                  << " (mismatches=" << mismatches << ")\n";
        if (mismatches != 0) return 1;
    }

    // 3. Compare post-image logits against llama.cpp HIP reference
    {
        auto rmp = llama_model_default_params();
        rmp.n_gpu_layers = 999;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> rmodel(
            llama_model_load_from_file(model_path.c_str(), rmp), llama_model_free);
        auto cp = llama_context_default_params();
        cp.n_ctx = 8192;
        cp.n_batch = 256;
        cp.n_ubatch = 256;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        std::unique_ptr<llama_context, decltype(&llama_free)> rctx(
            llama_init_from_model(rmodel.get(), cp), llama_free);
        int pos = 0;
        auto eval_ids = [&](const std::vector<int32_t> &ids, bool last_logits) {
            for (size_t off = 0; off < ids.size(); off += 256) {
                int n = int(std::min<size_t>(256, ids.size() - off));
                llama_batch b = llama_batch_init(n, 0, 1);
                for (int i = 0; i < n; ++i) {
                    b.token[i] = ids[off + i];
                    b.pos[i] = pos++;
                    b.n_seq_id[i] = 1;
                    b.seq_id[i][0] = 0;
                    b.logits[i] = (last_logits && off + size_t(i) + 1 == ids.size()) ? 1 : 0;
                }
                b.n_tokens = n;
                if (llama_decode(rctx.get(), b) != 0) throw std::runtime_error("llama_decode ids failed");
                llama_batch_free(b);
            }
        };
        auto eval_embd = [&](const std::vector<float> &embd, size_t count) {
            for (size_t off = 0; off < count; off += 256) {
                int n = int(std::min<size_t>(256, count - off));
                llama_batch b = llama_batch_init(n, int(nano::hidden_dim), 1);
                std::memcpy(b.embd, embd.data() + off * nano::hidden_dim, size_t(n) * nano::hidden_dim * sizeof(float));
                for (int i = 0; i < n; ++i) {
                    b.pos[i] = pos++;
                    b.n_seq_id[i] = 1;
                    b.seq_id[i][0] = 0;
                    b.logits[i] = 0;
                }
                b.n_tokens = n;
                if (llama_decode(rctx.get(), b) != 0) throw std::runtime_error("llama_decode embd failed");
                llama_batch_free(b);
            }
        };
        eval_ids(prefix, false);
        eval_embd(img_embd, n_img_tokens);
        eval_ids(suffix, true);
        const float *ref = llama_get_logits_ith(rctx.get(), -1);
        double dot = 0, na = 0, nb = 0;
        float max_abs = 0;
        for (size_t i = 0; i < nano::vocab_size; ++i) {
            double a = base_logits[i], b = ref[i];
            dot += a * b; na += a * a; nb += b * b;
            max_abs = std::max(max_abs, float(std::fabs(a - b)));
        }
        double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
        int32_t ref_top = int32_t(std::max_element(ref, ref + nano::vocab_size) - ref);
        int32_t base_top = argmax(base_logits);
        std::printf("Parity vs llama.cpp HIP after vision prefill: cosine=%.9f max_abs=%.6g top1=%d vs %d (%s)\n",
                    cos_sim, max_abs, base_top, ref_top, base_top == ref_top ? "MATCH" : "MISMATCH");
    }
    return 0;
}
