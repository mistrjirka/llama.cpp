#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"
#include "speculative.h"

#include <fstream>
#include <limits>

#include <algorithm>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    if (has_new_tokens && n_prefix == n_tokens()) {
        return res;
    }

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}


//
// server_prompt_cache
//
static size_t cache_prompt_metadata(const server_prompt & prompt) {
    // Cache snapshots contain cloned token vectors, not the mutable live
    // vector's spare capacity. Do not access the text-only get_tokens()
    // accessor on a context with a vision projector.
    size_t bytes = prompt.tokens.size() * sizeof(llama_token);
    for (size_t i = 0; i < prompt.tokens.size(); ++i) {
        if (prompt.tokens[i] == LLAMA_TOKEN_NULL) { bytes += 128; }
    }
    for (const auto & ckpt : prompt.checkpoints) {
        if (ckpt->data_tgt_on_device) { continue; }
        bytes += sizeof(common_prompt_checkpoint) + 128 +
                ckpt->data_tgt.capacity() + ckpt->data_dft.capacity() + ckpt->data_spec.capacity();
    }
    return bytes;
}

size_t server_prompt_cache::size() const {
    size_t res = pool.size();
    for (const auto & state : states) {
        res += state.overhead();
    }
    return res;
}

size_t server_prompt_cache::logical_size() const {
    size_t res = 0;
    for (const auto & state : states) { res += state.size(); }
    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

size_t server_prompt_cache::retained_prefix_size() const {
    size_t res = 0;
    for (const auto & state : states) {
        if (state.retained_prefix) {
            res += state.size();
        }
    }
    return res;
}

size_t server_prompt_cache::retained_prefix_limit() const {
    // The prefix cache shares the existing RAM budget; never let retained
    // prefixes monopolize it. Bound this even for an unlimited prompt cache.
    constexpr size_t max_prefix_bytes = 2ull * 1024ull * 1024ull * 1024ull;
    return limit_size > 0 ? std::min(limit_size / 3, max_prefix_bytes) : max_prefix_bytes;
}

server_prompt_cache_state * server_prompt_cache::save(const server_prompt & prompt, llama_context * ctx_tgt,
        llama_context * ctx_dft, common_speculative * spec, int32_t id_slot,
        bool retained_prefix, const server_prompt_cache_state * protect) {
    if (prompt.tokens.empty()) { return nullptr; }
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (it->retained_prefix == retained_prefix &&
            it->prompt.tokens.size() == prompt.tokens.size() &&
            it->prompt.tokens.get_common_prefix(prompt.tokens) == prompt.tokens.size() &&
            are_lora_equal(it->prompt.lora, prompt.lora)) {
            // The cached state remains valid. Do not reserialize it.
            states.splice(states.end(), states, it);
            return nullptr;
        }
    }

    const size_t main_size = llama_state_seq_get_size_ext(ctx_tgt, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE);
    const size_t draft_size = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
    if (!main_size || (ctx_dft && !draft_size)) { return nullptr; }
    std::vector<uint8_t> spec_state;
    common_speculative_get_state(spec, id_slot, spec_state);
    const size_t metadata = cache_prompt_metadata(prompt) + sizeof(server_prompt_cache_state) + 256;

    if (retained_prefix) {
        // Bound retained logical bytes as before, regardless of sharing.
        const size_t needed = main_size + draft_size + spec_state.size();
        const size_t cap = retained_prefix_limit();
        if (needed > cap) { return nullptr; }
        while (retained_prefix_size() > cap - needed) {
            auto it = std::find_if(states.begin(), states.end(), [&](const auto & s) {
                return s.retained_prefix && &s != protect;
            });
            if (it == states.end()) { return nullptr; }
            states.erase(it);
        }
    }

    server_prompt_cache_state * pending = nullptr;
    // A fixed 4 MiB transport scratch, 128 KiB chunk buffer and small
    // speculative state are not stored in the pool. Reserve headroom while
    // capturing instead of materializing a second whole sequence.
    const size_t scratch = std::min<size_t>(8 * 1024 * 1024, main_size + draft_size + 256 * 1024) + spec_state.capacity();
    const auto admit = [&](size_t extra) {
        if (!limit_size) { return true; }
        if (scratch >= limit_size || extra > limit_size - scratch) { return false; }
        while (size() > limit_size - scratch - extra) {
            auto it = std::find_if(states.begin(), states.end(), [&](const auto & s) {
                return !s.retained_prefix && &s != protect && &s != pending;
            });
            if (it == states.end()) { return false; }
            states.erase(it);
        }
        return true;
    };

    try {
        if (!admit(metadata)) { return nullptr; }
        server_prompt portable { prompt.tokens.clone(), {}, prompt.lora };
        for (const auto & ckpt : prompt.checkpoints) {
            if (!ckpt->data_tgt_on_device) { portable.checkpoints.push_back(ckpt); }
        }
        states.push_back({
            std::move(portable), {}, retained_prefix,
            llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), id_slot),
            metadata,
        });
        pending = &states.back();
        pending->metadata_bytes = sizeof(*pending) + 256 + cache_prompt_metadata(pending->prompt);
        if (!pending->data.main.capture(ctx_tgt, id_slot, main_size, pool, admit) ||
            (ctx_dft && !pending->data.drft.capture(ctx_dft, id_slot, draft_size, pool, admit)) ||
            !pending->data.spec.capture_bytes(spec_state.data(), spec_state.size(), pool, admit) ||
            !admit(0)) {
            states.pop_back();
            return nullptr;
        }
    } catch (const std::exception & e) {
        if (pending) { states.pop_back(); }
        SRV_WRN("prompt cache save skipped: %s\n", e.what());
        return nullptr;
    }
    return pending;
}

// Estimate the usable prefix using the same rewind constraints as the
// generation path. A raw LCP overestimates recurrent-state reuse.
static size_t cache_reusable_tokens(const server_prompt & prompt, const server_tokens & input,
        llama_pos pos_min, int32_t n_swa, bool can_remove_suffix) {
    const size_t lcp = prompt.tokens.get_common_prefix(input);
    if (lcp == 0) {
        return 0;
    }
    const bool append = lcp == prompt.tokens.size() && lcp < input.size();
    if (append) {
        return lcp;
    }
    if (pos_min < 0) {
        return can_remove_suffix && n_swa == 0 ? lcp : 0;
    }
    return prompt.get_reuse((int32_t) lcp, lcp < input.size(), n_swa, pos_min).n_past;
}

std::list<server_prompt_cache_state>::iterator server_prompt_cache::find_best(
        const server_prompt & prompt, const server_tokens & tokens_new,
        const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, int32_t id_slot, int32_t n_swa, bool allow_retained_prefix) {
    // Preserve the established policy for speculative/adapter paths that
    // have not yet been validated with retained-prefix snapshots.
    const auto * model = llama_get_model(ctx_tgt);
    const bool can_remove_suffix = !llama_model_is_hybrid(model) && !llama_model_is_recurrent(model);
    const auto active_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), id_slot);
    const bool compatible = !lora_should_clear_cache(prompt.lora, lora_new);
    size_t best = !compatible ? 0 : allow_retained_prefix
            ? (active_min < 0 ? 0 : cache_reusable_tokens(prompt, tokens_new, active_min, n_swa, can_remove_suffix))
            : prompt.tokens.get_common_prefix(tokens_new);
    auto it_best = states.end();
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) { continue; }
        const size_t lcp = it->prompt.tokens.get_common_prefix(tokens_new);
        if (it->retained_prefix) {
            if (!allow_retained_prefix || lcp != it->prompt.tokens.size() || lcp >= tokens_new.size()) {
                continue;
            }
        } else if (!allow_retained_prefix && (double) lcp < 0.25 * it->prompt.tokens.size()) {
            continue;
        }
        const size_t reusable = allow_retained_prefix
                ? cache_reusable_tokens(it->prompt, tokens_new, it->pos_min, n_swa, can_remove_suffix)
                : lcp;
        if (reusable > best || (reusable > 0 && reusable == best &&
                it_best != states.end() && it->retained_prefix && !it_best->retained_prefix)) {
            best = reusable;
            it_best = it;
        }
    }
    return it_best;
}

bool server_prompt_cache::load(
        server_prompt & prompt, const server_tokens & tokens_new,
        const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot,
        int32_t prefix_seq_id, const server_tokens * prefix_tokens, int32_t n_swa, bool allow_retained_prefix) {
    auto it_best = find_best(prompt, tokens_new, lora_new, ctx_tgt, id_slot, n_swa, allow_retained_prefix);
    if (it_best != states.end()) {
        const size_t lcp = it_best->prompt.tokens.get_common_prefix(tokens_new);
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n",
                (double) lcp / it_best->prompt.tokens.size(), (double) lcp / tokens_new.size());

        int restore_lcp = 0;
        if (!it_best->retained_prefix && prefix_seq_id >= 0 && prefix_tokens != nullptr) {
            restore_lcp = (int) it_best->prompt.tokens.get_common_prefix(*prefix_tokens);
        }

        auto restore = [&](const server_cache_blob & data, llama_context * ctx) {
            if (data.empty()) { return true; }
            if (!ctx) { return false; }
            if (restore_lcp > 0 && data.restore(ctx, id_slot, prefix_seq_id, restore_lcp)) {
                return true;
            }
            return data.restore(ctx, id_slot);
        };
        if (!restore(it_best->data.main, ctx_tgt) || !restore(it_best->data.drft, ctx_dft)) {
            SRV_ERR("%s", "failed to restore streamed prompt state\n");
            return false;
        }

        if (!it_best->data.spec.empty()) {
            std::vector<uint8_t> spec_state;
            if (!it_best->data.spec.restore_bytes(spec_state)) {
                states.erase(it_best);
                return false;
            }
            common_speculative_set_state(spec, id_slot, spec_state);
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");
        if (lcp == it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        if (it_best->retained_prefix) {
            prompt = it_best->prompt.clone();
            SRV_INF("restored retained system prefix: %d tokens, %.3f MiB\n",
                    prompt.n_tokens(), it_best->size() / (1024.0 * 1024.0));
            states.splice(states.end(), states, it_best);
        } else {
            prompt = std::move(it_best->prompt);
            states.erase(it_best);
        }
    }
    return true;
}


size_t server_prompt_cache::save_file(const std::string & filepath) const {
    constexpr uint32_t magic = 0x31435250u; // "PRC1"
    constexpr uint32_t version = 1;

    std::ofstream out(filepath, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Unable to open prompt-cache file for writing");
    }

    auto write_raw = [&](const void * ptr, size_t n) {
        out.write(reinterpret_cast<const char *>(ptr), (std::streamsize) n);
        if (!out) throw std::runtime_error("Unable to write prompt-cache file");
    };
    auto write_u32 = [&](uint32_t v) { write_raw(&v, sizeof(v)); };
    auto write_u64 = [&](uint64_t v) { write_raw(&v, sizeof(v)); };

    write_u32(magic);
    write_u32(version);
    const auto portable = [](const auto & state) { return state.prompt.lora.empty(); };
    write_u64((uint64_t) std::count_if(states.begin(), states.end(), portable));

    for (const auto & state : states) {
        if (!portable(state)) { continue; }
        const auto packed = state.prompt.tokens.serialize();
        const uint8_t has_mtmd = state.prompt.tokens.has_mtmd ? 1 : 0;
        write_raw(&has_mtmd, sizeof(has_mtmd));
        write_u64((uint64_t) packed.size());
        if (!packed.empty()) write_raw(packed.data(), packed.size());

        for (const auto * data : { &state.data.main, &state.data.drft, &state.data.spec }) {
            write_u64((uint64_t) data->size());
            for (const auto & block : data->refs) {
                write_raw(block->bytes.data(), block->bytes.size());
            }
        }
    }

    out.flush();
    if (!out) throw std::runtime_error("Unable to flush prompt-cache file");
    return (size_t) out.tellp();
}

size_t server_prompt_cache::load_file(const std::string & filepath, bool has_mtmd_runtime) {
    constexpr uint32_t magic = 0x31435250u;
    constexpr uint32_t version = 1;

    std::ifstream in(filepath, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Unable to open prompt-cache file for reading");
    }
    in.seekg(0, std::ios::end);
    const uint64_t file_size = (uint64_t) in.tellg();
    in.seekg(0, std::ios::beg);
    uint64_t nread = 0;

    auto read_raw = [&](void * ptr, size_t n) {
        if (n > file_size - nread) throw std::runtime_error("Truncated prompt-cache file");
        in.read(reinterpret_cast<char *>(ptr), (std::streamsize) n);
        if (!in) throw std::runtime_error("Unable to read prompt-cache file");
        nread += n;
    };
    auto read_u32 = [&]() { uint32_t v; read_raw(&v, sizeof(v)); return v; };
    auto read_u64 = [&]() { uint64_t v; read_raw(&v, sizeof(v)); return v; };

    if (read_u32() != magic || read_u32() != version) {
        throw std::runtime_error("Unsupported prompt-cache file format");
    }
    const uint64_t count = read_u64();
    if (count > 1000000) throw std::runtime_error("Invalid prompt-cache entry count");

    states.clear();
    try {
        for (uint64_t i = 0; i < count; ++i) {
            uint8_t entry_has_mtmd = 0;
            read_raw(&entry_has_mtmd, sizeof(entry_has_mtmd));
            if (entry_has_mtmd && !has_mtmd_runtime) {
                throw std::runtime_error("Prompt-cache file contains media state but no mmproj is loaded");
            }

            const uint64_t packed_size = read_u64();
            if (packed_size > file_size - nread || packed_size % sizeof(llama_token) != 0 ||
                    packed_size > std::numeric_limits<size_t>::max()) {
                throw std::runtime_error("Invalid prompt-cache token payload size");
            }
            // A malformed or enormous token payload must not bypass admission.
            // Token parsing can briefly hold more than one copy.
            const size_t scratch = 512 * 1024;
            if (limit_size && (packed_size > limit_size / 4 || limit_size < scratch)) {
                throw std::runtime_error("Prompt-cache token metadata exceeds RAM budget");
            }
            while (limit_size && !states.empty() &&
                    size() > limit_size - std::min<uint64_t>(limit_size, packed_size * 3 + scratch)) {
                states.pop_front();
            }

            server_prompt_cache_state state;
            {
                llama_tokens packed(packed_size / sizeof(llama_token));
                if (packed_size) read_raw(packed.data(), packed_size);
                state.prompt.tokens = server_tokens::deserialize(packed, entry_has_mtmd != 0);
            }
            state.metadata_bytes = sizeof(state) + 256 + cache_prompt_metadata(state.prompt);
            states.push_back(std::move(state));
            auto * pending = &states.back();
            const auto admit = [&](size_t extra) {
                if (!limit_size) { return true; }
                if (scratch >= limit_size || extra > limit_size - scratch) { return false; }
                while (size() > limit_size - scratch - extra) {
                    if (states.size() <= 1) { return false; }
                    states.pop_front();
                }
                return true;
            };

            bool keep = admit(0);
            for (auto * data : { &pending->data.main, &pending->data.drft, &pending->data.spec }) {
                const uint64_t sz = read_u64();
                if (sz > file_size - nread || sz > std::numeric_limits<size_t>::max()) {
                    throw std::runtime_error("Invalid prompt-cache state payload size");
                }
                const uint64_t end = nread + sz;
                if (keep) {
                    keep = data->capture_input((size_t) sz,
                            [&](uint8_t * dst, size_t n) { read_raw(dst, n); }, pool, admit);
                }
                // Skip the unread remainder of an oversized entry. Do not
                // allocate the complete serialized state to discard it later.
                if (nread < end) {
                    in.seekg((std::streamoff) (end - nread), std::ios::cur);
                    if (!in) { throw std::runtime_error("Unable to skip prompt-cache payload"); }
                    nread = end;
                }
            }
            if (!keep || !admit(0)) {
                states.pop_back();
            }
        }
        if (nread != file_size) { throw std::runtime_error("Trailing data in prompt-cache file"); }
    } catch (...) {
        states.clear();
        pool.trim_unused();
        throw;
    }
    update();
    return (size_t) nread;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            auto it = std::find_if(states.begin(), states.end(), [](const auto & st) { return !st.retained_prefix; });
            if (it == states.end()) {
                it = states.begin();
            }
            SRV_WRN(" - cache size limit reached, removing entry (size = %.3f MiB)\n", it->size() / (1024.0 * 1024.0));
            states.erase(it);
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            auto it = std::find_if(states.begin(), states.end(), [](const auto & st) { return !st.retained_prefix; });
            if (it == states.end()) {
                it = states.begin();
            }
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, it->size() / (1024.0 * 1024.0));
            states.erase(it);
        }
    }

    pool.trim_unused();
    SRV_INF("prompt cache memory: %zu entries, %.3f MiB accounted, %.3f MiB logical, %.3f MiB unique payload, %zu blocks, %.3f MiB limit\n",
            states.size(), size()/1048576.0, logical_size()/1048576.0, pool.payload_size()/1048576.0,
            pool.blocks(), limit_size/1048576.0);
    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    return find_better(prompt, tokens_new, lora_new, lcp) != states.cend();
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora);

    return { ret->id, update_cache };
}
