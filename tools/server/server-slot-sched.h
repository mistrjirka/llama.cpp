#pragma once

#include "server-common.h"
#include "server-task.h"

#include <list>
#include <memory>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    server_cache_blob main;
    server_cache_blob drft;
    server_cache_blob spec;

    size_t size() const {
        return main.size() + drft.size() + spec.size();
    }
    size_t overhead() const { return main.overhead() + drft.overhead() + spec.overhead(); }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;
    // A complete, independent state at the first user boundary. Unlike an
    // ordinary parked conversation, loading it does not consume the entry.
    bool retained_prefix = false;
    // -1 means the position is unknown (e.g. an older persisted cache file).
    llama_pos pos_min = -1;
    size_t metadata_bytes = 0;
    size_t overhead() const { return metadata_bytes + data.overhead(); }

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    // Pool must outlive all recipes.
    server_cache_pool pool;
    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t logical_size() const;
    size_t n_tokens() const;

    size_t retained_prefix_size() const;
    size_t retained_prefix_limit() const;

    server_prompt_cache_state * save(const server_prompt & prompt, llama_context * ctx_tgt,
            llama_context * ctx_dft, common_speculative * spec, int32_t id_slot,
            bool retained_prefix = false, const server_prompt_cache_state * protect = nullptr);

    std::list<server_prompt_cache_state>::iterator find_best(
            const server_prompt & prompt, const server_tokens & tokens_new,
            const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, int32_t id_slot, int32_t n_swa, bool allow_retained_prefix);

    bool load(
            server_prompt & prompt, const server_tokens & tokens_new,
            const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot,
            int32_t prefix_seq_id = -1, const server_tokens * prefix_tokens = nullptr,
            int32_t n_swa = 0, bool allow_retained_prefix = false);

    // Persist the parked-agent RAM cache. Checkpoints are intentionally omitted: the full
    // target/draft sequence states are sufficient for correctness and portable across process restarts.
    size_t save_file(const std::string & filepath) const;
    size_t load_file(const std::string & filepath, bool has_mtmd);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    void update();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;
};
