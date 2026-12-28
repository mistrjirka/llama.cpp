#pragma once

#include "llama.h"

#include <algorithm>
#include <array>
#include <set>
#include <vector>

// Neutrino-2 can get stuck repeating a passage inside a reasoning message.
// Only observe generated reasoning. Do not penalize the prompt, answers or tool JSON.
struct neutrino_reasoning_guard {
    llama_token think = LLAMA_TOKEN_NULL;
    llama_token end   = LLAMA_TOKEN_NULL;
    llama_token model = LLAMA_TOKEN_NULL;
    llama_token text  = LLAMA_TOKEN_NULL;

    enum phase { idle, reasoning, closing, header, choose } state = idle;
    std::vector<llama_token> history;

    void reset() {
        state = idle;
        history.clear();
    }

    bool looping() const {
        const size_t n = history.size();
        if (n < 32) {
            return false;
        }
        // Check the newest 8-token phrase against the preceding 128-token window.
        const auto last = history.end();
        const auto first = last - std::min<size_t>(128, n);
        int matches = 1;
        for (auto it = first; it <= last - 16; ) {
            if (std::equal(last - 8, last, it)) {
                if (++matches == 4) {
                    return true;
                }
                it += 8;
            } else {
                ++it;
            }
        }
        if (n % 16 != 0) {
            return false;
        }
        // Longer cycles may have no repeated phrase within a single short window.
        for (size_t period = 16; period <= n / 3; ++period) {
            if (std::equal(last - 2 * period, last, last - 3 * period)) {
                return true;
            }
        }
        // Catch long passages with small edits. Keep the work and history bounded.
        if (n >= 512 && n % 128 == 0) {
            std::set<std::array<llama_token, 8>> phrases;
            for (auto it = last - 512; it <= last - 8; ++it) {
                std::array<llama_token, 8> phrase;
                std::copy_n(it, 8, phrase.begin());
                phrases.insert(phrase);
                if (phrases.size() >= 160) {
                    return false;
                }
            }
            return true;
        }
        return false;
    }

    void accept(llama_token id) {
        if (think == LLAMA_TOKEN_NULL) {
            return;
        }
        if (id == end) {
            history.clear();
            state = state == closing ? header : idle;
        } else if (state == header && id == model) {
            state = choose;
        } else if (id == think) {
            history.clear();
            state = reasoning;
        } else if (state == reasoning) {
            if (history.size() == 4096) {
                history.erase(history.begin(), history.begin() + 1024);
            }
            history.push_back(id);
            if (looping()) {
                state = closing;
            }
        } else if (state != closing) {
            state = idle;
        }
    }

    llama_token forced(bool tools) const {
        switch (state) {
            case closing: return end;
            case header:  return model;
            case choose:  return tools ? LLAMA_TOKEN_NULL : text;
            default:      return LLAMA_TOKEN_NULL;
        }
    }
};
