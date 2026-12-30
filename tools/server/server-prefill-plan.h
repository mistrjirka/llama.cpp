#pragma once

#include <algorithm>
#include <cstdint>

// One plan per scheduler iteration. The quota counts only new prompt rows.
// It does not change the model batch size or the checkpoint offsets.
struct server_prefill_plan {
    int32_t count      = 0;
    int32_t pool       = 0;
    int32_t rank       = 0;
    int32_t long_limit = INT32_MAX;

    static server_prefill_plan make(int32_t capacity, int32_t decode, int32_t budget,
                                    int32_t count, bool urgent, int32_t & cursor) {
        if (!count || (!decode && count == 1)) {
            return {};
        }
        const int32_t pool = decode ? std::min(budget, capacity - decode) : capacity;
        // Rotate the extra rows. This also handles fewer rows than requests.
        const int32_t first = cursor % count;
        cursor = (first + pool % count) % count;
        return { count, pool, (count - first) % count, urgent && count > 1 ? budget : INT32_MAX };
    }

    int32_t next_share(int32_t capacity) {
        if (!count) {
            return capacity;
        }
        const int32_t rows = pool / count + (rank < pool % count);
        rank = (rank + 1) % count;
        return rows;
    }
};
