#include "server-slot-sched.h"

#include "common.h"
#include "file-lock.h"
#include "hash/hash.h"
#include "llama.h"
#include "log.h"
#include "speculative.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <regex>

#if !defined(_WIN32)
#include <unistd.h>
#endif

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
// server_prompt_cache_disk
//

namespace fs = std::filesystem;

static const char * FILE_EXT     = ".cache";
static const char * FILE_EXT_TMP = ".tmp";

// of any compat id, other files in the directory are left alone
static const std::regex re_file_name("[0-9a-f]{16}-[0-9a-f]{32}\\.cache");
static const std::regex re_file_name_tmp("[0-9a-f]{16}-[0-9a-f]{32}\\.cache\\.tmp(\\.[0-9A-Za-z]{6})?");

struct server_cache_disk_header {
    uint32_t magic   = 0x48434143; // "CACH"
    uint32_t version = 2; // to be increased when the file format changes

    uint64_t n_tokens      = 0;
    uint64_t n_checkpoints = 0;

    // in bytes
    uint64_t size_tokens      = 0; // server_tokens::serialize()
    uint64_t size_main        = 0;
    uint64_t size_drft        = 0;
    uint64_t size_checkpoints = 0; // headers included
};
static_assert(sizeof(server_cache_disk_header) == 56, "unexpected header size");

struct server_cache_disk_checkpoint {
    int64_t n_tokens = 0;
    int32_t pos_min  = 0;
    int32_t pos_max  = 0;

    // in bytes
    uint64_t size_tgt  = 0;
    uint64_t size_dft  = 0;
    uint64_t size_spec = 0;
};
static_assert(sizeof(server_cache_disk_checkpoint) == 40, "unexpected checkpoint header size");

static std::string make_name(const std::string & compat, const server_tokens::prompt_hash & hash) {
    static const char hex[] = "0123456789abcdef";

    // half of the hash is enough for a file name
    std::string res = compat + "-";
    for (size_t i = 0; i < hash.size() / 2; i++) {
        res += hex[hash[i] >> 4];
        res += hex[hash[i] & 0xf];
    }
    return res + FILE_EXT;
}

static void read_bytes(std::ifstream & in, void * data, size_t size) {
    in.read((char *) data, size);
    if (in.bad() || !in.is_open()) {
        throw std::ios_base::failure("cannot read cache file");
    }
    if (!in.good()) {
        throw std::runtime_error("unexpected end of file");
    }
}

static void consume_bytes(uint64_t & remaining, uint64_t size) {
    if (size > remaining) {
        throw std::runtime_error("invalid cache file size");
    }
    remaining -= size;
}

// the errors are checked with ferror() at the end
static void write_bytes(FILE * out, const void * data, size_t size) {
    if (size > 0) {
        fwrite(data, 1, size, out);
    }
}

// a new file that only its owner can access, path gets a unique suffix
static FILE * open_tmp(fs::path & path) {
#if defined(_WIN32)
    return _wfopen(path.c_str(), L"wb");
#else
    std::string name = path.string() + ".XXXXXX";
    const int fd = mkstemp(name.data());
    if (fd < 0) {
        return nullptr;
    }
    path = name;
    FILE * res = fdopen(fd, "wb");
    if (!res) {
        close(fd);
        unlink(name.c_str());
    }
    return res;
#endif
}

// reads the header and the tokens, the stream is left at the start of the state
static server_cache_disk_header read_header(std::ifstream & in, const std::string & compat, bool has_mtmd, server_prompt_cache_disk_entry & entry, uint64_t * spec_size = nullptr) {
    server_cache_disk_header header;
    read_bytes(in, &header, sizeof(header));

    if (header.magic != server_cache_disk_header().magic || (header.version != 2 && header.version != 3)) {
        throw std::runtime_error("unsupported file version");
    }

    uint64_t remaining = entry.size;
    consume_bytes(remaining, sizeof(header));
    // Version 3 adds the speculative boundary state after the draft state.
    if (header.version == 3) {
        uint64_t size_spec;
        consume_bytes(remaining, sizeof(size_spec));
        read_bytes(in, &size_spec, sizeof(size_spec));
        consume_bytes(remaining, size_spec);
        if (spec_size) {
            *spec_size = size_spec;
        }
    }
    consume_bytes(remaining, header.size_tokens);
    consume_bytes(remaining, header.size_main);
    consume_bytes(remaining, header.size_drft);
    if (header.size_tokens % sizeof(llama_token) != 0 || header.size_checkpoints != remaining ||
            header.n_checkpoints > remaining / sizeof(server_cache_disk_checkpoint)) {
        throw std::runtime_error("invalid header");
    }

    llama_tokens tokens_data(header.size_tokens / sizeof(llama_token));
    read_bytes(in, tokens_data.data(), header.size_tokens);

    entry.tokens = server_tokens::deserialize(tokens_data, has_mtmd);

    if (entry.tokens.size() != header.n_tokens || make_name(compat, entry.tokens.get_hash()) != entry.name) {
        throw std::runtime_error("the tokens do not match the file name");
    }

    return header;
}

server_prompt_cache_disk::server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd)
        : dir(dir), compat(compat), limit_size(limit_size), has_mtmd(has_mtmd), lock_path((this->dir / ".lock").string()) {
    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return;
    }
    refresh();

    const size_t n_usable = std::count_if(entries.begin(), entries.end(), [](const auto & entry) {
        return !entry.tokens.empty();
    });

    SRV_INF("disk prompt cache '%s': %zu prompts, %zu other files, %.3f MiB (limit: %.3f MiB)\n",
            this->dir.string().c_str(), n_usable, entries.size() - n_usable, size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
}

void server_prompt_cache_disk::refresh() {
    entry_list known = std::move(entries);
    entries.clear();

    std::error_code ec;
    for (const auto & file : fs::directory_iterator(dir, ec)) {
        if (!file.is_regular_file(ec)) {
            continue;
        }

        const std::string name = file.path().filename().string();

        // a file is written under the lock, so this one was left by a server that was killed
        if (std::regex_match(name, re_file_name_tmp)) {
            fs::remove(file.path(), ec);
            continue;
        }

        if (!std::regex_match(name, re_file_name)) {
            continue;
        }

        const auto size_file = file.file_size(ec);
        if (ec || size_file > SIZE_MAX) {
            continue;
        }

        server_prompt_cache_disk_entry entry;
        entry.name   = name;
        entry.size   = size_file;
        entry.t_used = file.last_write_time(ec);

        if (string_starts_with(name, compat + "-")) {
            const auto it = std::find_if(known.begin(), known.end(), [&entry](const auto & cur) {
                return cur.name == entry.name && cur.size == entry.size;
            });

            if (it != known.end() && !it->tokens.empty()) {
                // the header of a known file is not read again
                entry.tokens = std::move(it->tokens);
                known.erase(it);
            } else {
                try {
                    std::ifstream in(file.path(), std::ios::binary);
                    read_header(in, compat, has_mtmd, entry);
                } catch (const std::ios_base::failure & e) {
                    SRV_WRN("skipping '%s': %s\n", name.c_str(), e.what());
                } catch (const std::bad_alloc & e) {
                    SRV_ERR("failed to allocate memory for '%s': %s\n", name.c_str(), e.what());
                    entry.tokens.clear();
                } catch (const std::exception & e) {
                    SRV_WRN("removing '%s': %s\n", name.c_str(), e.what());
                    fs::remove(file.path(), ec);
                    continue;
                }
            }
        }

        entries.push_back(std::move(entry));
    }

    entries.sort([](const auto & a, const auto & b) {
        return a.t_used < b.t_used;
    });
    dir_mtime = fs::last_write_time(dir, ec);
}

size_t server_prompt_cache_disk::size() const {
    size_t res = 0;

    for (const auto & entry : entries) {
        res += entry.size;
    }

    return res;
}

server_prompt_cache_disk_stats server_prompt_cache_disk::get_stats() const {
    server_prompt_cache_disk_stats res = stats;
    res.n_files = entries.size();
    res.size    = size();
    return res;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::remove(entry_list::iterator it) {
    std::error_code ec;
    fs::remove(dir / it->name, ec);

    return entries.erase(it);
}

void server_prompt_cache_disk::touch(entry_list::iterator it) {
    std::error_code ec;
    it->t_used = fs::file_time_type::clock::now();
    fs::last_write_time(dir / it->name, it->t_used, ec);

    entries.splice(entries.end(), entries, it);
}

// tool calls can put the last user message several tasks back
static std::vector<std::shared_ptr<const common_prompt_checkpoint>> select_checkpoints(const server_prompt & prompt) {
    std::vector<std::shared_ptr<const common_prompt_checkpoint>> res;
    if (prompt.checkpoints.empty()) {
        return res;
    }

    // not created by a task, e.g. loaded from a file: nothing is known about them
    const int id_task = prompt.checkpoints.back()->id_task;
    if (id_task == -1) {
        return { prompt.checkpoints.begin(), prompt.checkpoints.end() };
    }

    const common_prompt_checkpoint * ckpt_system = nullptr;
    const common_prompt_checkpoint * ckpt_user   = nullptr;
    for (const auto & ckpt : prompt.checkpoints) {
        if (ckpt->n_tokens <= prompt.n_system) {
            ckpt_system = ckpt.get();
        }
        if (ckpt->n_tokens <= prompt.last_user_pos) {
            ckpt_user = ckpt.get();
        }
    }

    for (const auto & ckpt : prompt.checkpoints) {
        if (ckpt->id_task == id_task || ckpt.get() == ckpt_system || ckpt.get() == ckpt_user) {
            res.push_back(ckpt);
        }
    }

    return res;
}

bool server_prompt_cache_disk::save(const server_prompt_cache_state & state) {
    const auto & tokens = state.prompt.tokens;

    if (tokens.empty() || state.data.main.empty()) {
        return false;
    }
    if (!are_lora_equal(state.prompt.lora, lora)) {
        stats.n_skips_lora++;
        return false;
    }
    if (tokens.size() < (size_t) min_tokens) {
        stats.n_skips_min_tokens++;
        return false;
    }

    const auto checkpoints = select_checkpoints(state.prompt);
    const std::string name = make_name(compat, tokens.get_hash());

    std::vector<char> tokens_data;
    try {
        tokens_data = tokens.serialize();
    } catch (const std::exception & e) {
        SRV_WRN("failed to serialize the prompt: %s\n", e.what());
        return false;
    }

    server_cache_disk_header header;
    const uint64_t size_spec = state.data.spec.size();
    if (size_spec) {
        header.version = 3;
    }
    header.n_tokens      = tokens.size();
    header.n_checkpoints = checkpoints.size();
    header.size_tokens   = tokens_data.size();
    header.size_main     = state.data.main.size();
    header.size_drft     = state.data.drft.size();

    for (const auto & ckpt : checkpoints) {
        header.size_checkpoints += sizeof(server_cache_disk_checkpoint) + ckpt->data_tgt.size() + ckpt->data_dft.size() + ckpt->data_spec.size();
    }

    const size_t size_file = sizeof(header) + (size_spec ? sizeof(size_spec) + size_spec : 0) + header.size_tokens + header.size_main + header.size_drft + header.size_checkpoints;

    if (limit_size > 0 && size_file > limit_size) {
        stats.n_skips_quota++;
        SRV_WRN(" - prompt size %.3f MiB exceeds disk cache size limit %.3f MiB, skipping\n",
                size_file / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return false;
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->name == name) {
            SRV_TRC(" - prompt is already on disk, '%s'\n", name.c_str());
            touch(it);
            return true;
        }
    }

    const int64_t t_start = ggml_time_us();

    const fs::path path     = dir / name;
    fs::path       path_tmp = dir / (name + FILE_EXT_TMP);

    std::error_code ec;
    {
        // write only through this handle, another user can replace the file at path_tmp
        FILE * out = open_tmp(path_tmp);
        if (!out) {
            SRV_ERR("failed to create '%s': %s\n", path_tmp.string().c_str(), strerror(errno));
            return false;
        }

        write_bytes(out, &header, sizeof(header));
        if (size_spec) {
            write_bytes(out, &size_spec, sizeof(size_spec));
        }
        write_bytes(out, tokens_data.data(), tokens_data.size());
        for (const auto * blob : { &state.data.main, &state.data.drft, &state.data.spec }) {
            for (const auto & block : blob->refs) {
                write_bytes(out, block->bytes.data(), block->bytes.size());
            }
        }

        for (const auto & ckpt : checkpoints) {
            server_cache_disk_checkpoint ckpt_header;
            ckpt_header.n_tokens  = ckpt->n_tokens;
            ckpt_header.pos_min   = ckpt->pos_min;
            ckpt_header.pos_max   = ckpt->pos_max;
            ckpt_header.size_tgt  = ckpt->data_tgt.size();
            ckpt_header.size_dft  = ckpt->data_dft.size();
            ckpt_header.size_spec = ckpt->data_spec.size();

            write_bytes(out, &ckpt_header, sizeof(ckpt_header));
            write_bytes(out, ckpt->data_tgt.data(), ckpt->data_tgt.size());
            write_bytes(out, ckpt->data_dft.data(), ckpt->data_dft.size());
            write_bytes(out, ckpt->data_spec.data(), ckpt->data_spec.size());
        }

        const bool ok = ferror(out) == 0;
        if (fclose(out) != 0 || !ok) {
            SRV_ERR("failed to write '%s'\n", path_tmp.string().c_str());
            fs::remove(path_tmp, ec);
            return false;
        }
    }

    // a reader never sees a half written file
    fs::rename(path_tmp, path, ec);
    if (ec) {
        SRV_ERR("failed to rename '%s': %s\n", path_tmp.string().c_str(), ec.message().c_str());
        fs::remove(path_tmp, ec);
        return false;
    }

    server_prompt_cache_disk_entry entry;
    entry.name   = name;
    entry.size   = size_file;
    entry.t_used = fs::last_write_time(path, ec);

    // same as what refresh() reads from the file, a clone would also copy the media data
    llama_tokens packed(tokens_data.size() / sizeof(llama_token));
    memcpy(packed.data(), tokens_data.data(), tokens_data.size());
    entry.tokens = server_tokens::deserialize(packed, has_mtmd);

    for (auto it = entries.begin(); it != entries.end();) {
        const size_t n_cur = it->tokens.size();
        if (0 < n_cur && n_cur < tokens.size() && tokens.get_common_prefix(it->tokens) == n_cur) {
            SRV_TRC(" - removing obsolete prompt with length %zu from disk, '%s'\n", n_cur, it->name.c_str());
            it = remove(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        while (!entries.empty() && size() > limit_size - size_file) {
            SRV_TRC(" - making room on disk, removing oldest file '%s' (size = %.3f MiB)\n",
                    entries.front().name.c_str(), entries.front().size / (1024.0 * 1024.0));
            remove(entries.begin());
            stats.n_evictions++;
        }
    }

    entries.push_back(std::move(entry));
    dir_mtime = fs::last_write_time(dir, ec);

    stats.n_saves++;
    stats.size_saved += size_file;
    stats.t_save     += ggml_time_us() - t_start;

    SRV_INF("saved prompt with %zu tokens to disk, %.3f MiB, '%s'\n", tokens.size(), size_file / (1024.0 * 1024.0), name.c_str());

    return true;
}

static bool is_better_match(size_t lcp, float f_keep, size_t lcp_best, float f_keep_best) {
    return f_keep >= 0.25f && f_keep > f_keep_best && lcp > lcp_best;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    auto   it_best       = entries.end();
    size_t n_prefix_best = n_prefix_min + min_tokens;

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        const size_t n_cur = it->tokens.size();
        if (n_cur == 0 || n_cur > n_tokens_max) {
            continue;
        }

        const size_t n_prefix_cur = tokens.get_common_prefix(it->tokens);

        if (is_better_match(n_prefix_cur, float(n_prefix_cur) / n_cur, n_prefix_best, f_keep_min)) {
            n_prefix_best = n_prefix_cur;
            it_best       = it;
        }
    }

    return it_best;
}

bool server_prompt_cache_disk::has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    return find(tokens, n_prefix_min, n_tokens_max, f_keep_min) != entries.end();
}

bool server_prompt_cache_disk::load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, server_cache_pool & pool, float f_keep_min, size_t budget) {
    if (find(tokens, n_prefix_min, n_tokens_max, f_keep_min) == entries.end()) {
        std::error_code ec;
        if (fs::last_write_time(dir, ec) == dir_mtime && !ec) {
            return false;
        }
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    const auto it = find(tokens, n_prefix_min, n_tokens_max, f_keep_min);
    if (it == entries.end()) {
        return false;
    }

    SRV_TRC(" - found better prompt on disk with length %zu\n", it->tokens.size());

    return read(it, state, pool, budget);
}

bool server_prompt_cache_disk::read(entry_list::iterator it, server_prompt_cache_state & state, server_cache_pool & pool, size_t budget) {
    server_prompt_cache_state res;

    const int64_t t_start = ggml_time_us();

    try {
        std::ifstream in(dir / it->name, std::ios::binary);

        server_prompt_cache_disk_entry cur;
        cur.name = it->name;
        cur.size = it->size;
        if (it->size > budget) {
            return false;
        }
        uint64_t size_spec = 0;
        const auto header = read_header(in, compat, has_mtmd, cur, &size_spec);

        res.prompt.tokens = std::move(cur.tokens);

        const size_t initial = pool.size();
        const size_t scratch = 512 * 1024;
        const size_t per_checkpoint = sizeof(common_prompt_checkpoint) + 128;
        if (header.n_checkpoints > (budget - it->size) / per_checkpoint) {
            return false;
        }
        const size_t overhead = scratch + sizeof(res) + header.size_tokens + header.size_checkpoints + header.n_checkpoints * per_checkpoint;
        const auto admit = [&](size_t extra) {
            const size_t used = pool.size() - initial + res.data.overhead();
            return overhead <= budget && used <= budget - overhead && extra <= budget - overhead - used;
        };
        const auto read_block = [&](uint8_t * data, size_t n) { read_bytes(in, data, n); };
        if (!admit(0) || !res.data.main.capture_input(header.size_main, read_block, pool, admit) ||
                !res.data.drft.capture_input(header.size_drft, read_block, pool, admit) ||
                !res.data.spec.capture_input(size_spec, read_block, pool, admit)) {
            return false;
        }

        uint64_t remaining = header.size_checkpoints;
        for (uint64_t i = 0; i < header.n_checkpoints; i++) {
            server_cache_disk_checkpoint ckpt_header;
            consume_bytes(remaining, sizeof(ckpt_header));
            read_bytes(in, &ckpt_header, sizeof(ckpt_header));
            consume_bytes(remaining, ckpt_header.size_tgt);
            consume_bytes(remaining, ckpt_header.size_dft);
            consume_bytes(remaining, ckpt_header.size_spec);

            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->n_tokens = ckpt_header.n_tokens;
            ckpt->pos_min  = ckpt_header.pos_min;
            ckpt->pos_max  = ckpt_header.pos_max;
            ckpt->data_tgt.resize(ckpt_header.size_tgt);
            ckpt->data_dft.resize(ckpt_header.size_dft);
            ckpt->data_spec.resize(ckpt_header.size_spec);
            read_bytes(in, ckpt->data_tgt.data(), ckpt_header.size_tgt);
            read_bytes(in, ckpt->data_dft.data(), ckpt_header.size_dft);
            read_bytes(in, ckpt->data_spec.data(), ckpt_header.size_spec);

            res.prompt.checkpoints.push_back(std::move(ckpt));
        }
        if (remaining != 0) {
            throw std::runtime_error("invalid checkpoint size");
        }
    } catch (const std::ios_base::failure & e) {
        SRV_WRN("skipping '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::exception & e) {
        SRV_WRN("removing '%s': %s\n", it->name.c_str(), e.what());
        remove(it);
        return false;
    }

    SRV_INF("loaded prompt with %zu tokens from disk, %.3f MiB, '%s'\n", it->tokens.size(), it->size / (1024.0 * 1024.0), it->name.c_str());

    stats.n_loads++;
    stats.size_loaded += it->size;
    stats.t_load      += ggml_time_us() - t_start;

    touch(it);

    state = std::move(res);

    return true;
}

template <typename T>
static void compat_add(std::string & buf, const T & value) {
    static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
    buf.append((const char *) &value, sizeof(value));
}

static void compat_add(std::string & buf, const std::string & value) {
    compat_add(buf, (uint64_t) value.size());
    buf += value;
}

// a file is known by its path, size and time, reading a model to hash it takes too long
static void compat_add_file(std::string & buf, const std::string & path) {
    std::error_code ec;
    compat_add(buf, path);
    compat_add(buf, (uint64_t) (path.empty() ? 0 : fs::file_size(path, ec)));
    compat_add(buf, (int64_t)  (path.empty() ? 0 : fs::last_write_time(path, ec).time_since_epoch().count()));
}

std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft) {
    std::string buf;

    compat_add(buf, id_tgt);
    compat_add_file(buf, params.model.path);
    compat_add_file(buf, params.mmproj.path);
    compat_add_file(buf, params.speculative.draft.mparams.path);
    compat_add(buf, (uint8_t) id_dft.has_value());
    if (id_dft) {
        compat_add(buf, *id_dft);
        compat_add(buf, std::string("spec-boundary-v1"));
        compat_add(buf, (uint64_t) params.speculative.types.size());
        for (const auto type : params.speculative.types) {
            compat_add(buf, (int32_t) type);
        }
    }

    for (const auto & lora : params.lora_adapters) {
        compat_add_file(buf, lora.path);
        compat_add(buf, lora.scale);
    }

    for (const auto & cvec : params.control_vectors) {
        compat_add_file(buf, cvec.fname);
        compat_add(buf, cvec.strength);
    }
    compat_add(buf, params.control_vector_layer_start);
    compat_add(buf, params.control_vector_layer_end);

    compat_add(buf, (uint8_t) params.swa_full);

    return hash_sha256_hex(buf.data(), buf.size()).substr(0, 16);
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
            save_to_disk(*it);
            states.erase(it);
        }
        return true;
    };

    try {
        if (!admit(metadata)) { return nullptr; }
        server_prompt portable { prompt.tokens.clone(), {}, prompt.lora, prompt.n_system, prompt.last_user_pos };
        for (const auto & ckpt : prompt.checkpoints) {
            if (!ckpt->data_tgt_on_device) {
                ckpt->materialize_tgt();
                portable.checkpoints.push_back(ckpt);
            }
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
        const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot, int32_t n_ctx_slot,
        int32_t prefix_seq_id, const server_tokens * prefix_tokens, int32_t n_swa, bool allow_retained_prefix, bool * shared) {
    auto it_best = find_best(prompt, tokens_new, lora_new, ctx_tgt, id_slot, n_swa, allow_retained_prefix);
    if (disk && !lora_should_clear_cache(disk->lora, lora_new)) {
        const auto & best = it_best == states.end() ? prompt : it_best->prompt;
        const size_t lcp = lora_should_clear_cache(best.lora, lora_new) ? 0 : best.tokens.get_common_prefix(tokens_new);
        const size_t budget = limit_size ? limit_size - std::min(size(), limit_size) : SIZE_MAX;
        server_prompt_cache_state state;
        if (disk->load(tokens_new, lcp, n_ctx_slot, state, pool, -1.0f, budget)) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_DISK_LOAD__\n");
            state.prompt.lora = disk->lora;
            state.metadata_bytes = sizeof(state) + 256 + cache_prompt_metadata(state.prompt);
            states.push_back(std::move(state));
            it_best = std::prev(states.end());
        }
    }
    if (it_best != states.end()) {
        if (it_best->data.drft.empty() != (ctx_dft == nullptr)) {
            states.erase(it_best);
            return true;
        }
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
                if (shared) { *shared = true; }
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
            save_to_disk(*it);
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
            save_to_disk(*it);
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

void server_prompt_cache::save_to_disk(const server_prompt_cache_state & state) {
    if (disk && !state.retained_prefix) {
        disk->save(state);
    }
}

void server_prompt_cache::flush_to_disk() {
    for (const auto & state : states) {
        save_to_disk(state);
    }
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size();
    float f_sim_best = float(lcp) / tokens_new.size();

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

        if (lcp_cur > lcp && (f_keep_cur >= 0.25f || it->retained_prefix)) {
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

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) const {
    int lcp = 0;
    float f_keep = -1.0f;
    if (find_better(prompt, tokens_new, lora_new, lcp, f_keep) != states.cend()) {
        return true;
    }

    return disk && !lora_should_clear_cache(disk->lora, lora_new) && disk->has_better(tokens_new, lcp, n_ctx_slot, -1.0f);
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

    // a new request would take the cells that a paused request needs to resume, so it waits
    for (const auto & slot : slots) {
        if (slot.is_paused) {
            return {};
        }
    }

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
        int32_t n_keep = 0;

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
                n_keep = lcp_len;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const int32_t n_tokens = ret->prompt->n_tokens();
            const float f_keep = n_tokens > 0 ? float(n_keep) / n_tokens : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // without the last user message of the slot, the task belongs to another conversation
            const bool is_other = n_keep < ret->prompt->last_user_end && n_tokens - n_keep >= n_save_min;

            // if we are about to lose another conversation or a large portion of the existing context - save it in the prompt cache
            if (is_other || f_keep < 0.5f) {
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
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora, ret->n_ctx);

    return { ret->id, update_cache };
}

int32_t server_prompt::get_shareable_prefix(const server_tokens & input, bool exact) const {
    const int32_t n = tokens.get_common_prefix(input);
    const bool has_new_tokens = n < (int32_t) input.size();
    if (!exact || n == 0 || (n == n_tokens() && has_new_tokens)) {
        return n;
    }

    // the live state is past the split, only a checkpoint can be shared
    return get_reuse(n, has_new_tokens, 0, INT32_MAX).n_past;
}

server_slot_donor server_slot_sched::select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const {
    server_slot_donor ret;

    int32_t n_done_best = 0;

    for (const auto & slot : slots) {
        if (!slot.can_donate || !slot.is_processing || slot.task == nullptr || slot.id == id_slot) {
            continue;
        }

        // what the slot has now, and what it has once its prompt is processed
        const int32_t n_done = slot.prompt->get_shareable_prefix(task.tokens, donor_exact);
        int32_t       n_cur  = slot.task->tokens.get_common_prefix(task.tokens);

        if (donor_exact) {
            // the task needs at least 1 token of its own to evaluate [TAG_PROMPT_LOGITS]
            if (n_cur > 0 && n_cur == (int32_t) task.tokens.size()) {
                n_cur--;

                // the split would be inside a media chunk
                if (task.tokens[n_cur] == LLAMA_TOKEN_NULL) {
                    n_cur = 0;
                }
            }

            // the slot is already past the shared tokens
            if (slot.n_task_done > n_cur) {
                n_cur = 0;
            }
        }

        n_cur = std::max(n_cur, n_done);

        SLT_TRC(slot, " - checking donor, n_tokens = %d, n_done = %d, n_have = %d\n", n_cur, n_done, n_have);

        if (n_cur < n_have + n_donor_min) {
            continue;
        }

        // the longest prefix wins, then the slot that is the furthest along
        if (n_cur > ret.n_tokens || (n_cur == ret.n_tokens && n_done > n_done_best)) {
            ret         = { slot.id, n_cur };
            n_done_best = n_done;
        }
    }

    return ret;
}

// can the request of this slot be paused and recomputed later?
static bool can_preempt(const server_slot_info & slot) {
    // an idle slot holds no request, and only plain completions are replayed: the other task types are stateless (embedding, rerank) or run their own decode loop (TTS, realtime)
    if (!slot.is_processing || !slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
        return false;
    }

    // parallel completions (several outputs from one prompt): the children wait for the shared prefix of the parent and share its cells, pausing either side could break that hand-over
    // requests that only reuse a cached prefix are fine
    if (slot.task->is_parent() || slot.task->is_child() || slot.task->n_tokens_shared > 0) {
        return false;
    }

    // the tokens before the invocation of an aLoRA are processed without the adapter, the recompute does not
    if (slot.is_alora) {
        return false;
    }

    if (slot.is_paused) {
        // only when the recompute is under way, otherwise it holds no cells
        if (slot.prompt->n_tokens() == 0) {
            return false;
        }
    } else if (!slot.is_running) {
        return false;
    }

    return slot.is_text_only;
}

// is the request of this slot running and able to release cells when it ends?
static bool can_release_cells(const server_slot_info & slot) {
    if (!slot.is_processing || slot.audio_wait) {
        return false;
    }

    // they drive their own decode loop and may stay open, nothing is gained by waiting for them
    if (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
        return false;
    }

    // paused requests that are not recomputing yet do not run
    return !slot.is_paused || slot.prompt->n_tokens() > 0;
}

int server_slot_sched::select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const {
    GGML_ASSERT(slots.size() == n_undecoded.size());

    const server_slot_info * victim = nullptr;
    int32_t n_cached_victim = 0;
    int n_candidates = 0;

    for (size_t i = 0; i < slots.size(); i++) {
        const auto & slot = slots[i];

        if (!can_preempt(slot)) {
            continue;
        }

        // tokens of this slot with cells in the cache
        const int32_t n_cached = slot.prompt->n_tokens() - n_undecoded[i];
        GGML_ASSERT(n_cached >= 0);

        // a request with nothing in the cache frees nothing
        if (n_cached == 0) {
            continue;
        }

        n_candidates++;

        // pause the newest request
        if (!victim || slot.task->id > victim->task->id) {
            victim = &slot;
            n_cached_victim = n_cached;
        }
    }

    if (!victim) {
        return -1;
    }

    // the request that cannot get a cell is the only one that can be paused, it waits for the others that cannot be paused, unless they do not exist: then it does not fit on its own
    if (n_candidates == 1 && victim->id == id_failed) {
        const bool has_others = std::any_of(slots.begin(), slots.end(), [&](const server_slot_info & slot) {
            return slot.id != victim->id && can_release_cells(slot);
        });

        if (!has_others) {
            return -1;
        }
    }

    SLT_WRN(*victim, "KV cache is full, pausing the request to recompute it later, n_tokens = %d, n_slots_busy = %d\n", n_cached_victim, n_candidates);

    return victim->id;
}

bool server_slot_sched::can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const {
    const server_slot_info * slot = nullptr;
    for (const auto & other : slots) {
        if (other.id == id_slot) {
            slot = &other;
            break;
        }
    }

    GGML_ASSERT(slot);

    if (slot->prompt->n_tokens() > 0) {
        return true; // recompute under way
    }

    // tokens held by the running requests, each one also needs a cell for its next token
    // a request that recomputes is going to hold all of its tokens again
    int64_t n_others = 0;

    for (const auto & other : slots) {
        if (other.id != slot->id && can_release_cells(other)) {
            n_others += (other.is_paused ? other.n_preempt_tokens : other.prompt->n_tokens()) + 1;
        }
    }

    if (n_others == 0) {
        return true;
    }

    // the recompute would fill the cache and pause a request again, which wastes the work
    return slot->preempt_epoch != n_release &&
           n_others + (int64_t) slot->n_preempt_tokens + 1 <= (int64_t) n_ctx;
}
