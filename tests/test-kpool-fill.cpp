// test-kpool-fill: equivalence test for the incremental kpool graph-input fill.
//
// llama_memory_hybrid_idx::set_input_kpool can fill the packed pool table incrementally when the caller passes a persistent llama_kpool_input_cache: per sequence it rewrites only the pools at or after the first pool that changed since the cached fill, and the rep-cell counts are maintained from an ordered delta log instead of being rebuilt.
// This test drives a real llama_memory_hybrid_idx (on a fabricated QWEN4EXP model, the pattern used by test-kv-cache) through randomized decode batches and sequence edits, and after every ubatch compares the incremental fill byte-for-byte against a from-scratch fill (fresh cache + rep counts force-rebuilt from the layout).
//
// The incremental side keeps one persistent tensor set per fill shape, each with its own input cache, mirroring a reused ggml_cgraph (one graph input object per shape): the packed-table cache can only hit when the staging buffers survive between fills, and the suite requires that hits actually happen (n_incremental_hits).
// The rep counts are also compared directly against a from-scratch rebuild on every fill that maintains them, with the incremental state saved and restored around the reference fill so delta-log errors accumulate across steps instead of being reset by the reference.
//
// Covered: appends, speculative-style suffix rollbacks (seq_rm), middle and full seq_rm, seq_cp, seq_keep, seq_add shifts, seq_div, clear, per-sequence state save/restore, and bursts of >32 layout updates between fills (the per-sequence dirty-range history is a 32-entry ring; overflow must degrade to a full rewrite).
// Run in unified and per-sequence-stream configurations.
// Two directed cases: a rep cell shared by two sequences through seq_cp must stay marked while either sequence is live, and a sequence returning after another sequence packed the table must not trust its stale cache entries.
//
// Not covered here: the stream-change and out-of-range-sequence reset paths (a sequence's stream is fixed by its slot in this harness), and the new-pool ordering, which shares one code path between the two compared fills, so this test cannot tell the two orders apart; the ordering is verified end to end by greedy parity runs on the full model instead.

#include "llama.h"
#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <tuple>
#include <vector>

#define REQUIRE(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "test-kpool-fill: FAIL: "); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, " (%s:%d)\n", __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

// soft failures are counted and reported, but do not stop the run: the directed cases below want their verdicts visible in a single pass even when an early one fails
static int g_soft_fails = 0;

static void soft_fail(const char * fmt, ...) {
    ++g_soft_fails;
    if (g_soft_fails <= 10) {
        fprintf(stderr, "test-kpool-fill: SOFT FAIL: ");
        va_list ap;
        va_start(ap, fmt);
        vfprintf(stderr, fmt, ap);
        va_end(ap);
        fprintf(stderr, "\n");
    }
}

// ---------------------------------------------------------------------------
// vector-backed llama_io for state save/restore

struct io_write_vec : llama_io_write_i {
    std::vector<uint8_t> buf;

    void write(const void * src, size_t size) override {
        const uint8_t * p = (const uint8_t *) src;
        buf.insert(buf.end(), p, p + size);
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t old = buf.size();
        buf.resize(old + size);
        ggml_backend_tensor_get(tensor, buf.data() + old, offset, size);
    }

    size_t n_bytes() override { return buf.size(); }
};

struct io_read_vec : llama_io_read_i {
    const uint8_t * ptr;
    size_t          size;
    size_t          off = 0;

    io_read_vec(const std::vector<uint8_t> & buf) : ptr(buf.data()), size(buf.size()) {}

    void read(void * dst, size_t n) override {
        REQUIRE(off + n <= size, "state read overrun");
        memcpy(dst, ptr + off, n);
        off += n;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t n) override {
        REQUIRE(off + n <= size, "state read overrun (tensor)");
        ggml_backend_tensor_set(tensor, ptr + off, offset, n);
        off += n;
    }

    size_t n_bytes() override { return off; }
};

// ---------------------------------------------------------------------------
// one set of kpool input tensors, host-backed, pre-filled with a byte pattern so that bytes a fill leaves unwritten are visible to the comparison.
// The backend buffer is owned by the set and freed with it.

struct tensor_set {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * pool_cells    = nullptr;
    ggml_tensor * pool_idxs     = nullptr;
    ggml_tensor * pool_mask     = nullptr;
    ggml_tensor * tail_idxs     = nullptr;
    ggml_tensor * new_pool_idxs = nullptr;
    ggml_tensor * new_pool_rep  = nullptr;
    ggml_tensor * new_pool_pos  = nullptr;
};

static tensor_set make_tensor_set(uint32_t kpool, uint32_t n_pool, uint32_t n_tokens, uint32_t n_new_g, uint8_t pattern) {
    tensor_set s;
    ggml_init_params params = { 32*1024*1024, nullptr, true };
    s.ctx = ggml_init(params);
    REQUIRE(s.ctx != nullptr, "ggml_init failed");

    const int64_t n_new = n_new_g > 0 ? n_new_g : 1; // dummy extent when nothing is new
    s.pool_cells    = ggml_new_tensor_1d(s.ctx, GGML_TYPE_I32, n_pool);
    s.pool_idxs     = ggml_new_tensor_2d(s.ctx, GGML_TYPE_I32, kpool, n_pool);
    s.pool_mask     = ggml_new_tensor_2d(s.ctx, GGML_TYPE_F16, n_pool, n_tokens);
    s.tail_idxs     = ggml_new_tensor_2d(s.ctx, GGML_TYPE_I32, kpool - 1, n_tokens);
    s.new_pool_idxs = ggml_new_tensor_2d(s.ctx, GGML_TYPE_I32, kpool, n_new);
    s.new_pool_rep  = ggml_new_tensor_1d(s.ctx, GGML_TYPE_I64, n_new);
    s.new_pool_pos  = ggml_new_tensor_1d(s.ctx, GGML_TYPE_I32, 4*n_new);

    ggml_tensor * all[] = { s.pool_cells, s.pool_idxs, s.pool_mask, s.tail_idxs,
                            s.new_pool_idxs, s.new_pool_rep, s.new_pool_pos };
    for (ggml_tensor * t : all) {
        REQUIRE(t != nullptr, "tensor creation failed");
    }
    s.buffer = ggml_backend_alloc_ctx_tensors_from_buft(s.ctx, ggml_backend_cpu_buffer_type());
    REQUIRE(s.buffer != nullptr, "tensor allocation failed");
    for (ggml_tensor * t : all) {
        memset(t->data, pattern, ggml_nbytes(t));
    }
    return s;
}

static void free_tensor_set(tensor_set & s) {
    if (s.buffer != nullptr) {
        ggml_backend_buffer_free(s.buffer);
        s.buffer = nullptr;
    }
    if (s.ctx != nullptr) {
        ggml_free(s.ctx);
        s.ctx = nullptr;
    }
}

static void require_same_tensor(const ggml_tensor * a, const ggml_tensor * b, const char * name, int step) {
    REQUIRE(ggml_nbytes(a) == ggml_nbytes(b), "step %d: %s size mismatch", step, name);
    if (memcmp(a->data, b->data, ggml_nbytes(a)) != 0) {
        const uint8_t * pa = (const uint8_t *) a->data;
        const uint8_t * pb = (const uint8_t *) b->data;
        size_t i = 0;
        while (pa[i] == pb[i]) {
            ++i;
        }
        fprintf(stderr, "test-kpool-fill: FAIL: step %d: %s differs at byte %zu (incremental %02x, full %02x)\n",
                step, name, i, pa[i], pb[i]);
        exit(1);
    }
}

// ---------------------------------------------------------------------------
// fabricated model: 3 recurrent layers + 1 attention/indexer layer (GLM5_NEXT style filters), indexer pooling over 4 consecutive positions

static llama_model * make_model() {
    llama_model * model = llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params());
    auto & hp = model->hparams;

    hp.n_layer_all = 4;
    hp.n_embd      = 64;
    hp.n_embd_head_k_full = 64;
    hp.n_embd_head_v_full = 64;
    hp.n_head_arr.fill(1);
    hp.n_head_kv_arr.fill(1);

    hp.is_recr_impl.fill(0);
    hp.is_recr_impl[0] = hp.is_recr_impl[1] = hp.is_recr_impl[2] = 1;
    hp.is_indexer_full_impl.fill(0);
    hp.is_indexer_full_impl[3] = 1;

    hp.indexer_head_size      = 32;
    hp.indexer_top_k          = 4096;
    hp.indexer_kpool          = 4;
    hp.indexer_kpool_row      = 2;
    hp.indexer_kpool_by_order = false;

    hp.ssm_d_conv  = 4;
    hp.ssm_d_state = 16;
    hp.ssm_n_group = 1;
    hp.ssm_dt_rank = 4;
    hp.ssm_d_inner = 32;

    std::iota(hp.kv_source_impl.begin(), hp.kv_source_impl.end(), 0);

    model->layers.resize(hp.n_layer_all);
    return model;
}

// ---------------------------------------------------------------------------

static constexpr uint32_t KV_SIZE   = 4096;
static constexpr uint32_t N_SEQ_MAX = 4;
static constexpr uint32_t N_UBATCH  = 8;
static constexpr uint32_t N_EMBD    = 8;

struct suite {
    llama_model * model = make_model();
    llama_memory_hybrid_idx mem;
    llama_vocab vocab;
    llama_batch_allocr balloc;

    // the incremental side's staging tensors: one persistent set per fill shape, each with its own input cache, as a reused graph keeps one input object per shape
    struct shape_state {
        tensor_set              set;
        llama_kpool_input_cache cache;
    };
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, shape_state> shapes;

    std::set<llama_pos> mirror[N_SEQ_MAX];
    const uint32_t n_cells_total;
    int step     = 0;
    int n_checks = 0;
    int n_incremental_hits = 0;
    int n_rep_compares     = 0;

    suite(bool unified) :
        mem(*model, /* no_alloc */ false,
            GGML_TYPE_F32, GGML_TYPE_F32, /* v_trans */ false, KV_SIZE, 0, LLAMA_SWA_TYPE_NONE,
            GGML_TYPE_F32, GGML_TYPE_F32, /* rs_size */ N_SEQ_MAX,
            N_SEQ_MAX, /* n_rs_seq */ 1, /* rs_replay */ false, /* offload */ false, unified,
            [this](int32_t il) { return !model->hparams.is_recr(il); },
            [this](int32_t il) { return  model->hparams.is_recr(il); },
            [this](int32_t il) { return !model->hparams.is_recr(il) && model->hparams.is_indexer_full(il); }),
        balloc(1),
        n_cells_total(KV_SIZE*(unified ? 1 : N_SEQ_MAX)) {}

    ~suite() {
        for (auto & [key, sh] : shapes) {
            free_tensor_set(sh.set);
        }
        if (model != nullptr) {
            llama_model_free(model);
        }
    }

    void check_fill(llama_memory_context_ptr & mctx) {
        auto * ictx = static_cast<llama_memory_hybrid_idx_context *>(mctx.get());
        const uint32_t n_pool  = ictx->get_n_kpool();
        const uint32_t n_new_g = ictx->get_n_kpool_new();
        const auto & ub = mctx->get_ubatch();
        ++step;
        if (n_pool == 0) {
            return;
        }

        const uint32_t kpool = mem.get_kpool();
        auto & sh = shapes[std::make_tuple(n_pool, ub.n_tokens, n_new_g)];
        if (sh.set.ctx == nullptr) {
            sh.set = make_tensor_set(kpool, n_pool, ub.n_tokens, n_new_g, 0xA5);
        } else {
            // the packed pool table keeps its contents between fills (that persistence is what the cache describes); the remaining tensors are rewritten in full by every fill, so re-pattern them to keep unwritten bytes visible
            memset(sh.set.pool_mask->data,     0xA5, ggml_nbytes(sh.set.pool_mask));
            memset(sh.set.tail_idxs->data,     0xA5, ggml_nbytes(sh.set.tail_idxs));
            memset(sh.set.new_pool_idxs->data, 0xA5, ggml_nbytes(sh.set.new_pool_idxs));
            memset(sh.set.new_pool_rep->data,  0xA5, ggml_nbytes(sh.set.new_pool_rep));
            memset(sh.set.new_pool_pos->data,  0xA5, ggml_nbytes(sh.set.new_pool_pos));
        }
        tensor_set & a     = sh.set;
        auto &       cache = sh.cache;
        tensor_set b = make_tensor_set(kpool, n_pool, ub.n_tokens, n_new_g, 0x5A);

        // an incremental hit: the cache still describes these exact staging buffers at this exact table size, and the layout epoch did not move during the fill, so the fill was allowed to skip pools
        const bool     same_bufs  = (cache.mem == (const void *) &mem && cache.pcell == a.pool_cells->data &&
                                     cache.pidx == a.pool_idxs->data && cache.n_pool == (int64_t) n_pool);
        const uint64_t prev_epoch = cache.epoch;

        ictx->set_input_kpool(a.pool_cells, a.pool_idxs, a.pool_mask, a.tail_idxs, nullptr,
                              a.new_pool_idxs, a.new_pool_rep, &ub,
                              n_new_g > 0 ? a.new_pool_pos : nullptr, &cache);

        if (same_bufs && cache.epoch == prev_epoch) {
            ++n_incremental_hits;
        }

        // the rep counts the incremental fill maintains: snapshot them, run the reference with a forced rebuild, compare, then restore the incremental state so delta-log errors accumulate across steps instead of being reset by the reference every step
        const auto    rep_a       = mem.kpool_rep_cnt;
        const int64_t rep_cells_a = mem.kpool_is_rep_cells;

        // reference fill: fresh cache (full packed-table rewrite) and the rep counts rebuilt from the layout instead of maintained from deltas
        mem.kpool_is_rep_cells = -1;
        llama_kpool_input_cache fresh;
        ictx->set_input_kpool(b.pool_cells, b.pool_idxs, b.pool_mask, b.tail_idxs, nullptr,
                              b.new_pool_idxs, b.new_pool_rep, &ub,
                              n_new_g > 0 ? b.new_pool_pos : nullptr, &fresh);

        // the rebuild only runs inside the same fill block that maintains the counts incrementally, so the two are comparable exactly when the reference restored the cell-count marker
        if (rep_cells_a == (int64_t) n_cells_total && mem.kpool_is_rep_cells == (int64_t) n_cells_total) {
            ++n_rep_compares;
            if (mem.kpool_rep_cnt != rep_a) {
                size_t i = 0;
                while (i < rep_a.size() && mem.kpool_rep_cnt[i] == rep_a[i]) {
                    ++i;
                }
                soft_fail("step %d: rep counts differ at cell %zu (incremental %u, rebuilt %u)",
                          step, i, (unsigned) rep_a[i], (unsigned) mem.kpool_rep_cnt[i]);
            }
        }

        mem.kpool_rep_cnt      = rep_a;
        mem.kpool_is_rep_cells = rep_cells_a;

        require_same_tensor(a.pool_cells,    b.pool_cells,    "pool_cells",    step);
        require_same_tensor(a.pool_idxs,     b.pool_idxs,     "pool_idxs",     step);
        require_same_tensor(a.pool_mask,     b.pool_mask,     "pool_mask",     step);
        require_same_tensor(a.tail_idxs,     b.tail_idxs,     "tail_idxs",     step);
        require_same_tensor(a.new_pool_idxs, b.new_pool_idxs, "new_pool_idxs", step);
        require_same_tensor(a.new_pool_rep,  b.new_pool_rep,  "new_pool_rep",  step);
        require_same_tensor(a.new_pool_pos,  b.new_pool_pos,  "new_pool_pos",  step);

        // invariants on the incremental result: rep cells are unique and in range, and every emitted cell index names a real cell
        const int32_t * pc = (const int32_t *) a.pool_cells->data;
        for (uint32_t i = 0; i < n_pool; ++i) {
            REQUIRE(pc[i] >= 0 && (uint32_t) pc[i] < n_cells_total,
                    "step %d: pool_cells[%u] = %d out of range", step, i, pc[i]);
        }
        if (n_new_g > 0) {
            const int64_t * rep = (const int64_t *) a.new_pool_rep->data;
            std::set<int64_t> seen;
            for (uint32_t i = 0; i < n_new_g; ++i) {
                REQUIRE(rep[i] >= 0 && (uint64_t) rep[i] < n_cells_total,
                        "step %d: new_pool_rep[%u] out of range", step, i);
                REQUIRE(seen.insert(rep[i]).second,
                        "step %d: new_pool_rep[%u] duplicates another entry", step, i);
            }
            const int32_t * nidx = (const int32_t *) a.new_pool_idxs->data;
            for (uint32_t i = 0; i < kpool*n_new_g; ++i) {
                REQUIRE(nidx[i] >= 0 && (uint32_t) nidx[i] < n_cells_total,
                        "step %d: new_pool_idxs out of range", step);
            }
        }

        ++n_checks;
        free_tensor_set(b);
    }

    void run_batch(llama_batch_ext & ext, bool check) {
        REQUIRE(balloc.init(ext, vocab, false), "balloc.init failed");
        auto mctx = mem.init_batch(balloc, N_UBATCH, false);
        REQUIRE(mctx != nullptr, "init_batch returned null");
        REQUIRE(mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS,
                "init_batch status %d", (int) mctx->get_status());
        while (true) {
            REQUIRE(mctx->apply(), "memory apply failed");
            if (check) {
                check_fill(mctx);
            }
            if (!mctx->next()) {
                break;
            }
        }
    }

    // append n_tokens fresh positions to each (seq, count) in the plan
    void decode(const std::vector<std::pair<llama_seq_id, int32_t>> & plan, bool check) {
        llama_batch_ext ext(64, N_EMBD, N_EMBD, N_SEQ_MAX, &mem, 0, 1);
        std::vector<float> row(N_EMBD);
        for (const auto & [s, n] : plan) {
            for (int32_t j = 0; j < n; ++j) {
                const llama_pos p = mirror[s].empty() ? 0 : *mirror[s].rbegin() + 1;
                const int32_t idx = ext.add_token(s);
                REQUIRE(idx >= 0, "add_token failed");
                for (uint32_t k = 0; k < N_EMBD; ++k) {
                    row[k] = 100.0f*idx + k;
                }
                REQUIRE(ext.set_token_embd(idx, { row.data(), 1, N_EMBD }), "set_token_embd failed");
                const llama_pos pos[GGML_MROPE_SECTIONS] = { p, 0, 0, 0 };
                REQUIRE(ext.set_token_pos(idx, pos), "set_token_pos failed");
                REQUIRE(ext.set_output(idx, true), "set_output failed");
                mirror[s].insert(p);
            }
        }
        run_batch(ext, check);
    }

    void erase_range(llama_seq_id s, llama_pos p0, llama_pos p1) {
        auto & m = mirror[s];
        auto it = p0 < 0 ? m.begin() : m.lower_bound(p0);
        if (p1 < 0) {
            m.erase(it, m.end());
        } else {
            m.erase(it, m.lower_bound(p1));
        }
    }
};

static llama_seq_id pick_busy_seq(suite & s, std::mt19937 & rng) {
    llama_seq_id cand[N_SEQ_MAX];
    int n = 0;
    for (llama_seq_id i = 0; i < (llama_seq_id) N_SEQ_MAX; ++i) {
        if (!s.mirror[i].empty()) {
            cand[n++] = i;
        }
    }
    return n == 0 ? -1 : cand[rng() % n];
}

static llama_pos pick_pos(suite & s, llama_seq_id seq, std::mt19937 & rng) {
    const auto & m = s.mirror[seq];
    auto it = m.begin();
    std::advance(it, rng() % m.size());
    return *it;
}

static void run_ops(suite & s, std::mt19937 & rng, bool unified) {
    // warmup: every sequence holds a few pools
    s.decode({{0, 6}, {1, 5}, {2, 4}, {3, 3}}, true);

    for (int it = 0; it < 400; ++it) {
        const int r = rng() % 100;
        bool batched = false;

        if (r < 45) {
            // plain decode batch over 1-3 sequences
            std::vector<std::pair<llama_seq_id, int32_t>> plan;
            const int nseq = 1 + rng() % 3;
            for (int i = 0; i < nseq; ++i) {
                plan.emplace_back(rng() % N_SEQ_MAX, 1 + rng() % 4);
            }
            s.decode(plan, true);
            batched = true;
        } else if (r < 55) {
            // speculative-style suffix rollback
            const llama_seq_id seq = pick_busy_seq(s, rng);
            if (seq >= 0) {
                const llama_pos p0 = pick_pos(s, seq, rng);
                if (s.mem.seq_rm(seq, p0, -1)) {
                    s.erase_range(seq, p0, -1);
                }
            }
        } else if (r < 62) {
            // middle-range removal
            const llama_seq_id seq = pick_busy_seq(s, rng);
            if (seq >= 0 && s.mirror[seq].size() >= 2) {
                llama_pos p0 = pick_pos(s, seq, rng);
                llama_pos p1 = pick_pos(s, seq, rng);
                if (p0 > p1) {
                    std::swap(p0, p1);
                }
                ++p1;
                if (s.mem.seq_rm(seq, p0, p1)) {
                    s.erase_range(seq, p0, p1);
                }
            }
        } else if (r < 68) {
            // full sequence removal
            const llama_seq_id seq = rng() % N_SEQ_MAX;
            if (s.mem.seq_rm(seq, -1, -1)) {
                s.mirror[seq].clear();
            }
        } else if (r < 74) {
            // sequence copy (unified only: streams are per-sequence otherwise)
            if (unified) {
                const llama_seq_id src = pick_busy_seq(s, rng);
                const llama_seq_id dst = rng() % N_SEQ_MAX;
                if (src >= 0 && dst != src) {
                    if (!s.mirror[dst].empty() && !s.mem.seq_rm(dst, -1, -1)) {
                        continue;
                    }
                    s.mirror[dst].clear();
                    s.mem.seq_cp(src, dst, -1, -1);
                    s.mirror[dst] = s.mirror[src];
                }
            }
        } else if (r < 79) {
            // keep one sequence, drop the rest
            const llama_seq_id seq = rng() % N_SEQ_MAX;
            s.mem.seq_keep(seq);
            for (llama_seq_id i = 0; i < (llama_seq_id) N_SEQ_MAX; ++i) {
                if (i != seq) {
                    s.mirror[i].clear();
                }
            }
        } else if (r < 84) {
            // shift a suffix up (never collides)
            const llama_seq_id seq = pick_busy_seq(s, rng);
            if (seq >= 0) {
                const llama_pos p0 = pick_pos(s, seq, rng);
                const llama_pos shift = 1 + rng() % 5;
                s.mem.seq_add(seq, p0, -1, shift);
                std::set<llama_pos> nm;
                for (const llama_pos p : s.mirror[seq]) {
                    nm.insert(p >= p0 ? p + shift : p);
                }
                s.mirror[seq] = nm;
            }
        } else if (r < 88) {
            // halve positions, only when every position is even (no collisions)
            const llama_seq_id seq = pick_busy_seq(s, rng);
            if (seq >= 0) {
                bool even = true;
                for (const llama_pos p : s.mirror[seq]) {
                    even = even && (p % 2 == 0);
                }
                if (even) {
                    s.mem.seq_div(seq, -1, -1, 2);
                    std::set<llama_pos> nm;
                    for (const llama_pos p : s.mirror[seq]) {
                        nm.insert(p/2);
                    }
                    s.mirror[seq] = nm;
                }
            }
        } else if (r < 92) {
            // per-sequence state save, disturbance, restore
            const llama_seq_id seq = pick_busy_seq(s, rng);
            if (seq >= 0) {
                io_write_vec io;
                s.mem.state_write(io, seq, 0);
                const auto snapshot = s.mirror[seq];
                s.decode({{seq, 2}}, false);
                const llama_pos p0 = pick_pos(s, seq, rng);
                if (s.mem.seq_rm(seq, p0, -1)) {
                    s.erase_range(seq, p0, -1);
                }
                io_read_vec rio(io.buf);
                s.mem.state_read(rio, seq, 0);
                s.mirror[seq] = snapshot;
            }
        } else if (r < 96) {
            s.mem.clear(rng() % 8 == 0);
            for (auto & m : s.mirror) {
                m.clear();
            }
        } else {
            // burst: >32 layout updates with no fill in between, overflowing the per-sequence dirty-range history
            for (int i = 0; i < 40; ++i) {
                s.decode({{(llama_seq_id) (rng() % N_SEQ_MAX), 2},
                          {(llama_seq_id) (rng() % N_SEQ_MAX), 1}}, false);
            }
            batched = true; // the probe below is the checked fill
        }

        if (!batched) {
            // probe: one checked token so the mutation above reaches a fill
            s.decode({{(llama_seq_id) (it % N_SEQ_MAX), 1}}, true);
        }
    }
}

static void run_suite(bool unified, uint32_t seed) {
    suite s(unified);
    std::mt19937 rng(seed);
    run_ops(s, rng, unified);
    fprintf(stderr, "test-kpool-fill: %s: %d ubatch fills verified, %d incremental hits, %d rep-count comparisons\n",
            unified ? "unified" : "per-seq streams", s.n_checks, s.n_incremental_hits, s.n_rep_compares);
    REQUIRE(s.n_checks > 200, "too few fills verified: %d", s.n_checks);
    REQUIRE(s.n_incremental_hits > 200, "too few incremental hits: %d", s.n_incremental_hits);
}

// Directed: a rep cell shared by two sequences through seq_cp must stay marked while either sequence is live.
// seq_cp logs a second +1 for the shared rep cells, seq_rm of the copy logs -1; the rep counts after the removal must still count the surviving sequence's pools.
// The per-fill rep-count comparison in check_fill is the assertion; the tail-token decodes have no new pools, so their fills run the count maintenance.
static void directed_rep_refcount() {
    const int fails0 = g_soft_fails;
    suite s(true);
    s.decode({{0, 8}}, true);              // seq 0: two pools
    s.mem.seq_cp(0, 1, -1, -1);            // seq 1 shares seq 0's cells and pools
    s.mirror[1] = s.mirror[0];
    s.decode({{0, 1}}, true);              // tail token: a fill consumes the +1 deltas
    const int compares0 = s.n_rep_compares;
    REQUIRE(s.mem.seq_rm(1, -1, -1), "directed rep case: seq_rm of the copy failed");
    s.mirror[1].clear();
    s.decode({{0, 1}}, true);              // tail token: a fill consumes the -1 deltas
    REQUIRE(s.n_rep_compares > compares0, "directed rep case never compared rep counts");
    fprintf(stderr, "test-kpool-fill: directed rep-refcount case: %s\n",
            g_soft_fails == fails0 ? "PASS" : "FAIL");
}

// Directed: {seq 0} packs the table, {seq 1} packs it at the same offset, then {seq 0} returns unchanged.
// The last fill must rewrite seq 0's pools rather than trust cache entries the {seq 1} fill left behind; the byte-for-byte pool table comparison in check_fill is the assertion.
static void directed_cache_aliasing() {
    suite s(true);
    s.decode({{0, 40}}, true);   // seq 0: 10 pools
    s.decode({{1, 20}}, true);   // seq 1: 5 pools
    s.decode({{0, 1}}, true);    // {seq 0}: the cache records seq 0 at offset 0
    s.decode({{1, 1}}, true);    // {seq 1}: packs at offset 0, over seq 0's rows
    s.decode({{0, 1}}, true);    // {seq 0} again, unchanged
    fprintf(stderr, "test-kpool-fill: directed cache-aliasing case: PASS\n");
}

int main() {
    directed_rep_refcount();
    directed_cache_aliasing();
    run_suite(true,  12345);
    run_suite(false, 67890);
    if (g_soft_fails != 0) {
        fprintf(stderr, "test-kpool-fill: %d soft failures\n", g_soft_fails);
        return 1;
    }
    fprintf(stderr, "test-kpool-fill: OK\n");
    return 0;
}
