#pragma once
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(QW_BUILD_DLL)
#define QW_API __declspec(dllexport)
#elif defined(_WIN32)
#define QW_API __declspec(dllimport)
#else
#define QW_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qw_ctx qw_ctx;

enum {
    QW_OK = 0, QW_EINVAL = 1, QW_ENOMEM = 2, QW_ECUDA = 3,
    QW_ETIMEOUT = 4, QW_ENONFINITE = 5, QW_EFAILED = 6, QW_ENOTIMPL = 7,
    QW_ECPU = 8,
};

typedef struct {
    uint32_t capacity;
    uint32_t max_window;
    uint32_t prefill_chunk;
    uint32_t flags;
    uint64_t vram_reserve;
} qw_config;

enum { QW_FLAG_FIT_EXPERT_BUDGET = 1, QW_FLAG_QSA_BATCH = 16,
       QW_FLAG_PREFILL_NT = 64, QW_FLAG_PREFILL_CPU_TIME = 128,
       QW_PREFILL_NT_SHIFT = 8, QW_PREFILL_NT_MASK = 31,
       QW_FLAG_WINDOW_ROLLBACK = 1 << 14, QW_FLAG_DECODE_ONLY = 1 << 15,
       QW_FLAG_FITTED_HC0 = 1 << 16, QW_FLAG_COMPACT = 1 << 17,
       QW_FLAG_FORCE_FALLBACK = 1 << 18, QW_FLAG_PREFILL_TRACE = 1 << 19 };

typedef struct {
    int32_t role;
    int32_t layer;
    int32_t ggml_type;
    int32_t _pad;
    int64_t ne[4];
    const void* host;
    uint64_t bytes;
} qw_tensor;

typedef struct {
    uint32_t token;
    uint32_t position;
    uint8_t embd_row[1408];
    uint8_t ple_rows[16][72];
} qw_token_input;

typedef struct {
    uint32_t next_token;
    uint32_t err;
    uint32_t n_miss;
    uint32_t prefill_nt;  // CPU expert threshold used by a successful batch prefill.
} qw_token_output;

typedef struct {
    uint64_t arena_bytes;
    uint64_t dense_bytes;
    uint64_t dense_alignment_bytes;
    uint64_t kv_bytes;
    uint64_t index_bytes;
    uint64_t gdn_bytes;
    uint64_t ple_bytes;
    uint64_t scratch_bytes;
    uint64_t checkpoint_bytes;
    uint64_t table_bytes;
    uint64_t expert_budget_bytes;
    uint64_t expert_bytes;
    uint64_t vram_free_bytes;
    uint32_t slots_per_pool[3];
    uint32_t slot_generation;
} qw_budget;

// HC sites are 2 * layer for attention, 2 * layer + 1 for FFN, and 80 for the head.
enum { QW_OP_HC = 1, QW_OP_EMBED = 2, QW_OP_PLE = 3, QW_OP_HC_POST = 4, QW_OP_HC_TIMING = 5,
       QW_OP_HEAD_INPUT = 6, QW_OP_PREFILL_HEAD_INPUT = 7, QW_OP_LAYER_PROBE = 8 };

typedef struct {
    float mixed[2048];
    float write_gate[4];
} qw_hc_observation;

typedef struct {
    float whole_us;
    float phase_us[5]; // RMS and pack, down, activation and pack, up, mix.
} qw_hc_timing;

typedef struct {
    qw_token_input token;
    float residual[8192];
} qw_ple_input;

typedef struct {
    float residual[8192];
    float output[2048];
    float write_gate[4];
} qw_hc_post_input;

enum { QW_OP_MOE_ROUTE = 10, QW_OP_MOE_Q8K = 11, QW_OP_MOE_HITS = 12,
       QW_OP_MOE_INDEXED_CHECK = 13, QW_OP_MOE_MISS = 14 };

typedef struct {
    uint16_t expert[8];
    float weight[8];
    int32_t slot[8];
    uint16_t missed[8];
    uint32_t n_miss;
    float boundary_gap;
} qw_route_observation;

typedef struct {
    float output[2048];
    float route_us;
    float hit_us;
} qw_moe_observation;

typedef struct {
    float output[2048];
    uint64_t wait_ns;
    uint32_t misses;
} qw_miss_observation;

typedef struct {
    float interleaved[3][8][2048];
    float contiguous[3][8][2048];
} qw_indexed_comparison;

// A GDN step consumes one mixed row and advances the selected layer.
// Timing repeats the same row in a warmed graph on the diagnostic state.
enum { QW_OP_GDN_STEP = 20, QW_OP_GDN_TIMING = 21, QW_OP_GDN_DUMP = 22, QW_OP_GDN_PACK = 23,
       QW_OP_GDN_CHUNK_ONE = 24, QW_OP_GDN_CHUNK_COMPARE = 25 };

typedef struct {
    const float* mixed; // warm + rows complete mixed vectors
    uint32_t warm, rows;
} qw_gdn_chunk_input;

typedef struct {
    double cosine, rel_chunk, rel_scalar, state_rel;
    double next_cosine, next_rel;
    double rel_between;
    uint32_t ring_exact, cursor_exact;
} qw_gdn_chunk_observation;

typedef struct {
    float qkvz[12288];
    float beta_alpha[64];
    float filtered[8192];
    float core[4096];
    float activated[4096];
    float first_matrix_row[128];
    uint32_t oldest;
} qw_gdn_observation;

enum { QW_OP_QSA_STEP = 30, QW_OP_QSA_OBSERVE = 31, QW_OP_QSA_TIMING = 32,
       QW_OP_QSA_TOPK = 33, QW_OP_QSA_POOL_ONE = 34, QW_OP_QSA_POOL_INSPECT = 35,
       QW_OP_QSA_CAPTURE_MIXED = 36, QW_OP_QSA_PREFILL_SCALAR = 37, QW_OP_QSA_PREFILL_BATCH = 38 };

typedef struct { uint16_t pool[128], tail[3][128]; } qw_qsa_pool_observation;
typedef struct { const qw_token_input* tokens; int rows; } qw_qsa_mixed_input;
typedef struct { const float* mixed; int position, rows; } qw_qsa_sequence;

typedef struct {
    float* output;
    uint32_t* rows;
    float* scores;
    float* attention;
    uint16_t* pool;
    uint16_t tail[3][128];
} qw_qsa_sequence_observation;

typedef struct {
    uint32_t position;
    float mixed[2048];
} qw_qsa_input;

typedef struct {
    float output[2048], attention[4096];
    uint8_t key[544], value[544];
    uint32_t rows[2051], count, contiguous;
    float scores[1024];
} qw_qsa_observation;

// Check the current device before loading the host expert arena.
QW_API int qw_check_device(void);
// Validate the device and report whether its total VRAM requires the 8 GB profile.
QW_API int qw_device_profile(uint32_t* compact);
// Report device capacity independently of the free-memory admission check.
QW_API int qw_device_memory(uint32_t* compact, uint64_t* total_bytes);
QW_API int qw_open(const qw_config*, qw_ctx**);
QW_API void qw_close(qw_ctx*);
// A null context reports the current CUDA device before opening an executor.
QW_API int qw_info(qw_ctx*, char* json, size_t cap);
QW_API int qw_device_pci_bus_id(const qw_ctx*, char* id, int cap);
QW_API int qw_load_dense(qw_ctx*, const qw_tensor*, int count);
QW_API int qw_slots_configure(qw_ctx*, const int32_t slots_per_pool[3]);
// Host rows remain valid until qw_slot_table_publish or qw_close returns.
QW_API int qw_slot_fill(qw_ctx*, int layer, int expert, int slot,
                         const void* gate, const void* up, const void* down);
QW_API int qw_slot_table_publish(qw_ctx*);
QW_API int qw_register_expert_memory(void* host, size_t bytes);
QW_API int qw_unregister_expert_memory(void* host);
QW_API int qw_expert_source(qw_ctx*, const void* base, size_t bytes, size_t chunk);
typedef struct {
    int32_t layer, expert, victim, new_slot, old_slot;
    const void* gate;
    const void* up;
    const void* down;
} qw_expert_swap;
QW_API int qw_baseline_mapped_count(qw_ctx*, uint64_t* count);
QW_API int qw_baseline_split_probe(qw_ctx*);
QW_API int qw_baseline_fitted_residency(qw_ctx*, const int32_t* reference,
                                         const uint32_t slots[3], uint64_t expert_budget);
QW_API int qw_adapt_open(qw_ctx*);
QW_API int qw_adapt_counts(qw_ctx*, const uint32_t** counts);
QW_API int qw_adapt_set_counts(qw_ctx*, const uint32_t* counts);
QW_API int qw_adapt_swap(qw_ctx*, qw_expert_swap*, int count, uint32_t boundary);
QW_API int qw_adapt_advance(qw_ctx*, int prefill);
QW_API int qw_adapt_cancel(qw_ctx*);
QW_API int qw_adapt_reset(qw_ctx*);
QW_API int qw_alloc_doorbells(void** host, size_t* bytes);
QW_API void qw_free_doorbells(void* host);
QW_API int qw_set_doorbells(qw_ctx*, void* mapped_host, size_t bytes);
QW_API int qw_alloc_prefill_job(void** host, size_t* bytes);
// Bind a fresh allocation exclusively to one context, or rebind its idle current
// allocation. Pass null/0 to detach. Keep the allocation alive until both the
// context and its CPU workers have finished using it.
QW_API int qw_set_prefill_job(qw_ctx*, void* mapped_host, size_t bytes);
QW_API int qw_prefill_uses_jobs(const qw_ctx*, int rows);
QW_API void qw_warm_mode(qw_ctx*, int mode);
QW_API int qw_slot_witness(qw_ctx*, int32_t* table, size_t entries, uint32_t state[6]);
QW_API int qw_abort_warm_once(qw_ctx*, int stage);
QW_API int qw_restored_weights(qw_ctx*, int32_t slots[6]);
QW_API int qw_prefill_job_probe(qw_ctx*, const int32_t* counts, int experts, const float* mixed, float* down);
// Optional test capture is shaped [3][rows][2048] for FFN inputs of layers 0, 20, 39.
QW_API int qw_prefill_mixed_probe(qw_ctx*, float* out, int rows);
// Test hook: the next batch QSA projection reports a workspace allocation failure.
QW_API int qw_test_prefill_allocation_failure(qw_ctx*);
enum { QW_TEST_ALLOC_GRAPH = 1, QW_TEST_ALLOC_CHECKPOINT = 2, QW_TEST_ALLOC_WINDOW_EVENT = 3 };
QW_API int qw_test_runtime_allocation_failure(qw_ctx*, int point);
QW_API int qw_doorbell_probe(qw_ctx*, int rounds, uint64_t* readings);
QW_API int qw_token_io(qw_ctx*, qw_token_input**, qw_token_output**);
// The optional 40x8 host receipt is valid after a successful decode or ingest.
QW_API int qw_set_route_capture(qw_ctx*, int enable, const uint8_t** receipt);
QW_API int qw_set_eager(qw_ctx*, int eager);
QW_API int qw_profiler(int start);
QW_API int qw_profile_enable(qw_ctx*, int enable);
QW_API int qw_profile_read(qw_ctx*, double* phases, int count, int* tokens);
QW_API int qw_decode(qw_ctx*, qw_token_input* in_pinned, qw_token_output* out_pinned,
                      float* logits_or_null);
QW_API int qw_ingest(qw_ctx*, qw_token_input* in_pinned, qw_token_output* out_pinned);
// k consecutive teacher-forced inputs. On success all k positions are committed.
QW_API int qw_window(qw_ctx*, const qw_token_input* rows, int k,
                      uint32_t* argmax_k, qw_token_output* out);
// Commit a suffix window. With head=1 only its last row is scored.
QW_API int qw_window_prefill(qw_ctx*, const qw_token_input* rows, int k, int head,
                             qw_token_output* out, float* logits);
// Optional diagnostic output contains k contiguous vocabulary rows.
QW_API int qw_window_logits(qw_ctx*, const qw_token_input* rows, int k,
                             uint32_t* argmax_k, qw_token_output* out, float* logits);
// Begin a tentative window. Acceptance commits 0..k leading inputs. Recoverable
// execution errors restore the committed position and discard the window.
// After a late CPU receipt, calls that use or detach the job return QW_EINVAL
// until that generation completes. Keep the mapped job alive through completion.
QW_API int qw_window_begin(qw_ctx*, const qw_token_input* rows, int k,
                            uint32_t* argmax_k, qw_token_output* out, float* logits);
QW_API int qw_window_accept(qw_ctx*, int accepted, qw_token_output* out);
// Callback rows are pinned FP32 logits, valid during the call. first is local
// to rows[0]. With all_logits=0 only the final row is available.
QW_API int qw_prefill(qw_ctx*, const qw_token_input* rows, int T, int all_logits,
                       int (*on_logits)(void* user, const float* rows, int first, int n),
                       void* user, qw_token_output* out);
// nt_override=0 uses the configured classifier. Nonzero overrides are local to the call.
QW_API int qw_prefill_with_nt(qw_ctx*, const qw_token_input* rows, int T, int all_logits,
                               int nt_override,
                               int (*on_logits)(void* user, const float* rows, int first, int n),
                               void* user, qw_token_output* out);
enum { QW_CHECKPOINT_SAVE = 0, QW_CHECKPOINT_RESTORE = 1, QW_CHECKPOINT_RESET = 2 };
QW_API int qw_checkpoint(qw_ctx*, int op, int slot, uint32_t position);
QW_API int qw_op(qw_ctx*, int op, int layer_or_site, const void* in, void* out);
QW_API int qw_stats(qw_ctx*, void* out, size_t bytes);
QW_API int qw_synthetic_depth(qw_ctx*, uint32_t position);

#ifdef __cplusplus
}
#endif
