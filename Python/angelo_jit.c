/* Angelo Native Unboxing JIT for CPython 3.13 (ARM64 / AArch64)
 *
 * Transparently compiles hot loops (via OSR at JUMP_BACKWARD) and hot /
 * self-recursive functions (at RESUME_CHECK) into unboxed native ARM64
 * machine code while preserving:
 *   - 100% cp313 C-API / PyPI binary wheel ABI compatibility (no changes to
 *     PyCodeObject size, .pyc format, or public structs)
 *   - Strict IEEE-754 floating-point semantics (exact fadd/fsub/fmul/fdiv/fcmp,
 *     NaN-safe condition codes, zero-division deopt)
 *   - Exact Python integer semantics (signed int64 overflow checks -> seamless
 *     deopt to CPython arbitrary-precision ints; exact floor division/modulo;
 *     exact shift bounds)
 *   - Exact Python runtime semantics (sys.settrace, sys.monitoring, eval_frame,
 *     periodic eval_breaker signal/GIL checks, RecursionError, IndexError,
 *     monkey-patching / type-version / func-version / dict-version guards,
 *     and pre-iteration state rollback on mid-loop deopt)
 *
 * Disable at runtime with PYTHONANGELOJIT=0.
 */

#include "Python.h"
#include "pycore_angelo_jit.h"

#ifdef ANGELO_NATIVE_JIT

#include "pycore_cell.h"
#include "pycore_code.h"
#include "pycore_dict.h"
#include "pycore_frame.h"
#include "pycore_function.h"
#include "pycore_list.h"
#include "pycore_long.h"
#include "pycore_opcode_metadata.h"
#include "pycore_pystate.h"
#include "pycore_range.h"
#include "pycore_tuple.h"
#include "opcode.h"

#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#ifdef __APPLE__
#  include <libkern/OSCacheControl.h>
#  include <pthread.h>
#endif

/* =========================================================================
 * 1. Configuration, Status Codes, and Global State
 * ========================================================================= */

#define AJ_MAX_LOCALS        24
#define AJ_MAX_SLOTS          8
#define AJ_MAX_CONTAINERS     4
#define AJ_MAX_GUARDS         8
#define AJ_MAX_STACK         16
#define AJ_MAX_BC_LEN       256
#define AJ_MAX_INSNS       4096
#define AJ_MAX_PATCHES      256
#define AJ_SLAB_SIZE       (256U * 1024U)
#define AJ_MAX_TOTAL_BYTES (16U * 1024U * 1024U)
#define AJ_BREAKER_PERIOD  4096

/* Loop cache tag encoding inside JUMP_BACKWARD's 16-bit inline cache word
 * (chosen so CPython's initial_jump_backoff_counter()=0x0104 and
 * adaptive_counter_warmup()=0x0011 are unambiguously treated as uninitialized):
 *   0xFFFF         : blacklisted (uncompilable loop -> 1-cycle skip)
 *   0xA000..0xAFFF : compiled! slot = (tag & 0x0FFF) in g_loop_table[]
 *   0xB001..0xB010 : warming up (counts down to 0xB000)
 *   0xB000         : warmup complete -> compile on next iteration
 *   anything else  : uninitialized -> set to 0xB010
 */
#define AJ_LOOP_WARMUP_INIT  0xB010U
#define AJ_LOOP_WARMUP_DONE  0xB000U
#define AJ_LOOP_COMPILED_TAG 0xA000U
#define AJ_LOOP_COMPILED_MSK 0xF000U
#define AJ_LOOP_SLOT_MSK     0x0FFFU
#define AJ_LOOP_TABLE_CAP    4096U
#define AJ_LOOP_BLACKLIST    0xFFFFU

#define AJ_FUNC_WARMUP        8U
#define AJ_FUNC_BLACKLIST ((void *)(uintptr_t)1)

enum {
    AJ_STATUS_OK             = 0,  /* normal completion / return */
    AJ_STATUS_LOOP_DONE      = 1,  /* FOR_ITER exhausted */
    AJ_STATUS_BREAK          = 2,  /* exited loop via jump to ctx.exit_pc */
    AJ_STATUS_DEOPT_HEADER   = 3,  /* clean deopt at loop header (eval_breaker) */
    AJ_STATUS_DEOPT_ROLLBACK = 4,  /* mid-iteration fault -> restore snap_* */
};

typedef enum {
    AJ_T_UNDEF    = 0,
    AJ_T_INT      = 1,
    AJ_T_FLOAT    = 2,
    AJ_T_BOOL     = 3,
    AJ_T_SLOT_OBJ = 4,
    AJ_T_LIST     = 5,
    AJ_T_TUPLE    = 6,
    AJ_T_RANGE_IT = 7,
    AJ_T_LIST_IT  = 8,
    AJ_T_SELF_FN  = 9,
    AJ_T_METHOD   = 10,
    AJ_T_NONE     = 11,
} AJType;

typedef enum {
    AJ_LOOP_WHILE = 0,
    AJ_LOOP_RANGE = 1,
    AJ_LOOP_LIST  = 2,
    AJ_LOOP_TUPLE = 3,
} AJLoopKind;

/* Runtime context passed in x19 to compiled ARM64 code.
 * Every field is 8-byte aligned and within [0..4095] for single-insn LDR/STR. */
typedef struct {
    int64_t    locals_i64[AJ_MAX_LOCALS];
    double     locals_f64[AJ_MAX_LOCALS];
    int64_t    snap_i64[AJ_MAX_LOCALS];
    double     snap_f64[AJ_MAX_LOCALS];
    int64_t    slots_i64[AJ_MAX_SLOTS];
    double     slots_f64[AJ_MAX_SLOTS];
    int64_t    snap_si64[AJ_MAX_SLOTS];
    double     snap_sf64[AJ_MAX_SLOTS];
    PyObject **cont_items[AJ_MAX_CONTAINERS];
    int64_t    cont_len[AJ_MAX_CONTAINERS];
    uintptr_t *eval_breaker_ptr;
    uintptr_t  expected_instr_ver;
    uintptr_t  pyfloat_type;
    uintptr_t  pylong_type;
    uintptr_t  small_ints_zero;
    uintptr_t  py_false_obj;
    uintptr_t  py_true_obj;
    int64_t    range_start;
    int64_t    range_step;
    int64_t    range_len;
    int64_t    snap_range_start;
    int64_t    snap_range_len;
    int64_t    ret_i64;
    double     ret_f64;
    int64_t    exit_pc;
    int64_t    rec_depth;
    int64_t    breaker_tick;
} AngeloJitCtx;

typedef int64_t (*AngeloJitEntryFn)(AngeloJitCtx *ctx);

typedef struct {
    uint8_t  local_idx;
    uint16_t slot_offset;
    uint32_t tp_version_tag; /* runtime type guard for local_idx */
    uint8_t  val_type;   /* AJ_T_INT or AJ_T_FLOAT */
    uint8_t  written;
    uint8_t  snap_needed;
    int8_t   reg;        /* pinned d8..d15 or x24..x28, or -1 if spilled */
} AJSlotSpec;

typedef struct {
    uint8_t           self_local;
    uint32_t          tp_version_tag;
    PyFunctionObject *callee_func;      /* borrowed; validated AFTER tp_version_tag */
    uint32_t          func_version;
} AJMethodGuard;

typedef struct {
    uint8_t  local_idx;
    uint8_t  kind;       /* AJ_T_LIST or AJ_T_TUPLE */
} AJContSpec;

typedef struct AngeloJitCode {
    uint8_t       is_loop;
    uint8_t       loop_kind;     /* AJLoopKind */
    uint8_t       has_mid_fault;
    uint8_t       is_recursive;
    uint8_t       self_ref_kind; /* 0=none, 1=global_mod, 2=deref_cell */
    uint8_t       self_ref_cell;
    uint16_t      self_ref_mod_idx;
    PyObject     *self_ref_name; /* borrowed from code->co_names */
    uint16_t      native_frame_bytes; /* inner_fsize + max spill_bytes */
    uint8_t       ret_type;      /* AJ_T_INT, AJ_T_FLOAT, AJ_T_BOOL, AJ_T_NONE */
    uint8_t       arg_count;
    uint8_t       nlocals;
    uint8_t       local_types[AJ_MAX_LOCALS];
    uint8_t       local_read[AJ_MAX_LOCALS];
    uint8_t       local_written[AJ_MAX_LOCALS];
    uint8_t       local_snap[AJ_MAX_LOCALS];
    int8_t        local_reg[AJ_MAX_LOCALS]; /* pinned reg or -1 */
    uint8_t       iter_elem_type; /* for FOR_ITER_LIST: AJ_T_INT or AJ_T_FLOAT */

    int           nslots;
    AJSlotSpec    slots[AJ_MAX_SLOTS];
    int           nguards;
    AJMethodGuard guards[AJ_MAX_GUARDS];
    int           nconts;
    AJContSpec    conts[AJ_MAX_CONTAINERS];

    /* Ownership & invalidation */
    PyCodeObject *code;
    uint32_t      co_version;
    _Py_CODEUNIT *jump_instr;
    _Py_CODEUNIT *target_instr;
    int           exhausted_pc;
    uint16_t      table_slot;    /* index in g_loop_table[] if is_loop */
    uint16_t      warmup_calls;  /* for function warmup before compiling */
    uint16_t      miss_count;    /* consecutive runtime guard misses */
    uint8_t       compiled;      /* 0=warmup stub, 1=compiled */
    uint8_t       pending_free;  /* deferred free while active on C stack */
    int32_t       in_use;        /* active execution count */

    AngeloJitEntryFn entry;
    size_t        code_bytes;
} AngeloJitCode;

static inline void
aj_release_code(AngeloJitCode *jc)
{
    if (jc == NULL) return;
    if (jc->in_use > 0) {
        jc->pending_free = 1;
    }
    else {
        PyMem_RawFree(jc);
    }
}

typedef struct AJSlab {
    struct AJSlab *next;
    uint8_t       *mem;
    size_t         size;
    size_t         used;
} AJSlab;

static PyMutex        g_jit_mutex = {0};
static int            g_jit_enabled = -1; /* -1=uninit, 0=off, 1=on */
static AJSlab        *g_slabs = NULL;
static size_t         g_total_code_bytes = 0;
static AngeloJitCode *g_loop_table[AJ_LOOP_TABLE_CAP];
static uint32_t       g_loop_next_slot = 0;
static uint32_t       g_loop_active_count = 0;
static uint32_t       g_loop_high_water = 0;

/* Diagnostic stats */
static uint64_t g_stat_loops_compiled = 0;
static uint64_t g_stat_funcs_compiled = 0;
static uint64_t g_stat_loop_entries   = 0;
static uint64_t g_stat_func_entries   = 0;
static uint64_t g_stat_deopts         = 0;

static inline int
aj_is_enabled(void)
{
    if (__builtin_expect(g_jit_enabled >= 0, 1)) {
        return g_jit_enabled;
    }
    const char *env = getenv("PYTHONANGELOJIT");
    if (env != NULL && (env[0] == '0' || env[0] == 'n' || env[0] == 'N' ||
                        strcmp(env, "false") == 0 || strcmp(env, "off") == 0))
    {
        g_jit_enabled = 0;
    }
    else {
        g_jit_enabled = 1;
    }
    return g_jit_enabled;
}

/* =========================================================================
 * 2. W^X Executable Code Slab Allocator
 * ========================================================================= */

static void *
aj_emit_to_exec(const uint32_t *insns, size_t count, size_t *bytes_out)
{
    size_t bytes = count * sizeof(uint32_t);
    size_t aligned = (bytes + 15U) & ~(size_t)15U;
    if (aligned == 0 || g_total_code_bytes + aligned > AJ_MAX_TOTAL_BYTES) {
        return NULL;
    }

#ifdef __APPLE__
    AJSlab *slab = g_slabs;
    if (slab == NULL || slab->used + aligned > slab->size) {
        size_t sz = aligned > AJ_SLAB_SIZE ? ((aligned + 16383U) & ~(size_t)16383U) : AJ_SLAB_SIZE;
        void *mem = mmap(NULL, sz, PROT_READ | PROT_WRITE | PROT_EXEC,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
        if (mem == MAP_FAILED) {
            return NULL;
        }
        slab = (AJSlab *)PyMem_RawMalloc(sizeof(AJSlab));
        if (slab == NULL) {
            munmap(mem, sz);
            return NULL;
        }
        slab->mem = (uint8_t *)mem;
        slab->size = sz;
        slab->used = 0;
        slab->next = g_slabs;
        g_slabs = slab;
    }
    uint8_t *dst = slab->mem + slab->used;
    if (pthread_jit_write_protect_supported_np()) {
        pthread_jit_write_protect_np(0);
    }
    memcpy(dst, insns, bytes);
    if (pthread_jit_write_protect_supported_np()) {
        pthread_jit_write_protect_np(1);
    }
    sys_icache_invalidate(dst, bytes);
    slab->used += aligned;
    g_total_code_bytes += aligned;
    *bytes_out = bytes;
    return dst;
#else
    /* Strict W^X on Linux aarch64: map RW -> copy -> mprotect RX. */
    size_t page = 65536U;
    size_t sz = (aligned + page - 1U) & ~(page - 1U);
    void *mem = mmap(NULL, sz, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        return NULL;
    }
    memcpy(mem, insns, bytes);
    if (mprotect(mem, sz, PROT_READ | PROT_EXEC) != 0) {
        munmap(mem, sz);
        return NULL;
    }
    __builtin___clear_cache((char *)mem, (char *)mem + bytes);
    AJSlab *slab = (AJSlab *)PyMem_RawMalloc(sizeof(AJSlab));
    if (slab == NULL) {
        munmap(mem, sz);
        return NULL;
    }
    slab->mem = (uint8_t *)mem;
    slab->size = sz;
    slab->used = bytes;
    slab->next = g_slabs;
    g_slabs = slab;
    g_total_code_bytes += sz;
    *bytes_out = bytes;
    return mem;
#endif
}

/* =========================================================================
 * 3. ARM64 Assembler (strict AAPCS64 / Darwin arm64, never touches x18)
 * ========================================================================= */

#define X_CTX   19
#define X_TICK  20   /* eval_breaker countdown (loop) or rec_depth (func) */
#define X_RSTA  21   /* range_start / list_iter_index */
#define X_RSTP  22   /* range_step  / list_iter_items */
#define X_RLEN  23   /* range_len   / list_iter_rem */
/* Pinned int64 locals: x24, x25, x26, x27, x28 (5 registers) */
#define X_PIN0  24
#define AJ_MAX_INT_PINS 5
/* Pinned float64 locals & promoted slots: d8..d15 (8 registers) */
#define D_PIN0   8
#define AJ_MAX_FLT_PINS 8

/* Scratch GPRs (caller-saved; x18 is reserved by Apple Darwin!) */
#define X_TMP0   9
#define X_TMP1  10
#define X_TMP2  11
#define X_TMP3  12
#define X_TMP4  13
#define X_TMP5  14
#define X_TMP6  15
#define X_XZR   31
#define X_SP    31
#define X_FP    29
#define X_LR    30

/* Scratch FPRs (caller-saved) */
#define D_TMP0  16
#define D_TMP1  17
#define D_TMP2  18
#define D_TMP3  19

/* ARM64 condition codes */
#define CC_EQ  0
#define CC_NE  1
#define CC_HS  2  /* unsigned >= */
#define CC_LO  3  /* unsigned <  */
#define CC_MI  4  /* FP <  (false on NaN) */
#define CC_PL  5
#define CC_VS  6  /* signed overflow */
#define CC_VC  7
#define CC_HI  8
#define CC_LS  9  /* FP <= (false on NaN) */
#define CC_GE 10  /* signed >= / FP >= (false on NaN) */
#define CC_LT 11  /* signed <  */
#define CC_GT 12  /* signed >  / FP >  (false on NaN) */
#define CC_LE 13  /* signed <= */

typedef enum {
    PATCH_B = 0,
    PATCH_BL,
    PATCH_BCOND,
    PATCH_CBZ,
    PATCH_CBNZ,
} AJPatchKind;

typedef struct {
    int         insn_idx;
    int         target_label; /* >=0: bc label, <0: special label */
    AJPatchKind kind;
    int         cond_or_reg;
} AJPatch;

/* Special negative label IDs */
#define LBL_DEOPT_ROLLBACK  (-1)
#define LBL_DEOPT_HEADER    (-2)
#define LBL_LOOP_DONE       (-3)
#define LBL_LOOP_BREAK      (-4)
#define LBL_FUNC_RET        (-5)
#define LBL_FUNC_DEOPT      (-6)
#define LBL_FUNC_INNER      (-7)
#define LBL_LOOP_HEADER     (-8)
#define LBL_SPECIAL_COUNT     9

typedef struct {
    uint32_t insns[AJ_MAX_INSNS];
    int      len;
    int      err;
    int      bc_label[AJ_MAX_BC_LEN + 1];
    int      sp_label[LBL_SPECIAL_COUNT];
    AJPatch  patches[AJ_MAX_PATCHES];
    int      npatches;
} Arm64Asm;

static inline void
a_init(Arm64Asm *a)
{
    a->len = 0;
    a->err = 0;
    a->npatches = 0;
    for (int i = 0; i <= AJ_MAX_BC_LEN; i++) a->bc_label[i] = -1;
    for (int i = 0; i < LBL_SPECIAL_COUNT; i++) a->sp_label[i] = -1;
}

static inline void
a_emit(Arm64Asm *a, uint32_t w)
{
    if (a->len >= AJ_MAX_INSNS) {
        a->err = 1;
        return;
    }
    a->insns[a->len++] = w;
}

static inline void
a_bind_special(Arm64Asm *a, int lbl)
{
    int idx = -lbl;
    if (idx > 0 && idx < LBL_SPECIAL_COUNT) {
        a->sp_label[idx] = a->len;
    }
}

static inline void
a_add_patch(Arm64Asm *a, AJPatchKind kind, int target_lbl, int cond_or_reg)
{
    if (a->npatches >= AJ_MAX_PATCHES) {
        a->err = 1;
        return;
    }
    a->patches[a->npatches++] = (AJPatch){ a->len, target_lbl, kind, cond_or_reg };
    a_emit(a, 0xD503201FU); /* NOP placeholder */
}

static inline void a_b(Arm64Asm *a, int lbl)              { a_add_patch(a, PATCH_B, lbl, 0); }
static inline void a_bl(Arm64Asm *a, int lbl)             { a_add_patch(a, PATCH_BL, lbl, 0); }
static inline void a_bcond(Arm64Asm *a, int cc, int lbl)  { a_add_patch(a, PATCH_BCOND, lbl, cc); }
static inline void a_cbz(Arm64Asm *a, int rt, int lbl)    { a_add_patch(a, PATCH_CBZ, lbl, rt); }
static inline void a_cbnz(Arm64Asm *a, int rt, int lbl)   { a_add_patch(a, PATCH_CBNZ, lbl, rt); }

/* Relative branch patcher for short local skips (no hand-counted offsets!) */
static inline int a_skip_begin(Arm64Asm *a) {
    int pos = a->len;
    a_emit(a, 0xD503201FU);
    return pos;
}
static inline void a_skip_end_bcond(Arm64Asm *a, int pos, int cc) {
    int rel = a->len - pos;
    a->insns[pos] = 0x54000000U | (((uint32_t)rel & 0x7FFFFU) << 5) | ((uint32_t)cc & 0xFU);
}
static inline void a_skip_end_cbz(Arm64Asm *a, int pos, int rt) {
    int rel = a->len - pos;
    a->insns[pos] = 0xB4000000U | (((uint32_t)rel & 0x7FFFFU) << 5) | (uint32_t)rt;
}
static inline void a_skip_end_cbnz(Arm64Asm *a, int pos, int rt) {
    int rel = a->len - pos;
    a->insns[pos] = 0xB5000000U | (((uint32_t)rel & 0x7FFFFU) << 5) | (uint32_t)rt;
}

static inline void a_ret(Arm64Asm *a) { a_emit(a, 0xD65F03C0U); }

/* 64-bit integer ALU */
static inline void a_mov(Arm64Asm *a, int rd, int rm) {
    if (rd < 0 || rm < 0 || rd > 31 || rm > 31) { a->err = 1; return; }
    if (rd != rm) a_emit(a, 0xAA0003E0U | ((uint32_t)rm << 16) | (uint32_t)rd);
}
static inline void a_add(Arm64Asm *a, int rd, int rn, int rm)       { a_emit(a, 0x8B000000U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_adds(Arm64Asm *a, int rd, int rn, int rm)      { a_emit(a, 0xAB000000U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_sub(Arm64Asm *a, int rd, int rn, int rm)       { a_emit(a, 0xCB000000U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_subs(Arm64Asm *a, int rd, int rn, int rm)      { a_emit(a, 0xEB000000U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_add_imm(Arm64Asm *a, int rd, int rn, uint32_t imm12)  { a_emit(a, 0x91000000U | ((imm12 & 0xFFFU) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_sub_imm(Arm64Asm *a, int rd, int rn, uint32_t imm12)  { a_emit(a, 0xD1000000U | ((imm12 & 0xFFFU) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_adds_imm(Arm64Asm *a, int rd, int rn, uint32_t imm12) { a_emit(a, 0xB1000000U | ((imm12 & 0xFFFU) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_subs_imm(Arm64Asm *a, int rd, int rn, uint32_t imm12) { a_emit(a, 0xF1000000U | ((imm12 & 0xFFFU) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_cmp(Arm64Asm *a, int rn, int rm)               { a_subs(a, X_XZR, rn, rm); }
static inline void a_cmp_imm(Arm64Asm *a, int rn, uint32_t imm12)   { a_subs_imm(a, X_XZR, rn, imm12); }
static inline void a_mul(Arm64Asm *a, int rd, int rn, int rm)       { a_emit(a, 0x9B007C00U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_smulh(Arm64Asm *a, int rd, int rn, int rm)     { a_emit(a, 0x9B407C00U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_sdiv(Arm64Asm *a, int rd, int rn, int rm)      { a_emit(a, 0x9AC00C00U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_msub(Arm64Asm *a, int rd, int rn, int rm, int ra) { a_emit(a, 0x9B008000U | ((uint32_t)rm << 16) | ((uint32_t)ra << 10) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_and(Arm64Asm *a, int rd, int rn, int rm)       { a_emit(a, 0x8A000000U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_orr(Arm64Asm *a, int rd, int rn, int rm)       { a_emit(a, 0xAA000000U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_eor(Arm64Asm *a, int rd, int rn, int rm)       { a_emit(a, 0xCA000000U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_mvn(Arm64Asm *a, int rd, int rm)               { a_emit(a, 0xAA2003E0U | ((uint32_t)rm << 16) | (uint32_t)rd); }
static inline void a_lslv(Arm64Asm *a, int rd, int rn, int rm)      { a_emit(a, 0x9AC02000U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_asrv(Arm64Asm *a, int rd, int rn, int rm)      { a_emit(a, 0x9AC02800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_cmp_asr63(Arm64Asm *a, int rn, int rm)         { a_emit(a, 0xEB80FC1FU | ((uint32_t)rm << 16) | ((uint32_t)rn << 5)); }
static inline void a_cset(Arm64Asm *a, int rd, int cc)              { a_emit(a, 0x9A9F07E0U | ((uint32_t)(cc ^ 1) << 12) | (uint32_t)rd); }
static inline void a_and_imm3(Arm64Asm *a, int rd, int rn)          { /* AND Xd, Xn, #3 (N=1, immr=0, imms=1) */ a_emit(a, 0x92400400U | ((uint32_t)rn << 5) | (uint32_t)rd); }

static void
a_mov_imm64(Arm64Asm *a, int rd, int64_t val)
{
    uint64_t u = (uint64_t)val;
    if (u == 0) {
        a_emit(a, 0xD2800000U | (uint32_t)rd);
        return;
    }
    if (val < 0 && val >= -65536) {
        uint16_t inv = (uint16_t)(~u);
        a_emit(a, 0x92800000U | ((uint32_t)inv << 5) | (uint32_t)rd);
        return;
    }
    int emitted = 0;
    for (int hw = 0; hw < 4; hw++) {
        uint16_t chunk = (uint16_t)((u >> (hw * 16)) & 0xFFFFU);
        if (chunk != 0 || (!emitted && hw == 3)) {
            if (!emitted) {
                a_emit(a, 0xD2800000U | ((uint32_t)hw << 21) | ((uint32_t)chunk << 5) | (uint32_t)rd);
                emitted = 1;
            }
            else {
                a_emit(a, 0xF2800000U | ((uint32_t)hw << 21) | ((uint32_t)chunk << 5) | (uint32_t)rd);
            }
        }
    }
}

/* 64-bit IEEE-754 double ALU */
static inline void a_fmov(Arm64Asm *a, int dd, int dn) {
    if (dd < 0 || dn < 0 || dd > 31 || dn > 31) { a->err = 1; return; }
    if (dd != dn) a_emit(a, 0x1E604000U | ((uint32_t)dn << 5) | (uint32_t)dd);
}
static inline void a_fmov_dx(Arm64Asm *a, int dd, int xn)           { a_emit(a, 0x9E670000U | ((uint32_t)xn << 5) | (uint32_t)dd); }
static inline void a_scvtf(Arm64Asm *a, int dd, int xn)             { a_emit(a, 0x9E620000U | ((uint32_t)xn << 5) | (uint32_t)dd); }
static inline void a_fadd(Arm64Asm *a, int dd, int dn, int dm)      { a_emit(a, 0x1E602800U | ((uint32_t)dm << 16) | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_fsub(Arm64Asm *a, int dd, int dn, int dm)      { a_emit(a, 0x1E603800U | ((uint32_t)dm << 16) | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_fmul(Arm64Asm *a, int dd, int dn, int dm)      { a_emit(a, 0x1E600800U | ((uint32_t)dm << 16) | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_fdiv(Arm64Asm *a, int dd, int dn, int dm)      { a_emit(a, 0x1E601800U | ((uint32_t)dm << 16) | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_fneg(Arm64Asm *a, int dd, int dn)              { a_emit(a, 0x1E614000U | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_fcmp(Arm64Asm *a, int dn, int dm)              { a_emit(a, 0x1E602000U | ((uint32_t)dm << 16) | ((uint32_t)dn << 5)); }
static inline void a_fcmp0(Arm64Asm *a, int dn)                     { a_emit(a, 0x1E602008U | ((uint32_t)dn << 5)); }

static inline void
a_mov_f64(Arm64Asm *a, int dd, double val)
{
    uint64_t bits;
    memcpy(&bits, &val, sizeof(bits));
    a_mov_imm64(a, X_TMP0, (int64_t)bits);
    a_fmov_dx(a, dd, X_TMP0);
}

/* Load / Store */
static inline void a_ldr(Arm64Asm *a, int rt, int rn, size_t off)   { a_emit(a, 0xF9400000U | ((uint32_t)(off >> 3) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt); }
static inline void a_str(Arm64Asm *a, int rt, int rn, size_t off)   { a_emit(a, 0xF9000000U | ((uint32_t)(off >> 3) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt); }
static inline void a_ldr_w(Arm64Asm *a, int rt, int rn, size_t off) { a_emit(a, 0xB9400000U | ((uint32_t)(off >> 2) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt); }
static inline void a_ldrsw(Arm64Asm *a, int rt, int rn, size_t off) { a_emit(a, 0xB9800000U | ((uint32_t)(off >> 2) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt); }
static inline void a_ldr_d(Arm64Asm *a, int dt, int rn, size_t off) { a_emit(a, 0xFD400000U | ((uint32_t)(off >> 3) << 10) | ((uint32_t)rn << 5) | (uint32_t)dt); }
static inline void a_str_d(Arm64Asm *a, int dt, int rn, size_t off) { a_emit(a, 0xFD000000U | ((uint32_t)(off >> 3) << 10) | ((uint32_t)rn << 5) | (uint32_t)dt); }
static inline void a_ldr_idx8(Arm64Asm *a, int rt, int rn, int rm)  { a_emit(a, 0xF8607800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rt); }
static inline void a_str_idx8(Arm64Asm *a, int rt, int rn, int rm)  { a_emit(a, 0xF8207800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rt); }

static inline void a_stp_pre(Arm64Asm *a, int r1, int r2, int simm_bytes)  { a_emit(a, 0xA9800000U | (((uint32_t)(simm_bytes >> 3) & 0x7FU) << 15) | ((uint32_t)r2 << 10) | (31U << 5) | (uint32_t)r1); }
static inline void a_ldp_post(Arm64Asm *a, int r1, int r2, int simm_bytes) { a_emit(a, 0xA8C00000U | (((uint32_t)(simm_bytes >> 3) & 0x7FU) << 15) | ((uint32_t)r2 << 10) | (31U << 5) | (uint32_t)r1); }
static inline void a_stp_off(Arm64Asm *a, int r1, int r2, int off_bytes)   { a_emit(a, 0xA9000000U | (((uint32_t)(off_bytes >> 3) & 0x7FU) << 15) | ((uint32_t)r2 << 10) | (31U << 5) | (uint32_t)r1); }
static inline void a_ldp_off(Arm64Asm *a, int r1, int r2, int off_bytes)   { a_emit(a, 0xA9400000U | (((uint32_t)(off_bytes >> 3) & 0x7FU) << 15) | ((uint32_t)r2 << 10) | (31U << 5) | (uint32_t)r1); }
static inline void a_stp_d_off(Arm64Asm *a, int d1, int d2, int off_bytes) { a_emit(a, 0x6D000000U | (((uint32_t)(off_bytes >> 3) & 0x7FU) << 15) | ((uint32_t)d2 << 10) | (31U << 5) | (uint32_t)d1); }
static inline void a_ldp_d_off(Arm64Asm *a, int d1, int d2, int off_bytes) { a_emit(a, 0x6D400000U | (((uint32_t)(off_bytes >> 3) & 0x7FU) << 15) | ((uint32_t)d2 << 10) | (31U << 5) | (uint32_t)d1); }

static int
a_finalize_patches(Arm64Asm *a)
{
    if (a->err) {
        return -1;
    }
    for (int i = 0; i < a->npatches; i++) {
        AJPatch p = a->patches[i];
        int target = (p.target_label >= 0)
            ? a->bc_label[p.target_label]
            : a->sp_label[-p.target_label];
        if (target < 0) {
            return -1;
        }
        int rel = target - p.insn_idx;
        switch (p.kind) {
        case PATCH_B:
            a->insns[p.insn_idx] = 0x14000000U | ((uint32_t)rel & 0x03FFFFFFU);
            break;
        case PATCH_BL:
            a->insns[p.insn_idx] = 0x94000000U | ((uint32_t)rel & 0x03FFFFFFU);
            break;
        case PATCH_BCOND:
            if (rel < -(1 << 18) || rel >= (1 << 18)) return -1;
            a->insns[p.insn_idx] = 0x54000000U | (((uint32_t)rel & 0x7FFFFU) << 5) | ((uint32_t)p.cond_or_reg & 0xFU);
            break;
        case PATCH_CBZ:
            if (rel < -(1 << 18) || rel >= (1 << 18)) return -1;
            a->insns[p.insn_idx] = 0xB4000000U | (((uint32_t)rel & 0x7FFFFU) << 5) | (uint32_t)p.cond_or_reg;
            break;
        case PATCH_CBNZ:
            if (rel < -(1 << 18) || rel >= (1 << 18)) return -1;
            a->insns[p.insn_idx] = 0xB5000000U | (((uint32_t)rel & 0x7FFFFU) << 5) | (uint32_t)p.cond_or_reg;
            break;
        }
    }
    return 0;
}

/* =========================================================================
 * 4. Unboxing & Boxing Runtime Helpers (Exact Type Safety, Zero Leaks)
 * ========================================================================= */

static inline int
aj_unbox_i64(PyObject *obj, int64_t *out)
{
    if (obj == NULL || !PyLong_CheckExact(obj)) {
        return 0;
    }
    PyLongObject *lo = (PyLongObject *)obj;
    if (_PyLong_IsCompact(lo)) {
        *out = (int64_t)_PyLong_CompactValue(lo);
        return 1;
    }
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return 0;
    }
    *out = (int64_t)v;
    return 1;
}

static inline int
aj_unbox_f64(PyObject *obj, double *out)
{
    if (obj == NULL || !PyFloat_CheckExact(obj)) {
        return 0;
    }
    *out = PyFloat_AS_DOUBLE(obj);
    return 1;
}

static inline PyObject *
aj_box_i64(int64_t val)
{
    if (_PY_IS_SMALL_INT(val)) {
        return Py_NewRef((PyObject *)&_PyLong_SMALL_INTS[_PY_NSMALLNEGINTS + val]);
    }
    return PyLong_FromLongLong((long long)val);
}

static inline int
aj_store_local_i64(PyObject **slot, int64_t val)
{
    if (_PY_IS_SMALL_INT(val)) {
        PyObject *o = Py_NewRef((PyObject *)&_PyLong_SMALL_INTS[_PY_NSMALLNEGINTS + val]);
        Py_XSETREF(*slot, o);
        return 0;
    }
    PyObject *cur = *slot;
    if (cur != NULL && PyLong_CheckExact(cur) &&
        !_Py_IsImmortal(cur) && Py_REFCNT(cur) == 1 &&
        _PyLong_IsCompact((PyLongObject *)cur))
    {
        uint64_t absv = (val < 0) ? (uint64_t)(-(val + 1)) + 1ULL : (uint64_t)val;
        if (absv < (uint64_t)PyLong_BASE) {
            PyLongObject *lo = (PyLongObject *)cur;
            lo->long_value.lv_tag = ((size_t)1 << NON_SIZE_BITS) | (val < 0 ? SIGN_NEGATIVE : 0U);
            lo->long_value.ob_digit[0] = (digit)absv;
            return 0;
        }
    }
    PyObject *o = PyLong_FromLongLong((long long)val);
    if (o == NULL) {
        return -1;
    }
    Py_XSETREF(*slot, o);
    return 0;
}

static inline int
aj_store_local_f64(PyObject **slot, double val)
{
    PyObject *cur = *slot;
    if (cur != NULL && PyFloat_CheckExact(cur) &&
        !_Py_IsImmortal(cur) && Py_REFCNT(cur) == 1)
    {
        ((PyFloatObject *)cur)->ob_fval = val;
        return 0;
    }
    PyObject *o = PyFloat_FromDouble(val);
    if (o == NULL) {
        return -1;
    }
    Py_XSETREF(*slot, o);
    return 0;
}

/* =========================================================================
 * 5. ARM64 Codegen Primitives (Overflow-Safe Int, IEEE-754 Float, Subscript)
 * ========================================================================= */

static void
a_load_local(Arm64Asm *a, const AngeloJitCode *jc, int slot, int dst_reg)
{
    uint8_t t = jc->local_types[slot];
    int8_t pin = jc->local_reg[slot];
    if (t == AJ_T_FLOAT) {
        if (pin >= 0) a_fmov(a, dst_reg, pin);
        else a_ldr_d(a, dst_reg, X_CTX, offsetof(AngeloJitCtx, locals_f64) + (size_t)slot * 8U);
    }
    else {
        if (pin >= 0) a_mov(a, dst_reg, pin);
        else a_ldr(a, dst_reg, X_CTX, offsetof(AngeloJitCtx, locals_i64) + (size_t)slot * 8U);
    }
}

static void
a_store_local(Arm64Asm *a, const AngeloJitCode *jc, int slot, int src_reg)
{
    uint8_t t = jc->local_types[slot];
    int8_t pin = jc->local_reg[slot];
    if (t == AJ_T_FLOAT) {
        if (pin >= 0) a_fmov(a, pin, src_reg);
        else a_str_d(a, src_reg, X_CTX, offsetof(AngeloJitCtx, locals_f64) + (size_t)slot * 8U);
    }
    else {
        if (pin >= 0) a_mov(a, pin, src_reg);
        else a_str(a, src_reg, X_CTX, offsetof(AngeloJitCtx, locals_i64) + (size_t)slot * 8U);
    }
}

static void
a_load_slot(Arm64Asm *a, const AngeloJitCode *jc, int sidx, int dst_reg)
{
    const AJSlotSpec *sp = &jc->slots[sidx];
    if (sp->val_type == AJ_T_FLOAT) {
        if (sp->reg >= 0) a_fmov(a, dst_reg, sp->reg);
        else a_ldr_d(a, dst_reg, X_CTX, offsetof(AngeloJitCtx, slots_f64) + (size_t)sidx * 8U);
    }
    else {
        if (sp->reg >= 0) a_mov(a, dst_reg, sp->reg);
        else a_ldr(a, dst_reg, X_CTX, offsetof(AngeloJitCtx, slots_i64) + (size_t)sidx * 8U);
    }
}

static void
a_store_slot(Arm64Asm *a, const AngeloJitCode *jc, int sidx, int src_reg)
{
    const AJSlotSpec *sp = &jc->slots[sidx];
    if (sp->val_type == AJ_T_FLOAT) {
        if (sp->reg >= 0) a_fmov(a, sp->reg, src_reg);
        else a_str_d(a, src_reg, X_CTX, offsetof(AngeloJitCtx, slots_f64) + (size_t)sidx * 8U);
    }
    else {
        if (sp->reg >= 0) a_mov(a, sp->reg, src_reg);
        else a_str(a, src_reg, X_CTX, offsetof(AngeloJitCtx, slots_i64) + (size_t)sidx * 8U);
    }
}

/* Emit exact int64 binary op (dst = lhs op rhs); branches to deopt_lbl on overflow/div0/negshift. */
static int
a_emit_int_binop(Arm64Asm *a, int base_op, int dst, int lhs, int rhs, int deopt_lbl)
{
    switch (base_op) {
    case NB_ADD:
        a_adds(a, dst, lhs, rhs);
        a_bcond(a, CC_VS, deopt_lbl);
        return 1;
    case NB_SUBTRACT:
        a_subs(a, dst, lhs, rhs);
        a_bcond(a, CC_VS, deopt_lbl);
        return 1;
    case NB_MULTIPLY:
        a_mul(a, X_TMP0, lhs, rhs);
        a_smulh(a, X_TMP1, lhs, rhs);
        a_cmp_asr63(a, X_TMP1, X_TMP0);
        a_bcond(a, CC_NE, deopt_lbl);
        a_mov(a, dst, X_TMP0);
        return 1;
    case NB_AND:
        a_and(a, dst, lhs, rhs);
        return 1;
    case NB_OR:
        a_orr(a, dst, lhs, rhs);
        return 1;
    case NB_XOR:
        a_eor(a, dst, lhs, rhs);
        return 1;
    case NB_RSHIFT: {
        /* Python: negative shift raises ValueError -> deopt; shift >= 63 clamps to sign bit. */
        a_cmp_imm(a, rhs, 0);
        a_bcond(a, CC_LT, deopt_lbl);
        a_mov(a, X_TMP0, rhs);
        a_cmp_imm(a, X_TMP0, 63);
        int sk = a_skip_begin(a);
        a_mov_imm64(a, X_TMP0, 63);
        a_skip_end_bcond(a, sk, CC_LE);
        a_asrv(a, dst, lhs, X_TMP0);
        return 1;
    }
    case NB_LSHIFT:
        /* Reject shift < 0 or shift >= 63; verify (lhs << rhs) >> rhs == lhs (no overflow). */
        a_cmp_imm(a, rhs, 63);
        a_bcond(a, CC_HS, deopt_lbl); /* unsigned >= 63 catches < 0 too! */
        a_lslv(a, X_TMP0, lhs, rhs);
        a_asrv(a, X_TMP1, X_TMP0, rhs);
        a_cmp(a, X_TMP1, lhs);
        a_bcond(a, CC_NE, deopt_lbl);
        a_mov(a, dst, X_TMP0);
        return 1;
    case NB_FLOOR_DIVIDE:
    case NB_REMAINDER: {
        /* Reject b == 0 or (a == INT64_MIN && b == -1) -> deopt. */
        a_cbz(a, rhs, deopt_lbl);
        a_mov_imm64(a, X_TMP2, INT64_MIN);
        a_cmp(a, lhs, X_TMP2);
        int sk_min = a_skip_begin(a);
        a_adds_imm(a, X_XZR, rhs, 1); /* cmp rhs, -1 */
        a_bcond(a, CC_EQ, deopt_lbl);
        a_skip_end_bcond(a, sk_min, CC_NE);
        /* q = sdiv(a, b); r = a - q * b */
        a_sdiv(a, X_TMP0, lhs, rhs);
        a_msub(a, X_TMP1, X_TMP0, rhs, lhs);
        /* Python floor semantics: if (r != 0 && (a ^ b) < 0) { q -= 1; r += b; } */
        int sk_r0 = a_skip_begin(a);
        a_eor(a, X_TMP2, lhs, rhs);
        a_cmp_imm(a, X_TMP2, 0);
        int sk_ge = a_skip_begin(a);
        a_sub_imm(a, X_TMP0, X_TMP0, 1);
        a_add(a, X_TMP1, X_TMP1, rhs);
        a_skip_end_bcond(a, sk_ge, CC_GE);
        a_skip_end_cbz(a, sk_r0, X_TMP1);
        a_mov(a, dst, (base_op == NB_FLOOR_DIVIDE) ? X_TMP0 : X_TMP1);
        return 1;
    }
    default:
        return 0;
    }
}

/* Exact int64 -> double conversion: deopt if |xn| > 2^53 so int/int true
 * division and mixed int/float comparisons never suffer double-rounding or
 * precision loss relative to Python arbitrary-precision semantics. */
static void
a_emit_scvtf_exact(Arm64Asm *a, int dd, int xn, int deopt_lbl)
{
    a_mov_imm64(a, X_TMP0, (int64_t)(1ULL << 53));
    a_add(a, X_TMP1, xn, X_TMP0);
    a_add(a, X_TMP2, X_TMP0, X_TMP0); /* 2^54 */
    a_cmp(a, X_TMP1, X_TMP2);
    a_bcond(a, CC_HI, deopt_lbl);
    a_scvtf(a, dd, xn);
}

/* Emit exact IEEE-754 float64 binary op (dst = lhs op rhs). */
static int
a_emit_flt_binop(Arm64Asm *a, int base_op, int dst, int lhs, int rhs, int deopt_lbl)
{
    switch (base_op) {
    case NB_ADD:
        a_fadd(a, dst, lhs, rhs);
        return 1;
    case NB_SUBTRACT:
        a_fsub(a, dst, lhs, rhs);
        return 1;
    case NB_MULTIPLY:
        a_fmul(a, dst, lhs, rhs);
        return 1;
    case NB_TRUE_DIVIDE:
        a_fcmp0(a, rhs);
        a_bcond(a, CC_EQ, deopt_lbl); /* raises ZeroDivisionError in CPython */
        a_fdiv(a, dst, lhs, rhs);
        return 1;
    default:
        return 0;
    }
}

/* Map CPython compare op (oparg >> 5) to ARM64 condition code. */
static int
aj_cmp_to_arm_cc(int cmp_op, int is_float)
{
    if (!is_float) {
        switch (cmp_op) {
        case Py_LT: return CC_LT;
        case Py_LE: return CC_LE;
        case Py_EQ: return CC_EQ;
        case Py_NE: return CC_NE;
        case Py_GT: return CC_GT;
        case Py_GE: return CC_GE;
        default: return -1;
        }
    }
    /* ARM64 fcmp sets NZCV=0011 on NaN:
     * MI (N=1), LS (C=0||Z=1), EQ (Z=1), GT (Z=0&&N==V), GE (N==V) are ALL false on NaN;
     * NE (Z=0) is true on NaN. 100% IEEE-754 exact! */
    switch (cmp_op) {
    case Py_LT: return CC_MI;
    case Py_LE: return CC_LS;
    case Py_EQ: return CC_EQ;
    case Py_NE: return CC_NE;
    case Py_GT: return CC_GT;
    case Py_GE: return CC_GE;
    default: return -1;
    }
}

/* Unbox a PyObject* in x_obj into dst (double if want_float, int64 otherwise); deopt on mismatch. */
static void
a_emit_unbox_obj(Arm64Asm *a, int x_obj, int want_float, int dst, int deopt_lbl)
{
    a_ldr(a, X_TMP1, x_obj, offsetof(PyObject, ob_type));
    if (want_float) {
        a_ldr(a, X_TMP2, X_CTX, offsetof(AngeloJitCtx, pyfloat_type));
        a_cmp(a, X_TMP1, X_TMP2);
        a_bcond(a, CC_NE, deopt_lbl);
        a_ldr_d(a, dst, x_obj, offsetof(PyFloatObject, ob_fval));
    }
    else {
        a_ldr(a, X_TMP2, X_CTX, offsetof(AngeloJitCtx, pylong_type));
        a_cmp(a, X_TMP1, X_TMP2);
        a_bcond(a, CC_NE, deopt_lbl);
        a_ldr(a, X_TMP1, x_obj, offsetof(PyLongObject, long_value.lv_tag));
        a_cmp_imm(a, X_TMP1, (2U << NON_SIZE_BITS));
        a_bcond(a, CC_HS, deopt_lbl);
        a_ldr_w(a, X_TMP2, x_obj, offsetof(PyLongObject, long_value.ob_digit));
        a_and_imm3(a, X_TMP1, X_TMP1);
        a_mov_imm64(a, X_TMP3, 1);
        a_sub(a, X_TMP1, X_TMP3, X_TMP1); /* +1, 0, or -1 */
        a_mul(a, dst, X_TMP2, X_TMP1);
    }
}

/* Emit bounds-checked list/tuple subscript: idx_reg in GPR, cont_idx in ctx->cont_items/len. */
static void
a_emit_cont_subscr(Arm64Asm *a, int cont_idx, int idx_reg, int want_float, int dst, int deopt_lbl)
{
    a_ldr(a, X_TMP4, X_CTX, offsetof(AngeloJitCtx, cont_len) + (size_t)cont_idx * 8U);
    a_mov(a, X_TMP0, idx_reg);
    /* Support Python negative indexing: if (idx < 0) idx += len */
    a_cmp_imm(a, X_TMP0, 0);
    int sk_pos = a_skip_begin(a);
    a_add(a, X_TMP0, X_TMP0, X_TMP4);
    a_skip_end_bcond(a, sk_pos, CC_GE);
    /* Unsigned bounds check catches both idx < 0 (after +len) and idx >= len */
    a_cmp(a, X_TMP0, X_TMP4);
    a_bcond(a, CC_HS, deopt_lbl);
    a_ldr(a, X_TMP5, X_CTX, offsetof(AngeloJitCtx, cont_items) + (size_t)cont_idx * 8U);
    a_ldr_idx8(a, X_TMP0, X_TMP5, X_TMP0); /* PyObject *elem = ob_item[idx] */
    a_emit_unbox_obj(a, X_TMP0, want_float, dst, deopt_lbl);
}

/* =========================================================================
 * 6. Bytecode Analyzer + Type Inference + Code Generator
 * ========================================================================= */

typedef struct {
    uint8_t type;
    /* Extra compile-time info for constants/methods/slots/containers */
    uint8_t local_idx;
    uint8_t cont_idx;
    uint8_t method_guard_idx;
    int     is_const_i64;
    int64_t const_i64;
} AJStackVal;

/* Record or verify a CFG merge point (stack depth, types, registers, and definite defs). */
static int
aj_merge_edge(
    int *seen_sp,
    AJStackVal (*merge_stk)[AJ_MAX_STACK],
    int (*merge_sreg)[AJ_MAX_STACK],
    uint32_t *merge_def,
    int tgt,
    int sp,
    const AJStackVal *stk,
    const int *sreg,
    uint32_t def_locals)
{
    if (seen_sp[tgt] < 0) {
        seen_sp[tgt] = sp;
        if (merge_def != NULL) merge_def[tgt] = def_locals;
        for (int k = 0; k < sp; k++) {
            merge_stk[tgt][k] = stk[k];
            merge_sreg[tgt][k] = sreg[k];
        }
        return 1;
    }
    if (seen_sp[tgt] != sp) {
        return 0;
    }
    if (merge_def != NULL) {
        merge_def[tgt] &= def_locals;
    }
    for (int k = 0; k < sp; k++) {
        if (merge_stk[tgt][k].type != stk[k].type ||
            merge_sreg[tgt][k] != sreg[k])
        {
            return 0;
        }
        if ((stk[k].type == AJ_T_SLOT_OBJ && merge_stk[tgt][k].local_idx != stk[k].local_idx) ||
            ((stk[k].type == AJ_T_LIST || stk[k].type == AJ_T_TUPLE) && merge_stk[tgt][k].cont_idx != stk[k].cont_idx) ||
            (stk[k].type == AJ_T_METHOD && merge_stk[tgt][k].method_guard_idx != stk[k].method_guard_idx))
        {
            return 0;
        }
        if (merge_stk[tgt][k].is_const_i64 != stk[k].is_const_i64 ||
            merge_stk[tgt][k].const_i64 != stk[k].const_i64)
        {
            merge_stk[tgt][k].is_const_i64 = 0;
        }
    }
    return 1;
}

/* Find or register a promoted __slots__ field (self_local, tp_version_tag, slot_offset, val_type). */
static int
aj_get_or_add_slot(AngeloJitCode *jc, uint8_t local_idx, uint32_t tp_ver,
                   uint16_t slot_off, uint8_t val_type, int is_write)
{
    if (tp_ver == 0) {
        return -1;
    }
    for (int i = 0; i < jc->nslots; i++) {
        if (jc->slots[i].local_idx == local_idx &&
            jc->slots[i].slot_offset == slot_off)
        {
            if (jc->slots[i].val_type != val_type ||
                jc->slots[i].tp_version_tag != tp_ver)
            {
                return -1; /* conflicting types or receiver classes for same slot */
            }
            if (is_write) jc->slots[i].written = 1;
            return i;
        }
        if (jc->slots[i].local_idx == local_idx &&
            jc->slots[i].tp_version_tag != tp_ver)
        {
            return -1;
        }
    }
    if (jc->nslots >= AJ_MAX_SLOTS) {
        return -1;
    }
    int idx = jc->nslots++;
    jc->slots[idx].local_idx = local_idx;
    jc->slots[idx].slot_offset = slot_off;
    jc->slots[idx].tp_version_tag = tp_ver;
    jc->slots[idx].val_type = val_type;
    jc->slots[idx].written = (uint8_t)is_write;
    jc->slots[idx].snap_needed = 0;
    jc->slots[idx].reg = -1;
    return idx;
}

static int
aj_get_or_add_cont(AngeloJitCode *jc, uint8_t local_idx, uint8_t kind)
{
    for (int i = 0; i < jc->nconts; i++) {
        if (jc->conts[i].local_idx == local_idx) {
            return (jc->conts[i].kind == kind) ? i : -1;
        }
    }
    if (jc->nconts >= AJ_MAX_CONTAINERS) {
        return -1;
    }
    int idx = jc->nconts++;
    jc->conts[idx].local_idx = local_idx;
    jc->conts[idx].kind = kind;
    return idx;
}

static int
aj_get_or_add_guard(AngeloJitCode *jc, uint8_t self_local, uint32_t tp_ver,
                    PyFunctionObject *callee)
{
    if (tp_ver == 0 || callee == NULL || callee->func_version == 0) {
        return -1;
    }
    for (int i = 0; i < jc->nguards; i++) {
        if (jc->guards[i].self_local == self_local &&
            jc->guards[i].callee_func == callee)
        {
            return (jc->guards[i].tp_version_tag == tp_ver) ? i : -1;
        }
    }
    if (jc->nguards >= AJ_MAX_GUARDS) {
        return -1;
    }
    int idx = jc->nguards++;
    jc->guards[idx].self_local = self_local;
    jc->guards[idx].tp_version_tag = tp_ver;
    jc->guards[idx].callee_func = callee;
    jc->guards[idx].func_version = callee->func_version;
    return idx;
}

static inline uint8_t
aj_base_opcode(uint8_t op)
{
    return _PyOpcode_Deopt[op];
}

static inline int
aj_instr_size(uint8_t op)
{
    return 1 + _PyOpcode_Caches[aj_base_opcode(op)];
}

/* Check if a leaf method callee can be straight-line inlined into a loop/function,
 * and determine its slot accesses and return type (analyze_only=1) or emit ARM64 (a != NULL). */
static int
aj_inline_leaf_method(
    AngeloJitCode *jc,
    _PyInterpreterFrame *frame,
    PyFunctionObject *callee,
    uint8_t self_local,
    int nargs,
    const AJStackVal *arg_vals,
    const int *arg_regs,
    Arm64Asm *a,          /* NULL during analysis pass */
    int deopt_lbl,
    AJStackVal *ret_val_out,
    int *ret_reg_out,
    int *callee_faulted_out)
{
    *callee_faulted_out = 0;
    PyCodeObject *cco = (PyCodeObject *)PyFunction_GET_CODE(callee);
    if (cco == NULL || cco->_co_monitoring != NULL) return 0;
    if ((cco->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) != 0)
        return 0;
    if (cco->co_kwonlyargcount != 0 || cco->co_nfreevars != 0 || cco->co_ncellvars != 0)
        return 0;
    if (cco->co_argcount != nargs + 1 || cco->co_nlocals > 8)
        return 0;

    int clen = (int)Py_SIZE(cco);
    if (clen > 128) return 0;
    _Py_CODEUNIT *ccode = _PyCode_CODE(cco);

    /* Callee virtual locals: 0 = self, 1..nargs = args, rest = temp locals */
    AJStackVal cloc[8];
    int cloc_reg[8];
    memset(cloc, 0, sizeof(cloc));
    for (int i = 0; i < 8; i++) cloc_reg[i] = -1;
    cloc[0].type = AJ_T_SLOT_OBJ;
    cloc[0].local_idx = self_local;
    for (int i = 0; i < nargs; i++) {
        cloc[i + 1] = arg_vals[i];
        if (a != NULL) {
            cloc_reg[i + 1] = arg_regs[i];
        }
    }

    AJStackVal stk[AJ_MAX_STACK];
    int sreg[AJ_MAX_STACK];
    int sp = 0;
    /* Use scratch registers starting above caller's live stack regs (use D_TMP0..3 / X_TMP0..6 or caller's regs) */
    /* We allocate fresh expression regs from caller's base pool passed in *ret_reg_out (base_x, base_d encoded) */
    int base_x = (a != NULL) ? ((*ret_reg_out) & 0xFF) : 0;
    int base_d = (a != NULL) ? (((*ret_reg_out) >> 8) & 0xFF) : 0;
    int cur_x = base_x;
    int cur_d = base_d;

    int pc = 0;
    while (pc < clen) {
        uint8_t op = ccode[pc].op.code;
        uint8_t arg = ccode[pc].op.arg;
        int sz = aj_instr_size(op);
        if (op == EXTENDED_ARG) return 0;

        switch (op) {
        case NOP:
        case RESUME:
        case RESUME_CHECK:
            break;

        case LOAD_FAST:
        case LOAD_FAST_CHECK:
            if (arg >= 8 || cloc[arg].type == AJ_T_UNDEF || sp >= AJ_MAX_STACK) return 0;
            stk[sp] = cloc[arg];
            if (a != NULL) {
                if (stk[sp].type == AJ_T_FLOAT) {
                    if (cur_d > 7) return 0;
                    sreg[sp] = cur_d++;
                    a_fmov(a, sreg[sp], cloc_reg[arg]);
                }
                else if (stk[sp].type == AJ_T_INT || stk[sp].type == AJ_T_BOOL) {
                    if (cur_x > 7) return 0;
                    sreg[sp] = cur_x++;
                    a_mov(a, sreg[sp], cloc_reg[arg]);
                }
                else {
                    sreg[sp] = -1;
                }
            }
            sp++;
            break;

        case LOAD_FAST_LOAD_FAST: {
            uint8_t a1 = arg >> 4, a2 = arg & 15;
            if (a1 >= 8 || a2 >= 8 || cloc[a1].type == AJ_T_UNDEF || cloc[a2].type == AJ_T_UNDEF || sp + 2 > AJ_MAX_STACK)
                return 0;
            uint8_t pair[2] = { a1, a2 };
            for (int k = 0; k < 2; k++) {
                stk[sp] = cloc[pair[k]];
                if (a != NULL) {
                    if (stk[sp].type == AJ_T_FLOAT) {
                        if (cur_d > 7) return 0;
                        sreg[sp] = cur_d++;
                        a_fmov(a, sreg[sp], cloc_reg[pair[k]]);
                    }
                    else if (stk[sp].type == AJ_T_INT || stk[sp].type == AJ_T_BOOL) {
                        if (cur_x > 7) return 0;
                        sreg[sp] = cur_x++;
                        a_mov(a, sreg[sp], cloc_reg[pair[k]]);
                    }
                    else {
                        sreg[sp] = -1;
                    }
                }
                sp++;
            }
            break;
        }

        case LOAD_CONST: {
            PyObject *c = PyTuple_GET_ITEM(cco->co_consts, arg);
            if (sp >= AJ_MAX_STACK) return 0;
            int64_t iv;
            double dv;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            if (aj_unbox_f64(c, &dv)) {
                stk[sp].type = AJ_T_FLOAT;
                if (a != NULL) {
                    if (cur_d > 7) return 0;
                    sreg[sp] = cur_d++;
                    a_mov_f64(a, sreg[sp], dv);
                }
            }
            else if (aj_unbox_i64(c, &iv)) {
                stk[sp].type = AJ_T_INT;
                stk[sp].is_const_i64 = 1;
                stk[sp].const_i64 = iv;
                if (a != NULL) {
                    if (cur_x > 7) return 0;
                    sreg[sp] = cur_x++;
                    a_mov_imm64(a, sreg[sp], iv);
                }
            }
            else {
                return 0;
            }
            sp++;
            break;
        }

        case COPY: {
            if (arg == 0 || arg > sp || sp >= AJ_MAX_STACK) return 0;
            AJStackVal src = stk[sp - arg];
            stk[sp] = src;
            if (a != NULL) {
                if (src.type == AJ_T_FLOAT) {
                    if (cur_d > 7) return 0;
                    sreg[sp] = cur_d++;
                    a_fmov(a, sreg[sp], sreg[sp - arg]);
                }
                else if (src.type == AJ_T_INT || src.type == AJ_T_BOOL) {
                    if (cur_x > 7) return 0;
                    sreg[sp] = cur_x++;
                    a_mov(a, sreg[sp], sreg[sp - arg]);
                }
                else {
                    sreg[sp] = -1;
                }
            }
            sp++;
            break;
        }

        case SWAP: {
            if (arg < 2 || arg > sp) return 0;
            AJStackVal tmp = stk[sp - 1];
            stk[sp - 1] = stk[sp - arg];
            stk[sp - arg] = tmp;
            if (a != NULL) {
                int rtmp = sreg[sp - 1];
                sreg[sp - 1] = sreg[sp - arg];
                sreg[sp - arg] = rtmp;
            }
            break;
        }

        case POP_TOP:
            if (sp < 1) return 0;
            sp--;
            if (a != NULL) {
                if (stk[sp].type == AJ_T_FLOAT && sreg[sp] == cur_d - 1) cur_d--;
                else if ((stk[sp].type == AJ_T_INT || stk[sp].type == AJ_T_BOOL) && sreg[sp] == cur_x - 1) cur_x--;
            }
            break;

        case LOAD_ATTR_SLOT: {
            if (sp < 1 || (arg & 1) != 0) return 0;
            if (stk[sp - 1].type != AJ_T_SLOT_OBJ) return 0;
            PyObject *owner_obj = frame->localsplus[stk[sp - 1].local_idx];
            uint32_t slot_tp_ver = read_u32(&ccode[pc + 2].cache);
            uint16_t slot_off = ccode[pc + 4].cache;
            if (slot_tp_ver == 0 || owner_obj == NULL ||
                Py_TYPE(owner_obj)->tp_version_tag != slot_tp_ver ||
                (size_t)slot_off + sizeof(PyObject *) > (size_t)Py_TYPE(owner_obj)->tp_basicsize)
            {
                return 0;
            }
            /* Infer slot type from runtime object */
            uint8_t stype = AJ_T_UNDEF;
            for (int k = 0; k < jc->nslots; k++) {
                if (jc->slots[k].local_idx == stk[sp - 1].local_idx &&
                    jc->slots[k].slot_offset == slot_off)
                {
                    stype = jc->slots[k].val_type;
                    break;
                }
            }
            if (stype == AJ_T_UNDEF) {
                PyObject *sv = *(PyObject **)((char *)owner_obj + slot_off);
                if (sv != NULL && PyFloat_CheckExact(sv)) stype = AJ_T_FLOAT;
                else if (sv != NULL && PyLong_CheckExact(sv)) stype = AJ_T_INT;
                else return 0;
            }
            int sidx = aj_get_or_add_slot(jc, stk[sp - 1].local_idx, slot_tp_ver, slot_off, stype, 0);
            if (sidx < 0) return 0;
            memset(&stk[sp - 1], 0, sizeof(AJStackVal));
            stk[sp - 1].type = stype;
            if (a != NULL) {
                if (stype == AJ_T_FLOAT) {
                    if (cur_d > 7) return 0;
                    sreg[sp - 1] = cur_d++;
                    a_load_slot(a, jc, sidx, sreg[sp - 1]);
                }
                else {
                    if (cur_x > 7) return 0;
                    sreg[sp - 1] = cur_x++;
                    a_load_slot(a, jc, sidx, sreg[sp - 1]);
                }
            }
            break;
        }

        case STORE_ATTR_SLOT: {
            if (sp < 2) return 0;
            AJStackVal owner = stk[sp - 1];
            AJStackVal val   = stk[sp - 2];
            if (owner.type != AJ_T_SLOT_OBJ) return 0;
            if (val.type != AJ_T_FLOAT && val.type != AJ_T_INT) return 0;
            PyObject *owner_obj = frame->localsplus[owner.local_idx];
            uint32_t slot_tp_ver = read_u32(&ccode[pc + 2].cache);
            uint16_t slot_off = ccode[pc + 4].cache;
            if (slot_tp_ver == 0 || owner_obj == NULL ||
                Py_TYPE(owner_obj)->tp_version_tag != slot_tp_ver ||
                (size_t)slot_off + sizeof(PyObject *) > (size_t)Py_TYPE(owner_obj)->tp_basicsize)
            {
                return 0;
            }
            int sidx = aj_get_or_add_slot(jc, owner.local_idx, slot_tp_ver, slot_off, val.type, 1);
            if (sidx < 0) return 0;
            if (a != NULL) {
                a_store_slot(a, jc, sidx, sreg[sp - 2]);
                if (val.type == AJ_T_FLOAT && sreg[sp - 2] == cur_d - 1) cur_d--;
                else if (val.type == AJ_T_INT && sreg[sp - 2] == cur_x - 1) cur_x--;
            }
            sp -= 2;
            break;
        }

        case BINARY_OP:
        case BINARY_OP_ADD_INT:
        case BINARY_OP_SUBTRACT_INT:
        case BINARY_OP_MULTIPLY_INT:
        case BINARY_OP_ADD_FLOAT:
        case BINARY_OP_SUBTRACT_FLOAT:
        case BINARY_OP_MULTIPLY_FLOAT: {
            if (sp < 2) return 0;
            int base_op = (arg >= 13) ? (arg - 13) : arg;
            AJStackVal rhs = stk[sp - 1];
            AJStackVal lhs = stk[sp - 2];
            int rr = (a != NULL) ? sreg[sp - 1] : 0;
            int lr = (a != NULL) ? sreg[sp - 2] : 0;
            sp -= 2;
            if (lhs.type == AJ_T_FLOAT || rhs.type == AJ_T_FLOAT || base_op == NB_TRUE_DIVIDE) {
                if ((lhs.type != AJ_T_FLOAT && lhs.type != AJ_T_INT && lhs.type != AJ_T_BOOL) ||
                    (rhs.type != AJ_T_FLOAT && rhs.type != AJ_T_INT && rhs.type != AJ_T_BOOL))
                    return 0;
                if (base_op == NB_TRUE_DIVIDE || lhs.type == AJ_T_INT || rhs.type == AJ_T_INT) {
                    jc->has_mid_fault = 1;
                    *callee_faulted_out = 1;
                }
                if (a != NULL) {
                    int dl = (lhs.type == AJ_T_FLOAT) ? lr : D_TMP0;
                    int dr = (rhs.type == AJ_T_FLOAT) ? rr : D_TMP1;
                    if (lhs.type == AJ_T_INT) a_emit_scvtf_exact(a, dl, lr, deopt_lbl);
                    else if (lhs.type == AJ_T_BOOL) a_scvtf(a, dl, lr);
                    if (rhs.type == AJ_T_INT) a_emit_scvtf_exact(a, dr, rr, deopt_lbl);
                    else if (rhs.type == AJ_T_BOOL) a_scvtf(a, dr, rr);
                    int dst = (lhs.type == AJ_T_FLOAT) ? lr : ((rhs.type == AJ_T_FLOAT) ? rr : (cur_d <= 7 ? cur_d++ : -1));
                    if (dst < 0) return 0;
                    if (!a_emit_flt_binop(a, base_op, dst, dl, dr, deopt_lbl)) return 0;
                    if (rhs.type == AJ_T_FLOAT && rr == cur_d - 1 && dst != rr) cur_d--;
                    sreg[sp] = dst;
                }
                else if (base_op != NB_ADD && base_op != NB_SUBTRACT &&
                         base_op != NB_MULTIPLY && base_op != NB_TRUE_DIVIDE) {
                    return 0;
                }
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = AJ_T_FLOAT;
                sp++;
            }
            else if ((lhs.type == AJ_T_INT || lhs.type == AJ_T_BOOL) &&
                     (rhs.type == AJ_T_INT || rhs.type == AJ_T_BOOL))
            {
                if (base_op != NB_AND && base_op != NB_OR && base_op != NB_XOR) {
                    jc->has_mid_fault = 1;
                    *callee_faulted_out = 1;
                }
                if (a != NULL) {
                    if (!a_emit_int_binop(a, base_op, lr, lr, rr, deopt_lbl)) return 0;
                    if (rr == cur_x - 1 && lr != rr) cur_x--;
                    sreg[sp] = lr;
                }
                else if (base_op == NB_POWER || base_op == NB_MATRIX_MULTIPLY) {
                    return 0;
                }
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = (lhs.type == AJ_T_BOOL && rhs.type == AJ_T_BOOL &&
                                (base_op == NB_AND || base_op == NB_OR || base_op == NB_XOR))
                               ? AJ_T_BOOL : AJ_T_INT;
                sp++;
            }
            else {
                return 0;
            }
            break;
        }

        case RETURN_VALUE:
            if (sp != 1) return 0;
            if (stk[0].type != AJ_T_INT && stk[0].type != AJ_T_FLOAT && stk[0].type != AJ_T_BOOL) {
                return 0;
            }
            *ret_val_out = stk[0];
            if (a != NULL) {
                *ret_reg_out = sreg[0];
            }
            return 1;

        default:
            return 0;
        }
        pc += sz;
    }
    return 0;
}

/* Assign pinned ARM64 registers to hottest locals and promoted slots. */
static void
aj_allocate_pins(AngeloJitCode *jc)
{
    int next_ip = 0;
    int next_fp = 0;

    /* Priority 1: promoted __slots__ fields (hot inside loops!) */
    for (int i = 0; i < jc->nslots; i++) {
        if (jc->slots[i].val_type == AJ_T_FLOAT && next_fp < AJ_MAX_FLT_PINS) {
            jc->slots[i].reg = (int8_t)(D_PIN0 + next_fp++);
        }
        else if (jc->slots[i].val_type == AJ_T_INT && next_ip < AJ_MAX_INT_PINS) {
            jc->slots[i].reg = (int8_t)(X_PIN0 + next_ip++);
        }
        else {
            jc->slots[i].reg = -1;
        }
    }

    /* Priority 2: written locals, then read-only locals */
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < jc->nlocals; i++) {
            if (jc->local_reg[i] >= 0) continue;
            if (!jc->local_read[i] && !jc->local_written[i]) continue;
            if (pass == 0 && !jc->local_written[i]) continue;
            uint8_t t = jc->local_types[i];
            if (t == AJ_T_FLOAT && next_fp < AJ_MAX_FLT_PINS) {
                jc->local_reg[i] = (int8_t)(D_PIN0 + next_fp++);
            }
            else if ((t == AJ_T_INT || t == AJ_T_BOOL) && next_ip < AJ_MAX_INT_PINS) {
                jc->local_reg[i] = (int8_t)(X_PIN0 + next_ip++);
            }
        }
    }
}

/* Emit prologue saving callee-saved regs (128 bytes stack frame, 16-byte aligned). */
static void
a_emit_loop_prologue(Arm64Asm *a, const AngeloJitCode *jc)
{
    /* Frame size = 160 bytes (20 regs: x29..x30, x19..x28, d8..d15). */
    a_stp_pre(a, X_FP, X_LR, -160);
    a_add_imm(a, X_FP, X_SP, 0);
    a_stp_off(a, 19, 20, 16);
    a_stp_off(a, 21, 22, 32);
    a_stp_off(a, 23, 24, 48);
    a_stp_off(a, 25, 26, 64);
    a_stp_off(a, 27, 28, 80);
    a_stp_d_off(a, 8, 9, 96);
    a_stp_d_off(a, 10, 11, 112);
    a_stp_d_off(a, 12, 13, 128);
    a_stp_d_off(a, 14, 15, 144);

    a_mov(a, X_CTX, 0); /* x19 = ctx */
    a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);

    if (jc->loop_kind == AJ_LOOP_RANGE || jc->loop_kind == AJ_LOOP_LIST ||
        jc->loop_kind == AJ_LOOP_TUPLE)
    {
        a_ldr(a, X_RSTA, X_CTX, offsetof(AngeloJitCtx, range_start));
        a_ldr(a, X_RSTP, X_CTX, offsetof(AngeloJitCtx, range_step));
        a_ldr(a, X_RLEN, X_CTX, offsetof(AngeloJitCtx, range_len));
    }

    /* Load pinned locals and slots from ctx into registers */
    for (int i = 0; i < jc->nlocals; i++) {
        if (jc->local_reg[i] >= 0) {
            if (jc->local_types[i] == AJ_T_FLOAT)
                a_ldr_d(a, jc->local_reg[i], X_CTX, offsetof(AngeloJitCtx, locals_f64) + (size_t)i * 8U);
            else
                a_ldr(a, jc->local_reg[i], X_CTX, offsetof(AngeloJitCtx, locals_i64) + (size_t)i * 8U);
        }
    }
    for (int i = 0; i < jc->nslots; i++) {
        if (jc->slots[i].reg >= 0) {
            if (jc->slots[i].val_type == AJ_T_FLOAT)
                a_ldr_d(a, jc->slots[i].reg, X_CTX, offsetof(AngeloJitCtx, slots_f64) + (size_t)i * 8U);
            else
                a_ldr(a, jc->slots[i].reg, X_CTX, offsetof(AngeloJitCtx, slots_i64) + (size_t)i * 8U);
        }
    }
}

static void
a_emit_store_pinned_to_ctx(Arm64Asm *a, const AngeloJitCode *jc)
{
    if (jc->loop_kind == AJ_LOOP_RANGE || jc->loop_kind == AJ_LOOP_LIST ||
        jc->loop_kind == AJ_LOOP_TUPLE)
    {
        a_str(a, X_RSTA, X_CTX, offsetof(AngeloJitCtx, range_start));
        a_str(a, X_RLEN, X_CTX, offsetof(AngeloJitCtx, range_len));
    }
    for (int i = 0; i < jc->nlocals; i++) {
        if (jc->local_written[i] && jc->local_reg[i] >= 0) {
            if (jc->local_types[i] == AJ_T_FLOAT)
                a_str_d(a, jc->local_reg[i], X_CTX, offsetof(AngeloJitCtx, locals_f64) + (size_t)i * 8U);
            else
                a_str(a, jc->local_reg[i], X_CTX, offsetof(AngeloJitCtx, locals_i64) + (size_t)i * 8U);
        }
    }
    for (int i = 0; i < jc->nslots; i++) {
        if (jc->slots[i].written && jc->slots[i].reg >= 0) {
            if (jc->slots[i].val_type == AJ_T_FLOAT)
                a_str_d(a, jc->slots[i].reg, X_CTX, offsetof(AngeloJitCtx, slots_f64) + (size_t)i * 8U);
            else
                a_str(a, jc->slots[i].reg, X_CTX, offsetof(AngeloJitCtx, slots_i64) + (size_t)i * 8U);
        }
    }
}

static void
a_emit_save_snapshot(Arm64Asm *a, const AngeloJitCode *jc)
{
    if (!jc->has_mid_fault) {
        return;
    }
    /* range_start/range_len are rolled back mathematically in cold
     * LBL_DEOPT_ROLLBACK (zero hot-loop stores!). Only snapshot locals/slots
     * written before a potential mid-iteration fault. */
    for (int i = 0; i < jc->nlocals; i++) {
        if (!jc->local_snap[i]) continue;
        if (jc->local_types[i] == AJ_T_FLOAT) {
            if (jc->local_reg[i] >= 0) {
                a_str_d(a, jc->local_reg[i], X_CTX, offsetof(AngeloJitCtx, snap_f64) + (size_t)i * 8U);
            }
            else {
                a_ldr_d(a, D_TMP0, X_CTX, offsetof(AngeloJitCtx, locals_f64) + (size_t)i * 8U);
                a_str_d(a, D_TMP0, X_CTX, offsetof(AngeloJitCtx, snap_f64) + (size_t)i * 8U);
            }
        }
        else {
            if (jc->local_reg[i] >= 0) {
                a_str(a, jc->local_reg[i], X_CTX, offsetof(AngeloJitCtx, snap_i64) + (size_t)i * 8U);
            }
            else {
                a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, locals_i64) + (size_t)i * 8U);
                a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, snap_i64) + (size_t)i * 8U);
            }
        }
    }
    for (int i = 0; i < jc->nslots; i++) {
        if (!jc->slots[i].snap_needed) continue;
        if (jc->slots[i].val_type == AJ_T_FLOAT) {
            if (jc->slots[i].reg >= 0) {
                a_str_d(a, jc->slots[i].reg, X_CTX, offsetof(AngeloJitCtx, snap_sf64) + (size_t)i * 8U);
            }
            else {
                a_ldr_d(a, D_TMP0, X_CTX, offsetof(AngeloJitCtx, slots_f64) + (size_t)i * 8U);
                a_str_d(a, D_TMP0, X_CTX, offsetof(AngeloJitCtx, snap_sf64) + (size_t)i * 8U);
            }
        }
        else {
            if (jc->slots[i].reg >= 0) {
                a_str(a, jc->slots[i].reg, X_CTX, offsetof(AngeloJitCtx, snap_si64) + (size_t)i * 8U);
            }
            else {
                a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, slots_i64) + (size_t)i * 8U);
                a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, snap_si64) + (size_t)i * 8U);
            }
        }
    }
}

static void
a_emit_loop_epilogue_ret(Arm64Asm *a)
{
    a_ldp_d_off(a, 14, 15, 144);
    a_ldp_d_off(a, 12, 13, 128);
    a_ldp_d_off(a, 10, 11, 112);
    a_ldp_d_off(a, 8, 9, 96);
    a_ldp_off(a, 27, 28, 80);
    a_ldp_off(a, 25, 26, 64);
    a_ldp_off(a, 23, 24, 48);
    a_ldp_off(a, 21, 22, 32);
    a_ldp_off(a, 19, 20, 16);
    a_ldp_post(a, X_FP, X_LR, 160);
    a_ret(a);
}

/* =========================================================================
 * 7. Unified Loop Compiler (OSR at JUMP_BACKWARD)
 * ========================================================================= */

/* Two-pass (pass 0 = analyze/type-infer, pass 1 = emit ARM64) for OSR loop [start_pc..end_pc). */
static int
aj_compile_loop_pass(
    AngeloJitCode *jc,
    PyCodeObject *code,
    _PyInterpreterFrame *frame,
    int start_pc,
    int end_pc,
    Arm64Asm *a) /* NULL on pass 0 */
{
    _Py_CODEUNIT *bc = _PyCode_CODE(code);
    int region_len = end_pc - start_pc;
    if (region_len <= 0 || region_len >= AJ_MAX_BC_LEN) {
        return 0;
    }

    /* Per-instruction abstract stack state at control-flow merge points */
    int        seen_sp[AJ_MAX_BC_LEN + 1];
    AJStackVal merge_stk[AJ_MAX_BC_LEN + 1][AJ_MAX_STACK];
    int        merge_sreg[AJ_MAX_BC_LEN + 1][AJ_MAX_STACK];
    for (int i = 0; i <= region_len; i++) seen_sp[i] = -1;

    AJStackVal stk[AJ_MAX_STACK];
    int sreg[AJ_MAX_STACK];
    int sp = 0;

    /* On emit pass, emit prologue + loop header check */
    if (a != NULL) {
        a_emit_loop_prologue(a, jc);
        /* Dedicated header label (never overwritten by while-loop rel_pc=0!) */
        a_bind_special(a, LBL_LOOP_HEADER);

        /* Periodic eval_breaker check every AJ_BREAKER_PERIOD iterations */
        a_subs_imm(a, X_TICK, X_TICK, 1);
        int sk_brk = a_skip_begin(a);
        a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
        a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
        a_ldr(a, X_TMP0, X_TMP0, 0);
        a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
        a_cmp(a, X_TMP0, X_TMP1);
        a_bcond(a, CC_NE, LBL_DEOPT_HEADER);
        a_skip_end_bcond(a, sk_brk, CC_NE);

        if (jc->loop_kind == AJ_LOOP_RANGE) {
            a_cmp_imm(a, X_RLEN, 0);
            a_bcond(a, CC_LE, LBL_LOOP_DONE);
            a_emit_save_snapshot(a, jc);
            /* Push range_start, advance range_start += range_step, range_len-- */
            a_mov(a, 0, X_RSTA);
            a_add(a, X_RSTA, X_RSTA, X_RSTP);
            a_sub_imm(a, X_RLEN, X_RLEN, 1);
        }
        else if (jc->loop_kind == AJ_LOOP_LIST || jc->loop_kind == AJ_LOOP_TUPLE) {
            a_cmp_imm(a, X_RLEN, 0);
            a_bcond(a, CC_LE, LBL_LOOP_DONE);
            /* Load & unbox BEFORE advancing iterator or snapshotting -> clean
             * header deopt (zero per-iter snapshot stores when body can't fault!) */
            a_ldr_idx8(a, X_TMP0, X_RSTP, X_RSTA);
            a_emit_unbox_obj(a, X_TMP0, jc->iter_elem_type == AJ_T_FLOAT, 0, LBL_DEOPT_HEADER);
            a_emit_save_snapshot(a, jc);
            a_add_imm(a, X_RSTA, X_RSTA, 1);
            a_sub_imm(a, X_RLEN, X_RLEN, 1);
        }
        else {
            a_emit_save_snapshot(a, jc);
        }
    }

    int pc = start_pc;
    if (jc->loop_kind == AJ_LOOP_RANGE || jc->loop_kind == AJ_LOOP_LIST ||
        jc->loop_kind == AJ_LOOP_TUPLE)
    {
        /* FOR_ITER_RANGE / FOR_ITER_LIST / FOR_ITER_TUPLE already pushed value */
        memset(&stk[0], 0, sizeof(AJStackVal));
        stk[0].type = (jc->loop_kind == AJ_LOOP_RANGE) ? AJ_T_INT : jc->iter_elem_type;
        sreg[0] = 0; /* x0 or d0 */
        sp = 1;
        pc += aj_instr_size(bc[start_pc].op.code);
    }

    int local_first_store_pc[AJ_MAX_LOCALS];
    int slot_first_store_pc[AJ_MAX_SLOTS];
    for (int i = 0; i < AJ_MAX_LOCALS; i++) local_first_store_pc[i] = INT_MAX;
    for (int i = 0; i < AJ_MAX_SLOTS; i++)  slot_first_store_pc[i]  = INT_MAX;
    int max_fault_pc = -1;
    int first_list_mut_pc = INT_MAX;

    int deopt_lbl = LBL_DEOPT_ROLLBACK;
    int reachable = 1;

    while (pc < end_pc) {
        int rel = pc - start_pc;
        if (seen_sp[rel] >= 0) {
            if (!reachable) {
                sp = seen_sp[rel];
                for (int k = 0; k < sp; k++) {
                    stk[k] = merge_stk[rel][k];
                    sreg[k] = merge_sreg[rel][k];
                }
                reachable = 1;
            }
            else {
                if (!aj_merge_edge(seen_sp, merge_stk, merge_sreg, NULL, rel, sp, stk, sreg, 0)) {
                    return 0;
                }
                for (int k = 0; k < sp; k++) {
                    stk[k] = merge_stk[rel][k];
                }
            }
        }
        if (a != NULL) {
            a->bc_label[rel] = a->len;
        }

        uint8_t op = bc[pc].op.code;
        uint8_t arg = bc[pc].op.arg;
        int sz = aj_instr_size(op);
        if (op == EXTENDED_ARG) return 0;

        /* Compute next free scratch register indices for expression stack */
        int next_x = 0, next_d = 0;
        for (int k = 0; k < sp; k++) {
            if (stk[k].type == AJ_T_FLOAT) {
                if (sreg[k] >= next_d) next_d = sreg[k] + 1;
            }
            else if (stk[k].type == AJ_T_INT || stk[k].type == AJ_T_BOOL) {
                if (sreg[k] >= next_x) next_x = sreg[k] + 1;
            }
        }

        switch (op) {
        case NOP:
            break;

        case LOAD_FAST:
        case LOAD_FAST_CHECK: {
            if (arg >= jc->nlocals || sp >= AJ_MAX_STACK) return 0;
            uint8_t lt = jc->local_types[arg];
            if (lt == AJ_T_UNDEF) return 0;
            jc->local_read[arg] = 1;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = lt;
            stk[sp].local_idx = arg;
            if (lt == AJ_T_LIST || lt == AJ_T_TUPLE) {
                int ci = aj_get_or_add_cont(jc, arg, lt);
                if (ci < 0) return 0;
                stk[sp].cont_idx = (uint8_t)ci;
                sreg[sp] = -1;
            }
            else if (lt == AJ_T_SLOT_OBJ) {
                sreg[sp] = -1;
            }
            else if (lt == AJ_T_FLOAT) {
                if (next_d > 7) return 0;
                sreg[sp] = next_d;
                if (a != NULL) a_load_local(a, jc, arg, next_d);
            }
            else if (lt == AJ_T_INT || lt == AJ_T_BOOL) {
                if (next_x > 7) return 0;
                sreg[sp] = next_x;
                if (a != NULL) a_load_local(a, jc, arg, next_x);
            }
            else {
                return 0;
            }
            sp++;
            break;
        }

        case LOAD_FAST_LOAD_FAST: {
            uint8_t pair[2] = { (uint8_t)(arg >> 4), (uint8_t)(arg & 15) };
            for (int k = 0; k < 2; k++) {
                uint8_t idx = pair[k];
                if (idx >= jc->nlocals || sp >= AJ_MAX_STACK) return 0;
                uint8_t lt = jc->local_types[idx];
                if (lt == AJ_T_UNDEF) return 0;
                jc->local_read[idx] = 1;
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = lt;
                stk[sp].local_idx = idx;
                if (lt == AJ_T_LIST || lt == AJ_T_TUPLE) {
                    int ci = aj_get_or_add_cont(jc, idx, lt);
                    if (ci < 0) return 0;
                    stk[sp].cont_idx = (uint8_t)ci;
                    sreg[sp] = -1;
                }
                else if (lt == AJ_T_SLOT_OBJ) {
                    sreg[sp] = -1;
                }
                else if (lt == AJ_T_FLOAT) {
                    if (next_d > 7) return 0;
                    sreg[sp] = next_d++;
                    if (a != NULL) a_load_local(a, jc, idx, sreg[sp]);
                }
                else if (lt == AJ_T_INT || lt == AJ_T_BOOL) {
                    if (next_x > 7) return 0;
                    sreg[sp] = next_x++;
                    if (a != NULL) a_load_local(a, jc, idx, sreg[sp]);
                }
                else {
                    return 0;
                }
                sp++;
            }
            break;
        }

        case STORE_FAST: {
            if (arg >= jc->nlocals || sp < 1) return 0;
            AJStackVal v = stk[--sp];
            if (v.type != AJ_T_INT && v.type != AJ_T_FLOAT && v.type != AJ_T_BOOL) return 0;
            if (jc->local_types[arg] == AJ_T_UNDEF) {
                jc->local_types[arg] = v.type;
            }
            else if (jc->local_types[arg] != v.type) {
                return 0;
            }
            jc->local_written[arg] = 1;
            if (pc < local_first_store_pc[arg]) local_first_store_pc[arg] = pc;
            if (a != NULL) {
                a_store_local(a, jc, arg, sreg[sp]);
            }
            break;
        }

        case STORE_FAST_LOAD_FAST: {
            uint8_t st = arg >> 4, ld = arg & 15;
            if (st >= jc->nlocals || ld >= jc->nlocals || sp < 1) return 0;
            AJStackVal v = stk[--sp];
            if (v.type != AJ_T_INT && v.type != AJ_T_FLOAT && v.type != AJ_T_BOOL) return 0;
            if (jc->local_types[st] == AJ_T_UNDEF) jc->local_types[st] = v.type;
            else if (jc->local_types[st] != v.type) return 0;
            jc->local_written[st] = 1;
            if (pc < local_first_store_pc[st]) local_first_store_pc[st] = pc;
            if (a != NULL) a_store_local(a, jc, st, sreg[sp]);

            uint8_t lt = jc->local_types[ld];
            if (lt == AJ_T_UNDEF) return 0;
            jc->local_read[ld] = 1;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = lt;
            stk[sp].local_idx = ld;
            int rx = 0, rd = 0;
            for (int k = 0; k < sp; k++) {
                if (stk[k].type == AJ_T_FLOAT && sreg[k] >= rd) rd = sreg[k] + 1;
                else if ((stk[k].type == AJ_T_INT || stk[k].type == AJ_T_BOOL) && sreg[k] >= rx) rx = sreg[k] + 1;
            }
            if (lt == AJ_T_LIST || lt == AJ_T_TUPLE) {
                int ci = aj_get_or_add_cont(jc, ld, lt);
                if (ci < 0) return 0;
                stk[sp].cont_idx = (uint8_t)ci;
                sreg[sp] = -1;
            }
            else if (lt == AJ_T_SLOT_OBJ) {
                sreg[sp] = -1;
            }
            else if (lt == AJ_T_FLOAT) {
                if (rd > 7) return 0;
                sreg[sp] = rd;
                if (a != NULL) a_load_local(a, jc, ld, sreg[sp]);
            }
            else {
                if (rx > 7) return 0;
                sreg[sp] = rx;
                if (a != NULL) a_load_local(a, jc, ld, sreg[sp]);
            }
            sp++;
            break;
        }

        case STORE_FAST_STORE_FAST: {
            uint8_t a1 = arg >> 4, a2 = arg & 15;
            if (a1 >= jc->nlocals || a2 >= jc->nlocals || sp < 2) return 0;
            uint8_t pair[2] = { a1, a2 };
            for (int k = 0; k < 2; k++) {
                AJStackVal v = stk[--sp];
                if (v.type != AJ_T_INT && v.type != AJ_T_FLOAT && v.type != AJ_T_BOOL) return 0;
                if (jc->local_types[pair[k]] == AJ_T_UNDEF) jc->local_types[pair[k]] = v.type;
                else if (jc->local_types[pair[k]] != v.type) return 0;
                jc->local_written[pair[k]] = 1;
                if (pc < local_first_store_pc[pair[k]]) local_first_store_pc[pair[k]] = pc;
                if (a != NULL) a_store_local(a, jc, pair[k], sreg[sp]);
            }
            break;
        }

        case LOAD_CONST: {
            if (sp >= AJ_MAX_STACK) return 0;
            PyObject *c = PyTuple_GET_ITEM(code->co_consts, arg);
            int64_t iv;
            double dv;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            if (aj_unbox_f64(c, &dv)) {
                if (next_d > 7) return 0;
                stk[sp].type = AJ_T_FLOAT;
                sreg[sp] = next_d;
                if (a != NULL) a_mov_f64(a, next_d, dv);
            }
            else if (aj_unbox_i64(c, &iv)) {
                if (next_x > 7) return 0;
                stk[sp].type = AJ_T_INT;
                stk[sp].is_const_i64 = 1;
                stk[sp].const_i64 = iv;
                sreg[sp] = next_x;
                if (a != NULL) a_mov_imm64(a, next_x, iv);
            }
            else if (PyBool_Check(c)) {
                if (next_x > 7) return 0;
                stk[sp].type = AJ_T_BOOL;
                sreg[sp] = next_x;
                if (a != NULL) a_mov_imm64(a, next_x, (c == Py_True) ? 1 : 0);
            }
            else {
                return 0;
            }
            sp++;
            break;
        }

        case COPY: {
            if (arg == 0 || arg > sp || sp >= AJ_MAX_STACK) return 0;
            AJStackVal src = stk[sp - arg];
            stk[sp] = src;
            if (src.type == AJ_T_FLOAT) {
                if (next_d > 7) return 0;
                sreg[sp] = next_d;
                if (a != NULL) a_fmov(a, next_d, sreg[sp - arg]);
            }
            else if (src.type == AJ_T_INT || src.type == AJ_T_BOOL) {
                if (next_x > 7) return 0;
                sreg[sp] = next_x;
                if (a != NULL) a_mov(a, next_x, sreg[sp - arg]);
            }
            else {
                sreg[sp] = -1;
            }
            sp++;
            break;
        }

        case SWAP: {
            if (arg < 2 || arg > sp) return 0;
            AJStackVal tmp = stk[sp - 1];
            stk[sp - 1] = stk[sp - arg];
            stk[sp - arg] = tmp;
            int rtmp = sreg[sp - 1];
            sreg[sp - 1] = sreg[sp - arg];
            sreg[sp - arg] = rtmp;
            break;
        }

        case POP_TOP:
            if (sp < 1) return 0;
            sp--;
            break;

        case UNARY_NEGATIVE: {
            if (sp < 1) return 0;
            AJStackVal *v = &stk[sp - 1];
            v->is_const_i64 = 0;
            if (v->type == AJ_T_FLOAT) {
                if (a != NULL) a_fneg(a, sreg[sp - 1], sreg[sp - 1]);
            }
            else if (v->type == AJ_T_INT || v->type == AJ_T_BOOL) {
                jc->has_mid_fault = 1;
                if (pc > max_fault_pc) max_fault_pc = pc;
                v->type = AJ_T_INT;
                if (a != NULL) {
                    a_subs(a, sreg[sp - 1], X_XZR, sreg[sp - 1]);
                    a_bcond(a, CC_VS, deopt_lbl);
                }
            }
            else {
                return 0;
            }
            break;
        }

        case UNARY_INVERT: {
            if (sp < 1) return 0;
            AJStackVal *v = &stk[sp - 1];
            /* Reject ~bool so Python's DeprecationWarning is preserved */
            if (v->type != AJ_T_INT) return 0;
            v->is_const_i64 = 0;
            if (a != NULL) a_mvn(a, sreg[sp - 1], sreg[sp - 1]);
            break;
        }

        case UNARY_NOT: {
            if (sp < 1) return 0;
            AJStackVal v = stk[sp - 1];
            stk[sp - 1].is_const_i64 = 0;
            if (v.type == AJ_T_FLOAT) {
                if (next_x > 7) return 0;
                if (a != NULL) {
                    a_fcmp0(a, sreg[sp - 1]);
                    a_cset(a, next_x, CC_EQ);
                }
                sreg[sp - 1] = next_x;
                stk[sp - 1].type = AJ_T_BOOL;
            }
            else if (v.type == AJ_T_INT || v.type == AJ_T_BOOL) {
                if (a != NULL) {
                    a_cmp_imm(a, sreg[sp - 1], 0);
                    a_cset(a, sreg[sp - 1], CC_EQ);
                }
                stk[sp - 1].type = AJ_T_BOOL;
            }
            else {
                return 0;
            }
            break;
        }

        case BINARY_OP:
        case BINARY_OP_ADD_INT:
        case BINARY_OP_SUBTRACT_INT:
        case BINARY_OP_MULTIPLY_INT:
        case BINARY_OP_ADD_FLOAT:
        case BINARY_OP_SUBTRACT_FLOAT:
        case BINARY_OP_MULTIPLY_FLOAT: {
            if (sp < 2) return 0;
            int base_op = (arg >= 13) ? (arg - 13) : arg;
            AJStackVal rhs = stk[sp - 1];
            AJStackVal lhs = stk[sp - 2];
            int rr = sreg[sp - 1];
            int lr = sreg[sp - 2];
            sp -= 2;
            if (lhs.type == AJ_T_FLOAT || rhs.type == AJ_T_FLOAT || base_op == NB_TRUE_DIVIDE) {
                if ((lhs.type != AJ_T_FLOAT && lhs.type != AJ_T_INT && lhs.type != AJ_T_BOOL) ||
                    (rhs.type != AJ_T_FLOAT && rhs.type != AJ_T_INT && rhs.type != AJ_T_BOOL))
                    return 0;
                if (base_op != NB_ADD && base_op != NB_SUBTRACT &&
                    base_op != NB_MULTIPLY && base_op != NB_TRUE_DIVIDE)
                    return 0;
                if (base_op == NB_TRUE_DIVIDE || lhs.type == AJ_T_INT || rhs.type == AJ_T_INT) {
                    jc->has_mid_fault = 1;
                    if (pc > max_fault_pc) max_fault_pc = pc;
                }
                int dst_d = (lhs.type == AJ_T_FLOAT) ? lr : ((rhs.type == AJ_T_FLOAT) ? rr : next_d);
                if (dst_d > 7) return 0;
                if (a != NULL) {
                    int dl = (lhs.type == AJ_T_FLOAT) ? lr : D_TMP0;
                    int dr = (rhs.type == AJ_T_FLOAT) ? rr : D_TMP1;
                    if (lhs.type == AJ_T_INT) a_emit_scvtf_exact(a, dl, lr, deopt_lbl);
                    else if (lhs.type == AJ_T_BOOL) a_scvtf(a, dl, lr);
                    if (rhs.type == AJ_T_INT) a_emit_scvtf_exact(a, dr, rr, deopt_lbl);
                    else if (rhs.type == AJ_T_BOOL) a_scvtf(a, dr, rr);
                    if (!a_emit_flt_binop(a, base_op, dst_d, dl, dr, deopt_lbl)) return 0;
                }
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = AJ_T_FLOAT;
                sreg[sp] = dst_d;
                sp++;
            }
            else if ((lhs.type == AJ_T_INT || lhs.type == AJ_T_BOOL) &&
                     (rhs.type == AJ_T_INT || rhs.type == AJ_T_BOOL))
            {
                if (base_op == NB_POWER || base_op == NB_MATRIX_MULTIPLY) return 0;
                if (base_op != NB_AND && base_op != NB_OR && base_op != NB_XOR) {
                    jc->has_mid_fault = 1;
                    if (pc > max_fault_pc) max_fault_pc = pc;
                }
                if (a != NULL) {
                    if (!a_emit_int_binop(a, base_op, lr, lr, rr, deopt_lbl)) return 0;
                }
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = (lhs.type == AJ_T_BOOL && rhs.type == AJ_T_BOOL &&
                                (base_op == NB_AND || base_op == NB_OR || base_op == NB_XOR))
                               ? AJ_T_BOOL : AJ_T_INT;
                sreg[sp] = lr;
                sp++;
            }
            else {
                return 0;
            }
            break;
        }

        case COMPARE_OP:
        case COMPARE_OP_INT:
        case COMPARE_OP_FLOAT: {
            if (sp < 2) return 0;
            int cmp_op = arg >> 5;
            AJStackVal rhs = stk[sp - 1];
            AJStackVal lhs = stk[sp - 2];
            int rr = sreg[sp - 1];
            int lr = sreg[sp - 2];
            sp -= 2;
            int is_flt = (lhs.type == AJ_T_FLOAT || rhs.type == AJ_T_FLOAT);
            if (is_flt) {
                if ((lhs.type != AJ_T_FLOAT && lhs.type != AJ_T_INT && lhs.type != AJ_T_BOOL) ||
                    (rhs.type != AJ_T_FLOAT && rhs.type != AJ_T_INT && rhs.type != AJ_T_BOOL))
                    return 0;
                if (lhs.type == AJ_T_INT || rhs.type == AJ_T_INT) {
                    jc->has_mid_fault = 1;
                    if (pc > max_fault_pc) max_fault_pc = pc;
                }
            }
            else if ((lhs.type != AJ_T_INT && lhs.type != AJ_T_BOOL) ||
                     (rhs.type != AJ_T_INT && rhs.type != AJ_T_BOOL))
            {
                return 0;
            }
            int cc = aj_cmp_to_arm_cc(cmp_op, is_flt);
            if (cc < 0) return 0;
            int dst_x = (!is_flt) ? lr : next_x;
            if (dst_x > 7) return 0;
            if (a != NULL) {
                if (is_flt) {
                    int dl = (lhs.type == AJ_T_FLOAT) ? lr : D_TMP0;
                    int dr = (rhs.type == AJ_T_FLOAT) ? rr : D_TMP1;
                    if (lhs.type == AJ_T_INT) a_emit_scvtf_exact(a, dl, lr, deopt_lbl);
                    else if (lhs.type == AJ_T_BOOL) a_scvtf(a, dl, lr);
                    if (rhs.type == AJ_T_INT) a_emit_scvtf_exact(a, dr, rr, deopt_lbl);
                    else if (rhs.type == AJ_T_BOOL) a_scvtf(a, dr, rr);
                    a_fcmp(a, dl, dr);
                }
                else {
                    a_cmp(a, lr, rr);
                }
                a_cset(a, dst_x, cc);
            }
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = AJ_T_BOOL;
            sreg[sp] = dst_x;
            sp++;
            break;
        }

        case TO_BOOL:
        case TO_BOOL_INT:
        case TO_BOOL_BOOL: {
            if (sp < 1) return 0;
            AJStackVal v = stk[sp - 1];
            stk[sp - 1].is_const_i64 = 0;
            if (v.type == AJ_T_BOOL) {
                /* already 0 or 1 */
            }
            else if (v.type == AJ_T_INT) {
                if (a != NULL) {
                    a_cmp_imm(a, sreg[sp - 1], 0);
                    a_cset(a, sreg[sp - 1], CC_NE);
                }
                stk[sp - 1].type = AJ_T_BOOL;
            }
            else if (v.type == AJ_T_FLOAT) {
                if (next_x > 7) return 0;
                if (a != NULL) {
                    a_fcmp0(a, sreg[sp - 1]);
                    a_cset(a, next_x, CC_NE);
                }
                sreg[sp - 1] = next_x;
                stk[sp - 1].type = AJ_T_BOOL;
            }
            else {
                return 0;
            }
            break;
        }

        case BINARY_SUBSCR_LIST_INT:
        case BINARY_SUBSCR_TUPLE_INT:
        case BINARY_SUBSCR: {
            if (sp < 2) return 0;
            AJStackVal idxv = stk[sp - 1];
            AJStackVal objv = stk[sp - 2];
            if (idxv.type != AJ_T_INT && idxv.type != AJ_T_BOOL) return 0;
            if (objv.type != AJ_T_LIST && objv.type != AJ_T_TUPLE) return 0;
            int idx_reg = sreg[sp - 1];
            sp -= 2;
            /* Infer element type from runtime container element 0 */
            PyObject *cobj = frame->localsplus[objv.local_idx];
            uint8_t etype = AJ_T_UNDEF;
            if (cobj != NULL) {
                Py_ssize_t clen = (objv.type == AJ_T_LIST) ? PyList_GET_SIZE(cobj) : PyTuple_GET_SIZE(cobj);
                if (clen > 0) {
                    PyObject *e0 = (objv.type == AJ_T_LIST) ? PyList_GET_ITEM(cobj, 0) : PyTuple_GET_ITEM(cobj, 0);
                    if (PyFloat_CheckExact(e0)) etype = AJ_T_FLOAT;
                    else if (PyLong_CheckExact(e0)) etype = AJ_T_INT;
                }
            }
            if (etype == AJ_T_UNDEF) return 0;
            jc->has_mid_fault = 1;
            if (pc > max_fault_pc) max_fault_pc = pc;
            int dst = (etype == AJ_T_FLOAT) ? next_d : idx_reg;
            if (dst > 7) return 0;
            if (a != NULL) {
                a_emit_cont_subscr(a, objv.cont_idx, idx_reg, etype == AJ_T_FLOAT, dst, deopt_lbl);
            }
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = etype;
            sreg[sp] = dst;
            sp++;
            break;
        }

        case STORE_SUBSCR_LIST_INT:
        case STORE_SUBSCR: {
            /* Fast immortal-element list store: list[idx] = small_int_or_bool
             * (e.g. Sieve of Eratosthenes: sieve[j] = 0 / flags[j] = False).
             * All guards (bounds, small-int range, old item immortal) run BEFORE
             * the single store, guaranteeing zero leaks and atomic rollback. */
            if (sp < 3) return 0;
            AJStackVal idxv = stk[sp - 1];
            AJStackVal objv = stk[sp - 2];
            AJStackVal valv = stk[sp - 3];
            if (idxv.type != AJ_T_INT && idxv.type != AJ_T_BOOL) return 0;
            if (objv.type != AJ_T_LIST) return 0;
            if (valv.type != AJ_T_INT && valv.type != AJ_T_BOOL) return 0;
            int idx_reg = sreg[sp - 1];
            int val_reg = sreg[sp - 3];
            sp -= 3;
            jc->has_mid_fault = 1;
            if (pc > max_fault_pc) max_fault_pc = pc;
            if (pc < first_list_mut_pc) first_list_mut_pc = pc;
            if (a != NULL) {
                /* Bounds check with negative indexing support */
                a_ldr(a, X_TMP4, X_CTX, offsetof(AngeloJitCtx, cont_len) + (size_t)objv.cont_idx * 8U);
                a_mov(a, X_TMP0, idx_reg);
                a_cmp_imm(a, X_TMP0, 0);
                int sk_pos = a_skip_begin(a);
                a_add(a, X_TMP0, X_TMP0, X_TMP4);
                a_skip_end_bcond(a, sk_pos, CC_GE);
                a_cmp(a, X_TMP0, X_TMP4);
                a_bcond(a, CC_HS, deopt_lbl);
                /* Check old item is immortal (32-bit low ob_refcnt < 0) */
                a_ldr(a, X_TMP5, X_CTX, offsetof(AngeloJitCtx, cont_items) + (size_t)objv.cont_idx * 8U);
                a_ldr_idx8(a, X_TMP1, X_TMP5, X_TMP0);
                a_ldrsw(a, X_TMP2, X_TMP1, offsetof(PyObject, ob_refcnt));
                a_cmp_imm(a, X_TMP2, 0);
                a_bcond(a, CC_GE, deopt_lbl);
                /* Materialize immortal new value pointer into X_TMP3 */
                if (valv.type == AJ_T_BOOL) {
                    a_ldr(a, X_TMP3, X_CTX, offsetof(AngeloJitCtx, py_false_obj));
                    int sk_f = a_skip_begin(a);
                    a_ldr(a, X_TMP3, X_CTX, offsetof(AngeloJitCtx, py_true_obj));
                    a_skip_end_cbz(a, sk_f, val_reg);
                }
                else if (valv.is_const_i64 && _PY_IS_SMALL_INT(valv.const_i64)) {
                    PyObject *imm = (PyObject *)&_PyLong_SMALL_INTS[_PY_NSMALLNEGINTS + valv.const_i64];
                    a_mov_imm64(a, X_TMP3, (int64_t)(uintptr_t)imm);
                }
                else {
                    /* Dynamic int: verify -_PY_NSMALLNEGINTS <= val < _PY_NSMALLPOSINTS */
                    a_add_imm(a, X_TMP2, val_reg, (uint32_t)_PY_NSMALLNEGINTS);
                    a_cmp_imm(a, X_TMP2, (uint32_t)(_PY_NSMALLNEGINTS + _PY_NSMALLPOSINTS));
                    a_bcond(a, CC_HS, deopt_lbl);
                    a_mov_imm64(a, X_TMP3, (int64_t)sizeof(_PyLong_SMALL_INTS[0]));
                    a_mul(a, X_TMP2, val_reg, X_TMP3);
                    a_ldr(a, X_TMP3, X_CTX, offsetof(AngeloJitCtx, small_ints_zero));
                    a_add(a, X_TMP3, X_TMP3, X_TMP2);
                }
                a_str_idx8(a, X_TMP3, X_TMP5, X_TMP0);
            }
            break;
        }

        case LOAD_ATTR_SLOT: {
            if (sp < 1 || (arg & 1) != 0) return 0;
            if (stk[sp - 1].type != AJ_T_SLOT_OBJ) return 0;
            uint8_t sloc = stk[sp - 1].local_idx;
            uint32_t slot_tp_ver = read_u32(&bc[pc + 2].cache);
            uint16_t slot_off = bc[pc + 4].cache;
            PyObject *sobj = frame->localsplus[sloc];
            if (slot_tp_ver == 0 || sobj == NULL ||
                Py_TYPE(sobj)->tp_version_tag != slot_tp_ver ||
                (size_t)slot_off + sizeof(PyObject *) > (size_t)Py_TYPE(sobj)->tp_basicsize)
            {
                return 0;
            }
            PyObject *sval = *(PyObject **)((char *)sobj + slot_off);
            uint8_t stype = AJ_T_UNDEF;
            if (sval != NULL && PyFloat_CheckExact(sval)) stype = AJ_T_FLOAT;
            else if (sval != NULL && PyLong_CheckExact(sval)) stype = AJ_T_INT;
            else return 0;
            int sidx = aj_get_or_add_slot(jc, sloc, slot_tp_ver, slot_off, stype, 0);
            if (sidx < 0) return 0;
            int dst = (stype == AJ_T_FLOAT) ? next_d : next_x;
            if (dst > 7) return 0;
            if (a != NULL) a_load_slot(a, jc, sidx, dst);
            memset(&stk[sp - 1], 0, sizeof(AJStackVal));
            stk[sp - 1].type = stype;
            sreg[sp - 1] = dst;
            break;
        }

        case STORE_ATTR_SLOT: {
            if (sp < 2) return 0;
            AJStackVal owner = stk[sp - 1];
            AJStackVal val = stk[sp - 2];
            if (owner.type != AJ_T_SLOT_OBJ) return 0;
            if (val.type != AJ_T_FLOAT && val.type != AJ_T_INT) return 0;
            uint32_t slot_tp_ver = read_u32(&bc[pc + 2].cache);
            uint16_t slot_off = bc[pc + 4].cache;
            PyObject *sobj = frame->localsplus[owner.local_idx];
            if (slot_tp_ver == 0 || sobj == NULL ||
                Py_TYPE(sobj)->tp_version_tag != slot_tp_ver ||
                (size_t)slot_off + sizeof(PyObject *) > (size_t)Py_TYPE(sobj)->tp_basicsize)
            {
                return 0;
            }
            int sidx = aj_get_or_add_slot(jc, owner.local_idx, slot_tp_ver, slot_off, val.type, 1);
            if (sidx < 0) return 0;
            if (pc < slot_first_store_pc[sidx]) slot_first_store_pc[sidx] = pc;
            if (a != NULL) a_store_slot(a, jc, sidx, sreg[sp - 2]);
            sp -= 2;
            break;
        }

        case LOAD_ATTR_METHOD_NO_DICT: {
            if (sp < 1 || (arg & 1) == 0 || sp + 1 >= AJ_MAX_STACK) return 0;
            if (stk[sp - 1].type != AJ_T_SLOT_OBJ) return 0;
            uint8_t sloc = stk[sp - 1].local_idx;
            uint32_t tp_ver = read_u32(&bc[pc + 2].cache);
            PyObject *descr = read_obj(&bc[pc + 6].cache);
            if (tp_ver == 0 || descr == NULL || !PyFunction_Check(descr)) return 0;
            PyFunctionObject *callee = (PyFunctionObject *)descr;
            int gidx = aj_get_or_add_guard(jc, sloc, tp_ver, callee);
            if (gidx < 0) return 0;
            /* Replace owner with (AJ_T_METHOD, self_obj) on stack */
            AJStackVal selfv = stk[sp - 1];
            memset(&stk[sp - 1], 0, sizeof(AJStackVal));
            stk[sp - 1].type = AJ_T_METHOD;
            stk[sp - 1].local_idx = sloc;
            stk[sp - 1].method_guard_idx = (uint8_t)gidx;
            sreg[sp - 1] = -1;
            stk[sp] = selfv;
            sreg[sp] = -1;
            sp++;
            break;
        }

        case CALL_PY_EXACT_ARGS: {
            int nargs = (int)arg;
            if (sp < nargs + 2) return 0;
            int mpos = sp - nargs - 2;
            if (stk[mpos].type != AJ_T_METHOD) return 0;
            int gidx = stk[mpos].method_guard_idx;
            AJMethodGuard *mg = &jc->guards[gidx];
            /* Ensure promoted slot types match live runtime object BEFORE inlining */
            PyObject *sobj = frame->localsplus[mg->self_local];
            if (sobj == NULL || Py_TYPE(sobj)->tp_version_tag != mg->tp_version_tag) return 0;
            AJStackVal retv;
            int base_enc = (next_d << 8) | next_x;
            int callee_faulted = 0;
            if (!aj_inline_leaf_method(jc, frame, mg->callee_func, mg->self_local, nargs,
                                       &stk[mpos + 2], &sreg[mpos + 2],
                                       a, deopt_lbl, &retv, &base_enc, &callee_faulted))
            {
                return 0;
            }
            if (callee_faulted) {
                jc->has_mid_fault = 1;
                if (pc > max_fault_pc) max_fault_pc = pc;
            }
            for (int k = 0; k < jc->nslots; k++) {
                if (jc->slots[k].written && pc < slot_first_store_pc[k]) {
                    slot_first_store_pc[k] = pc;
                }
            }
            /* Compact return reg directly above live caller slots [0..mpos-1] */
            int rx = 0, rd = 0;
            for (int k = 0; k < mpos; k++) {
                if (stk[k].type == AJ_T_FLOAT && sreg[k] >= rd) rd = sreg[k] + 1;
                else if ((stk[k].type == AJ_T_INT || stk[k].type == AJ_T_BOOL) && sreg[k] >= rx) rx = sreg[k] + 1;
            }
            int dst = (retv.type == AJ_T_FLOAT) ? rd : rx;
            if (dst > 7) return 0;
            if (a != NULL) {
                if (retv.type == AJ_T_FLOAT) a_fmov(a, dst, base_enc);
                else a_mov(a, dst, base_enc);
            }
            sp = mpos;
            stk[sp] = retv;
            sreg[sp] = dst;
            sp++;
            break;
        }

        case POP_JUMP_IF_FALSE:
        case POP_JUMP_IF_TRUE: {
            if (sp < 1) return 0;
            AJStackVal cond = stk[--sp];
            int cr = sreg[sp];
            int target_pc = pc + sz + (int)arg;
            if (cond.type != AJ_T_BOOL && cond.type != AJ_T_INT && cond.type != AJ_T_FLOAT)
                return 0;
            int is_exit = (target_pc >= end_pc);
            if (!is_exit) {
                int trel = target_pc - start_pc;
                if (trel < 0 || trel > region_len) return 0;
                if (!aj_merge_edge(seen_sp, merge_stk, merge_sreg, NULL, trel, sp, stk, sreg, 0)) {
                    return 0;
                }
            }
            else if (sp != 0) {
                return 0;
            }
            if (a != NULL) {
                int jump_true = (op == POP_JUMP_IF_TRUE);
                if (is_exit) {
                    /* Branch skips over exit stub if NOT taken */
                    int sk_exit = -1;
                    if (cond.type == AJ_T_FLOAT) {
                        a_fcmp0(a, cr);
                        sk_exit = a_skip_begin(a);
                    }
                    else {
                        sk_exit = a_skip_begin(a);
                    }
                    a_mov_imm64(a, X_TMP0, target_pc);
                    a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, exit_pc));
                    a_b(a, LBL_LOOP_BREAK);
                    if (cond.type == AJ_T_FLOAT) {
                        a_skip_end_bcond(a, sk_exit, jump_true ? CC_EQ : CC_NE);
                    }
                    else if (jump_true) {
                        a_skip_end_cbz(a, sk_exit, cr);
                    }
                    else {
                        a_skip_end_cbnz(a, sk_exit, cr);
                    }
                }
                else {
                    int trel = target_pc - start_pc;
                    if (cond.type == AJ_T_FLOAT) {
                        a_fcmp0(a, cr);
                        a_bcond(a, jump_true ? CC_NE : CC_EQ, trel);
                    }
                    else {
                        if (jump_true) a_cbnz(a, cr, trel);
                        else a_cbz(a, cr, trel);
                    }
                }
            }
            break;
        }

        case JUMP_FORWARD: {
            int target_pc = pc + sz + (int)arg;
            if (target_pc >= end_pc) {
                if (sp != 0) return 0;
                if (a != NULL) {
                    a_mov_imm64(a, X_TMP0, target_pc);
                    a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, exit_pc));
                    a_b(a, LBL_LOOP_BREAK);
                }
            }
            else {
                int trel = target_pc - start_pc;
                if (trel < 0 || trel > region_len) return 0;
                if (!aj_merge_edge(seen_sp, merge_stk, merge_sreg, NULL, trel, sp, stk, sreg, 0)) {
                    return 0;
                }
                if (a != NULL) a_b(a, trel);
            }
            reachable = 0;
            break;
        }

        case JUMP_BACKWARD:
        case JUMP_BACKWARD_NO_INTERRUPT: {
            int target_pc = pc + sz - (int)arg;
            if (target_pc != start_pc || sp != 0) {
                return 0; /* only back-edges to loop header in OSR loop */
            }
            if (a != NULL) {
                a_b(a, LBL_LOOP_HEADER);
            }
            reachable = 0;
            break;
        }

        default:
            return 0;
        }

        pc += sz;
    }

    if (a == NULL) {
        /* Reject loops where a faulting instruction occurs AFTER a list element
         * mutation (cannot roll back mutated list memory atomically). */
        if (first_list_mut_pc < max_fault_pc) {
            return 0;
        }
        /* Compute exact per-local / per-slot snapshot necessity */
        if (jc->has_mid_fault) {
            for (int i = 0; i < jc->nlocals; i++) {
                jc->local_snap[i] = (jc->local_written[i] && local_first_store_pc[i] <= max_fault_pc) ? 1 : 0;
            }
            for (int i = 0; i < jc->nslots; i++) {
                jc->slots[i].snap_needed = (jc->slots[i].written && slot_first_store_pc[i] <= max_fault_pc) ? 1 : 0;
            }
        }
    }
    else {
        /* Exit stubs */
        a_bind_special(a, LBL_LOOP_DONE);
        a_emit_store_pinned_to_ctx(a, jc);
        a_mov_imm64(a, 0, AJ_STATUS_LOOP_DONE);
        a_emit_loop_epilogue_ret(a);

        a_bind_special(a, LBL_LOOP_BREAK);
        a_emit_store_pinned_to_ctx(a, jc);
        a_mov_imm64(a, 0, AJ_STATUS_BREAK);
        a_emit_loop_epilogue_ret(a);

        a_bind_special(a, LBL_DEOPT_HEADER);
        a_emit_store_pinned_to_ctx(a, jc);
        a_mov_imm64(a, 0, AJ_STATUS_DEOPT_HEADER);
        a_emit_loop_epilogue_ret(a);

        a_bind_special(a, LBL_DEOPT_ROLLBACK);
        /* Mathematically roll back iterator advance (zero hot-loop stores!)
         * and flush unmodified pinned locals/slots to ctx->locals_* */
        if (jc->loop_kind == AJ_LOOP_RANGE) {
            a_sub(a, X_RSTA, X_RSTA, X_RSTP);
            a_add_imm(a, X_RLEN, X_RLEN, 1);
        }
        else if (jc->loop_kind == AJ_LOOP_LIST || jc->loop_kind == AJ_LOOP_TUPLE) {
            a_sub_imm(a, X_RSTA, X_RSTA, 1);
            a_add_imm(a, X_RLEN, X_RLEN, 1);
        }
        a_emit_store_pinned_to_ctx(a, jc);
        a_mov_imm64(a, 0, AJ_STATUS_DEOPT_ROLLBACK);
        a_emit_loop_epilogue_ret(a);
    }

    return 1;
}

static AngeloJitCode *
aj_compile_loop(PyCodeObject *code, _PyInterpreterFrame *frame,
                _Py_CODEUNIT *jump_instr, _Py_CODEUNIT *target_instr,
                PyObject **stack_pointer)
{
    if (code->co_nlocals > AJ_MAX_LOCALS || code->_co_monitoring != NULL) {
        return NULL;
    }
    _Py_CODEUNIT *base = _PyCode_CODE(code);
    int start_pc = (int)(target_instr - base);
    int jump_pc = (int)(jump_instr - base);
    int end_pc = jump_pc + aj_instr_size(jump_instr->op.code);
    int code_len = (int)Py_SIZE(code);
    if (start_pc < 0 || end_pc > code_len || end_pc - start_pc >= AJ_MAX_BC_LEN) {
        return NULL;
    }

    /* Check if any outer loop back-edge exists inside this region (find max end) */
    uint8_t hop = target_instr->op.code;
    AJLoopKind lkind = AJ_LOOP_WHILE;
    int exhausted_pc = end_pc;
    uint8_t iter_elem_type = AJ_T_UNDEF;

    if (hop == FOR_ITER_RANGE) {
        if (start_pc > 0 && base[start_pc - 1].op.code == EXTENDED_ARG) return NULL;
        PyObject *it = stack_pointer[-1];
        if (it == NULL || Py_TYPE(it) != &PyRangeIter_Type) return NULL;
        int for_end = start_pc + 2 + (int)target_instr->op.arg;
        if (for_end + 2 > code_len ||
            base[for_end].op.code != END_FOR ||
            base[for_end + 1].op.code != POP_TOP)
            return NULL;
        lkind = AJ_LOOP_RANGE;
        end_pc = for_end;
        exhausted_pc = for_end + 2;
    }
    else if (hop == FOR_ITER_LIST) {
        if (start_pc > 0 && base[start_pc - 1].op.code == EXTENDED_ARG) return NULL;
        PyObject *it = stack_pointer[-1];
        if (it == NULL || Py_TYPE(it) != &PyListIter_Type) return NULL;
        _PyListIterObject *lit = (_PyListIterObject *)it;
        if (lit->it_seq == NULL || !PyList_CheckExact(lit->it_seq)) return NULL;
        Py_ssize_t sz = PyList_GET_SIZE(lit->it_seq);
        if (lit->it_index >= sz) return NULL;
        PyObject *e = PyList_GET_ITEM(lit->it_seq, lit->it_index);
        if (PyFloat_CheckExact(e)) iter_elem_type = AJ_T_FLOAT;
        else if (PyLong_CheckExact(e)) iter_elem_type = AJ_T_INT;
        else return NULL;
        int for_end = start_pc + 2 + (int)target_instr->op.arg;
        if (for_end + 2 > code_len ||
            base[for_end].op.code != END_FOR ||
            base[for_end + 1].op.code != POP_TOP)
            return NULL;
        lkind = AJ_LOOP_LIST;
        end_pc = for_end;
        exhausted_pc = for_end + 2;
    }
    else if (hop == FOR_ITER_TUPLE) {
        if (start_pc > 0 && base[start_pc - 1].op.code == EXTENDED_ARG) return NULL;
        PyObject *it = stack_pointer[-1];
        if (it == NULL || Py_TYPE(it) != &PyTupleIter_Type) return NULL;
        _PyTupleIterObject *tit = (_PyTupleIterObject *)it;
        if (tit->it_seq == NULL || !PyTuple_CheckExact(tit->it_seq)) return NULL;
        Py_ssize_t sz = PyTuple_GET_SIZE(tit->it_seq);
        if (tit->it_index >= sz) return NULL;
        PyObject *e = PyTuple_GET_ITEM(tit->it_seq, tit->it_index);
        if (PyFloat_CheckExact(e)) iter_elem_type = AJ_T_FLOAT;
        else if (PyLong_CheckExact(e)) iter_elem_type = AJ_T_INT;
        else return NULL;
        int for_end = start_pc + 2 + (int)target_instr->op.arg;
        if (for_end + 2 > code_len ||
            base[for_end].op.code != END_FOR ||
            base[for_end + 1].op.code != POP_TOP)
            return NULL;
        lkind = AJ_LOOP_TUPLE;
        end_pc = for_end;
        exhausted_pc = for_end + 2;
    }
    else if (hop == FOR_ITER || hop == FOR_ITER_GEN) {
        return NULL;
    }
    else {
        /* For while-loops, extend end_pc to cover the last backward jump targeting start_pc */
        for (int scan = start_pc; scan < code_len; ) {
            uint8_t sop = base[scan].op.code;
            int ssz = aj_instr_size(sop);
            if (sop == EXTENDED_ARG) return NULL;
            if (sop == JUMP_BACKWARD || sop == JUMP_BACKWARD_NO_INTERRUPT) {
                int tgt = scan + ssz - (int)base[scan].op.arg;
                if (tgt == start_pc && scan + ssz > end_pc) {
                    end_pc = scan + ssz;
                }
            }
            scan += ssz;
        }
    }

    AngeloJitCode *jc = (AngeloJitCode *)PyMem_RawCalloc(1, sizeof(AngeloJitCode));
    if (jc == NULL) return NULL;
    jc->is_loop = 1;
    jc->loop_kind = (uint8_t)lkind;
    jc->iter_elem_type = iter_elem_type;
    jc->nlocals = (uint8_t)code->co_nlocals;
    jc->code = code;
    jc->co_version = code->co_version;
    jc->jump_instr = jump_instr;
    jc->target_instr = target_instr;
    jc->exhausted_pc = exhausted_pc;
    for (int i = 0; i < AJ_MAX_LOCALS; i++) jc->local_reg[i] = -1;

    /* Seed known local types from live frame values */
    for (int i = 0; i < jc->nlocals; i++) {
        PyObject *obj = frame->localsplus[i];
        if (obj == NULL) continue;
        int64_t iv;
        if (PyFloat_CheckExact(obj)) {
            jc->local_types[i] = AJ_T_FLOAT;
        }
        else if (aj_unbox_i64(obj, &iv)) {
            jc->local_types[i] = AJ_T_INT;
        }
        else if (PyBool_Check(obj)) {
            jc->local_types[i] = AJ_T_BOOL;
        }
        else if (PyList_CheckExact(obj)) {
            jc->local_types[i] = AJ_T_LIST;
        }
        else if (PyTuple_CheckExact(obj)) {
            jc->local_types[i] = AJ_T_TUPLE;
        }
        else if (Py_TYPE(obj)->tp_dictoffset == 0 && Py_TYPE(obj)->tp_version_tag != 0) {
            jc->local_types[i] = AJ_T_SLOT_OBJ;
        }
    }
    /* Pass 0: analyze & infer types */
    if (!aj_compile_loop_pass(jc, code, frame, start_pc, end_pc, NULL)) {
        PyMem_RawFree(jc);
        return NULL;
    }

    aj_allocate_pins(jc);

    /* Pass 1: emit ARM64 */
    Arm64Asm *a = (Arm64Asm *)PyMem_RawMalloc(sizeof(Arm64Asm));
    if (a == NULL) {
        PyMem_RawFree(jc);
        return NULL;
    }
    a_init(a);
    int ok = aj_compile_loop_pass(jc, code, frame, start_pc, end_pc, a);
    if (ok) {
        ok = (a_finalize_patches(a) == 0);
    }
    void *exec_mem = NULL;
    if (ok) {
        exec_mem = aj_emit_to_exec(a->insns, (size_t)a->len, &jc->code_bytes);
    }
    PyMem_RawFree(a);
    if (exec_mem == NULL) {
        PyMem_RawFree(jc);
        return NULL;
    }
    jc->entry = (AngeloJitEntryFn)exec_mem;
    jc->compiled = 1;
    g_stat_loops_compiled++;
    return jc;
}

/* =========================================================================
 * 8. Whole-Function & Direct Self-Recursive Compiler (at RESUME_CHECK)
 * ========================================================================= */

/* Native recursive inner calling convention:
 *   x0..x5 / d0..d5 : unboxed args
 *   x19             : AngeloJitCtx *ctx
 *   x20             : remaining recursion depth (decremented per call; <=0 -> deopt)
 *   Returns: x0 (int/bool) or d0 (float), x1 = 0 (OK) or 1 (DEOPT).
 *
 * Outer wrapper (entry(AngeloJitCtx *ctx)):
 *   Saves callee-saved regs, sets x19=ctx, loads x20=ctx->rec_depth, loads args
 *   from ctx->locals_*, calls inner (BL LBL_FUNC_INNER), stores return value to
 *   ctx->ret_i64/ret_f64, returns x1 (0=OK, 1=DEOPT).
 */
static int
aj_compile_func_pass(
    AngeloJitCode *jc,
    PyCodeObject *code,
    _PyInterpreterFrame *frame,
    Arm64Asm *a) /* NULL on pass 0 */
{
    int code_len = (int)Py_SIZE(code);
    if (code_len <= 0 || code_len >= AJ_MAX_BC_LEN) return 0;
    _Py_CODEUNIT *bc = _PyCode_CODE(code);

    int        seen_sp[AJ_MAX_BC_LEN + 1];
    AJStackVal merge_stk[AJ_MAX_BC_LEN + 1][AJ_MAX_STACK];
    int        merge_sreg[AJ_MAX_BC_LEN + 1][AJ_MAX_STACK];
    uint32_t   merge_def[AJ_MAX_BC_LEN + 1];
    int        pc_sp[AJ_MAX_BC_LEN + 1];
    uint32_t   pc_def[AJ_MAX_BC_LEN + 1];
    for (int i = 0; i <= code_len; i++) {
        seen_sp[i] = -1;
        merge_def[i] = 0;
        pc_sp[i] = -1;
        pc_def[i] = 0;
    }

    AJStackVal stk[AJ_MAX_STACK];
    int sreg[AJ_MAX_STACK];
    int sp = 0;
    uint32_t def_locals = (jc->arg_count > 0) ? ((1U << jc->arg_count) - 1U) : 0U;
    int max_spill_bytes = 0;

    /* Count pinned locals used in inner function */
    int n_int_pins = 0, n_flt_pins = 0;
    for (int i = 0; i < jc->nlocals; i++) {
        if (jc->local_reg[i] >= 0) {
            if (jc->local_types[i] == AJ_T_FLOAT) n_flt_pins++;
            else n_int_pins++;
        }
    }
    /* Inner stack frame size: x29/x30 (16) + x20/x24..x28 (up to 48) + d8..d15 (up to 64) */
    int inner_fsize = 16;
    if (jc->is_recursive || n_int_pins > 0) {
        int gpr_pairs = (1 + n_int_pins + 1) / 2; /* x20 + pinned ints */
        inner_fsize += gpr_pairs * 16;
    }
    if (n_flt_pins > 0) {
        int fpr_pairs = (n_flt_pins + 1) / 2;
        inner_fsize += fpr_pairs * 16;
    }

    if (a != NULL) {
        /* Outer wrapper: entry(AngeloJitCtx *ctx) */
        a_stp_pre(a, X_FP, X_LR, -160);
        a_add_imm(a, X_FP, X_SP, 0);
        a_stp_off(a, 19, 20, 16);
        a_stp_off(a, 21, 22, 32);
        a_stp_off(a, 23, 24, 48);
        a_stp_off(a, 25, 26, 64);
        a_stp_off(a, 27, 28, 80);
        a_stp_d_off(a, 8, 9, 96);
        a_stp_d_off(a, 10, 11, 112);
        a_stp_d_off(a, 12, 13, 128);
        a_stp_d_off(a, 14, 15, 144);

        a_mov(a, X_CTX, 0);
        a_ldr(a, X_TICK, X_CTX, offsetof(AngeloJitCtx, rec_depth));
        a_mov_imm64(a, X_RSTA, AJ_BREAKER_PERIOD); /* x21 = live breaker_tick */

        /* Load positional args into x0..x5 / d0..d5 */
        int ix = 0, fx = 0;
        for (int i = 0; i < jc->arg_count; i++) {
            if (jc->local_types[i] == AJ_T_FLOAT) {
                a_ldr_d(a, fx++, X_CTX, offsetof(AngeloJitCtx, locals_f64) + (size_t)i * 8U);
            }
            else {
                a_ldr(a, ix++, X_CTX, offsetof(AngeloJitCtx, locals_i64) + (size_t)i * 8U);
            }
        }
        a_bl(a, LBL_FUNC_INNER);
        /* Inner returns result in x0/d0, status in x1 (0=OK, 1=DEOPT) */
        int sk_deopt = a_skip_begin(a);
        if (jc->ret_type == AJ_T_FLOAT) {
            a_str_d(a, 0, X_CTX, offsetof(AngeloJitCtx, ret_f64));
        }
        else {
            a_str(a, 0, X_CTX, offsetof(AngeloJitCtx, ret_i64));
        }
        a_skip_end_cbnz(a, sk_deopt, 1);
        a_mov(a, 0, 1); /* return status */
        a_emit_loop_epilogue_ret(a);

        /* Inner native function */
        a_bind_special(a, LBL_FUNC_INNER);
        a_stp_pre(a, X_FP, X_LR, -inner_fsize);
        a_add_imm(a, X_FP, X_SP, 0);
        int off = 16;
        if (jc->is_recursive || n_int_pins > 0) {
            int gprs[6] = { X_TICK, 24, 25, 26, 27, 28 };
            int ng = 1 + n_int_pins;
            for (int k = 0; k < ng; k += 2) {
                int r1 = gprs[k];
                int r2 = (k + 1 < ng) ? gprs[k + 1] : X_XZR;
                a_stp_off(a, r1, r2, off);
                off += 16;
            }
        }
        if (n_flt_pins > 0) {
            for (int k = 0; k < n_flt_pins; k += 2) {
                int d1 = D_PIN0 + k;
                if (k + 1 < n_flt_pins) {
                    a_stp_d_off(a, d1, D_PIN0 + k + 1, off);
                }
                else {
                    a_str_d(a, d1, X_SP, (size_t)off);
                }
                off += 16;
            }
        }

        if (jc->is_recursive) {
            /* Recursion limit check */
            a_subs_imm(a, X_TICK, X_TICK, 1);
            a_bcond(a, CC_LE, LBL_FUNC_DEOPT);
            /* Periodic eval_breaker check in register x21 (zero mem traffic!) */
            a_subs_imm(a, X_RSTA, X_RSTA, 1);
            int sk_fbrk = a_skip_begin(a);
            a_mov_imm64(a, X_RSTA, AJ_BREAKER_PERIOD);
            a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
            a_ldr(a, X_TMP0, X_TMP0, 0);
            a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
            a_cmp(a, X_TMP0, X_TMP1);
            a_bcond(a, CC_NE, LBL_FUNC_DEOPT);
            a_skip_end_bcond(a, sk_fbrk, CC_NE);
        }

        /* Move incoming args x0..x5 / d0..d5 into their local slots/pins */
        ix = 0; fx = 0;
        for (int i = 0; i < jc->arg_count; i++) {
            if (jc->local_types[i] == AJ_T_FLOAT) {
                a_store_local(a, jc, i, fx++);
            }
            else {
                a_store_local(a, jc, i, ix++);
            }
        }
    }

    int deopt_lbl = LBL_FUNC_DEOPT;
    int reachable = 1;
    int pc = 0;
    while (pc < code_len) {
        if (seen_sp[pc] >= 0) {
            if (!reachable) {
                sp = seen_sp[pc];
                def_locals = merge_def[pc];
                for (int k = 0; k < sp; k++) {
                    stk[k] = merge_stk[pc][k];
                    sreg[k] = merge_sreg[pc][k];
                }
                reachable = 1;
            }
            else {
                if (!aj_merge_edge(seen_sp, merge_stk, merge_sreg, merge_def,
                                   pc, sp, stk, sreg, def_locals))
                {
                    return 0;
                }
                def_locals = merge_def[pc];
                for (int k = 0; k < sp; k++) {
                    stk[k] = merge_stk[pc][k];
                }
            }
        }
        else if (!reachable) {
            /* Unreachable dead bytecode block (e.g. after RETURN): skip safely */
            pc += aj_instr_size(bc[pc].op.code);
            continue;
        }
        pc_sp[pc] = sp;
        pc_def[pc] = def_locals;
        if (a != NULL) {
            a->bc_label[pc] = a->len;
        }

        uint8_t op = bc[pc].op.code;
        uint8_t arg = bc[pc].op.arg;
        int sz = aj_instr_size(op);
        if (op == EXTENDED_ARG) return 0;

        int next_x = 0, next_d = 0;
        for (int k = 0; k < sp; k++) {
            if (stk[k].type == AJ_T_FLOAT) {
                if (sreg[k] >= next_d) next_d = sreg[k] + 1;
            }
            else if (stk[k].type == AJ_T_INT || stk[k].type == AJ_T_BOOL) {
                if (sreg[k] >= next_x) next_x = sreg[k] + 1;
            }
        }

        switch (op) {
        case NOP:
        case COPY_FREE_VARS:
        case RESUME:
        case RESUME_CHECK:
        case PUSH_NULL:
            if (op == PUSH_NULL) {
                /* Only valid immediately before self-call (handled via LOAD_DEREF + PUSH_NULL) */
                if (sp >= AJ_MAX_STACK) return 0;
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = AJ_T_NONE;
                sreg[sp] = -1;
                sp++;
            }
            break;

        case LOAD_FAST:
        case LOAD_FAST_CHECK: {
            if (arg >= jc->nlocals || sp >= AJ_MAX_STACK) return 0;
            if ((def_locals & (1U << arg)) == 0) return 0;
            uint8_t lt = jc->local_types[arg];
            if (lt != AJ_T_INT && lt != AJ_T_FLOAT && lt != AJ_T_BOOL) return 0;
            jc->local_read[arg] = 1;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = lt;
            stk[sp].local_idx = arg;
            if (lt == AJ_T_FLOAT) {
                if (next_d > 7) return 0;
                sreg[sp] = next_d;
                if (a != NULL) a_load_local(a, jc, arg, next_d);
            }
            else {
                if (next_x > 7) return 0;
                sreg[sp] = next_x;
                if (a != NULL) a_load_local(a, jc, arg, next_x);
            }
            sp++;
            break;
        }

        case LOAD_FAST_LOAD_FAST: {
            uint8_t pair[2] = { (uint8_t)(arg >> 4), (uint8_t)(arg & 15) };
            for (int k = 0; k < 2; k++) {
                uint8_t idx = pair[k];
                if (idx >= jc->nlocals || sp >= AJ_MAX_STACK) return 0;
                if ((def_locals & (1U << idx)) == 0) return 0;
                uint8_t lt = jc->local_types[idx];
                if (lt != AJ_T_INT && lt != AJ_T_FLOAT && lt != AJ_T_BOOL) return 0;
                jc->local_read[idx] = 1;
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = lt;
                stk[sp].local_idx = idx;
                if (lt == AJ_T_FLOAT) {
                    if (next_d > 7) return 0;
                    sreg[sp] = next_d++;
                    if (a != NULL) a_load_local(a, jc, idx, sreg[sp]);
                }
                else {
                    if (next_x > 7) return 0;
                    sreg[sp] = next_x++;
                    if (a != NULL) a_load_local(a, jc, idx, sreg[sp]);
                }
                sp++;
            }
            break;
        }

        case STORE_FAST: {
            if (arg >= jc->nlocals || sp < 1) return 0;
            AJStackVal v = stk[--sp];
            if (v.type != AJ_T_INT && v.type != AJ_T_FLOAT && v.type != AJ_T_BOOL) return 0;
            if (jc->local_types[arg] == AJ_T_UNDEF) jc->local_types[arg] = v.type;
            else if (jc->local_types[arg] != v.type) return 0;
            jc->local_written[arg] = 1;
            def_locals |= (1U << arg);
            if (a != NULL) a_store_local(a, jc, arg, sreg[sp]);
            break;
        }

        case STORE_FAST_LOAD_FAST: {
            uint8_t sidx = (uint8_t)(arg >> 4), lidx = (uint8_t)(arg & 15);
            if (sidx >= jc->nlocals || lidx >= jc->nlocals || sp < 1) return 0;
            AJStackVal v = stk[--sp];
            if (v.type != AJ_T_INT && v.type != AJ_T_FLOAT && v.type != AJ_T_BOOL) return 0;
            if (jc->local_types[sidx] == AJ_T_UNDEF) jc->local_types[sidx] = v.type;
            else if (jc->local_types[sidx] != v.type) return 0;
            jc->local_written[sidx] = 1;
            def_locals |= (1U << sidx);
            if (a != NULL) a_store_local(a, jc, sidx, sreg[sp]);
            if ((def_locals & (1U << lidx)) == 0) return 0;
            uint8_t lt = jc->local_types[lidx];
            if (lt != AJ_T_INT && lt != AJ_T_FLOAT && lt != AJ_T_BOOL) return 0;
            jc->local_read[lidx] = 1;
            int rx = 0, rd = 0;
            for (int k = 0; k < sp; k++) {
                if (stk[k].type == AJ_T_FLOAT && sreg[k] >= rd) rd = sreg[k] + 1;
                else if ((stk[k].type == AJ_T_INT || stk[k].type == AJ_T_BOOL) && sreg[k] >= rx) rx = sreg[k] + 1;
            }
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = lt;
            stk[sp].local_idx = lidx;
            if (lt == AJ_T_FLOAT) {
                if (rd > 7) return 0;
                sreg[sp] = rd;
                if (a != NULL) a_load_local(a, jc, lidx, rd);
            }
            else {
                if (rx > 7) return 0;
                sreg[sp] = rx;
                if (a != NULL) a_load_local(a, jc, lidx, rx);
            }
            sp++;
            break;
        }

        case STORE_FAST_STORE_FAST: {
            uint8_t s1 = (uint8_t)(arg >> 4), s2 = (uint8_t)(arg & 15);
            if (s1 >= jc->nlocals || s2 >= jc->nlocals || sp < 2) return 0;
            uint8_t pair[2] = { s1, s2 };
            for (int k = 0; k < 2; k++) {
                AJStackVal v = stk[--sp];
                if (v.type != AJ_T_INT && v.type != AJ_T_FLOAT && v.type != AJ_T_BOOL) return 0;
                if (jc->local_types[pair[k]] == AJ_T_UNDEF) jc->local_types[pair[k]] = v.type;
                else if (jc->local_types[pair[k]] != v.type) return 0;
                jc->local_written[pair[k]] = 1;
                def_locals |= (1U << pair[k]);
                if (a != NULL) a_store_local(a, jc, pair[k], sreg[sp]);
            }
            break;
        }

        case UNARY_NEGATIVE: {
            if (sp < 1) return 0;
            AJStackVal *v = &stk[sp - 1];
            v->is_const_i64 = 0;
            if (v->type == AJ_T_FLOAT) {
                if (a != NULL) a_fneg(a, sreg[sp - 1], sreg[sp - 1]);
            }
            else if (v->type == AJ_T_INT || v->type == AJ_T_BOOL) {
                v->type = AJ_T_INT;
                if (a != NULL) {
                    a_subs(a, sreg[sp - 1], X_XZR, sreg[sp - 1]);
                    a_bcond(a, CC_VS, deopt_lbl);
                }
            }
            else {
                return 0;
            }
            break;
        }

        case TO_BOOL:
        case TO_BOOL_INT:
        case TO_BOOL_BOOL: {
            if (sp < 1) return 0;
            AJStackVal v = stk[sp - 1];
            stk[sp - 1].is_const_i64 = 0;
            if (v.type == AJ_T_BOOL) {
                /* already 0 or 1 */
            }
            else if (v.type == AJ_T_INT) {
                if (a != NULL) {
                    a_cmp_imm(a, sreg[sp - 1], 0);
                    a_cset(a, sreg[sp - 1], CC_NE);
                }
                stk[sp - 1].type = AJ_T_BOOL;
            }
            else if (v.type == AJ_T_FLOAT) {
                if (next_x > 7) return 0;
                if (a != NULL) {
                    a_fcmp0(a, sreg[sp - 1]);
                    a_cset(a, next_x, CC_NE);
                }
                sreg[sp - 1] = next_x;
                stk[sp - 1].type = AJ_T_BOOL;
            }
            else {
                return 0;
            }
            break;
        }

        case LOAD_CONST: {
            if (sp >= AJ_MAX_STACK) return 0;
            PyObject *c = PyTuple_GET_ITEM(code->co_consts, arg);
            int64_t iv;
            double dv;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            if (aj_unbox_f64(c, &dv)) {
                if (next_d > 7) return 0;
                stk[sp].type = AJ_T_FLOAT;
                sreg[sp] = next_d;
                if (a != NULL) a_mov_f64(a, next_d, dv);
            }
            else if (aj_unbox_i64(c, &iv)) {
                if (next_x > 7) return 0;
                stk[sp].type = AJ_T_INT;
                sreg[sp] = next_x;
                if (a != NULL) a_mov_imm64(a, next_x, iv);
            }
            else if (PyBool_Check(c)) {
                if (next_x > 7) return 0;
                stk[sp].type = AJ_T_BOOL;
                sreg[sp] = next_x;
                if (a != NULL) a_mov_imm64(a, next_x, (c == Py_True) ? 1 : 0);
            }
            else {
                return 0;
            }
            sp++;
            break;
        }

        case LOAD_GLOBAL:
        case LOAD_GLOBAL_MODULE: {
            if ((arg & 1) == 0 || sp + 2 > AJ_MAX_STACK) return 0; /* need +NULL for call */
            PyObject *gname = PyTuple_GET_ITEM(code->co_names, arg >> 1);
            if (gname == NULL || !PyUnicode_CheckExact(gname)) return 0;
            PyDictObject *gdict = (PyDictObject *)frame->f_globals;
            if (gdict == NULL || !PyDict_CheckExact(gdict) ||
                gdict->ma_values != NULL || !DK_IS_UNICODE(gdict->ma_keys))
                return 0;
            Py_ssize_t idx = _PyDictKeys_StringLookup(gdict->ma_keys, gname);
            if (idx < 0 || idx > UINT16_MAX || idx >= gdict->ma_keys->dk_nentries)
                return 0;
            PyDictUnicodeEntry *ep = &DK_UNICODE_ENTRIES(gdict->ma_keys)[idx];
            if (ep->me_value != frame->f_funcobj)
                return 0; /* must be direct self-recursion */
            if (jc->self_ref_kind != 0 &&
                (jc->self_ref_kind != 1 || jc->self_ref_name != gname))
                return 0;
            jc->is_recursive = 1;
            jc->self_ref_kind = 1;
            jc->self_ref_name = gname;
            jc->self_ref_mod_idx = (uint16_t)idx;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = AJ_T_SELF_FN;
            sreg[sp] = -1;
            sp++;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = AJ_T_NONE;
            sreg[sp] = -1;
            sp++;
            break;
        }

        case LOAD_DEREF: {
            if (sp >= AJ_MAX_STACK || arg >= code->co_nlocalsplus) return 0;
            PyObject *cell = frame->localsplus[arg];
            if (cell == NULL || !PyCell_Check(cell)) return 0;
            if (PyCell_GET(cell) != frame->f_funcobj) return 0;
            if (jc->self_ref_kind != 0 &&
                (jc->self_ref_kind != 2 || jc->self_ref_cell != arg))
                return 0;
            jc->is_recursive = 1;
            jc->self_ref_kind = 2;
            jc->self_ref_cell = arg;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = AJ_T_SELF_FN;
            sreg[sp] = -1;
            sp++;
            break;
        }

        case CALL_PY_EXACT_ARGS:
        case CALL: {
            int nargs = (int)arg;
            if (nargs != jc->arg_count || sp < nargs + 2) return 0;
            int fpos = sp - nargs - 2;
            if (stk[fpos].type != AJ_T_SELF_FN || stk[fpos + 1].type != AJ_T_NONE) return 0;
            /* Check arg types strictly match parameter types (never mix bool and int) */
            for (int i = 0; i < nargs; i++) {
                uint8_t at = stk[fpos + 2 + i].type;
                uint8_t pt = jc->local_types[i];
                if (at != pt) return 0;
            }
            if (jc->ret_type == AJ_T_UNDEF) {
                if (jc->arg_count > 0 &&
                    (jc->local_types[0] == AJ_T_INT || jc->local_types[0] == AJ_T_FLOAT))
                {
                    jc->ret_type = jc->local_types[0];
                }
                else {
                    return 0;
                }
            }
            /* Compute live caller expression stack slots [0..fpos-1] across BL */
            int nlive = 0;
            int live_idx[AJ_MAX_STACK];
            for (int k = 0; k < fpos; k++) {
                if (stk[k].type == AJ_T_INT || stk[k].type == AJ_T_BOOL || stk[k].type == AJ_T_FLOAT) {
                    live_idx[nlive++] = k;
                }
            }
            int spill_bytes = ((nlive + 1) / 2) * 16;
            if (spill_bytes > max_spill_bytes) max_spill_bytes = spill_bytes;
            if (a != NULL) {
                /* Save caller's live expression stack slots [0..fpos-1] across BL */
                if (spill_bytes > 0) {
                    a_sub_imm(a, X_SP, X_SP, (uint32_t)spill_bytes);
                    for (int k = 0; k < nlive; k++) {
                        int idx = live_idx[k];
                        if (stk[idx].type == AJ_T_FLOAT)
                            a_str_d(a, sreg[idx], X_SP, (size_t)k * 8U);
                        else
                            a_str(a, sreg[idx], X_SP, (size_t)k * 8U);
                    }
                }
                /* Move args safely via scratch regs into x0..x5 / d0..d5 */
                int ix = 0, fx = 0;
                for (int i = 0; i < nargs; i++) {
                    int sr = sreg[fpos + 2 + i];
                    if (jc->local_types[i] == AJ_T_FLOAT) {
                        a_fmov(a, D_TMP0 + fx, sr);
                        fx++;
                    }
                    else {
                        a_mov(a, X_TMP0 + ix, sr);
                        ix++;
                    }
                }
                for (int i = 0; i < ix; i++) a_mov(a, i, X_TMP0 + i);
                for (int i = 0; i < fx; i++) a_fmov(a, i, D_TMP0 + i);

                a_bl(a, LBL_FUNC_INNER);
                /* Check deopt sentinel in x1 BEFORE restoring stack (if deopt, fix SP!) */
                if (spill_bytes > 0) {
                    int sk_ok = a_skip_begin(a);
                    a_add_imm(a, X_SP, X_SP, (uint32_t)spill_bytes);
                    a_b(a, LBL_FUNC_DEOPT);
                    a_skip_end_cbz(a, sk_ok, 1);
                }
                else {
                    a_cbnz(a, 1, LBL_FUNC_DEOPT);
                }
                /* Stash result into X_TMP6 / D_TMP3 while restoring live stack */
                if (jc->ret_type == AJ_T_FLOAT) a_fmov(a, D_TMP3, 0);
                else a_mov(a, X_TMP6, 0);

                if (spill_bytes > 0) {
                    for (int k = 0; k < nlive; k++) {
                        int idx = live_idx[k];
                        if (stk[idx].type == AJ_T_FLOAT)
                            a_ldr_d(a, sreg[idx], X_SP, (size_t)k * 8U);
                        else
                            a_ldr(a, sreg[idx], X_SP, (size_t)k * 8U);
                    }
                    a_add_imm(a, X_SP, X_SP, (uint32_t)spill_bytes);
                }

                /* Compute destination reg above live items [0..fpos-1] */
                int rx = 0, rd = 0;
                for (int k = 0; k < fpos; k++) {
                    if (stk[k].type == AJ_T_FLOAT && sreg[k] >= rd) rd = sreg[k] + 1;
                    else if ((stk[k].type == AJ_T_INT || stk[k].type == AJ_T_BOOL) && sreg[k] >= rx) rx = sreg[k] + 1;
                }
                int dst = (jc->ret_type == AJ_T_FLOAT) ? rd : rx;
                if (dst > 7) return 0;
                if (jc->ret_type == AJ_T_FLOAT) a_fmov(a, dst, D_TMP3);
                else a_mov(a, dst, X_TMP6);
                sp = fpos;
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = jc->ret_type;
                sreg[sp] = dst;
                sp++;
            }
            else {
                int rx = 0, rd = 0;
                for (int k = 0; k < fpos; k++) {
                    if (stk[k].type == AJ_T_FLOAT && sreg[k] >= rd) rd = sreg[k] + 1;
                    else if ((stk[k].type == AJ_T_INT || stk[k].type == AJ_T_BOOL) && sreg[k] >= rx) rx = sreg[k] + 1;
                }
                int dst = (jc->ret_type == AJ_T_FLOAT) ? rd : rx;
                if (dst > 7) return 0;
                sp = fpos;
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = jc->ret_type;
                sreg[sp] = dst;
                sp++;
            }
            break;
        }

        case BINARY_OP:
        case BINARY_OP_ADD_INT:
        case BINARY_OP_SUBTRACT_INT:
        case BINARY_OP_MULTIPLY_INT:
        case BINARY_OP_ADD_FLOAT:
        case BINARY_OP_SUBTRACT_FLOAT:
        case BINARY_OP_MULTIPLY_FLOAT: {
            if (sp < 2) return 0;
            int base_op = (arg >= 13) ? (arg - 13) : arg;
            AJStackVal rhs = stk[sp - 1];
            AJStackVal lhs = stk[sp - 2];
            int rr = sreg[sp - 1];
            int lr = sreg[sp - 2];
            sp -= 2;
            if (lhs.type == AJ_T_FLOAT || rhs.type == AJ_T_FLOAT || base_op == NB_TRUE_DIVIDE) {
                if ((lhs.type != AJ_T_FLOAT && lhs.type != AJ_T_INT && lhs.type != AJ_T_BOOL) ||
                    (rhs.type != AJ_T_FLOAT && rhs.type != AJ_T_INT && rhs.type != AJ_T_BOOL))
                    return 0;
                if (base_op != NB_ADD && base_op != NB_SUBTRACT &&
                    base_op != NB_MULTIPLY && base_op != NB_TRUE_DIVIDE)
                    return 0;
                int dst_d = (lhs.type == AJ_T_FLOAT) ? lr : ((rhs.type == AJ_T_FLOAT) ? rr : next_d);
                if (dst_d > 7) return 0;
                if (a != NULL) {
                    int dl = (lhs.type == AJ_T_FLOAT) ? lr : D_TMP0;
                    int dr = (rhs.type == AJ_T_FLOAT) ? rr : D_TMP1;
                    if (lhs.type == AJ_T_INT) a_emit_scvtf_exact(a, dl, lr, deopt_lbl);
                    else if (lhs.type == AJ_T_BOOL) a_scvtf(a, dl, lr);
                    if (rhs.type == AJ_T_INT) a_emit_scvtf_exact(a, dr, rr, deopt_lbl);
                    else if (rhs.type == AJ_T_BOOL) a_scvtf(a, dr, rr);
                    if (!a_emit_flt_binop(a, base_op, dst_d, dl, dr, deopt_lbl)) return 0;
                }
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = AJ_T_FLOAT;
                sreg[sp] = dst_d;
                sp++;
            }
            else if ((lhs.type == AJ_T_INT || lhs.type == AJ_T_BOOL) &&
                     (rhs.type == AJ_T_INT || rhs.type == AJ_T_BOOL))
            {
                if (base_op == NB_POWER || base_op == NB_MATRIX_MULTIPLY) return 0;
                if (a != NULL) {
                    if (!a_emit_int_binop(a, base_op, lr, lr, rr, deopt_lbl)) return 0;
                }
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = (lhs.type == AJ_T_BOOL && rhs.type == AJ_T_BOOL &&
                                (base_op == NB_AND || base_op == NB_OR || base_op == NB_XOR))
                               ? AJ_T_BOOL : AJ_T_INT;
                sreg[sp] = lr;
                sp++;
            }
            else {
                return 0;
            }
            break;
        }

        case COMPARE_OP:
        case COMPARE_OP_INT:
        case COMPARE_OP_FLOAT: {
            if (sp < 2) return 0;
            int cmp_op = arg >> 5;
            AJStackVal rhs = stk[sp - 1];
            AJStackVal lhs = stk[sp - 2];
            int rr = sreg[sp - 1];
            int lr = sreg[sp - 2];
            sp -= 2;
            int is_flt = (lhs.type == AJ_T_FLOAT || rhs.type == AJ_T_FLOAT);
            if (is_flt) {
                if ((lhs.type != AJ_T_FLOAT && lhs.type != AJ_T_INT && lhs.type != AJ_T_BOOL) ||
                    (rhs.type != AJ_T_FLOAT && rhs.type != AJ_T_INT && rhs.type != AJ_T_BOOL))
                    return 0;
            }
            else if ((lhs.type != AJ_T_INT && lhs.type != AJ_T_BOOL) ||
                     (rhs.type != AJ_T_INT && rhs.type != AJ_T_BOOL))
            {
                return 0;
            }
            int cc = aj_cmp_to_arm_cc(cmp_op, is_flt);
            if (cc < 0) return 0;
            int dst_x = (!is_flt) ? lr : next_x;
            if (dst_x > 7) return 0;
            if (a != NULL) {
                if (is_flt) {
                    int dl = (lhs.type == AJ_T_FLOAT) ? lr : D_TMP0;
                    int dr = (rhs.type == AJ_T_FLOAT) ? rr : D_TMP1;
                    if (lhs.type == AJ_T_INT) a_emit_scvtf_exact(a, dl, lr, deopt_lbl);
                    else if (lhs.type == AJ_T_BOOL) a_scvtf(a, dl, lr);
                    if (rhs.type == AJ_T_INT) a_emit_scvtf_exact(a, dr, rr, deopt_lbl);
                    else if (rhs.type == AJ_T_BOOL) a_scvtf(a, dr, rr);
                    a_fcmp(a, dl, dr);
                }
                else {
                    a_cmp(a, lr, rr);
                }
                a_cset(a, dst_x, cc);
            }
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = AJ_T_BOOL;
            sreg[sp] = dst_x;
            sp++;
            break;
        }

        case POP_JUMP_IF_FALSE:
        case POP_JUMP_IF_TRUE: {
            if (sp < 1) return 0;
            AJStackVal cond = stk[--sp];
            int cr = sreg[sp];
            if (cond.type != AJ_T_BOOL && cond.type != AJ_T_INT && cond.type != AJ_T_FLOAT) return 0;
            int target_pc = pc + sz + (int)arg;
            if (target_pc < 0 || target_pc >= code_len) return 0;
            if (!aj_merge_edge(seen_sp, merge_stk, merge_sreg, merge_def,
                               target_pc, sp, stk, sreg, def_locals))
            {
                return 0;
            }
            if (a != NULL) {
                int jt = (op == POP_JUMP_IF_TRUE);
                if (cond.type == AJ_T_FLOAT) {
                    a_fcmp0(a, cr);
                    a_bcond(a, jt ? CC_NE : CC_EQ, target_pc);
                }
                else {
                    if (jt) a_cbnz(a, cr, target_pc);
                    else a_cbz(a, cr, target_pc);
                }
            }
            break;
        }

        case JUMP_FORWARD: {
            int target_pc = pc + sz + (int)arg;
            if (target_pc < 0 || target_pc >= code_len) return 0;
            if (!aj_merge_edge(seen_sp, merge_stk, merge_sreg, merge_def,
                               target_pc, sp, stk, sreg, def_locals))
            {
                return 0;
            }
            if (a != NULL) a_b(a, target_pc);
            reachable = 0;
            break;
        }

        case JUMP_BACKWARD:
        case JUMP_BACKWARD_NO_INTERRUPT: {
            int target_pc = pc + sz - (int)arg;
            if (target_pc < 0 || target_pc >= pc || sp != 0) return 0;
            if (pc_sp[target_pc] != 0 || (pc_def[target_pc] & ~def_locals) != 0) return 0;
            if (seen_sp[target_pc] >= 0 && seen_sp[target_pc] != 0) return 0;
            if (a != NULL) {
                /* Periodic eval_breaker check in register x21 (zero mem traffic!) */
                a_subs_imm(a, X_RSTA, X_RSTA, 1);
                int sk_lbrk = a_skip_begin(a);
                a_mov_imm64(a, X_RSTA, AJ_BREAKER_PERIOD);
                a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
                a_ldr(a, X_TMP0, X_TMP0, 0);
                a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
                a_cmp(a, X_TMP0, X_TMP1);
                a_bcond(a, CC_NE, LBL_FUNC_DEOPT);
                a_skip_end_bcond(a, sk_lbrk, CC_NE);
                a_b(a, target_pc);
            }
            reachable = 0;
            break;
        }

        case RETURN_VALUE: {
            if (sp != 1) return 0;
            AJStackVal rv = stk[--sp];
            if (rv.type != AJ_T_INT && rv.type != AJ_T_FLOAT && rv.type != AJ_T_BOOL) return 0;
            if (jc->ret_type == AJ_T_UNDEF) jc->ret_type = rv.type;
            else if (jc->ret_type != rv.type) return 0;
            if (a != NULL) {
                if (rv.type == AJ_T_FLOAT) a_fmov(a, 0, sreg[0]);
                else a_mov(a, 0, sreg[0]);
                a_mov_imm64(a, 1, 0); /* status = OK */
                a_b(a, LBL_FUNC_RET);
            }
            reachable = 0;
            break;
        }

        case RETURN_CONST: {
            PyObject *c = PyTuple_GET_ITEM(code->co_consts, arg);
            int64_t iv;
            double dv;
            if (aj_unbox_f64(c, &dv)) {
                if (jc->ret_type == AJ_T_UNDEF) jc->ret_type = AJ_T_FLOAT;
                else if (jc->ret_type != AJ_T_FLOAT) return 0;
                if (a != NULL) { a_mov_f64(a, 0, dv); a_mov_imm64(a, 1, 0); a_b(a, LBL_FUNC_RET); }
            }
            else if (aj_unbox_i64(c, &iv)) {
                if (jc->ret_type == AJ_T_UNDEF) jc->ret_type = AJ_T_INT;
                else if (jc->ret_type != AJ_T_INT) return 0;
                if (a != NULL) { a_mov_imm64(a, 0, iv); a_mov_imm64(a, 1, 0); a_b(a, LBL_FUNC_RET); }
            }
            else if (PyBool_Check(c)) {
                if (jc->ret_type == AJ_T_UNDEF) jc->ret_type = AJ_T_BOOL;
                else if (jc->ret_type != AJ_T_BOOL) return 0;
                if (a != NULL) { a_mov_imm64(a, 0, (c == Py_True) ? 1 : 0); a_mov_imm64(a, 1, 0); a_b(a, LBL_FUNC_RET); }
            }
            else {
                return 0;
            }
            reachable = 0;
            break;
        }

        default:
            return 0;
        }

        pc += sz;
    }

    if (jc->ret_type == AJ_T_UNDEF) return 0;

    if (a != NULL) {
        int total_frame = inner_fsize + max_spill_bytes;
        if (total_frame < 16) total_frame = 16;
        jc->native_frame_bytes = (uint16_t)total_frame;

        a_bind_special(a, LBL_FUNC_DEOPT);
        a_mov_imm64(a, 1, 1); /* status = DEOPT */

        a_bind_special(a, LBL_FUNC_RET);
        int off = 16;
        if (jc->is_recursive || n_int_pins > 0) {
            int gprs[6] = { X_TICK, 24, 25, 26, 27, 28 };
            int ng = 1 + n_int_pins;
            for (int k = 0; k < ng; k += 2) {
                int r1 = gprs[k];
                int r2 = (k + 1 < ng) ? gprs[k + 1] : X_XZR;
                a_ldp_off(a, r1, r2, off);
                off += 16;
            }
        }
        if (n_flt_pins > 0) {
            for (int k = 0; k < n_flt_pins; k += 2) {
                int d1 = D_PIN0 + k;
                if (k + 1 < n_flt_pins) {
                    a_ldp_d_off(a, d1, D_PIN0 + k + 1, off);
                }
                else {
                    a_ldr_d(a, d1, X_SP, (size_t)off);
                }
                off += 16;
            }
        }
        a_ldp_post(a, X_FP, X_LR, inner_fsize);
        a_ret(a);
    }

    return 1;
}

static AngeloJitCode *
aj_compile_func(PyCodeObject *code, _PyInterpreterFrame *frame)
{
    if (code->co_argcount > 6 || code->co_kwonlyargcount != 0 ||
        code->co_nlocals > AJ_MAX_LOCALS || code->_co_monitoring != NULL)
        return NULL;
    if ((code->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) != 0)
        return NULL;
    if (frame->f_funcobj == NULL || !PyFunction_Check(frame->f_funcobj))
        return NULL;

    AngeloJitCode *jc = (AngeloJitCode *)PyMem_RawCalloc(1, sizeof(AngeloJitCode));
    if (jc == NULL) return NULL;
    jc->is_loop = 0;
    jc->arg_count = (uint8_t)code->co_argcount;
    jc->nlocals = (uint8_t)code->co_nlocals;
    jc->code = code;
    jc->co_version = code->co_version;
    for (int i = 0; i < AJ_MAX_LOCALS; i++) jc->local_reg[i] = -1;

    /* Seed parameter types from live arguments */
    int n_int_args = 0, n_flt_args = 0;
    for (int i = 0; i < jc->arg_count; i++) {
        PyObject *arg = frame->localsplus[i];
        int64_t iv;
        if (PyFloat_CheckExact(arg)) {
            jc->local_types[i] = AJ_T_FLOAT;
            n_flt_args++;
        }
        else if (aj_unbox_i64(arg, &iv)) {
            jc->local_types[i] = AJ_T_INT;
            n_int_args++;
        }
        else if (PyBool_Check(arg)) {
            jc->local_types[i] = AJ_T_BOOL;
            n_int_args++;
        }
        else {
            PyMem_RawFree(jc);
            return NULL;
        }
        jc->local_written[i] = 1;
    }
    if (n_int_args > 6 || n_flt_args > 6) {
        PyMem_RawFree(jc);
        return NULL;
    }

    if (!aj_compile_func_pass(jc, code, frame, NULL)) {
        PyMem_RawFree(jc);
        return NULL;
    }
    /* Only JIT functions that actually contain loops or recursion (avoid compiling trivial 2-op functions) */
    if (!jc->is_recursive) {
        int has_back = 0;
        _Py_CODEUNIT *bc = _PyCode_CODE(code);
        int clen = (int)Py_SIZE(code);
        for (int pc = 0; pc < clen; pc += aj_instr_size(bc[pc].op.code)) {
            if (bc[pc].op.code == JUMP_BACKWARD || bc[pc].op.code == JUMP_BACKWARD_NO_INTERRUPT) {
                has_back = 1;
                break;
            }
        }
        if (!has_back) {
            PyMem_RawFree(jc);
            return NULL;
        }
    }

    aj_allocate_pins(jc);

    /* For recursive functions, EVERY active local MUST be register-pinned
     * (saved/restored on ARM64 stack per call) so child frames never clobber
     * parent locals in shared AngeloJitCtx! */
    if (jc->is_recursive) {
        for (int i = 0; i < jc->nlocals; i++) {
            if ((jc->local_read[i] || jc->local_written[i]) && jc->local_reg[i] < 0) {
                PyMem_RawFree(jc);
                return NULL;
            }
        }
    }

    Arm64Asm *a = (Arm64Asm *)PyMem_RawMalloc(sizeof(Arm64Asm));
    if (a == NULL) {
        PyMem_RawFree(jc);
        return NULL;
    }
    a_init(a);
    int ok = aj_compile_func_pass(jc, code, frame, a);
    if (ok) {
        ok = (a_finalize_patches(a) == 0);
    }
    void *exec_mem = NULL;
    if (ok) {
        exec_mem = aj_emit_to_exec(a->insns, (size_t)a->len, &jc->code_bytes);
    }
    PyMem_RawFree(a);
    if (exec_mem == NULL) {
        PyMem_RawFree(jc);
        return NULL;
    }
    jc->entry = (AngeloJitEntryFn)exec_mem;
    jc->compiled = 1;
    g_stat_funcs_compiled++;
    return jc;
}

/* =========================================================================
 * 9. Public CPython Runtime Hooks
 * ========================================================================= */

int
_PyAngeloJit_TryLoopOSR(
    PyThreadState *tstate,
    _PyInterpreterFrame *frame,
    _Py_CODEUNIT *jump_instr,
    _Py_CODEUNIT *target_instr,
    PyObject ***stack_pointer_ptr,
    _Py_CODEUNIT **next_instr_out)
{
    if (!aj_is_enabled()) {
        jump_instr[1].cache = AJ_LOOP_BLACKLIST;
        return 0;
    }
    /* Restrict native JIT to main interpreter without custom eval_frame hook
     * so concurrent own-GIL subinterpreters never race on global JIT state. */
    if (!_Py_IsMainInterpreter(tstate->interp)) {
        jump_instr[1].cache = AJ_LOOP_BLACKLIST;
        return 0;
    }
    if (tstate->interp->eval_frame != NULL) {
        return 0;
    }

    PyCodeObject *code = _PyFrame_GetCode(frame);
    if ((code->co_flags & CO_NO_MONITORING_EVENTS) != 0 ||
        code->_co_monitoring != NULL ||
        _Py_atomic_load_uintptr_relaxed(&tstate->eval_breaker) != code->_co_instrumentation_version)
    {
        return 0;
    }

    uint16_t tag = jump_instr[1].cache;
    AngeloJitCode *jc = NULL;

    if (tag == AJ_LOOP_WARMUP_DONE) {
        /* First time hitting warmup threshold: attempt compilation */
        jc = aj_compile_loop(code, frame, jump_instr, target_instr, *stack_pointer_ptr);
        if (jc == NULL) {
            jump_instr[1].cache = AJ_LOOP_BLACKLIST;
            return 0;
        }
        /* Allocate slot in g_loop_table */
        PyMutex_Lock(&g_jit_mutex);
        uint32_t slot = AJ_LOOP_TABLE_CAP;
        for (uint32_t tries = 0; tries < AJ_LOOP_TABLE_CAP; tries++) {
            uint32_t cand = (g_loop_next_slot + tries) % AJ_LOOP_TABLE_CAP;
            if (g_loop_table[cand] == NULL) {
                slot = cand;
                g_loop_next_slot = (cand + 1U) % AJ_LOOP_TABLE_CAP;
                break;
            }
        }
        if (slot < AJ_LOOP_TABLE_CAP) {
            jc->table_slot = (uint16_t)slot;
            g_loop_table[slot] = jc;
            _Py_atomic_store_uint32_relaxed(&g_loop_active_count,
                                            g_loop_active_count + 1U);
            if (slot + 1U > g_loop_high_water) {
                g_loop_high_water = slot + 1U;
            }
        }
        PyMutex_Unlock(&g_jit_mutex);
        if (slot >= AJ_LOOP_TABLE_CAP) {
            PyMem_RawFree(jc);
            jump_instr[1].cache = AJ_LOOP_BLACKLIST;
            return 0;
        }
        jump_instr[1].cache = (uint16_t)(AJ_LOOP_COMPILED_TAG | (slot & AJ_LOOP_SLOT_MSK));
    }
    else if ((tag & AJ_LOOP_COMPILED_MSK) == AJ_LOOP_COMPILED_TAG) {
        uint32_t slot = (uint32_t)(tag & AJ_LOOP_SLOT_MSK);
        jc = g_loop_table[slot];
        if (jc == NULL) {
            /* Invalidated (e.g. after tracing turned off): allow clean re-warmup */
            jump_instr[1].cache = AJ_LOOP_WARMUP_INIT;
            return 0;
        }
        if (jc->code != code || jc->co_version != code->co_version ||
            jc->jump_instr != jump_instr || jc->target_instr != target_instr)
        {
            jump_instr[1].cache = AJ_LOOP_BLACKLIST;
            return 0;
        }
    }
    else {
        return 0;
    }

    /* Validate all guards & unbox live inputs into AngeloJitCtx */
    AngeloJitCtx ctx;
    ctx.eval_breaker_ptr = (uintptr_t *)&tstate->eval_breaker;
    ctx.expected_instr_ver = code->_co_instrumentation_version;
    ctx.pyfloat_type = (uintptr_t)&PyFloat_Type;
    ctx.pylong_type  = (uintptr_t)&PyLong_Type;
    ctx.small_ints_zero = (uintptr_t)&_PyLong_SMALL_INTS[_PY_NSMALLNEGINTS];
    ctx.py_false_obj = (uintptr_t)Py_False;
    ctx.py_true_obj  = (uintptr_t)Py_True;
    ctx.exit_pc = 0;

    PyObject **sp = *stack_pointer_ptr;
    _PyRangeIterObject *rit = NULL;
    _PyListIterObject *lit = NULL;
    _PyTupleIterObject *tit = NULL;

    if (jc->loop_kind == AJ_LOOP_RANGE) {
        PyObject *it = sp[-1];
        if (it == NULL || Py_TYPE(it) != &PyRangeIter_Type) goto guard_miss;
        rit = (_PyRangeIterObject *)it;
        if (rit->len <= 0) return 0;
        /* Verify start + len * step cannot overflow int64 */
        __int128 end_val = (__int128)rit->start + (__int128)rit->len * (__int128)rit->step;
        if (end_val < (__int128)INT64_MIN || end_val > (__int128)INT64_MAX) goto guard_miss;
        ctx.range_start = (int64_t)rit->start;
        ctx.range_step  = (int64_t)rit->step;
        ctx.range_len   = (int64_t)rit->len;
        ctx.snap_range_start = ctx.range_start;
        ctx.snap_range_len   = ctx.range_len;
    }
    else if (jc->loop_kind == AJ_LOOP_LIST) {
        PyObject *it = sp[-1];
        if (it == NULL || Py_TYPE(it) != &PyListIter_Type) goto guard_miss;
        lit = (_PyListIterObject *)it;
        if (lit->it_seq == NULL || !PyList_CheckExact(lit->it_seq)) goto guard_miss;
        Py_ssize_t len = PyList_GET_SIZE(lit->it_seq);
        if (lit->it_index < 0 || lit->it_index >= len) return 0;
        ctx.range_start = (int64_t)lit->it_index;
        ctx.range_step  = (int64_t)(uintptr_t)lit->it_seq->ob_item;
        ctx.range_len   = (int64_t)(len - lit->it_index);
        ctx.snap_range_start = ctx.range_start;
        ctx.snap_range_len   = ctx.range_len;
    }
    else if (jc->loop_kind == AJ_LOOP_TUPLE) {
        PyObject *it = sp[-1];
        if (it == NULL || Py_TYPE(it) != &PyTupleIter_Type) goto guard_miss;
        tit = (_PyTupleIterObject *)it;
        if (tit->it_seq == NULL || !PyTuple_CheckExact(tit->it_seq)) goto guard_miss;
        Py_ssize_t len = PyTuple_GET_SIZE(tit->it_seq);
        if (tit->it_index < 0 || tit->it_index >= len) return 0;
        ctx.range_start = (int64_t)tit->it_index;
        ctx.range_step  = (int64_t)(uintptr_t)tit->it_seq->ob_item;
        ctx.range_len   = (int64_t)(len - tit->it_index);
        ctx.snap_range_start = ctx.range_start;
        ctx.snap_range_len   = ctx.range_len;
    }

    /* Validate method guards (tp_version_tag FIRST so callee_func is guaranteed alive!) */
    for (int i = 0; i < jc->nguards; i++) {
        AJMethodGuard *mg = &jc->guards[i];
        PyObject *obj = frame->localsplus[mg->self_local];
        if (obj == NULL || Py_TYPE(obj)->tp_version_tag != mg->tp_version_tag) {
            goto guard_miss;
        }
        if (mg->callee_func->func_version != mg->func_version) {
            goto guard_miss;
        }
        PyCodeObject *cco = (PyCodeObject *)PyFunction_GET_CODE(mg->callee_func);
        if (cco == NULL || cco->_co_monitoring != NULL) {
            return 0;
        }
    }

    /* Validate receiver type version AND pairwise distinctness (alias safety)
     * for EVERY promoted __slots__ object BEFORE reading any slot offset! */
    for (int i = 0; i < jc->nslots; i++) {
        PyObject *oi = frame->localsplus[jc->slots[i].local_idx];
        if (oi == NULL || Py_TYPE(oi)->tp_version_tag != jc->slots[i].tp_version_tag) {
            goto guard_miss;
        }
        for (int j = i + 1; j < jc->nslots; j++) {
            if (jc->slots[i].local_idx != jc->slots[j].local_idx &&
                oi == frame->localsplus[jc->slots[j].local_idx])
            {
                goto guard_miss;
            }
        }
    }

    /* Unbox containers */
    for (int i = 0; i < jc->nconts; i++) {
        PyObject *cobj = frame->localsplus[jc->conts[i].local_idx];
        if (jc->conts[i].kind == AJ_T_LIST) {
            if (cobj == NULL || !PyList_CheckExact(cobj)) goto guard_miss;
            ctx.cont_items[i] = ((PyListObject *)cobj)->ob_item;
            ctx.cont_len[i]   = (int64_t)PyList_GET_SIZE(cobj);
        }
        else {
            if (cobj == NULL || !PyTuple_CheckExact(cobj)) goto guard_miss;
            ctx.cont_items[i] = ((PyTupleObject *)cobj)->ob_item;
            ctx.cont_len[i]   = (int64_t)PyTuple_GET_SIZE(cobj);
        }
    }

    /* Unbox ALL active (read OR written) locals so conditional writes and
     * pre-iteration rollback snapshots preserve exact pre-loop values and
     * guarantee no custom __del__ runs during writeback. */
    for (int i = 0; i < jc->nlocals; i++) {
        if (!jc->local_read[i] && !jc->local_written[i]) continue;
        uint8_t lt = jc->local_types[i];
        PyObject *obj = frame->localsplus[i];
        if (lt == AJ_T_FLOAT) {
            if (!aj_unbox_f64(obj, &ctx.locals_f64[i])) goto guard_miss;
            ctx.snap_f64[i] = ctx.locals_f64[i];
        }
        else if (lt == AJ_T_INT) {
            if (!aj_unbox_i64(obj, &ctx.locals_i64[i])) goto guard_miss;
            ctx.snap_i64[i] = ctx.locals_i64[i];
        }
        else if (lt == AJ_T_BOOL) {
            if (obj == NULL || !PyBool_Check(obj)) goto guard_miss;
            ctx.locals_i64[i] = (obj == Py_True) ? 1 : 0;
            ctx.snap_i64[i] = ctx.locals_i64[i];
        }
    }

    /* Unbox promoted __slots__ fields */
    for (int i = 0; i < jc->nslots; i++) {
        PyObject *obj = frame->localsplus[jc->slots[i].local_idx];
        PyObject *sv = *(PyObject **)((char *)obj + jc->slots[i].slot_offset);
        if (jc->slots[i].val_type == AJ_T_FLOAT) {
            if (!aj_unbox_f64(sv, &ctx.slots_f64[i])) goto guard_miss;
            ctx.snap_sf64[i] = ctx.slots_f64[i];
        }
        else {
            if (!aj_unbox_i64(sv, &ctx.slots_i64[i])) goto guard_miss;
            ctx.snap_si64[i] = ctx.slots_i64[i];
        }
    }

    /* Execute native ARM64 loop! */
    jc->miss_count = 0;
    jc->in_use++;
    g_stat_loop_entries++;
    int64_t status = jc->entry(&ctx);

    const int use_snap = (status == AJ_STATUS_DEOPT_ROLLBACK);
    if (status == AJ_STATUS_DEOPT_HEADER || status == AJ_STATUS_DEOPT_ROLLBACK) {
        g_stat_deopts++;
    }

    /* Sync iterator position BEFORE local/slot writeback so OOM during
     * writeback cannot replay already-completed iterations (no Py_DECREF yet). */
    if (jc->loop_kind == AJ_LOOP_RANGE) {
        rit->start = (long)ctx.range_start;
        rit->len   = (status == AJ_STATUS_LOOP_DONE) ? 0L : (long)ctx.range_len;
    }
    else if (jc->loop_kind == AJ_LOOP_LIST) {
        lit->it_index = (Py_ssize_t)ctx.range_start;
    }
    else if (jc->loop_kind == AJ_LOOP_TUPLE) {
        tit->it_index = (Py_ssize_t)ctx.range_start;
    }

    int ret_code = 0;
    /* Write back modified locals */
    for (int i = 0; i < jc->nlocals; i++) {
        if (!jc->local_written[i]) continue;
        int snap = (use_snap && jc->local_snap[i]);
        uint8_t lt = jc->local_types[i];
        if (lt == AJ_T_FLOAT) {
            double v = snap ? ctx.snap_f64[i] : ctx.locals_f64[i];
            if (aj_store_local_f64(&frame->localsplus[i], v) < 0) { ret_code = -1; goto done; }
        }
        else if (lt == AJ_T_INT) {
            int64_t v = snap ? ctx.snap_i64[i] : ctx.locals_i64[i];
            if (aj_store_local_i64(&frame->localsplus[i], v) < 0) { ret_code = -1; goto done; }
        }
        else if (lt == AJ_T_BOOL) {
            int64_t v = snap ? ctx.snap_i64[i] : ctx.locals_i64[i];
            PyObject *b = PyBool_FromLong((long)(v != 0));
            Py_XSETREF(frame->localsplus[i], b);
        }
    }

    /* Write back modified promoted __slots__ fields */
    for (int i = 0; i < jc->nslots; i++) {
        if (!jc->slots[i].written) continue;
        int snap = (use_snap && jc->slots[i].snap_needed);
        PyObject *obj = frame->localsplus[jc->slots[i].local_idx];
        PyObject **slot_ptr = (PyObject **)((char *)obj + jc->slots[i].slot_offset);
        if (jc->slots[i].val_type == AJ_T_FLOAT) {
            double v = snap ? ctx.snap_sf64[i] : ctx.slots_f64[i];
            if (aj_store_local_f64(slot_ptr, v) < 0) { ret_code = -1; goto done; }
        }
        else {
            int64_t v = snap ? ctx.snap_si64[i] : ctx.slots_i64[i];
            if (aj_store_local_i64(slot_ptr, v) < 0) { ret_code = -1; goto done; }
        }
    }

    /* Finalize exhausted iterator & compute next_instr */
    if (status == AJ_STATUS_LOOP_DONE) {
        if (jc->loop_kind == AJ_LOOP_RANGE) {
            (*stack_pointer_ptr)--;
            Py_DECREF(rit);
        }
        else if (jc->loop_kind == AJ_LOOP_LIST) {
            lit->it_index = -1;
            PyObject *seq = (PyObject *)lit->it_seq;
            lit->it_seq = NULL;
            Py_XDECREF(seq);
            (*stack_pointer_ptr)--;
            Py_DECREF(lit);
        }
        else if (jc->loop_kind == AJ_LOOP_TUPLE) {
            tit->it_index = -1;
            PyObject *seq = (PyObject *)tit->it_seq;
            tit->it_seq = NULL;
            Py_XDECREF(seq);
            (*stack_pointer_ptr)--;
            Py_DECREF(tit);
        }
        *next_instr_out = _PyCode_CODE(code) + jc->exhausted_pc;
        ret_code = 1;
        goto done;
    }

    if (status == AJ_STATUS_BREAK) {
        *next_instr_out = _PyCode_CODE(code) + (int)ctx.exit_pc;
        ret_code = 1;
        goto done;
    }

    /* Deopt: resume cleanly in CPython interpreter at loop header */
    *next_instr_out = target_instr;
    ret_code = 0;

done:
    if (--jc->in_use == 0 && jc->pending_free) {
        PyMem_RawFree(jc);
    }
    return ret_code;

guard_miss:
    if (++jc->miss_count >= 64) {
        jump_instr[1].cache = AJ_LOOP_BLACKLIST;
    }
    return 0;
}

int
_PyAngeloJit_TryCallFunc(
    PyThreadState *tstate,
    _PyInterpreterFrame *frame,
    PyObject **retval_out)
{
    if (!aj_is_enabled()) {
        return 0;
    }
    if (!_Py_IsMainInterpreter(tstate->interp) || tstate->interp->eval_frame != NULL) {
        return 0;
    }

    PyCodeObject *code = _PyFrame_GetCode(frame);
    if ((code->co_flags & CO_NO_MONITORING_EVENTS) != 0) {
        return 0;
    }
    void *raw = (void *)code->co_executors;
    if (raw == AJ_FUNC_BLACKLIST || code->_co_monitoring != NULL) {
        return 0;
    }

    AngeloJitCode *jc = (AngeloJitCode *)raw;
    if (jc == NULL) {
        /* Allocate tiny warmup stub */
        if (code->co_argcount > 6 || code->co_kwonlyargcount != 0 ||
            code->co_nlocals > AJ_MAX_LOCALS ||
            (code->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) != 0 ||
            frame->f_funcobj == NULL || !PyFunction_Check(frame->f_funcobj))
        {
            code->co_executors = (_PyExecutorArray *)AJ_FUNC_BLACKLIST;
            return 0;
        }
        jc = (AngeloJitCode *)PyMem_RawCalloc(1, sizeof(AngeloJitCode));
        if (jc == NULL) {
            return 0;
        }
        jc->code = code;
        jc->co_version = code->co_version;
        jc->warmup_calls = 1;
        jc->compiled = 0;
        code->co_executors = (_PyExecutorArray *)jc;
        return 0;
    }

    if (!jc->compiled) {
        if (++jc->warmup_calls < AJ_FUNC_WARMUP) {
            return 0;
        }
        AngeloJitCode *compiled = aj_compile_func(code, frame);
        PyMem_RawFree(jc);
        if (compiled == NULL) {
            code->co_executors = (_PyExecutorArray *)AJ_FUNC_BLACKLIST;
            return 0;
        }
        code->co_executors = (_PyExecutorArray *)compiled;
        jc = compiled;
    }

    /* Verify self-recursion global/cell binding still equals this function */
    if (jc->self_ref_kind == 1) {
        PyDictObject *gdict = (PyDictObject *)frame->f_globals;
        if (gdict == NULL || !PyDict_CheckExact(gdict)) {
            return 0;
        }
        PyObject *gval = NULL;
        if (gdict->ma_values == NULL && DK_IS_UNICODE(gdict->ma_keys) &&
            jc->self_ref_mod_idx < gdict->ma_keys->dk_nentries)
        {
            PyDictUnicodeEntry *ep = &DK_UNICODE_ENTRIES(gdict->ma_keys)[jc->self_ref_mod_idx];
            if (ep->me_key == jc->self_ref_name) {
                gval = ep->me_value;
            }
        }
        if (gval == NULL) {
            gval = PyDict_GetItemWithError((PyObject *)gdict, jc->self_ref_name);
            if (gval == NULL && PyErr_Occurred()) {
                return -1;
            }
        }
        if (gval != frame->f_funcobj) {
            return 0;
        }
    }
    else if (jc->self_ref_kind == 2) {
        PyObject *cell = frame->localsplus[jc->self_ref_cell];
        if (cell == NULL || !PyCell_Check(cell) || PyCell_GET(cell) != frame->f_funcobj) {
            return 0;
        }
    }

    AngeloJitCtx ctx;
    ctx.eval_breaker_ptr = (uintptr_t *)&tstate->eval_breaker;
    ctx.expected_instr_ver = code->_co_instrumentation_version;
    ctx.pyfloat_type = (uintptr_t)&PyFloat_Type;
    ctx.pylong_type  = (uintptr_t)&PyLong_Type;
    /* Cap native ARM64 recursion depth so total C stack usage is <= 128 KiB
     * (safe even on 512 KiB worker pthreads); deeper recursion cleanly deopts
     * to CPython heap frames. */
    int64_t frame_bytes = (jc->native_frame_bytes >= 16) ? (int64_t)jc->native_frame_bytes : 128;
    int64_t max_native_depth = (128 * 1024) / frame_bytes;
    if (max_native_depth > 2048) max_native_depth = 2048;
    ctx.rec_depth    = (tstate->py_recursion_remaining < max_native_depth)
                       ? (int64_t)tstate->py_recursion_remaining
                       : max_native_depth;
    ctx.breaker_tick = AJ_BREAKER_PERIOD;
    if (jc->is_recursive && ctx.rec_depth <= 4) {
        return 0;
    }

    /* Unbox positional arguments */
    for (int i = 0; i < jc->arg_count; i++) {
        PyObject *arg = frame->localsplus[i];
        if (jc->local_types[i] == AJ_T_FLOAT) {
            if (!aj_unbox_f64(arg, &ctx.locals_f64[i])) return 0;
        }
        else if (jc->local_types[i] == AJ_T_INT) {
            if (!aj_unbox_i64(arg, &ctx.locals_i64[i])) return 0;
        }
        else if (jc->local_types[i] == AJ_T_BOOL) {
            if (arg == NULL || !PyBool_Check(arg)) return 0;
            ctx.locals_i64[i] = (arg == Py_True) ? 1 : 0;
        }
        else {
            return 0;
        }
    }

    jc->in_use++;
    g_stat_func_entries++;
    int64_t status = jc->entry(&ctx);
    uint8_t ret_type = jc->ret_type;
    if (--jc->in_use == 0 && jc->pending_free) {
        PyMem_RawFree(jc);
    }
    if (status != 0) {
        g_stat_deopts++;
        return 0; /* zero side effects -> fall back cleanly to CPython */
    }

    PyObject *ret = NULL;
    if (ret_type == AJ_T_FLOAT) {
        ret = PyFloat_FromDouble(ctx.ret_f64);
    }
    else if (ret_type == AJ_T_INT) {
        ret = aj_box_i64(ctx.ret_i64);
    }
    else if (ret_type == AJ_T_BOOL) {
        ret = PyBool_FromLong((long)(ctx.ret_i64 != 0));
    }
    if (ret == NULL) {
        return -1;
    }
    *retval_out = ret;
    return 1;
}

void
_PyAngeloJit_InvalidateCode(PyCodeObject *co)
{
    if (co == NULL || (co->co_flags & CO_NO_MONITORING_EVENTS) != 0) {
        return;
    }
    void *raw = (void *)co->co_executors;
    if (raw == NULL && _Py_atomic_load_uint32_relaxed(&g_loop_active_count) == 0) {
        return;
    }
    PyMutex_Lock(&g_jit_mutex);
    /* Invalidate whole-function JIT entry (only write if non-NULL to avoid
     * touching potentially read-only statically allocated code objects) */
    raw = (void *)co->co_executors;
    if (raw != NULL) {
        co->co_executors = NULL;
        if (raw != AJ_FUNC_BLACKLIST) {
            aj_release_code((AngeloJitCode *)raw);
        }
    }

    /* Invalidate any OSR loop entries belonging to this code object (scan only up to high-water) */
    uint32_t hw = g_loop_high_water;
    for (uint32_t i = 0; i < hw; i++) {
        AngeloJitCode *jc = g_loop_table[i];
        if (jc != NULL && jc->code == co) {
            g_loop_table[i] = NULL;
            if (g_loop_active_count > 0) {
                _Py_atomic_store_uint32_relaxed(&g_loop_active_count,
                                                g_loop_active_count - 1U);
            }
            aj_release_code(jc);
        }
    }
    while (g_loop_high_water > 0 && g_loop_table[g_loop_high_water - 1U] == NULL) {
        g_loop_high_water--;
    }
    PyMutex_Unlock(&g_jit_mutex);
}

void
_PyAngeloJit_FreeCode(PyCodeObject *co)
{
    _PyAngeloJit_InvalidateCode(co);
}

void
_PyAngeloJit_Fini(void)
{
    PyMutex_Lock(&g_jit_mutex);
    g_jit_enabled = 0;
    for (uint32_t i = 0; i < g_loop_high_water; i++) {
        if (g_loop_table[i] != NULL) {
            AngeloJitCode *jc = g_loop_table[i];
            g_loop_table[i] = NULL;
            aj_release_code(jc);
        }
    }
    _Py_atomic_store_uint32_relaxed(&g_loop_active_count, 0);
    g_loop_high_water = 0;
    AJSlab *s = g_slabs;
    g_slabs = NULL;
    while (s != NULL) {
        AJSlab *next = s->next;
        munmap(s->mem, s->size);
        PyMem_RawFree(s);
        s = next;
    }
    g_total_code_bytes = 0;
    PyMutex_Unlock(&g_jit_mutex);
}

PyObject *
_PyAngeloJit_GetStats(void)
{
    PyObject *d = PyDict_New();
    if (d == NULL) return NULL;
    struct { const char *k; unsigned long long v; } items[] = {
        {"enabled",        (unsigned long long)aj_is_enabled()},
        {"loops_compiled", (unsigned long long)g_stat_loops_compiled},
        {"funcs_compiled", (unsigned long long)g_stat_funcs_compiled},
        {"loop_entries",   (unsigned long long)g_stat_loop_entries},
        {"func_entries",   (unsigned long long)g_stat_func_entries},
        {"deopts",         (unsigned long long)g_stat_deopts},
        {"code_bytes",     (unsigned long long)g_total_code_bytes},
    };
    for (size_t i = 0; i < sizeof(items) / sizeof(items[0]); i++) {
        PyObject *val = PyLong_FromUnsignedLongLong(items[i].v);
        if (val == NULL || PyDict_SetItemString(d, items[i].k, val) < 0) {
            Py_XDECREF(val);
            Py_DECREF(d);
            return NULL;
        }
        Py_DECREF(val);
    }
    return d;
}

#endif /* ANGELO_NATIVE_JIT */
