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
#include "pycore_moduleobject.h"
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

#define AJ_MAX_LOCALS        32
#define AJ_MAX_SLOTS          8
#define AJ_MAX_CONTAINERS     8
#define AJ_MAX_DEREFS         8
#define AJ_MAX_GLOBALS       16
#define AJ_MAX_GUARDS        12
#define AJ_MAX_LOCAL_GUARDS   8
#define AJ_MAX_NEST_DEPTH     4
#define AJ_MAX_INNER_LOOPS    8
#define AJ_MAX_INLINE_LOCALS  8
#define AJ_MAX_STACK         16
#define AJ_MAX_BC_LEN       512
#define AJ_MAX_INSNS       8192
#define AJ_MAX_PATCHES      512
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
    AJ_STATUS_OK                   = 0,  /* normal completion / return */
    AJ_STATUS_LOOP_DONE            = 1,  /* outer FOR_ITER exhausted */
    AJ_STATUS_BREAK                = 2,  /* exited outer loop via jump to ctx.exit_pc */
    AJ_STATUS_DEOPT_HEADER         = 3,  /* clean deopt at outer loop header (eval_breaker) */
    AJ_STATUS_DEOPT_ROLLBACK       = 4,  /* mid-iteration fault in outer loop -> restore snap[0] */
    AJ_STATUS_DEOPT_INNER_HEADER   = 5,  /* clean deopt at inner loop header lid */
    AJ_STATUS_DEOPT_INNER_ROLLBACK = 6,  /* mid-iteration fault in inner loop lid */
};

typedef enum {
    AJ_T_UNDEF     = 0,
    AJ_T_INT       = 1,
    AJ_T_FLOAT     = 2,
    AJ_T_BOOL      = 3,
    AJ_T_SLOT_OBJ  = 4,
    AJ_T_LIST      = 5,
    AJ_T_TUPLE     = 6,
    AJ_T_BUFFER    = 7,
    AJ_T_MODULE    = 8,
    AJ_T_INTRINSIC = 9,
    AJ_T_PYFUNC    = 10,
    AJ_T_METHOD    = 11,
    AJ_T_SELF_FN   = 12,
    AJ_T_VRANGE    = 13,
    AJ_T_VRANGE_IT = 14,
    AJ_T_NONE      = 15,
} AJType;

typedef enum {
    AJ_BUF_NONE = 0,
    AJ_BUF_F64  = 1, /* 'd' : double  (8B) -> AJ_T_FLOAT */
    AJ_BUF_F32  = 2, /* 'f' : float   (4B) -> AJ_T_FLOAT */
    AJ_BUF_I64  = 3, /* 'q'/'l' (LP64 8B)  -> AJ_T_INT   */
    AJ_BUF_I32  = 4, /* 'i' : int32_t (4B) -> AJ_T_INT   */
    AJ_BUF_U8   = 5, /* 'B' : uint8_t (1B) -> AJ_T_INT   */
    AJ_BUF_I8   = 6, /* 'b' : int8_t  (1B) -> AJ_T_INT   */
} AJBufFmt;

typedef enum {
    AJ_INT_NONE       = 0,
    AJ_INT_ABS        = 1,
    AJ_INT_LEN        = 2,
    AJ_INT_MIN        = 3,
    AJ_INT_MAX        = 4,
    AJ_INT_RANGE      = 5,
    AJ_INT_MATH_SQRT  = 6,
    AJ_INT_MATH_FABS  = 7,
    AJ_INT_MATH_FLOOR = 8,
    AJ_INT_MATH_CEIL  = 9,
    AJ_INT_MATH_TRUNC = 10,
    AJ_INT_MATH_FMA   = 11,
} AJIntrinsicId;

typedef enum {
    AJ_SRC_LOCAL  = 0,
    AJ_SRC_DEREF  = 1,
    AJ_SRC_GLOBAL = 2,
} AJSrcKind;

typedef enum {
    AJ_G_MODULE   = 0, /* key in frame->f_globals */
    AJ_G_BUILTIN  = 1, /* absent from frame->f_globals, key in frame->f_builtins */
    AJ_G_MOD_ATTR = 2, /* attribute of a module from parent_src/parent_idx */
} AJGlobalKind;

typedef enum {
    AJ_LOOP_WHILE = 0,
    AJ_LOOP_RANGE = 1,
    AJ_LOOP_LIST  = 2,
    AJ_LOOP_TUPLE = 3,
} AJLoopKind;

/* Runtime context passed in x19 to compiled ARM64 code.
 * Every field is 8-byte aligned and within [0..32760] for single-insn LDR/STR. */
typedef struct {
    int64_t    locals_i64[AJ_MAX_LOCALS];
    double     locals_f64[AJ_MAX_LOCALS];
    int64_t    snap_i64[AJ_MAX_NEST_DEPTH][AJ_MAX_LOCALS];
    double     snap_f64[AJ_MAX_NEST_DEPTH][AJ_MAX_LOCALS];
    int64_t    slots_i64[AJ_MAX_SLOTS];
    double     slots_f64[AJ_MAX_SLOTS];
    int64_t    snap_si64[AJ_MAX_NEST_DEPTH][AJ_MAX_SLOTS];
    double     snap_sf64[AJ_MAX_NEST_DEPTH][AJ_MAX_SLOTS];
    int64_t    derefs_i64[AJ_MAX_DEREFS];
    double     derefs_f64[AJ_MAX_DEREFS];
    int64_t    globals_i64[AJ_MAX_GLOBALS];
    double     globals_f64[AJ_MAX_GLOBALS];
    int64_t    inline_i64[AJ_MAX_INLINE_LOCALS];
    double     inline_f64[AJ_MAX_INLINE_LOCALS];
    void      *cont_items[AJ_MAX_CONTAINERS];
    int64_t    cont_len[AJ_MAX_CONTAINERS];
    int64_t    inner_start[AJ_MAX_NEST_DEPTH];
    int64_t    inner_step[AJ_MAX_NEST_DEPTH];
    int64_t    inner_len[AJ_MAX_NEST_DEPTH];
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
    int64_t    deopt_lid;
    int64_t    rec_depth;
    int64_t    breaker_tick;
} AngeloJitCtx;

_Static_assert(sizeof(AngeloJitCtx) <= 32760, "AngeloJitCtx must fit ARM64 LDR/STR imm12*8");
_Static_assert(sizeof(long) == 8, "Angelo ARM64 JIT requires LP64 (64-bit long)");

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
    uint8_t           is_plain_func;       /* 0=method on AJ_T_SLOT_OBJ, 1=plain PyFunctionObject */
    uint8_t           uses_caller_globals; /* 1 if inlined callee accessed frame->f_globals/builtins */
    uint8_t           src_kind;            /* AJSrcKind */
    uint8_t           src_idx;             /* local_idx / deref_idx / global_idx */
    uint8_t           self_local;          /* for method: receiver local_idx */
    uint32_t          tp_version_tag;      /* for method: receiver tp_version_tag */
    PyFunctionObject *callee_func;         /* validated AFTER receiver/binding check! */
    uint32_t          func_version;
} AJMethodGuard;

typedef struct {
    uint8_t   local_idx;
    uint8_t   val_type;      /* AJ_T_MODULE or AJ_T_INTRINSIC */
    uint8_t   intrinsic_id;
    PyObject *expected_obj;  /* identity check against live frame->localsplus[local_idx] */
} AJLocalObjGuard;

typedef struct {
    uint8_t   cell_idx;      /* index in frame->localsplus (0..co_nlocalsplus-1) */
    uint8_t   val_type;      /* AJ_T_INT/FLOAT/BOOL/LIST/TUPLE/BUFFER/MODULE/INTRINSIC/PYFUNC */
    uint8_t   intrinsic_id;
    uint8_t   cont_idx;
    uint8_t   guard_idx;
    PyObject *expected_obj;  /* identity check for MODULE/INTRINSIC/PYFUNC */
} AJDerefSpec;

typedef struct {
    uint8_t   kind;          /* AJGlobalKind */
    uint8_t   val_type;
    uint8_t   intrinsic_id;
    uint8_t   cont_idx;
    uint8_t   guard_idx;
    uint8_t   parent_src;    /* for AJ_G_MOD_ATTR: AJSrcKind */
    uint8_t   parent_idx;    /* for AJ_G_MOD_ATTR: local/deref/global idx */
    uint16_t  entry_idx;
    uint32_t  mod_dk_version;
    PyObject *name;          /* borrowed from code->co_names (guarded by ordering) */
    PyObject *expected_obj;  /* identity check for MODULE/INTRINSIC/PYFUNC */
} AJGlobalSpec;

typedef struct {
    uint8_t       src_kind;       /* AJSrcKind */
    uint8_t       src_idx;        /* local_idx / deref_idx / global_idx */
    uint8_t       kind;           /* AJ_T_LIST, AJ_T_TUPLE, or AJ_T_BUFFER */
    uint8_t       buf_fmt;        /* AJBufFmt if AJ_T_BUFFER */
    uint8_t       elem_type;      /* AJ_T_INT or AJ_T_FLOAT */
    uint8_t       written;        /* 1 if STORE_SUBSCR targets this container */
    int8_t        base_reg;       /* hoisted GPR x24..x28 for cont_items[i], or -1 */
    PyTypeObject *buf_type;       /* compile-time verified buffer type for O(1) runtime check */
    uint32_t      buf_tp_version; /* tp_version_tag guarding buf_type against heap-type ABA */
} AJContSpec;

typedef struct {
    int      hdr_pc;         /* absolute bytecode PC of inner loop header */
    int      back_end_pc;    /* exclusive end PC after last back-edge to hdr_pc */
    int      exhausted_pc;   /* for FOR_ITER_RANGE: for_end + 2; else -1 */
    uint8_t  depth;          /* 1..AJ_MAX_NEST_DEPTH-1 */
    uint8_t  is_for_range;   /* 1=virtualized FOR_ITER_RANGE, 0=inner while */
    uint8_t  is_unit_step;   /* 1 if inner range() has 1 or 2 args (compile-time step == 1) */
    uint8_t  iv_local;       /* local idx of FOR_ITER_RANGE IV, or 0xFF */
    uint8_t  has_fault;
    uint8_t  mutates_mem;
    uint8_t  bce_cont_mask;  /* bitmask of cont_idx BCE'd by this inner FOR_ITER_RANGE */
    uint8_t  n_enclosing_fors;
    uint8_t  enclosing_for_depths[AJ_MAX_NEST_DEPTH];
    uint8_t  local_snap[AJ_MAX_LOCALS];
    uint8_t  slot_snap[AJ_MAX_SLOTS];
} AJInnerLoop;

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
    uint8_t       iter_elem_type; /* for FOR_ITER_LIST/TUPLE: AJ_T_INT or AJ_T_FLOAT */
    uint8_t       outer_iv_local; /* 0xFF if none */
    uint8_t       outer_bce_cont_mask;
    uint8_t       uses_pyfloat_type;
    uint8_t       uses_pylong_type;
    int8_t        hoist_pyfloat_reg;
    int8_t        hoist_pylong_reg;
    uint8_t       unroll_kind;    /* 0=none, 1=list/tuple sum, 2=range dot/sum, 3=range const fill */
    uint8_t       unroll_acc_local;
    uint8_t       unroll_c0;
    uint8_t       unroll_c1;
    uint8_t       unroll_op;      /* NB_ADD etc. */
    int64_t       unroll_fill_const;

    int           nslots;
    AJSlotSpec    slots[AJ_MAX_SLOTS];
    int           nguards;
    AJMethodGuard guards[AJ_MAX_GUARDS];
    int           nlocal_obj_guards;
    AJLocalObjGuard local_obj_guards[AJ_MAX_LOCAL_GUARDS];
    int           nconts;
    AJContSpec    conts[AJ_MAX_CONTAINERS];
    int           nderefs;
    AJDerefSpec   derefs[AJ_MAX_DEREFS];
    int           nglobals;
    AJGlobalSpec  globals[AJ_MAX_GLOBALS];
    uint32_t      globals_dk_version;
    uint32_t      builtins_dk_version;
    int           n_inner_loops;
    AJInnerLoop   inner_loops[AJ_MAX_INNER_LOOPS];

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
#define LBL_DEOPT_ROLLBACK             (-1)
#define LBL_DEOPT_HEADER               (-2)
#define LBL_LOOP_DONE                  (-3)
#define LBL_LOOP_BREAK                 (-4)
#define LBL_FUNC_RET                   (-5)
#define LBL_FUNC_DEOPT                 (-6)
#define LBL_FUNC_INNER                 (-7)
#define LBL_LOOP_HEADER                (-8)
#define LBL_DEOPT_INNER_HDR_COMMON     (-9)
#define LBL_DEOPT_INNER_ROLLBACK_COMMON (-10)
#define LBL_INNER_HDR_DEOPT(lid)       (-(11 + (lid)))
#define LBL_INNER_ROLLBACK(lid)        (-(11 + AJ_MAX_INNER_LOOPS + (lid)))
#define LBL_SPECIAL_COUNT              (12 + 2 * AJ_MAX_INNER_LOOPS)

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
    if (a->err || a->len < 0 || a->len >= AJ_MAX_INSNS) {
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
    if (a->err || a->npatches >= AJ_MAX_PATCHES || a->len < 0 || a->len >= AJ_MAX_INSNS) {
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
    if (a->err || a->len < 0 || a->len >= AJ_MAX_INSNS) {
        a->err = 1;
        return -1;
    }
    int pos = a->len;
    a_emit(a, 0xD503201FU);
    return pos;
}
static inline void a_skip_end_b(Arm64Asm *a, int pos) {
    if (a->err || pos < 0 || pos >= a->len || pos >= AJ_MAX_INSNS) {
        a->err = 1;
        return;
    }
    int rel = a->len - pos;
    a->insns[pos] = 0x14000000U | ((uint32_t)rel & 0x03FFFFFFU);
}
static inline void a_skip_end_bcond(Arm64Asm *a, int pos, int cc) {
    if (a->err || pos < 0 || pos >= a->len || pos >= AJ_MAX_INSNS) {
        a->err = 1;
        return;
    }
    int rel = a->len - pos;
    if (rel < -(1 << 18) || rel >= (1 << 18)) { a->err = 1; return; }
    a->insns[pos] = 0x54000000U | (((uint32_t)rel & 0x7FFFFU) << 5) | ((uint32_t)cc & 0xFU);
}
static inline void a_skip_end_cbz(Arm64Asm *a, int pos, int rt) {
    if (a->err || pos < 0 || pos >= a->len || pos >= AJ_MAX_INSNS) {
        a->err = 1;
        return;
    }
    int rel = a->len - pos;
    if (rel < -(1 << 18) || rel >= (1 << 18)) { a->err = 1; return; }
    a->insns[pos] = 0xB4000000U | (((uint32_t)rel & 0x7FFFFU) << 5) | (uint32_t)rt;
}
static inline void a_skip_end_cbnz(Arm64Asm *a, int pos, int rt) {
    if (a->err || pos < 0 || pos >= a->len || pos >= AJ_MAX_INSNS) {
        a->err = 1;
        return;
    }
    int rel = a->len - pos;
    if (rel < -(1 << 18) || rel >= (1 << 18)) { a->err = 1; return; }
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
static inline void a_udiv(Arm64Asm *a, int rd, int rn, int rm)      { a_emit(a, 0x9AC00800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_msub(Arm64Asm *a, int rd, int rn, int rm, int ra) { a_emit(a, 0x9B008000U | ((uint32_t)rm << 16) | ((uint32_t)ra << 10) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_and(Arm64Asm *a, int rd, int rn, int rm)       { a_emit(a, 0x8A000000U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_orr(Arm64Asm *a, int rd, int rn, int rm)       { a_emit(a, 0xAA000000U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_eor(Arm64Asm *a, int rd, int rn, int rm)       { a_emit(a, 0xCA000000U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_mvn(Arm64Asm *a, int rd, int rm)               { a_emit(a, 0xAA2003E0U | ((uint32_t)rm << 16) | (uint32_t)rd); }
static inline void a_lslv(Arm64Asm *a, int rd, int rn, int rm)      { a_emit(a, 0x9AC02000U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_asrv(Arm64Asm *a, int rd, int rn, int rm)      { a_emit(a, 0x9AC02800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_cmp_asr63(Arm64Asm *a, int rn, int rm)         { a_emit(a, 0xEB80FC1FU | ((uint32_t)rm << 16) | ((uint32_t)rn << 5)); }
static inline void a_cset(Arm64Asm *a, int rd, int cc)              { a_emit(a, 0x9A9F07E0U | ((uint32_t)(cc ^ 1) << 12) | (uint32_t)rd); }
static inline void a_csel(Arm64Asm *a, int rd, int rn, int rm, int cc)  { a_emit(a, 0x9A800000U | ((uint32_t)rm << 16) | ((uint32_t)cc << 12) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_csneg(Arm64Asm *a, int rd, int rn, int rm, int cc) { a_emit(a, 0xDA800400U | ((uint32_t)rm << 16) | ((uint32_t)cc << 12) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_sxtw(Arm64Asm *a, int rd, int rn)              { a_emit(a, 0x93407C00U | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_lsr_imm(Arm64Asm *a, int rd, int rn, uint32_t sh)  { a_emit(a, 0xD340FC00U | ((sh & 63U) << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_add_lsl(Arm64Asm *a, int rd, int rn, int rm, uint32_t sh) { a_emit(a, 0x8B000000U | ((uint32_t)rm << 16) | ((sh & 63U) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_and_imm3(Arm64Asm *a, int rd, int rn)          { /* AND Xd, Xn, #3 (N=1, immr=0, imms=1) */ a_emit(a, 0x92400400U | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_and_imm0x7ff(Arm64Asm *a, int rd, int rn)      { /* AND Xd, Xn, #0x7ff (N=1, immr=0, imms=10) */ a_emit(a, 0x92402800U | ((uint32_t)rn << 5) | (uint32_t)rd); }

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
static inline void a_fmov_xd(Arm64Asm *a, int xd, int dn)           { a_emit(a, 0x9E660000U | ((uint32_t)dn << 5) | (uint32_t)xd); }
static inline void a_scvtf(Arm64Asm *a, int dd, int xn)             { a_emit(a, 0x9E620000U | ((uint32_t)xn << 5) | (uint32_t)dd); }
static inline void a_fcvtzs(Arm64Asm *a, int xd, int dn)            { a_emit(a, 0x9E780000U | ((uint32_t)dn << 5) | (uint32_t)xd); }
static inline void a_fadd(Arm64Asm *a, int dd, int dn, int dm)      { a_emit(a, 0x1E602800U | ((uint32_t)dm << 16) | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_fsub(Arm64Asm *a, int dd, int dn, int dm)      { a_emit(a, 0x1E603800U | ((uint32_t)dm << 16) | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_fmul(Arm64Asm *a, int dd, int dn, int dm)      { a_emit(a, 0x1E600800U | ((uint32_t)dm << 16) | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_fdiv(Arm64Asm *a, int dd, int dn, int dm)      { a_emit(a, 0x1E601800U | ((uint32_t)dm << 16) | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_fmadd(Arm64Asm *a, int dd, int dn, int dm, int da) { a_emit(a, 0x1F400000U | ((uint32_t)dm << 16) | ((uint32_t)da << 10) | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_fabs(Arm64Asm *a, int dd, int dn)              { a_emit(a, 0x1E60C000U | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_fneg(Arm64Asm *a, int dd, int dn)              { a_emit(a, 0x1E614000U | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_fsqrt(Arm64Asm *a, int dd, int dn)             { a_emit(a, 0x1E61C000U | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_frintp(Arm64Asm *a, int dd, int dn)            { a_emit(a, 0x1E64C000U | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_frintm(Arm64Asm *a, int dd, int dn)            { a_emit(a, 0x1E654000U | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_frintz(Arm64Asm *a, int dd, int dn)            { a_emit(a, 0x1E65C000U | ((uint32_t)dn << 5) | (uint32_t)dd); }
static inline void a_fcvt_sd(Arm64Asm *a, int sd, int dn)           { a_emit(a, 0x1E624000U | ((uint32_t)dn << 5) | (uint32_t)sd); }
static inline void a_fcvt_ds(Arm64Asm *a, int dd, int sn)           { a_emit(a, 0x1E22C000U | ((uint32_t)sn << 5) | (uint32_t)dd); }
static inline void a_fcsel(Arm64Asm *a, int dd, int dn, int dm, int cc) { a_emit(a, 0x1E600C00U | ((uint32_t)dm << 16) | ((uint32_t)cc << 12) | ((uint32_t)dn << 5) | (uint32_t)dd); }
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
static inline void a_ldr_idx8(Arm64Asm *a, int rt, int rn, int rm)   { a_emit(a, 0xF8607800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rt); }
static inline void a_str_idx8(Arm64Asm *a, int rt, int rn, int rm)   { a_emit(a, 0xF8207800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rt); }
static inline void a_ldr_d_idx8(Arm64Asm *a, int dt, int rn, int rm) { a_emit(a, 0xFC607800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)dt); }
static inline void a_str_d_idx8(Arm64Asm *a, int dt, int rn, int rm) { a_emit(a, 0xFC207800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)dt); }
static inline void a_ldr_s_idx4(Arm64Asm *a, int st, int rn, int rm) { a_emit(a, 0xBC607800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)st); }
static inline void a_str_s_idx4(Arm64Asm *a, int st, int rn, int rm) { a_emit(a, 0xBC207800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)st); }
static inline void a_ldrsw_idx4(Arm64Asm *a, int xt, int rn, int rm) { a_emit(a, 0xB8A07800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)xt); }
static inline void a_str_w_idx4(Arm64Asm *a, int wt, int rn, int rm) { a_emit(a, 0xB8207800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)wt); }
static inline void a_ldrb_idx(Arm64Asm *a, int wt, int rn, int rm)   { a_emit(a, 0x38606800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)wt); }
static inline void a_ldrsb_idx(Arm64Asm *a, int xt, int rn, int rm)  { a_emit(a, 0x38A06800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)xt); }
static inline void a_strb_idx(Arm64Asm *a, int wt, int rn, int rm)   { a_emit(a, 0x38206800U | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)wt); }
static inline void a_prfm_off(Arm64Asm *a, int rn, size_t off)       { a_emit(a, 0xF9800000U | (((uint32_t)(off >> 3) & 0xFFFU) << 10) | ((uint32_t)rn << 5)); }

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
        if (p.insn_idx < 0 || p.insn_idx >= a->len || p.insn_idx >= AJ_MAX_INSNS) {
            return -1;
        }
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

#define AJ_MAX_I64_DIGITS ((64 + PyLong_SHIFT - 1) / PyLong_SHIFT)

static inline void
aj_fill_preboxed_i64(PyLongObject *v, int64_t val)
{
    assert(!_PY_IS_SMALL_INT(val));
    uint64_t absv = (val < 0) ? (uint64_t)(-(val + 1)) + 1ULL : (uint64_t)val;
    digit *p = v->long_value.ob_digit;
    Py_ssize_t ndigits = 0;
    do {
        p[ndigits++] = (digit)(absv & PyLong_MASK);
        absv >>= PyLong_SHIFT;
    } while (absv != 0);
    v->long_value.lv_tag = ((size_t)ndigits << NON_SIZE_BITS) | (val < 0 ? SIGN_NEGATIVE : 0U);
}

static inline int
aj_prepare_store_i64(PyObject *cur, int64_t val, PyObject **boxed_out)
{
    *boxed_out = NULL;
    if (_PY_IS_SMALL_INT(val)) {
        return 0; /* infallible small int */
    }
    if (cur != NULL && PyLong_CheckExact(cur) &&
        !_Py_IsImmortal(cur) && Py_REFCNT(cur) == 1 &&
        _PyLong_IsCompact((PyLongObject *)cur))
    {
        uint64_t absv = (val < 0) ? (uint64_t)(-(val + 1)) + 1ULL : (uint64_t)val;
        if (absv < (uint64_t)PyLong_BASE) {
            return 0; /* infallible in-place compact reuse */
        }
    }
    PyObject *o = PyLong_FromLongLong((long long)val);
    if (o == NULL) {
        return -1;
    }
    *boxed_out = o;
    return 1;
}

static inline void
aj_commit_store_i64(PyObject **slot, int64_t val, PyObject *preboxed)
{
    if (preboxed != NULL) {
        Py_XSETREF(*slot, preboxed);
        return;
    }
    if (_PY_IS_SMALL_INT(val)) {
        PyObject *o = Py_NewRef((PyObject *)&_PyLong_SMALL_INTS[_PY_NSMALLNEGINTS + val]);
        Py_XSETREF(*slot, o);
        return;
    }
    PyLongObject *lo = (PyLongObject *)(*slot);
    uint64_t absv = (val < 0) ? (uint64_t)(-(val + 1)) + 1ULL : (uint64_t)val;
    lo->long_value.lv_tag = ((size_t)1 << NON_SIZE_BITS) | (val < 0 ? SIGN_NEGATIVE : 0U);
    lo->long_value.ob_digit[0] = (digit)absv;
}

static inline int
aj_prepare_store_f64(PyObject *cur, double val, PyObject **boxed_out)
{
    *boxed_out = NULL;
    if (cur != NULL && PyFloat_CheckExact(cur) &&
        !_Py_IsImmortal(cur) && Py_REFCNT(cur) == 1)
    {
        return 0; /* infallible in-place float reuse */
    }
    PyObject *o = PyFloat_FromDouble(val);
    if (o == NULL) {
        return -1;
    }
    *boxed_out = o;
    return 1;
}

static inline void
aj_commit_store_f64(PyObject **slot, double val, PyObject *preboxed)
{
    if (preboxed != NULL) {
        Py_XSETREF(*slot, preboxed);
        return;
    }
    ((PyFloatObject *)(*slot))->ob_fval = val;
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

/* Unbox a PyObject* in x_obj into dst (double if want_float, int64 otherwise); deopt on mismatch.
 * If hoisted_type_reg >= 0, uses that pre-loaded type pointer instead of loading from ctx. */
static void
a_emit_unbox_obj_ex(Arm64Asm *a, int x_obj, int want_float, int dst,
                    int hoisted_type_reg, int deopt_lbl)
{
    a_ldr(a, X_TMP1, x_obj, offsetof(PyObject, ob_type));
    if (want_float) {
        int treg = hoisted_type_reg;
        if (treg < 0) {
            a_ldr(a, X_TMP2, X_CTX, offsetof(AngeloJitCtx, pyfloat_type));
            treg = X_TMP2;
        }
        a_cmp(a, X_TMP1, treg);
        a_bcond(a, CC_NE, deopt_lbl);
        a_ldr_d(a, dst, x_obj, offsetof(PyFloatObject, ob_fval));
    }
    else {
        int treg = hoisted_type_reg;
        if (treg < 0) {
            a_ldr(a, X_TMP2, X_CTX, offsetof(AngeloJitCtx, pylong_type));
            treg = X_TMP2;
        }
        a_cmp(a, X_TMP1, treg);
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

/* =========================================================================
 * 5b. PEP 3118 Buffers, Intrinsic Classification, & Hardware Codegen
 * ========================================================================= */

/* Pure-C exact-unicode dict lookup: NEVER runs user __eq__/__hash__ or sets exceptions!
 * Returns 1 if d is an exact combined unicode dict (*out_val = value or NULL if absent),
 * or 0 if d is split/generic/non-exact (caller must treat as guard miss). */
static inline int
aj_dict_lookup_exact_unicode(PyDictObject *d, PyObject *key, PyObject **out_val)
{
    *out_val = NULL;
    if (d == NULL || !PyDict_CheckExact(d) ||
        d->ma_values != NULL || !DK_IS_UNICODE(d->ma_keys))
    {
        return 0;
    }
    Py_ssize_t idx = _PyDictKeys_StringLookup(d->ma_keys, key);
    if (idx >= 0 && idx < d->ma_keys->dk_nentries) {
        *out_val = DK_UNICODE_ENTRIES(d->ma_keys)[idx].me_value;
    }
    return 1;
}

/* Pure-C ASCII key lookup in an exact combined unicode dict (e.g. sys.modules):
 * ZERO allocations, ZERO Python callbacks, ZERO exceptions! */
static PyObject *
aj_dict_lookup_ascii(PyObject *dict_obj, const char *name)
{
    if (dict_obj == NULL || !PyDict_CheckExact(dict_obj)) return NULL;
    PyDictObject *d = (PyDictObject *)dict_obj;
    if (d->ma_values != NULL || !DK_IS_UNICODE(d->ma_keys)) return NULL;
    Py_ssize_t nlen = (Py_ssize_t)strlen(name);
    Py_ssize_t nentries = d->ma_keys->dk_nentries;
    PyDictUnicodeEntry *entries = DK_UNICODE_ENTRIES(d->ma_keys);
    for (Py_ssize_t i = 0; i < nentries; i++) {
        PyObject *k = entries[i].me_key;
        if (k != NULL && entries[i].me_value != NULL &&
            PyUnicode_GET_LENGTH(k) == nlen &&
            PyUnicode_IS_ASCII(k) &&
            memcmp(PyUnicode_1BYTE_DATA(k), name, (size_t)nlen) == 0)
        {
            return entries[i].me_value;
        }
    }
    return NULL;
}

static int
aj_is_supported_buffer_type(PyThreadState *tstate, PyObject *obj)
{
    if (obj == NULL) return 0;
    if (PyByteArray_CheckExact(obj) || PyBytes_CheckExact(obj) || PyMemoryView_Check(obj)) {
        return 1;
    }
    /* Exact stdlib array.array only: verify identity against sys.modules["array"].array
     * AND its defining heap-type module (defeats subclasses AND third-party C lookalikes). */
    PyTypeObject *tp = Py_TYPE(obj);
    if (tp->tp_base == &PyBaseObject_Type &&
        (tp->tp_flags & (Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_HEAPTYPE)) ==
            (Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_HEAPTYPE) &&
        tp->tp_as_buffer != NULL &&
        tp->tp_as_buffer->bf_getbuffer != NULL &&
        tp->tp_name != NULL &&
        strcmp(tp->tp_name, "array.array") == 0)
    {
        PyObject *arr_mod = aj_dict_lookup_ascii(tstate->interp->imports.modules, "array");
        if (arr_mod != NULL && PyModule_CheckExact(arr_mod) &&
            ((PyHeapTypeObject *)tp)->ht_module == arr_mod)
        {
            PyModuleObject *m = (PyModuleObject *)arr_mod;
            if (m->md_def != NULL && m->md_def->m_name != NULL &&
                strcmp(m->md_def->m_name, "array") == 0 &&
                aj_dict_lookup_ascii(m->md_dict, "array") == (PyObject *)tp)
            {
                return 1;
            }
        }
    }
    return 0;
}

static inline uint8_t
aj_buf_elem_type(uint8_t fmt)
{
    return (fmt == AJ_BUF_F64 || fmt == AJ_BUF_F32) ? AJ_T_FLOAT : AJ_T_INT;
}

/* Acquire and validate a 1D C-contiguous PEP 3118 buffer in a supported native format.
 * Fast path: if verified_tp != NULL && verified_tp_ver != 0 && Py_TYPE(obj) == verified_tp
 * && Py_TYPE(obj)->tp_version_tag == verified_tp_ver, skips the sys.modules scan.
 * (Sound against heap-type unload + address-reuse ABA because monotonic tp_version_tag
 * is never reused, and reading Py_TYPE(obj)->tp_version_tag is always on a live type.)
 * On failure returns 0 with NO active Py_buffer and NO pending Python exception. */
static int
aj_acquire_buffer(PyThreadState *tstate, PyObject *obj, PyTypeObject *verified_tp,
                  uint32_t verified_tp_ver, int need_writable,
                  Py_buffer *view_out, uint8_t *fmt_out)
{
    if (obj == NULL) {
        return 0;
    }
    PyTypeObject *tp = Py_TYPE(obj);
    if (verified_tp == NULL || verified_tp_ver == 0 ||
        tp != verified_tp || tp->tp_version_tag != verified_tp_ver)
    {
        if (!aj_is_supported_buffer_type(tstate, obj)) {
            return 0;
        }
    }
    memset(view_out, 0, sizeof(*view_out));
    if (PyObject_GetBuffer(obj, view_out, PyBUF_ND | PyBUF_STRIDES | PyBUF_FORMAT) < 0) {
        PyErr_Clear();
        return 0;
    }
    if (view_out->ndim != 1 || view_out->suboffsets != NULL || view_out->shape == NULL ||
        view_out->format == NULL || !PyBuffer_IsContiguous(view_out, 'C'))
    {
        PyBuffer_Release(view_out);
        return 0;
    }
    if (view_out->strides != NULL && view_out->strides[0] != view_out->itemsize) {
        PyBuffer_Release(view_out);
        return 0;
    }
    if (need_writable && view_out->readonly) {
        PyBuffer_Release(view_out);
        return 0;
    }
    /* Match Objects/memoryobject.c: ONLY bare or '@' native format prefixes are supported!
     * ('<' / '=' / '>' / '!' on memoryview raise NotImplementedError in CPython.) */
    const char *f = view_out->format;
    char fc = '\0';
    if (f[0] != '\0' && f[1] == '\0') {
        fc = f[0];
    }
    else if (f[0] == '@' && f[1] != '\0' && f[2] == '\0') {
        fc = f[1];
    }
    else {
        PyBuffer_Release(view_out);
        return 0;
    }
    uint8_t bfmt = AJ_BUF_NONE;
    Py_ssize_t expected_itemsize = 0;
    switch (fc) {
    case 'd': bfmt = AJ_BUF_F64; expected_itemsize = 8; break;
    case 'f': bfmt = AJ_BUF_F32; expected_itemsize = 4; break;
    case 'q':
    case 'l': bfmt = AJ_BUF_I64; expected_itemsize = 8; break;
    case 'i': bfmt = AJ_BUF_I32; expected_itemsize = 4; break;
    case 'B': bfmt = AJ_BUF_U8;  expected_itemsize = 1; break;
    case 'b': bfmt = AJ_BUF_I8;  expected_itemsize = 1; break;
    default:
        PyBuffer_Release(view_out);
        return 0;
    }
    if (view_out->itemsize != expected_itemsize ||
        view_out->shape[0] < 0 ||
        view_out->len != view_out->shape[0] * expected_itemsize ||
        (view_out->shape[0] > 0 && view_out->buf == NULL))
    {
        PyBuffer_Release(view_out);
        return 0;
    }
    *fmt_out = bfmt;
    return 1;
}

static int
aj_probe_buffer_info(PyThreadState *tstate, PyObject *obj, uint8_t *fmt_out, Py_ssize_t *len_out)
{
    Py_buffer view;
    if (!aj_acquire_buffer(tstate, obj, NULL, 0, 0, &view, fmt_out)) {
        return 0;
    }
    if (len_out != NULL) {
        *len_out = view.shape[0];
    }
    PyBuffer_Release(&view);
    return 1;
}

/* Classify exact genuine builtin or stdlib math C function (unfakeable). */
static uint8_t
aj_classify_intrinsic(PyThreadState *tstate, PyObject *obj)
{
    if (obj == NULL) return AJ_INT_NONE;
    if (obj == (PyObject *)&PyRange_Type) {
        return AJ_INT_RANGE;
    }
    if (obj == tstate->interp->callable_cache.len) {
        return AJ_INT_LEN;
    }
    if (!PyCFunction_CheckExact(obj)) {
        return AJ_INT_NONE;
    }
    PyObject *self = PyCFunction_GET_SELF(obj);
    if (self == NULL || !PyModule_CheckExact(self)) {
        return AJ_INT_NONE;
    }
    PyModuleObject *mod = (PyModuleObject *)self;
    PyMethodDef *ml = ((PyCFunctionObject *)obj)->m_ml;
    if (ml == NULL || ml->ml_name == NULL) {
        return AJ_INT_NONE;
    }
    /* Genuine interpreter builtins module */
    if (mod->md_dict == tstate->interp->builtins) {
        if (ml->ml_flags == METH_O) {
            if (strcmp(ml->ml_name, "abs") == 0) return AJ_INT_ABS;
            if (strcmp(ml->ml_name, "len") == 0) return AJ_INT_LEN;
        }
        else if (ml->ml_flags == (METH_FASTCALL | METH_KEYWORDS)) {
            if (strcmp(ml->ml_name, "min") == 0) return AJ_INT_MIN;
            if (strcmp(ml->ml_name, "max") == 0) return AJ_INT_MAX;
        }
        return AJ_INT_NONE;
    }
    /* Genuine stdlib math extension module (verified against sys.modules["math"]!) */
    PyObject *real_math = aj_dict_lookup_ascii(tstate->interp->imports.modules, "math");
    PyModuleDef *def = mod->md_def;
    if (self == real_math &&
        def != NULL && def->m_name != NULL && def->m_methods != NULL &&
        strcmp(def->m_name, "math") == 0 &&
        def->m_doc != NULL &&
        strncmp(def->m_doc, "This module provides access to the mathematical functions", 57) == 0)
    {
        /* Verify ml belongs to def->m_methods (guards against bogus wrappers) */
        int found = 0;
        for (const PyMethodDef *p = def->m_methods; p->ml_name != NULL; p++) {
            if (p == ml) {
                found = 1;
                break;
            }
        }
        if (!found) return AJ_INT_NONE;
        if (ml->ml_flags == METH_O) {
            if (strcmp(ml->ml_name, "sqrt") == 0)  return AJ_INT_MATH_SQRT;
            if (strcmp(ml->ml_name, "fabs") == 0)  return AJ_INT_MATH_FABS;
            if (strcmp(ml->ml_name, "floor") == 0) return AJ_INT_MATH_FLOOR;
            if (strcmp(ml->ml_name, "ceil") == 0)  return AJ_INT_MATH_CEIL;
            if (strcmp(ml->ml_name, "trunc") == 0) return AJ_INT_MATH_TRUNC;
        }
        else if (ml->ml_flags == METH_FASTCALL) {
            if (strcmp(ml->ml_name, "fma") == 0)   return AJ_INT_MATH_FMA;
        }
    }
    return AJ_INT_NONE;
}

/* Emit container subscript (list, tuple, or PEP 3118 buffer), optionally BCE'd. */
static void
a_emit_cont_subscr_ex(Arm64Asm *a, const AngeloJitCode *jc, int cont_idx, int idx_reg,
                      int want_float, int dst, int is_bce, int deopt_lbl)
{
    const AJContSpec *cs = &jc->conts[cont_idx];
    a_mov(a, X_TMP0, idx_reg);
    if (!is_bce) {
        a_ldr(a, X_TMP4, X_CTX, offsetof(AngeloJitCtx, cont_len) + (size_t)cont_idx * 8U);
        /* Support Python negative indexing: if (idx < 0) idx += len */
        a_cmp_imm(a, X_TMP0, 0);
        int sk_pos = a_skip_begin(a);
        a_add(a, X_TMP0, X_TMP0, X_TMP4);
        a_skip_end_bcond(a, sk_pos, CC_GE);
        /* Unsigned bounds check catches both idx < 0 (after +len) and idx >= len */
        a_cmp(a, X_TMP0, X_TMP4);
        a_bcond(a, CC_HS, deopt_lbl);
    }
    int base_r = cs->base_reg;
    if (base_r < 0) {
        a_ldr(a, X_TMP5, X_CTX, offsetof(AngeloJitCtx, cont_items) + (size_t)cont_idx * 8U);
        base_r = X_TMP5;
    }
    if (cs->kind == AJ_T_BUFFER) {
        switch (cs->buf_fmt) {
        case AJ_BUF_F64:
            a_ldr_d_idx8(a, dst, base_r, X_TMP0);
            break;
        case AJ_BUF_F32:
            a_ldr_s_idx4(a, dst, base_r, X_TMP0);
            a_fcvt_ds(a, dst, dst);
            break;
        case AJ_BUF_I64:
            a_ldr_idx8(a, dst, base_r, X_TMP0);
            break;
        case AJ_BUF_I32:
            a_ldrsw_idx4(a, dst, base_r, X_TMP0);
            break;
        case AJ_BUF_U8:
            a_ldrb_idx(a, dst, base_r, X_TMP0);
            break;
        case AJ_BUF_I8:
            a_ldrsb_idx(a, dst, base_r, X_TMP0);
            break;
        default:
            a->err = 1;
            break;
        }
    }
    else {
        a_ldr_idx8(a, X_TMP0, base_r, X_TMP0); /* PyObject *elem = ob_item[idx] */
        int hreg = want_float ? jc->hoist_pyfloat_reg : jc->hoist_pylong_reg;
        a_emit_unbox_obj_ex(a, X_TMP0, want_float, dst, hreg, deopt_lbl);
    }
}

/* Check whether storing (val_type, is_const_i64, const_i64) into buffer format can fault
 * on range check or int->double precision loss (independent of bounds check). */
static int
aj_buf_store_val_can_fault(uint8_t buf_fmt, uint8_t val_type, int is_const_i64, int64_t const_i64)
{
    switch (buf_fmt) {
    case AJ_BUF_F64:
    case AJ_BUF_F32:
        return (val_type == AJ_T_INT) ? 1 : 0; /* exact scvtf guard for |int| > 2^53 */
    case AJ_BUF_I64:
        return 0;
    case AJ_BUF_I32:
        if (val_type == AJ_T_BOOL) return 0;
        if (is_const_i64 && const_i64 >= INT32_MIN && const_i64 <= INT32_MAX) return 0;
        return 1;
    case AJ_BUF_U8:
        if (val_type == AJ_T_BOOL) return 0;
        if (is_const_i64 && const_i64 >= 0 && const_i64 <= 255) return 0;
        return 1;
    case AJ_BUF_I8:
        if (val_type == AJ_T_BOOL) return 0;
        if (is_const_i64 && const_i64 >= -128 && const_i64 <= 127) return 0;
        return 1;
    default:
        return 1;
    }
}

/* Emit PEP 3118 buffer store: all bounds & range checks run BEFORE the store! */
static void
a_emit_buf_store(Arm64Asm *a, const AngeloJitCode *jc, int cont_idx, int idx_reg,
                 int val_reg, uint8_t val_type, int is_const_i64, int64_t const_i64,
                 int is_bce, int deopt_lbl)
{
    const AJContSpec *cs = &jc->conts[cont_idx];
    a_mov(a, X_TMP0, idx_reg);
    if (!is_bce) {
        a_ldr(a, X_TMP4, X_CTX, offsetof(AngeloJitCtx, cont_len) + (size_t)cont_idx * 8U);
        a_cmp_imm(a, X_TMP0, 0);
        int sk_pos = a_skip_begin(a);
        a_add(a, X_TMP0, X_TMP0, X_TMP4);
        a_skip_end_bcond(a, sk_pos, CC_GE);
        a_cmp(a, X_TMP0, X_TMP4);
        a_bcond(a, CC_HS, deopt_lbl);
    }
    int base_r = cs->base_reg;
    if (base_r < 0) {
        a_ldr(a, X_TMP5, X_CTX, offsetof(AngeloJitCtx, cont_items) + (size_t)cont_idx * 8U);
        base_r = X_TMP5;
    }
    /* Preserve verified index in X_TMP4 across a_emit_scvtf_exact (which clobbers X_TMP0..X_TMP2) */
    switch (cs->buf_fmt) {
    case AJ_BUF_F64:
    case AJ_BUF_F32: {
        int dsrc = val_reg;
        if (val_type == AJ_T_INT) {
            a_mov(a, X_TMP4, X_TMP0);
            a_emit_scvtf_exact(a, D_TMP0, val_reg, deopt_lbl);
            a_mov(a, X_TMP0, X_TMP4);
            dsrc = D_TMP0;
        }
        else if (val_type == AJ_T_BOOL) {
            a_scvtf(a, D_TMP0, val_reg);
            dsrc = D_TMP0;
        }
        if (cs->buf_fmt == AJ_BUF_F64) {
            a_str_d_idx8(a, dsrc, base_r, X_TMP0);
        }
        else {
            a_fcvt_sd(a, D_TMP1, dsrc);
            a_str_s_idx4(a, D_TMP1, base_r, X_TMP0);
        }
        break;
    }
    case AJ_BUF_I64:
        a_str_idx8(a, val_reg, base_r, X_TMP0);
        break;
    case AJ_BUF_I32:
        if (aj_buf_store_val_can_fault(AJ_BUF_I32, val_type, is_const_i64, const_i64)) {
            a_sxtw(a, X_TMP1, val_reg);
            a_cmp(a, X_TMP1, val_reg);
            a_bcond(a, CC_NE, deopt_lbl);
        }
        a_str_w_idx4(a, val_reg, base_r, X_TMP0);
        break;
    case AJ_BUF_U8:
        if (aj_buf_store_val_can_fault(AJ_BUF_U8, val_type, is_const_i64, const_i64)) {
            /* Unsigned compare > 255 catches both < 0 and > 255 in 1 compare! */
            a_cmp_imm(a, val_reg, 255);
            a_bcond(a, CC_HI, deopt_lbl);
        }
        a_strb_idx(a, val_reg, base_r, X_TMP0);
        break;
    case AJ_BUF_I8:
        if (aj_buf_store_val_can_fault(AJ_BUF_I8, val_type, is_const_i64, const_i64)) {
            a_add_imm(a, X_TMP1, val_reg, 128);
            a_cmp_imm(a, X_TMP1, 255);
            a_bcond(a, CC_HI, deopt_lbl);
        }
        a_strb_idx(a, val_reg, base_r, X_TMP0);
        break;
    default:
        a->err = 1;
        break;
    }
}

/* Emit virtualized range(start, stop[, step]) into ctx->inner_{start,step,len}[depth].
 * Guarantees step != 0, len in [0, INT64_MAX], and start + len * step in [INT64_MIN, INT64_MAX]. */
static void
a_emit_vrange_setup(Arm64Asm *a, int depth, int nargs, const int *arg_regs, int deopt_lbl)
{
    size_t off_sta = offsetof(AngeloJitCtx, inner_start) + (size_t)depth * 8U;
    size_t off_stp = offsetof(AngeloJitCtx, inner_step)  + (size_t)depth * 8U;
    size_t off_len = offsetof(AngeloJitCtx, inner_len)   + (size_t)depth * 8U;

    if (nargs == 1) {
        /* range(stop): start=0, step=1, len = stop > 0 ? stop : 0 (cannot fault!) */
        a_mov_imm64(a, X_TMP0, 0);
        a_mov_imm64(a, X_TMP2, 1);
        a_cmp_imm(a, arg_regs[0], 0);
        a_csel(a, X_TMP3, arg_regs[0], X_XZR, CC_GT);
    }
    else if (nargs == 2) {
        /* range(start, stop): step=1; if start >= stop -> len=0; else len = stop - start (check VS) */
        a_mov(a, X_TMP0, arg_regs[0]);
        a_mov_imm64(a, X_TMP2, 1);
        a_mov_imm64(a, X_TMP3, 0);
        a_cmp(a, arg_regs[0], arg_regs[1]);
        int sk_empty = a_skip_begin(a);
        a_subs(a, X_TMP3, arg_regs[1], arg_regs[0]);
        a_bcond(a, CC_VS, deopt_lbl);
        a_skip_end_bcond(a, sk_empty, CC_GE);
    }
    else {
        /* range(start, stop, step): general exact signed-64 implementation */
        a_mov(a, X_TMP0, arg_regs[0]);
        a_mov(a, X_TMP1, arg_regs[1]);
        a_mov(a, X_TMP2, arg_regs[2]);
        a_cbz(a, X_TMP2, deopt_lbl); /* step == 0 -> ValueError */
        a_mov_imm64(a, X_TMP3, 0);
        a_cmp_imm(a, X_TMP2, 0);
        int sk_neg = a_skip_begin(a);

        /* step > 0 */
        a_cmp(a, X_TMP0, X_TMP1);
        int sk_pos_empty = a_skip_begin(a);
        a_sub(a, X_TMP3, X_TMP1, X_TMP0);
        a_sub_imm(a, X_TMP3, X_TMP3, 1);
        a_udiv(a, X_TMP3, X_TMP3, X_TMP2);
        a_add_imm(a, X_TMP3, X_TMP3, 1);
        a_cmp_imm(a, X_TMP3, 0);
        a_bcond(a, CC_LE, deopt_lbl); /* len > INT64_MAX */
        a_mul(a, X_TMP4, X_TMP3, X_TMP2);
        a_smulh(a, X_TMP5, X_TMP3, X_TMP2);
        a_cmp_asr63(a, X_TMP5, X_TMP4);
        a_bcond(a, CC_NE, deopt_lbl);
        a_adds(a, X_TMP4, X_TMP0, X_TMP4);
        a_bcond(a, CC_VS, deopt_lbl);
        a_skip_end_bcond(a, sk_pos_empty, CC_GE);
        int sk_done = a_skip_begin(a);

        /* step < 0 */
        a_skip_end_bcond(a, sk_neg, CC_LT);
        a_cmp(a, X_TMP0, X_TMP1);
        int sk_neg_empty = a_skip_begin(a);
        a_sub(a, X_TMP3, X_TMP0, X_TMP1);
        a_sub_imm(a, X_TMP3, X_TMP3, 1);
        a_sub(a, X_TMP4, X_XZR, X_TMP2); /* uint64 abs_step = -step */
        a_udiv(a, X_TMP3, X_TMP3, X_TMP4);
        a_add_imm(a, X_TMP3, X_TMP3, 1);
        a_cmp_imm(a, X_TMP3, 0);
        a_bcond(a, CC_LE, deopt_lbl);
        a_mul(a, X_TMP4, X_TMP3, X_TMP2);
        a_smulh(a, X_TMP5, X_TMP3, X_TMP2);
        a_cmp_asr63(a, X_TMP5, X_TMP4);
        a_bcond(a, CC_NE, deopt_lbl);
        a_adds(a, X_TMP4, X_TMP0, X_TMP4);
        a_bcond(a, CC_VS, deopt_lbl);
        a_skip_end_bcond(a, sk_neg_empty, CC_LE);

        a_skip_end_b(a, sk_done);
    }
    a_str(a, X_TMP0, X_CTX, off_sta);
    a_str(a, X_TMP2, X_CTX, off_stp);
    a_str(a, X_TMP3, X_CTX, off_len);
}

/* Emit loop-invariant BCE check at inner FOR_ITER_RANGE entry (after inner_* stored).
 * If range is empty (len <= 0), skips cleanly. If any BCE'd container is out of [0, len),
 * branches cleanly to LBL_INNER_HDR_DEOPT(lid) so CPython runs the inner loop natively. */
static void
a_emit_inner_bce_guard(Arm64Asm *a, const AJInnerLoop *il, int lid)
{
    if (il->bce_cont_mask == 0) return;
    int d = il->depth;
    a_ldr(a, X_TMP3, X_CTX, offsetof(AngeloJitCtx, inner_len) + (size_t)d * 8U);
    a_cmp_imm(a, X_TMP3, 0);
    int sk_empty = a_skip_begin(a);
    a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, inner_start) + (size_t)d * 8U);
    a_ldr(a, X_TMP2, X_CTX, offsetof(AngeloJitCtx, inner_step)  + (size_t)d * 8U);
    /* last = start + (len - 1) * step (guaranteed no int64 overflow by vrange setup!) */
    a_sub_imm(a, X_TMP4, X_TMP3, 1);
    a_mul(a, X_TMP4, X_TMP4, X_TMP2);
    a_add(a, X_TMP4, X_TMP0, X_TMP4);
    /* min_i in X_TMP5, max_i in X_TMP4 */
    a_cmp_imm(a, X_TMP2, 0);
    a_csel(a, X_TMP5, X_TMP0, X_TMP4, CC_GE);
    a_csel(a, X_TMP4, X_TMP4, X_TMP0, CC_GE);
    /* Verify min_i >= 0 */
    a_cmp_imm(a, X_TMP5, 0);
    a_bcond(a, CC_LT, LBL_INNER_HDR_DEOPT(lid));
    /* Verify max_i < cont_len[ci] for every BCE'd container */
    for (int ci = 0; ci < AJ_MAX_CONTAINERS; ci++) {
        if ((il->bce_cont_mask & (1U << ci)) == 0) continue;
        a_ldr(a, X_TMP6, X_CTX, offsetof(AngeloJitCtx, cont_len) + (size_t)ci * 8U);
        a_cmp(a, X_TMP4, X_TMP6);
        a_bcond(a, CC_GE, LBL_INNER_HDR_DEOPT(lid));
    }
    a_skip_end_bcond(a, sk_empty, CC_LE);
}

/* =========================================================================
 * 6. Bytecode Analyzer + Type Inference + Code Generator
 * ========================================================================= */

typedef struct {
    uint8_t type;
    /* Extra compile-time info for constants/methods/slots/containers/globals/ranges */
    uint8_t local_idx;
    uint8_t cont_idx;
    uint8_t method_guard_idx;
    uint8_t intrinsic_id;
    uint8_t src_kind;      /* AJSrcKind for AJ_T_MODULE */
    uint8_t src_idx;       /* local/deref/global idx for AJ_T_MODULE */
    uint8_t inner_lid;     /* AJInnerLoop index for AJ_T_VRANGE / AJ_T_VRANGE_IT */
    int8_t  iv_loop_id;    /* -1=none, 0=outer range IV, 1+lid=inner range IV */
    int     is_const_i64;
    int64_t const_i64;
} AJStackVal;

/* Analyze (a==NULL) or emit (a!=NULL) a hardware builtin or math intrinsic call.
 * Returns 1 on success, 0 if unsupported argument count/types. */
static int
aj_handle_intrinsic_call(
    Arm64Asm *a,
    uint8_t intr_id,
    int nargs,
    const AJStackVal *args,
    const int *arg_regs,
    int dst_x,
    int dst_d,
    int deopt_lbl,
    AJStackVal *ret_val_out,
    int *ret_reg_out,
    int *faulted_out)
{
    *faulted_out = 0;
    memset(ret_val_out, 0, sizeof(*ret_val_out));
    ret_val_out->iv_loop_id = -1;

    switch (intr_id) {
    case AJ_INT_ABS: {
        if (nargs != 1) return 0;
        uint8_t t = args[0].type;
        if (t == AJ_T_FLOAT) {
            if (dst_d > 7) return 0;
            if (a != NULL) a_fabs(a, dst_d, arg_regs[0]);
            ret_val_out->type = AJ_T_FLOAT;
            *ret_reg_out = dst_d;
            return 1;
        }
        if (t == AJ_T_INT) {
            if (dst_x > 7) return 0;
            *faulted_out = 1;
            if (a != NULL) {
                a_cmp_imm(a, arg_regs[0], 0);
                a_csneg(a, dst_x, arg_regs[0], arg_regs[0], CC_GE);
                a_cmp_imm(a, dst_x, 0);
                a_bcond(a, CC_LT, deopt_lbl); /* INT64_MIN overflow -> deopt */
            }
            ret_val_out->type = AJ_T_INT;
            *ret_reg_out = dst_x;
            return 1;
        }
        if (t == AJ_T_BOOL) {
            if (dst_x > 7) return 0;
            if (a != NULL) a_mov(a, dst_x, arg_regs[0]);
            ret_val_out->type = AJ_T_INT; /* abs(True) is int 1, NOT bool */
            *ret_reg_out = dst_x;
            return 1;
        }
        return 0;
    }

    case AJ_INT_LEN: {
        if (nargs != 1) return 0;
        uint8_t t = args[0].type;
        if (t != AJ_T_LIST && t != AJ_T_TUPLE && t != AJ_T_BUFFER) return 0;
        if (dst_x > 7) return 0;
        if (a != NULL) {
            a_ldr(a, dst_x, X_CTX, offsetof(AngeloJitCtx, cont_len) + (size_t)args[0].cont_idx * 8U);
        }
        ret_val_out->type = AJ_T_INT;
        *ret_reg_out = dst_x;
        return 1;
    }

    case AJ_INT_MIN:
    case AJ_INT_MAX: {
        if (nargs != 2) return 0;
        uint8_t t0 = args[0].type, t1 = args[1].type;
        /* Require identical types so mixed min(1, 2.0) / min(True, 1) keeps exact Python return type */
        if (t0 != t1) return 0;
        int is_min = (intr_id == AJ_INT_MIN);
        if (t0 == AJ_T_FLOAT) {
            if (dst_d > 7) return 0;
            if (a != NULL) {
                /* Exact Python b < a / b > a semantics (preserves first arg on NaN and -0.0/0.0!) */
                a_fcmp(a, arg_regs[1], arg_regs[0]);
                a_fcsel(a, dst_d, arg_regs[1], arg_regs[0], is_min ? CC_MI : CC_GT);
            }
            ret_val_out->type = AJ_T_FLOAT;
            *ret_reg_out = dst_d;
            return 1;
        }
        if (t0 == AJ_T_INT || t0 == AJ_T_BOOL) {
            if (dst_x > 7) return 0;
            if (a != NULL) {
                a_cmp(a, arg_regs[1], arg_regs[0]);
                a_csel(a, dst_x, arg_regs[1], arg_regs[0], is_min ? CC_LT : CC_GT);
            }
            ret_val_out->type = t0;
            *ret_reg_out = dst_x;
            return 1;
        }
        return 0;
    }

    case AJ_INT_MATH_SQRT: {
        if (nargs != 1) return 0;
        uint8_t t = args[0].type;
        if (t != AJ_T_FLOAT && t != AJ_T_INT && t != AJ_T_BOOL) return 0;
        if (dst_d > 7) return 0;
        *faulted_out = 1;
        if (a != NULL) {
            int dx = arg_regs[0];
            if (t == AJ_T_INT) { a_emit_scvtf_exact(a, D_TMP0, arg_regs[0], deopt_lbl); dx = D_TMP0; }
            else if (t == AJ_T_BOOL) { a_scvtf(a, D_TMP0, arg_regs[0]); dx = D_TMP0; }
            /* CC_MI branches ONLY on strictly < 0.0 (preserves -0.0, +0.0, +Inf, NaN!) */
            a_fcmp0(a, dx);
            a_bcond(a, CC_MI, deopt_lbl);
            a_fsqrt(a, dst_d, dx);
        }
        ret_val_out->type = AJ_T_FLOAT;
        *ret_reg_out = dst_d;
        return 1;
    }

    case AJ_INT_MATH_FABS: {
        if (nargs != 1) return 0;
        uint8_t t = args[0].type;
        if (t != AJ_T_FLOAT && t != AJ_T_INT && t != AJ_T_BOOL) return 0;
        if (dst_d > 7) return 0;
        if (t == AJ_T_INT) *faulted_out = 1;
        if (a != NULL) {
            int dx = arg_regs[0];
            if (t == AJ_T_INT) { a_emit_scvtf_exact(a, D_TMP0, arg_regs[0], deopt_lbl); dx = D_TMP0; }
            else if (t == AJ_T_BOOL) { a_scvtf(a, D_TMP0, arg_regs[0]); dx = D_TMP0; }
            a_fabs(a, dst_d, dx);
        }
        ret_val_out->type = AJ_T_FLOAT;
        *ret_reg_out = dst_d;
        return 1;
    }

    case AJ_INT_MATH_FLOOR:
    case AJ_INT_MATH_CEIL:
    case AJ_INT_MATH_TRUNC: {
        if (nargs != 1) return 0;
        uint8_t t = args[0].type;
        if (dst_x > 7) return 0;
        if (t == AJ_T_INT || t == AJ_T_BOOL) {
            if (a != NULL) a_mov(a, dst_x, arg_regs[0]);
            ret_val_out->type = AJ_T_INT;
            *ret_reg_out = dst_x;
            return 1;
        }
        if (t == AJ_T_FLOAT) {
            *faulted_out = 1;
            if (a != NULL) {
                if (intr_id == AJ_INT_MATH_FLOOR) a_frintm(a, D_TMP0, arg_regs[0]);
                else if (intr_id == AJ_INT_MATH_CEIL) a_frintp(a, D_TMP0, arg_regs[0]);
                else a_frintz(a, D_TMP0, arg_regs[0]);
                /* Guard r in [-2^63, +2^63) and finite (CC_LT rejects < -2^63/-Inf/NaN; CC_PL rejects >= +2^63/+Inf/NaN) */
                a_mov_f64(a, D_TMP1, -9223372036854775808.0);
                a_fcmp(a, D_TMP0, D_TMP1);
                a_bcond(a, CC_LT, deopt_lbl);
                a_mov_f64(a, D_TMP1, 9223372036854775808.0);
                a_fcmp(a, D_TMP0, D_TMP1);
                a_bcond(a, CC_PL, deopt_lbl);
                a_fcvtzs(a, dst_x, D_TMP0);
            }
            ret_val_out->type = AJ_T_INT;
            *ret_reg_out = dst_x;
            return 1;
        }
        return 0;
    }

    case AJ_INT_MATH_FMA: {
        if (nargs != 3) return 0;
        for (int i = 0; i < 3; i++) {
            uint8_t ti = args[i].type;
            if (ti != AJ_T_FLOAT && ti != AJ_T_INT && ti != AJ_T_BOOL) return 0;
        }
        if (dst_d > 7) return 0;
        *faulted_out = 1;
        if (a != NULL) {
            int dregs[3] = { D_TMP0, D_TMP1, D_TMP2 };
            for (int i = 0; i < 3; i++) {
                uint8_t ti = args[i].type;
                if (ti == AJ_T_FLOAT) a_fmov(a, dregs[i], arg_regs[i]);
                else if (ti == AJ_T_INT) a_emit_scvtf_exact(a, dregs[i], arg_regs[i], deopt_lbl);
                else a_scvtf(a, dregs[i], arg_regs[i]);
            }
            a_fmadd(a, D_TMP2, D_TMP0, D_TMP1, D_TMP2);
            /* Match Modules/mathmodule.c: fast path if finite (exp != 0x7FF), else deopt */
            a_fmov_xd(a, X_TMP0, D_TMP2);
            a_lsr_imm(a, X_TMP0, X_TMP0, 52);
            a_and_imm0x7ff(a, X_TMP0, X_TMP0);
            a_cmp_imm(a, X_TMP0, 0x7FF);
            a_bcond(a, CC_EQ, deopt_lbl);
            a_fmov(a, dst_d, D_TMP2);
        }
        ret_val_out->type = AJ_T_FLOAT;
        *ret_reg_out = dst_d;
        return 1;
    }

    default:
        return 0;
    }
}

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
            ((stk[k].type == AJ_T_LIST || stk[k].type == AJ_T_TUPLE || stk[k].type == AJ_T_BUFFER) &&
             merge_stk[tgt][k].cont_idx != stk[k].cont_idx) ||
            ((stk[k].type == AJ_T_METHOD || stk[k].type == AJ_T_PYFUNC) &&
             merge_stk[tgt][k].method_guard_idx != stk[k].method_guard_idx) ||
            (stk[k].type == AJ_T_INTRINSIC && merge_stk[tgt][k].intrinsic_id != stk[k].intrinsic_id) ||
            (stk[k].type == AJ_T_MODULE &&
             (merge_stk[tgt][k].src_kind != stk[k].src_kind || merge_stk[tgt][k].src_idx != stk[k].src_idx)) ||
            ((stk[k].type == AJ_T_VRANGE || stk[k].type == AJ_T_VRANGE_IT) &&
             merge_stk[tgt][k].inner_lid != stk[k].inner_lid))
        {
            return 0;
        }
        if (merge_stk[tgt][k].is_const_i64 != stk[k].is_const_i64 ||
            merge_stk[tgt][k].const_i64 != stk[k].const_i64)
        {
            merge_stk[tgt][k].is_const_i64 = 0;
        }
        if (merge_stk[tgt][k].iv_loop_id != stk[k].iv_loop_id) {
            merge_stk[tgt][k].iv_loop_id = -1;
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

static PyObject *
aj_resolve_source_obj(const AngeloJitCode *jc, PyThreadState *tstate,
                      _PyInterpreterFrame *frame, uint8_t src_kind, uint8_t src_idx)
{
    if (src_kind == AJ_SRC_LOCAL) {
        return frame->localsplus[src_idx];
    }
    if (src_kind == AJ_SRC_DEREF) {
        if (src_idx >= jc->nderefs) return NULL;
        PyObject *cell = frame->localsplus[jc->derefs[src_idx].cell_idx];
        if (cell == NULL || !PyCell_Check(cell)) return NULL;
        return PyCell_GET(cell);
    }
    if (src_kind == AJ_SRC_GLOBAL) {
        if (src_idx >= jc->nglobals) return NULL;
        const AJGlobalSpec *gs = &jc->globals[src_idx];
        if (gs->kind == AJ_G_MODULE) {
            PyObject *v = NULL;
            if (!aj_dict_lookup_exact_unicode((PyDictObject *)frame->f_globals, gs->name, &v)) {
                return NULL;
            }
            return v;
        }
        if (gs->kind == AJ_G_BUILTIN) {
            PyObject *gv = NULL, *bv = NULL;
            if (!aj_dict_lookup_exact_unicode((PyDictObject *)frame->f_globals, gs->name, &gv)) {
                return NULL;
            }
            if (gv != NULL) return NULL;
            if (!aj_dict_lookup_exact_unicode((PyDictObject *)frame->f_builtins, gs->name, &bv)) {
                return NULL;
            }
            return bv;
        }
        if (gs->kind == AJ_G_MOD_ATTR) {
            PyObject *mod = aj_resolve_source_obj(jc, tstate, frame, gs->parent_src, gs->parent_idx);
            if (mod == NULL || !PyModule_CheckExact(mod)) return NULL;
            PyObject *v = NULL;
            if (!aj_dict_lookup_exact_unicode((PyDictObject *)((PyModuleObject *)mod)->md_dict, gs->name, &v)) {
                return NULL;
            }
            return v;
        }
    }
    return NULL;
}

static int
aj_get_or_add_cont(AngeloJitCode *jc, uint8_t src_kind, uint8_t src_idx,
                   uint8_t kind, uint8_t buf_fmt, uint8_t elem_type,
                   PyTypeObject *buf_type, int is_write)
{
    for (int i = 0; i < jc->nconts; i++) {
        if (jc->conts[i].src_kind == src_kind && jc->conts[i].src_idx == src_idx) {
            if (jc->conts[i].kind != kind || jc->conts[i].buf_fmt != buf_fmt) {
                return -1;
            }
            if (elem_type != AJ_T_UNDEF) {
                if (jc->conts[i].elem_type == AJ_T_UNDEF) {
                    jc->conts[i].elem_type = elem_type;
                }
                else if (jc->conts[i].elem_type != elem_type) {
                    return -1;
                }
            }
            if (buf_type != NULL && jc->conts[i].buf_type == NULL) {
                if (buf_type->tp_version_tag == 0) {
                    PyUnstable_Type_AssignVersionTag(buf_type);
                }
                if (buf_type->tp_version_tag != 0) {
                    jc->conts[i].buf_type = buf_type;
                    jc->conts[i].buf_tp_version = buf_type->tp_version_tag;
                }
            }
            if (is_write) jc->conts[i].written = 1;
            return i;
        }
    }
    if (jc->nconts >= AJ_MAX_CONTAINERS) {
        return -1;
    }
    int idx = jc->nconts++;
    jc->conts[idx].src_kind = src_kind;
    jc->conts[idx].src_idx = src_idx;
    jc->conts[idx].kind = kind;
    jc->conts[idx].buf_fmt = buf_fmt;
    jc->conts[idx].elem_type = elem_type;
    jc->conts[idx].written = (uint8_t)is_write;
    jc->conts[idx].base_reg = -1;
    jc->conts[idx].buf_type = NULL;
    jc->conts[idx].buf_tp_version = 0;
    if (buf_type != NULL) {
        if (buf_type->tp_version_tag == 0) {
            PyUnstable_Type_AssignVersionTag(buf_type);
        }
        if (buf_type->tp_version_tag != 0) {
            jc->conts[idx].buf_type = buf_type;
            jc->conts[idx].buf_tp_version = buf_type->tp_version_tag;
        }
    }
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
        if (!jc->guards[i].is_plain_func &&
            jc->guards[i].self_local == self_local &&
            jc->guards[i].callee_func == callee)
        {
            return (jc->guards[i].tp_version_tag == tp_ver) ? i : -1;
        }
    }
    if (jc->nguards >= AJ_MAX_GUARDS) {
        return -1;
    }
    int idx = jc->nguards++;
    jc->guards[idx].is_plain_func = 0;
    jc->guards[idx].src_kind = AJ_SRC_LOCAL;
    jc->guards[idx].src_idx = self_local;
    jc->guards[idx].self_local = self_local;
    jc->guards[idx].tp_version_tag = tp_ver;
    jc->guards[idx].callee_func = callee;
    jc->guards[idx].func_version = callee->func_version;
    return idx;
}

static int
aj_get_or_add_func_guard(AngeloJitCode *jc, uint8_t src_kind, uint8_t src_idx,
                         PyFunctionObject *callee)
{
    if (callee == NULL || callee->func_version == 0) {
        return -1;
    }
    for (int i = 0; i < jc->nguards; i++) {
        if (jc->guards[i].is_plain_func &&
            jc->guards[i].src_kind == src_kind &&
            jc->guards[i].src_idx == src_idx)
        {
            return (jc->guards[i].callee_func == callee &&
                    jc->guards[i].func_version == callee->func_version) ? i : -1;
        }
    }
    if (jc->nguards >= AJ_MAX_GUARDS) {
        return -1;
    }
    int idx = jc->nguards++;
    jc->guards[idx].is_plain_func = 1;
    jc->guards[idx].src_kind = src_kind;
    jc->guards[idx].src_idx = src_idx;
    jc->guards[idx].self_local = 0;
    jc->guards[idx].tp_version_tag = 0;
    jc->guards[idx].callee_func = callee;
    jc->guards[idx].func_version = callee->func_version;
    return idx;
}

static int
aj_get_or_add_local_obj_guard(AngeloJitCode *jc, uint8_t local_idx, uint8_t val_type,
                              uint8_t intrinsic_id, PyObject *expected_obj)
{
    for (int i = 0; i < jc->nlocal_obj_guards; i++) {
        if (jc->local_obj_guards[i].local_idx == local_idx) {
            return (jc->local_obj_guards[i].expected_obj == expected_obj &&
                    jc->local_obj_guards[i].val_type == val_type) ? i : -1;
        }
    }
    if (jc->nlocal_obj_guards >= AJ_MAX_LOCAL_GUARDS) {
        return -1;
    }
    int idx = jc->nlocal_obj_guards++;
    jc->local_obj_guards[idx].local_idx = local_idx;
    jc->local_obj_guards[idx].val_type = val_type;
    jc->local_obj_guards[idx].intrinsic_id = intrinsic_id;
    jc->local_obj_guards[idx].expected_obj = expected_obj;
    return idx;
}

/* Classify a live PyObject loaded via LOAD_DEREF / LOAD_GLOBAL* / LOAD_ATTR_MODULE
 * and populate value type, container spec, intrinsic id, or pyfunc guard. */
static int
aj_classify_loaded_obj(
    AngeloJitCode *jc,
    PyThreadState *tstate,
    PyObject *val,
    uint8_t src_kind,
    uint8_t src_idx,
    uint8_t *val_type_out,
    uint8_t *intr_id_out,
    uint8_t *cont_idx_out,
    uint8_t *guard_idx_out)
{
    *val_type_out = AJ_T_UNDEF;
    *intr_id_out = AJ_INT_NONE;
    *cont_idx_out = 0;
    *guard_idx_out = 0;
    if (val == NULL) return 0;

    int64_t iv;
    uint8_t intr = aj_classify_intrinsic(tstate, val);
    if (intr != AJ_INT_NONE) {
        *val_type_out = AJ_T_INTRINSIC;
        *intr_id_out = intr;
        return 1;
    }
    if (PyFloat_CheckExact(val)) {
        *val_type_out = AJ_T_FLOAT;
        return 1;
    }
    if (aj_unbox_i64(val, &iv)) {
        *val_type_out = AJ_T_INT;
        return 1;
    }
    if (PyBool_Check(val)) {
        *val_type_out = AJ_T_BOOL;
        return 1;
    }
    if (PyList_CheckExact(val)) {
        int ci = aj_get_or_add_cont(jc, src_kind, src_idx, AJ_T_LIST, AJ_BUF_NONE, AJ_T_UNDEF, NULL, 0);
        if (ci < 0) return 0;
        *val_type_out = AJ_T_LIST;
        *cont_idx_out = (uint8_t)ci;
        return 1;
    }
    if (PyTuple_CheckExact(val)) {
        int ci = aj_get_or_add_cont(jc, src_kind, src_idx, AJ_T_TUPLE, AJ_BUF_NONE, AJ_T_UNDEF, NULL, 0);
        if (ci < 0) return 0;
        *val_type_out = AJ_T_TUPLE;
        *cont_idx_out = (uint8_t)ci;
        return 1;
    }
    uint8_t bfmt = AJ_BUF_NONE;
    if (aj_probe_buffer_info(tstate, val, &bfmt, NULL)) {
        int ci = aj_get_or_add_cont(jc, src_kind, src_idx, AJ_T_BUFFER, bfmt,
                                    aj_buf_elem_type(bfmt), Py_TYPE(val), 0);
        if (ci < 0) return 0;
        *val_type_out = AJ_T_BUFFER;
        *cont_idx_out = (uint8_t)ci;
        return 1;
    }
    if (PyModule_CheckExact(val)) {
        PyObject *mdict = ((PyModuleObject *)val)->md_dict;
        if (mdict == NULL || !PyDict_CheckExact(mdict)) return 0;
        *val_type_out = AJ_T_MODULE;
        return 1;
    }
    if (PyFunction_Check(val)) {
        PyFunctionObject *fn = (PyFunctionObject *)val;
        int gidx = aj_get_or_add_func_guard(jc, src_kind, src_idx, fn);
        if (gidx < 0) return 0;
        *val_type_out = AJ_T_PYFUNC;
        *guard_idx_out = (uint8_t)gidx;
        return 1;
    }
    return 0;
}

static int
aj_get_or_add_deref(AngeloJitCode *jc, PyThreadState *tstate, _PyInterpreterFrame *frame,
                    uint8_t cell_idx)
{
    for (int i = 0; i < jc->nderefs; i++) {
        if (jc->derefs[i].cell_idx == cell_idx) {
            return i;
        }
    }
    if (jc->nderefs >= AJ_MAX_DEREFS) return -1;
    PyObject *cell = frame->localsplus[cell_idx];
    if (cell == NULL || !PyCell_Check(cell)) return -1;
    PyObject *val = PyCell_GET(cell);
    if (val == NULL) return -1;

    int idx = jc->nderefs;
    uint8_t vt, intr, ci, gi;
    if (!aj_classify_loaded_obj(jc, tstate, val, AJ_SRC_DEREF, (uint8_t)idx,
                                &vt, &intr, &ci, &gi))
    {
        return -1;
    }
    jc->nderefs++;
    jc->derefs[idx].cell_idx = cell_idx;
    jc->derefs[idx].val_type = vt;
    jc->derefs[idx].intrinsic_id = intr;
    jc->derefs[idx].cont_idx = ci;
    jc->derefs[idx].guard_idx = gi;
    jc->derefs[idx].expected_obj = (vt == AJ_T_MODULE || vt == AJ_T_INTRINSIC || vt == AJ_T_PYFUNC) ? val : NULL;
    return idx;
}

/* Resolve a global/builtin name at compile time and register AJGlobalSpec. */
static int
aj_get_or_add_global(AngeloJitCode *jc, PyThreadState *tstate, _PyInterpreterFrame *frame,
                     PyObject *gname)
{
    if (gname == NULL || !PyUnicode_CheckExact(gname)) return -1;
    for (int i = 0; i < jc->nglobals; i++) {
        if ((jc->globals[i].kind == AJ_G_MODULE || jc->globals[i].kind == AJ_G_BUILTIN) &&
            jc->globals[i].name == gname)
        {
            return i;
        }
    }
    if (jc->nglobals >= AJ_MAX_GLOBALS) return -1;
    PyDictObject *gdict = (PyDictObject *)frame->f_globals;
    PyDictObject *bdict = (PyDictObject *)frame->f_builtins;
    if (gdict == NULL || !PyDict_CheckExact(gdict) ||
        gdict->ma_values != NULL || !DK_IS_UNICODE(gdict->ma_keys))
    {
        return -1;
    }

    uint8_t gkind = AJ_G_MODULE;
    Py_ssize_t eidx = _PyDictKeys_StringLookup(gdict->ma_keys, gname);
    PyObject *val = NULL;
    if (eidx >= 0 && eidx < gdict->ma_keys->dk_nentries) {
        val = DK_UNICODE_ENTRIES(gdict->ma_keys)[eidx].me_value;
    }
    if (val != NULL) {
        if (eidx > UINT16_MAX) return -1;
        gkind = AJ_G_MODULE;
    }
    else {
        if (bdict == NULL || !PyDict_CheckExact(bdict) ||
            bdict->ma_values != NULL || !DK_IS_UNICODE(bdict->ma_keys))
        {
            return -1;
        }
        eidx = _PyDictKeys_StringLookup(bdict->ma_keys, gname);
        if (eidx < 0 || eidx > UINT16_MAX || eidx >= bdict->ma_keys->dk_nentries) {
            return -1;
        }
        val = DK_UNICODE_ENTRIES(bdict->ma_keys)[eidx].me_value;
        if (val == NULL) return -1;
        gkind = AJ_G_BUILTIN;
    }

    /* Snapshot dict versions for 1-compare O(1) OSR entry guard */
    if (jc->globals_dk_version == 0) {
        jc->globals_dk_version = _PyDictKeys_GetVersionForCurrentState(tstate->interp, gdict->ma_keys);
    }
    if (gkind == AJ_G_BUILTIN && jc->builtins_dk_version == 0) {
        jc->builtins_dk_version = _PyDictKeys_GetVersionForCurrentState(tstate->interp, bdict->ma_keys);
    }

    int idx = jc->nglobals;
    uint8_t vt, intr, ci, gi;
    if (!aj_classify_loaded_obj(jc, tstate, val, AJ_SRC_GLOBAL, (uint8_t)idx,
                                &vt, &intr, &ci, &gi))
    {
        return -1;
    }
    jc->nglobals++;
    jc->globals[idx].kind = gkind;
    jc->globals[idx].val_type = vt;
    jc->globals[idx].intrinsic_id = intr;
    jc->globals[idx].cont_idx = ci;
    jc->globals[idx].guard_idx = gi;
    jc->globals[idx].parent_src = 0;
    jc->globals[idx].parent_idx = 0;
    jc->globals[idx].entry_idx = (uint16_t)eidx;
    jc->globals[idx].mod_dk_version = 0;
    jc->globals[idx].name = gname;
    jc->globals[idx].expected_obj = (vt == AJ_T_MODULE || vt == AJ_T_INTRINSIC || vt == AJ_T_PYFUNC) ? val : NULL;
    return idx;
}

/* Resolve an attribute on a guarded module (e.g. math.sqrt, math.pi) and register AJGlobalSpec. */
static int
aj_get_or_add_mod_attr(AngeloJitCode *jc, PyThreadState *tstate, _PyInterpreterFrame *frame,
                       uint8_t parent_src, uint8_t parent_idx, PyObject *aname)
{
    if (aname == NULL || !PyUnicode_CheckExact(aname)) return -1;
    for (int i = 0; i < jc->nglobals; i++) {
        if (jc->globals[i].kind == AJ_G_MOD_ATTR &&
            jc->globals[i].parent_src == parent_src &&
            jc->globals[i].parent_idx == parent_idx &&
            jc->globals[i].name == aname)
        {
            return i;
        }
    }
    if (jc->nglobals >= AJ_MAX_GLOBALS) return -1;
    PyObject *mod = aj_resolve_source_obj(jc, tstate, frame, parent_src, parent_idx);
    if (mod == NULL || !PyModule_CheckExact(mod)) return -1;
    PyDictObject *mdict = (PyDictObject *)((PyModuleObject *)mod)->md_dict;
    if (mdict == NULL || !PyDict_CheckExact(mdict) ||
        mdict->ma_values != NULL || !DK_IS_UNICODE(mdict->ma_keys))
    {
        return -1;
    }
    Py_ssize_t eidx = _PyDictKeys_StringLookup(mdict->ma_keys, aname);
    if (eidx < 0 || eidx > UINT16_MAX || eidx >= mdict->ma_keys->dk_nentries) return -1;
    PyObject *val = DK_UNICODE_ENTRIES(mdict->ma_keys)[eidx].me_value;
    if (val == NULL) return -1;
    uint32_t mver = _PyDictKeys_GetVersionForCurrentState(tstate->interp, mdict->ma_keys);

    int idx = jc->nglobals;
    uint8_t vt, intr, ci, gi;
    if (!aj_classify_loaded_obj(jc, tstate, val, AJ_SRC_GLOBAL, (uint8_t)idx,
                                &vt, &intr, &ci, &gi))
    {
        return -1;
    }
    jc->nglobals++;
    jc->globals[idx].kind = AJ_G_MOD_ATTR;
    jc->globals[idx].val_type = vt;
    jc->globals[idx].intrinsic_id = intr;
    jc->globals[idx].cont_idx = ci;
    jc->globals[idx].guard_idx = gi;
    jc->globals[idx].parent_src = parent_src;
    jc->globals[idx].parent_idx = parent_idx;
    jc->globals[idx].entry_idx = (uint16_t)eidx;
    jc->globals[idx].mod_dk_version = mver;
    jc->globals[idx].name = aname;
    jc->globals[idx].expected_obj = (vt == AJ_T_MODULE || vt == AJ_T_INTRINSIC || vt == AJ_T_PYFUNC) ? val : NULL;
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

/* Generalized leaf callable inliner: supports BOTH __slots__ methods (has_self=1)
 * AND plain non-recursive Python helper functions (has_self=0), including:
 *   - STORE_FAST*, LOAD_FAST*, LOAD_CONST, COPY, SWAP, POP_TOP, PUSH_NULL
 *   - UNARY_*, TO_BOOL*, BINARY_OP*, COMPARE_OP*
 *   - LOAD_ATTR_SLOT / STORE_ATTR_SLOT, BINARY_SUBSCR* (lists/tuples/buffers)
 *   - LOAD_GLOBAL* / LOAD_ATTR* / CALL* for builtin & math intrinsics & numeric globals
 *   - Short forward branches (POP_JUMP_IF_FALSE/TRUE, JUMP_FORWARD) & multi-RETURN
 * Callee float locals live in free caller-saved FPRs d20..d27; int/bool callee locals
 * live in ctx->inline_i64[0..7] (zero register clashes with caller expression stack!). */
#define D_INL0 20
typedef struct {
    int pos;
    int tgt_pc; /* >= 0: callee bytecode PC; -1: inline exit */
    AJPatchKind kind;
    int cc_or_reg;
} AJInlinePatch;

/* Heap-allocated CFG merge scratch buffers (keeps C stack frames < 4 KiB
 * even on small worker thread stacks like threading.stack_size(256*1024)!). */
typedef struct {
    int           seen_sp[129];
    AJStackVal    merge_stk[129][AJ_MAX_STACK];
    int           merge_sreg[129][AJ_MAX_STACK];
    uint32_t      merge_def[129];
    int           clbl[129];
    AJInlinePatch cpatch[64];
} AJInlineMergeScratch;

typedef struct {
    int                  seen_sp[AJ_MAX_BC_LEN + 1];
    AJStackVal           merge_stk[AJ_MAX_BC_LEN + 1][AJ_MAX_STACK];
    int                  merge_sreg[AJ_MAX_BC_LEN + 1][AJ_MAX_STACK];
    AJInlineMergeScratch inl;
} AJLoopMergeScratch;

typedef struct {
    int        seen_sp[AJ_MAX_BC_LEN + 1];
    AJStackVal merge_stk[AJ_MAX_BC_LEN + 1][AJ_MAX_STACK];
    int        merge_sreg[AJ_MAX_BC_LEN + 1][AJ_MAX_STACK];
    uint32_t   merge_def[AJ_MAX_BC_LEN + 1];
    int        pc_sp[AJ_MAX_BC_LEN + 1];
    uint32_t   pc_def[AJ_MAX_BC_LEN + 1];
} AJFuncMergeScratch;

static inline void
a_inl_load_local(Arm64Asm *a, uint8_t type, int loc, int dst_reg)
{
    if (type == AJ_T_FLOAT) a_fmov(a, dst_reg, D_INL0 + loc);
    else a_ldr(a, dst_reg, X_CTX, offsetof(AngeloJitCtx, inline_i64) + (size_t)loc * 8U);
}

static inline void
a_inl_store_local(Arm64Asm *a, uint8_t type, int loc, int src_reg)
{
    if (type == AJ_T_FLOAT) a_fmov(a, D_INL0 + loc, src_reg);
    else a_str(a, src_reg, X_CTX, offsetof(AngeloJitCtx, inline_i64) + (size_t)loc * 8U);
}

static int
aj_inline_leaf_callable(
    AngeloJitCode *jc,
    PyThreadState *tstate,
    _PyInterpreterFrame *frame,
    PyFunctionObject *callee,
    int has_self,
    uint8_t self_local,
    int nargs,
    const AJStackVal *arg_vals,
    const int *arg_regs,
    int base_x,
    int base_d,
    Arm64Asm *a,          /* NULL during analysis pass */
    AJInlineMergeScratch *ims,
    int deopt_lbl,
    AJStackVal *ret_val_out,
    int *ret_reg_out,
    int *callee_faulted_out,
    int *uses_globals_out)
{
    *callee_faulted_out = 0;
    *uses_globals_out = 0;
    if (callee == NULL || (PyObject *)callee == frame->f_funcobj) return 0;
    PyCodeObject *cco = (PyCodeObject *)PyFunction_GET_CODE(callee);
    if (cco == NULL || cco->_co_monitoring != NULL) return 0;
    if ((cco->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) != 0)
        return 0;
    if (cco->co_kwonlyargcount != 0 || cco->co_nfreevars != 0 || cco->co_ncellvars != 0)
        return 0;
    int expected_args = nargs + (has_self ? 1 : 0);
    if (cco->co_argcount != expected_args || cco->co_nlocals > AJ_MAX_INLINE_LOCALS)
        return 0;

    int clen = (int)Py_SIZE(cco);
    if (clen <= 0 || clen > 128) return 0;
    _Py_CODEUNIT *ccode = _PyCode_CODE(cco);

    AJStackVal cloc[AJ_MAX_INLINE_LOCALS];
    memset(cloc, 0, sizeof(cloc));
    for (int i = 0; i < AJ_MAX_INLINE_LOCALS; i++) cloc[i].iv_loop_id = -1;
    uint32_t def_locals = 0;

    int arg_off = 0;
    if (has_self) {
        cloc[0].type = AJ_T_SLOT_OBJ;
        cloc[0].local_idx = self_local;
        def_locals |= 1U;
        arg_off = 1;
    }
    for (int i = 0; i < nargs; i++) {
        int li = arg_off + i;
        cloc[li] = arg_vals[i];
        cloc[li].iv_loop_id = -1;
        cloc[li].is_const_i64 = 0;
        def_locals |= (1U << li);
        if (a != NULL) {
            if (cloc[li].type == AJ_T_FLOAT || cloc[li].type == AJ_T_INT || cloc[li].type == AJ_T_BOOL) {
                a_inl_store_local(a, cloc[li].type, li, arg_regs[i]);
            }
        }
    }

    int        *seen_sp    = ims->seen_sp;
    AJStackVal (*merge_stk)[AJ_MAX_STACK] = ims->merge_stk;
    int        (*merge_sreg)[AJ_MAX_STACK] = ims->merge_sreg;
    uint32_t   *merge_def  = ims->merge_def;
    int        *clbl       = ims->clbl;
    for (int i = 0; i <= clen; i++) {
        seen_sp[i] = -1;
        merge_def[i] = 0;
        clbl[i] = -1;
    }
    AJInlinePatch *cpatch = ims->cpatch;
    int ncpatch = 0;

    AJStackVal stk[AJ_MAX_STACK];
    int sreg[AJ_MAX_STACK];
    int sp = 0;
    int reachable = 1;
    uint8_t ret_type = AJ_T_UNDEF;
    int has_return = 0;
    int same_globals = (callee->func_globals == frame->f_globals &&
                        callee->func_builtins == frame->f_builtins);

    int pc = 0;
    while (pc < clen) {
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
                for (int k = 0; k < sp; k++) stk[k] = merge_stk[pc][k];
            }
        }
        else if (!reachable) {
            uint8_t dop = ccode[pc].op.code;
            if (dop == EXTENDED_ARG) return 0;
            pc += aj_instr_size(dop);
            continue;
        }
        if (a != NULL) clbl[pc] = a->len;

        uint8_t op = ccode[pc].op.code;
        uint8_t arg = ccode[pc].op.arg;
        int sz = aj_instr_size(op);
        if (op == EXTENDED_ARG) return 0;

        int next_x = base_x, next_d = base_d;
        for (int k = 0; k < sp; k++) {
            if (stk[k].type == AJ_T_FLOAT && sreg[k] >= next_d) next_d = sreg[k] + 1;
            else if ((stk[k].type == AJ_T_INT || stk[k].type == AJ_T_BOOL) && sreg[k] >= next_x) next_x = sreg[k] + 1;
        }

        switch (op) {
        case NOP:
        case RESUME:
        case RESUME_CHECK:
            break;

        case PUSH_NULL:
            if (sp >= AJ_MAX_STACK) return 0;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = AJ_T_NONE;
            stk[sp].iv_loop_id = -1;
            sreg[sp] = -1;
            sp++;
            break;

        case LOAD_FAST:
        case LOAD_FAST_CHECK:
            if (arg >= AJ_MAX_INLINE_LOCALS || (def_locals & (1U << arg)) == 0 ||
                cloc[arg].type == AJ_T_UNDEF || sp >= AJ_MAX_STACK)
                return 0;
            stk[sp] = cloc[arg];
            if (stk[sp].type == AJ_T_FLOAT) {
                if (next_d > 7) return 0;
                sreg[sp] = next_d;
                if (a != NULL) a_inl_load_local(a, AJ_T_FLOAT, arg, next_d);
            }
            else if (stk[sp].type == AJ_T_INT || stk[sp].type == AJ_T_BOOL) {
                if (next_x > 7) return 0;
                sreg[sp] = next_x;
                if (a != NULL) a_inl_load_local(a, stk[sp].type, arg, next_x);
            }
            else {
                sreg[sp] = -1;
            }
            sp++;
            break;

        case LOAD_FAST_LOAD_FAST: {
            uint8_t pair[2] = { (uint8_t)(arg >> 4), (uint8_t)(arg & 15) };
            for (int k = 0; k < 2; k++) {
                uint8_t li = pair[k];
                if (li >= AJ_MAX_INLINE_LOCALS || (def_locals & (1U << li)) == 0 ||
                    cloc[li].type == AJ_T_UNDEF || sp >= AJ_MAX_STACK)
                    return 0;
                stk[sp] = cloc[li];
                if (stk[sp].type == AJ_T_FLOAT) {
                    if (next_d > 7) return 0;
                    sreg[sp] = next_d++;
                    if (a != NULL) a_inl_load_local(a, AJ_T_FLOAT, li, sreg[sp]);
                }
                else if (stk[sp].type == AJ_T_INT || stk[sp].type == AJ_T_BOOL) {
                    if (next_x > 7) return 0;
                    sreg[sp] = next_x++;
                    if (a != NULL) a_inl_load_local(a, stk[sp].type, li, sreg[sp]);
                }
                else {
                    sreg[sp] = -1;
                }
                sp++;
            }
            break;
        }

        case STORE_FAST: {
            if (arg >= AJ_MAX_INLINE_LOCALS || sp < 1) return 0;
            AJStackVal v = stk[--sp];
            if (v.type != AJ_T_INT && v.type != AJ_T_FLOAT && v.type != AJ_T_BOOL) return 0;
            if (cloc[arg].type != AJ_T_UNDEF && cloc[arg].type != v.type) return 0;
            cloc[arg] = v;
            cloc[arg].is_const_i64 = 0;
            cloc[arg].iv_loop_id = -1;
            def_locals |= (1U << arg);
            if (a != NULL) a_inl_store_local(a, v.type, arg, sreg[sp]);
            break;
        }

        case STORE_FAST_LOAD_FAST: {
            uint8_t st = (uint8_t)(arg >> 4), ld = (uint8_t)(arg & 15);
            if (st >= AJ_MAX_INLINE_LOCALS || ld >= AJ_MAX_INLINE_LOCALS || sp < 1) return 0;
            AJStackVal v = stk[--sp];
            if (v.type != AJ_T_INT && v.type != AJ_T_FLOAT && v.type != AJ_T_BOOL) return 0;
            if (cloc[st].type != AJ_T_UNDEF && cloc[st].type != v.type) return 0;
            cloc[st] = v;
            cloc[st].is_const_i64 = 0;
            cloc[st].iv_loop_id = -1;
            def_locals |= (1U << st);
            if (a != NULL) a_inl_store_local(a, v.type, st, sreg[sp]);

            if ((def_locals & (1U << ld)) == 0 || cloc[ld].type == AJ_T_UNDEF) return 0;
            int rx = base_x, rd = base_d;
            for (int k = 0; k < sp; k++) {
                if (stk[k].type == AJ_T_FLOAT && sreg[k] >= rd) rd = sreg[k] + 1;
                else if ((stk[k].type == AJ_T_INT || stk[k].type == AJ_T_BOOL) && sreg[k] >= rx) rx = sreg[k] + 1;
            }
            stk[sp] = cloc[ld];
            if (stk[sp].type == AJ_T_FLOAT) {
                if (rd > 7) return 0;
                sreg[sp] = rd;
                if (a != NULL) a_inl_load_local(a, AJ_T_FLOAT, ld, rd);
            }
            else if (stk[sp].type == AJ_T_INT || stk[sp].type == AJ_T_BOOL) {
                if (rx > 7) return 0;
                sreg[sp] = rx;
                if (a != NULL) a_inl_load_local(a, stk[sp].type, ld, rx);
            }
            else {
                sreg[sp] = -1;
            }
            sp++;
            break;
        }

        case STORE_FAST_STORE_FAST: {
            uint8_t pair[2] = { (uint8_t)(arg >> 4), (uint8_t)(arg & 15) };
            if (pair[0] >= AJ_MAX_INLINE_LOCALS || pair[1] >= AJ_MAX_INLINE_LOCALS || sp < 2) return 0;
            for (int k = 0; k < 2; k++) {
                AJStackVal v = stk[--sp];
                if (v.type != AJ_T_INT && v.type != AJ_T_FLOAT && v.type != AJ_T_BOOL) return 0;
                if (cloc[pair[k]].type != AJ_T_UNDEF && cloc[pair[k]].type != v.type) return 0;
                cloc[pair[k]] = v;
                cloc[pair[k]].is_const_i64 = 0;
                cloc[pair[k]].iv_loop_id = -1;
                def_locals |= (1U << pair[k]);
                if (a != NULL) a_inl_store_local(a, v.type, pair[k], sreg[sp]);
            }
            break;
        }

        case LOAD_CONST: {
            PyObject *c = PyTuple_GET_ITEM(cco->co_consts, arg);
            if (sp >= AJ_MAX_STACK) return 0;
            int64_t iv;
            double dv;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].iv_loop_id = -1;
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

        case LOAD_GLOBAL:
        case LOAD_GLOBAL_MODULE:
        case LOAD_GLOBAL_BUILTIN: {
            if (!same_globals) return 0;
            *uses_globals_out = 1;
            int push_null = (arg & 1);
            if (sp + 1 + push_null > AJ_MAX_STACK) return 0;
            PyObject *gname = PyTuple_GET_ITEM(cco->co_names, arg >> 1);
            int gidx = aj_get_or_add_global(jc, tstate, frame, gname);
            if (gidx < 0) return 0;
            const AJGlobalSpec *gs = &jc->globals[gidx];
            if (gs->val_type == AJ_T_PYFUNC) return 0; /* no nested pyfunc inlining */
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = gs->val_type;
            stk[sp].iv_loop_id = -1;
            if (gs->val_type == AJ_T_FLOAT) {
                if (next_d > 7) return 0;
                sreg[sp] = next_d;
                if (a != NULL) a_ldr_d(a, next_d, X_CTX, offsetof(AngeloJitCtx, globals_f64) + (size_t)gidx * 8U);
            }
            else if (gs->val_type == AJ_T_INT || gs->val_type == AJ_T_BOOL) {
                if (next_x > 7) return 0;
                sreg[sp] = next_x;
                if (a != NULL) a_ldr(a, next_x, X_CTX, offsetof(AngeloJitCtx, globals_i64) + (size_t)gidx * 8U);
            }
            else if (gs->val_type == AJ_T_INTRINSIC) {
                stk[sp].intrinsic_id = gs->intrinsic_id;
                sreg[sp] = -1;
            }
            else if (gs->val_type == AJ_T_MODULE) {
                stk[sp].src_kind = AJ_SRC_GLOBAL;
                stk[sp].src_idx = (uint8_t)gidx;
                sreg[sp] = -1;
            }
            else if (gs->val_type == AJ_T_LIST || gs->val_type == AJ_T_TUPLE || gs->val_type == AJ_T_BUFFER) {
                stk[sp].cont_idx = gs->cont_idx;
                sreg[sp] = -1;
            }
            else {
                return 0;
            }
            sp++;
            if (push_null) {
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = AJ_T_NONE;
                stk[sp].iv_loop_id = -1;
                sreg[sp] = -1;
                sp++;
            }
            break;
        }

        case LOAD_ATTR:
        case LOAD_ATTR_MODULE: {
            if (sp < 1 || stk[sp - 1].type != AJ_T_MODULE) return 0;
            if (!same_globals) return 0;
            *uses_globals_out = 1;
            int push_null = (arg & 1);
            if (push_null && sp >= AJ_MAX_STACK) return 0;
            PyObject *aname = PyTuple_GET_ITEM(cco->co_names, arg >> 1);
            int gidx = aj_get_or_add_mod_attr(jc, tstate, frame,
                                              stk[sp - 1].src_kind, stk[sp - 1].src_idx, aname);
            if (gidx < 0) return 0;
            const AJGlobalSpec *gs = &jc->globals[gidx];
            if (gs->val_type == AJ_T_PYFUNC) return 0;
            memset(&stk[sp - 1], 0, sizeof(AJStackVal));
            stk[sp - 1].type = gs->val_type;
            stk[sp - 1].iv_loop_id = -1;
            if (gs->val_type == AJ_T_FLOAT) {
                if (next_d > 7) return 0;
                sreg[sp - 1] = next_d;
                if (a != NULL) a_ldr_d(a, next_d, X_CTX, offsetof(AngeloJitCtx, globals_f64) + (size_t)gidx * 8U);
            }
            else if (gs->val_type == AJ_T_INT || gs->val_type == AJ_T_BOOL) {
                if (next_x > 7) return 0;
                sreg[sp - 1] = next_x;
                if (a != NULL) a_ldr(a, next_x, X_CTX, offsetof(AngeloJitCtx, globals_i64) + (size_t)gidx * 8U);
            }
            else if (gs->val_type == AJ_T_INTRINSIC) {
                stk[sp - 1].intrinsic_id = gs->intrinsic_id;
                sreg[sp - 1] = -1;
            }
            else {
                return 0;
            }
            if (push_null) {
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = AJ_T_NONE;
                stk[sp].iv_loop_id = -1;
                sreg[sp] = -1;
                sp++;
            }
            break;
        }

        case CALL:
        case CALL_LEN:
        case CALL_BUILTIN_O:
        case CALL_BUILTIN_FAST:
        case CALL_BUILTIN_FAST_WITH_KEYWORDS: {
            int cnargs = (int)arg;
            if (sp < cnargs + 2) return 0;
            int mpos = sp - cnargs - 2;
            if (stk[mpos].type != AJ_T_INTRINSIC || stk[mpos + 1].type != AJ_T_NONE) return 0;
            if (stk[mpos].intrinsic_id == AJ_INT_RANGE) return 0;
            int rx = base_x, rd = base_d;
            for (int k = 0; k < mpos; k++) {
                if (stk[k].type == AJ_T_FLOAT && sreg[k] >= rd) rd = sreg[k] + 1;
                else if ((stk[k].type == AJ_T_INT || stk[k].type == AJ_T_BOOL) && sreg[k] >= rx) rx = sreg[k] + 1;
            }
            AJStackVal rv;
            int rreg = -1, cf = 0;
            if (!aj_handle_intrinsic_call(a, stk[mpos].intrinsic_id, cnargs,
                                          &stk[mpos + 2], &sreg[mpos + 2],
                                          rx, rd, deopt_lbl, &rv, &rreg, &cf))
            {
                return 0;
            }
            if (cf) {
                *callee_faulted_out = 1;
            }
            sp = mpos;
            stk[sp] = rv;
            sreg[sp] = rreg;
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
                *callee_faulted_out = 1;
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

        case UNARY_INVERT:
            if (sp < 1 || stk[sp - 1].type != AJ_T_INT) return 0;
            stk[sp - 1].is_const_i64 = 0;
            if (a != NULL) a_mvn(a, sreg[sp - 1], sreg[sp - 1]);
            break;

        case UNARY_NOT: {
            if (sp < 1) return 0;
            AJStackVal v = stk[sp - 1];
            stk[sp - 1].is_const_i64 = 0;
            if (v.type == AJ_T_FLOAT) {
                if (next_x > 7) return 0;
                if (a != NULL) { a_fcmp0(a, sreg[sp - 1]); a_cset(a, next_x, CC_EQ); }
                sreg[sp - 1] = next_x;
                stk[sp - 1].type = AJ_T_BOOL;
            }
            else if (v.type == AJ_T_INT || v.type == AJ_T_BOOL) {
                if (a != NULL) { a_cmp_imm(a, sreg[sp - 1], 0); a_cset(a, sreg[sp - 1], CC_EQ); }
                stk[sp - 1].type = AJ_T_BOOL;
            }
            else return 0;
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
                if (a != NULL) { a_cmp_imm(a, sreg[sp - 1], 0); a_cset(a, sreg[sp - 1], CC_NE); }
                stk[sp - 1].type = AJ_T_BOOL;
            }
            else if (v.type == AJ_T_FLOAT) {
                if (next_x > 7) return 0;
                if (a != NULL) { a_fcmp0(a, sreg[sp - 1]); a_cset(a, next_x, CC_NE); }
                sreg[sp - 1] = next_x;
                stk[sp - 1].type = AJ_T_BOOL;
            }
            else return 0;
            break;
        }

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
            int dst = (stype == AJ_T_FLOAT) ? next_d : next_x;
            if (dst > 7) return 0;
            if (a != NULL) a_load_slot(a, jc, sidx, dst);
            memset(&stk[sp - 1], 0, sizeof(AJStackVal));
            stk[sp - 1].type = stype;
            stk[sp - 1].iv_loop_id = -1;
            sreg[sp - 1] = dst;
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
            if (a != NULL) a_store_slot(a, jc, sidx, sreg[sp - 2]);
            sp -= 2;
            break;
        }

        case BINARY_SUBSCR_LIST_INT:
        case BINARY_SUBSCR_TUPLE_INT:
        case BINARY_SUBSCR: {
            if (sp < 2) return 0;
            AJStackVal idxv = stk[sp - 1];
            AJStackVal objv = stk[sp - 2];
            if (idxv.type != AJ_T_INT && idxv.type != AJ_T_BOOL) return 0;
            if (objv.type != AJ_T_LIST && objv.type != AJ_T_TUPLE && objv.type != AJ_T_BUFFER) return 0;
            int idx_reg = sreg[sp - 1];
            sp -= 2;
            AJContSpec *cs = &jc->conts[objv.cont_idx];
            uint8_t etype = cs->elem_type;
            if (etype == AJ_T_UNDEF && (objv.type == AJ_T_LIST || objv.type == AJ_T_TUPLE)) {
                PyObject *cobj = aj_resolve_source_obj(jc, tstate, frame, cs->src_kind, cs->src_idx);
                if (cobj != NULL) {
                    Py_ssize_t n = (objv.type == AJ_T_LIST) ? PyList_GET_SIZE(cobj) : PyTuple_GET_SIZE(cobj);
                    if (n > 0) {
                        PyObject *e0 = (objv.type == AJ_T_LIST) ? PyList_GET_ITEM(cobj, 0) : PyTuple_GET_ITEM(cobj, 0);
                        if (PyFloat_CheckExact(e0)) etype = AJ_T_FLOAT;
                        else if (PyLong_CheckExact(e0)) etype = AJ_T_INT;
                    }
                }
                cs->elem_type = etype;
            }
            if (etype == AJ_T_UNDEF) return 0;
            if (objv.type != AJ_T_BUFFER) {
                if (etype == AJ_T_FLOAT) jc->uses_pyfloat_type = 1;
                else jc->uses_pylong_type = 1;
            }
            *callee_faulted_out = 1;
            int dst = (etype == AJ_T_FLOAT) ? next_d : idx_reg;
            if (dst > 7) return 0;
            if (a != NULL) {
                a_emit_cont_subscr_ex(a, jc, objv.cont_idx, idx_reg, etype == AJ_T_FLOAT, dst, 0, deopt_lbl);
            }
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = etype;
            stk[sp].iv_loop_id = -1;
            sreg[sp] = dst;
            sp++;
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
                    *callee_faulted_out = 1;
                }
                int dst = (lhs.type == AJ_T_FLOAT) ? lr : ((rhs.type == AJ_T_FLOAT) ? rr : next_d);
                if (dst > 7) return 0;
                if (a != NULL) {
                    int dl = (lhs.type == AJ_T_FLOAT) ? lr : D_TMP0;
                    int dr = (rhs.type == AJ_T_FLOAT) ? rr : D_TMP1;
                    if (lhs.type == AJ_T_INT) a_emit_scvtf_exact(a, dl, lr, deopt_lbl);
                    else if (lhs.type == AJ_T_BOOL) a_scvtf(a, dl, lr);
                    if (rhs.type == AJ_T_INT) a_emit_scvtf_exact(a, dr, rr, deopt_lbl);
                    else if (rhs.type == AJ_T_BOOL) a_scvtf(a, dr, rr);
                    if (!a_emit_flt_binop(a, base_op, dst, dl, dr, deopt_lbl)) return 0;
                }
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = AJ_T_FLOAT;
                stk[sp].iv_loop_id = -1;
                sreg[sp] = dst;
                sp++;
            }
            else if ((lhs.type == AJ_T_INT || lhs.type == AJ_T_BOOL) &&
                     (rhs.type == AJ_T_INT || rhs.type == AJ_T_BOOL))
            {
                if (base_op == NB_POWER || base_op == NB_MATRIX_MULTIPLY) return 0;
                if (base_op != NB_AND && base_op != NB_OR && base_op != NB_XOR) {
                    *callee_faulted_out = 1;
                }
                if (a != NULL) {
                    if (!a_emit_int_binop(a, base_op, lr, lr, rr, deopt_lbl)) return 0;
                }
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = (lhs.type == AJ_T_BOOL && rhs.type == AJ_T_BOOL &&
                                (base_op == NB_AND || base_op == NB_OR || base_op == NB_XOR))
                               ? AJ_T_BOOL : AJ_T_INT;
                stk[sp].iv_loop_id = -1;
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
                    *callee_faulted_out = 1;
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
            stk[sp].iv_loop_id = -1;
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
            if (target_pc <= pc || target_pc >= clen) return 0;
            if (!aj_merge_edge(seen_sp, merge_stk, merge_sreg, merge_def,
                               target_pc, sp, stk, sreg, def_locals))
            {
                return 0;
            }
            if (a != NULL) {
                if (ncpatch >= 64) return 0;
                int jt = (op == POP_JUMP_IF_TRUE);
                if (cond.type == AJ_T_FLOAT) {
                    a_fcmp0(a, cr);
                    if (a->err || a->len < 0 || a->len >= AJ_MAX_INSNS) { a->err = 1; return 0; }
                    cpatch[ncpatch++] = (AJInlinePatch){ a->len, target_pc, PATCH_BCOND, jt ? CC_NE : CC_EQ };
                    a_emit(a, 0xD503201FU);
                }
                else {
                    if (a->err || a->len < 0 || a->len >= AJ_MAX_INSNS) { a->err = 1; return 0; }
                    cpatch[ncpatch++] = (AJInlinePatch){ a->len, target_pc, jt ? PATCH_CBNZ : PATCH_CBZ, cr };
                    a_emit(a, 0xD503201FU);
                }
            }
            break;
        }

        case JUMP_FORWARD: {
            int target_pc = pc + sz + (int)arg;
            if (target_pc <= pc || target_pc >= clen) return 0;
            if (!aj_merge_edge(seen_sp, merge_stk, merge_sreg, merge_def,
                               target_pc, sp, stk, sreg, def_locals))
            {
                return 0;
            }
            if (a != NULL) {
                if (ncpatch >= 64 || a->err || a->len < 0 || a->len >= AJ_MAX_INSNS) { a->err = 1; return 0; }
                cpatch[ncpatch++] = (AJInlinePatch){ a->len, target_pc, PATCH_B, 0 };
                a_emit(a, 0xD503201FU);
            }
            reachable = 0;
            break;
        }

        case RETURN_VALUE: {
            if (sp != 1) return 0;
            uint8_t rt = stk[0].type;
            if (rt != AJ_T_INT && rt != AJ_T_FLOAT && rt != AJ_T_BOOL) return 0;
            if (ret_type == AJ_T_UNDEF) ret_type = rt;
            else if (ret_type != rt) return 0;
            has_return = 1;
            if (a != NULL) {
                if (rt == AJ_T_FLOAT) a_fmov(a, D_TMP3, sreg[0]);
                else a_mov(a, X_TMP6, sreg[0]);
                if (ncpatch >= 64 || a->err || a->len < 0 || a->len >= AJ_MAX_INSNS) { a->err = 1; return 0; }
                cpatch[ncpatch++] = (AJInlinePatch){ a->len, -1, PATCH_B, 0 };
                a_emit(a, 0xD503201FU);
            }
            sp = 0;
            reachable = 0;
            break;
        }

        case RETURN_CONST: {
            PyObject *c = PyTuple_GET_ITEM(cco->co_consts, arg);
            int64_t iv;
            double dv;
            uint8_t rt = AJ_T_UNDEF;
            if (aj_unbox_f64(c, &dv)) rt = AJ_T_FLOAT;
            else if (aj_unbox_i64(c, &iv)) rt = AJ_T_INT;
            else if (PyBool_Check(c)) { rt = AJ_T_BOOL; iv = (c == Py_True) ? 1 : 0; }
            else return 0;
            if (ret_type == AJ_T_UNDEF) ret_type = rt;
            else if (ret_type != rt) return 0;
            has_return = 1;
            if (a != NULL) {
                if (rt == AJ_T_FLOAT) a_mov_f64(a, D_TMP3, dv);
                else a_mov_imm64(a, X_TMP6, iv);
                if (ncpatch >= 64 || a->err || a->len < 0 || a->len >= AJ_MAX_INSNS) { a->err = 1; return 0; }
                cpatch[ncpatch++] = (AJInlinePatch){ a->len, -1, PATCH_B, 0 };
                a_emit(a, 0xD503201FU);
            }
            reachable = 0;
            break;
        }

        default:
            return 0;
        }
        pc += sz;
    }

    if (!has_return || ret_type == AJ_T_UNDEF) return 0;

    if (a != NULL) {
        if (a->err) return 0;
        int exit_pos = a->len;
        for (int i = 0; i < ncpatch; i++) {
            int pos = cpatch[i].pos;
            if (pos < 0 || pos >= a->len || pos >= AJ_MAX_INSNS) { a->err = 1; return 0; }
            int target = (cpatch[i].tgt_pc < 0) ? exit_pos : clbl[cpatch[i].tgt_pc];
            if (target < 0) return 0;
            int rel = target - pos;
            switch (cpatch[i].kind) {
            case PATCH_B:
                a->insns[pos] = 0x14000000U | ((uint32_t)rel & 0x03FFFFFFU);
                break;
            case PATCH_BCOND:
                if (rel < -(1 << 18) || rel >= (1 << 18)) { a->err = 1; return 0; }
                a->insns[pos] = 0x54000000U | (((uint32_t)rel & 0x7FFFFU) << 5) | ((uint32_t)cpatch[i].cc_or_reg & 0xFU);
                break;
            case PATCH_CBZ:
                if (rel < -(1 << 18) || rel >= (1 << 18)) { a->err = 1; return 0; }
                a->insns[pos] = 0xB4000000U | (((uint32_t)rel & 0x7FFFFU) << 5) | (uint32_t)cpatch[i].cc_or_reg;
                break;
            case PATCH_CBNZ:
                if (rel < -(1 << 18) || rel >= (1 << 18)) { a->err = 1; return 0; }
                a->insns[pos] = 0xB5000000U | (((uint32_t)rel & 0x7FFFFU) << 5) | (uint32_t)cpatch[i].cc_or_reg;
                break;
            default:
                return 0;
            }
        }
        *ret_reg_out = (ret_type == AJ_T_FLOAT) ? D_TMP3 : X_TMP6;
    }
    memset(ret_val_out, 0, sizeof(*ret_val_out));
    ret_val_out->type = ret_type;
    ret_val_out->iv_loop_id = -1;
    return 1;
}

/* Assign pinned ARM64 registers to hottest locals, promoted slots, hoisted type ptrs, and container bases. */
static void
aj_allocate_pins(AngeloJitCode *jc)
{
    int next_ip = 0;
    int next_fp = 0;
    jc->hoist_pyfloat_reg = -1;
    jc->hoist_pylong_reg = -1;
    for (int i = 0; i < jc->nconts; i++) jc->conts[i].base_reg = -1;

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

    /* Priority 3 (loops only): use remaining free callee-saved GPRs to hoist
     * PyFloat_Type / PyLong_Type and hot container base pointers! */
    if (jc->is_loop) {
        if (jc->uses_pyfloat_type && next_ip < AJ_MAX_INT_PINS) {
            jc->hoist_pyfloat_reg = (int8_t)(X_PIN0 + next_ip++);
        }
        if (jc->uses_pylong_type && next_ip < AJ_MAX_INT_PINS) {
            jc->hoist_pylong_reg = (int8_t)(X_PIN0 + next_ip++);
        }
        for (int i = 0; i < jc->nconts && next_ip < AJ_MAX_INT_PINS; i++) {
            jc->conts[i].base_reg = (int8_t)(X_PIN0 + next_ip++);
        }
    }
}

/* Emit prologue saving callee-saved regs (160 bytes stack frame, 16-byte aligned). */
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
    /* Load hoisted type pointers & container base pointers */
    if (jc->hoist_pyfloat_reg >= 0) {
        a_ldr(a, jc->hoist_pyfloat_reg, X_CTX, offsetof(AngeloJitCtx, pyfloat_type));
    }
    if (jc->hoist_pylong_reg >= 0) {
        a_ldr(a, jc->hoist_pylong_reg, X_CTX, offsetof(AngeloJitCtx, pylong_type));
    }
    for (int i = 0; i < jc->nconts; i++) {
        if (jc->conts[i].base_reg >= 0) {
            a_ldr(a, jc->conts[i].base_reg, X_CTX, offsetof(AngeloJitCtx, cont_items) + (size_t)i * 8U);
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
a_emit_save_snapshot_depth(Arm64Asm *a, const AngeloJitCode *jc, int depth,
                           const uint8_t *local_snap, const uint8_t *slot_snap)
{
    size_t l_i64_base = offsetof(AngeloJitCtx, snap_i64)  + (size_t)depth * AJ_MAX_LOCALS * 8U;
    size_t l_f64_base = offsetof(AngeloJitCtx, snap_f64)  + (size_t)depth * AJ_MAX_LOCALS * 8U;
    size_t s_i64_base = offsetof(AngeloJitCtx, snap_si64) + (size_t)depth * AJ_MAX_SLOTS * 8U;
    size_t s_f64_base = offsetof(AngeloJitCtx, snap_sf64) + (size_t)depth * AJ_MAX_SLOTS * 8U;

    for (int i = 0; i < jc->nlocals; i++) {
        if (!local_snap[i]) continue;
        if (jc->local_types[i] == AJ_T_FLOAT) {
            if (jc->local_reg[i] >= 0) {
                a_str_d(a, jc->local_reg[i], X_CTX, l_f64_base + (size_t)i * 8U);
            }
            else {
                a_ldr_d(a, D_TMP0, X_CTX, offsetof(AngeloJitCtx, locals_f64) + (size_t)i * 8U);
                a_str_d(a, D_TMP0, X_CTX, l_f64_base + (size_t)i * 8U);
            }
        }
        else {
            if (jc->local_reg[i] >= 0) {
                a_str(a, jc->local_reg[i], X_CTX, l_i64_base + (size_t)i * 8U);
            }
            else {
                a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, locals_i64) + (size_t)i * 8U);
                a_str(a, X_TMP0, X_CTX, l_i64_base + (size_t)i * 8U);
            }
        }
    }
    for (int i = 0; i < jc->nslots; i++) {
        if (!slot_snap[i]) continue;
        if (jc->slots[i].val_type == AJ_T_FLOAT) {
            if (jc->slots[i].reg >= 0) {
                a_str_d(a, jc->slots[i].reg, X_CTX, s_f64_base + (size_t)i * 8U);
            }
            else {
                a_ldr_d(a, D_TMP0, X_CTX, offsetof(AngeloJitCtx, slots_f64) + (size_t)i * 8U);
                a_str_d(a, D_TMP0, X_CTX, s_f64_base + (size_t)i * 8U);
            }
        }
        else {
            if (jc->slots[i].reg >= 0) {
                a_str(a, jc->slots[i].reg, X_CTX, s_i64_base + (size_t)i * 8U);
            }
            else {
                a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, slots_i64) + (size_t)i * 8U);
                a_str(a, X_TMP0, X_CTX, s_i64_base + (size_t)i * 8U);
            }
        }
    }
}

static void
a_emit_save_snapshot(Arm64Asm *a, const AngeloJitCode *jc)
{
    if (!jc->has_mid_fault) return;
    uint8_t ssnap[AJ_MAX_SLOTS];
    for (int i = 0; i < jc->nslots; i++) ssnap[i] = jc->slots[i].snap_needed;
    a_emit_save_snapshot_depth(a, jc, 0, jc->local_snap, ssnap);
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
 *    Supports: closures (LOAD_DEREF), globals/builtins/module attrs,
 *    hardware intrinsics, leaf helper/method inlining, PEP 3118 raw buffers,
 *    loop-invariant BCE, 4x unroll/prefetch, and nested loops (depth <= 4).
 * ========================================================================= */

/* Pre-scan [start_pc, end_pc) to discover all properly nested inner loops (depth 1..3)
 * and verify induction variables of outer & inner FOR_ITER_RANGE loops are never reassigned. */
static int
aj_prescan_inner_loops(AngeloJitCode *jc, PyCodeObject *code, int start_pc, int end_pc)
{
    _Py_CODEUNIT *bc = _PyCode_CODE(code);
    int code_len = (int)Py_SIZE(code);
    jc->n_inner_loops = 0;
    jc->outer_iv_local = 0xFF;

    /* 1. Discover every backward jump targeting tgt > start_pc */
    for (int pc = start_pc; pc < end_pc; ) {
        uint8_t op = bc[pc].op.code;
        int sz = aj_instr_size(op);
        if (op == EXTENDED_ARG) return 0;
        if (op == JUMP_BACKWARD || op == JUMP_BACKWARD_NO_INTERRUPT) {
            int tgt = pc + sz - (int)bc[pc].op.arg;
            if (tgt < start_pc || tgt >= pc) return 0;
            if (tgt > start_pc) {
                int found = -1;
                for (int i = 0; i < jc->n_inner_loops; i++) {
                    if (jc->inner_loops[i].hdr_pc == tgt) {
                        found = i;
                        break;
                    }
                }
                if (found < 0) {
                    if (jc->n_inner_loops >= AJ_MAX_INNER_LOOPS) return 0;
                    found = jc->n_inner_loops++;
                    memset(&jc->inner_loops[found], 0, sizeof(AJInnerLoop));
                    jc->inner_loops[found].hdr_pc = tgt;
                    jc->inner_loops[found].back_end_pc = pc + sz;
                    jc->inner_loops[found].exhausted_pc = -1;
                    jc->inner_loops[found].iv_local = 0xFF;
                }
                else if (pc + sz > jc->inner_loops[found].back_end_pc) {
                    jc->inner_loops[found].back_end_pc = pc + sz;
                }
            }
        }
        pc += sz;
    }

    /* 2. Sort inner loops by hdr_pc ascending */
    for (int i = 0; i < jc->n_inner_loops; i++) {
        for (int j = i + 1; j < jc->n_inner_loops; j++) {
            if (jc->inner_loops[j].hdr_pc < jc->inner_loops[i].hdr_pc) {
                AJInnerLoop tmp = jc->inner_loops[i];
                jc->inner_loops[i] = jc->inner_loops[j];
                jc->inner_loops[j] = tmp;
            }
        }
    }

    /* 3. Classify each inner loop (FOR_ITER_RANGE vs while) and extend span for FOR_ITER */
    for (int i = 0; i < jc->n_inner_loops; i++) {
        AJInnerLoop *il = &jc->inner_loops[i];
        uint8_t hop = bc[il->hdr_pc].op.code;
        if (hop == FOR_ITER || hop == FOR_ITER_RANGE) {
            if (il->hdr_pc > 0 && bc[il->hdr_pc - 1].op.code == EXTENDED_ARG) return 0;
            int for_end = il->hdr_pc + 2 + (int)bc[il->hdr_pc].op.arg;
            if (for_end + 2 > end_pc || for_end + 2 > code_len ||
                bc[for_end].op.code != END_FOR ||
                bc[for_end + 1].op.code != POP_TOP)
            {
                return 0;
            }
            if (for_end < il->back_end_pc) return 0;
            il->is_for_range = 1;
            il->back_end_pc = for_end; /* covers break stubs before END_FOR */
            il->exhausted_pc = for_end + 2;
        }
        else if (hop == FOR_ITER_LIST || hop == FOR_ITER_TUPLE || hop == FOR_ITER_GEN) {
            return 0; /* only virtualized range() and while inner loops */
        }
        else {
            il->is_for_range = 0;
        }
    }

    /* 4. Verify strict proper nesting and compute depth (1..AJ_MAX_NEST_DEPTH-1)
     *    and bottom-to-top enclosing virtual FOR_ITER stack at each hdr_pc. */
    for (int i = 0; i < jc->n_inner_loops; i++) {
        AJInnerLoop *a_l = &jc->inner_loops[i];
        int depth = 1;
        int n_fors = 0;
        for (int j = 0; j < jc->n_inner_loops; j++) {
            if (i == j) continue;
            AJInnerLoop *b_l = &jc->inner_loops[j];
            if (b_l->hdr_pc < a_l->hdr_pc && a_l->hdr_pc < b_l->back_end_pc) {
                /* b_l encloses a_l -> must strictly enclose all of a_l */
                int a_end = a_l->is_for_range ? a_l->exhausted_pc : a_l->back_end_pc;
                if (a_end > b_l->back_end_pc) return 0; /* overlapping/irreducible! */
                depth++;
            }
        }
        if (depth >= AJ_MAX_NEST_DEPTH) return 0;
        a_l->depth = (uint8_t)depth;
        (void)n_fors;
    }
    for (int i = 0; i < jc->n_inner_loops; i++) {
        AJInnerLoop *a_l = &jc->inner_loops[i];
        int n_fors = 0;
        /* Enclosing loops are already sorted outer-to-inner because hdr_pc is sorted! */
        for (int j = 0; j < i; j++) {
            AJInnerLoop *b_l = &jc->inner_loops[j];
            if (b_l->hdr_pc < a_l->hdr_pc && a_l->hdr_pc < b_l->back_end_pc && b_l->is_for_range) {
                if (n_fors >= AJ_MAX_NEST_DEPTH) return 0;
                a_l->enclosing_for_depths[n_fors++] = b_l->depth;
            }
        }
        if (a_l->is_for_range) {
            if (n_fors >= AJ_MAX_NEST_DEPTH) return 0;
            a_l->enclosing_for_depths[n_fors++] = a_l->depth;
        }
        a_l->n_enclosing_fors = (uint8_t)n_fors;
    }

    /* 4b. Verify single-entry reducibility: reject ANY jump from outside an inner loop
     *     into that inner loop's interior (or directly to an inner FOR_ITER header)! */
    if (jc->n_inner_loops > 0) {
        for (int pc = start_pc; pc < end_pc; ) {
            uint8_t op = bc[pc].op.code;
            int sz = aj_instr_size(op);
            int tgt = -1;
            if (op == POP_JUMP_IF_FALSE || op == POP_JUMP_IF_TRUE || op == JUMP_FORWARD) {
                tgt = pc + sz + (int)bc[pc].op.arg;
            }
            else if (op == JUMP_BACKWARD || op == JUMP_BACKWARD_NO_INTERRUPT) {
                tgt = pc + sz - (int)bc[pc].op.arg;
            }
            else if (op == FOR_ITER || op == FOR_ITER_RANGE) {
                tgt = pc + 2 + (int)bc[pc].op.arg + 2;
            }
            if (tgt >= 0) {
                for (int i = 0; i < jc->n_inner_loops; i++) {
                    const AJInnerLoop *il = &jc->inner_loops[i];
                    int in_src = (pc >= il->hdr_pc && pc < il->back_end_pc);
                    if (!in_src) {
                        int bad_tgt = il->is_for_range
                            ? (tgt >= il->hdr_pc && tgt < il->back_end_pc)
                            : (tgt > il->hdr_pc && tgt < il->back_end_pc);
                        if (bad_tgt) return 0;
                    }
                }
            }
            pc += sz;
        }
    }

    /* 5. Count writes to each local across the entire region to identify immutable IVs for BCE */
    int write_cnt[AJ_MAX_LOCALS];
    memset(write_cnt, 0, sizeof(write_cnt));
    for (int pc = start_pc; pc < end_pc; ) {
        uint8_t op = bc[pc].op.code;
        uint8_t arg = bc[pc].op.arg;
        int sz = aj_instr_size(op);
        if (op == STORE_FAST) {
            if (arg < AJ_MAX_LOCALS) write_cnt[arg]++;
        }
        else if (op == STORE_FAST_LOAD_FAST) {
            uint8_t st = arg >> 4;
            if (st < AJ_MAX_LOCALS) write_cnt[st]++;
        }
        else if (op == STORE_FAST_STORE_FAST) {
            uint8_t s1 = arg >> 4, s2 = arg & 15;
            if (s1 < AJ_MAX_LOCALS) write_cnt[s1]++;
            if (s2 < AJ_MAX_LOCALS) write_cnt[s2]++;
        }
        pc += sz;
    }
    if (jc->loop_kind == AJ_LOOP_RANGE) {
        int p1 = start_pc + aj_instr_size(bc[start_pc].op.code);
        if (p1 < end_pc) {
            uint8_t op1 = bc[p1].op.code;
            uint8_t iv = 0xFF;
            if (op1 == STORE_FAST) iv = bc[p1].op.arg;
            else if (op1 == STORE_FAST_LOAD_FAST) iv = bc[p1].op.arg >> 4;
            if (iv < jc->nlocals && write_cnt[iv] == 1) {
                jc->outer_iv_local = iv;
            }
        }
    }
    for (int i = 0; i < jc->n_inner_loops; i++) {
        AJInnerLoop *il = &jc->inner_loops[i];
        if (!il->is_for_range) continue;
        int p1 = il->hdr_pc + aj_instr_size(bc[il->hdr_pc].op.code);
        if (p1 < il->back_end_pc) {
            uint8_t op1 = bc[p1].op.code;
            uint8_t iv = 0xFF;
            if (op1 == STORE_FAST) iv = bc[p1].op.arg;
            else if (op1 == STORE_FAST_LOAD_FAST) iv = bc[p1].op.arg >> 4;
            if (iv < jc->nlocals && write_cnt[iv] == 1) {
                il->iv_local = iv;
            }
        }
    }
    return 1;
}

/* Return innermost AJInnerLoop index containing pc, or -1 if directly in outer loop (depth 0). */
static int
aj_find_enclosing_lid(const AngeloJitCode *jc, int pc)
{
    int best = -1;
    for (int i = 0; i < jc->n_inner_loops; i++) {
        if (pc >= jc->inner_loops[i].hdr_pc && pc < jc->inner_loops[i].back_end_pc) {
            if (best < 0 || jc->inner_loops[i].depth > jc->inner_loops[best].depth) {
                best = i;
            }
        }
    }
    return best;
}

/* Detect ultra-hot single-basic-block outer loops eligible for 4x unroll + software prefetch.
 * Preserves 100% exact left-to-right IEEE-754 FADD order (NO reassociation, NO auto-FMA!). */
static void
aj_detect_outer_unroll(AngeloJitCode *jc, PyCodeObject *code, int start_pc, int end_pc)
{
    jc->unroll_kind = 0;
    if (jc->n_inner_loops != 0 || jc->nslots != 0 || jc->nguards != 0) return;

    _Py_CODEUNIT *bc = _PyCode_CODE(code);
    int body_pc = start_pc + aj_instr_size(bc[start_pc].op.code);
    /* Verify single basic block ending with JUMP_BACKWARD to start_pc */
    for (int pc = body_pc; pc < end_pc; ) {
        uint8_t op = bc[pc].op.code;
        int sz = aj_instr_size(op);
        if (op == POP_JUMP_IF_FALSE || op == POP_JUMP_IF_TRUE || op == JUMP_FORWARD) return;
        if (op == JUMP_BACKWARD || op == JUMP_BACKWARD_NO_INTERRUPT) {
            if (pc + sz != end_pc) return;
        }
        pc += sz;
    }

    /* Pattern 1: FOR_ITER_LIST / FOR_ITER_TUPLE sum:
     *   STORE_FAST x; (LOAD_FAST s + LOAD_FAST x | LOAD_FAST_LOAD_FAST (s, x));
     *   BINARY_OP*(+ / +=); STORE_FAST s; JUMP_BACKWARD */
    if (jc->loop_kind == AJ_LOOP_LIST || jc->loop_kind == AJ_LOOP_TUPLE) {
        int pc = body_pc;
        if (pc >= end_pc || bc[pc].op.code != STORE_FAST) return;
        uint8_t x_loc = bc[pc].op.arg;
        pc += aj_instr_size(bc[pc].op.code);
        uint8_t s_loc = 0xFF, r_loc = 0xFF;
        if (pc < end_pc && bc[pc].op.code == LOAD_FAST_LOAD_FAST) {
            s_loc = bc[pc].op.arg >> 4;
            r_loc = bc[pc].op.arg & 15;
            pc += aj_instr_size(bc[pc].op.code);
        }
        else if (pc < end_pc && (bc[pc].op.code == LOAD_FAST || bc[pc].op.code == LOAD_FAST_CHECK)) {
            s_loc = bc[pc].op.arg;
            pc += aj_instr_size(bc[pc].op.code);
            if (pc >= end_pc || (bc[pc].op.code != LOAD_FAST && bc[pc].op.code != LOAD_FAST_CHECK)) return;
            r_loc = bc[pc].op.arg;
            pc += aj_instr_size(bc[pc].op.code);
        }
        else return;
        if (r_loc != x_loc || s_loc == x_loc || s_loc >= jc->nlocals) return;
        if (jc->local_types[s_loc] != jc->iter_elem_type) return;
        if (pc >= end_pc) return;
        uint8_t bop = bc[pc].op.code;
        uint8_t barg = bc[pc].op.arg;
        int base_op = (barg >= 13) ? (barg - 13) : barg;
        if ((bop != BINARY_OP && bop != BINARY_OP_ADD_FLOAT && bop != BINARY_OP_ADD_INT) || base_op != NB_ADD)
            return;
        pc += aj_instr_size(bop);
        if (pc >= end_pc || bc[pc].op.code != STORE_FAST || bc[pc].op.arg != s_loc) return;
        pc += aj_instr_size(bc[pc].op.code);
        if (pc >= end_pc || (bc[pc].op.code != JUMP_BACKWARD && bc[pc].op.code != JUMP_BACKWARD_NO_INTERRUPT))
            return;
        jc->unroll_kind = 1;
        jc->unroll_acc_local = s_loc;
        jc->unroll_c0 = x_loc;
        return;
    }

    /* Pattern 2 & 3: BCE'd FOR_ITER_RANGE dot product or constant buffer fill */
    if (jc->loop_kind == AJ_LOOP_RANGE && jc->outer_iv_local != 0xFF && jc->outer_bce_cont_mask != 0) {
        int pc = body_pc;
        if (pc >= end_pc || bc[pc].op.code != STORE_FAST || bc[pc].op.arg != jc->outer_iv_local)
            return;
        pc += aj_instr_size(bc[pc].op.code);
        uint8_t iv = jc->outer_iv_local;

        /* Pattern 3: STORE_FAST iv; LOAD_CONST c; (LOAD_FAST|LOAD_DEREF|LOAD_GLOBAL buf + LOAD_FAST iv); STORE_SUBSCR; JUMP_BACKWARD */
        if (pc < end_pc && bc[pc].op.code == LOAD_CONST && jc->nconts == 1 &&
            jc->conts[0].kind == AJ_T_BUFFER && (jc->outer_bce_cont_mask & 1U) != 0 &&
            (jc->conts[0].buf_fmt == AJ_BUF_U8 || jc->conts[0].buf_fmt == AJ_BUF_I8 ||
             jc->conts[0].buf_fmt == AJ_BUF_I32 || jc->conts[0].buf_fmt == AJ_BUF_I64))
        {
            PyObject *cobj = PyTuple_GET_ITEM(code->co_consts, bc[pc].op.arg);
            int64_t cv = 0;
            int ok_c = aj_unbox_i64(cobj, &cv);
            if (!ok_c && PyBool_Check(cobj)) { ok_c = 1; cv = (cobj == Py_True) ? 1 : 0; }
            if (ok_c && !aj_buf_store_val_can_fault(jc->conts[0].buf_fmt, AJ_T_INT, 1, cv)) {
                int p2 = pc + aj_instr_size(bc[pc].op.code);
                int matched_sub = 0;
                if (p2 < end_pc && bc[p2].op.code == LOAD_FAST_LOAD_FAST && (bc[p2].op.arg & 15) == iv) {
                    p2 += aj_instr_size(bc[p2].op.code);
                    matched_sub = 1;
                }
                else if (p2 < end_pc && (bc[p2].op.code == LOAD_FAST || bc[p2].op.code == LOAD_FAST_CHECK ||
                                         bc[p2].op.code == LOAD_DEREF || bc[p2].op.code == LOAD_GLOBAL ||
                                         bc[p2].op.code == LOAD_GLOBAL_MODULE))
                {
                    p2 += aj_instr_size(bc[p2].op.code);
                    if (p2 < end_pc && (bc[p2].op.code == LOAD_FAST || bc[p2].op.code == LOAD_FAST_CHECK) &&
                        bc[p2].op.arg == iv)
                    {
                        p2 += aj_instr_size(bc[p2].op.code);
                        matched_sub = 1;
                    }
                }
                if (matched_sub && p2 < end_pc &&
                    (bc[p2].op.code == STORE_SUBSCR || bc[p2].op.code == STORE_SUBSCR_LIST_INT))
                {
                    p2 += aj_instr_size(bc[p2].op.code);
                    if (p2 < end_pc && (bc[p2].op.code == JUMP_BACKWARD || bc[p2].op.code == JUMP_BACKWARD_NO_INTERRUPT)) {
                        jc->unroll_kind = 3;
                        jc->unroll_c0 = 0;
                        jc->unroll_fill_const = cv;
                        return;
                    }
                }
            }
        }

        /* Pattern 2: s += a[i] * b[i] (float dot product, BCE'd on both a and b!)
         * Handles BOTH (LOAD_FAST s; LOAD_* a; LOAD_FAST i) AND CPython 3.13's fused
         * (LOAD_FAST_LOAD_FAST (s, a); LOAD_FAST i)! */
        if (pc < end_pc && (bc[pc].op.code == LOAD_FAST || bc[pc].op.code == LOAD_FAST_CHECK ||
                            bc[pc].op.code == LOAD_FAST_LOAD_FAST))
        {
            uint8_t s_loc = 0xFF;
            int fused_c0_local = -1;
            if (bc[pc].op.code == LOAD_FAST_LOAD_FAST) {
                s_loc = bc[pc].op.arg >> 4;
                fused_c0_local = (int)(bc[pc].op.arg & 15);
            }
            else {
                s_loc = bc[pc].op.arg;
            }
            if (s_loc == iv || s_loc >= jc->nlocals || jc->local_types[s_loc] != AJ_T_FLOAT) return;
            pc += aj_instr_size(bc[pc].op.code);
            /* Match two container[iv] loads */
            int cidx[2] = { -1, -1 };
            for (int k = 0; k < 2; k++) {
                uint8_t src_kind = 0, src_idx = 0;
                if (k == 0 && fused_c0_local >= 0) {
                    src_kind = AJ_SRC_LOCAL;
                    src_idx = (uint8_t)fused_c0_local;
                    if (pc >= end_pc || (bc[pc].op.code != LOAD_FAST && bc[pc].op.code != LOAD_FAST_CHECK) ||
                        bc[pc].op.arg != iv) return;
                    pc += aj_instr_size(bc[pc].op.code);
                }
                else if (pc < end_pc && bc[pc].op.code == LOAD_FAST_LOAD_FAST) {
                    if ((bc[pc].op.arg & 15) != iv) return;
                    src_kind = AJ_SRC_LOCAL;
                    src_idx = bc[pc].op.arg >> 4;
                    pc += aj_instr_size(bc[pc].op.code);
                }
                else if (pc < end_pc && (bc[pc].op.code == LOAD_FAST || bc[pc].op.code == LOAD_FAST_CHECK)) {
                    src_kind = AJ_SRC_LOCAL;
                    src_idx = bc[pc].op.arg;
                    pc += aj_instr_size(bc[pc].op.code);
                    if (pc >= end_pc || (bc[pc].op.code != LOAD_FAST && bc[pc].op.code != LOAD_FAST_CHECK) ||
                        bc[pc].op.arg != iv) return;
                    pc += aj_instr_size(bc[pc].op.code);
                }
                else if (pc < end_pc && bc[pc].op.code == LOAD_DEREF) {
                    uint8_t cell_i = bc[pc].op.arg;
                    int di = -1;
                    for (int d = 0; d < jc->nderefs; d++) {
                        if (jc->derefs[d].cell_idx == cell_i) { di = d; break; }
                    }
                    if (di < 0) return;
                    src_kind = AJ_SRC_DEREF;
                    src_idx = (uint8_t)di;
                    pc += aj_instr_size(bc[pc].op.code);
                    if (pc >= end_pc || (bc[pc].op.code != LOAD_FAST && bc[pc].op.code != LOAD_FAST_CHECK) ||
                        bc[pc].op.arg != iv) return;
                    pc += aj_instr_size(bc[pc].op.code);
                }
                else if (pc < end_pc && (bc[pc].op.code == LOAD_GLOBAL || bc[pc].op.code == LOAD_GLOBAL_MODULE) &&
                         (bc[pc].op.arg & 1) == 0)
                {
                    PyObject *gn = PyTuple_GET_ITEM(code->co_names, bc[pc].op.arg >> 1);
                    int gi = -1;
                    for (int g = 0; g < jc->nglobals; g++) {
                        if (jc->globals[g].kind == AJ_G_MODULE && jc->globals[g].name == gn) { gi = g; break; }
                    }
                    if (gi < 0) return;
                    src_kind = AJ_SRC_GLOBAL;
                    src_idx = (uint8_t)gi;
                    pc += aj_instr_size(bc[pc].op.code);
                    if (pc >= end_pc || (bc[pc].op.code != LOAD_FAST && bc[pc].op.code != LOAD_FAST_CHECK) ||
                        bc[pc].op.arg != iv) return;
                    pc += aj_instr_size(bc[pc].op.code);
                }
                else return;

                if (pc >= end_pc || (bc[pc].op.code != BINARY_SUBSCR &&
                                     bc[pc].op.code != BINARY_SUBSCR_LIST_INT &&
                                     bc[pc].op.code != BINARY_SUBSCR_TUPLE_INT)) return;
                pc += aj_instr_size(bc[pc].op.code);

                for (int c = 0; c < jc->nconts; c++) {
                    if (jc->conts[c].src_kind == src_kind && jc->conts[c].src_idx == src_idx) {
                        cidx[k] = c;
                        break;
                    }
                }
                if (cidx[k] < 0 || (jc->outer_bce_cont_mask & (1U << cidx[k])) == 0) return;
                if (jc->conts[cidx[k]].elem_type != AJ_T_FLOAT) return;
            }
            /* Expect BINARY_OP*(MUL), BINARY_OP*(ADD), STORE_FAST s_loc, JUMP_BACKWARD */
            if (pc >= end_pc) return;
            uint8_t mop = bc[pc].op.code, marg = bc[pc].op.arg;
            int bm = (marg >= 13) ? (marg - 13) : marg;
            if ((mop != BINARY_OP && mop != BINARY_OP_MULTIPLY_FLOAT) || bm != NB_MULTIPLY) return;
            pc += aj_instr_size(mop);
            if (pc >= end_pc) return;
            uint8_t aop = bc[pc].op.code, aarg = bc[pc].op.arg;
            int ba = (aarg >= 13) ? (aarg - 13) : aarg;
            if ((aop != BINARY_OP && aop != BINARY_OP_ADD_FLOAT) || ba != NB_ADD) return;
            pc += aj_instr_size(aop);
            if (pc >= end_pc || bc[pc].op.code != STORE_FAST || bc[pc].op.arg != s_loc) return;
            pc += aj_instr_size(bc[pc].op.code);
            if (pc >= end_pc || (bc[pc].op.code != JUMP_BACKWARD && bc[pc].op.code != JUMP_BACKWARD_NO_INTERRUPT))
                return;
            jc->unroll_kind = 2;
            jc->unroll_acc_local = s_loc;
            jc->unroll_c0 = (uint8_t)cidx[0];
            jc->unroll_c1 = (uint8_t)cidx[1];
        }
    }
}

/* Emit the 4x-unrolled + prefetched fast loop pre-header right before LBL_LOOP_HEADER.
 * Falls straight through to LBL_LOOP_HEADER for < 4 remaining elements or any guard/overflow miss. */
static void
a_emit_outer_unroll4(Arm64Asm *a, const AngeloJitCode *jc)
{
    if (jc->unroll_kind == 0) return;

    if (jc->unroll_kind == 1) {
        /* 4x unrolled FOR_ITER_LIST / FOR_ITER_TUPLE sum (exact left-to-right order!) */
        uint8_t s_loc = jc->unroll_acc_local;
        uint8_t x_loc = jc->unroll_c0;
        int is_flt = (jc->iter_elem_type == AJ_T_FLOAT);
        int s_pin = jc->local_reg[s_loc];
        if (s_pin < 0) return;
        int hreg = is_flt ? jc->hoist_pyfloat_reg : jc->hoist_pylong_reg;

        int u4_hdr = a->len;
        a_cmp_imm(a, X_RLEN, 4);
        a_bcond(a, CC_LT, LBL_LOOP_HEADER);
        /* Periodic eval_breaker every ~AJ_BREAKER_PERIOD iterations */
        a_subs_imm(a, X_TICK, X_TICK, 4);
        int sk_ubrk = a_skip_begin(a);
        a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
        a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
        a_ldr(a, X_TMP0, X_TMP0, 0);
        a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
        a_cmp(a, X_TMP0, X_TMP1);
        a_bcond(a, CC_NE, LBL_DEOPT_HEADER);
        a_skip_end_bcond(a, sk_ubrk, CC_GT);

        /* Prefetch PyObject* 8 ahead (strictly in-bounds when X_RLEN >= 12) */
        a_cmp_imm(a, X_RLEN, 12);
        int sk_pf = a_skip_begin(a);
        a_add_imm(a, X_TMP5, X_RSTA, 8);
        a_ldr_idx8(a, X_TMP0, X_RSTP, X_TMP5);
        a_prfm_off(a, X_TMP0, 0);
        a_skip_end_bcond(a, sk_pf, CC_LT);

        /* Load & unbox ALL 4 elements BEFORE mutating s_pin or X_RSTA/X_RLEN!
         * On any type mismatch, branch cleanly to scalar LBL_LOOP_HEADER. */
        a_add_lsl(a, X_TMP6, X_RSTP, X_RSTA, 3); /* X_TMP6 = &items[idx] */
        for (int k = 0; k < 4; k++) {
            a_ldr(a, X_TMP0, X_TMP6, (size_t)k * 8U);
            a_emit_unbox_obj_ex(a, X_TMP0, is_flt, k, hreg, LBL_LOOP_HEADER);
        }
        if (is_flt) {
            /* EXACT left-to-right IEEE-754 FADD order (NO reassociation!) */
            a_fadd(a, s_pin, s_pin, 0);
            a_fadd(a, s_pin, s_pin, 1);
            a_fadd(a, s_pin, s_pin, 2);
            a_fadd(a, s_pin, s_pin, 3);
            a_store_local(a, jc, x_loc, 3);
        }
        else {
            /* Overflow-safe 4x int64 sum: compute into X_TMP4, commit only if all 4 succeed! */
            a_adds(a, X_TMP4, s_pin, 0);
            a_bcond(a, CC_VS, LBL_LOOP_HEADER);
            a_adds(a, X_TMP4, X_TMP4, 1);
            a_bcond(a, CC_VS, LBL_LOOP_HEADER);
            a_adds(a, X_TMP4, X_TMP4, 2);
            a_bcond(a, CC_VS, LBL_LOOP_HEADER);
            a_adds(a, X_TMP4, X_TMP4, 3);
            a_bcond(a, CC_VS, LBL_LOOP_HEADER);
            a_mov(a, s_pin, X_TMP4);
            a_store_local(a, jc, x_loc, 3);
        }
        a_add_imm(a, X_RSTA, X_RSTA, 4);
        a_sub_imm(a, X_RLEN, X_RLEN, 4);
        int back_rel = u4_hdr - a->len;
        a_emit(a, 0x14000000U | ((uint32_t)back_rel & 0x03FFFFFFU));
    }
    else if (jc->unroll_kind == 2) {
        /* 4x unrolled BCE'd FOR_ITER_RANGE float dot product: s += a[i] * b[i]
         * Preserves 100% exact left-to-right FMUL -> FADD (NO auto-FMA, NO reassociation!). */
        uint8_t s_loc = jc->unroll_acc_local;
        uint8_t iv = jc->outer_iv_local;
        int c0 = jc->unroll_c0, c1 = jc->unroll_c1;
        int s_pin = jc->local_reg[s_loc];
        if (s_pin < 0) return;
        const AJContSpec *cs0 = &jc->conts[c0];
        const AJContSpec *cs1 = &jc->conts[c1];

        int u4_hdr = a->len;
        a_cmp_imm(a, X_RLEN, 4);
        a_bcond(a, CC_LT, LBL_LOOP_HEADER);
        a_subs_imm(a, X_TICK, X_TICK, 4);
        int sk_ubrk = a_skip_begin(a);
        a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
        a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
        a_ldr(a, X_TMP0, X_TMP0, 0);
        a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
        a_cmp(a, X_TMP0, X_TMP1);
        a_bcond(a, CC_NE, LBL_DEOPT_HEADER);
        a_skip_end_bcond(a, sk_ubrk, CC_GT);

        /* Compute 4 indices i0..i3 in x0..x3 (guaranteed in-bounds by OSR entry BCE!) */
        a_mov(a, 0, X_RSTA);
        a_add(a, 1, 0, X_RSTP);
        a_add(a, 2, 1, X_RSTP);
        a_add(a, 3, 2, X_RSTP);

        /* Load & multiply all 4 pairs into d0..d3 BEFORE modifying s_pin or X_RSTA! */
        for (int k = 0; k < 4; k++) {
            /* Load a[i_k] into D_TMP0 */
            int b0 = cs0->base_reg;
            if (b0 < 0) {
                a_ldr(a, X_TMP5, X_CTX, offsetof(AngeloJitCtx, cont_items) + (size_t)c0 * 8U);
                b0 = X_TMP5;
            }
            if (cs0->kind == AJ_T_BUFFER) {
                if (cs0->buf_fmt == AJ_BUF_F64) a_ldr_d_idx8(a, D_TMP0, b0, k);
                else { a_ldr_s_idx4(a, D_TMP0, b0, k); a_fcvt_ds(a, D_TMP0, D_TMP0); }
            }
            else {
                a_ldr_idx8(a, X_TMP0, b0, k);
                a_emit_unbox_obj_ex(a, X_TMP0, 1, D_TMP0, jc->hoist_pyfloat_reg, LBL_LOOP_HEADER);
            }

            /* Load b[i_k] into D_TMP1 */
            int b1 = cs1->base_reg;
            if (b1 < 0) {
                a_ldr(a, X_TMP5, X_CTX, offsetof(AngeloJitCtx, cont_items) + (size_t)c1 * 8U);
                b1 = X_TMP5;
            }
            if (cs1->kind == AJ_T_BUFFER) {
                if (cs1->buf_fmt == AJ_BUF_F64) a_ldr_d_idx8(a, D_TMP1, b1, k);
                else { a_ldr_s_idx4(a, D_TMP1, b1, k); a_fcvt_ds(a, D_TMP1, D_TMP1); }
            }
            else {
                a_ldr_idx8(a, X_TMP0, b1, k);
                a_emit_unbox_obj_ex(a, X_TMP0, 1, D_TMP1, jc->hoist_pyfloat_reg, LBL_LOOP_HEADER);
            }

            a_fmul(a, k, D_TMP0, D_TMP1);
        }
        /* Commit 4 products in EXACT left-to-right IEEE-754 order */
        a_fadd(a, s_pin, s_pin, 0);
        a_fadd(a, s_pin, s_pin, 1);
        a_fadd(a, s_pin, s_pin, 2);
        a_fadd(a, s_pin, s_pin, 3);
        a_store_local(a, jc, iv, 3);
        a_add(a, X_RSTA, 3, X_RSTP);
        a_sub_imm(a, X_RLEN, X_RLEN, 4);
        int back_rel = u4_hdr - a->len;
        a_emit(a, 0x14000000U | ((uint32_t)back_rel & 0x03FFFFFFU));
    }
    else if (jc->unroll_kind == 3) {
        /* 4x unrolled BCE'd FOR_ITER_RANGE constant raw buffer store (e.g. bytearray sieve!) */
        uint8_t iv = jc->outer_iv_local;
        const AJContSpec *cs = &jc->conts[0];
        int u4_hdr = a->len;
        a_cmp_imm(a, X_RLEN, 4);
        a_bcond(a, CC_LT, LBL_LOOP_HEADER);
        a_subs_imm(a, X_TICK, X_TICK, 4);
        int sk_ubrk = a_skip_begin(a);
        a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
        a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
        a_ldr(a, X_TMP0, X_TMP0, 0);
        a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
        a_cmp(a, X_TMP0, X_TMP1);
        a_bcond(a, CC_NE, LBL_DEOPT_HEADER);
        a_skip_end_bcond(a, sk_ubrk, CC_GT);

        a_mov(a, 0, X_RSTA);
        a_add(a, 1, 0, X_RSTP);
        a_add(a, 2, 1, X_RSTP);
        a_add(a, 3, 2, X_RSTP);
        a_mov_imm64(a, X_TMP2, jc->unroll_fill_const);
        int base_r = cs->base_reg;
        if (base_r < 0) {
            a_ldr(a, X_TMP5, X_CTX, offsetof(AngeloJitCtx, cont_items));
            base_r = X_TMP5;
        }
        for (int k = 0; k < 4; k++) {
            if (cs->buf_fmt == AJ_BUF_U8 || cs->buf_fmt == AJ_BUF_I8) a_strb_idx(a, X_TMP2, base_r, k);
            else if (cs->buf_fmt == AJ_BUF_I32) a_str_w_idx4(a, X_TMP2, base_r, k);
            else a_str_idx8(a, X_TMP2, base_r, k);
        }
        a_store_local(a, jc, iv, 3);
        a_add(a, X_RSTA, 3, X_RSTP);
        a_sub_imm(a, X_RLEN, X_RLEN, 4);
        int back_rel = u4_hdr - a->len;
        a_emit(a, 0x14000000U | ((uint32_t)back_rel & 0x03FFFFFFU));
    }
}

/* Two-pass (pass 0 = analyze/type-infer, pass 1 = emit ARM64) for OSR loop [start_pc..end_pc). */
static int
aj_compile_loop_pass(
    AngeloJitCode *jc,
    PyThreadState *tstate,
    PyCodeObject *code,
    _PyInterpreterFrame *frame,
    int start_pc,
    int end_pc,
    PyObject *live_outer_iter, /* non-NULL on pass 0 for outer BCE compile-time probe */
    Arm64Asm *a,               /* NULL on pass 0 */
    AJLoopMergeScratch *ms)
{
    _Py_CODEUNIT *bc = _PyCode_CODE(code);
    int region_len = end_pc - start_pc;
    if (region_len <= 0 || region_len >= AJ_MAX_BC_LEN) {
        return 0;
    }

    int        *seen_sp = ms->seen_sp;
    AJStackVal (*merge_stk)[AJ_MAX_STACK] = ms->merge_stk;
    int        (*merge_sreg)[AJ_MAX_STACK] = ms->merge_sreg;
    for (int i = 0; i <= region_len; i++) seen_sp[i] = -1;

    AJStackVal stk[AJ_MAX_STACK];
    int sreg[AJ_MAX_STACK];
    int sp = 0;

    /* On emit pass, emit prologue + optional 4x unroll pre-header + outer loop header */
    if (a != NULL) {
        a_emit_loop_prologue(a, jc);
        a_emit_outer_unroll4(a, jc);

        /* Dedicated outer loop header label */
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
        a_skip_end_bcond(a, sk_brk, CC_GT);

        if (jc->loop_kind == AJ_LOOP_RANGE) {
            a_cmp_imm(a, X_RLEN, 0);
            a_bcond(a, CC_LE, LBL_LOOP_DONE);
            a_emit_save_snapshot(a, jc);
            a_mov(a, 0, X_RSTA);
            a_add(a, X_RSTA, X_RSTA, X_RSTP);
            a_sub_imm(a, X_RLEN, X_RLEN, 1);
        }
        else if (jc->loop_kind == AJ_LOOP_LIST || jc->loop_kind == AJ_LOOP_TUPLE) {
            a_cmp_imm(a, X_RLEN, 0);
            a_bcond(a, CC_LE, LBL_LOOP_DONE);
            a_ldr_idx8(a, X_TMP0, X_RSTP, X_RSTA);
            int hreg = (jc->iter_elem_type == AJ_T_FLOAT) ? jc->hoist_pyfloat_reg : jc->hoist_pylong_reg;
            a_emit_unbox_obj_ex(a, X_TMP0, jc->iter_elem_type == AJ_T_FLOAT, 0, hreg, LBL_DEOPT_HEADER);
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
        memset(&stk[0], 0, sizeof(AJStackVal));
        stk[0].type = (jc->loop_kind == AJ_LOOP_RANGE) ? AJ_T_INT : jc->iter_elem_type;
        stk[0].iv_loop_id = (jc->loop_kind == AJ_LOOP_RANGE && jc->outer_iv_local != 0xFF) ? 0 : -1;
        sreg[0] = 0;
        sp = 1;
        pc += aj_instr_size(bc[start_pc].op.code);
        if (jc->loop_kind == AJ_LOOP_LIST || jc->loop_kind == AJ_LOOP_TUPLE) {
            if (jc->iter_elem_type == AJ_T_FLOAT) jc->uses_pyfloat_type = 1;
            else jc->uses_pylong_type = 1;
        }
    }

    /* Per-loop fault, mutation, and first-store tracking (index 0 = outer loop, 1+lid = inner loop lid) */
    int n_loops_total = 1 + jc->n_inner_loops;
    int local_first_store[1 + AJ_MAX_INNER_LOOPS][AJ_MAX_LOCALS];
    int slot_first_store[1 + AJ_MAX_INNER_LOOPS][AJ_MAX_SLOTS];
    int max_fault[1 + AJ_MAX_INNER_LOOPS];
    int first_mut[1 + AJ_MAX_INNER_LOOPS];
    for (int l = 0; l < n_loops_total; l++) {
        for (int i = 0; i < AJ_MAX_LOCALS; i++) local_first_store[l][i] = INT_MAX;
        for (int i = 0; i < AJ_MAX_SLOTS; i++)  slot_first_store[l][i]  = INT_MAX;
        max_fault[l] = -1;
        first_mut[l] = INT_MAX;
    }

    /* Helper macros to record a fault, local store, slot store, or memory mutation at pc */
    #define AJ_RECORD_FAULT(f_pc) do { \
        int _cl = aj_find_enclosing_lid(jc, (f_pc)); \
        int _slot = (_cl < 0) ? 0 : (1 + _cl); \
        if ((f_pc) > max_fault[_slot]) max_fault[_slot] = (f_pc); \
        if (_cl < 0) jc->has_mid_fault = 1; \
        else jc->inner_loops[_cl].has_fault = 1; \
    } while (0)

    #define AJ_RECORD_LOCAL_STORE(s_pc, loc) do { \
        if ((s_pc) < local_first_store[0][(loc)]) local_first_store[0][(loc)] = (s_pc); \
        for (int _li = 0; _li < jc->n_inner_loops; _li++) { \
            if ((s_pc) >= jc->inner_loops[_li].hdr_pc && (s_pc) < jc->inner_loops[_li].back_end_pc) { \
                if ((s_pc) < local_first_store[1 + _li][(loc)]) local_first_store[1 + _li][(loc)] = (s_pc); \
            } \
        } \
    } while (0)

    #define AJ_RECORD_SLOT_STORE(s_pc, sidx) do { \
        if ((s_pc) < slot_first_store[0][(sidx)]) slot_first_store[0][(sidx)] = (s_pc); \
        for (int _li = 0; _li < jc->n_inner_loops; _li++) { \
            if ((s_pc) >= jc->inner_loops[_li].hdr_pc && (s_pc) < jc->inner_loops[_li].back_end_pc) { \
                if ((s_pc) < slot_first_store[1 + _li][(sidx)]) slot_first_store[1 + _li][(sidx)] = (s_pc); \
            } \
        } \
    } while (0)

    #define AJ_RECORD_MEM_MUT(m_pc) do { \
        if ((m_pc) < first_mut[0]) first_mut[0] = (m_pc); \
        for (int _li = 0; _li < jc->n_inner_loops; _li++) { \
            if ((m_pc) >= jc->inner_loops[_li].hdr_pc && (m_pc) < jc->inner_loops[_li].back_end_pc) { \
                if ((m_pc) < first_mut[1 + _li]) first_mut[1 + _li] = (m_pc); \
                jc->inner_loops[_li].mutates_mem = 1; \
            } \
        } \
    } while (0)

    /* Compute live outer range [min_i, max_i] once on pass 0 for outer BCE compile-time probe */
    int live_outer_range_ok = 0;
    int64_t live_outer_min = 0, live_outer_max = 0;
    if (a == NULL && jc->loop_kind == AJ_LOOP_RANGE && live_outer_iter != NULL &&
        Py_TYPE(live_outer_iter) == &PyRangeIter_Type)
    {
        _PyRangeIterObject *rit = (_PyRangeIterObject *)live_outer_iter;
        if (rit->len > 0) {
            __int128 end_v = (__int128)rit->start + (__int128)rit->len * (__int128)rit->step;
            if (end_v >= (__int128)INT64_MIN && end_v <= (__int128)INT64_MAX) {
                int64_t last = (int64_t)((__int128)rit->start + (__int128)(rit->len - 1) * (__int128)rit->step);
                live_outer_min = (rit->step >= 0) ? (int64_t)rit->start : last;
                live_outer_max = (rit->step >= 0) ? last : (int64_t)rit->start;
                if (live_outer_min >= 0) {
                    live_outer_range_ok = 1;
                }
            }
        }
    }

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
        else if (!reachable) {
            /* Dead unreachable bytecode (e.g. END_FOR + POP_TOP after inner JUMP_BACKWARD) */
            uint8_t dop = bc[pc].op.code;
            if (dop == EXTENDED_ARG) return 0;
            pc += aj_instr_size(dop);
            continue;
        }

        if (a != NULL) {
            a->bc_label[rel] = a->len;
        }

        /* Determine active enclosing loop & its rollback deopt label */
        int cur_lid = aj_find_enclosing_lid(jc, pc);
        int deopt_lbl = (cur_lid < 0) ? LBL_DEOPT_ROLLBACK : LBL_INNER_ROLLBACK(cur_lid);

        /* If pc is the header of an inner WHILE loop (!is_for_range), verify clean stack
         * and emit periodic eval_breaker + depth snapshot right at its header label! */
        if (cur_lid >= 0 && jc->inner_loops[cur_lid].hdr_pc == pc &&
            !jc->inner_loops[cur_lid].is_for_range)
        {
            const AJInnerLoop *il = &jc->inner_loops[cur_lid];
            if (sp != (int)il->n_enclosing_fors) return 0;
            for (int k = 0; k < sp; k++) {
                if (stk[k].type != AJ_T_VRANGE_IT ||
                    stk[k].inner_lid >= jc->n_inner_loops ||
                    jc->inner_loops[stk[k].inner_lid].depth != il->enclosing_for_depths[k])
                {
                    return 0;
                }
            }
            if (a != NULL) {
                a_subs_imm(a, X_TICK, X_TICK, 1);
                int sk_ibrk = a_skip_begin(a);
                a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
                a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
                a_ldr(a, X_TMP0, X_TMP0, 0);
                a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
                a_cmp(a, X_TMP0, X_TMP1);
                a_bcond(a, CC_NE, LBL_INNER_HDR_DEOPT(cur_lid));
                a_skip_end_bcond(a, sk_ibrk, CC_GT);
                if (il->has_fault) {
                    a_emit_save_snapshot_depth(a, jc, il->depth, il->local_snap, il->slot_snap);
                }
            }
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
            break;

        case PUSH_NULL:
            if (sp >= AJ_MAX_STACK) return 0;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = AJ_T_NONE;
            stk[sp].iv_loop_id = -1;
            sreg[sp] = -1;
            sp++;
            break;

        case LOAD_FAST:
        case LOAD_FAST_CHECK:
        case LOAD_FAST_LOAD_FAST: {
            uint8_t pair[2];
            int cnt = 1;
            if (op == LOAD_FAST_LOAD_FAST) {
                pair[0] = (uint8_t)(arg >> 4);
                pair[1] = (uint8_t)(arg & 15);
                cnt = 2;
            }
            else {
                pair[0] = arg;
            }
            for (int k = 0; k < cnt; k++) {
                uint8_t idx = pair[k];
                if (idx >= jc->nlocals || sp >= AJ_MAX_STACK) return 0;
                uint8_t lt = jc->local_types[idx];
                if (lt == AJ_T_UNDEF) return 0;
                jc->local_read[idx] = 1;
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = lt;
                stk[sp].local_idx = idx;
                stk[sp].iv_loop_id = -1;
                if (lt == AJ_T_INT) {
                    if (idx == jc->outer_iv_local) {
                        stk[sp].iv_loop_id = 0;
                    }
                    else {
                        for (int li = 0; li < jc->n_inner_loops; li++) {
                            if (jc->inner_loops[li].is_for_range && jc->inner_loops[li].iv_local == idx &&
                                pc >= jc->inner_loops[li].hdr_pc && pc < jc->inner_loops[li].back_end_pc)
                            {
                                stk[sp].iv_loop_id = (int8_t)(1 + li);
                                break;
                            }
                        }
                    }
                }
                if (lt == AJ_T_LIST || lt == AJ_T_TUPLE || lt == AJ_T_BUFFER) {
                    uint8_t bfmt = AJ_BUF_NONE, et = AJ_T_UNDEF;
                    PyTypeObject *btp = NULL;
                    if (lt == AJ_T_BUFFER) {
                        if (!aj_probe_buffer_info(tstate, frame->localsplus[idx], &bfmt, NULL)) return 0;
                        et = aj_buf_elem_type(bfmt);
                        btp = Py_TYPE(frame->localsplus[idx]);
                    }
                    int ci = aj_get_or_add_cont(jc, AJ_SRC_LOCAL, idx, lt, bfmt, et, btp, 0);
                    if (ci < 0) return 0;
                    stk[sp].cont_idx = (uint8_t)ci;
                    sreg[sp] = -1;
                }
                else if (lt == AJ_T_SLOT_OBJ) {
                    sreg[sp] = -1;
                }
                else if (lt == AJ_T_MODULE) {
                    PyObject *mobj = frame->localsplus[idx];
                    if (mobj == NULL || !PyModule_CheckExact(mobj)) return 0;
                    if (aj_get_or_add_local_obj_guard(jc, idx, AJ_T_MODULE, AJ_INT_NONE, mobj) < 0) return 0;
                    stk[sp].src_kind = AJ_SRC_LOCAL;
                    stk[sp].src_idx = idx;
                    sreg[sp] = -1;
                }
                else if (lt == AJ_T_INTRINSIC) {
                    PyObject *iobj = frame->localsplus[idx];
                    uint8_t iid = aj_classify_intrinsic(tstate, iobj);
                    if (iid == AJ_INT_NONE) return 0;
                    if (aj_get_or_add_local_obj_guard(jc, idx, AJ_T_INTRINSIC, iid, iobj) < 0) return 0;
                    stk[sp].intrinsic_id = iid;
                    sreg[sp] = -1;
                }
                else if (lt == AJ_T_PYFUNC) {
                    PyObject *fobj = frame->localsplus[idx];
                    if (fobj == NULL || !PyFunction_Check(fobj)) return 0;
                    int gi = aj_get_or_add_func_guard(jc, AJ_SRC_LOCAL, idx, (PyFunctionObject *)fobj);
                    if (gi < 0) return 0;
                    stk[sp].method_guard_idx = (uint8_t)gi;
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

        case LOAD_DEREF: {
            if (sp >= AJ_MAX_STACK || arg >= code->co_nlocalsplus) return 0;
            int didx = aj_get_or_add_deref(jc, tstate, frame, arg);
            if (didx < 0) return 0;
            const AJDerefSpec *ds = &jc->derefs[didx];
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = ds->val_type;
            stk[sp].iv_loop_id = -1;
            if (ds->val_type == AJ_T_FLOAT) {
                if (next_d > 7) return 0;
                sreg[sp] = next_d;
                if (a != NULL) a_ldr_d(a, next_d, X_CTX, offsetof(AngeloJitCtx, derefs_f64) + (size_t)didx * 8U);
            }
            else if (ds->val_type == AJ_T_INT || ds->val_type == AJ_T_BOOL) {
                if (next_x > 7) return 0;
                sreg[sp] = next_x;
                if (a != NULL) a_ldr(a, next_x, X_CTX, offsetof(AngeloJitCtx, derefs_i64) + (size_t)didx * 8U);
            }
            else if (ds->val_type == AJ_T_LIST || ds->val_type == AJ_T_TUPLE || ds->val_type == AJ_T_BUFFER) {
                stk[sp].cont_idx = ds->cont_idx;
                sreg[sp] = -1;
            }
            else if (ds->val_type == AJ_T_MODULE) {
                stk[sp].src_kind = AJ_SRC_DEREF;
                stk[sp].src_idx = (uint8_t)didx;
                sreg[sp] = -1;
            }
            else if (ds->val_type == AJ_T_INTRINSIC) {
                stk[sp].intrinsic_id = ds->intrinsic_id;
                sreg[sp] = -1;
            }
            else if (ds->val_type == AJ_T_PYFUNC) {
                stk[sp].method_guard_idx = ds->guard_idx;
                sreg[sp] = -1;
            }
            else {
                return 0;
            }
            sp++;
            break;
        }

        case LOAD_GLOBAL:
        case LOAD_GLOBAL_MODULE:
        case LOAD_GLOBAL_BUILTIN: {
            int push_null = (arg & 1);
            if (sp + 1 + push_null > AJ_MAX_STACK) return 0;
            PyObject *gname = PyTuple_GET_ITEM(code->co_names, arg >> 1);
            int gidx = aj_get_or_add_global(jc, tstate, frame, gname);
            if (gidx < 0) return 0;
            const AJGlobalSpec *gs = &jc->globals[gidx];
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = gs->val_type;
            stk[sp].iv_loop_id = -1;
            if (gs->val_type == AJ_T_FLOAT) {
                if (next_d > 7) return 0;
                sreg[sp] = next_d;
                if (a != NULL) a_ldr_d(a, next_d, X_CTX, offsetof(AngeloJitCtx, globals_f64) + (size_t)gidx * 8U);
            }
            else if (gs->val_type == AJ_T_INT || gs->val_type == AJ_T_BOOL) {
                if (next_x > 7) return 0;
                sreg[sp] = next_x;
                if (a != NULL) a_ldr(a, next_x, X_CTX, offsetof(AngeloJitCtx, globals_i64) + (size_t)gidx * 8U);
            }
            else if (gs->val_type == AJ_T_LIST || gs->val_type == AJ_T_TUPLE || gs->val_type == AJ_T_BUFFER) {
                stk[sp].cont_idx = gs->cont_idx;
                sreg[sp] = -1;
            }
            else if (gs->val_type == AJ_T_MODULE) {
                stk[sp].src_kind = AJ_SRC_GLOBAL;
                stk[sp].src_idx = (uint8_t)gidx;
                sreg[sp] = -1;
            }
            else if (gs->val_type == AJ_T_INTRINSIC) {
                stk[sp].intrinsic_id = gs->intrinsic_id;
                sreg[sp] = -1;
            }
            else if (gs->val_type == AJ_T_PYFUNC) {
                stk[sp].method_guard_idx = gs->guard_idx;
                sreg[sp] = -1;
            }
            else {
                return 0;
            }
            sp++;
            if (push_null) {
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = AJ_T_NONE;
                stk[sp].iv_loop_id = -1;
                sreg[sp] = -1;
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
            AJ_RECORD_LOCAL_STORE(pc, arg);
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
            AJ_RECORD_LOCAL_STORE(pc, st);
            if (a != NULL) a_store_local(a, jc, st, sreg[sp]);

            uint8_t lt = jc->local_types[ld];
            if (lt == AJ_T_UNDEF) return 0;
            jc->local_read[ld] = 1;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = lt;
            stk[sp].local_idx = ld;
            stk[sp].iv_loop_id = -1;
            if (lt == AJ_T_INT) {
                if (ld == jc->outer_iv_local) stk[sp].iv_loop_id = 0;
                else {
                    for (int li = 0; li < jc->n_inner_loops; li++) {
                        if (jc->inner_loops[li].is_for_range && jc->inner_loops[li].iv_local == ld &&
                            pc >= jc->inner_loops[li].hdr_pc && pc < jc->inner_loops[li].back_end_pc)
                        {
                            stk[sp].iv_loop_id = (int8_t)(1 + li);
                            break;
                        }
                    }
                }
            }
            int rx = 0, rd = 0;
            for (int k = 0; k < sp; k++) {
                if (stk[k].type == AJ_T_FLOAT && sreg[k] >= rd) rd = sreg[k] + 1;
                else if ((stk[k].type == AJ_T_INT || stk[k].type == AJ_T_BOOL) && sreg[k] >= rx) rx = sreg[k] + 1;
            }
            if (lt == AJ_T_LIST || lt == AJ_T_TUPLE || lt == AJ_T_BUFFER) {
                uint8_t bfmt = AJ_BUF_NONE, et = AJ_T_UNDEF;
                PyTypeObject *btp = NULL;
                if (lt == AJ_T_BUFFER) {
                    if (!aj_probe_buffer_info(tstate, frame->localsplus[ld], &bfmt, NULL)) return 0;
                    et = aj_buf_elem_type(bfmt);
                    btp = Py_TYPE(frame->localsplus[ld]);
                }
                int ci = aj_get_or_add_cont(jc, AJ_SRC_LOCAL, ld, lt, bfmt, et, btp, 0);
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
            else if (lt == AJ_T_INT || lt == AJ_T_BOOL) {
                if (rx > 7) return 0;
                sreg[sp] = rx;
                if (a != NULL) a_load_local(a, jc, ld, sreg[sp]);
            }
            else {
                return 0;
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
                AJ_RECORD_LOCAL_STORE(pc, pair[k]);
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
            stk[sp].iv_loop_id = -1;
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
            v->iv_loop_id = -1;
            if (v->type == AJ_T_FLOAT) {
                if (a != NULL) a_fneg(a, sreg[sp - 1], sreg[sp - 1]);
            }
            else if (v->type == AJ_T_INT || v->type == AJ_T_BOOL) {
                AJ_RECORD_FAULT(pc);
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
            if (v->type != AJ_T_INT) return 0;
            v->is_const_i64 = 0;
            v->iv_loop_id = -1;
            if (a != NULL) a_mvn(a, sreg[sp - 1], sreg[sp - 1]);
            break;
        }

        case UNARY_NOT: {
            if (sp < 1) return 0;
            AJStackVal v = stk[sp - 1];
            stk[sp - 1].is_const_i64 = 0;
            stk[sp - 1].iv_loop_id = -1;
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
                    AJ_RECORD_FAULT(pc);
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
                stk[sp].iv_loop_id = -1;
                sreg[sp] = dst_d;
                sp++;
            }
            else if ((lhs.type == AJ_T_INT || lhs.type == AJ_T_BOOL) &&
                     (rhs.type == AJ_T_INT || rhs.type == AJ_T_BOOL))
            {
                if (base_op == NB_POWER || base_op == NB_MATRIX_MULTIPLY) return 0;
                if (base_op != NB_AND && base_op != NB_OR && base_op != NB_XOR) {
                    AJ_RECORD_FAULT(pc);
                }
                if (a != NULL) {
                    if (!a_emit_int_binop(a, base_op, lr, lr, rr, deopt_lbl)) return 0;
                }
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = (lhs.type == AJ_T_BOOL && rhs.type == AJ_T_BOOL &&
                                (base_op == NB_AND || base_op == NB_OR || base_op == NB_XOR))
                               ? AJ_T_BOOL : AJ_T_INT;
                stk[sp].iv_loop_id = -1;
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
                    AJ_RECORD_FAULT(pc);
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
            stk[sp].iv_loop_id = -1;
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
            stk[sp - 1].iv_loop_id = -1;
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
            if (objv.type != AJ_T_LIST && objv.type != AJ_T_TUPLE && objv.type != AJ_T_BUFFER) return 0;
            int idx_reg = sreg[sp - 1];
            sp -= 2;
            AJContSpec *cs = &jc->conts[objv.cont_idx];
            uint8_t etype = cs->elem_type;
            PyObject *cobj = NULL;
            Py_ssize_t live_clen = -1;
            if (a == NULL || etype == AJ_T_UNDEF) {
                cobj = aj_resolve_source_obj(jc, tstate, frame, cs->src_kind, cs->src_idx);
                if (cobj != NULL) {
                    if (objv.type == AJ_T_LIST) live_clen = PyList_GET_SIZE(cobj);
                    else if (objv.type == AJ_T_TUPLE) live_clen = PyTuple_GET_SIZE(cobj);
                    else {
                        uint8_t bf = AJ_BUF_NONE;
                        if (aj_probe_buffer_info(tstate, cobj, &bf, &live_clen)) {
                            etype = aj_buf_elem_type(bf);
                        }
                    }
                    if (etype == AJ_T_UNDEF && live_clen > 0) {
                        PyObject *e0 = (objv.type == AJ_T_LIST) ? PyList_GET_ITEM(cobj, 0) : PyTuple_GET_ITEM(cobj, 0);
                        if (PyFloat_CheckExact(e0)) etype = AJ_T_FLOAT;
                        else if (PyLong_CheckExact(e0)) etype = AJ_T_INT;
                    }
                }
                if (etype != AJ_T_UNDEF) cs->elem_type = etype;
            }
            if (etype == AJ_T_UNDEF) return 0;

            /* Loop-invariant BCE eligibility */
            int is_bce = 0;
            if (idxv.iv_loop_id == 0) {
                if (a == NULL) {
                    if (live_outer_range_ok && live_clen >= 0 && live_outer_max < live_clen) {
                        jc->outer_bce_cont_mask |= (uint8_t)(1U << objv.cont_idx);
                        is_bce = 1;
                    }
                }
                else if ((jc->outer_bce_cont_mask & (1U << objv.cont_idx)) != 0) {
                    is_bce = 1;
                }
            }
            else if (idxv.iv_loop_id > 0) {
                int iv_lid = idxv.iv_loop_id - 1;
                if (a == NULL) {
                    jc->inner_loops[iv_lid].bce_cont_mask |= (uint8_t)(1U << objv.cont_idx);
                    is_bce = 1;
                }
                else if ((jc->inner_loops[iv_lid].bce_cont_mask & (1U << objv.cont_idx)) != 0) {
                    is_bce = 1;
                }
            }

            if (objv.type != AJ_T_BUFFER) {
                if (etype == AJ_T_FLOAT) jc->uses_pyfloat_type = 1;
                else jc->uses_pylong_type = 1;
                /* List/tuple unbox can still fault on element type mismatch */
                AJ_RECORD_FAULT(pc);
            }
            else if (!is_bce) {
                /* Raw buffer load can ONLY fault if NOT BCE'd! */
                AJ_RECORD_FAULT(pc);
            }
            int dst = (etype == AJ_T_FLOAT) ? next_d : idx_reg;
            if (dst > 7) return 0;
            if (a != NULL) {
                a_emit_cont_subscr_ex(a, jc, objv.cont_idx, idx_reg, etype == AJ_T_FLOAT, dst, is_bce, deopt_lbl);
            }
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = etype;
            stk[sp].iv_loop_id = -1;
            sreg[sp] = dst;
            sp++;
            break;
        }

        case STORE_SUBSCR_LIST_INT:
        case STORE_SUBSCR: {
            if (sp < 3) return 0;
            AJStackVal idxv = stk[sp - 1];
            AJStackVal objv = stk[sp - 2];
            AJStackVal valv = stk[sp - 3];
            if (idxv.type != AJ_T_INT && idxv.type != AJ_T_BOOL) return 0;
            if (objv.type != AJ_T_LIST && objv.type != AJ_T_BUFFER) return 0;
            int idx_reg = sreg[sp - 1];
            int val_reg = sreg[sp - 3];
            sp -= 3;
            AJContSpec *cs = &jc->conts[objv.cont_idx];
            cs->written = 1;

            /* Validate value type compatibility */
            if (objv.type == AJ_T_LIST) {
                if (valv.type != AJ_T_INT && valv.type != AJ_T_BOOL) return 0;
            }
            else {
                if (cs->buf_fmt == AJ_BUF_F64 || cs->buf_fmt == AJ_BUF_F32) {
                    if (valv.type != AJ_T_FLOAT && valv.type != AJ_T_INT && valv.type != AJ_T_BOOL) return 0;
                }
                else {
                    if (valv.type != AJ_T_INT && valv.type != AJ_T_BOOL) return 0;
                }
            }

            /* Check BCE eligibility */
            int is_bce = 0;
            if (idxv.iv_loop_id == 0) {
                if (a == NULL) {
                    PyObject *cobj = aj_resolve_source_obj(jc, tstate, frame, cs->src_kind, cs->src_idx);
                    Py_ssize_t live_clen = -1;
                    if (cobj != NULL) {
                        if (objv.type == AJ_T_LIST) live_clen = PyList_GET_SIZE(cobj);
                        else {
                            uint8_t bf = AJ_BUF_NONE;
                            aj_probe_buffer_info(tstate, cobj, &bf, &live_clen);
                        }
                    }
                    if (live_outer_range_ok && live_clen >= 0 && live_outer_max < live_clen) {
                        jc->outer_bce_cont_mask |= (uint8_t)(1U << objv.cont_idx);
                        is_bce = 1;
                    }
                }
                else if ((jc->outer_bce_cont_mask & (1U << objv.cont_idx)) != 0) {
                    is_bce = 1;
                }
            }
            else if (idxv.iv_loop_id > 0) {
                int iv_lid = idxv.iv_loop_id - 1;
                if (a == NULL) {
                    jc->inner_loops[iv_lid].bce_cont_mask |= (uint8_t)(1U << objv.cont_idx);
                    is_bce = 1;
                }
                else if ((jc->inner_loops[iv_lid].bce_cont_mask & (1U << objv.cont_idx)) != 0) {
                    is_bce = 1;
                }
            }

            AJ_RECORD_MEM_MUT(pc);
            if (objv.type == AJ_T_LIST) {
                AJ_RECORD_FAULT(pc); /* immortal old-item & small-int range checks */
                if (a != NULL) {
                    a_mov(a, X_TMP0, idx_reg);
                    if (!is_bce) {
                        a_ldr(a, X_TMP4, X_CTX, offsetof(AngeloJitCtx, cont_len) + (size_t)objv.cont_idx * 8U);
                        a_cmp_imm(a, X_TMP0, 0);
                        int sk_pos = a_skip_begin(a);
                        a_add(a, X_TMP0, X_TMP0, X_TMP4);
                        a_skip_end_bcond(a, sk_pos, CC_GE);
                        a_cmp(a, X_TMP0, X_TMP4);
                        a_bcond(a, CC_HS, deopt_lbl);
                    }
                    int base_r = cs->base_reg;
                    if (base_r < 0) {
                        a_ldr(a, X_TMP5, X_CTX, offsetof(AngeloJitCtx, cont_items) + (size_t)objv.cont_idx * 8U);
                        base_r = X_TMP5;
                    }
                    a_ldr_idx8(a, X_TMP1, base_r, X_TMP0);
                    a_ldrsw(a, X_TMP2, X_TMP1, offsetof(PyObject, ob_refcnt));
                    a_cmp_imm(a, X_TMP2, 0);
                    a_bcond(a, CC_GE, deopt_lbl);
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
                        a_add_imm(a, X_TMP2, val_reg, (uint32_t)_PY_NSMALLNEGINTS);
                        a_cmp_imm(a, X_TMP2, (uint32_t)(_PY_NSMALLNEGINTS + _PY_NSMALLPOSINTS));
                        a_bcond(a, CC_HS, deopt_lbl);
                        a_mov_imm64(a, X_TMP3, (int64_t)sizeof(_PyLong_SMALL_INTS[0]));
                        a_mul(a, X_TMP2, val_reg, X_TMP3);
                        a_ldr(a, X_TMP3, X_CTX, offsetof(AngeloJitCtx, small_ints_zero));
                        a_add(a, X_TMP3, X_TMP3, X_TMP2);
                    }
                    a_str_idx8(a, X_TMP3, base_r, X_TMP0);
                }
            }
            else {
                /* PEP 3118 buffer store: only faults if !is_bce OR value range check can fail! */
                if (!is_bce || aj_buf_store_val_can_fault(cs->buf_fmt, valv.type, valv.is_const_i64, valv.const_i64)) {
                    AJ_RECORD_FAULT(pc);
                }
                if (a != NULL) {
                    a_emit_buf_store(a, jc, objv.cont_idx, idx_reg, val_reg, valv.type,
                                     valv.is_const_i64, valv.const_i64, is_bce, deopt_lbl);
                }
            }
            break;
        }

        case LOAD_ATTR:
        case LOAD_ATTR_MODULE: {
            if (sp < 1 || stk[sp - 1].type != AJ_T_MODULE) return 0;
            int push_null = (arg & 1);
            if (push_null && sp >= AJ_MAX_STACK) return 0;
            PyObject *aname = PyTuple_GET_ITEM(code->co_names, arg >> 1);
            int gidx = aj_get_or_add_mod_attr(jc, tstate, frame,
                                              stk[sp - 1].src_kind, stk[sp - 1].src_idx, aname);
            if (gidx < 0) return 0;
            const AJGlobalSpec *gs = &jc->globals[gidx];
            memset(&stk[sp - 1], 0, sizeof(AJStackVal));
            stk[sp - 1].type = gs->val_type;
            stk[sp - 1].iv_loop_id = -1;
            if (gs->val_type == AJ_T_FLOAT) {
                if (next_d > 7) return 0;
                sreg[sp - 1] = next_d;
                if (a != NULL) a_ldr_d(a, next_d, X_CTX, offsetof(AngeloJitCtx, globals_f64) + (size_t)gidx * 8U);
            }
            else if (gs->val_type == AJ_T_INT || gs->val_type == AJ_T_BOOL) {
                if (next_x > 7) return 0;
                sreg[sp - 1] = next_x;
                if (a != NULL) a_ldr(a, next_x, X_CTX, offsetof(AngeloJitCtx, globals_i64) + (size_t)gidx * 8U);
            }
            else if (gs->val_type == AJ_T_LIST || gs->val_type == AJ_T_TUPLE || gs->val_type == AJ_T_BUFFER) {
                stk[sp - 1].cont_idx = gs->cont_idx;
                sreg[sp - 1] = -1;
            }
            else if (gs->val_type == AJ_T_MODULE) {
                stk[sp - 1].src_kind = AJ_SRC_GLOBAL;
                stk[sp - 1].src_idx = (uint8_t)gidx;
                sreg[sp - 1] = -1;
            }
            else if (gs->val_type == AJ_T_INTRINSIC) {
                stk[sp - 1].intrinsic_id = gs->intrinsic_id;
                sreg[sp - 1] = -1;
            }
            else if (gs->val_type == AJ_T_PYFUNC) {
                stk[sp - 1].method_guard_idx = gs->guard_idx;
                sreg[sp - 1] = -1;
            }
            else {
                return 0;
            }
            if (push_null) {
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = AJ_T_NONE;
                stk[sp].iv_loop_id = -1;
                sreg[sp] = -1;
                sp++;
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
            stk[sp - 1].iv_loop_id = -1;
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
            AJ_RECORD_SLOT_STORE(pc, sidx);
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
            AJStackVal selfv = stk[sp - 1];
            memset(&stk[sp - 1], 0, sizeof(AJStackVal));
            stk[sp - 1].type = AJ_T_METHOD;
            stk[sp - 1].local_idx = sloc;
            stk[sp - 1].method_guard_idx = (uint8_t)gidx;
            stk[sp - 1].iv_loop_id = -1;
            sreg[sp - 1] = -1;
            stk[sp] = selfv;
            sreg[sp] = -1;
            sp++;
            break;
        }

        case CALL:
        case CALL_PY_EXACT_ARGS:
        case CALL_PY_GENERAL:
        case CALL_LEN:
        case CALL_BUILTIN_O:
        case CALL_BUILTIN_FAST:
        case CALL_BUILTIN_FAST_WITH_KEYWORDS:
        case CALL_BUILTIN_CLASS: {
            int nargs = (int)arg;
            if (sp < nargs + 2) return 0;
            int mpos = sp - nargs - 2;
            uint8_t ctype = stk[mpos].type;

            /* Compute live caller expression regs strictly below mpos */
            int rx = 0, rd = 0;
            for (int k = 0; k < mpos; k++) {
                if (stk[k].type == AJ_T_FLOAT && sreg[k] >= rd) rd = sreg[k] + 1;
                else if ((stk[k].type == AJ_T_INT || stk[k].type == AJ_T_BOOL) && sreg[k] >= rx) rx = sreg[k] + 1;
            }

            if (ctype == AJ_T_INTRINSIC) {
                if (stk[mpos + 1].type != AJ_T_NONE) return 0;
                uint8_t iid = stk[mpos].intrinsic_id;
                if (iid == AJ_INT_RANGE) {
                    /* Virtualized inner range(1..3) MUST be immediately followed by GET_ITER + FOR_ITER* */
                    if (nargs < 1 || nargs > 3) return 0;
                    for (int i = 0; i < nargs; i++) {
                        uint8_t at = stk[mpos + 2 + i].type;
                        if (at != AJ_T_INT && at != AJ_T_BOOL) return 0;
                    }
                    int pc1 = pc + sz;
                    if (pc1 >= end_pc || bc[pc1].op.code != GET_ITER) return 0;
                    int pc2 = pc1 + aj_instr_size(GET_ITER);
                    if (pc2 >= end_pc || (bc[pc2].op.code != FOR_ITER && bc[pc2].op.code != FOR_ITER_RANGE))
                        return 0;
                    int tgt_lid = -1;
                    for (int li = 0; li < jc->n_inner_loops; li++) {
                        if (jc->inner_loops[li].hdr_pc == pc2 && jc->inner_loops[li].is_for_range) {
                            tgt_lid = li;
                            break;
                        }
                    }
                    if (tgt_lid < 0) return 0;
                    /* Stack below range() MUST contain ONLY enclosing virtual FOR_ITER iterators */
                    if (mpos + 1 != (int)jc->inner_loops[tgt_lid].n_enclosing_fors) return 0;
                    for (int k = 0; k < mpos; k++) {
                        if (stk[k].type != AJ_T_VRANGE_IT ||
                            stk[k].inner_lid >= jc->n_inner_loops ||
                            jc->inner_loops[stk[k].inner_lid].depth != jc->inner_loops[tgt_lid].enclosing_for_depths[k])
                        {
                            return 0;
                        }
                    }
                    if (nargs >= 2) {
                        AJ_RECORD_FAULT(pc); /* step==0 or int64 overflow on 2/3-arg range */
                    }
                    if (a == NULL && nargs <= 2) {
                        jc->inner_loops[tgt_lid].is_unit_step = 1;
                    }
                    if (a != NULL) {
                        a_emit_vrange_setup(a, jc->inner_loops[tgt_lid].depth, nargs,
                                            &sreg[mpos + 2], deopt_lbl);
                    }
                    sp = mpos;
                    memset(&stk[sp], 0, sizeof(AJStackVal));
                    stk[sp].type = AJ_T_VRANGE;
                    stk[sp].inner_lid = (uint8_t)tgt_lid;
                    stk[sp].iv_loop_id = -1;
                    sreg[sp] = -1;
                    sp++;
                    break;
                }

                /* Hardware builtin / math intrinsic */
                AJStackVal retv;
                int rreg = -1, intr_faulted = 0;
                if (!aj_handle_intrinsic_call(a, iid, nargs, &stk[mpos + 2], &sreg[mpos + 2],
                                              rx, rd, deopt_lbl, &retv, &rreg, &intr_faulted))
                {
                    return 0;
                }
                if (intr_faulted) AJ_RECORD_FAULT(pc);
                sp = mpos;
                stk[sp] = retv;
                sreg[sp] = rreg;
                sp++;
                break;
            }

            if (ctype == AJ_T_METHOD || ctype == AJ_T_PYFUNC) {
                int has_self = (ctype == AJ_T_METHOD);
                if (has_self) {
                    if (stk[mpos + 1].type != AJ_T_SLOT_OBJ) return 0;
                }
                else {
                    if (stk[mpos + 1].type != AJ_T_NONE) return 0;
                }
                int gidx = stk[mpos].method_guard_idx;
                AJMethodGuard *mg = &jc->guards[gidx];
                if (has_self) {
                    PyObject *sobj = frame->localsplus[mg->self_local];
                    if (sobj == NULL || Py_TYPE(sobj)->tp_version_tag != mg->tp_version_tag) return 0;
                }
                AJStackVal retv;
                int ret_src_reg = -1;
                int callee_faulted = 0;
                int callee_uses_globals = 0;
                if (!aj_inline_leaf_callable(jc, tstate, frame, mg->callee_func,
                                             has_self, mg->self_local, nargs,
                                             &stk[mpos + 2], &sreg[mpos + 2],
                                             rx, rd, a, &ms->inl, deopt_lbl,
                                             &retv, &ret_src_reg, &callee_faulted,
                                             &callee_uses_globals))
                {
                    return 0;
                }
                if (callee_uses_globals) mg->uses_caller_globals = 1;
                if (callee_faulted) AJ_RECORD_FAULT(pc);
                for (int k = 0; k < jc->nslots; k++) {
                    if (jc->slots[k].written) AJ_RECORD_SLOT_STORE(pc, k);
                }
                int dst = (retv.type == AJ_T_FLOAT) ? rd : rx;
                if (dst > 7) return 0;
                if (a != NULL) {
                    if (retv.type == AJ_T_FLOAT) a_fmov(a, dst, ret_src_reg);
                    else a_mov(a, dst, ret_src_reg);
                }
                sp = mpos;
                stk[sp] = retv;
                sreg[sp] = dst;
                sp++;
                break;
            }
            return 0;
        }

        case GET_ITER: {
            if (sp < 1 || stk[sp - 1].type != AJ_T_VRANGE) return 0;
            uint8_t lid = stk[sp - 1].inner_lid;
            if (a != NULL) {
                /* Emit inner-loop-invariant BCE check ONCE before entering inner FOR_ITER! */
                a_emit_inner_bce_guard(a, &jc->inner_loops[lid], (int)lid);
            }
            stk[sp - 1].type = AJ_T_VRANGE_IT;
            stk[sp - 1].inner_lid = lid;
            break;
        }

        case FOR_ITER:
        case FOR_ITER_RANGE: {
            if (sp < 1 || stk[sp - 1].type != AJ_T_VRANGE_IT || sp >= AJ_MAX_STACK) return 0;
            uint8_t lid = stk[sp - 1].inner_lid;
            const AJInnerLoop *il = &jc->inner_loops[lid];
            if (il->hdr_pc != pc || !il->is_for_range) return 0;
            if (sp != (int)il->n_enclosing_fors) return 0;
            for (int k = 0; k < sp; k++) {
                if (stk[k].type != AJ_T_VRANGE_IT ||
                    stk[k].inner_lid >= jc->n_inner_loops ||
                    jc->inner_loops[stk[k].inner_lid].depth != il->enclosing_for_depths[k])
                {
                    return 0;
                }
            }
            int ex_rel = il->exhausted_pc - start_pc;
            if (ex_rel < 0 || ex_rel > region_len) return 0;
            /* Exhausted edge pops AJ_T_VRANGE_IT (sp - 1) and jumps to exhausted_pc */
            if (!aj_merge_edge(seen_sp, merge_stk, merge_sreg, NULL, ex_rel, sp - 1, stk, sreg, 0)) {
                return 0;
            }
            if (next_x > 7) return 0;
            if (a != NULL) {
                int d = il->depth;
                /* Periodic eval_breaker at inner FOR_ITER header */
                a_subs_imm(a, X_TICK, X_TICK, 1);
                int sk_ibrk = a_skip_begin(a);
                a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
                a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
                a_ldr(a, X_TMP0, X_TMP0, 0);
                a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
                a_cmp(a, X_TMP0, X_TMP1);
                a_bcond(a, CC_NE, LBL_INNER_HDR_DEOPT(lid));
                a_skip_end_bcond(a, sk_ibrk, CC_GT);

                a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, inner_len) + (size_t)d * 8U);
                a_cmp_imm(a, X_TMP0, 0);
                a_bcond(a, CC_LE, ex_rel);
                if (il->has_fault) {
                    a_emit_save_snapshot_depth(a, jc, d, il->local_snap, il->slot_snap);
                    /* Reload inner_len[d] because a_emit_save_snapshot_depth uses X_TMP0 for spilled locals/slots! */
                    a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, inner_len) + (size_t)d * 8U);
                }
                a_ldr(a, next_x, X_CTX, offsetof(AngeloJitCtx, inner_start) + (size_t)d * 8U);
                if (il->is_unit_step) {
                    a_add_imm(a, X_TMP1, next_x, 1);
                }
                else {
                    a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, inner_step) + (size_t)d * 8U);
                    a_add(a, X_TMP1, next_x, X_TMP1);
                }
                a_str(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, inner_start) + (size_t)d * 8U);
                a_sub_imm(a, X_TMP0, X_TMP0, 1);
                a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, inner_len)   + (size_t)d * 8U);
            }
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = AJ_T_INT;
            stk[sp].iv_loop_id = (il->iv_local != 0xFF) ? (int8_t)(1 + lid) : -1;
            sreg[sp] = next_x;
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
            if (target_pc == start_pc) {
                if (sp != 0) return 0;
                if (a != NULL) a_b(a, LBL_LOOP_HEADER);
            }
            else {
                int tgt_lid = -1;
                for (int li = 0; li < jc->n_inner_loops; li++) {
                    if (jc->inner_loops[li].hdr_pc == target_pc) {
                        tgt_lid = li;
                        break;
                    }
                }
                if (tgt_lid < 0) return 0;
                const AJInnerLoop *til = &jc->inner_loops[tgt_lid];
                if (sp != (int)til->n_enclosing_fors) return 0;
                for (int k = 0; k < sp; k++) {
                    if (stk[k].type != AJ_T_VRANGE_IT ||
                        stk[k].inner_lid >= jc->n_inner_loops ||
                        jc->inner_loops[stk[k].inner_lid].depth != til->enclosing_for_depths[k])
                    {
                        return 0;
                    }
                }
                if (a != NULL) a_b(a, target_pc - start_pc);
            }
            reachable = 0;
            break;
        }

        default:
            return 0;
        }

        pc += sz;
    }

    #undef AJ_RECORD_FAULT
    #undef AJ_RECORD_LOCAL_STORE
    #undef AJ_RECORD_SLOT_STORE
    #undef AJ_RECORD_MEM_MUT

    if (a == NULL) {
        /* Atomicity invariant at EVERY loop depth: reject if a direct fault occurs
         * AFTER any list/buffer mutation (including inside a child loop). */
        if (first_mut[0] < max_fault[0]) return 0;
        for (int li = 0; li < jc->n_inner_loops; li++) {
            if (first_mut[1 + li] < max_fault[1 + li]) return 0;
        }

        /* Compute exact per-local / per-slot snapshot sets for outer loop (depth 0) */
        if (jc->has_mid_fault) {
            for (int i = 0; i < jc->nlocals; i++) {
                jc->local_snap[i] = (jc->local_written[i] && local_first_store[0][i] <= max_fault[0]) ? 1 : 0;
            }
            for (int i = 0; i < jc->nslots; i++) {
                jc->slots[i].snap_needed = (jc->slots[i].written && slot_first_store[0][i] <= max_fault[0]) ? 1 : 0;
            }
        }
        /* Compute exact per-local / per-slot snapshot sets for each inner loop */
        for (int li = 0; li < jc->n_inner_loops; li++) {
            AJInnerLoop *il = &jc->inner_loops[li];
            if (il->has_fault) {
                for (int i = 0; i < jc->nlocals; i++) {
                    il->local_snap[i] = (jc->local_written[i] && local_first_store[1 + li][i] <= max_fault[1 + li]) ? 1 : 0;
                }
                for (int i = 0; i < jc->nslots; i++) {
                    il->slot_snap[i] = (jc->slots[i].written && slot_first_store[1 + li][i] <= max_fault[1 + li]) ? 1 : 0;
                }
            }
        }

        aj_detect_outer_unroll(jc, code, start_pc, end_pc);
    }
    else {
        /* Outer exit stubs */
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

        /* Inner loop clean-header & rollback deopt stubs */
        if (jc->n_inner_loops > 0) {
            a_bind_special(a, LBL_DEOPT_INNER_HDR_COMMON);
            a_emit_store_pinned_to_ctx(a, jc);
            a_mov_imm64(a, 0, AJ_STATUS_DEOPT_INNER_HEADER);
            a_emit_loop_epilogue_ret(a);

            a_bind_special(a, LBL_DEOPT_INNER_ROLLBACK_COMMON);
            a_emit_store_pinned_to_ctx(a, jc);
            a_mov_imm64(a, 0, AJ_STATUS_DEOPT_INNER_ROLLBACK);
            a_emit_loop_epilogue_ret(a);

            for (int li = 0; li < jc->n_inner_loops; li++) {
                const AJInnerLoop *il = &jc->inner_loops[li];
                a_bind_special(a, LBL_INNER_HDR_DEOPT(li));
                a_mov_imm64(a, X_TMP0, il->hdr_pc);
                a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, exit_pc));
                a_mov_imm64(a, X_TMP0, li);
                a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, deopt_lid));
                a_b(a, LBL_DEOPT_INNER_HDR_COMMON);

                a_bind_special(a, LBL_INNER_ROLLBACK(li));
                if (il->is_for_range) {
                    int d = il->depth;
                    a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, inner_start) + (size_t)d * 8U);
                    a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, inner_step)  + (size_t)d * 8U);
                    a_sub(a, X_TMP0, X_TMP0, X_TMP1);
                    a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, inner_start) + (size_t)d * 8U);
                    a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, inner_len)   + (size_t)d * 8U);
                    a_add_imm(a, X_TMP0, X_TMP0, 1);
                    a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, inner_len)   + (size_t)d * 8U);
                }
                a_mov_imm64(a, X_TMP0, il->hdr_pc);
                a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, exit_pc));
                a_mov_imm64(a, X_TMP0, li);
                a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, deopt_lid));
                a_b(a, LBL_DEOPT_INNER_ROLLBACK_COMMON);
            }
        }
    }

    return 1;
}

static AngeloJitCode *
aj_compile_loop(PyThreadState *tstate, PyCodeObject *code, _PyInterpreterFrame *frame,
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

    uint8_t hop = target_instr->op.code;
    AJLoopKind lkind = AJ_LOOP_WHILE;
    int exhausted_pc = end_pc;
    uint8_t iter_elem_type = AJ_T_UNDEF;
    PyObject *live_outer_iter = NULL;

    if (hop == FOR_ITER_RANGE || hop == FOR_ITER) {
        PyObject *it = stack_pointer[-1];
        if (hop == FOR_ITER_RANGE || (it != NULL && Py_TYPE(it) == &PyRangeIter_Type)) {
            if (start_pc > 0 && base[start_pc - 1].op.code == EXTENDED_ARG) return NULL;
            if (it == NULL || Py_TYPE(it) != &PyRangeIter_Type) return NULL;
            int for_end = start_pc + 2 + (int)target_instr->op.arg;
            if (for_end + 2 > code_len ||
                base[for_end].op.code != END_FOR ||
                base[for_end + 1].op.code != POP_TOP)
                return NULL;
            lkind = AJ_LOOP_RANGE;
            end_pc = for_end;
            exhausted_pc = for_end + 2;
            live_outer_iter = it;
        }
        else {
            return NULL;
        }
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
    else if (hop == FOR_ITER_GEN) {
        return NULL;
    }
    else {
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

    if (end_pc - start_pc >= AJ_MAX_BC_LEN) return NULL;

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
    jc->outer_iv_local = 0xFF;
    jc->hoist_pyfloat_reg = -1;
    jc->hoist_pylong_reg = -1;
    for (int i = 0; i < AJ_MAX_LOCALS; i++) jc->local_reg[i] = -1;

    if (!aj_prescan_inner_loops(jc, code, start_pc, end_pc)) {
        PyMem_RawFree(jc);
        return NULL;
    }

    /* Seed known local types from live frame values */
    for (int i = 0; i < jc->nlocals; i++) {
        PyObject *obj = frame->localsplus[i];
        if (obj == NULL || PyCell_Check(obj)) continue;
        int64_t iv;
        uint8_t bfmt = AJ_BUF_NONE;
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
        else if (aj_probe_buffer_info(tstate, obj, &bfmt, NULL)) {
            jc->local_types[i] = AJ_T_BUFFER;
        }
        else if (PyModule_CheckExact(obj) && ((PyModuleObject *)obj)->md_dict != NULL &&
                 PyDict_CheckExact(((PyModuleObject *)obj)->md_dict))
        {
            jc->local_types[i] = AJ_T_MODULE;
        }
        else if (aj_classify_intrinsic(tstate, obj) != AJ_INT_NONE) {
            jc->local_types[i] = AJ_T_INTRINSIC;
        }
        else if (PyFunction_Check(obj)) {
            jc->local_types[i] = AJ_T_PYFUNC;
        }
        else if (Py_TYPE(obj)->tp_dictoffset == 0 && Py_TYPE(obj)->tp_version_tag != 0) {
            jc->local_types[i] = AJ_T_SLOT_OBJ;
        }
    }

    /* Heap-allocate CFG merge scratch (avoids ~290 KiB stack frames on small worker threads) */
    AJLoopMergeScratch *ms = (AJLoopMergeScratch *)PyMem_RawMalloc(sizeof(AJLoopMergeScratch));
    if (ms == NULL) {
        PyMem_RawFree(jc);
        return NULL;
    }

    /* Pass 0: analyze, infer types, BCE, inner loops, and unroll eligibility */
    if (!aj_compile_loop_pass(jc, tstate, code, frame, start_pc, end_pc, live_outer_iter, NULL, ms)) {
        PyMem_RawFree(ms);
        PyMem_RawFree(jc);
        return NULL;
    }

    aj_allocate_pins(jc);

    /* Pass 1: emit ARM64 */
    Arm64Asm *a = (Arm64Asm *)PyMem_RawMalloc(sizeof(Arm64Asm));
    if (a == NULL) {
        PyMem_RawFree(ms);
        PyMem_RawFree(jc);
        return NULL;
    }
    a_init(a);
    int ok = aj_compile_loop_pass(jc, tstate, code, frame, start_pc, end_pc, NULL, a, ms);
    PyMem_RawFree(ms);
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
    Arm64Asm *a, /* NULL on pass 0 */
    AJFuncMergeScratch *ms)
{
    int code_len = (int)Py_SIZE(code);
    if (code_len <= 0 || code_len >= AJ_MAX_BC_LEN) return 0;
    _Py_CODEUNIT *bc = _PyCode_CODE(code);

    int        *seen_sp = ms->seen_sp;
    AJStackVal (*merge_stk)[AJ_MAX_STACK] = ms->merge_stk;
    int        (*merge_sreg)[AJ_MAX_STACK] = ms->merge_sreg;
    uint32_t   *merge_def = ms->merge_def;
    int        *pc_sp = ms->pc_sp;
    uint32_t   *pc_def = ms->pc_def;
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

    AJFuncMergeScratch *ms = (AJFuncMergeScratch *)PyMem_RawMalloc(sizeof(AJFuncMergeScratch));
    if (ms == NULL) {
        PyMem_RawFree(jc);
        return NULL;
    }

    if (!aj_compile_func_pass(jc, code, frame, NULL, ms)) {
        PyMem_RawFree(ms);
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
            PyMem_RawFree(ms);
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
                PyMem_RawFree(ms);
                PyMem_RawFree(jc);
                return NULL;
            }
        }
    }

    Arm64Asm *a = (Arm64Asm *)PyMem_RawMalloc(sizeof(Arm64Asm));
    if (a == NULL) {
        PyMem_RawFree(ms);
        PyMem_RawFree(jc);
        return NULL;
    }
    a_init(a);
    int ok = aj_compile_func_pass(jc, code, frame, a, ms);
    PyMem_RawFree(ms);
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
        jc = aj_compile_loop(tstate, code, frame, jump_instr, target_instr, *stack_pointer_ptr);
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

    /* Pin jc lifetime across ALL validation, execution, and writeback (prevents UAF).
     * NOTE: From this point onward, NEVER `return` directly — always exit via
     *       `done:`, `bail_no_miss:`, or `guard_miss:`! */
    jc->in_use++;

    /* Track acquired PEP 3118 buffer views so EVERY exit path releases all of them! */
    Py_buffer views[AJ_MAX_CONTAINERS];
    int view_acquired[AJ_MAX_CONTAINERS];
    memset(view_acquired, 0, sizeof(view_acquired));
    #define AJ_RELEASE_ALL_VIEWS() do { \
        for (int _vi = 0; _vi < jc->nconts; _vi++) { \
            if (view_acquired[_vi]) { \
                PyBuffer_Release(&views[_vi]); \
                view_acquired[_vi] = 0; \
            } \
        } \
    } while (0)

    /* Match Python/bytecodes.c: if loop inlines Python leaf calls, ensure at least
     * one Python recursion frame remains so RecursionError is never skipped! */
    if (jc->nguards > 0 && tstate->py_recursion_remaining <= 1) {
        goto bail_no_miss;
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
    ctx.deopt_lid = -1;

    PyObject **sp = *stack_pointer_ptr;
    _PyRangeIterObject *rit = NULL;
    _PyListIterObject *lit = NULL;
    _PyTupleIterObject *tit = NULL;

    if (jc->loop_kind == AJ_LOOP_RANGE) {
        PyObject *it = sp[-1];
        if (it == NULL || Py_TYPE(it) != &PyRangeIter_Type) goto guard_miss;
        rit = (_PyRangeIterObject *)it;
        if (rit->len <= 0) goto bail_no_miss;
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
        if (lit->it_index < 0 || lit->it_index >= len) goto bail_no_miss;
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
        if (tit->it_index < 0 || tit->it_index >= len) goto bail_no_miss;
        ctx.range_start = (int64_t)tit->it_index;
        ctx.range_step  = (int64_t)(uintptr_t)tit->it_seq->ob_item;
        ctx.range_len   = (int64_t)(len - tit->it_index);
        ctx.snap_range_start = ctx.range_start;
        ctx.snap_range_len   = ctx.range_len;
    }

    /* Validate local object guards (local AJ_T_MODULE / AJ_T_INTRINSIC) */
    for (int i = 0; i < jc->nlocal_obj_guards; i++) {
        const AJLocalObjGuard *lg = &jc->local_obj_guards[i];
        PyObject *lo = frame->localsplus[lg->local_idx];
        if (lo == NULL || lo != lg->expected_obj) {
            goto guard_miss;
        }
    }

    /* Validate & unbox closure cells (LOAD_DEREF) */
    PyObject *live_derefs[AJ_MAX_DEREFS];
    for (int i = 0; i < jc->nderefs; i++) {
        const AJDerefSpec *ds = &jc->derefs[i];
        PyObject *cell = frame->localsplus[ds->cell_idx];
        if (cell == NULL || !PyCell_Check(cell)) goto guard_miss;
        PyObject *val = PyCell_GET(cell);
        if (val == NULL) goto guard_miss;
        live_derefs[i] = val;
        if (ds->val_type == AJ_T_FLOAT) {
            if (!aj_unbox_f64(val, &ctx.derefs_f64[i])) goto guard_miss;
        }
        else if (ds->val_type == AJ_T_INT) {
            if (!aj_unbox_i64(val, &ctx.derefs_i64[i])) goto guard_miss;
        }
        else if (ds->val_type == AJ_T_BOOL) {
            if (!PyBool_Check(val)) goto guard_miss;
            ctx.derefs_i64[i] = (val == Py_True) ? 1 : 0;
        }
        else if (ds->val_type == AJ_T_MODULE || ds->val_type == AJ_T_INTRINSIC) {
            if (val != ds->expected_obj) goto guard_miss;
        }
        else if (ds->val_type == AJ_T_PYFUNC) {
            if (val != ds->expected_obj || !PyFunction_Check(val)) goto guard_miss;
            const AJMethodGuard *mg = &jc->guards[ds->guard_idx];
            PyFunctionObject *fn = (PyFunctionObject *)val;
            if (fn->func_version != mg->func_version) goto guard_miss;
            if (mg->uses_caller_globals &&
                (fn->func_globals != frame->f_globals || fn->func_builtins != frame->f_builtins))
            {
                goto guard_miss;
            }
            PyCodeObject *cco = (PyCodeObject *)PyFunction_GET_CODE(fn);
            if (cco == NULL || cco->_co_monitoring != NULL) goto bail_no_miss;
        }
    }

    /* Validate local-sourced plain PyFunction guards BEFORE globals (ensures callee co_names alive!) */
    for (int i = 0; i < jc->nguards; i++) {
        const AJMethodGuard *mg = &jc->guards[i];
        if (!mg->is_plain_func) {
            PyObject *obj = frame->localsplus[mg->self_local];
            if (obj == NULL || Py_TYPE(obj)->tp_version_tag != mg->tp_version_tag) {
                goto guard_miss;
            }
            if (mg->callee_func->func_version != mg->func_version) {
                goto guard_miss;
            }
            if (mg->uses_caller_globals &&
                (mg->callee_func->func_globals != frame->f_globals ||
                 mg->callee_func->func_builtins != frame->f_builtins))
            {
                goto guard_miss;
            }
            PyCodeObject *cco = (PyCodeObject *)PyFunction_GET_CODE(mg->callee_func);
            if (cco == NULL || cco->_co_monitoring != NULL) {
                goto bail_no_miss;
            }
        }
        else if (mg->src_kind == AJ_SRC_LOCAL) {
            PyObject *fo = frame->localsplus[mg->src_idx];
            if (fo == NULL || fo != (PyObject *)mg->callee_func || !PyFunction_Check(fo)) {
                goto guard_miss;
            }
            PyFunctionObject *fn = (PyFunctionObject *)fo;
            if (fn->func_version != mg->func_version) goto guard_miss;
            if (mg->uses_caller_globals &&
                (fn->func_globals != frame->f_globals || fn->func_builtins != frame->f_builtins))
            {
                goto guard_miss;
            }
            PyCodeObject *cco = (PyCodeObject *)PyFunction_GET_CODE(fn);
            if (cco == NULL || cco->_co_monitoring != NULL) goto bail_no_miss;
        }
    }

    /* Validate & unbox globals, builtins, and module attributes in exact registration order!
     * Pure-C exact-unicode lookups ONLY — NEVER runs Python __eq__/__hash__! */
    PyObject *live_globals[AJ_MAX_GLOBALS];
    if (jc->nglobals > 0) {
        PyDictObject *gdict = (PyDictObject *)frame->f_globals;
        PyDictObject *bdict = (PyDictObject *)frame->f_builtins;
        if (gdict == NULL || !PyDict_CheckExact(gdict) ||
            gdict->ma_values != NULL || !DK_IS_UNICODE(gdict->ma_keys))
        {
            goto guard_miss;
        }
        int bdict_uni = (bdict != NULL && PyDict_CheckExact(bdict) &&
                         bdict->ma_values == NULL && DK_IS_UNICODE(bdict->ma_keys));
        int gver_ok = (jc->globals_dk_version != 0 &&
                       gdict->ma_keys->dk_version == jc->globals_dk_version);
        int bver_ok = (bdict_uni && jc->builtins_dk_version != 0 &&
                       bdict->ma_keys->dk_version == jc->builtins_dk_version);

        for (int i = 0; i < jc->nglobals; i++) {
            const AJGlobalSpec *gs = &jc->globals[i];
            PyObject *val = NULL;
            if (gs->kind == AJ_G_MODULE) {
                if (gver_ok && gs->entry_idx < gdict->ma_keys->dk_nentries) {
                    PyDictUnicodeEntry *ep = &DK_UNICODE_ENTRIES(gdict->ma_keys)[gs->entry_idx];
                    if (ep->me_key == gs->name) val = ep->me_value;
                }
                if (val == NULL) {
                    if (!aj_dict_lookup_exact_unicode(gdict, gs->name, &val) || val == NULL) {
                        goto guard_miss;
                    }
                }
            }
            else if (gs->kind == AJ_G_BUILTIN) {
                if (gver_ok && bver_ok && gs->entry_idx < bdict->ma_keys->dk_nentries) {
                    PyDictUnicodeEntry *ep = &DK_UNICODE_ENTRIES(bdict->ma_keys)[gs->entry_idx];
                    if (ep->me_key == gs->name) val = ep->me_value;
                }
                if (val == NULL) {
                    if (!bdict_uni) goto guard_miss;
                    PyObject *shadow = NULL;
                    if (!aj_dict_lookup_exact_unicode(gdict, gs->name, &shadow) || shadow != NULL) {
                        goto guard_miss;
                    }
                    if (!aj_dict_lookup_exact_unicode(bdict, gs->name, &val) || val == NULL) {
                        goto guard_miss;
                    }
                }
            }
            else { /* AJ_G_MOD_ATTR */
                PyObject *mod = NULL;
                if (gs->parent_src == AJ_SRC_LOCAL) mod = frame->localsplus[gs->parent_idx];
                else if (gs->parent_src == AJ_SRC_DEREF) mod = live_derefs[gs->parent_idx];
                else if (gs->parent_src == AJ_SRC_GLOBAL && gs->parent_idx < i) mod = live_globals[gs->parent_idx];
                if (mod == NULL || !PyModule_CheckExact(mod)) goto guard_miss;
                PyDictObject *mdict = (PyDictObject *)((PyModuleObject *)mod)->md_dict;
                if (mdict == NULL || !PyDict_CheckExact(mdict) ||
                    mdict->ma_values != NULL || !DK_IS_UNICODE(mdict->ma_keys))
                {
                    goto guard_miss;
                }
                if (gs->mod_dk_version >= 2 &&
                    mdict->ma_keys->dk_version == gs->mod_dk_version &&
                    gs->entry_idx < mdict->ma_keys->dk_nentries)
                {
                    PyDictUnicodeEntry *ep = &DK_UNICODE_ENTRIES(mdict->ma_keys)[gs->entry_idx];
                    if (ep->me_key == gs->name) val = ep->me_value;
                }
                if (val == NULL) {
                    if (!aj_dict_lookup_exact_unicode(mdict, gs->name, &val) || val == NULL) {
                        goto guard_miss;
                    }
                }
            }

            live_globals[i] = val;
            if (gs->val_type == AJ_T_FLOAT) {
                if (!aj_unbox_f64(val, &ctx.globals_f64[i])) goto guard_miss;
            }
            else if (gs->val_type == AJ_T_INT) {
                if (!aj_unbox_i64(val, &ctx.globals_i64[i])) goto guard_miss;
            }
            else if (gs->val_type == AJ_T_BOOL) {
                if (!PyBool_Check(val)) goto guard_miss;
                ctx.globals_i64[i] = (val == Py_True) ? 1 : 0;
            }
            else if (gs->val_type == AJ_T_MODULE || gs->val_type == AJ_T_INTRINSIC) {
                if (val != gs->expected_obj) goto guard_miss;
            }
            else if (gs->val_type == AJ_T_PYFUNC) {
                if (val != gs->expected_obj || !PyFunction_Check(val)) goto guard_miss;
                const AJMethodGuard *mg = &jc->guards[gs->guard_idx];
                PyFunctionObject *fn = (PyFunctionObject *)val;
                if (fn->func_version != mg->func_version) goto guard_miss;
                if (mg->uses_caller_globals &&
                    (fn->func_globals != frame->f_globals || fn->func_builtins != frame->f_builtins))
                {
                    goto guard_miss;
                }
                PyCodeObject *cco = (PyCodeObject *)PyFunction_GET_CODE(fn);
                if (cco == NULL || cco->_co_monitoring != NULL) goto bail_no_miss;
            }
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

    /* Unbox ALL active (read OR written) locals & record initial values (for unchanged-skip!) */
    int64_t orig_i64[AJ_MAX_LOCALS];
    double  orig_f64[AJ_MAX_LOCALS];
    for (int i = 0; i < jc->nlocals; i++) {
        if (!jc->local_read[i] && !jc->local_written[i]) continue;
        uint8_t lt = jc->local_types[i];
        PyObject *obj = frame->localsplus[i];
        if (lt == AJ_T_FLOAT) {
            if (!aj_unbox_f64(obj, &ctx.locals_f64[i])) goto guard_miss;
            orig_f64[i] = ctx.locals_f64[i];
            for (int d = 0; d < AJ_MAX_NEST_DEPTH; d++) ctx.snap_f64[d][i] = ctx.locals_f64[i];
        }
        else if (lt == AJ_T_INT) {
            if (!aj_unbox_i64(obj, &ctx.locals_i64[i])) goto guard_miss;
            orig_i64[i] = ctx.locals_i64[i];
            for (int d = 0; d < AJ_MAX_NEST_DEPTH; d++) ctx.snap_i64[d][i] = ctx.locals_i64[i];
        }
        else if (lt == AJ_T_BOOL) {
            if (obj == NULL || !PyBool_Check(obj)) goto guard_miss;
            ctx.locals_i64[i] = (obj == Py_True) ? 1 : 0;
            orig_i64[i] = ctx.locals_i64[i];
            for (int d = 0; d < AJ_MAX_NEST_DEPTH; d++) ctx.snap_i64[d][i] = ctx.locals_i64[i];
        }
    }

    /* Unbox promoted __slots__ fields & record initial values */
    int64_t orig_si64[AJ_MAX_SLOTS];
    double  orig_sf64[AJ_MAX_SLOTS];
    for (int i = 0; i < jc->nslots; i++) {
        PyObject *obj = frame->localsplus[jc->slots[i].local_idx];
        PyObject *sv = *(PyObject **)((char *)obj + jc->slots[i].slot_offset);
        if (jc->slots[i].val_type == AJ_T_FLOAT) {
            if (!aj_unbox_f64(sv, &ctx.slots_f64[i])) goto guard_miss;
            orig_sf64[i] = ctx.slots_f64[i];
            for (int d = 0; d < AJ_MAX_NEST_DEPTH; d++) ctx.snap_sf64[d][i] = ctx.slots_f64[i];
        }
        else {
            if (!aj_unbox_i64(sv, &ctx.slots_i64[i])) goto guard_miss;
            orig_si64[i] = ctx.slots_i64[i];
            for (int d = 0; d < AJ_MAX_NEST_DEPTH; d++) ctx.snap_si64[d][i] = ctx.slots_i64[i];
        }
    }

    /* Unbox & acquire containers (lists, tuples, and PEP 3118 raw buffers). */
    for (int i = 0; i < jc->nconts; i++) {
        const AJContSpec *cs = &jc->conts[i];
        PyObject *cobj = NULL;
        if (cs->src_kind == AJ_SRC_LOCAL) cobj = frame->localsplus[cs->src_idx];
        else if (cs->src_kind == AJ_SRC_DEREF) cobj = live_derefs[cs->src_idx];
        else if (cs->src_kind == AJ_SRC_GLOBAL) cobj = live_globals[cs->src_idx];

        if (cs->kind == AJ_T_LIST) {
            if (cobj == NULL || !PyList_CheckExact(cobj)) goto guard_miss;
            ctx.cont_items[i] = (void *)((PyListObject *)cobj)->ob_item;
            ctx.cont_len[i]   = (int64_t)PyList_GET_SIZE(cobj);
        }
        else if (cs->kind == AJ_T_TUPLE) {
            if (cobj == NULL || !PyTuple_CheckExact(cobj)) goto guard_miss;
            ctx.cont_items[i] = (void *)((PyTupleObject *)cobj)->ob_item;
            ctx.cont_len[i]   = (int64_t)PyTuple_GET_SIZE(cobj);
        }
        else if (cs->kind == AJ_T_BUFFER) {
            uint8_t bfmt = AJ_BUF_NONE;
            if (!aj_acquire_buffer(tstate, cobj, cs->buf_type, cs->buf_tp_version,
                                   cs->written, &views[i], &bfmt))
            {
                goto guard_miss;
            }
            view_acquired[i] = 1;
            if (bfmt != cs->buf_fmt) {
                goto guard_miss;
            }
            ctx.cont_items[i] = views[i].buf;
            ctx.cont_len[i]   = (int64_t)views[i].shape[0];
        }
        else {
            goto guard_miss;
        }
    }

    /* Outer loop-invariant BCE verification (proven once before entering native code!) */
    if (jc->outer_bce_cont_mask != 0) {
        if (jc->loop_kind != AJ_LOOP_RANGE || ctx.range_len <= 0) goto guard_miss;
        int64_t last = (int64_t)((__int128)ctx.range_start +
                                 (__int128)(ctx.range_len - 1) * (__int128)ctx.range_step);
        int64_t min_i = (ctx.range_step >= 0) ? ctx.range_start : last;
        int64_t max_i = (ctx.range_step >= 0) ? last : ctx.range_start;
        if (min_i < 0) goto guard_miss;
        for (int ci = 0; ci < jc->nconts; ci++) {
            if ((jc->outer_bce_cont_mask & (1U << ci)) != 0) {
                if (max_i >= ctx.cont_len[ci]) goto guard_miss;
            }
        }
    }

    /* Pre-declare writeback box arrays.
     * If the loop mutates any list/buffer (STORE_SUBSCR), pre-allocate worst-case
     * writeback boxes & inner range iterators BEFORE entering native code so that
     * writeback after side effects is 100% infallible (zero OOM inconsistency)! */
    int ret_code = 0;
    PyObject *new_locals[AJ_MAX_LOCALS];
    PyObject *new_slots[AJ_MAX_SLOTS];
    _PyRangeIterObject *new_iters[AJ_MAX_NEST_DEPTH];
    uint8_t local_skip[AJ_MAX_LOCALS];
    uint8_t slot_skip[AJ_MAX_SLOTS];
    int64_t wb_li64[AJ_MAX_LOCALS];
    double  wb_lf64[AJ_MAX_LOCALS];
    int64_t wb_si64[AJ_MAX_SLOTS];
    double  wb_sf64[AJ_MAX_SLOTS];
    memset(new_locals, 0, sizeof(new_locals));
    memset(new_slots, 0, sizeof(new_slots));
    memset(new_iters, 0, sizeof(new_iters));
    memset(local_skip, 0, sizeof(local_skip));
    memset(slot_skip, 0, sizeof(slot_skip));
    int n_new_iters = 0;

    int any_cont_written = 0;
    for (int i = 0; i < jc->nconts; i++) {
        if (jc->conts[i].written) {
            any_cont_written = 1;
            break;
        }
    }
    if (any_cont_written) {
        for (int i = 0; i < jc->nlocals; i++) {
            if (!jc->local_written[i]) continue;
            uint8_t lt = jc->local_types[i];
            PyObject *cur = frame->localsplus[i];
            if (lt == AJ_T_FLOAT) {
                if (!(cur != NULL && PyFloat_CheckExact(cur) &&
                      !_Py_IsImmortal(cur) && Py_REFCNT(cur) == 1))
                {
                    new_locals[i] = PyFloat_FromDouble(0.0);
                    if (new_locals[i] == NULL) goto prealloc_bail;
                }
            }
            else if (lt == AJ_T_INT) {
                new_locals[i] = (PyObject *)_PyLong_New(AJ_MAX_I64_DIGITS);
                if (new_locals[i] == NULL) goto prealloc_bail;
            }
        }
        for (int i = 0; i < jc->nslots; i++) {
            if (!jc->slots[i].written) continue;
            PyObject *obj = frame->localsplus[jc->slots[i].local_idx];
            PyObject *cur_sv = *(PyObject **)((char *)obj + jc->slots[i].slot_offset);
            if (jc->slots[i].val_type == AJ_T_FLOAT) {
                if (!(cur_sv != NULL && PyFloat_CheckExact(cur_sv) &&
                      !_Py_IsImmortal(cur_sv) && Py_REFCNT(cur_sv) == 1))
                {
                    new_slots[i] = PyFloat_FromDouble(0.0);
                    if (new_slots[i] == NULL) goto prealloc_bail;
                }
            }
            else {
                new_slots[i] = (PyObject *)_PyLong_New(AJ_MAX_I64_DIGITS);
                if (new_slots[i] == NULL) goto prealloc_bail;
            }
        }
        int max_encl = 0;
        for (int li = 0; li < jc->n_inner_loops; li++) {
            if ((int)jc->inner_loops[li].n_enclosing_fors > max_encl) {
                max_encl = (int)jc->inner_loops[li].n_enclosing_fors;
            }
        }
        for (int k = 0; k < max_encl; k++) {
            _PyRangeIterObject *nit = PyObject_New(_PyRangeIterObject, &PyRangeIter_Type);
            if (nit == NULL) goto prealloc_bail;
            nit->start = 0;
            nit->step = 1;
            nit->len = 0;
            new_iters[n_new_iters++] = nit;
        }
    }

    /* Execute native ARM64 loop! */
    jc->miss_count = 0;
    g_stat_loop_entries++;
    int64_t status = jc->entry(&ctx);

    /* ALWAYS release all PEP 3118 buffer views immediately upon native loop exit
     * (normal completion, break, deopt, or before any possible OOM during writeback)! */
    AJ_RELEASE_ALL_VIEWS();

    const int is_inner_deopt = (status == AJ_STATUS_DEOPT_INNER_HEADER ||
                                status == AJ_STATUS_DEOPT_INNER_ROLLBACK);
    const AJInnerLoop *deopt_il = NULL;
    if (is_inner_deopt) {
        int lid = (int)ctx.deopt_lid;
        if (lid >= 0 && lid < jc->n_inner_loops) {
            deopt_il = &jc->inner_loops[lid];
        }
    }
    const int use_outer_snap = (status == AJ_STATUS_DEOPT_ROLLBACK);
    const int use_inner_snap = (status == AJ_STATUS_DEOPT_INNER_ROLLBACK && deopt_il != NULL);
    const int snap_depth = use_inner_snap ? (int)deopt_il->depth : 0;

    if (status == AJ_STATUS_DEOPT_HEADER || status == AJ_STATUS_DEOPT_ROLLBACK || is_inner_deopt) {
        g_stat_deopts++;
    }

    /* Atomic two-phase writeback:
     *   - When any_cont_written: fills pre-allocated boxes (0 allocations -> 100% infallible!).
     *   - When !any_cont_written: allocates needed boxes before mutating frame/iter (OOM-safe!).
     *   - Skips unchanged locals/slots (bit-exact for float) to preserve `is` identity! */
    for (int i = 0; i < jc->nlocals; i++) {
        if (!jc->local_written[i]) continue;
        int snap = (use_outer_snap && jc->local_snap[i]) ||
                   (use_inner_snap && deopt_il->local_snap[i]);
        uint8_t lt = jc->local_types[i];
        if (lt == AJ_T_FLOAT) {
            double v = snap ? ctx.snap_f64[snap_depth][i] : ctx.locals_f64[i];
            wb_lf64[i] = v;
            if (memcmp(&v, &orig_f64[i], sizeof(double)) == 0) {
                local_skip[i] = 1;
                Py_CLEAR(new_locals[i]);
                continue;
            }
            if (any_cont_written) {
                if (new_locals[i] != NULL) {
                    ((PyFloatObject *)new_locals[i])->ob_fval = v;
                }
            }
            else if (aj_prepare_store_f64(frame->localsplus[i], v, &new_locals[i]) < 0) {
                goto oom_cleanup;
            }
        }
        else if (lt == AJ_T_INT) {
            int64_t v = snap ? ctx.snap_i64[snap_depth][i] : ctx.locals_i64[i];
            wb_li64[i] = v;
            if (v == orig_i64[i]) {
                local_skip[i] = 1;
                Py_CLEAR(new_locals[i]);
                continue;
            }
            if (any_cont_written) {
                if (_PY_IS_SMALL_INT(v)) {
                    Py_CLEAR(new_locals[i]);
                }
                else {
                    aj_fill_preboxed_i64((PyLongObject *)new_locals[i], v);
                }
            }
            else if (aj_prepare_store_i64(frame->localsplus[i], v, &new_locals[i]) < 0) {
                goto oom_cleanup;
            }
        }
        else if (lt == AJ_T_BOOL) {
            int64_t v = (snap ? ctx.snap_i64[snap_depth][i] : ctx.locals_i64[i]) != 0 ? 1 : 0;
            wb_li64[i] = v;
            if (v == orig_i64[i]) {
                local_skip[i] = 1;
                continue;
            }
        }
    }

    for (int i = 0; i < jc->nslots; i++) {
        if (!jc->slots[i].written) continue;
        int snap = (use_outer_snap && jc->slots[i].snap_needed) ||
                   (use_inner_snap && deopt_il->slot_snap[i]);
        PyObject *obj = frame->localsplus[jc->slots[i].local_idx];
        PyObject *cur_sv = *(PyObject **)((char *)obj + jc->slots[i].slot_offset);
        if (jc->slots[i].val_type == AJ_T_FLOAT) {
            double v = snap ? ctx.snap_sf64[snap_depth][i] : ctx.slots_f64[i];
            wb_sf64[i] = v;
            if (memcmp(&v, &orig_sf64[i], sizeof(double)) == 0) {
                slot_skip[i] = 1;
                Py_CLEAR(new_slots[i]);
                continue;
            }
            if (any_cont_written) {
                if (new_slots[i] != NULL) {
                    ((PyFloatObject *)new_slots[i])->ob_fval = v;
                }
            }
            else if (aj_prepare_store_f64(cur_sv, v, &new_slots[i]) < 0) {
                goto oom_cleanup;
            }
        }
        else {
            int64_t v = snap ? ctx.snap_si64[snap_depth][i] : ctx.slots_i64[i];
            wb_si64[i] = v;
            if (v == orig_si64[i]) {
                slot_skip[i] = 1;
                Py_CLEAR(new_slots[i]);
                continue;
            }
            if (any_cont_written) {
                if (_PY_IS_SMALL_INT(v)) {
                    Py_CLEAR(new_slots[i]);
                }
                else {
                    aj_fill_preboxed_i64((PyLongObject *)new_slots[i], v);
                }
            }
            else if (aj_prepare_store_i64(cur_sv, v, &new_slots[i]) < 0) {
                goto oom_cleanup;
            }
        }
    }

    if (is_inner_deopt && deopt_il != NULL) {
        int need_iters = (int)deopt_il->n_enclosing_fors;
        if (any_cont_written) {
            for (int k = 0; k < need_iters; k++) {
                int d = (int)deopt_il->enclosing_for_depths[k];
                new_iters[k]->start = (long)ctx.inner_start[d];
                new_iters[k]->step  = (long)ctx.inner_step[d];
                new_iters[k]->len   = (long)ctx.inner_len[d];
            }
            for (int k = need_iters; k < n_new_iters; k++) {
                Py_DECREF(new_iters[k]);
                new_iters[k] = NULL;
            }
            n_new_iters = need_iters;
        }
        else {
            for (int k = 0; k < need_iters; k++) {
                int d = (int)deopt_il->enclosing_for_depths[k];
                _PyRangeIterObject *nit = PyObject_New(_PyRangeIterObject, &PyRangeIter_Type);
                if (nit == NULL) {
                    goto oom_cleanup;
                }
                nit->start = (long)ctx.inner_start[d];
                nit->step  = (long)ctx.inner_step[d];
                nit->len   = (long)ctx.inner_len[d];
                new_iters[n_new_iters++] = nit;
            }
        }
    }
    else if (n_new_iters > 0) {
        for (int k = 0; k < n_new_iters; k++) {
            Py_DECREF(new_iters[k]);
            new_iters[k] = NULL;
        }
        n_new_iters = 0;
    }

    /* Phase 2: ALL allocations succeeded -> commit atomically & infallibly! */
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

    for (int i = 0; i < jc->nlocals; i++) {
        if (!jc->local_written[i] || local_skip[i]) continue;
        uint8_t lt = jc->local_types[i];
        if (lt == AJ_T_FLOAT) {
            aj_commit_store_f64(&frame->localsplus[i], wb_lf64[i], new_locals[i]);
        }
        else if (lt == AJ_T_INT) {
            aj_commit_store_i64(&frame->localsplus[i], wb_li64[i], new_locals[i]);
        }
        else if (lt == AJ_T_BOOL) {
            PyObject *b = PyBool_FromLong((long)(wb_li64[i] != 0));
            Py_XSETREF(frame->localsplus[i], b);
        }
    }

    for (int i = 0; i < jc->nslots; i++) {
        if (!jc->slots[i].written || slot_skip[i]) continue;
        PyObject *obj = frame->localsplus[jc->slots[i].local_idx];
        PyObject **slot_ptr = (PyObject **)((char *)obj + jc->slots[i].slot_offset);
        if (jc->slots[i].val_type == AJ_T_FLOAT) {
            aj_commit_store_f64(slot_ptr, wb_sf64[i], new_slots[i]);
        }
        else {
            aj_commit_store_i64(slot_ptr, wb_si64[i], new_slots[i]);
        }
    }

    if (is_inner_deopt && deopt_il != NULL) {
        for (int k = 0; k < n_new_iters; k++) {
            *((*stack_pointer_ptr)++) = (PyObject *)new_iters[k];
        }
        *next_instr_out = _PyCode_CODE(code) + (int)ctx.exit_pc;
        ret_code = 1;
        goto done;
    }

    /* Finalize exhausted outer iterator & compute next_instr */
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

    /* Deopt: resume cleanly in CPython interpreter at outer loop header */
    *next_instr_out = target_instr;
    ret_code = 0;
    goto done;

prealloc_bail:
    /* Pre-entry allocation failed BEFORE native execution: clear MemoryError and fall
     * back cleanly to CPython interpreter (avoids spurious JIT-only OOM!). */
    PyErr_Clear();
    AJ_RELEASE_ALL_VIEWS();
    for (int i = 0; i < jc->nlocals; i++) Py_XDECREF(new_locals[i]);
    for (int i = 0; i < jc->nslots; i++) Py_XDECREF(new_slots[i]);
    for (int k = 0; k < n_new_iters; k++) Py_XDECREF(new_iters[k]);
    ret_code = 0;
    goto done;

oom_cleanup:
    AJ_RELEASE_ALL_VIEWS();
    for (int i = 0; i < jc->nlocals; i++) Py_XDECREF(new_locals[i]);
    for (int i = 0; i < jc->nslots; i++) Py_XDECREF(new_slots[i]);
    for (int k = 0; k < n_new_iters; k++) Py_XDECREF(new_iters[k]);
    ret_code = -1;

done:
    if (--jc->in_use == 0 && jc->pending_free) {
        PyMem_RawFree(jc);
    }
    #undef AJ_RELEASE_ALL_VIEWS
    return ret_code;

bail_no_miss:
    for (int _vi = 0; _vi < jc->nconts; _vi++) {
        if (view_acquired[_vi]) {
            PyBuffer_Release(&views[_vi]);
            view_acquired[_vi] = 0;
        }
    }
    if (--jc->in_use == 0 && jc->pending_free) {
        PyMem_RawFree(jc);
    }
    return 0;

guard_miss:
    for (int _vi = 0; _vi < jc->nconts; _vi++) {
        if (view_acquired[_vi]) {
            PyBuffer_Release(&views[_vi]);
            view_acquired[_vi] = 0;
        }
    }
    if (++jc->miss_count >= 64) {
        jump_instr[1].cache = AJ_LOOP_BLACKLIST;
    }
    if (--jc->in_use == 0 && jc->pending_free) {
        PyMem_RawFree(jc);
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
            if (!aj_dict_lookup_exact_unicode(gdict, jc->self_ref_name, &gval)) {
                return 0;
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
