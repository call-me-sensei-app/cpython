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
#elif defined(__linux__)
#  include <pthread.h>
#  include <unistd.h>
#  include <sys/syscall.h>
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
#define AJ_MAX_INSNS      12288
#define AJ_MAX_PATCHES     1024
#define AJ_MAX_LITS          64
#define AJ_SLAB_SIZE       (256U * 1024U)
#define AJ_LINUX_SLAB_SIZE (1024U * 1024U)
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
#define AJ_FUNC_BLACKLIST     ((void *)(uintptr_t)1)
#define AJ_IS_WARMUP_TAG(p)   (((uintptr_t)(p) & 3U) == 2U)
#define AJ_MAKE_WARMUP_TAG(n) ((void *)(((uintptr_t)(n) << 2) | 2U))
#define AJ_WARMUP_COUNT(p)    ((uintptr_t)(p) >> 2)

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
    AJ_INT_FLOAT      = 12,
    AJ_INT_INT        = 13,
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
    AJ_LOOP_WHILE     = 0,
    AJ_LOOP_RANGE     = 1,
    AJ_LOOP_LIST      = 2,
    AJ_LOOP_TUPLE     = 3,
    AJ_LOOP_SEQBUF    = 4, /* bytes / bytearray / array.array iterator */
    AJ_LOOP_ENUMERATE = 5, /* enumerate(seq[, start]) + UNPACK_SEQUENCE 2 */
    AJ_LOOP_ZIP2      = 6, /* zip(seq0, seq1) (strict=False) + UNPACK_SEQUENCE 2 */
} AJLoopKind;

typedef enum {
    AJ_SIT_NONE      = 0,
    AJ_SIT_RANGE     = 1,
    AJ_SIT_LIST      = 2,
    AJ_SIT_TUPLE     = 3,
    AJ_SIT_BYTES     = 4,
    AJ_SIT_BYTEARRAY = 5,
    AJ_SIT_ARRAY     = 6,
} AJSeqIterKind;

/* Private CPython 3.13 iterator layouts (guarded by tp_basicsize checks at runtime) */
typedef struct {
    PyObject_HEAD
    Py_ssize_t en_index;
    PyObject  *en_sit;
    PyObject  *en_result;
    PyObject  *en_longindex;
    PyObject  *one;
} AJEnumObject;

typedef struct {
    PyObject_HEAD
    Py_ssize_t tuplesize;
    PyObject  *ittuple;
    PyObject  *result;
    int        strict;
} AJZipObject;

typedef struct {
    PyObject_HEAD
    Py_ssize_t it_index;
    PyObject  *it_seq;
} AJBytesOrBAIterObject;

typedef struct {
    PyObject_HEAD
    Py_ssize_t index;
    PyObject  *ao;
    PyObject *(*getitem)(PyObject *, Py_ssize_t);
} AJArrayIterObject;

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
    int64_t    iter0_orig_len;
    int64_t    iter1_start;
    int64_t    iter1_step;
    int64_t    iter1_idx_end;
    void      *iter1_ptr;
    void      *append_list;
    void      *append_fn_f64;
    void      *append_fn_i64;
    void      *append_fn_bool;
    int64_t    ret_i64;
    double     ret_f64;
    int64_t    ret_origin;
    uint64_t   written_mask;
    uint64_t   snap_written_mask[AJ_MAX_NEST_DEPTH];
    int64_t    exit_pc;
    int64_t    deopt_lid;
    int64_t    rec_depth;
    int64_t    breaker_tick;
} AngeloJitCtx;

_Static_assert(sizeof(AngeloJitCtx) <= 32760, "AngeloJitCtx must fit ARM64 LDR/STR imm12*8");
_Static_assert(sizeof(long) == 8, "Angelo ARM64 JIT requires LP64 (64-bit long)");
_Static_assert(sizeof(digit) == 4 && PYLONG_BITS_IN_DIGIT == 30,
               "Angelo ARM64 JIT requires 30-bit PyLong digits (4-byte digit)");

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

#define AJ_MAX_AFFINE_BCE 8

typedef struct {
    uint8_t cont_idx;
    int8_t  base_local;  /* -1 if constant-only offset (base=0), else invariant int local_idx */
    int32_t const_off;   /* constant offset (usually 0) */
} AJAffineBCE;

typedef enum {
    AJ_VEC_NONE  = 0,
    AJ_VEC_SAXPY = 1, /* C[cbase+j] op= (scalar * B[bbase+j] | B[bbase+j] | scalar) */
    AJ_VEC_BINOP = 2, /* C[cbase+j] = (A[abase+j] op B[bbase+j] | A op scalar | scalar op A) */
    AJ_VEC_NBODY = 3, /* dx=xi-px[j]; dy=yi-py[j]; dz=zi-pz[j]; energy += 1.0 / math.sqrt(dx^2+dy^2+dz^2+eps) */
    AJ_VEC_SQRT  = 4, /* s += math.sqrt(a[i] [+ const]) */
} AJVecKind;

typedef struct {
    uint8_t kind;            /* AJVecKind */
    uint8_t dst_cont;        /* C (SAXPY/BINOP) */
    int8_t  dst_base_local;  /* -1 or invariant int local */
    int32_t dst_const_off;
    uint8_t src0_cont;       /* B (SAXPY) / A (BINOP) / px (NBODY) / a (SQRT) */
    int8_t  src0_base_local;
    int32_t src0_const_off;
    uint8_t src1_cont;       /* B (BINOP) / py (NBODY) */
    int8_t  src1_base_local;
    int32_t src1_const_off;
    uint8_t src2_cont;       /* pz (NBODY) */
    uint8_t has_src0;
    uint8_t has_src1;
    uint8_t has_scalar;
    uint8_t scalar_is_const; /* 0=float local, 1=const_f64 */
    uint8_t scalar_local;
    uint8_t scalar_on_left;
    uint8_t acc_op;          /* NB_ADD / NB_SUBTRACT / NB_MULTIPLY */
    double  scalar_const;
    uint8_t aux_locals[7];   /* NBODY: xi,yi,zi,dx,dy,dz,energy; SQRT: acc_local */
} AJVecSpec;

typedef struct {
    uint8_t valid;          /* 1 if 4x pure-ALU unrolling with static overflow elim applies */
    uint8_t is_for_range;   /* 1 = unit-step FOR_ITER_RANGE, 0 = while */
    uint8_t iv_local;       /* induction variable local idx */
    uint8_t lim_is_const;   /* (while only) 1 = const limit, 0 = invariant int local */
    uint8_t lim_local;      /* (while only) limit local idx */
    uint8_t cmp_inclusive;  /* (while only) 0 = <, 1 = <= */
    uint8_t has_init_load;  /* (for only) 1 if STORE_FAST_LOAD_FAST(iv, init_load_loc) */
    uint8_t init_load_loc;
    uint8_t use_regs;       /* (for only) 1 if range lives in X_RSTA/X_RSTP/X_RLEN */
    uint8_t depth;          /* (for only) range depth if !use_regs */
    uint8_t is_unit_step;   /* (for only) 1 if compile-time step == 1 */
    int64_t lim_const;
    int     body_start_pc;
    int     body_end_pc;
    int     exit_pc;        /* (while only) target PC when loop condition is false */
    int     n_written;      /* 1..3 non-iv written int locals */
    uint8_t written_locs[3];
} AJPureAluSpec;

typedef struct {
    int         hdr_pc;         /* absolute bytecode PC of inner loop header */
    int         back_end_pc;    /* exclusive end PC after last back-edge to hdr_pc */
    int         exhausted_pc;   /* for FOR_ITER_RANGE: for_end + 2; else -1 */
    uint8_t     depth;          /* 1..AJ_MAX_NEST_DEPTH-1 */
    uint8_t     is_for_range;   /* 1=virtualized FOR_ITER_RANGE, 0=inner while */
    uint8_t     is_unit_step;   /* 1 if inner range() has 1 or 2 args (compile-time step == 1) */
    uint8_t     iv_local;       /* local idx of FOR_ITER_RANGE IV, or 0xFF */
    uint8_t     iv_single_read; /* 1 if iv_local is read exactly once inside this loop */
    uint8_t     has_fault;
    uint8_t     mutates_mem;
    uint8_t     bce_cont_mask;  /* bitmask of cont_idx BCE'd by this inner FOR_ITER_RANGE */
    uint8_t     n_enclosing_fors;
    uint8_t     enclosing_for_depths[AJ_MAX_NEST_DEPTH];
    uint8_t     local_snap[AJ_MAX_LOCALS];
    uint8_t     slot_snap[AJ_MAX_SLOTS];
    uint32_t    written_locals_mask;
    int         n_affine_bce;
    AJAffineBCE affine_bce[AJ_MAX_AFFINE_BCE];
    AJVecSpec   vec;
    AJPureAluSpec pure_alu;
} AJInnerLoop;

typedef struct AJSlab AJSlab;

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
    uint8_t       iter_target_local[2]; /* 0xFF if none; single-write list/tuple iter target */
    uint32_t      local_always_written; /* bitmask: written unconditionally before any branch */
    uint32_t      local_cond_written;   /* bitmask: needs runtime written_mask bit */
    uint8_t       slot_always_written;  /* bitmask (8 slots) */
    uint8_t       slot_cond_written;    /* bitmask (8 slots) */
    int16_t       func_local_origin[AJ_MAX_LOCALS]; /* whole-func provenance: -3=unseen,-2=unknown,-1=fresh,0..5=arg,>=1024=const */
    uint8_t       iter_elem_type;  /* iter0 elem type (LIST/TUPLE/SEQBUF/ENUM/ZIP2) */
    uint8_t       iter1_elem_type; /* iter1 elem type (ZIP2) */
    uint8_t       iter0_sit_kind;  /* AJSeqIterKind for SEQBUF/ENUMERATE/ZIP2 */
    uint8_t       iter1_sit_kind;  /* AJSeqIterKind for ZIP2 second iter */
    uint8_t       iter0_buf_fmt;   /* AJBufFmt if iter0 is BYTES/BYTEARRAY/ARRAY */
    uint8_t       iter1_buf_fmt;   /* AJBufFmt if iter1 is BYTES/BYTEARRAY/ARRAY */
    uint8_t       has_list_append; /* 1 if PEP 709 LIST_APPEND used in loop */
    PyTypeObject *iter_tp[2];      /* cached arrayiter type for O(1) runtime check */
    uint32_t      iter_tp_ver[2];
    PyTypeObject *iter_ao_tp[2];   /* cached underlying array.array type */
    uint32_t      iter_ao_tp_ver[2];
    uint8_t       outer_iv_local;  /* 0xFF if none */
    uint8_t       outer_bce_cont_mask;
    uint32_t      outer_written_locals_mask;
    uint32_t      local_fresh_mask; /* single-write locals always holding freshly boxed values */
    int           n_outer_affine_bce;
    AJAffineBCE   outer_affine_bce[AJ_MAX_AFFINE_BCE];
    AJVecSpec     outer_vec;
    AJPureAluSpec outer_pure_alu;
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
    AJSlab       *slab;
    uint64_t      slab_gen;
    size_t        code_bytes;
} AngeloJitCode;

struct AJSlab {
    struct AJSlab *next;
    uint8_t       *mem;    /* RX mapping (or MAP_JIT RWX on macOS) */
#ifndef __APPLE__
    uint8_t       *rw_mem; /* RW dual-map view (NULL for single-page mprotect fallback) */
#endif
    size_t         size;
    size_t         used;
    size_t         charged_bytes;
    int32_t        live_count;
};

static PyMutex        g_jit_mutex = {0};
static int            g_jit_enabled = -1; /* -1=uninit, 0=off, 1=on */
static AJSlab        *g_slabs = NULL;
static uint64_t       g_slab_gen = 1;
static uint64_t       g_total_code_bytes = 0;
static AngeloJitCode *g_loop_table[AJ_LOOP_TABLE_CAP];
static uint32_t       g_loop_next_slot = 0;
static uint32_t       g_loop_active_count = 0;
static uint32_t       g_loop_high_water = 0;

/* Diagnostic stats (accessed via relaxed atomics) */
static uint64_t g_stat_loops_compiled = 0;
static uint64_t g_stat_funcs_compiled = 0;
static uint64_t g_stat_loop_entries   = 0;
static uint64_t g_stat_func_entries   = 0;
static uint64_t g_stat_deopts         = 0;

static inline void
aj_stat_inc(uint64_t *counter)
{
    uint64_t v = _Py_atomic_load_uint64_relaxed(counter);
    _Py_atomic_store_uint64_relaxed(counter, v + 1U);
}

static void
aj_slab_unref_locked(AJSlab *slab)
{
    if (slab == NULL) return;
    if (--slab->live_count > 0) return;

    /* Reclaim slab memory and code-cache charge when last live code unit frees. */
    uint64_t cur_total = _Py_atomic_load_uint64_relaxed(&g_total_code_bytes);
    uint64_t new_total = (cur_total >= slab->charged_bytes)
                         ? (cur_total - slab->charged_bytes) : 0U;
    _Py_atomic_store_uint64_relaxed(&g_total_code_bytes, new_total);

#ifndef __APPLE__
    if (slab == g_slabs && slab->rw_mem != NULL) {
        slab->used = 0;
        slab->charged_bytes = 0;
        return;
    }
#else
    if (slab == g_slabs) {
        slab->used = 0;
        slab->charged_bytes = 0;
        return;
    }
#endif

    AJSlab **pp = &g_slabs;
    while (*pp != NULL) {
        if (*pp == slab) {
            *pp = slab->next;
            break;
        }
        pp = &(*pp)->next;
    }
#ifndef __APPLE__
    if (slab->rw_mem != NULL) {
        munmap(slab->rw_mem, slab->size);
    }
#endif
    munmap(slab->mem, slab->size);
    PyMem_RawFree(slab);
}

static void
aj_free_code_now(AngeloJitCode *jc)
{
    if (jc == NULL) return;
    AJSlab *slab = jc->slab;
    uint64_t gen = jc->slab_gen;
    jc->slab = NULL;
    if (slab != NULL) {
        PyMutex_Lock(&g_jit_mutex);
        if (gen == _Py_atomic_load_uint64_relaxed(&g_slab_gen)) {
            aj_slab_unref_locked(slab);
        }
        PyMutex_Unlock(&g_jit_mutex);
    }
    PyMem_RawFree(jc);
}

/* Must be called with g_jit_mutex held. */
static inline void
aj_release_code_locked(AngeloJitCode *jc)
{
    if (jc == NULL) return;
    if (jc->in_use > 0) {
        jc->pending_free = 1;
    }
    else {
        AJSlab *slab = jc->slab;
        uint64_t gen = jc->slab_gen;
        jc->slab = NULL;
        if (slab != NULL && gen == _Py_atomic_load_uint64_relaxed(&g_slab_gen)) {
            aj_slab_unref_locked(slab);
        }
        PyMem_RawFree(jc);
    }
}

static inline int
aj_is_enabled(void)
{
    int cur = _Py_atomic_load_int_relaxed(&g_jit_enabled);
    if (__builtin_expect(cur >= 0, 1)) {
        return cur;
    }
    PyMutex_Lock(&g_jit_mutex);
    cur = _Py_atomic_load_int_relaxed(&g_jit_enabled);
    if (cur < 0) {
        const char *env = getenv("PYTHONANGELOJIT");
        if (env != NULL && (env[0] == '0' || env[0] == 'n' || env[0] == 'N' ||
                            strcmp(env, "false") == 0 || strcmp(env, "off") == 0))
        {
            cur = 0;
        }
        else {
            cur = 1;
        }
        _Py_atomic_store_int_relaxed(&g_jit_enabled, cur);
    }
    PyMutex_Unlock(&g_jit_mutex);
    return cur;
}

/* =========================================================================
 * 2. W^X Executable Code Slab Allocator
 * ========================================================================= */

static void *
aj_emit_to_exec(const uint32_t *insns, size_t count, size_t *bytes_out,
                AJSlab **slab_out, uint64_t *slab_gen_out)
{
    *slab_out = NULL;
    *slab_gen_out = 0;
    size_t bytes = count * sizeof(uint32_t);
    size_t aligned = (bytes + 15U) & ~(size_t)15U;
    if (aligned == 0) {
        return NULL;
    }

    PyMutex_Lock(&g_jit_mutex);
    uint64_t cur_total = _Py_atomic_load_uint64_relaxed(&g_total_code_bytes);
    if (cur_total + aligned > AJ_MAX_TOTAL_BYTES) {
        PyMutex_Unlock(&g_jit_mutex);
        return NULL;
    }

#ifdef __APPLE__
    AJSlab *slab = g_slabs;
    if (slab == NULL || slab->used + aligned > slab->size) {
        size_t sz = aligned > AJ_SLAB_SIZE ? ((aligned + 16383U) & ~(size_t)16383U) : AJ_SLAB_SIZE;
        void *mem = mmap(NULL, sz, PROT_READ | PROT_WRITE | PROT_EXEC,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
        if (mem == MAP_FAILED) {
            PyMutex_Unlock(&g_jit_mutex);
            return NULL;
        }
        slab = (AJSlab *)PyMem_RawCalloc(1, sizeof(AJSlab));
        if (slab == NULL) {
            munmap(mem, sz);
            PyMutex_Unlock(&g_jit_mutex);
            return NULL;
        }
        slab->mem = (uint8_t *)mem;
        slab->size = sz;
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
    slab->charged_bytes += aligned;
    slab->live_count++;
    uint64_t gen = _Py_atomic_load_uint64_relaxed(&g_slab_gen);
    _Py_atomic_store_uint64_relaxed(&g_total_code_bytes, cur_total + aligned);
    PyMutex_Unlock(&g_jit_mutex);
    *bytes_out = bytes;
    *slab_out = slab;
    *slab_gen_out = gen;
    return dst;
#else
    /* Strict W^X on Linux aarch64: bump-allocate inside shared 1 MiB dual-view
     * memfd slabs (RW view + RX view), with sysconf(_SC_PAGESIZE) fallback. */
    AJSlab *slab = g_slabs;
    if (slab != NULL && slab->rw_mem != NULL && slab->used + aligned <= slab->size) {
        size_t off = slab->used;
        memcpy(slab->rw_mem + off, insns, bytes);
        uint8_t *rx = slab->mem + off;
        __builtin___clear_cache((char *)rx, (char *)rx + bytes);
        slab->used += aligned;
        slab->charged_bytes += aligned;
        slab->live_count++;
        uint64_t gen = _Py_atomic_load_uint64_relaxed(&g_slab_gen);
        _Py_atomic_store_uint64_relaxed(&g_total_code_bytes, cur_total + aligned);
        PyMutex_Unlock(&g_jit_mutex);
        *bytes_out = bytes;
        *slab_out = slab;
        *slab_gen_out = gen;
        return rx;
    }

    long psize = sysconf(_SC_PAGESIZE);
    size_t page = (psize > 0) ? (size_t)psize : 65536U;
    size_t slab_sz = aligned > AJ_LINUX_SLAB_SIZE
                     ? ((aligned + page - 1U) & ~(page - 1U))
                     : AJ_LINUX_SLAB_SIZE;
    static int g_memfd_exec_blocked = 0; /* protected by g_jit_mutex */
    int fd = -1;
#ifdef SYS_memfd_create
    if (!g_memfd_exec_blocked) {
        fd = (int)syscall(SYS_memfd_create, "angelo_jit", 1U /* MFD_CLOEXEC */);
        if (fd < 0) {
            g_memfd_exec_blocked = 1;
        }
    }
#endif
    if (fd >= 0) {
        if (ftruncate(fd, (off_t)slab_sz) == 0) {
            void *rw = mmap(NULL, slab_sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            void *rx = mmap(NULL, slab_sz, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
            close(fd);
            if (rw != MAP_FAILED && rx != MAP_FAILED) {
                slab = (AJSlab *)PyMem_RawCalloc(1, sizeof(AJSlab));
                if (slab != NULL) {
                    memcpy(rw, insns, bytes);
                    __builtin___clear_cache((char *)rx, (char *)rx + bytes);
                    slab->mem = (uint8_t *)rx;
                    slab->rw_mem = (uint8_t *)rw;
                    slab->size = slab_sz;
                    slab->used = aligned;
                    slab->charged_bytes = aligned;
                    slab->live_count = 1;
                    slab->next = g_slabs;
                    g_slabs = slab;
                    uint64_t gen = _Py_atomic_load_uint64_relaxed(&g_slab_gen);
                    _Py_atomic_store_uint64_relaxed(&g_total_code_bytes, cur_total + aligned);
                    PyMutex_Unlock(&g_jit_mutex);
                    *bytes_out = bytes;
                    *slab_out = slab;
                    *slab_gen_out = gen;
                    return rx;
                }
            }
            else if (rx == MAP_FAILED) {
                g_memfd_exec_blocked = 1;
            }
            if (rw != MAP_FAILED) munmap(rw, slab_sz);
            if (rx != MAP_FAILED) munmap(rx, slab_sz);
        }
        else {
            close(fd);
            g_memfd_exec_blocked = 1;
        }
    }

    /* Fallback when memfd_create is unavailable/blocked: page-granular mmap + mprotect RX */
    size_t sz = (aligned + page - 1U) & ~(page - 1U);
    if (cur_total + sz > AJ_MAX_TOTAL_BYTES) {
        PyMutex_Unlock(&g_jit_mutex);
        return NULL;
    }
    void *mem = mmap(NULL, sz, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        PyMutex_Unlock(&g_jit_mutex);
        return NULL;
    }
    memcpy(mem, insns, bytes);
    if (mprotect(mem, sz, PROT_READ | PROT_EXEC) != 0) {
        munmap(mem, sz);
        PyMutex_Unlock(&g_jit_mutex);
        return NULL;
    }
    __builtin___clear_cache((char *)mem, (char *)mem + bytes);
    slab = (AJSlab *)PyMem_RawCalloc(1, sizeof(AJSlab));
    if (slab == NULL) {
        munmap(mem, sz);
        PyMutex_Unlock(&g_jit_mutex);
        return NULL;
    }
    slab->mem = (uint8_t *)mem;
    slab->rw_mem = NULL;
    slab->size = sz;
    slab->used = bytes;
    slab->charged_bytes = sz;
    slab->live_count = 1;
    slab->next = g_slabs;
    g_slabs = slab;
    uint64_t gen = _Py_atomic_load_uint64_relaxed(&g_slab_gen);
    _Py_atomic_store_uint64_relaxed(&g_total_code_bytes, cur_total + sz);
    PyMutex_Unlock(&g_jit_mutex);
    *bytes_out = bytes;
    *slab_out = slab;
    *slab_gen_out = gen;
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
#define LBL_U4_OVF_RESTORE             (-(11 + 2 * AJ_MAX_INNER_LOOPS))
#define LBL_SPECIAL_COUNT              (13 + 2 * AJ_MAX_INNER_LOOPS)

typedef struct {
    int insn_idx;
    int lit_idx;
    int dt;
} AJLitPatch;

typedef struct {
    uint32_t   insns[AJ_MAX_INSNS];
    int        len;
    int        err;
    int        bc_label[AJ_MAX_BC_LEN + 1];
    int        sp_label[LBL_SPECIAL_COUNT];
    AJPatch    patches[AJ_MAX_PATCHES];
    int        npatches;
    uint64_t   lits[AJ_MAX_LITS];
    int        nlits;
    AJLitPatch lit_patches[AJ_MAX_PATCHES];
    int        nlit_patches;
} Arm64Asm;

static inline void
a_init(Arm64Asm *a)
{
    a->len = 0;
    a->err = 0;
    a->npatches = 0;
    a->nlits = 0;
    a->nlit_patches = 0;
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
static inline void a_blr(Arm64Asm *a, int rn) { a_emit(a, 0xD63F0000U | ((uint32_t)rn << 5)); }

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
static inline void a_asr_imm(Arm64Asm *a, int rd, int rn, uint32_t sh)  { a_emit(a, 0x9340FC00U | ((sh & 63U) << 16) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_lsl_imm(Arm64Asm *a, int rd, int rn, uint32_t sh)  {
    if (sh == 0) { a_mov(a, rd, rn); return; }
    uint32_t immr = (64U - sh) & 63U;
    uint32_t imms = (63U - sh) & 63U;
    a_emit(a, 0xD3400000U | (immr << 16) | (imms << 10) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a_add_lsl(Arm64Asm *a, int rd, int rn, int rm, uint32_t sh) { a_emit(a, 0x8B000000U | ((uint32_t)rm << 16) | ((sh & 63U) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_eor_asr(Arm64Asm *a, int rd, int rn, int rm, uint32_t sh) { a_emit(a, 0xCA800000U | ((uint32_t)rm << 16) | ((sh & 63U) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd); }
static inline void a_and_lowbits(Arm64Asm *a, int rd, int rn, uint32_t nbits) {
    /* AND Xd, Xn, #((1ULL << nbits) - 1) for 1 <= nbits <= 63 (N=1, immr=0, imms=nbits-1) */
    a_emit(a, 0x92400000U | (((nbits - 1U) & 63U) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd);
}
static inline void a_and_imm3(Arm64Asm *a, int rd, int rn)          { a_and_lowbits(a, rd, rn, 2); }
static inline void a_and_imm0x7ff(Arm64Asm *a, int rd, int rn)      { a_and_lowbits(a, rd, rn, 11); }

static inline int
aj_is_lowbits_mask(int64_t val, uint32_t *nbits_out)
{
    if (val <= 0) return 0;
    uint64_t u = (uint64_t)val;
    if ((u & (u + 1ULL)) != 0ULL) return 0;
    uint32_t k = 0;
    while (u != 0ULL) { u >>= 1; k++; }
    if (k >= 1U && k <= 63U) {
        *nbits_out = k;
        return 1;
    }
    return 0;
}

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
    /* +0.0 -> 1-insn FMOV Dd, XZR */
    if (bits == 0ULL) {
        a_fmov_dx(a, dd, X_XZR);
        return;
    }
    /* ARM64 8-bit IEEE-754 FP immediate (FMOV Dd, #imm8) -> 1 insn! */
    uint64_t low48 = bits & ((1ULL << 48) - 1ULL);
    uint32_t exp11 = (uint32_t)((bits >> 52) & 0x7FFU);
    if (low48 == 0ULL && exp11 >= 1020U && exp11 <= 1027U) {
        uint32_t sign = (uint32_t)(bits >> 63) & 1U;
        uint32_t b    = (exp11 < 1024U) ? 1U : 0U;
        uint32_t cd   = exp11 & 3U;
        uint32_t efgh = (uint32_t)((bits >> 48) & 0xFU);
        uint32_t imm8 = (sign << 7) | (b << 6) | (cd << 4) | efgh;
        a_emit(a, 0x1E601000U | (imm8 << 13) | (uint32_t)dd);
        return;
    }
    /* PC-relative literal pool (LDR Dd, literal) -> 1 insn, zero GPR clobber while pool has room;
     * falls back to mov_imm64 + fmov_dx via X_TMP0 only if the 64-entry pool is full. */
    int lidx = -1;
    for (int i = 0; i < a->nlits; i++) {
        if (a->lits[i] == bits) {
            lidx = i;
            break;
        }
    }
    if (lidx < 0 && a->nlits < AJ_MAX_LITS) {
        lidx = a->nlits++;
        a->lits[lidx] = bits;
    }
    if (lidx >= 0 && a->nlit_patches < AJ_MAX_PATCHES && !a->err &&
        a->len >= 0 && a->len < AJ_MAX_INSNS)
    {
        a->lit_patches[a->nlit_patches++] = (AJLitPatch){ a->len, lidx, dd };
        a_emit(a, 0xD503201FU); /* patched to LDR Dd, literal */
        return;
    }
    a_mov_imm64(a, X_TMP0, (int64_t)bits);
    a_fmov_dx(a, dd, X_TMP0);
}

/* ARM64 Advanced SIMD (NEON) 128-bit load/store & bit-exact IEEE-754 vector ops.
 * NOTE: NEVER clobber V8..V15 (callee-saved d8..d15)! Use V0..V7 and V16..V31 only. */
static inline void a_ldr_q(Arm64Asm *a, int qt, int rn, size_t off)       { a_emit(a, 0x3DC00000U | (((uint32_t)(off >> 4) & 0xFFFU) << 10) | ((uint32_t)rn << 5) | (uint32_t)qt); }
static inline void a_str_q(Arm64Asm *a, int qt, int rn, size_t off)       { a_emit(a, 0x3D800000U | (((uint32_t)(off >> 4) & 0xFFFU) << 10) | ((uint32_t)rn << 5) | (uint32_t)qt); }
static inline void a_ldp_q_off(Arm64Asm *a, int q1, int q2, int rn, int off)  { a_emit(a, 0xAD400000U | (((uint32_t)(off >> 4) & 0x7FU) << 15) | ((uint32_t)q2 << 10) | ((uint32_t)rn << 5) | (uint32_t)q1); }
static inline void a_stp_q_off(Arm64Asm *a, int q1, int q2, int rn, int off)  { a_emit(a, 0xAD000000U | (((uint32_t)(off >> 4) & 0x7FU) << 15) | ((uint32_t)q2 << 10) | ((uint32_t)rn << 5) | (uint32_t)q1); }
static inline void a_ldp_q_post(Arm64Asm *a, int q1, int q2, int rn, int off) { a_emit(a, 0xACC00000U | (((uint32_t)(off >> 4) & 0x7FU) << 15) | ((uint32_t)q2 << 10) | ((uint32_t)rn << 5) | (uint32_t)q1); }
static inline void a_dup_2d_lane0(Arm64Asm *a, int vd, int vn)            { a_emit(a, 0x4E080400U | ((uint32_t)vn << 5) | (uint32_t)vd); }
static inline void a_dup_d_lane1(Arm64Asm *a, int dd, int vn)             { a_emit(a, 0x5E180400U | ((uint32_t)vn << 5) | (uint32_t)dd); }
static inline void a_fmul_2d(Arm64Asm *a, int vd, int vn, int vm)         { a_emit(a, 0x6E60DC00U | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd); }
static inline void a_fadd_2d(Arm64Asm *a, int vd, int vn, int vm)         { a_emit(a, 0x4E60D400U | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd); }
static inline void a_fsub_2d(Arm64Asm *a, int vd, int vn, int vm)         { a_emit(a, 0x4EE0D400U | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd); }
static inline void a_fdiv_2d(Arm64Asm *a, int vd, int vn, int vm)         { a_emit(a, 0x6E60FC00U | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd); }
static inline void a_fsqrt_2d(Arm64Asm *a, int vd, int vn)                { a_emit(a, 0x6EE1F800U | ((uint32_t)vn << 5) | (uint32_t)vd); }
static inline void a_fcvtl_2d(Arm64Asm *a, int vd, int vn)                { a_emit(a, 0x0E617800U | ((uint32_t)vn << 5) | (uint32_t)vd); }
static inline void a_fcvtl2_2d(Arm64Asm *a, int vd, int vn)               { a_emit(a, 0x4E617800U | ((uint32_t)vn << 5) | (uint32_t)vd); }
static inline void a_fcvtn_2s(Arm64Asm *a, int vd, int vn)                { a_emit(a, 0x0E616800U | ((uint32_t)vn << 5) | (uint32_t)vd); }
static inline void a_fcvtn2_4s(Arm64Asm *a, int vd, int vn)               { a_emit(a, 0x4E616800U | ((uint32_t)vn << 5) | (uint32_t)vd); }
static inline void a_fcmlt0_2d(Arm64Asm *a, int vd, int vn)               { a_emit(a, 0x4EE0E800U | ((uint32_t)vn << 5) | (uint32_t)vd); }
static inline void a_fcmeq0_2d(Arm64Asm *a, int vd, int vn)               { a_emit(a, 0x4EE0D800U | ((uint32_t)vn << 5) | (uint32_t)vd); }
static inline void a_orr_16b(Arm64Asm *a, int vd, int vn, int vm)         { a_emit(a, 0x4EA01C00U | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd); }
static inline void a_umaxp_4s(Arm64Asm *a, int vd, int vn, int vm)        { a_emit(a, 0x6EA0A400U | ((uint32_t)vm << 16) | ((uint32_t)vn << 5) | (uint32_t)vd); }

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
    if (a->nlits > 0) {
        /* Append 8-byte aligned double literal pool & patch PC-relative LDR Dt */
        if ((a->len & 1) != 0) {
            a_emit(a, 0xD503201FU);
        }
        int lit_pos[AJ_MAX_LITS];
        for (int i = 0; i < a->nlits; i++) {
            lit_pos[i] = a->len;
            a_emit(a, (uint32_t)(a->lits[i] & 0xFFFFFFFFULL));
            a_emit(a, (uint32_t)(a->lits[i] >> 32));
        }
        if (a->err) {
            return -1;
        }
        for (int i = 0; i < a->nlit_patches; i++) {
            AJLitPatch lp = a->lit_patches[i];
            if (lp.insn_idx < 0 || lp.insn_idx >= a->len ||
                lp.lit_idx < 0 || lp.lit_idx >= a->nlits)
            {
                return -1;
            }
            int rel = lit_pos[lp.lit_idx] - lp.insn_idx;
            if (rel < -(1 << 18) || rel >= (1 << 18)) return -1;
            a->insns[lp.insn_idx] = 0x5C000000U | (((uint32_t)rel & 0x7FFFFU) << 5) | (uint32_t)lp.dt;
        }
    }
    return a->err ? -1 : 0;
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

/* Mark dynamically written local/slot bits in ctx.written_mask (clobbers only X_TMP0/X_TMP1). */
static void
a_emit_mark_written(Arm64Asm *a, uint64_t mask)
{
    if (mask == 0) return;
    a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, written_mask));
    a_mov_imm64(a, X_TMP1, (int64_t)mask);
    a_orr(a, X_TMP0, X_TMP0, X_TMP1);
    a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, written_mask));
}

/* Emit exact int64 binary op (dst = lhs op rhs), exploiting compile-time constants when available. */
static int
a_emit_int_binop_ex(Arm64Asm *a, int base_op, int dst, int lhs, int rhs,
                    int rhs_is_const, int64_t rhs_const, int deopt_lbl)
{
    if (rhs_is_const) {
        switch (base_op) {
        case NB_ADD:
            if (rhs_const > 0 && rhs_const < 4096) {
                a_adds_imm(a, dst, lhs, (uint32_t)rhs_const);
                a_bcond(a, CC_VS, deopt_lbl);
                return 1;
            }
            if (rhs_const < 0 && rhs_const > -4096) {
                a_subs_imm(a, dst, lhs, (uint32_t)(-rhs_const));
                a_bcond(a, CC_VS, deopt_lbl);
                return 1;
            }
            break;
        case NB_SUBTRACT:
            if (rhs_const > 0 && rhs_const < 4096) {
                a_subs_imm(a, dst, lhs, (uint32_t)rhs_const);
                a_bcond(a, CC_VS, deopt_lbl);
                return 1;
            }
            if (rhs_const < 0 && rhs_const > -4096) {
                a_adds_imm(a, dst, lhs, (uint32_t)(-rhs_const));
                a_bcond(a, CC_VS, deopt_lbl);
                return 1;
            }
            break;
        case NB_MULTIPLY:
            if (rhs_const == 2) {
                a_adds(a, dst, lhs, lhs);
                a_bcond(a, CC_VS, deopt_lbl);
                return 1;
            }
            if (rhs_const == 3) {
                a_adds(a, X_TMP0, lhs, lhs);
                a_bcond(a, CC_VS, deopt_lbl);
                a_adds(a, dst, X_TMP0, lhs);
                a_bcond(a, CC_VS, deopt_lbl);
                return 1;
            }
            break;
        case NB_RSHIFT:
            if (rhs_const >= 0) {
                uint32_t sh = (rhs_const >= 63) ? 63U : (uint32_t)rhs_const;
                a_asr_imm(a, dst, lhs, sh);
                return 1;
            }
            break;
        case NB_LSHIFT:
            if (rhs_const == 0) {
                a_mov(a, dst, lhs);
                return 1;
            }
            if (rhs_const > 0 && rhs_const < 63) {
                uint32_t sh = (uint32_t)rhs_const;
                a_lsl_imm(a, X_TMP0, lhs, sh);
                a_asr_imm(a, X_TMP1, X_TMP0, sh);
                a_cmp(a, X_TMP1, lhs);
                a_bcond(a, CC_NE, deopt_lbl);
                a_mov(a, dst, X_TMP0);
                return 1;
            }
            break;
        case NB_AND: {
            uint32_t nb = 0;
            if (aj_is_lowbits_mask(rhs_const, &nb)) {
                a_and_lowbits(a, dst, lhs, nb);
                return 1;
            }
            break;
        }
        default:
            break;
        }
    }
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

/* Pure-C, zero-GC, zero-Python-callback LIST_APPEND helpers for PEP 709 list comprehensions.
 * On OOM (box allocation or list_resize), leaves `list` untouched, clears MemoryError,
 * and returns -1 so the JIT rolls back the failing iteration and lets CPython re-run it
 * and raise MemoryError cleanly with PEP 709 ExceptionTable local-variable restoration! */
static int64_t
aj_list_append_f64(PyListObject *list, double val)
{
    if (__builtin_expect(Py_SIZE(list) >= PY_SSIZE_T_MAX - 1, 0)) {
        return -1;
    }
    PyObject *o = PyFloat_FromDouble(val);
    if (__builtin_expect(o == NULL, 0)) {
        PyErr_Clear();
        return -1;
    }
    if (__builtin_expect(_PyList_AppendTakeRef(list, o) < 0, 0)) {
        /* _PyList_AppendTakeRef already Py_DECREF'd o on resize failure */
        PyErr_Clear();
        return -1;
    }
    return 0;
}

static int64_t
aj_list_append_i64(PyListObject *list, int64_t val)
{
    if (__builtin_expect(Py_SIZE(list) >= PY_SSIZE_T_MAX - 1, 0)) {
        return -1;
    }
    PyObject *o = aj_box_i64(val);
    if (__builtin_expect(o == NULL, 0)) {
        PyErr_Clear();
        return -1;
    }
    if (__builtin_expect(_PyList_AppendTakeRef(list, o) < 0, 0)) {
        PyErr_Clear();
        return -1;
    }
    return 0;
}

static int64_t
aj_list_append_bool(PyListObject *list, int64_t val)
{
    if (__builtin_expect(Py_SIZE(list) >= PY_SSIZE_T_MAX - 1, 0)) {
        return -1;
    }
    PyObject *o = PyBool_FromLong((long)(val != 0));
    if (__builtin_expect(_PyList_AppendTakeRef(list, o) < 0, 0)) {
        PyErr_Clear();
        return -1;
    }
    return 0;
}

/* Verify exact stdlib array.arrayiterator (unfakeable via sys.modules["array"] + ht_module). */
static int
aj_is_supported_array_iter(PyThreadState *tstate, PyObject *it,
                           PyTypeObject *verified_tp, uint32_t verified_tp_ver)
{
    if (it == NULL) return 0;
    PyTypeObject *tp = Py_TYPE(it);
    if (verified_tp != NULL && verified_tp_ver != 0 &&
        tp == verified_tp && tp->tp_version_tag == verified_tp_ver)
    {
        return 1;
    }
    if (tp->tp_basicsize != (Py_ssize_t)sizeof(AJArrayIterObject) ||
        tp->tp_base != &PyBaseObject_Type ||
        (tp->tp_flags & (Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_HEAPTYPE |
                         Py_TPFLAGS_DISALLOW_INSTANTIATION)) !=
            (Py_TPFLAGS_IMMUTABLETYPE | Py_TPFLAGS_HEAPTYPE |
             Py_TPFLAGS_DISALLOW_INSTANTIATION) ||
        tp->tp_name == NULL || strcmp(tp->tp_name, "array.arrayiterator") != 0)
    {
        return 0;
    }
    PyObject *arr_mod = aj_dict_lookup_ascii(tstate->interp->imports.modules, "array");
    if (arr_mod != NULL && PyModule_CheckExact(arr_mod) &&
        ((PyHeapTypeObject *)tp)->ht_module == arr_mod)
    {
        PyModuleObject *m = (PyModuleObject *)arr_mod;
        if (m->md_def != NULL && m->md_def->m_name != NULL &&
            strcmp(m->md_def->m_name, "array") == 0)
        {
            return 1;
        }
    }
    return 0;
}

/* Compile-time probe of an underlying sequence iterator (for SEQBUF / ENUMERATE / ZIP2). */
static int
aj_probe_seq_iter(PyThreadState *tstate, PyObject *it, int allow_range,
                  uint8_t *sit_kind_out, uint8_t *buf_fmt_out, uint8_t *elem_type_out,
                  PyTypeObject **iter_tp_out, uint32_t *iter_tp_ver_out,
                  PyTypeObject **ao_tp_out, uint32_t *ao_tp_ver_out)
{
    if (it == NULL) return 0;
    *sit_kind_out = AJ_SIT_NONE;
    *buf_fmt_out = AJ_BUF_NONE;
    *elem_type_out = AJ_T_UNDEF;
    *iter_tp_out = NULL;
    *iter_tp_ver_out = 0;
    *ao_tp_out = NULL;
    *ao_tp_ver_out = 0;

    PyTypeObject *tp = Py_TYPE(it);
    if (allow_range && tp == &PyRangeIter_Type) {
        _PyRangeIterObject *rit = (_PyRangeIterObject *)it;
        if (rit->len <= 0) return 0;
        *sit_kind_out = AJ_SIT_RANGE;
        *elem_type_out = AJ_T_INT;
        return 1;
    }
    if (tp == &PyListIter_Type) {
        _PyListIterObject *lit = (_PyListIterObject *)it;
        if (lit->it_seq == NULL || !PyList_CheckExact(lit->it_seq)) return 0;
        Py_ssize_t sz = PyList_GET_SIZE(lit->it_seq);
        if (lit->it_index < 0 || lit->it_index >= sz) return 0;
        PyObject *e = PyList_GET_ITEM(lit->it_seq, lit->it_index);
        if (PyFloat_CheckExact(e)) *elem_type_out = AJ_T_FLOAT;
        else if (PyLong_CheckExact(e)) *elem_type_out = AJ_T_INT;
        else return 0;
        *sit_kind_out = AJ_SIT_LIST;
        return 1;
    }
    if (tp == &PyTupleIter_Type) {
        _PyTupleIterObject *tit = (_PyTupleIterObject *)it;
        if (tit->it_seq == NULL || !PyTuple_CheckExact(tit->it_seq)) return 0;
        Py_ssize_t sz = PyTuple_GET_SIZE(tit->it_seq);
        if (tit->it_index < 0 || tit->it_index >= sz) return 0;
        PyObject *e = PyTuple_GET_ITEM(tit->it_seq, tit->it_index);
        if (PyFloat_CheckExact(e)) *elem_type_out = AJ_T_FLOAT;
        else if (PyLong_CheckExact(e)) *elem_type_out = AJ_T_INT;
        else return 0;
        *sit_kind_out = AJ_SIT_TUPLE;
        return 1;
    }
    if (tp == &PyBytesIter_Type &&
        tp->tp_basicsize == (Py_ssize_t)sizeof(AJBytesOrBAIterObject))
    {
        AJBytesOrBAIterObject *bit = (AJBytesOrBAIterObject *)it;
        if (bit->it_seq == NULL || !PyBytes_CheckExact(bit->it_seq)) return 0;
        Py_ssize_t sz = PyBytes_GET_SIZE(bit->it_seq);
        if (bit->it_index < 0 || bit->it_index >= sz) return 0;
        *sit_kind_out = AJ_SIT_BYTES;
        *buf_fmt_out = AJ_BUF_U8;
        *elem_type_out = AJ_T_INT;
        return 1;
    }
    if (tp == &PyByteArrayIter_Type &&
        tp->tp_basicsize == (Py_ssize_t)sizeof(AJBytesOrBAIterObject))
    {
        AJBytesOrBAIterObject *bait = (AJBytesOrBAIterObject *)it;
        if (bait->it_seq == NULL || !PyByteArray_CheckExact(bait->it_seq)) return 0;
        Py_ssize_t sz = PyByteArray_GET_SIZE(bait->it_seq);
        if (bait->it_index < 0 || bait->it_index >= sz) return 0;
        *sit_kind_out = AJ_SIT_BYTEARRAY;
        *buf_fmt_out = AJ_BUF_U8;
        *elem_type_out = AJ_T_INT;
        return 1;
    }
    if (aj_is_supported_array_iter(tstate, it, NULL, 0)) {
        AJArrayIterObject *ait = (AJArrayIterObject *)it;
        if (ait->ao == NULL) return 0;
        uint8_t bfmt = AJ_BUF_NONE;
        Py_ssize_t sz = 0;
        if (!aj_probe_buffer_info(tstate, ait->ao, &bfmt, &sz)) return 0;
        if (ait->index < 0 || ait->index >= sz) return 0;
        *sit_kind_out = AJ_SIT_ARRAY;
        *buf_fmt_out = bfmt;
        *elem_type_out = aj_buf_elem_type(bfmt);
        *iter_tp_out = tp;
        *iter_tp_ver_out = tp->tp_version_tag;
        *ao_tp_out = Py_TYPE(ait->ao);
        *ao_tp_ver_out = Py_TYPE(ait->ao)->tp_version_tag;
        return 1;
    }
    return 0;
}

typedef struct {
    int64_t   start; /* index for non-range; rit->start for range */
    int64_t   step;  /* rit->step for range */
    int64_t   rem;   /* remaining element count (> 0) */
    void     *ptr;   /* ob_item / buf for non-range */
    PyObject *seq;   /* underlying sequence object (for LIST_APPEND alias check) */
} AJSeqIterInfo;

/* Runtime acquire of a sequence iterator.
 * Returns: 1 = ok, 0 = exhausted (bail_no_miss), -1 = type/guard mismatch (guard_miss). */
static int
aj_acquire_seq_iter(PyThreadState *tstate, PyObject *it,
                    uint8_t sit_kind, uint8_t buf_fmt,
                    PyTypeObject *verified_iter_tp, uint32_t verified_iter_ver,
                    PyTypeObject *verified_ao_tp, uint32_t verified_ao_ver,
                    Py_buffer *view_out, int *view_acq_out, AJSeqIterInfo *out)
{
    if (it == NULL) return -1;
    memset(out, 0, sizeof(*out));
    PyTypeObject *tp = Py_TYPE(it);

    switch (sit_kind) {
    case AJ_SIT_RANGE: {
        if (tp != &PyRangeIter_Type) return -1;
        _PyRangeIterObject *rit = (_PyRangeIterObject *)it;
        if (rit->len <= 0) return 0;
        out->start = (int64_t)rit->start;
        out->step  = (int64_t)rit->step;
        out->rem   = (int64_t)rit->len;
        return 1;
    }
    case AJ_SIT_LIST: {
        if (tp != &PyListIter_Type) return -1;
        _PyListIterObject *lit = (_PyListIterObject *)it;
        if (lit->it_seq == NULL) return 0; /* already exhausted */
        if (!PyList_CheckExact(lit->it_seq)) return -1;
        Py_ssize_t len = PyList_GET_SIZE(lit->it_seq);
        if (lit->it_index < 0 || lit->it_index >= len) return 0;
        out->start = (int64_t)lit->it_index;
        out->rem   = (int64_t)(len - lit->it_index);
        out->ptr   = (void *)lit->it_seq->ob_item;
        out->seq   = (PyObject *)lit->it_seq;
        return 1;
    }
    case AJ_SIT_TUPLE: {
        if (tp != &PyTupleIter_Type) return -1;
        _PyTupleIterObject *tit = (_PyTupleIterObject *)it;
        if (tit->it_seq == NULL) return 0; /* already exhausted */
        if (!PyTuple_CheckExact(tit->it_seq)) return -1;
        Py_ssize_t len = PyTuple_GET_SIZE(tit->it_seq);
        if (tit->it_index < 0 || tit->it_index >= len) return 0;
        out->start = (int64_t)tit->it_index;
        out->rem   = (int64_t)(len - tit->it_index);
        out->ptr   = (void *)tit->it_seq->ob_item;
        out->seq   = (PyObject *)tit->it_seq;
        return 1;
    }
    case AJ_SIT_BYTES: {
        if (tp != &PyBytesIter_Type ||
            tp->tp_basicsize != (Py_ssize_t)sizeof(AJBytesOrBAIterObject))
            return -1;
        AJBytesOrBAIterObject *bit = (AJBytesOrBAIterObject *)it;
        if (bit->it_seq == NULL) return 0; /* already exhausted */
        if (!PyBytes_CheckExact(bit->it_seq)) return -1;
        Py_ssize_t len = PyBytes_GET_SIZE(bit->it_seq);
        if (bit->it_index < 0 || bit->it_index >= len) return 0;
        out->start = (int64_t)bit->it_index;
        out->rem   = (int64_t)(len - bit->it_index);
        out->ptr   = (void *)PyBytes_AS_STRING(bit->it_seq);
        out->seq   = bit->it_seq;
        return 1;
    }
    case AJ_SIT_BYTEARRAY: {
        if (tp != &PyByteArrayIter_Type ||
            tp->tp_basicsize != (Py_ssize_t)sizeof(AJBytesOrBAIterObject))
            return -1;
        AJBytesOrBAIterObject *bait = (AJBytesOrBAIterObject *)it;
        if (bait->it_seq == NULL) return 0; /* already exhausted */
        if (!PyByteArray_CheckExact(bait->it_seq)) return -1;
        uint8_t got_fmt = AJ_BUF_NONE;
        if (!aj_acquire_buffer(tstate, bait->it_seq, &PyByteArray_Type,
                               PyByteArray_Type.tp_version_tag, 0, view_out, &got_fmt))
            return -1;
        *view_acq_out = 1;
        if (got_fmt != AJ_BUF_U8) return -1;
        Py_ssize_t len = view_out->shape[0];
        if (bait->it_index < 0 || bait->it_index >= len) return 0;
        out->start = (int64_t)bait->it_index;
        out->rem   = (int64_t)(len - bait->it_index);
        out->ptr   = view_out->buf;
        out->seq   = bait->it_seq;
        return 1;
    }
    case AJ_SIT_ARRAY: {
        if (!aj_is_supported_array_iter(tstate, it, verified_iter_tp, verified_iter_ver))
            return -1;
        AJArrayIterObject *ait = (AJArrayIterObject *)it;
        if (ait->ao == NULL) return 0;
        uint8_t got_fmt = AJ_BUF_NONE;
        if (!aj_acquire_buffer(tstate, ait->ao, verified_ao_tp, verified_ao_ver,
                               0, view_out, &got_fmt))
            return -1;
        *view_acq_out = 1;
        if (got_fmt != buf_fmt) return -1;
        Py_ssize_t len = view_out->shape[0];
        if (ait->index < 0 || ait->index >= len) return 0;
        out->start = (int64_t)ait->index;
        out->rem   = (int64_t)(len - ait->index);
        out->ptr   = view_out->buf;
        out->seq   = ait->ao;
        return 1;
    }
    default:
        return -1;
    }
}

static inline void
aj_advance_seq_iter(PyObject *it, uint8_t sit_kind, int64_t consumed)
{
    if (consumed <= 0) return;
    switch (sit_kind) {
    case AJ_SIT_RANGE: {
        _PyRangeIterObject *rit = (_PyRangeIterObject *)it;
        rit->start = (long)((__int128)rit->start + (__int128)consumed * (__int128)rit->step);
        rit->len  -= (long)consumed;
        break;
    }
    case AJ_SIT_LIST:
        ((_PyListIterObject *)it)->it_index += (Py_ssize_t)consumed;
        break;
    case AJ_SIT_TUPLE:
        ((_PyTupleIterObject *)it)->it_index += (Py_ssize_t)consumed;
        break;
    case AJ_SIT_BYTES:
    case AJ_SIT_BYTEARRAY:
        ((AJBytesOrBAIterObject *)it)->it_index += (Py_ssize_t)consumed;
        break;
    case AJ_SIT_ARRAY:
        ((AJArrayIterObject *)it)->index += (Py_ssize_t)consumed;
        break;
    default:
        break;
    }
}

/* Emit load/unbox of element from sequence iterator `slot` (0 = X_RSTA/X_RSTP, 1 = ctx.iter1_*)
 * into `dst_reg`. Clobbers ONLY X_TMP0..X_TMP4 and writes ONLY `dst_reg`. */
static void
a_emit_seq_iter_load(Arm64Asm *a, const AngeloJitCode *jc, int slot,
                     uint8_t sit_kind, uint8_t buf_fmt, uint8_t elem_type,
                     int dst_reg, int deopt_lbl)
{
    int base_reg, idx_reg;
    if (slot == 0) {
        if (sit_kind == AJ_SIT_RANGE) {
            a_mov(a, dst_reg, X_RSTA);
            return;
        }
        base_reg = X_RSTP;
        idx_reg = X_RSTA;
    }
    else {
        if (sit_kind == AJ_SIT_RANGE) {
            a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, iter0_orig_len));
            a_sub(a, X_TMP0, X_TMP0, X_RLEN);
            a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, iter1_step));
            a_mul(a, X_TMP0, X_TMP0, X_TMP1);
            a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, iter1_start));
            a_add(a, dst_reg, X_TMP1, X_TMP0);
            return;
        }
        a_ldr(a, X_TMP4, X_CTX, offsetof(AngeloJitCtx, iter1_idx_end));
        a_sub(a, X_TMP4, X_TMP4, X_RLEN);
        a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, iter1_ptr));
        base_reg = X_TMP1;
        idx_reg = X_TMP4;
    }

    if (sit_kind == AJ_SIT_LIST || sit_kind == AJ_SIT_TUPLE) {
        a_ldr_idx8(a, X_TMP0, base_reg, idx_reg);
        int hreg = (elem_type == AJ_T_FLOAT) ? jc->hoist_pyfloat_reg : jc->hoist_pylong_reg;
        a_emit_unbox_obj_ex(a, X_TMP0, elem_type == AJ_T_FLOAT, dst_reg, hreg, deopt_lbl);
        return;
    }

    /* Raw typed buffer (BYTES / BYTEARRAY / ARRAY) */
    switch (buf_fmt) {
    case AJ_BUF_F64:
        a_ldr_d_idx8(a, dst_reg, base_reg, idx_reg);
        break;
    case AJ_BUF_F32:
        a_ldr_s_idx4(a, dst_reg, base_reg, idx_reg);
        a_fcvt_ds(a, dst_reg, dst_reg);
        break;
    case AJ_BUF_I64:
        a_ldr_idx8(a, dst_reg, base_reg, idx_reg);
        break;
    case AJ_BUF_I32:
        a_ldrsw_idx4(a, dst_reg, base_reg, idx_reg);
        break;
    case AJ_BUF_U8:
        a_ldrb_idx(a, dst_reg, base_reg, idx_reg);
        break;
    case AJ_BUF_I8:
        a_ldrsb_idx(a, dst_reg, base_reg, idx_reg);
        break;
    default:
        break;
    }
}

/* Classify exact genuine builtin or stdlib math C function (unfakeable). */
static uint8_t
aj_classify_intrinsic(PyThreadState *tstate, PyObject *obj)
{
    if (obj == NULL) return AJ_INT_NONE;
    if (obj == (PyObject *)&PyRange_Type) {
        return AJ_INT_RANGE;
    }
    if (obj == (PyObject *)&PyFloat_Type) {
        return AJ_INT_FLOAT;
    }
    if (obj == (PyObject *)&PyLong_Type) {
        return AJ_INT_INT;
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

/* Emit virtualized range(start, stop[, step]) into ctx->inner_{start,step,len}[depth]
 * (or directly into X_RSTA/X_RSTP/X_RLEN when use_regs != 0).
 * Guarantees step != 0, len in [0, INT64_MAX], and start + len * step in [INT64_MIN, INT64_MAX]. */
static void
a_emit_vrange_setup(Arm64Asm *a, int depth, int use_regs, int nargs, const int *arg_regs, int deopt_lbl)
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
    if (use_regs) {
        a_mov(a, X_RSTA, X_TMP0);
        a_mov(a, X_RSTP, X_TMP2);
        a_mov(a, X_RLEN, X_TMP3);
    }
    else {
        a_str(a, X_TMP0, X_CTX, off_sta);
        a_str(a, X_TMP2, X_CTX, off_stp);
        a_str(a, X_TMP3, X_CTX, off_len);
    }
}

/* Emit loop-invariant BCE check (both bare cont[iv] and affine cont[base + iv + off])
 * at inner FOR_ITER_RANGE entry (after inner_* stored).
 * If range is empty (len <= 0), skips cleanly. If any BCE'd container is out of [0, len)
 * or overflows int64, branches cleanly to LBL_INNER_HDR_DEOPT(lid). */
static void
a_emit_inner_bce_guard(Arm64Asm *a, const AngeloJitCode *jc, const AJInnerLoop *il, int lid)
{
    if (il->bce_cont_mask == 0 && il->n_affine_bce == 0) return;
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
    if (il->bce_cont_mask != 0) {
        /* Verify min_i >= 0 */
        a_cmp_imm(a, X_TMP5, 0);
        a_bcond(a, CC_LT, LBL_INNER_HDR_DEOPT(lid));
        /* Verify max_i < cont_len[ci] for every bare BCE'd container */
        for (int ci = 0; ci < AJ_MAX_CONTAINERS; ci++) {
            if ((il->bce_cont_mask & (1U << ci)) == 0) continue;
            a_ldr(a, X_TMP6, X_CTX, offsetof(AngeloJitCtx, cont_len) + (size_t)ci * 8U);
            a_cmp(a, X_TMP4, X_TMP6);
            a_bcond(a, CC_GE, LBL_INNER_HDR_DEOPT(lid));
        }
    }
    /* Verify every affine BCE requirement: 0 <= base + const_off + min_i <= base + const_off + max_i < cont_len (no int64 overflow!) */
    for (int k = 0; k < il->n_affine_bce; k++) {
        const AJAffineBCE *ab = &il->affine_bce[k];
        if (ab->base_local >= 0) {
            a_load_local(a, jc, ab->base_local, X_TMP0);
        }
        else {
            a_mov_imm64(a, X_TMP0, 0);
        }
        if (ab->const_off != 0) {
            a_mov_imm64(a, X_TMP1, (int64_t)ab->const_off);
            a_adds(a, X_TMP0, X_TMP0, X_TMP1);
            a_bcond(a, CC_VS, LBL_INNER_HDR_DEOPT(lid));
        }
        a_adds(a, X_TMP1, X_TMP0, X_TMP5); /* base + const_off + min_i */
        a_bcond(a, CC_VS, LBL_INNER_HDR_DEOPT(lid));
        a_cmp_imm(a, X_TMP1, 0);
        a_bcond(a, CC_LT, LBL_INNER_HDR_DEOPT(lid));
        a_adds(a, X_TMP1, X_TMP0, X_TMP4); /* base + const_off + max_i */
        a_bcond(a, CC_VS, LBL_INNER_HDR_DEOPT(lid));
        a_ldr(a, X_TMP6, X_CTX, offsetof(AngeloJitCtx, cont_len) + (size_t)ab->cont_idx * 8U);
        a_cmp(a, X_TMP1, X_TMP6);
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
    uint8_t is_local;        /* 1 iff value came directly from LOAD_FAST* / STORE_FAST_LOAD_FAST */
    uint8_t is_fresh;        /* 1 iff CPython guarantees a fresh object (or bool/small-int singleton) */
    uint8_t iter_src;        /* 0=none, 1=outer iter0 list/tuple elem, 2=outer iter1 list/tuple elem */
    int16_t origin;          /* whole-func provenance: -2=unknown, -1=fresh, 0..5=arg, >=1024=co_consts */
    uint8_t cont_idx;
    uint8_t method_guard_idx;
    uint8_t intrinsic_id;
    uint8_t src_kind;        /* AJSrcKind for AJ_T_MODULE */
    uint8_t src_idx;         /* local/deref/global idx for AJ_T_MODULE */
    uint8_t inner_lid;       /* AJInnerLoop index for AJ_T_VRANGE / AJ_T_VRANGE_IT */
    int8_t  iv_loop_id;      /* -1=none, 0=outer range IV, 1+lid=inner range IV */
    uint8_t affine_base_p1;  /* 0=no base local, 1+local_idx=invariant int base local */
    int32_t affine_const_off;/* constant offset added to iv */
    int     is_const_i64;
    int64_t const_i64;
} AJStackVal;

static inline void
aj_clear_val_meta(AJStackVal *v)
{
    v->is_local = 0;
    v->iter_src = 0;
    v->origin = -1;
    v->is_const_i64 = 0;
    v->const_i64 = 0;
    v->iv_loop_id = -1;
    v->affine_base_p1 = 0;
    v->affine_const_off = 0;
}

static inline int
aj_add_affine_bce(AJAffineBCE *arr, int *count, uint8_t cont_idx, int8_t base_local, int32_t const_off)
{
    for (int i = 0; i < *count; i++) {
        if (arr[i].cont_idx == cont_idx &&
            arr[i].base_local == base_local &&
            arr[i].const_off == const_off)
        {
            return 1;
        }
    }
    if (*count >= AJ_MAX_AFFINE_BCE) return 0;
    arr[*count].cont_idx = cont_idx;
    arr[*count].base_local = base_local;
    arr[*count].const_off = const_off;
    (*count)++;
    return 1;
}

static inline int
aj_has_affine_bce(const AJAffineBCE *arr, int count, uint8_t cont_idx, int8_t base_local, int32_t const_off)
{
    for (int i = 0; i < count; i++) {
        if (arr[i].cont_idx == cont_idx &&
            arr[i].base_local == base_local &&
            arr[i].const_off == const_off)
        {
            return 1;
        }
    }
    return 0;
}

static inline int
aj_is_invariant_int_local(const AngeloJitCode *jc, int8_t iv_loop_id, uint8_t local_idx)
{
    if (local_idx >= jc->nlocals || jc->local_types[local_idx] != AJ_T_INT) return 0;
    if (iv_loop_id == 0) {
        return (jc->outer_written_locals_mask & (1U << local_idx)) == 0;
    }
    if (iv_loop_id > 0 && iv_loop_id - 1 < jc->n_inner_loops) {
        return (jc->inner_loops[iv_loop_id - 1].written_locals_mask & (1U << local_idx)) == 0;
    }
    return 0;
}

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

    case AJ_INT_FLOAT: {
        if (nargs != 1) return 0;
        uint8_t t = args[0].type;
        if (dst_d > 7) return 0;
        if (t == AJ_T_FLOAT) {
            if (a != NULL) a_fmov(a, dst_d, arg_regs[0]);
        }
        else if (t == AJ_T_INT || t == AJ_T_BOOL) {
            /* Hardware SCVTF uses IEEE-754 round-to-nearest-even for all int64,
             * matching PyLong_AsDouble bit-for-bit without faulting. */
            if (a != NULL) a_scvtf(a, dst_d, arg_regs[0]);
        }
        else {
            return 0;
        }
        ret_val_out->type = AJ_T_FLOAT;
        *ret_reg_out = dst_d;
        return 1;
    }

    case AJ_INT_INT: {
        if (nargs != 1) return 0;
        uint8_t t = args[0].type;
        if (dst_x > 7) return 0;
        if (t == AJ_T_INT || t == AJ_T_BOOL) {
            if (a != NULL) a_mov(a, dst_x, arg_regs[0]);
        }
        else if (t == AJ_T_FLOAT) {
            *faulted_out = 1;
            if (a != NULL) {
                a_frintz(a, D_TMP0, arg_regs[0]);
                a_mov_f64(a, D_TMP1, -9223372036854775808.0);
                a_fcmp(a, D_TMP0, D_TMP1);
                a_bcond(a, CC_LT, deopt_lbl);
                a_mov_f64(a, D_TMP1, 9223372036854775808.0);
                a_fcmp(a, D_TMP0, D_TMP1);
                a_bcond(a, CC_PL, deopt_lbl);
                a_fcvtzs(a, dst_x, D_TMP0);
            }
        }
        else {
            return 0;
        }
        ret_val_out->type = AJ_T_INT;
        *ret_reg_out = dst_x;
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
        if (merge_stk[tgt][k].iv_loop_id != stk[k].iv_loop_id ||
            merge_stk[tgt][k].affine_base_p1 != stk[k].affine_base_p1 ||
            merge_stk[tgt][k].affine_const_off != stk[k].affine_const_off)
        {
            merge_stk[tgt][k].iv_loop_id = -1;
            merge_stk[tgt][k].affine_base_p1 = 0;
            merge_stk[tgt][k].affine_const_off = 0;
        }
        if (merge_stk[tgt][k].is_local != stk[k].is_local ||
            merge_stk[tgt][k].local_idx != stk[k].local_idx)
        {
            merge_stk[tgt][k].is_local = 0;
            merge_stk[tgt][k].is_fresh = 0;
        }
        if (!stk[k].is_fresh) {
            merge_stk[tgt][k].is_fresh = 0;
        }
        if (merge_stk[tgt][k].iter_src != stk[k].iter_src) {
            merge_stk[tgt][k].iter_src = 0;
        }
        if (merge_stk[tgt][k].origin != stk[k].origin) {
            merge_stk[tgt][k].origin = -2;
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
    int caller_always_written,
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
        cloc[li].is_fresh = (cloc[li].type == AJ_T_BOOL) ? 1 : 0;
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
    int callee_seen_branch = 0;
    int ret_all_fresh = 1;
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
            cloc[arg].is_fresh = (v.type == AJ_T_BOOL) ? 1 : 0;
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
            cloc[st].is_fresh = (v.type == AJ_T_BOOL) ? 1 : 0;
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
                cloc[pair[k]].is_fresh = (v.type == AJ_T_BOOL) ? 1 : 0;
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
                stk[sp].is_fresh = _PY_IS_SMALL_INT(iv) ? 1 : 0;
                sreg[sp] = next_x;
                if (a != NULL) a_mov_imm64(a, next_x, iv);
            }
            else if (PyBool_Check(c)) {
                if (next_x > 7) return 0;
                stk[sp].type = AJ_T_BOOL;
                stk[sp].is_fresh = 1;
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
        case CALL_BUILTIN_FAST_WITH_KEYWORDS:
        case CALL_BUILTIN_CLASS: {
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
            uint8_t ciid = stk[mpos].intrinsic_id;
            if (ciid == AJ_INT_LEN || ciid == AJ_INT_MATH_SQRT || ciid == AJ_INT_MATH_FABS ||
                ciid == AJ_INT_MATH_FMA ||
                ((ciid == AJ_INT_MATH_FLOOR || ciid == AJ_INT_MATH_CEIL ||
                  ciid == AJ_INT_MATH_TRUNC || ciid == AJ_INT_INT) &&
                 cnargs == 1 && stk[mpos + 2].type != AJ_T_INT) ||
                (ciid == AJ_INT_FLOAT && cnargs == 1 && stk[mpos + 2].type != AJ_T_FLOAT))
            {
                rv.is_fresh = 1;
            }
            sp = mpos;
            stk[sp] = rv;
            sreg[sp] = rreg;
            sp++;
            break;
        }

        case COPY: {
            if (arg == 0 || arg > sp || sp >= AJ_MAX_STACK) return 0;
            /* Duplicating a stack value means a single CPython object would be shared
             * across both uses (e.g. walrus `[(y := x*2) for x in xs]`), so clear is_fresh
             * on both source and copy to preserve exact `is` identity in LIST_APPEND! */
            stk[sp - arg].is_fresh = 0;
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
            v->is_fresh = 1;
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
            stk[sp - 1].is_fresh = 1;
            if (a != NULL) a_mvn(a, sreg[sp - 1], sreg[sp - 1]);
            break;

        case UNARY_NOT: {
            if (sp < 1) return 0;
            AJStackVal v = stk[sp - 1];
            stk[sp - 1].is_const_i64 = 0;
            stk[sp - 1].is_fresh = 1;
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
            stk[sp - 1].is_fresh = 1;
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
            if (!val.is_fresh) return 0;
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
            if (a == NULL && caller_always_written && !callee_seen_branch) {
                jc->slot_always_written |= (uint8_t)(1U << sidx);
            }
            if (a != NULL) {
                a_store_slot(a, jc, sidx, sreg[sp - 2]);
                if ((jc->slot_cond_written & (1U << sidx)) != 0) {
                    a_emit_mark_written(a, 1ULL << (32 + sidx));
                }
            }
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
            stk[sp].is_fresh = (objv.type == AJ_T_BUFFER) ? 1 : 0;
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
                stk[sp].is_fresh = 1;
                sreg[sp] = dst;
                sp++;
            }
            else if ((lhs.type == AJ_T_INT || lhs.type == AJ_T_BOOL) &&
                     (rhs.type == AJ_T_INT || rhs.type == AJ_T_BOOL))
            {
                if (base_op == NB_POWER || base_op == NB_MATRIX_MULTIPLY) return 0;
                int no_fault = (base_op == NB_AND || base_op == NB_OR || base_op == NB_XOR ||
                                (base_op == NB_RSHIFT && rhs.is_const_i64 && rhs.const_i64 >= 0));
                if (!no_fault) {
                    *callee_faulted_out = 1;
                }
                if (a != NULL) {
                    if (!a_emit_int_binop_ex(a, base_op, lr, lr, rr,
                                             rhs.is_const_i64, rhs.const_i64, deopt_lbl))
                        return 0;
                }
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = (lhs.type == AJ_T_BOOL && rhs.type == AJ_T_BOOL &&
                                (base_op == NB_AND || base_op == NB_OR || base_op == NB_XOR))
                               ? AJ_T_BOOL : AJ_T_INT;
                stk[sp].iv_loop_id = -1;
                /* CPython long_rem / long_rshift(x, 0) may return lhs itself (preserving `is`
                 * identity when |a|<|b| with multi-digit operands or a <= -2^30 for >> 0). */
                stk[sp].is_fresh = (base_op != NB_REMAINDER && base_op != NB_RSHIFT) ? 1 : 0;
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
                else if (rhs.is_const_i64 && rhs.const_i64 >= 0 && rhs.const_i64 < 4096) {
                    a_cmp_imm(a, lr, (uint32_t)rhs.const_i64);
                }
                else {
                    a_cmp(a, lr, rr);
                }
                a_cset(a, dst_x, cc);
            }
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = AJ_T_BOOL;
            stk[sp].iv_loop_id = -1;
            stk[sp].is_fresh = 1;
            sreg[sp] = dst_x;
            sp++;
            break;
        }

        case POP_JUMP_IF_FALSE:
        case POP_JUMP_IF_TRUE: {
            callee_seen_branch = 1;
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
            callee_seen_branch = 1;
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
            if (rt != AJ_T_BOOL && !stk[0].is_fresh) ret_all_fresh = 0;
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
            int64_t iv = 0;
            double dv;
            uint8_t rt = AJ_T_UNDEF;
            if (aj_unbox_f64(c, &dv)) rt = AJ_T_FLOAT;
            else if (aj_unbox_i64(c, &iv)) rt = AJ_T_INT;
            else if (PyBool_Check(c)) { rt = AJ_T_BOOL; iv = (c == Py_True) ? 1 : 0; }
            else return 0;
            if (ret_type == AJ_T_UNDEF) ret_type = rt;
            else if (ret_type != rt) return 0;
            if (rt != AJ_T_BOOL && !(rt == AJ_T_INT && _PY_IS_SMALL_INT(iv))) {
                ret_all_fresh = 0;
            }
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
    ret_val_out->is_fresh = (uint8_t)ret_all_fresh;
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

    /* Priority 2: written locals first; for loops hoist type ptrs & container base
     * pointers BEFORE read-only int locals (so px/py/pz stay in regs over outer n!). */
    for (int i = 0; i < jc->nlocals; i++) {
        if (jc->local_reg[i] >= 0) continue;
        if (!jc->local_written[i]) continue;
        uint8_t t = jc->local_types[i];
        if (t == AJ_T_FLOAT && next_fp < AJ_MAX_FLT_PINS) {
            jc->local_reg[i] = (int8_t)(D_PIN0 + next_fp++);
        }
        else if ((t == AJ_T_INT || t == AJ_T_BOOL) && next_ip < AJ_MAX_INT_PINS) {
            jc->local_reg[i] = (int8_t)(X_PIN0 + next_ip++);
        }
    }

    /* Priority 3 (loops only): hoist PyFloat_Type / PyLong_Type and hot container bases! */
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

    /* Priority 4: read-only locals */
    for (int i = 0; i < jc->nlocals; i++) {
        if (jc->local_reg[i] >= 0) continue;
        if (!jc->local_read[i] || jc->local_written[i]) continue;
        uint8_t t = jc->local_types[i];
        if (t == AJ_T_FLOAT && next_fp < AJ_MAX_FLT_PINS) {
            jc->local_reg[i] = (int8_t)(D_PIN0 + next_fp++);
        }
        else if ((t == AJ_T_INT || t == AJ_T_BOOL) && next_ip < AJ_MAX_INT_PINS) {
            jc->local_reg[i] = (int8_t)(X_PIN0 + next_ip++);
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

    if (jc->loop_kind != AJ_LOOP_WHILE) {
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
    if (jc->loop_kind != AJ_LOOP_WHILE) {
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
    if (jc->local_cond_written != 0 || jc->slot_cond_written != 0) {
        a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, written_mask));
        a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, snap_written_mask) + (size_t)depth * 8U);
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

    /* 5. Count writes & reads of each local & build per-loop written masks for IV & affine BCE */
    int write_cnt[AJ_MAX_LOCALS];
    int read_cnt[AJ_MAX_LOCALS];
    memset(write_cnt, 0, sizeof(write_cnt));
    memset(read_cnt, 0, sizeof(read_cnt));
    jc->outer_written_locals_mask = 0;
    for (int i = 0; i < jc->n_inner_loops; i++) jc->inner_loops[i].written_locals_mask = 0;
    for (int pc = start_pc; pc < end_pc; ) {
        uint8_t op = bc[pc].op.code;
        uint8_t arg = bc[pc].op.arg;
        int sz = aj_instr_size(op);
        uint32_t wmask = 0;
        if (op == LOAD_FAST || op == LOAD_FAST_CHECK) {
            if (arg < AJ_MAX_LOCALS) read_cnt[arg]++;
        }
        else if (op == LOAD_FAST_LOAD_FAST) {
            uint8_t l1 = arg >> 4, l2 = arg & 15;
            if (l1 < AJ_MAX_LOCALS) read_cnt[l1]++;
            if (l2 < AJ_MAX_LOCALS) read_cnt[l2]++;
        }
        else if (op == STORE_FAST) {
            if (arg < AJ_MAX_LOCALS) { write_cnt[arg]++; wmask |= (1U << arg); }
        }
        else if (op == STORE_FAST_LOAD_FAST) {
            uint8_t st = arg >> 4, ld = arg & 15;
            if (st < AJ_MAX_LOCALS) { write_cnt[st]++; wmask |= (1U << st); }
            if (ld < AJ_MAX_LOCALS) read_cnt[ld]++;
        }
        else if (op == STORE_FAST_STORE_FAST) {
            uint8_t s1 = arg >> 4, s2 = arg & 15;
            if (s1 < AJ_MAX_LOCALS) { write_cnt[s1]++; wmask |= (1U << s1); }
            if (s2 < AJ_MAX_LOCALS) { write_cnt[s2]++; wmask |= (1U << s2); }
        }
        if (wmask != 0) {
            jc->outer_written_locals_mask |= wmask;
            for (int i = 0; i < jc->n_inner_loops; i++) {
                if (pc >= jc->inner_loops[i].hdr_pc && pc < jc->inner_loops[i].back_end_pc) {
                    jc->inner_loops[i].written_locals_mask |= wmask;
                }
            }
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
                if (read_cnt[iv] == 1) jc->local_fresh_mask |= (1U << iv);
            }
        }
    }
    else if (jc->loop_kind == AJ_LOOP_LIST || jc->loop_kind == AJ_LOOP_TUPLE) {
        int p1 = start_pc + aj_instr_size(bc[start_pc].op.code);
        if (p1 < end_pc) {
            uint8_t op1 = bc[p1].op.code;
            uint8_t lv = 0xFF;
            if (op1 == STORE_FAST) lv = bc[p1].op.arg;
            else if (op1 == STORE_FAST_LOAD_FAST) lv = bc[p1].op.arg >> 4;
            if (lv < jc->nlocals && write_cnt[lv] == 1) {
                jc->iter_target_local[0] = lv;
            }
        }
    }
    else if (jc->loop_kind == AJ_LOOP_SEQBUF) {
        int p1 = start_pc + aj_instr_size(bc[start_pc].op.code);
        if (p1 < end_pc) {
            uint8_t op1 = bc[p1].op.code;
            uint8_t lv = 0xFF;
            if (op1 == STORE_FAST) lv = bc[p1].op.arg;
            else if (op1 == STORE_FAST_LOAD_FAST) lv = bc[p1].op.arg >> 4;
            if (lv < jc->nlocals && write_cnt[lv] == 1 && read_cnt[lv] == 1) {
                jc->local_fresh_mask |= (1U << lv);
            }
        }
    }
    else if (jc->loop_kind == AJ_LOOP_ENUMERATE || jc->loop_kind == AJ_LOOP_ZIP2) {
        int p1 = start_pc + aj_instr_size(bc[start_pc].op.code);
        if (p1 < end_pc) {
            int p2 = p1 + aj_instr_size(bc[p1].op.code); /* after UNPACK_SEQUENCE 2 */
            uint8_t v0 = 0xFF, v1 = 0xFF;
            if (p2 < end_pc && bc[p2].op.code == STORE_FAST_STORE_FAST) {
                v0 = bc[p2].op.arg >> 4;
                v1 = bc[p2].op.arg & 15;
            }
            else if (p2 < end_pc && bc[p2].op.code == STORE_FAST) {
                v0 = bc[p2].op.arg;
                int p3 = p2 + aj_instr_size(bc[p2].op.code);
                if (p3 < end_pc && (bc[p3].op.code == STORE_FAST || bc[p3].op.code == STORE_FAST_LOAD_FAST)) {
                    v1 = (bc[p3].op.code == STORE_FAST) ? bc[p3].op.arg : (bc[p3].op.arg >> 4);
                }
            }
            int s0_fresh = (jc->loop_kind == AJ_LOOP_ENUMERATE) ||
                           (jc->iter0_sit_kind != AJ_SIT_LIST && jc->iter0_sit_kind != AJ_SIT_TUPLE);
            int s1_fresh = (jc->loop_kind == AJ_LOOP_ENUMERATE)
                           ? (jc->iter0_sit_kind != AJ_SIT_LIST && jc->iter0_sit_kind != AJ_SIT_TUPLE)
                           : (jc->iter1_sit_kind != AJ_SIT_LIST && jc->iter1_sit_kind != AJ_SIT_TUPLE);
            if (s0_fresh && v0 < jc->nlocals && write_cnt[v0] == 1 && read_cnt[v0] == 1)
                jc->local_fresh_mask |= (1U << v0);
            if (s1_fresh && v1 < jc->nlocals && write_cnt[v1] == 1 && read_cnt[v1] == 1)
                jc->local_fresh_mask |= (1U << v1);
            if (jc->loop_kind == AJ_LOOP_ENUMERATE) {
                if (!s1_fresh && v1 < jc->nlocals && write_cnt[v1] == 1) {
                    jc->iter_target_local[0] = v1;
                }
            }
            else {
                if (!s0_fresh && v0 < jc->nlocals && write_cnt[v0] == 1) {
                    jc->iter_target_local[0] = v0;
                }
                if (!s1_fresh && v1 < jc->nlocals && write_cnt[v1] == 1) {
                    jc->iter_target_local[1] = v1;
                }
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
                il->iv_single_read = (read_cnt[iv] == 1) ? 1 : 0;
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
    if (jc->n_inner_loops != 0 || jc->nslots != 0 || jc->nguards != 0 || jc->has_list_append) return;

    _Py_CODEUNIT *bc = _PyCode_CODE(code);
    int body_pc = start_pc + aj_instr_size(bc[start_pc].op.code);
    if (jc->loop_kind == AJ_LOOP_ENUMERATE || jc->loop_kind == AJ_LOOP_ZIP2) {
        if (body_pc >= end_pc) return;
        body_pc += aj_instr_size(bc[body_pc].op.code); /* skip UNPACK_SEQUENCE 2 */
    }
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

    /* Pattern 1: FOR_ITER_LIST / FOR_ITER_TUPLE / FOR_ITER_SEQBUF sum:
     *   (STORE_FAST x; LOAD_FAST_LOAD_FAST(s, x) | STORE_FAST x; LOAD_FAST s; LOAD_FAST x |
     *    STORE_FAST_LOAD_FAST(x, s); LOAD_FAST x); BINARY_OP*(+ / +=); STORE_FAST s; JUMP_BACKWARD */
    if (jc->loop_kind == AJ_LOOP_LIST || jc->loop_kind == AJ_LOOP_TUPLE ||
        jc->loop_kind == AJ_LOOP_SEQBUF)
    {
        int pc = body_pc;
        uint8_t x_loc = 0xFF, s_loc = 0xFF, r_loc = 0xFF;
        if (pc < end_pc && bc[pc].op.code == STORE_FAST_LOAD_FAST) {
            x_loc = bc[pc].op.arg >> 4;
            s_loc = bc[pc].op.arg & 15;
            pc += aj_instr_size(bc[pc].op.code);
            if (pc >= end_pc || (bc[pc].op.code != LOAD_FAST && bc[pc].op.code != LOAD_FAST_CHECK)) return;
            r_loc = bc[pc].op.arg;
            pc += aj_instr_size(bc[pc].op.code);
        }
        else if (pc < end_pc && bc[pc].op.code == STORE_FAST) {
            x_loc = bc[pc].op.arg;
            pc += aj_instr_size(bc[pc].op.code);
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

    /* Pattern 4: AJ_LOOP_ZIP2 float dot product: for a, b in zip(xs, ys): s += a * b */
    if (jc->loop_kind == AJ_LOOP_ZIP2 &&
        jc->iter_elem_type == AJ_T_FLOAT && jc->iter1_elem_type == AJ_T_FLOAT &&
        jc->iter0_sit_kind != AJ_SIT_RANGE && jc->iter1_sit_kind != AJ_SIT_RANGE)
    {
        int pc = body_pc;
        uint8_t a_loc = 0xFF, b_loc = 0xFF;
        if (pc < end_pc && bc[pc].op.code == STORE_FAST_STORE_FAST) {
            a_loc = bc[pc].op.arg >> 4;
            b_loc = bc[pc].op.arg & 15;
            pc += aj_instr_size(bc[pc].op.code);
        }
        else if (pc < end_pc && bc[pc].op.code == STORE_FAST) {
            a_loc = bc[pc].op.arg;
            pc += aj_instr_size(bc[pc].op.code);
            if (pc >= end_pc || bc[pc].op.code != STORE_FAST) return;
            b_loc = bc[pc].op.arg;
            pc += aj_instr_size(bc[pc].op.code);
        }
        else return;
        if (a_loc == b_loc || a_loc >= jc->nlocals || b_loc >= jc->nlocals) return;

        /* Expect loads of (s, a, b) or (s, b, a) via LOAD_FAST* / LOAD_FAST_LOAD_FAST */
        uint8_t lds[3] = { 0xFF, 0xFF, 0xFF };
        int nld = 0;
        while (nld < 3 && pc < end_pc) {
            uint8_t lop = bc[pc].op.code;
            if (lop == LOAD_FAST_LOAD_FAST && nld <= 1) {
                lds[nld++] = bc[pc].op.arg >> 4;
                lds[nld++] = bc[pc].op.arg & 15;
                pc += aj_instr_size(lop);
            }
            else if (lop == LOAD_FAST || lop == LOAD_FAST_CHECK) {
                lds[nld++] = bc[pc].op.arg;
                pc += aj_instr_size(lop);
            }
            else break;
        }
        if (nld != 3) return;
        uint8_t s_loc = lds[0];
        if (s_loc >= jc->nlocals || s_loc == a_loc || s_loc == b_loc ||
            jc->local_types[s_loc] != AJ_T_FLOAT) return;
        if (!((lds[1] == a_loc && lds[2] == b_loc) || (lds[1] == b_loc && lds[2] == a_loc)))
            return;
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
        jc->unroll_kind = 4;
        jc->unroll_acc_local = s_loc;
        jc->unroll_c0 = a_loc;
        jc->unroll_c1 = b_loc;
        jc->unroll_op = (lds[1] == b_loc) ? 1 : 0; /* preserve exact NaN payload order (a*b vs b*a) */
    }
}

static int
aj_is_cont_affine_bce(const AngeloJitCode *jc, int lid, uint8_t ci, int8_t base_loc, int32_t const_off)
{
    if (base_loc < 0 && const_off == 0) {
        uint8_t mask = (lid < 0) ? jc->outer_bce_cont_mask : jc->inner_loops[lid].bce_cont_mask;
        return (mask & (1U << ci)) != 0;
    }
    if (lid < 0) {
        return aj_has_affine_bce(jc->outer_affine_bce, jc->n_outer_affine_bce, ci, base_loc, const_off);
    }
    return aj_has_affine_bce(jc->inner_loops[lid].affine_bce, jc->inner_loops[lid].n_affine_bce,
                             ci, base_loc, const_off);
}

static int
aj_find_cont_by_src(const AngeloJitCode *jc, uint8_t src_kind, uint8_t src_idx)
{
    for (int c = 0; c < jc->nconts; c++) {
        if (jc->conts[c].src_kind == src_kind && jc->conts[c].src_idx == src_idx) {
            return c;
        }
    }
    return -1;
}

/* Symbolic single-block NEON vector kernel detector for BOTH inner (lid >= 0) and
 * outer (lid < 0) FOR_ITER_RANGE loops. Detects:
 *   - AJ_VEC_SAXPY : C[cbase+j] op= (scalar * B[bbase+j] | B[bbase+j] | scalar)
 *   - AJ_VEC_BINOP : C[cbase+j] = (A[abase+j] op B[bbase+j] | A op scalar | scalar op A)
 *   - AJ_VEC_NBODY : dx=xi-px[j]; dy=yi-py[j]; dz=zi-pz[j]; energy += 1.0/math.sqrt(dx^2+dy^2+dz^2+eps)
 *   - AJ_VEC_SQRT  : s += math.sqrt(a[i] [+ const])
 * Every detected kernel is 100% IEEE-754 bit-exact (NO auto-FMA, NO reduction reassociation!). */
static void
aj_detect_vec_kernel(const AngeloJitCode *jc, PyCodeObject *code,
                     int hdr_pc, int back_end_pc, int lid, AJVecSpec *out)
{
    memset(out, 0, sizeof(*out));
    if (jc->has_list_append) return;
    uint8_t iv = (lid < 0) ? jc->outer_iv_local : jc->inner_loops[lid].iv_local;
    if (iv == 0xFF) return;
    if (lid < 0 && (jc->loop_kind != AJ_LOOP_RANGE || jc->n_inner_loops != 0 || jc->nslots != 0 || jc->nguards != 0))
        return;
    if (lid >= 0 && (!jc->inner_loops[lid].is_for_range || jc->nslots != 0 || jc->nguards != 0))
        return;
    /* Reject if this loop contains any nested inner loop */
    if (lid >= 0) {
        for (int k = 0; k < jc->n_inner_loops; k++) {
            if (k != lid && jc->inner_loops[k].hdr_pc > hdr_pc && jc->inner_loops[k].hdr_pc < back_end_pc)
                return;
        }
    }

    _Py_CODEUNIT *bc = _PyCode_CODE(code);
    int body_pc = hdr_pc + aj_instr_size(bc[hdr_pc].op.code);
    /* Verify single basic block ending with JUMP_BACKWARD to hdr_pc */
    int back_pc = -1;
    for (int pc = body_pc; pc < back_end_pc; ) {
        uint8_t op = bc[pc].op.code;
        int sz = aj_instr_size(op);
        if (op == EXTENDED_ARG || op == POP_JUMP_IF_FALSE || op == POP_JUMP_IF_TRUE || op == JUMP_FORWARD)
            return;
        if (op == JUMP_BACKWARD || op == JUMP_BACKWARD_NO_INTERRUPT) {
            int tgt = pc + sz - (int)bc[pc].op.arg;
            if (tgt != hdr_pc || back_pc >= 0) return;
            back_pc = pc;
            break;
        }
        pc += sz;
    }
    if (back_pc < 0) return;

    uint32_t wmask = (lid < 0) ? jc->outer_written_locals_mask : jc->inner_loops[lid].written_locals_mask;

    enum {
        SV_NONE = 0,
        SV_IV,
        SV_INV_INT,
        SV_CONST_I64,
        SV_AFFINE,
        SV_CONT,
        SV_LOAD,
        SV_INV_FLT,
        SV_ACC_FLT,       /* read of written float accumulator local (s / energy) */
        SV_SCALED_LOAD,   /* scalar * B[idx] or B[idx] * scalar */
        SV_SAXPY_VAL,     /* C[idx] op= (scalar*B | B | scalar) */
        SV_BINOP_VAL,     /* A[idx] op B[idx] | A[idx] op scalar | scalar op A[idx] */
        SV_MOD_MATH,
        SV_INTR_SQRT,
        SV_NULL,
        SV_SQRT_ARG,      /* a[i] + const (for AJ_VEC_SQRT) */
        SV_SQRT_RES,      /* math.sqrt(a[i] [+ const]) */
        SV_SQRT_ACC,      /* s + math.sqrt(...) */
        SV_NB_DIFF,       /* xi - px[j] */
        SV_NB_DIFF_LOC,   /* loaded dx/dy/dz local */
        SV_NB_SQ,         /* dx*dx */
        SV_NB_SUM2,       /* dx*dx + dy*dy */
        SV_NB_SUM3,       /* dx*dx + dy*dy + dz*dz */
        SV_NB_D2,         /* dx*dx + dy*dy + dz*dz + eps */
        SV_NB_SQRT,       /* math.sqrt(d2) */
        SV_NB_RECIP,      /* 1.0 / math.sqrt(d2) */
        SV_NB_ACC,        /* energy + recip */
    };
    typedef struct {
        int      kind;
        uint8_t  c0, c1;
        int8_t   b0, b1;
        int32_t  o0, o1;
        uint8_t  loc;
        uint8_t  acc_op;
        uint8_t  has_scalar, scalar_is_const, scalar_local, scalar_on_left;
        uint8_t  has_src0, has_src1;
        int64_t  ci64;
        double   cf64;
        uint8_t  nb_axis;
    } SymVal;

    SymVal stk[AJ_MAX_STACK];
    int sp = 0;
    memset(&stk[0], 0, sizeof(SymVal));
    stk[0].kind = SV_IV;
    sp = 1;

    /* Track NBODY axis locals: axis 0=dx, 1=dy, 2=dz */
    int nb_count = 0;
    uint8_t nb_xi[3] = {0xFF, 0xFF, 0xFF};
    uint8_t nb_dx[3] = {0xFF, 0xFF, 0xFF};
    uint8_t nb_cont[3] = {0xFF, 0xFF, 0xFF};
    double  nb_eps = 0.0;

    int iv_stored = 0;
    AJVecSpec cand;
    memset(&cand, 0, sizeof(cand));

    for (int pc = body_pc; pc < back_pc; ) {
        uint8_t op = bc[pc].op.code;
        uint8_t arg = bc[pc].op.arg;
        int sz = aj_instr_size(op);
        if (cand.kind != AJ_VEC_NONE) return; /* no trailing ops after final store */

        switch (op) {
        case NOP:
            break;

        case PUSH_NULL:
            if (sp >= AJ_MAX_STACK) return;
            memset(&stk[sp], 0, sizeof(SymVal));
            stk[sp++].kind = SV_NULL;
            break;

        case LOAD_FAST:
        case LOAD_FAST_CHECK:
        case LOAD_FAST_LOAD_FAST: {
            uint8_t pair[2];
            int cnt = 1;
            if (op == LOAD_FAST_LOAD_FAST) { pair[0] = arg >> 4; pair[1] = arg & 15; cnt = 2; }
            else { pair[0] = arg; }
            for (int k = 0; k < cnt; k++) {
                uint8_t li = pair[k];
                if (li >= jc->nlocals || sp >= AJ_MAX_STACK) return;
                memset(&stk[sp], 0, sizeof(SymVal));
                uint8_t lt = jc->local_types[li];
                if (li == iv) {
                    stk[sp].kind = SV_IV;
                }
                else if (lt == AJ_T_INT && (wmask & (1U << li)) == 0) {
                    stk[sp].kind = SV_INV_INT;
                    stk[sp].loc = li;
                }
                else if (lt == AJ_T_BUFFER) {
                    int ci = aj_find_cont_by_src(jc, AJ_SRC_LOCAL, li);
                    if (ci < 0) return;
                    stk[sp].kind = SV_CONT;
                    stk[sp].c0 = (uint8_t)ci;
                }
                else if (lt == AJ_T_FLOAT) {
                    int found_nb = -1;
                    for (int ax = 0; ax < nb_count; ax++) {
                        if (nb_dx[ax] == li) { found_nb = ax; break; }
                    }
                    if (found_nb >= 0) {
                        stk[sp].kind = SV_NB_DIFF_LOC;
                        stk[sp].nb_axis = (uint8_t)found_nb;
                    }
                    else if ((wmask & (1U << li)) == 0) {
                        stk[sp].kind = SV_INV_FLT;
                        stk[sp].loc = li;
                    }
                    else {
                        stk[sp].kind = SV_ACC_FLT;
                        stk[sp].loc = li;
                    }
                }
                else if (lt == AJ_T_MODULE) {
                    stk[sp].kind = SV_MOD_MATH;
                    stk[sp].loc = li;
                    stk[sp].c0 = AJ_SRC_LOCAL;
                }
                else if (lt == AJ_T_INTRINSIC) {
                    int ok_sq = 0;
                    for (int g = 0; g < jc->nlocal_obj_guards; g++) {
                        if (jc->local_obj_guards[g].local_idx == li &&
                            jc->local_obj_guards[g].intrinsic_id == AJ_INT_MATH_SQRT)
                        {
                            ok_sq = 1;
                            break;
                        }
                    }
                    if (!ok_sq) return;
                    stk[sp].kind = SV_INTR_SQRT;
                }
                else {
                    return;
                }
                sp++;
            }
            break;
        }

        case LOAD_DEREF: {
            if (sp >= AJ_MAX_STACK) return;
            int di = -1;
            for (int d = 0; d < jc->nderefs; d++) {
                if (jc->derefs[d].cell_idx == arg) { di = d; break; }
            }
            if (di < 0) return;
            memset(&stk[sp], 0, sizeof(SymVal));
            uint8_t vt = jc->derefs[di].val_type;
            if (vt == AJ_T_BUFFER) {
                stk[sp].kind = SV_CONT;
                stk[sp].c0 = jc->derefs[di].cont_idx;
            }
            else if (vt == AJ_T_MODULE) {
                stk[sp].kind = SV_MOD_MATH;
                stk[sp].loc = (uint8_t)di;
                stk[sp].c0 = AJ_SRC_DEREF;
            }
            else if (vt == AJ_T_INTRINSIC && jc->derefs[di].intrinsic_id == AJ_INT_MATH_SQRT) {
                stk[sp].kind = SV_INTR_SQRT;
            }
            else return;
            sp++;
            break;
        }

        case LOAD_GLOBAL:
        case LOAD_GLOBAL_MODULE:
        case LOAD_GLOBAL_BUILTIN: {
            int push_null = (arg & 1);
            if (sp + 1 + push_null > AJ_MAX_STACK) return;
            PyObject *gn = PyTuple_GET_ITEM(code->co_names, arg >> 1);
            int gi = -1;
            for (int g = 0; g < jc->nglobals; g++) {
                if ((jc->globals[g].kind == AJ_G_MODULE || jc->globals[g].kind == AJ_G_BUILTIN) &&
                    jc->globals[g].name == gn)
                {
                    gi = g;
                    break;
                }
            }
            if (gi < 0) return;
            memset(&stk[sp], 0, sizeof(SymVal));
            uint8_t vt = jc->globals[gi].val_type;
            if (vt == AJ_T_BUFFER) {
                stk[sp].kind = SV_CONT;
                stk[sp].c0 = jc->globals[gi].cont_idx;
            }
            else if (vt == AJ_T_MODULE) {
                stk[sp].kind = SV_MOD_MATH;
                stk[sp].loc = (uint8_t)gi;
                stk[sp].c0 = AJ_SRC_GLOBAL;
            }
            else if (vt == AJ_T_INTRINSIC && jc->globals[gi].intrinsic_id == AJ_INT_MATH_SQRT) {
                stk[sp].kind = SV_INTR_SQRT;
            }
            else return;
            sp++;
            if (push_null) {
                memset(&stk[sp], 0, sizeof(SymVal));
                stk[sp++].kind = SV_NULL;
            }
            break;
        }

        case LOAD_ATTR:
        case LOAD_ATTR_MODULE: {
            if (sp < 1 || stk[sp - 1].kind != SV_MOD_MATH) return;
            int push_null = (arg & 1);
            if (push_null && sp >= AJ_MAX_STACK) return;
            PyObject *an = PyTuple_GET_ITEM(code->co_names, arg >> 1);
            int gi = -1;
            for (int g = 0; g < jc->nglobals; g++) {
                if (jc->globals[g].kind == AJ_G_MOD_ATTR &&
                    jc->globals[g].parent_src == stk[sp - 1].c0 &&
                    jc->globals[g].parent_idx == stk[sp - 1].loc &&
                    jc->globals[g].name == an)
                {
                    gi = g;
                    break;
                }
            }
            if (gi < 0 || jc->globals[gi].val_type != AJ_T_INTRINSIC ||
                jc->globals[gi].intrinsic_id != AJ_INT_MATH_SQRT)
                return;
            memset(&stk[sp - 1], 0, sizeof(SymVal));
            stk[sp - 1].kind = SV_INTR_SQRT;
            if (push_null) {
                memset(&stk[sp], 0, sizeof(SymVal));
                stk[sp++].kind = SV_NULL;
            }
            break;
        }

        case LOAD_CONST: {
            if (sp >= AJ_MAX_STACK) return;
            PyObject *c = PyTuple_GET_ITEM(code->co_consts, arg);
            double dv;
            int64_t ivc;
            memset(&stk[sp], 0, sizeof(SymVal));
            if (aj_unbox_f64(c, &dv)) {
                stk[sp].kind = SV_INV_FLT;
                stk[sp].scalar_is_const = 1;
                stk[sp].cf64 = dv;
            }
            else if (aj_unbox_i64(c, &ivc)) {
                stk[sp].kind = SV_CONST_I64;
                stk[sp].ci64 = ivc;
            }
            else return;
            sp++;
            break;
        }

        case COPY:
            if (arg == 0 || arg > sp || sp >= AJ_MAX_STACK) return;
            stk[sp] = stk[sp - arg];
            sp++;
            break;

        case SWAP: {
            if (arg < 2 || arg > sp) return;
            SymVal tmp = stk[sp - 1];
            stk[sp - 1] = stk[sp - arg];
            stk[sp - arg] = tmp;
            break;
        }

        case STORE_FAST:
        case STORE_FAST_LOAD_FAST: {
            uint8_t st = (op == STORE_FAST) ? arg : (uint8_t)(arg >> 4);
            if (sp < 1) return;
            SymVal v = stk[--sp];
            if (!iv_stored && st == iv && v.kind == SV_IV) {
                iv_stored = 1;
            }
            else if (v.kind == SV_NB_DIFF && nb_count < 3 && st < jc->nlocals &&
                     jc->local_types[st] == AJ_T_FLOAT && st != iv)
            {
                for (int ax = 0; ax < nb_count; ax++) {
                    if (nb_dx[ax] == st) return;
                }
                nb_xi[nb_count] = v.loc;
                nb_dx[nb_count] = st;
                nb_cont[nb_count] = v.c0;
                nb_count++;
            }
            else if (v.kind == SV_NB_ACC && v.loc == st && nb_count == 3 && sp == 0) {
                for (int ax = 0; ax < 3; ax++) {
                    if (nb_dx[ax] == st || nb_xi[ax] == st) return;
                }
                cand.kind = AJ_VEC_NBODY;
                cand.src0_cont = nb_cont[0];
                cand.src1_cont = nb_cont[1];
                cand.src2_cont = nb_cont[2];
                cand.scalar_const = nb_eps;
                cand.aux_locals[0] = nb_xi[0];
                cand.aux_locals[1] = nb_xi[1];
                cand.aux_locals[2] = nb_xi[2];
                cand.aux_locals[3] = nb_dx[0];
                cand.aux_locals[4] = nb_dx[1];
                cand.aux_locals[5] = nb_dx[2];
                cand.aux_locals[6] = st;
            }
            else if (v.kind == SV_SQRT_ACC && v.loc == st && sp == 0) {
                cand.kind = AJ_VEC_SQRT;
                cand.src0_cont = v.c0;
                cand.src0_base_local = v.b0;
                cand.src0_const_off = v.o0;
                cand.has_scalar = v.has_scalar;
                cand.scalar_const = v.cf64;
                cand.aux_locals[0] = st;
            }
            else {
                return;
            }
            if (op == STORE_FAST_LOAD_FAST) {
                uint8_t ld = (uint8_t)(arg & 15);
                if (ld >= jc->nlocals || sp >= AJ_MAX_STACK) return;
                memset(&stk[sp], 0, sizeof(SymVal));
                uint8_t lt = jc->local_types[ld];
                if (ld == iv) stk[sp].kind = SV_IV;
                else if (lt == AJ_T_INT && (wmask & (1U << ld)) == 0) { stk[sp].kind = SV_INV_INT; stk[sp].loc = ld; }
                else if (lt == AJ_T_BUFFER) {
                    int ci = aj_find_cont_by_src(jc, AJ_SRC_LOCAL, ld);
                    if (ci < 0) return;
                    stk[sp].kind = SV_CONT; stk[sp].c0 = (uint8_t)ci;
                }
                else if (lt == AJ_T_FLOAT) {
                    int found_nb = -1;
                    for (int ax = 0; ax < nb_count; ax++) {
                        if (nb_dx[ax] == ld) { found_nb = ax; break; }
                    }
                    if (found_nb >= 0) { stk[sp].kind = SV_NB_DIFF_LOC; stk[sp].nb_axis = (uint8_t)found_nb; }
                    else if ((wmask & (1U << ld)) == 0) { stk[sp].kind = SV_INV_FLT; stk[sp].loc = ld; }
                    else { stk[sp].kind = SV_ACC_FLT; stk[sp].loc = ld; }
                }
                else return;
                sp++;
            }
            break;
        }

        case BINARY_SUBSCR:
        case BINARY_SUBSCR_LIST_INT:
        case BINARY_SUBSCR_TUPLE_INT: {
            if (sp < 2) return;
            SymVal idxv = stk[sp - 1];
            SymVal objv = stk[sp - 2];
            sp -= 2;
            if (objv.kind != SV_CONT) return;
            int8_t bl = -1;
            int32_t co = 0;
            if (idxv.kind == SV_IV) { bl = -1; co = 0; }
            else if (idxv.kind == SV_AFFINE) { bl = idxv.b0; co = idxv.o0; }
            else return;
            const AJContSpec *cs = &jc->conts[objv.c0];
            if (cs->kind != AJ_T_BUFFER || (cs->buf_fmt != AJ_BUF_F64 && cs->buf_fmt != AJ_BUF_F32))
                return;
            if (!aj_is_cont_affine_bce(jc, lid, objv.c0, bl, co)) return;
            memset(&stk[sp], 0, sizeof(SymVal));
            stk[sp].kind = SV_LOAD;
            stk[sp].c0 = objv.c0;
            stk[sp].b0 = bl;
            stk[sp].o0 = co;
            sp++;
            break;
        }

        case STORE_SUBSCR:
        case STORE_SUBSCR_LIST_INT: {
            if (sp != 3) return;
            SymVal idxv = stk[2];
            SymVal objv = stk[1];
            SymVal valv = stk[0];
            sp = 0;
            if (objv.kind != SV_CONT) return;
            int8_t bl = -1;
            int32_t co = 0;
            if (idxv.kind == SV_IV) { bl = -1; co = 0; }
            else if (idxv.kind == SV_AFFINE) { bl = idxv.b0; co = idxv.o0; }
            else return;
            const AJContSpec *cs = &jc->conts[objv.c0];
            if (cs->kind != AJ_T_BUFFER || (cs->buf_fmt != AJ_BUF_F64 && cs->buf_fmt != AJ_BUF_F32))
                return;
            if (!aj_is_cont_affine_bce(jc, lid, objv.c0, bl, co)) return;

            if (valv.kind == SV_SAXPY_VAL &&
                valv.c0 == objv.c0 && valv.b0 == bl && valv.o0 == co)
            {
                cand.kind = AJ_VEC_SAXPY;
                cand.dst_cont = objv.c0;
                cand.dst_base_local = bl;
                cand.dst_const_off = co;
                cand.has_src0 = valv.has_src0;
                cand.src0_cont = valv.c1;
                cand.src0_base_local = valv.b1;
                cand.src0_const_off = valv.o1;
                cand.has_scalar = valv.has_scalar;
                cand.scalar_is_const = valv.scalar_is_const;
                cand.scalar_local = valv.scalar_local;
                cand.scalar_on_left = valv.scalar_on_left;
                cand.scalar_const = valv.cf64;
                cand.acc_op = valv.acc_op;
            }
            else if (valv.kind == SV_BINOP_VAL || valv.kind == SV_SCALED_LOAD) {
                cand.kind = AJ_VEC_BINOP;
                cand.dst_cont = objv.c0;
                cand.dst_base_local = bl;
                cand.dst_const_off = co;
                cand.has_src0 = 1;
                cand.src0_cont = valv.c0;
                cand.src0_base_local = valv.b0;
                cand.src0_const_off = valv.o0;
                cand.has_src1 = (valv.kind == SV_BINOP_VAL) ? valv.has_src1 : 0;
                cand.src1_cont = valv.c1;
                cand.src1_base_local = valv.b1;
                cand.src1_const_off = valv.o1;
                cand.has_scalar = (valv.kind == SV_SCALED_LOAD) ? 1 : valv.has_scalar;
                cand.scalar_is_const = valv.scalar_is_const;
                cand.scalar_local = valv.scalar_local;
                cand.scalar_on_left = valv.scalar_on_left;
                cand.scalar_const = valv.cf64;
                cand.acc_op = (valv.kind == SV_SCALED_LOAD) ? NB_MULTIPLY : valv.acc_op;
            }
            else {
                return;
            }
            break;
        }

        case CALL:
        case CALL_BUILTIN_O:
        case CALL_BUILTIN_FAST: {
            if (arg != 1 || sp < 3) return;
            if (stk[sp - 3].kind != SV_INTR_SQRT || stk[sp - 2].kind != SV_NULL) return;
            SymVal av = stk[sp - 1];
            sp -= 3;
            if (av.kind == SV_NB_D2) {
                memset(&stk[sp], 0, sizeof(SymVal));
                stk[sp++].kind = SV_NB_SQRT;
            }
            else if (av.kind == SV_LOAD || av.kind == SV_SQRT_ARG) {
                if (jc->conts[av.c0].buf_fmt != AJ_BUF_F64) return;
                memset(&stk[sp], 0, sizeof(SymVal));
                stk[sp].kind = SV_SQRT_RES;
                stk[sp].c0 = av.c0;
                stk[sp].b0 = av.b0;
                stk[sp].o0 = av.o0;
                stk[sp].has_scalar = (av.kind == SV_SQRT_ARG) ? 1 : 0;
                stk[sp].cf64 = av.cf64;
                sp++;
            }
            else return;
            break;
        }

        case BINARY_OP:
        case BINARY_OP_ADD_INT:
        case BINARY_OP_SUBTRACT_INT:
        case BINARY_OP_ADD_FLOAT:
        case BINARY_OP_SUBTRACT_FLOAT:
        case BINARY_OP_MULTIPLY_FLOAT: {
            if (sp < 2) return;
            int bop = (arg >= 13) ? (arg - 13) : arg;
            SymVal rhs = stk[sp - 1];
            SymVal lhs = stk[sp - 2];
            sp -= 2;
            SymVal res;
            memset(&res, 0, sizeof(res));

            /* Affine index construction: base + iv, iv + base, iv +/- const */
            if (bop == NB_ADD && lhs.kind == SV_INV_INT && rhs.kind == SV_IV) {
                res.kind = SV_AFFINE; res.b0 = (int8_t)lhs.loc; res.o0 = 0;
            }
            else if (bop == NB_ADD && lhs.kind == SV_IV && rhs.kind == SV_INV_INT) {
                res.kind = SV_AFFINE; res.b0 = (int8_t)rhs.loc; res.o0 = 0;
            }
            else if (bop == NB_ADD && lhs.kind == SV_IV && rhs.kind == SV_CONST_I64 &&
                     rhs.ci64 >= -1048576 && rhs.ci64 <= 1048576)
            {
                res.kind = SV_AFFINE; res.b0 = -1; res.o0 = (int32_t)rhs.ci64;
            }
            else if (bop == NB_SUBTRACT && lhs.kind == SV_IV && rhs.kind == SV_CONST_I64 &&
                     rhs.ci64 >= -1048576 && rhs.ci64 <= 1048576)
            {
                res.kind = SV_AFFINE; res.b0 = -1; res.o0 = (int32_t)(-rhs.ci64);
            }
            /* NBODY diff: xi - px[j] (f64, bare BCE) */
            else if (bop == NB_SUBTRACT && lhs.kind == SV_INV_FLT && !lhs.scalar_is_const &&
                     rhs.kind == SV_LOAD && rhs.b0 < 0 && rhs.o0 == 0 &&
                     jc->conts[rhs.c0].buf_fmt == AJ_BUF_F64)
            {
                /* Disambiguate NBODY `xi - px[j]` (stored to dx/dy/dz) vs BINOP `scalar - A[j]`
                 * (stored directly into C[j]) by inspecting the next opcode. */
                int npc = pc + sz;
                if (npc < back_pc && (bc[npc].op.code == STORE_FAST || bc[npc].op.code == STORE_FAST_LOAD_FAST)) {
                    res.kind = SV_NB_DIFF;
                    res.loc = lhs.loc;
                    res.c0 = rhs.c0;
                }
                else {
                    res.kind = SV_BINOP_VAL;
                    res.c0 = rhs.c0; res.b0 = rhs.b0; res.o0 = rhs.o0;
                    res.has_scalar = 1; res.scalar_is_const = 0; res.scalar_local = lhs.loc;
                    res.scalar_on_left = 1; res.acc_op = NB_SUBTRACT;
                }
            }
            /* NBODY dx*dx, dx^2+dy^2, +dz^2, +eps, 1.0/sqrt, energy+=term */
            else if (bop == NB_MULTIPLY && lhs.kind == SV_NB_DIFF_LOC && rhs.kind == SV_NB_DIFF_LOC &&
                     lhs.nb_axis == rhs.nb_axis)
            {
                res.kind = SV_NB_SQ; res.nb_axis = lhs.nb_axis;
            }
            else if (bop == NB_ADD && lhs.kind == SV_NB_SQ && rhs.kind == SV_NB_SQ &&
                     lhs.nb_axis == 0 && rhs.nb_axis == 1)
            {
                res.kind = SV_NB_SUM2;
            }
            else if (bop == NB_ADD && lhs.kind == SV_NB_SUM2 && rhs.kind == SV_NB_SQ && rhs.nb_axis == 2) {
                res.kind = SV_NB_SUM3;
            }
            else if (bop == NB_ADD && lhs.kind == SV_NB_SUM3 && rhs.kind == SV_INV_FLT && rhs.scalar_is_const) {
                res.kind = SV_NB_D2; nb_eps = rhs.cf64;
            }
            else if (bop == NB_TRUE_DIVIDE && lhs.kind == SV_INV_FLT && lhs.scalar_is_const &&
                     lhs.cf64 == 1.0 && rhs.kind == SV_NB_SQRT)
            {
                res.kind = SV_NB_RECIP;
            }
            else if (bop == NB_ADD && lhs.kind == SV_ACC_FLT && rhs.kind == SV_NB_RECIP) {
                res.kind = SV_NB_ACC; res.loc = lhs.loc;
            }
            /* SQRT reduction: a[i] + const -> math.sqrt -> s += sqrt(...) */
            else if (bop == NB_ADD && lhs.kind == SV_ACC_FLT && rhs.kind == SV_SQRT_RES) {
                res.kind = SV_SQRT_ACC;
                res.loc = lhs.loc;
                res.c0 = rhs.c0; res.b0 = rhs.b0; res.o0 = rhs.o0;
                res.has_scalar = rhs.has_scalar; res.cf64 = rhs.cf64;
            }
            /* Scaled load: scalar * B[idx] or B[idx] * scalar */
            else if (bop == NB_MULTIPLY && lhs.kind == SV_INV_FLT && rhs.kind == SV_LOAD) {
                res.kind = SV_SCALED_LOAD;
                res.c0 = rhs.c0; res.b0 = rhs.b0; res.o0 = rhs.o0;
                res.has_scalar = 1; res.scalar_is_const = lhs.scalar_is_const;
                res.scalar_local = lhs.loc; res.cf64 = lhs.cf64; res.scalar_on_left = 1;
            }
            else if (bop == NB_MULTIPLY && lhs.kind == SV_LOAD && rhs.kind == SV_INV_FLT) {
                res.kind = SV_SCALED_LOAD;
                res.c0 = lhs.c0; res.b0 = lhs.b0; res.o0 = lhs.o0;
                res.has_scalar = 1; res.scalar_is_const = rhs.scalar_is_const;
                res.scalar_local = rhs.loc; res.cf64 = rhs.cf64; res.scalar_on_left = 0;
            }
            /* SAXPY: C[idx] op= (scalar * B[idx]) */
            else if ((bop == NB_ADD || bop == NB_SUBTRACT) &&
                     lhs.kind == SV_LOAD && rhs.kind == SV_SCALED_LOAD)
            {
                res.kind = SV_SAXPY_VAL;
                res.c0 = lhs.c0; res.b0 = lhs.b0; res.o0 = lhs.o0;
                res.has_src0 = 1;
                res.c1 = rhs.c0; res.b1 = rhs.b0; res.o1 = rhs.o0;
                res.has_scalar = 1; res.scalar_is_const = rhs.scalar_is_const;
                res.scalar_local = rhs.scalar_local; res.cf64 = rhs.cf64;
                res.scalar_on_left = rhs.scalar_on_left;
                res.acc_op = (uint8_t)bop;
            }
            /* C[idx] op B[idx] -> either SAXPY (if stored to C) or BINOP (if stored to D) */
            else if ((bop == NB_ADD || bop == NB_SUBTRACT || bop == NB_MULTIPLY) &&
                     lhs.kind == SV_LOAD && rhs.kind == SV_LOAD)
            {
                /* If stack below has [CONT, AFFINE] matching lhs (from C[i] += B[i]), mark SAXPY, else BINOP */
                if (sp >= 2 && stk[sp - 2].kind == SV_CONT && stk[sp - 2].c0 == lhs.c0 &&
                    ((stk[sp - 1].kind == SV_IV && lhs.b0 < 0 && lhs.o0 == 0) ||
                     (stk[sp - 1].kind == SV_AFFINE && stk[sp - 1].b0 == lhs.b0 && stk[sp - 1].o0 == lhs.o0)))
                {
                    res.kind = SV_SAXPY_VAL;
                    res.c0 = lhs.c0; res.b0 = lhs.b0; res.o0 = lhs.o0;
                    res.has_src0 = 1;
                    res.c1 = rhs.c0; res.b1 = rhs.b0; res.o1 = rhs.o0;
                    res.has_scalar = 0;
                    res.acc_op = (uint8_t)bop;
                }
                else {
                    res.kind = SV_BINOP_VAL;
                    res.c0 = lhs.c0; res.b0 = lhs.b0; res.o0 = lhs.o0;
                    res.has_src1 = 1;
                    res.c1 = rhs.c0; res.b1 = rhs.b0; res.o1 = rhs.o0;
                    res.acc_op = (uint8_t)bop;
                }
            }
            /* LOAD op scalar (could be SQRT arg, SAXPY C[i] += scalar, or BINOP C[i] = A[i] + scalar) */
            else if ((bop == NB_ADD || bop == NB_SUBTRACT || bop == NB_MULTIPLY) &&
                     lhs.kind == SV_LOAD && rhs.kind == SV_INV_FLT)
            {
                if (bop == NB_ADD && rhs.scalar_is_const && sp >= 2 &&
                    stk[sp - 2].kind == SV_INTR_SQRT && stk[sp - 1].kind == SV_NULL)
                {
                    res.kind = SV_SQRT_ARG;
                    res.c0 = lhs.c0; res.b0 = lhs.b0; res.o0 = lhs.o0;
                    res.cf64 = rhs.cf64;
                }
                else if (sp >= 2 && stk[sp - 2].kind == SV_CONT && stk[sp - 2].c0 == lhs.c0 &&
                         ((stk[sp - 1].kind == SV_IV && lhs.b0 < 0 && lhs.o0 == 0) ||
                          (stk[sp - 1].kind == SV_AFFINE && stk[sp - 1].b0 == lhs.b0 && stk[sp - 1].o0 == lhs.o0)))
                {
                    res.kind = SV_SAXPY_VAL;
                    res.c0 = lhs.c0; res.b0 = lhs.b0; res.o0 = lhs.o0;
                    res.has_src0 = 0;
                    res.has_scalar = 1; res.scalar_is_const = rhs.scalar_is_const;
                    res.scalar_local = rhs.loc; res.cf64 = rhs.cf64;
                    res.acc_op = (uint8_t)bop;
                }
                else {
                    res.kind = SV_BINOP_VAL;
                    res.c0 = lhs.c0; res.b0 = lhs.b0; res.o0 = lhs.o0;
                    res.has_scalar = 1; res.scalar_is_const = rhs.scalar_is_const;
                    res.scalar_local = rhs.loc; res.cf64 = rhs.cf64;
                    res.scalar_on_left = 0;
                    res.acc_op = (uint8_t)bop;
                }
            }
            /* scalar op LOAD (BINOP C[i] = scalar + A[i] or scalar - A[i]) */
            else if ((bop == NB_ADD || bop == NB_SUBTRACT) &&
                     lhs.kind == SV_INV_FLT && rhs.kind == SV_LOAD)
            {
                res.kind = SV_BINOP_VAL;
                res.c0 = rhs.c0; res.b0 = rhs.b0; res.o0 = rhs.o0;
                res.has_scalar = 1; res.scalar_is_const = lhs.scalar_is_const;
                res.scalar_local = lhs.loc; res.cf64 = lhs.cf64;
                res.scalar_on_left = 1;
                res.acc_op = (uint8_t)bop;
            }
            else {
                return;
            }
            stk[sp++] = res;
            break;
        }

        default:
            return;
        }
        pc += sz;
    }

    if (iv_stored && sp == 0 && cand.kind != AJ_VEC_NONE) {
        *out = cand;
    }
}

/* Helper: load 4 elements from ptr+off (as two float64x2 vectors qa, qb), widening f32->f64 if needed. */
static inline void
a_vec_load4d(Arm64Asm *a, uint8_t bfmt, int qa, int qb, int qtmp, int ptr_reg, int elem_off)
{
    if (bfmt == AJ_BUF_F64) {
        a_ldp_q_off(a, qa, qb, ptr_reg, elem_off * 8);
    }
    else {
        a_ldr_q(a, qtmp, ptr_reg, (size_t)(elem_off * 4));
        a_fcvtl_2d(a, qa, qtmp);
        a_fcvtl2_2d(a, qb, qtmp);
    }
}

/* Helper: store 4 doubles from qa, qb to ptr+off, narrowing f64->f32 if needed. */
static inline void
a_vec_store4d(Arm64Asm *a, uint8_t bfmt, int qa, int qb, int qtmp, int ptr_reg, int elem_off)
{
    if (bfmt == AJ_BUF_F64) {
        a_stp_q_off(a, qa, qb, ptr_reg, elem_off * 8);
    }
    else {
        a_fcvtn_2s(a, qtmp, qa);
        a_fcvtn2_4s(a, qtmp, qb);
        a_str_q(a, qtmp, ptr_reg, (size_t)(elem_off * 4));
    }
}

static inline void
a_vec_arith_2d(Arm64Asm *a, uint8_t op, int vd, int vn, int vm)
{
    if (op == NB_ADD) a_fadd_2d(a, vd, vn, vm);
    else if (op == NB_SUBTRACT) a_fsub_2d(a, vd, vn, vm);
    else a_fmul_2d(a, vd, vn, vm);
}

/* Helper: compute base_ptr + (base_local + const_off + x0) * elem_size into dst_reg. */
static void
a_vec_init_ptr(Arm64Asm *a, const AngeloJitCode *jc, uint8_t ci, int8_t base_loc,
               int32_t const_off, int dst_reg)
{
    const AJContSpec *cs = &jc->conts[ci];
    uint32_t sh = (cs->buf_fmt == AJ_BUF_F64) ? 3U : 2U;
    if (cs->base_reg >= 0) {
        a_mov(a, dst_reg, cs->base_reg);
    }
    else {
        a_ldr(a, dst_reg, X_CTX, offsetof(AngeloJitCtx, cont_items) + (size_t)ci * 8U);
    }
    if (base_loc >= 0) {
        a_load_local(a, jc, base_loc, X_TMP0);
        a_add(a, X_TMP0, X_TMP0, 0); /* base + start (no overflow: proven by BCE!) */
    }
    else {
        a_mov(a, X_TMP0, 0);
    }
    if (const_off > 0 && const_off < 4096) {
        a_add_imm(a, X_TMP0, X_TMP0, (uint32_t)const_off);
    }
    else if (const_off < 0 && const_off > -4096) {
        a_sub_imm(a, X_TMP0, X_TMP0, (uint32_t)(-const_off));
    }
    else if (const_off != 0) {
        a_mov_imm64(a, X_TMP1, (int64_t)const_off);
        a_add(a, X_TMP0, X_TMP0, X_TMP1);
    }
    a_add_lsl(a, dst_reg, dst_reg, X_TMP0, sh);
}

/* Helper: emit exact byte-range overlap check between dst_reg (c_shift) and src_reg (s_shift).
 * Allows dst_reg == src_reg ONLY when c_shift == s_shift (same-lane in-place update!).
 * On any partial overlap, records skip branch in *sk_fail_out (patched by caller to skip_vec). */
static void
a_vec_emit_overlap_guard(Arm64Asm *a, int dst_reg, uint32_t c_shift,
                         int src_reg, uint32_t s_shift,
                         int *sk_fail1_out, int *sk_fail2_out)
{
    a_lsl_imm(a, X_TMP0, 2, c_shift); /* c_bytes = rem << c_shift */
    a_lsl_imm(a, X_TMP1, 2, s_shift); /* s_bytes = rem << s_shift */
    int sk_same = -1;
    if (c_shift == s_shift) {
        a_cmp(a, dst_reg, src_reg);
        sk_same = a_skip_begin(a); /* B.EQ safe_ok */
    }
    a_cmp(a, dst_reg, src_reg);
    int sk_dst_ge = a_skip_begin(a); /* B.HS check_dst_ge */
    /* dst < src: require src - dst >= c_bytes */
    a_sub(a, X_TMP2, src_reg, dst_reg);
    a_cmp(a, X_TMP2, X_TMP0);
    *sk_fail1_out = a_skip_begin(a); /* B.LO skip_vec */
    int sk_done = a_skip_begin(a);   /* B safe_ok */
    /* dst >= src: require dst - src >= s_bytes */
    a_skip_end_bcond(a, sk_dst_ge, CC_HS);
    a_sub(a, X_TMP2, dst_reg, src_reg);
    a_cmp(a, X_TMP2, X_TMP1);
    *sk_fail2_out = a_skip_begin(a); /* B.LO skip_vec */
    a_skip_end_b(a, sk_done);
    if (sk_same >= 0) a_skip_end_bcond(a, sk_same, CC_EQ);
}

/* Emit bit-exact NEON vectorized pre-loop for BOTH inner (lid >= 0) and outer (lid < 0)
 * FOR_ITER_RANGE loops. Falls straight through to the scalar header for remainder or overlap. */
static void
a_emit_vec_preloop(Arm64Asm *a, const AngeloJitCode *jc, const AJVecSpec *v, int lid)
{
    if (v->kind == AJ_VEC_NONE) return;
    uint8_t iv = (lid < 0) ? jc->outer_iv_local : jc->inner_loops[lid].iv_local;
    if (iv == 0xFF) return;
    int d = (lid >= 0) ? (int)jc->inner_loops[lid].depth : 0;
    int deopt_hdr_lbl = (lid < 0) ? LBL_DEOPT_HEADER : LBL_INNER_HDR_DEOPT(lid);

    if (v->kind == AJ_VEC_NBODY) {
        int acc_pin = jc->local_reg[v->aux_locals[6]];
        if (acc_pin < 0) return;
    }
    else if (v->kind == AJ_VEC_SQRT) {
        int acc_pin = jc->local_reg[v->aux_locals[0]];
        if (acc_pin < 0) return;
    }

    /* Load loop state into x0=start, x1=step, x2=rem, x6=orig_start */
    if (lid >= 0) {
        a_ldr(a, 0, X_CTX, offsetof(AngeloJitCtx, inner_start) + (size_t)d * 8U);
        a_ldr(a, 1, X_CTX, offsetof(AngeloJitCtx, inner_step)  + (size_t)d * 8U);
        a_ldr(a, 2, X_CTX, offsetof(AngeloJitCtx, inner_len)   + (size_t)d * 8U);
    }
    else {
        a_mov(a, 0, X_RSTA);
        a_mov(a, 1, X_RSTP);
        a_mov(a, 2, X_RLEN);
    }
    a_mov(a, 6, 0); /* x6 = orig_start */

    /* Require step == 1 and rem >= min_lanes */
    int all_f64 = 1;
    if (v->kind == AJ_VEC_SAXPY || v->kind == AJ_VEC_BINOP) {
        if (jc->conts[v->dst_cont].buf_fmt != AJ_BUF_F64) all_f64 = 0;
        if (v->has_src0 && jc->conts[v->src0_cont].buf_fmt != AJ_BUF_F64) all_f64 = 0;
        if (v->has_src1 && jc->conts[v->src1_cont].buf_fmt != AJ_BUF_F64) all_f64 = 0;
    }
    int min_lanes = (v->kind == AJ_VEC_SQRT) ? 4 : (all_f64 ? 2 : 4);
    a_cmp_imm(a, 1, 1);
    int sk_not_unit = a_skip_begin(a);
    a_cmp_imm(a, 2, (uint32_t)min_lanes);
    int sk_too_short = a_skip_begin(a);

    int sk_ov[4] = { -1, -1, -1, -1 };
    int sk_deopt_list[2] = { -1, -1 };
    int n_deopts = 0;
    int sk_early_exit[6] = { -1, -1, -1, -1, -1, -1 };
    int n_early = 0;

    if (v->kind == AJ_VEC_SAXPY || v->kind == AJ_VEC_BINOP) {
        uint8_t c_fmt = jc->conts[v->dst_cont].buf_fmt;
        uint32_t c_sh = (c_fmt == AJ_BUF_F64) ? 3U : 2U;
        a_vec_init_ptr(a, jc, v->dst_cont, v->dst_base_local, v->dst_const_off, 3);
        if (v->has_src0) {
            uint8_t s0_fmt = jc->conts[v->src0_cont].buf_fmt;
            uint32_t s0_sh = (s0_fmt == AJ_BUF_F64) ? 3U : 2U;
            a_vec_init_ptr(a, jc, v->src0_cont, v->src0_base_local, v->src0_const_off, 4);
            a_vec_emit_overlap_guard(a, 3, c_sh, 4, s0_sh, &sk_ov[0], &sk_ov[1]);
        }
        if (v->has_src1) {
            uint8_t s1_fmt = jc->conts[v->src1_cont].buf_fmt;
            uint32_t s1_sh = (s1_fmt == AJ_BUF_F64) ? 3U : 2U;
            a_vec_init_ptr(a, jc, v->src1_cont, v->src1_base_local, v->src1_const_off, 5);
            a_vec_emit_overlap_guard(a, 3, c_sh, 5, s1_sh, &sk_ov[2], &sk_ov[3]);
        }
        if (v->has_scalar) {
            if (v->scalar_is_const) a_mov_f64(a, 24, v->scalar_const);
            else a_load_local(a, jc, v->scalar_local, 24);
            a_dup_2d_lane0(a, 24, 24); /* V24.2D = [scalar, scalar] */
        }

        if (all_f64) {
            /* 8-wide (4x float64x2 = 64 bytes/iter) main NEON loop! */
            int l8 = a->len;
            a_cmp_imm(a, 2, 8);
            int sk_l8_done = a_skip_begin(a);
            a_subs_imm(a, X_TICK, X_TICK, 8);
            int sk_brk8 = a_skip_begin(a);
            a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
            a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
            a_ldr(a, X_TMP0, X_TMP0, 0);
            a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
            a_cmp(a, X_TMP0, X_TMP1);
            sk_deopt_list[n_deopts++] = a_skip_begin(a); /* B.NE vec_deopt */
            a_skip_end_bcond(a, sk_brk8, CC_GT);

            if (v->kind == AJ_VEC_SAXPY) {
                a_ldp_q_off(a, 4, 5, 3, 0);
                a_ldp_q_off(a, 6, 7, 3, 32);
                if (v->has_src0) {
                    a_ldp_q_off(a, 0, 1, 4, 0);
                    a_ldp_q_off(a, 2, 3, 4, 32);
                    if (v->has_scalar) {
                        for (int q = 0; q < 4; q++) {
                            if (v->scalar_on_left) a_fmul_2d(a, q, 24, q);
                            else a_fmul_2d(a, q, q, 24);
                        }
                    }
                    for (int q = 0; q < 4; q++) a_vec_arith_2d(a, v->acc_op, 4 + q, 4 + q, q);
                    a_add_imm(a, 4, 4, 64);
                }
                else {
                    for (int q = 0; q < 4; q++) a_vec_arith_2d(a, v->acc_op, 4 + q, 4 + q, 24);
                }
                a_stp_q_off(a, 4, 5, 3, 0);
                a_stp_q_off(a, 6, 7, 3, 32);
            }
            else { /* AJ_VEC_BINOP */
                a_ldp_q_off(a, 0, 1, 4, 0);
                a_ldp_q_off(a, 2, 3, 4, 32);
                a_add_imm(a, 4, 4, 64);
                if (v->has_src1) {
                    a_ldp_q_off(a, 4, 5, 5, 0);
                    a_ldp_q_off(a, 6, 7, 5, 32);
                    a_add_imm(a, 5, 5, 64);
                    for (int q = 0; q < 4; q++) a_vec_arith_2d(a, v->acc_op, q, q, 4 + q);
                }
                else {
                    for (int q = 0; q < 4; q++) {
                        if (v->scalar_on_left) a_vec_arith_2d(a, v->acc_op, q, 24, q);
                        else a_vec_arith_2d(a, v->acc_op, q, q, 24);
                    }
                }
                a_stp_q_off(a, 0, 1, 3, 0);
                a_stp_q_off(a, 2, 3, 3, 32);
            }
            a_add_imm(a, 3, 3, 64);
            a_add_imm(a, 0, 0, 8);
            a_sub_imm(a, 2, 2, 8);
            int rel8 = l8 - a->len;
            a_emit(a, 0x14000000U | ((uint32_t)rel8 & 0x03FFFFFFU));
            a_skip_end_bcond(a, sk_l8_done, CC_LT);

            /* 2-wide float64x2 tail (0..3 iterations) */
            int l2 = a->len;
            a_cmp_imm(a, 2, 2);
            int sk_l2_done = a_skip_begin(a);
            if (v->kind == AJ_VEC_SAXPY) {
                a_ldr_q(a, 4, 3, 0);
                if (v->has_src0) {
                    a_ldr_q(a, 0, 4, 0);
                    if (v->has_scalar) {
                        if (v->scalar_on_left) a_fmul_2d(a, 0, 24, 0);
                        else a_fmul_2d(a, 0, 0, 24);
                    }
                    a_vec_arith_2d(a, v->acc_op, 4, 4, 0);
                    a_add_imm(a, 4, 4, 16);
                }
                else {
                    a_vec_arith_2d(a, v->acc_op, 4, 4, 24);
                }
                a_str_q(a, 4, 3, 0);
            }
            else {
                a_ldr_q(a, 0, 4, 0);
                a_add_imm(a, 4, 4, 16);
                if (v->has_src1) {
                    a_ldr_q(a, 4, 5, 0);
                    a_add_imm(a, 5, 5, 16);
                    a_vec_arith_2d(a, v->acc_op, 0, 0, 4);
                }
                else {
                    if (v->scalar_on_left) a_vec_arith_2d(a, v->acc_op, 0, 24, 0);
                    else a_vec_arith_2d(a, v->acc_op, 0, 0, 24);
                }
                a_str_q(a, 0, 3, 0);
            }
            a_add_imm(a, 3, 3, 16);
            a_add_imm(a, 0, 0, 2);
            a_sub_imm(a, 2, 2, 2);
            a_sub_imm(a, X_TICK, X_TICK, 2);
            int rel2 = l2 - a->len;
            a_emit(a, 0x14000000U | ((uint32_t)rel2 & 0x03FFFFFFU));
            a_skip_end_bcond(a, sk_l2_done, CC_LT);
        }
        else {
            /* 4-wide exact float64-intermediate NEON loop for float32 (or mixed f32/f64)! */
            uint8_t s0_fmt = v->has_src0 ? jc->conts[v->src0_cont].buf_fmt : AJ_BUF_F64;
            uint8_t s1_fmt = v->has_src1 ? jc->conts[v->src1_cont].buf_fmt : AJ_BUF_F64;
            uint32_t c_step  = (c_fmt == AJ_BUF_F64) ? 32U : 16U;
            uint32_t s0_step = (s0_fmt == AJ_BUF_F64) ? 32U : 16U;
            uint32_t s1_step = (s1_fmt == AJ_BUF_F64) ? 32U : 16U;

            int l4 = a->len;
            a_cmp_imm(a, 2, 4);
            int sk_l4_done = a_skip_begin(a);
            a_subs_imm(a, X_TICK, X_TICK, 4);
            int sk_brk4 = a_skip_begin(a);
            a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
            a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
            a_ldr(a, X_TMP0, X_TMP0, 0);
            a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
            a_cmp(a, X_TMP0, X_TMP1);
            sk_deopt_list[n_deopts++] = a_skip_begin(a); /* B.NE vec_deopt */
            a_skip_end_bcond(a, sk_brk4, CC_GT);

            if (v->kind == AJ_VEC_SAXPY) {
                a_vec_load4d(a, c_fmt, 4, 5, 16, 3, 0);
                if (v->has_src0) {
                    a_vec_load4d(a, s0_fmt, 0, 1, 17, 4, 0);
                    if (v->has_scalar) {
                        if (v->scalar_on_left) { a_fmul_2d(a, 0, 24, 0); a_fmul_2d(a, 1, 24, 1); }
                        else { a_fmul_2d(a, 0, 0, 24); a_fmul_2d(a, 1, 1, 24); }
                    }
                    a_vec_arith_2d(a, v->acc_op, 4, 4, 0);
                    a_vec_arith_2d(a, v->acc_op, 5, 5, 1);
                    a_add_imm(a, 4, 4, s0_step);
                }
                else {
                    a_vec_arith_2d(a, v->acc_op, 4, 4, 24);
                    a_vec_arith_2d(a, v->acc_op, 5, 5, 24);
                }
                a_vec_store4d(a, c_fmt, 4, 5, 16, 3, 0);
            }
            else {
                a_vec_load4d(a, s0_fmt, 0, 1, 16, 4, 0);
                a_add_imm(a, 4, 4, s0_step);
                if (v->has_src1) {
                    a_vec_load4d(a, s1_fmt, 4, 5, 17, 5, 0);
                    a_add_imm(a, 5, 5, s1_step);
                    a_vec_arith_2d(a, v->acc_op, 0, 0, 4);
                    a_vec_arith_2d(a, v->acc_op, 1, 1, 5);
                }
                else {
                    if (v->scalar_on_left) {
                        a_vec_arith_2d(a, v->acc_op, 0, 24, 0);
                        a_vec_arith_2d(a, v->acc_op, 1, 24, 1);
                    }
                    else {
                        a_vec_arith_2d(a, v->acc_op, 0, 0, 24);
                        a_vec_arith_2d(a, v->acc_op, 1, 1, 24);
                    }
                }
                a_vec_store4d(a, c_fmt, 0, 1, 16, 3, 0);
            }
            a_add_imm(a, 3, 3, c_step);
            a_add_imm(a, 0, 0, 4);
            a_sub_imm(a, 2, 2, 4);
            int rel4 = l4 - a->len;
            a_emit(a, 0x14000000U | ((uint32_t)rel4 & 0x03FFFFFFU));
            a_skip_end_bcond(a, sk_l4_done, CC_LT);
        }
    }
    else if (v->kind == AJ_VEC_NBODY) {
        /* 4-wide (2x FSQRT.2D + 2x FDIV.2D) + 2-wide tail with EXACT left-to-right FADD! */
        int acc_pin = jc->local_reg[v->aux_locals[6]];
        a_vec_init_ptr(a, jc, v->src0_cont, -1, 0, 3);
        a_vec_init_ptr(a, jc, v->src1_cont, -1, 0, 4);
        a_vec_init_ptr(a, jc, v->src2_cont, -1, 0, 5);
        a_load_local(a, jc, v->aux_locals[0], 20); a_dup_2d_lane0(a, 20, 20); /* V20 = xi */
        a_load_local(a, jc, v->aux_locals[1], 21); a_dup_2d_lane0(a, 21, 21); /* V21 = yi */
        a_load_local(a, jc, v->aux_locals[2], 22); a_dup_2d_lane0(a, 22, 22); /* V22 = zi */
        a_mov_f64(a, 23, v->scalar_const);         a_dup_2d_lane0(a, 23, 23); /* V23 = eps */
        a_mov_f64(a, 24, 1.0);                     a_dup_2d_lane0(a, 24, 24); /* V24 = 1.0 */

        /* 4-wide main loop */
        int l4 = a->len;
        a_cmp_imm(a, 2, 4);
        int sk_l4_done = a_skip_begin(a);
        a_subs_imm(a, X_TICK, X_TICK, 4);
        int sk_brk4 = a_skip_begin(a);
        a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
        a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
        a_ldr(a, X_TMP0, X_TMP0, 0);
        a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
        a_cmp(a, X_TMP0, X_TMP1);
        sk_deopt_list[n_deopts++] = a_skip_begin(a); /* B.NE vec_deopt */
        a_skip_end_bcond(a, sk_brk4, CC_GT);

        a_ldp_q_off(a, 0, 1, 3, 0);
        a_ldp_q_off(a, 2, 3, 4, 0);
        a_ldp_q_off(a, 4, 5, 5, 0);
        /* dx01->V16, dx23->V17; dy01->V18, dy23->V19; dz01->V6, dz23->V7 */
        a_fsub_2d(a, 16, 20, 0); a_fsub_2d(a, 17, 20, 1);
        a_fsub_2d(a, 18, 21, 2); a_fsub_2d(a, 19, 21, 3);
        a_fsub_2d(a, 6,  22, 4); a_fsub_2d(a, 7,  22, 5);
        /* Exact left-to-right d2 = ((dx*dx + dy*dy) + dz*dz) + eps (ZERO auto-FMA!) */
        a_fmul_2d(a, 0, 16, 16); a_fmul_2d(a, 2, 18, 18); a_fadd_2d(a, 0, 0, 2);
        a_fmul_2d(a, 4, 6,  6);  a_fadd_2d(a, 0, 0, 4);   a_fadd_2d(a, 0, 0, 23);
        a_fmul_2d(a, 1, 17, 17); a_fmul_2d(a, 3, 19, 19); a_fadd_2d(a, 1, 1, 3);
        a_fmul_2d(a, 5, 7,  7);  a_fadd_2d(a, 1, 1, 5);   a_fadd_2d(a, 1, 1, 23);
        /* Guard d2 < 0.0 on any of the 4 lanes -> fall back to scalar BEFORE committing! */
        a_fcmlt0_2d(a, 2, 0); a_fcmlt0_2d(a, 3, 1);
        a_orr_16b(a, 2, 2, 3); a_umaxp_4s(a, 2, 2, 2);
        a_fmov_xd(a, X_TMP0, 2);
        sk_early_exit[n_early++] = a_skip_begin(a); /* CBNZ X_TMP0, vec_done */
        a_fsqrt_2d(a, 0, 0); a_fsqrt_2d(a, 1, 1);
        /* Guard sqrt(d2) == 0.0 on any of the 4 lanes */
        a_fcmeq0_2d(a, 2, 0); a_fcmeq0_2d(a, 3, 1);
        a_orr_16b(a, 2, 2, 3); a_umaxp_4s(a, 2, 2, 2);
        a_fmov_xd(a, X_TMP0, 2);
        sk_early_exit[n_early++] = a_skip_begin(a); /* CBNZ X_TMP0, vec_done */
        a_fdiv_2d(a, 0, 24, 0); a_fdiv_2d(a, 1, 24, 1);
        /* Stash lane 1 of dx23/dy23/dz23 into D25/D26/D27 for exact final locals! */
        a_dup_d_lane1(a, 25, 17);
        a_dup_d_lane1(a, 26, 19);
        a_dup_d_lane1(a, 27, 7);
        /* EXACT left-to-right IEEE-754 scalar FADD */
        a_dup_d_lane1(a, 2, 0);
        a_dup_d_lane1(a, 3, 1);
        a_fadd(a, acc_pin, acc_pin, 0);
        a_fadd(a, acc_pin, acc_pin, 2);
        a_fadd(a, acc_pin, acc_pin, 1);
        a_fadd(a, acc_pin, acc_pin, 3);
        a_add_imm(a, 3, 3, 32);
        a_add_imm(a, 4, 4, 32);
        a_add_imm(a, 5, 5, 32);
        a_add_imm(a, 0, 0, 4);
        a_sub_imm(a, 2, 2, 4);
        int rel4 = l4 - a->len;
        a_emit(a, 0x14000000U | ((uint32_t)rel4 & 0x03FFFFFFU));
        a_skip_end_bcond(a, sk_l4_done, CC_LT);

        /* 2-wide tail */
        a_cmp_imm(a, 2, 2);
        int sk_l2_done = a_skip_begin(a);
        a_ldr_q(a, 0, 3, 0); a_ldr_q(a, 2, 4, 0); a_ldr_q(a, 4, 5, 0);
        a_fsub_2d(a, 16, 20, 0); a_fsub_2d(a, 18, 21, 2); a_fsub_2d(a, 6, 22, 4);
        a_fmul_2d(a, 0, 16, 16); a_fmul_2d(a, 2, 18, 18); a_fadd_2d(a, 0, 0, 2);
        a_fmul_2d(a, 4, 6,  6);  a_fadd_2d(a, 0, 0, 4);   a_fadd_2d(a, 0, 0, 23);
        a_fcmlt0_2d(a, 2, 0); a_umaxp_4s(a, 2, 2, 2); a_fmov_xd(a, X_TMP0, 2);
        sk_early_exit[n_early++] = a_skip_begin(a);
        a_fsqrt_2d(a, 0, 0);
        a_fcmeq0_2d(a, 2, 0); a_umaxp_4s(a, 2, 2, 2); a_fmov_xd(a, X_TMP0, 2);
        sk_early_exit[n_early++] = a_skip_begin(a);
        a_fdiv_2d(a, 0, 24, 0);
        a_dup_d_lane1(a, 25, 16);
        a_dup_d_lane1(a, 26, 18);
        a_dup_d_lane1(a, 27, 6);
        a_dup_d_lane1(a, 2, 0);
        a_fadd(a, acc_pin, acc_pin, 0);
        a_fadd(a, acc_pin, acc_pin, 2);
        a_add_imm(a, 0, 0, 2);
        a_sub_imm(a, 2, 2, 2);
        a_sub_imm(a, X_TICK, X_TICK, 2);
        a_skip_end_bcond(a, sk_l2_done, CC_LT);
    }
    else if (v->kind == AJ_VEC_SQRT) {
        /* 4-wide (2x FSQRT.2D) main loop (remaining 1..3 elements fall through to scalar header)
         * with EXACT left-to-right IEEE-754 FADD! */
        int acc_pin = jc->local_reg[v->aux_locals[0]];
        a_vec_init_ptr(a, jc, v->src0_cont, v->src0_base_local, v->src0_const_off, 3);
        if (v->has_scalar) {
            a_mov_f64(a, 23, v->scalar_const);
            a_dup_2d_lane0(a, 23, 23);
        }
        int l4 = a->len;
        a_cmp_imm(a, 2, 4);
        int sk_l4_done = a_skip_begin(a);
        a_subs_imm(a, X_TICK, X_TICK, 4);
        int sk_brk4 = a_skip_begin(a);
        a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
        a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
        a_ldr(a, X_TMP0, X_TMP0, 0);
        a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
        a_cmp(a, X_TMP0, X_TMP1);
        sk_deopt_list[n_deopts++] = a_skip_begin(a); /* B.NE vec_deopt */
        a_skip_end_bcond(a, sk_brk4, CC_GT);

        a_ldp_q_off(a, 0, 1, 3, 0);
        if (v->has_scalar) {
            a_fadd_2d(a, 0, 0, 23);
            a_fadd_2d(a, 1, 1, 23);
        }
        a_fcmlt0_2d(a, 2, 0); a_fcmlt0_2d(a, 3, 1);
        a_orr_16b(a, 2, 2, 3); a_umaxp_4s(a, 2, 2, 2);
        a_fmov_xd(a, X_TMP0, 2);
        sk_early_exit[n_early++] = a_skip_begin(a); /* CBNZ X_TMP0, vec_done */
        a_fsqrt_2d(a, 0, 0);
        a_fsqrt_2d(a, 1, 1);
        a_dup_d_lane1(a, 2, 0);
        a_dup_d_lane1(a, 3, 1);
        a_fadd(a, acc_pin, acc_pin, 0);
        a_fadd(a, acc_pin, acc_pin, 2);
        a_fadd(a, acc_pin, acc_pin, 1);
        a_fadd(a, acc_pin, acc_pin, 3);
        a_add_imm(a, 3, 3, 32);
        a_add_imm(a, 0, 0, 4);
        a_sub_imm(a, 2, 2, 4);
        int rel4 = l4 - a->len;
        a_emit(a, 0x14000000U | ((uint32_t)rel4 & 0x03FFFFFFU));
        a_skip_end_bcond(a, sk_l4_done, CC_LT);
    }

    uint64_t vec_wmask = 0;
    if ((jc->local_cond_written & (1U << iv)) != 0) vec_wmask |= (1ULL << iv);
    if (v->kind == AJ_VEC_NBODY) {
        for (int k = 3; k <= 6; k++) {
            if ((jc->local_cond_written & (1U << v->aux_locals[k])) != 0) {
                vec_wmask |= (1ULL << v->aux_locals[k]);
            }
        }
    }
    else if (v->kind == AJ_VEC_SQRT) {
        if ((jc->local_cond_written & (1U << v->aux_locals[0])) != 0) {
            vec_wmask |= (1ULL << v->aux_locals[0]);
        }
    }

    /* Common normal exit (vec_done): patch early-exit fault guards here */
    for (int i = 0; i < n_early; i++) {
        a_skip_end_cbnz(a, sk_early_exit[i], X_TMP0);
    }
    a_cmp(a, 0, 6);
    int sk_no_wb = a_skip_begin(a);
    a_sub_imm(a, X_TMP0, 0, 1);
    a_store_local(a, jc, iv, X_TMP0);
    if (v->kind == AJ_VEC_NBODY) {
        a_store_local(a, jc, v->aux_locals[3], 25);
        a_store_local(a, jc, v->aux_locals[4], 26);
        a_store_local(a, jc, v->aux_locals[5], 27);
    }
    a_emit_mark_written(a, vec_wmask);
    if (lid >= 0) {
        a_str(a, 0, X_CTX, offsetof(AngeloJitCtx, inner_start) + (size_t)d * 8U);
        a_str(a, 2, X_CTX, offsetof(AngeloJitCtx, inner_len)   + (size_t)d * 8U);
    }
    else {
        a_mov(a, X_RSTA, 0);
        a_mov(a, X_RLEN, 2);
    }
    a_skip_end_bcond(a, sk_no_wb, CC_EQ);
    int sk_over_deopt = a_skip_begin(a);

    /* Deopt stub (vec_deopt): write back completed progress before clean header deopt */
    for (int i = 0; i < n_deopts; i++) {
        a_skip_end_bcond(a, sk_deopt_list[i], CC_NE);
    }
    a_cmp(a, 0, 6);
    int sk_d_no_wb = a_skip_begin(a);
    a_sub_imm(a, X_TMP0, 0, 1);
    a_store_local(a, jc, iv, X_TMP0);
    if (v->kind == AJ_VEC_NBODY) {
        a_store_local(a, jc, v->aux_locals[3], 25);
        a_store_local(a, jc, v->aux_locals[4], 26);
        a_store_local(a, jc, v->aux_locals[5], 27);
    }
    a_emit_mark_written(a, vec_wmask);
    if (lid >= 0) {
        a_str(a, 0, X_CTX, offsetof(AngeloJitCtx, inner_start) + (size_t)d * 8U);
        a_str(a, 2, X_CTX, offsetof(AngeloJitCtx, inner_len)   + (size_t)d * 8U);
    }
    else {
        a_mov(a, X_RSTA, 0);
        a_mov(a, X_RLEN, 2);
    }
    a_skip_end_bcond(a, sk_d_no_wb, CC_EQ);
    a_b(a, deopt_hdr_lbl);

    /* Skip target (non-unit step, too short, or overlap -> fall straight to scalar header) */
    a_skip_end_b(a, sk_over_deopt);
    a_skip_end_bcond(a, sk_not_unit, CC_NE);
    a_skip_end_bcond(a, sk_too_short, CC_LT);
    for (int i = 0; i < 4; i++) {
        if (sk_ov[i] >= 0) a_skip_end_bcond(a, sk_ov[i], CC_LO);
    }
}

/* Detect general single-block pure-int64 ALU loops (both `while iv < lim:` with `iv += 1`
 * and unit-step `for iv in range(...)`) eligible for 4x/8x unrolling + static range overflow
 * elimination (`0 <= iv < 2^50`) + coalesced `eval_breaker`!
 * MUST be called AFTER `aj_allocate_pins(jc)` so pinned `local_reg[]` are known. */
static void
aj_detect_pure_alu_unroll(const AngeloJitCode *jc, PyCodeObject *code,
                          int hdr_pc, int back_end_pc,
                          int is_for_range, uint8_t iv_local,
                          int use_regs, uint8_t depth, int is_unit_step,
                          AJPureAluSpec *out)
{
    memset(out, 0, sizeof(*out));
    if (jc->nslots != 0 || jc->nguards != 0 || jc->has_list_append) return;
    if (is_for_range && !use_regs) return; /* only register-resident range loops */

    _Py_CODEUNIT *bc = _PyCode_CODE(code);
    int code_len = (int)Py_SIZE(code);
    int pcs[128];
    int n = 0;
    for (int pc = hdr_pc; pc < back_end_pc; ) {
        if (n >= 128) return;
        uint8_t op = bc[pc].op.code;
        if (op == EXTENDED_ARG) return;
        pcs[n++] = pc;
        pc += aj_instr_size(op);
    }
    if (n < 3) return;
    uint8_t last_op = bc[pcs[n - 1]].op.code;
    if (last_op != JUMP_BACKWARD && last_op != JUMP_BACKWARD_NO_INTERRUPT) return;
    int back_tgt = pcs[n - 1] + aj_instr_size(last_op) - (int)bc[pcs[n - 1]].op.arg;
    if (back_tgt != hdr_pc) return;

    int body_start_idx = 0;
    int body_end_idx = n - 1;
    uint8_t lim_is_const = 0, lim_local = 0xFF, cmp_inclusive = 0;
    int64_t lim_const = 0;
    int exit_pc = -1;
    uint8_t has_init_load = 0, init_load_loc = 0xFF;

    if (is_for_range) {
        if (iv_local == 0xFF || iv_local >= jc->nlocals) return;
        if (jc->local_types[iv_local] != AJ_T_INT || jc->local_reg[iv_local] < 0) return;
        uint8_t op0 = bc[pcs[0]].op.code;
        if (op0 != FOR_ITER && op0 != FOR_ITER_RANGE) return;
        uint8_t op1 = bc[pcs[1]].op.code;
        if (op1 == STORE_FAST && bc[pcs[1]].op.arg == iv_local) {
            body_start_idx = 2;
        }
        else if (op1 == STORE_FAST_LOAD_FAST && (bc[pcs[1]].op.arg >> 4) == iv_local) {
            body_start_idx = 2;
            has_init_load = 1;
            init_load_loc = bc[pcs[1]].op.arg & 15;
        }
        else {
            return;
        }
        if (body_start_idx >= body_end_idx) return;
    }
    else {
        /* While loop: verify NO external jump targets hdr_pc (must enter via CPython's
         * hoisted loop-entry test or OSR JUMP_BACKWARD so `iv < lim` holds at entry!). */
        if (!jc->is_loop) {
            for (int spc = 0; spc < code_len; ) {
                uint8_t sop = bc[spc].op.code;
                int ssz = aj_instr_size(sop);
                if (sop == EXTENDED_ARG) return;
                if (spc < hdr_pc || spc >= back_end_pc) {
                    int t = -1;
                    if (sop == POP_JUMP_IF_FALSE || sop == POP_JUMP_IF_TRUE || sop == JUMP_FORWARD)
                        t = spc + ssz + (int)bc[spc].op.arg;
                    else if (sop == JUMP_BACKWARD || sop == JUMP_BACKWARD_NO_INTERRUPT)
                        t = spc + ssz - (int)bc[spc].op.arg;
                    if (t == hdr_pc) return;
                }
                spc += ssz;
            }
        }
        /* Match tail: ... (iv += 1) (iv < lim | iv <= lim) POP_JUMP_IF_FALSE exit JUMP_BACKWARD hdr */
        if (n < 9) return;
        if (bc[pcs[n - 2]].op.code != POP_JUMP_IF_FALSE) return;
        exit_pc = pcs[n - 2] + aj_instr_size(POP_JUMP_IF_FALSE) + (int)bc[pcs[n - 2]].op.arg;
        if (exit_pc < back_end_pc || exit_pc >= code_len) return;
        uint8_t cop = bc[pcs[n - 3]].op.code;
        if (cop != COMPARE_OP && cop != COMPARE_OP_INT) return;
        int cmp_op = bc[pcs[n - 3]].op.arg >> 5;
        if (cmp_op == Py_LT) cmp_inclusive = 0;
        else if (cmp_op == Py_LE) cmp_inclusive = 1;
        else return;

        int test_start = -1;
        int fused_inc_store = 0;
        uint8_t top = bc[pcs[n - 4]].op.code;
        if (top == LOAD_FAST_LOAD_FAST) {
            iv_local = bc[pcs[n - 4]].op.arg >> 4;
            lim_local = bc[pcs[n - 4]].op.arg & 15;
            lim_is_const = 0;
            test_start = n - 4;
        }
        else {
            if (top == LOAD_CONST) {
                PyObject *co = PyTuple_GET_ITEM(code->co_consts, bc[pcs[n - 4]].op.arg);
                if (!aj_unbox_i64(co, &lim_const)) return;
                if (lim_const < 4 || lim_const > (1LL << 50) - (int64_t)cmp_inclusive) return;
                lim_is_const = 1;
            }
            else if (top == LOAD_FAST || top == LOAD_FAST_CHECK) {
                lim_local = bc[pcs[n - 4]].op.arg;
                lim_is_const = 0;
            }
            else return;

            uint8_t pop = bc[pcs[n - 5]].op.code;
            if (pop == LOAD_FAST || pop == LOAD_FAST_CHECK) {
                iv_local = bc[pcs[n - 5]].op.arg;
                test_start = n - 5;
            }
            else if (pop == STORE_FAST_LOAD_FAST &&
                     (bc[pcs[n - 5]].op.arg >> 4) == (bc[pcs[n - 5]].op.arg & 15))
            {
                iv_local = bc[pcs[n - 5]].op.arg >> 4;
                fused_inc_store = 1;
                test_start = n - 4;
            }
            else return;
        }
        if (iv_local >= jc->nlocals || jc->local_types[iv_local] != AJ_T_INT ||
            jc->local_reg[iv_local] < 0)
            return;
        if (!lim_is_const) {
            if (lim_local >= jc->nlocals || lim_local == iv_local ||
                jc->local_types[lim_local] != AJ_T_INT)
                return;
        }

        /* Match `iv += 1` immediately before test */
        int inc_store = fused_inc_store ? (n - 5) : (test_start - 1);
        if (inc_store < 4) return;
        if (!fused_inc_store) {
            if (bc[pcs[inc_store]].op.code != STORE_FAST || bc[pcs[inc_store]].op.arg != iv_local)
                return;
        }
        uint8_t aop = bc[pcs[inc_store - 1]].op.code;
        int abase = (bc[pcs[inc_store - 1]].op.arg >= 13)
                    ? (bc[pcs[inc_store - 1]].op.arg - 13) : bc[pcs[inc_store - 1]].op.arg;
        if ((aop != BINARY_OP && aop != BINARY_OP_ADD_INT) || abase != NB_ADD) return;
        if (bc[pcs[inc_store - 2]].op.code != LOAD_CONST) return;
        int64_t step_c = 0;
        if (!aj_unbox_i64(PyTuple_GET_ITEM(code->co_consts, bc[pcs[inc_store - 2]].op.arg), &step_c) ||
            step_c != 1)
            return;
        uint8_t ilop = bc[pcs[inc_store - 3]].op.code;
        if ((ilop != LOAD_FAST && ilop != LOAD_FAST_CHECK) || bc[pcs[inc_store - 3]].op.arg != iv_local)
            return;

        body_start_idx = 0;
        body_end_idx = inc_store - 3;
        if (body_end_idx <= 0) return;
    }

    /* Dry-run symbolic stack & opcode validation on body pcs[body_start_idx .. body_end_idx) */
    int sp = has_init_load ? 1 : 0;
    int n_wr = 0;
    uint8_t wr[3] = { 0, 0, 0 };
    if (has_init_load) {
        if (init_load_loc >= jc->nlocals || jc->local_types[init_load_loc] != AJ_T_INT ||
            jc->local_reg[init_load_loc] < 0)
            return;
    }
    for (int idx = body_start_idx; idx < body_end_idx; idx++) {
        uint8_t op = bc[pcs[idx]].op.code;
        uint8_t arg = bc[pcs[idx]].op.arg;
        switch (op) {
        case NOP:
            break;
        case LOAD_FAST:
        case LOAD_FAST_CHECK:
            if (arg >= jc->nlocals || jc->local_types[arg] != AJ_T_INT || jc->local_reg[arg] < 0)
                return;
            if (++sp > 4) return;
            break;
        case LOAD_FAST_LOAD_FAST: {
            uint8_t l0 = arg >> 4, l1 = arg & 15;
            if (l0 >= jc->nlocals || jc->local_types[l0] != AJ_T_INT || jc->local_reg[l0] < 0 ||
                l1 >= jc->nlocals || jc->local_types[l1] != AJ_T_INT || jc->local_reg[l1] < 0)
                return;
            sp += 2;
            if (sp > 4) return;
            break;
        }
        case LOAD_CONST: {
            int64_t cv = 0;
            if (!aj_unbox_i64(PyTuple_GET_ITEM(code->co_consts, arg), &cv)) return;
            if (++sp > 4) return;
            break;
        }
        case STORE_FAST:
        case STORE_FAST_LOAD_FAST:
        case STORE_FAST_STORE_FAST: {
            uint8_t slocs[2];
            int ns = 1, has_ld = 0;
            uint8_t ld_loc = 0;
            if (op == STORE_FAST) { slocs[0] = arg; }
            else if (op == STORE_FAST_LOAD_FAST) { slocs[0] = arg >> 4; ld_loc = arg & 15; has_ld = 1; }
            else { slocs[0] = arg >> 4; slocs[1] = arg & 15; ns = 2; }
            if (sp < ns) return;
            for (int k = 0; k < ns; k++) {
                uint8_t s = slocs[k];
                if (s == iv_local || (!is_for_range && !lim_is_const && s == lim_local)) return;
                if (s >= jc->nlocals || jc->local_types[s] != AJ_T_INT || jc->local_reg[s] < 0) return;
                int found = 0;
                for (int w = 0; w < n_wr; w++) if (wr[w] == s) { found = 1; break; }
                if (!found) {
                    if (n_wr >= 3) return;
                    wr[n_wr++] = s;
                }
            }
            sp -= ns;
            if (has_ld) {
                if (ld_loc >= jc->nlocals || jc->local_types[ld_loc] != AJ_T_INT ||
                    jc->local_reg[ld_loc] < 0)
                    return;
                if (++sp > 4) return;
            }
            break;
        }
        case UNARY_NEGATIVE:
        case UNARY_INVERT:
            if (sp < 1) return;
            break;
        case BINARY_OP:
        case BINARY_OP_ADD_INT:
        case BINARY_OP_SUBTRACT_INT:
        case BINARY_OP_MULTIPLY_INT: {
            int base_op = (arg >= 13) ? (arg - 13) : arg;
            if (sp < 2) return;
            if (base_op != NB_ADD && base_op != NB_SUBTRACT && base_op != NB_MULTIPLY &&
                base_op != NB_AND && base_op != NB_OR && base_op != NB_XOR &&
                base_op != NB_LSHIFT && base_op != NB_RSHIFT)
                return;
            sp--;
            break;
        }
        default:
            return;
        }
    }
    if (sp != 0 || n_wr == 0) return;

    out->valid = 1;
    out->is_for_range = (uint8_t)is_for_range;
    out->iv_local = iv_local;
    out->lim_is_const = lim_is_const;
    out->lim_local = lim_local;
    out->cmp_inclusive = cmp_inclusive;
    out->has_init_load = has_init_load;
    out->init_load_loc = init_load_loc;
    out->use_regs = (uint8_t)use_regs;
    out->depth = depth;
    out->is_unit_step = (uint8_t)is_unit_step;
    out->lim_const = lim_const;
    out->body_start_pc = pcs[body_start_idx];
    out->body_end_pc = pcs[body_end_idx];
    out->exit_pc = exit_pc;
    out->n_written = n_wr;
    for (int w = 0; w < n_wr; w++) out->written_locs[w] = wr[w];
}

typedef struct {
    int     reg;
    uint8_t is_const;
    uint8_t is_local_pin;
    uint8_t bounded_u50;
    uint8_t deferred_asr_shift;
    int64_t cval;
} AJPureVal;

static int
aj_pure_alloc_reg(const AJPureVal *ustk, int sp, int avoid_reg)
{
    for (int r = 0; r <= 4; r++) {
        if (r == avoid_reg) continue;
        int used = 0;
        for (int j = 0; j < sp; j++) {
            if (!ustk[j].is_const && !ustk[j].is_local_pin && ustk[j].reg == r) {
                used = 1;
                break;
            }
        }
        if (!used) return r;
    }
    return -1;
}

static void
aj_pure_materialize_pin(Arm64Asm *a, AJPureVal *ustk, int sp, int pin_reg, int avoid_reg)
{
    for (int j = 0; j < sp; j++) {
        if (!ustk[j].is_const && ustk[j].is_local_pin && ustk[j].reg == pin_reg) {
            int r = aj_pure_alloc_reg(ustk, sp, avoid_reg);
            if (r < 0) { a->err = 1; return; }
            a_mov(a, r, pin_reg);
            ustk[j].reg = r;
            ustk[j].is_local_pin = 0;
        }
    }
}

/* Emit 4x/8x unrolled pure-int64 ALU pre-loop with static range overflow elimination
 * (`0 <= iv < 2^50`) and coalesced `eval_breaker`! */
static void
a_emit_pure_alu_unroll4(Arm64Asm *a, const AngeloJitCode *jc, PyCodeObject *code,
                        const AJPureAluSpec *p, int scalar_lbl, int brk_deopt_lbl, int is_func)
{
    if (!p->valid) return;
    _Py_CODEUNIT *bc = _PyCode_CODE(code);
    int iv_pin = jc->local_reg[p->iv_local];
    int ovf_lbl = is_func ? LBL_FUNC_DEOPT : LBL_U4_OVF_RESTORE;
    static const int save_regs[3] = { 7, X_TMP5, X_TMP6 };

    int uf = ((p->body_end_pc - p->body_start_pc) <= 24) ? 8 : 4;
    int sk_scalar[8];
    int n_sk_scalar = 0;

    uint64_t alu_wmask = 0;
    if (!is_func && !p->is_for_range) {
        if ((jc->local_cond_written & (1U << p->iv_local)) != 0) {
            alu_wmask |= (1ULL << p->iv_local);
        }
        for (int w = 0; w < p->n_written; w++) {
            if ((jc->local_cond_written & (1U << p->written_locs[w])) != 0) {
                alu_wmask |= (1ULL << p->written_locs[w]);
            }
        }
    }

    if (p->is_for_range) {
        /* Hoist ALL range-safety checks ONCE before u_hdr:
         *   step == 1 && len >= uf && start >= 0 && start + len <= 2^50
         * Since start + len is loop-invariant, every iv_k in u_hdr is proven in [0, 2^50)! */
        if (!p->is_unit_step) {
            a_cmp_imm(a, X_RSTP, 1);
            sk_scalar[n_sk_scalar++] = a_skip_begin(a); /* NE -> scalar */
        }
        a_cmp_imm(a, X_RLEN, (uint32_t)uf);
        sk_scalar[n_sk_scalar++] = a_skip_begin(a); /* LT -> scalar */
        a_cmp_imm(a, X_RSTA, 0);
        sk_scalar[n_sk_scalar++] = a_skip_begin(a); /* LT -> scalar */
        a_adds(a, X_TMP0, X_RSTA, X_RLEN);
        sk_scalar[n_sk_scalar++] = a_skip_begin(a); /* VS -> scalar */
        a_mov_imm64(a, 6, (1LL << 50));
        a_cmp(a, X_TMP0, 6);
        sk_scalar[n_sk_scalar++] = a_skip_begin(a); /* GT -> scalar */
    }
    else {
        if (p->lim_is_const) {
            a_mov_imm64(a, 6, p->lim_const);
        }
        else {
            a_load_local(a, jc, p->lim_local, 6);
            a_cmp_imm(a, 6, 0);
            sk_scalar[n_sk_scalar++] = a_skip_begin(a); /* LT -> scalar */
            a_mov_imm64(a, X_TMP0, (1LL << 50) - (int64_t)p->cmp_inclusive);
            a_cmp(a, 6, X_TMP0);
            sk_scalar[n_sk_scalar++] = a_skip_begin(a); /* GT -> scalar */
        }
        a_cmp_imm(a, iv_pin, 0);
        sk_scalar[n_sk_scalar++] = a_skip_begin(a); /* LT -> scalar */
        /* Initial trip-count check BEFORE u4_hdr: branch directly to scalar when
         * rem < uf so `while True: ... if not (i < lim): break` ALWAYS executes >= 1
         * iteration even when initial iv >= lim! */
        a_sub(a, X_TMP0, 6, iv_pin);
        if (p->cmp_inclusive) a_add_imm(a, X_TMP0, X_TMP0, 1);
        a_cmp_imm(a, X_TMP0, (uint32_t)uf);
        sk_scalar[n_sk_scalar++] = a_skip_begin(a); /* LT -> scalar */
    }

    int u4_hdr = a->len;
    int sk_lt_u = -1;

    if (p->is_for_range) {
        a_cmp_imm(a, X_RLEN, (uint32_t)uf);
        sk_lt_u = a_skip_begin(a); /* LT -> scalar */
    }

    /* Coalesced periodic eval_breaker check once per uf iterations */
    a_subs_imm(a, X_TICK, X_TICK, (uint32_t)uf);
    int sk_brk = a_skip_begin(a);
    a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
    a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
    a_ldr(a, X_TMP0, X_TMP0, 0);
    a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
    a_cmp(a, X_TMP0, X_TMP1);
    if (!is_func && !p->is_for_range && alu_wmask != 0) {
        int sk_brk_ok = a_skip_begin(a);
        a_emit_mark_written(a, alu_wmask);
        a_b(a, brk_deopt_lbl);
        a_skip_end_bcond(a, sk_brk_ok, CC_EQ);
    }
    else {
        a_bcond(a, CC_NE, brk_deopt_lbl);
    }
    a_skip_end_bcond(a, sk_brk, CC_GT);

    if (!is_func) {
        for (int w = 0; w < p->n_written; w++) {
            a_mov(a, save_regs[w], jc->local_reg[p->written_locs[w]]);
        }
    }

    int base_iv_reg = p->is_for_range ? X_RSTA : iv_pin;
    for (int k = 0; k < uf; k++) {
        int iv_k_reg = base_iv_reg;
        if (k > 0) {
            a_add_imm(a, 5, base_iv_reg, (uint32_t)k);
            iv_k_reg = 5;
        }
        AJPureVal ustk[8];
        int sp = 0;
        if (p->has_init_load) {
            memset(&ustk[0], 0, sizeof(AJPureVal));
            if (p->init_load_loc == p->iv_local) {
                ustk[0].reg = iv_k_reg;
                ustk[0].is_local_pin = 1;
                ustk[0].bounded_u50 = 1;
            }
            else {
                ustk[0].reg = jc->local_reg[p->init_load_loc];
                ustk[0].is_local_pin = 1;
            }
            sp = 1;
        }

        for (int pc = p->body_start_pc; pc < p->body_end_pc; ) {
            uint8_t op = bc[pc].op.code;
            uint8_t arg = bc[pc].op.arg;
            int sz = aj_instr_size(op);
            switch (op) {
            case NOP:
                break;
            case LOAD_FAST:
            case LOAD_FAST_CHECK:
            case LOAD_FAST_LOAD_FAST: {
                uint8_t pair[2];
                int cnt = (op == LOAD_FAST_LOAD_FAST) ? 2 : 1;
                if (cnt == 2) { pair[0] = arg >> 4; pair[1] = arg & 15; }
                else { pair[0] = arg; }
                for (int j = 0; j < cnt; j++) {
                    memset(&ustk[sp], 0, sizeof(AJPureVal));
                    if (pair[j] == p->iv_local) {
                        ustk[sp].reg = iv_k_reg;
                        ustk[sp].is_local_pin = 1;
                        ustk[sp].bounded_u50 = 1;
                    }
                    else {
                        ustk[sp].reg = jc->local_reg[pair[j]];
                        ustk[sp].is_local_pin = 1;
                    }
                    sp++;
                }
                break;
            }
            case LOAD_CONST: {
                int64_t cv = 0;
                aj_unbox_i64(PyTuple_GET_ITEM(code->co_consts, arg), &cv);
                memset(&ustk[sp], 0, sizeof(AJPureVal));
                ustk[sp].is_const = 1;
                ustk[sp].cval = cv;
                if (cv >= 0 && cv < (1LL << 50)) ustk[sp].bounded_u50 = 1;
                sp++;
                break;
            }
            case STORE_FAST:
            case STORE_FAST_LOAD_FAST:
            case STORE_FAST_STORE_FAST: {
                uint8_t slocs[2];
                int ns = 1, has_ld = 0;
                uint8_t ld_loc = 0;
                if (op == STORE_FAST) { slocs[0] = arg; }
                else if (op == STORE_FAST_LOAD_FAST) { slocs[0] = arg >> 4; ld_loc = arg & 15; has_ld = 1; }
                else { slocs[0] = arg >> 4; slocs[1] = arg & 15; ns = 2; }
                for (int j = 0; j < ns; j++) {
                    AJPureVal v = ustk[--sp];
                    int dpin = jc->local_reg[slocs[j]];
                    int avoid = (!v.is_const && !v.is_local_pin) ? v.reg : -1;
                    aj_pure_materialize_pin(a, ustk, sp, dpin, avoid);
                    if (v.is_const) a_mov_imm64(a, dpin, v.cval);
                    else if (v.reg != dpin) a_mov(a, dpin, v.reg);
                }
                if (has_ld) {
                    memset(&ustk[sp], 0, sizeof(AJPureVal));
                    if (ld_loc == p->iv_local) {
                        ustk[sp].reg = iv_k_reg;
                        ustk[sp].is_local_pin = 1;
                        ustk[sp].bounded_u50 = 1;
                    }
                    else {
                        ustk[sp].reg = jc->local_reg[ld_loc];
                        ustk[sp].is_local_pin = 1;
                    }
                    sp++;
                }
                break;
            }
            case UNARY_NEGATIVE:
            case UNARY_INVERT: {
                AJPureVal v = ustk[--sp];
                int dst = aj_pure_alloc_reg(ustk, sp, -1);
                if (dst < 0) { a->err = 1; return; }
                if (v.is_const) {
                    if (op == UNARY_NEGATIVE && v.cval == INT64_MIN) {
                        a_b(a, ovf_lbl);
                        memset(&ustk[sp], 0, sizeof(AJPureVal));
                        ustk[sp].is_const = 1;
                        sp++;
                        break;
                    }
                    else {
                        int64_t rval = (op == UNARY_INVERT) ? ~v.cval : -v.cval;
                        memset(&ustk[sp], 0, sizeof(AJPureVal));
                        ustk[sp].is_const = 1;
                        ustk[sp].cval = rval;
                        sp++;
                        break;
                    }
                }
                if (op == UNARY_INVERT) {
                    a_mvn(a, dst, v.reg);
                }
                else if (v.bounded_u50) {
                    a_sub(a, dst, X_XZR, v.reg);
                }
                else {
                    a_subs(a, dst, X_XZR, v.reg);
                    a_bcond(a, CC_VS, ovf_lbl);
                }
                memset(&ustk[sp], 0, sizeof(AJPureVal));
                ustk[sp].reg = dst;
                sp++;
                break;
            }
            case BINARY_OP:
            case BINARY_OP_ADD_INT:
            case BINARY_OP_SUBTRACT_INT:
            case BINARY_OP_MULTIPLY_INT: {
                int base_op = (arg >= 13) ? (arg - 13) : arg;
                AJPureVal rhs = ustk[--sp];
                AJPureVal lhs = ustk[--sp];

                /* Fuse (x >> c) immediately followed by (A ^ (x >> c)) -> single EOR_ASR! */
                if (base_op == NB_RSHIFT && !lhs.is_const && rhs.is_const &&
                    rhs.cval >= 1 && rhs.cval <= 63 && sp >= 1 &&
                    !ustk[sp - 1].is_const && !ustk[sp - 1].deferred_asr_shift &&
                    pc + sz < p->body_end_pc && bc[pc + sz].op.code == BINARY_OP)
                {
                    int next_arg = bc[pc + sz].op.arg;
                    int next_base = (next_arg >= 13) ? (next_arg - 13) : next_arg;
                    if (next_base == NB_XOR) {
                        memset(&ustk[sp], 0, sizeof(AJPureVal));
                        ustk[sp].reg = lhs.reg;
                        ustk[sp].is_local_pin = lhs.is_local_pin;
                        ustk[sp].bounded_u50 = lhs.bounded_u50;
                        ustk[sp].deferred_asr_shift = (uint8_t)rhs.cval;
                        sp++;
                        break;
                    }
                }

                int fused_store = 0;
                int dst = -1;
                if (sp == 0 && pc + sz < p->body_end_pc && bc[pc + sz].op.code == STORE_FAST) {
                    uint8_t sloc = bc[pc + sz].op.arg;
                    dst = jc->local_reg[sloc];
                    fused_store = 1;
                }
                else {
                    dst = aj_pure_alloc_reg(ustk, sp, -1);
                }
                if (dst < 0) { a->err = 1; return; }

                int out_u50 = 0;
                if (base_op == NB_XOR && rhs.deferred_asr_shift > 0 && !lhs.is_const) {
                    a_eor_asr(a, dst, lhs.reg, rhs.reg, (uint32_t)rhs.deferred_asr_shift);
                    if (lhs.bounded_u50 && rhs.bounded_u50) out_u50 = 1;
                }
                else if (base_op == NB_MULTIPLY && lhs.bounded_u50 && !lhs.is_const &&
                         rhs.is_const && rhs.cval >= 0 && rhs.cval <= 1024)
                {
                    if (rhs.cval == 0) a_mov_imm64(a, dst, 0);
                    else if (rhs.cval == 1) { if (dst != lhs.reg) a_mov(a, dst, lhs.reg); out_u50 = 1; }
                    else if (rhs.cval == 2) a_lsl_imm(a, dst, lhs.reg, 1);
                    else if (rhs.cval == 3) a_add_lsl(a, dst, lhs.reg, lhs.reg, 1);
                    else if (rhs.cval == 5) a_add_lsl(a, dst, lhs.reg, lhs.reg, 2);
                    else if (rhs.cval == 9) a_add_lsl(a, dst, lhs.reg, lhs.reg, 3);
                    else if ((rhs.cval & (rhs.cval - 1)) == 0) {
                        uint32_t sh = (uint32_t)__builtin_ctzll((unsigned long long)rhs.cval);
                        a_lsl_imm(a, dst, lhs.reg, sh);
                    }
                    else {
                        a_mov_imm64(a, X_TMP3, rhs.cval);
                        a_mul(a, dst, lhs.reg, X_TMP3);
                    }
                }
                else if ((base_op == NB_ADD || base_op == NB_SUBTRACT) && lhs.bounded_u50 &&
                         !lhs.is_const && rhs.is_const && rhs.cval >= -4095 && rhs.cval <= 4095)
                {
                    int64_t delta = (base_op == NB_ADD) ? rhs.cval : -rhs.cval;
                    if (delta == 0) { if (dst != lhs.reg) a_mov(a, dst, lhs.reg); out_u50 = 1; }
                    else if (delta > 0) a_add_imm(a, dst, lhs.reg, (uint32_t)delta);
                    else a_sub_imm(a, dst, lhs.reg, (uint32_t)(-delta));
                }
                else if (base_op == NB_LSHIFT && lhs.bounded_u50 && !lhs.is_const &&
                         rhs.is_const && rhs.cval >= 0 && rhs.cval <= 12)
                {
                    a_lsl_imm(a, dst, lhs.reg, (uint32_t)rhs.cval);
                }
                else if (base_op == NB_RSHIFT && !lhs.is_const && rhs.is_const && rhs.cval >= 0) {
                    uint32_t sh = (rhs.cval >= 63) ? 63U : (uint32_t)rhs.cval;
                    a_asr_imm(a, dst, lhs.reg, sh);
                    if (lhs.bounded_u50) out_u50 = 1;
                }
                else {
                    int lreg = lhs.reg;
                    if (lhs.is_const) { a_mov_imm64(a, X_TMP4, lhs.cval); lreg = X_TMP4; }
                    int rreg = rhs.reg;
                    int r_const_flag = rhs.is_const;
                    if (rhs.is_const) {
                        int direct = 0;
                        uint32_t nb = 0;
                        if ((base_op == NB_ADD || base_op == NB_SUBTRACT) &&
                            rhs.cval > -4096 && rhs.cval < 4096 && rhs.cval != 0) direct = 1;
                        else if (base_op == NB_MULTIPLY && (rhs.cval == 2 || rhs.cval == 3)) direct = 1;
                        else if (base_op == NB_RSHIFT && rhs.cval >= 0) direct = 1;
                        else if (base_op == NB_LSHIFT && rhs.cval >= 0 && rhs.cval < 63) direct = 1;
                        else if (base_op == NB_AND && aj_is_lowbits_mask(rhs.cval, &nb)) direct = 1;
                        if (!direct) {
                            a_mov_imm64(a, X_TMP3, rhs.cval);
                            rreg = X_TMP3;
                            r_const_flag = 0;
                        }
                    }
                    a_emit_int_binop_ex(a, base_op, dst, lreg, rreg, r_const_flag, rhs.cval, ovf_lbl);
                }

                if (fused_store) {
                    pc += sz;
                    sz = aj_instr_size(bc[pc].op.code);
                }
                else {
                    memset(&ustk[sp], 0, sizeof(AJPureVal));
                    ustk[sp].reg = dst;
                    ustk[sp].bounded_u50 = (uint8_t)out_u50;
                    sp++;
                }
                break;
            }
            default:
                a->err = 1;
                return;
            }
            pc += sz;
        }
    }

    if (p->is_for_range) {
        a_add_imm(a, iv_pin, X_RSTA, (uint32_t)(uf - 1));
        a_add_imm(a, X_RSTA, X_RSTA, (uint32_t)uf);
        a_sub_imm(a, X_RLEN, X_RLEN, (uint32_t)uf);
        int back_rel = u4_hdr - a->len;
        a_emit(a, 0x14000000U | ((uint32_t)back_rel & 0x03FFFFFFU));
    }
    else {
        a_add_imm(a, iv_pin, iv_pin, (uint32_t)uf);
        a_sub(a, X_TMP0, 6, iv_pin);
        if (p->cmp_inclusive) a_add_imm(a, X_TMP0, X_TMP0, 1);
        a_cmp_imm(a, X_TMP0, (uint32_t)uf);
        int back_rel = u4_hdr - a->len;
        if (back_rel < -(1 << 18) || back_rel >= (1 << 18)) { a->err = 1; return; }
        a_emit(a, 0x54000000U | (((uint32_t)back_rel & 0x7FFFFU) << 5) | (uint32_t)CC_GE);
        /* Reached ONLY after >= 1 unrolled chunk has executed and rem < uf:
         * if rem <= 0 -> exit loop directly without running an extra scalar iter! */
        if (!is_func && alu_wmask != 0) {
            a_mov(a, X_TMP3, X_TMP0);
            a_emit_mark_written(a, alu_wmask);
            a_cmp_imm(a, X_TMP3, 0);
        }
        else {
            a_cmp_imm(a, X_TMP0, 0);
        }
        if (is_func) {
            a_bcond(a, CC_LE, p->exit_pc);
        }
        else {
            int sk_not_done = a_skip_begin(a);
            a_mov_imm64(a, X_TMP0, p->exit_pc);
            a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, exit_pc));
            a_b(a, LBL_LOOP_BREAK);
            a_skip_end_bcond(a, sk_not_done, CC_GT);
            a_b(a, scalar_lbl);
        }
    }

    /* OSR overflow-restore stub (out-of-line) */
    if (!is_func) {
        a_bind_special(a, LBL_U4_OVF_RESTORE);
        for (int w = 0; w < p->n_written; w++) {
            a_mov(a, jc->local_reg[p->written_locs[w]], save_regs[w]);
        }
        if (!p->is_for_range && alu_wmask != 0) {
            a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, locals_i64) + (size_t)p->iv_local * 8U);
            a_cmp(a, iv_pin, X_TMP0);
            int sk_no_ovf_mark = a_skip_begin(a);
            a_emit_mark_written(a, alu_wmask);
            a_skip_end_bcond(a, sk_no_ovf_mark, CC_EQ);
        }
        a_b(a, scalar_lbl);
    }

    if (p->is_for_range) {
        int sidx = 0;
        if (!p->is_unit_step) a_skip_end_bcond(a, sk_scalar[sidx++], CC_NE);
        a_skip_end_bcond(a, sk_scalar[sidx++], CC_LT);
        a_skip_end_bcond(a, sk_scalar[sidx++], CC_LT);
        a_skip_end_bcond(a, sk_scalar[sidx++], CC_VS);
        a_skip_end_bcond(a, sk_scalar[sidx++], CC_GT);
        a_skip_end_bcond(a, sk_lt_u, CC_LT);
    }
    else {
        int sidx = 0;
        if (!p->lim_is_const) {
            a_skip_end_bcond(a, sk_scalar[sidx++], CC_LT);
            a_skip_end_bcond(a, sk_scalar[sidx++], CC_GT);
        }
        a_skip_end_bcond(a, sk_scalar[sidx++], CC_LT);
        a_skip_end_bcond(a, sk_scalar[sidx++], CC_LT);
    }
}

/* Emit the 4x-unrolled + prefetched fast loop pre-header right before LBL_LOOP_HEADER.
 * Falls straight through to LBL_LOOP_HEADER for < 4 remaining elements or any guard/overflow miss. */
static void
a_emit_outer_unroll4(Arm64Asm *a, const AngeloJitCode *jc, PyCodeObject *code)
{
    if (jc->outer_vec.kind != AJ_VEC_NONE) {
        a_emit_vec_preloop(a, jc, &jc->outer_vec, -1);
        return;
    }
    if (jc->outer_pure_alu.valid) {
        a_emit_pure_alu_unroll4(a, jc, code, &jc->outer_pure_alu, LBL_LOOP_HEADER, LBL_DEOPT_HEADER, 0);
        return;
    }
    if (jc->unroll_kind == 0) return;

    if (jc->unroll_kind == 1) {
        /* 4x unrolled FOR_ITER_LIST / FOR_ITER_TUPLE / FOR_ITER_SEQBUF sum (exact left-to-right order!) */
        uint8_t s_loc = jc->unroll_acc_local;
        uint8_t x_loc = jc->unroll_c0;
        int is_flt = (jc->iter_elem_type == AJ_T_FLOAT);
        int is_seqbuf = (jc->loop_kind == AJ_LOOP_SEQBUF);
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

        if (!is_seqbuf) {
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
        }
        else {
            uint8_t bf = jc->iter0_buf_fmt;
            for (int k = 0; k < 4; k++) {
                int ir = (k == 0) ? X_RSTA : X_TMP5;
                if (k > 0) a_add_imm(a, X_TMP5, X_RSTA, (uint32_t)k);
                switch (bf) {
                case AJ_BUF_F64: a_ldr_d_idx8(a, k, X_RSTP, ir); break;
                case AJ_BUF_F32: a_ldr_s_idx4(a, k, X_RSTP, ir); a_fcvt_ds(a, k, k); break;
                case AJ_BUF_I64: a_ldr_idx8(a, k, X_RSTP, ir); break;
                case AJ_BUF_I32: a_ldrsw_idx4(a, k, X_RSTP, ir); break;
                case AJ_BUF_U8:  a_ldrb_idx(a, k, X_RSTP, ir); break;
                case AJ_BUF_I8:  a_ldrsb_idx(a, k, X_RSTP, ir); break;
                default: break;
                }
            }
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
        /* 8x NEON FMUL.2D (for contiguous f64 buffers) + 4x unrolled fallback dot product:
         * s += a[i] * b[i]. Preserves 100% EXACT left-to-right FMUL -> FADD (NO auto-FMA, NO reassociation!). */
        uint8_t s_loc = jc->unroll_acc_local;
        uint8_t iv = jc->outer_iv_local;
        int c0 = jc->unroll_c0, c1 = jc->unroll_c1;
        int s_pin = jc->local_reg[s_loc];
        if (s_pin < 0) return;
        const AJContSpec *cs0 = &jc->conts[c0];
        const AJContSpec *cs1 = &jc->conts[c1];

        if (cs0->kind == AJ_T_BUFFER && cs0->buf_fmt == AJ_BUF_F64 &&
            cs1->kind == AJ_T_BUFFER && cs1->buf_fmt == AJ_BUF_F64)
        {
            /* Ultra-fast step==1 8x NEON FMUL.2D + exact left-to-right scalar FADD! */
            a_cmp_imm(a, X_RSTP, 1);
            int sk_not1 = a_skip_begin(a);
            a_cmp_imm(a, X_RLEN, 8);
            int sk_lt8 = a_skip_begin(a);

            int b0 = cs0->base_reg;
            if (b0 < 0) { a_ldr(a, 4, X_CTX, offsetof(AngeloJitCtx, cont_items) + (size_t)c0 * 8U); }
            else { a_mov(a, 4, b0); }
            int b1 = cs1->base_reg;
            if (b1 < 0) { a_ldr(a, 5, X_CTX, offsetof(AngeloJitCtx, cont_items) + (size_t)c1 * 8U); }
            else { a_mov(a, 5, b1); }
            a_add_lsl(a, 4, 4, X_RSTA, 3);
            a_add_lsl(a, 5, 5, X_RSTA, 3);
            a_mov(a, 6, X_RSTA); /* x6 = orig_start */

            int u8_hdr = a->len;
            a_cmp_imm(a, X_RLEN, 8);
            int sk_u8_done = a_skip_begin(a);
            a_subs_imm(a, X_TICK, X_TICK, 8);
            int sk_brk8 = a_skip_begin(a);
            a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
            a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
            a_ldr(a, X_TMP0, X_TMP0, 0);
            a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
            a_cmp(a, X_TMP0, X_TMP1);
            int sk_brk_ok = a_skip_begin(a);
            a_cmp(a, X_RSTA, 6);
            int sk_no_iv = a_skip_begin(a);
            a_sub_imm(a, X_TMP0, X_RSTA, 1);
            a_store_local(a, jc, iv, X_TMP0);
            a_skip_end_bcond(a, sk_no_iv, CC_EQ);
            a_b(a, LBL_DEOPT_HEADER);
            a_skip_end_bcond(a, sk_brk_ok, CC_EQ);
            a_skip_end_bcond(a, sk_brk8, CC_GT);

            a_ldp_q_post(a, 0, 1, 4, 32);
            a_ldp_q_post(a, 2, 3, 5, 32);
            if (jc->unroll_op == 0) {
                a_fmul_2d(a, 0, 0, 2);
                a_fmul_2d(a, 1, 1, 3);
            }
            else {
                a_fmul_2d(a, 0, 2, 0);
                a_fmul_2d(a, 1, 3, 1);
            }
            a_ldp_q_post(a, 4, 5, 4, 32);
            a_ldp_q_post(a, 6, 7, 5, 32);
            if (jc->unroll_op == 0) {
                a_fmul_2d(a, 4, 4, 6);
                a_fmul_2d(a, 5, 5, 7);
            }
            else {
                a_fmul_2d(a, 4, 6, 4);
                a_fmul_2d(a, 5, 7, 5);
            }
            a_dup_d_lane1(a, 16, 0);
            a_dup_d_lane1(a, 17, 1);
            a_dup_d_lane1(a, 18, 4);
            a_dup_d_lane1(a, 19, 5);
            a_fadd(a, s_pin, s_pin, 0);
            a_fadd(a, s_pin, s_pin, 16);
            a_fadd(a, s_pin, s_pin, 1);
            a_fadd(a, s_pin, s_pin, 17);
            a_fadd(a, s_pin, s_pin, 4);
            a_fadd(a, s_pin, s_pin, 18);
            a_fadd(a, s_pin, s_pin, 5);
            a_fadd(a, s_pin, s_pin, 19);
            a_add_imm(a, X_RSTA, X_RSTA, 8);
            a_sub_imm(a, X_RLEN, X_RLEN, 8);
            int rel8 = u8_hdr - a->len;
            a_emit(a, 0x14000000U | ((uint32_t)rel8 & 0x03FFFFFFU));

            a_skip_end_bcond(a, sk_u8_done, CC_LT);
            a_cmp(a, X_RSTA, 6);
            int sk_no_iv2 = a_skip_begin(a);
            a_sub_imm(a, X_TMP0, X_RSTA, 1);
            a_store_local(a, jc, iv, X_TMP0);
            a_skip_end_bcond(a, sk_no_iv2, CC_EQ);
            a_skip_end_bcond(a, sk_lt8, CC_LT);
            a_skip_end_bcond(a, sk_not1, CC_NE);
        }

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

            if (jc->unroll_op == 0) a_fmul(a, k, D_TMP0, D_TMP1);
            else a_fmul(a, k, D_TMP1, D_TMP0);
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
    else if (jc->unroll_kind == 4) {
        /* AJ_LOOP_ZIP2 float dot product: 8x NEON FMUL.2D (for f64 arrays) + 4x unrolled fallback!
         * Preserves 100% EXACT left-to-right FMUL -> FADD (NO auto-FMA, NO reassociation!). */
        uint8_t s_loc = jc->unroll_acc_local;
        uint8_t a_loc = jc->unroll_c0;
        uint8_t b_loc = jc->unroll_c1;
        int s_pin = jc->local_reg[s_loc];
        if (s_pin < 0) return;

        if (jc->iter0_sit_kind == AJ_SIT_ARRAY && jc->iter0_buf_fmt == AJ_BUF_F64 &&
            jc->iter1_sit_kind == AJ_SIT_ARRAY && jc->iter1_buf_fmt == AJ_BUF_F64)
        {
            a_cmp_imm(a, X_RLEN, 8);
            int sk_lt8 = a_skip_begin(a);
            a_add_lsl(a, 4, X_RSTP, X_RSTA, 3); /* x4 = &buf0[idx0] */
            a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, iter1_idx_end));
            a_sub(a, X_TMP0, X_TMP0, X_RLEN);
            a_ldr(a, 5, X_CTX, offsetof(AngeloJitCtx, iter1_ptr));
            a_add_lsl(a, 5, 5, X_TMP0, 3); /* x5 = &buf1[idx1] */
            a_mov(a, 6, X_RSTA); /* x6 = orig_start */

            int u8_hdr = a->len;
            a_cmp_imm(a, X_RLEN, 8);
            int sk_u8_done = a_skip_begin(a);
            a_subs_imm(a, X_TICK, X_TICK, 8);
            int sk_brk8 = a_skip_begin(a);
            a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
            a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
            a_ldr(a, X_TMP0, X_TMP0, 0);
            a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
            a_cmp(a, X_TMP0, X_TMP1);
            int sk_brk_ok = a_skip_begin(a);
            a_cmp(a, X_RSTA, 6);
            int sk_no_ab = a_skip_begin(a);
            a_sub_imm(a, X_TMP0, 4, 8);
            a_ldr_d(a, D_TMP0, X_TMP0, 0);
            a_store_local(a, jc, a_loc, D_TMP0);
            a_sub_imm(a, X_TMP0, 5, 8);
            a_ldr_d(a, D_TMP1, X_TMP0, 0);
            a_store_local(a, jc, b_loc, D_TMP1);
            a_skip_end_bcond(a, sk_no_ab, CC_EQ);
            a_b(a, LBL_DEOPT_HEADER);
            a_skip_end_bcond(a, sk_brk_ok, CC_EQ);
            a_skip_end_bcond(a, sk_brk8, CC_GT);

            a_ldp_q_post(a, 0, 1, 4, 32);
            a_ldp_q_post(a, 2, 3, 5, 32);
            if (jc->unroll_op == 0) {
                a_fmul_2d(a, 0, 0, 2);
                a_fmul_2d(a, 1, 1, 3);
            }
            else {
                a_fmul_2d(a, 0, 2, 0);
                a_fmul_2d(a, 1, 3, 1);
            }
            a_ldp_q_post(a, 4, 5, 4, 32);
            a_ldp_q_post(a, 6, 7, 5, 32);
            if (jc->unroll_op == 0) {
                a_fmul_2d(a, 4, 4, 6);
                a_fmul_2d(a, 5, 5, 7);
            }
            else {
                a_fmul_2d(a, 4, 6, 4);
                a_fmul_2d(a, 5, 7, 5);
            }
            a_dup_d_lane1(a, 16, 0);
            a_dup_d_lane1(a, 17, 1);
            a_dup_d_lane1(a, 18, 4);
            a_dup_d_lane1(a, 19, 5);
            a_fadd(a, s_pin, s_pin, 0);
            a_fadd(a, s_pin, s_pin, 16);
            a_fadd(a, s_pin, s_pin, 1);
            a_fadd(a, s_pin, s_pin, 17);
            a_fadd(a, s_pin, s_pin, 4);
            a_fadd(a, s_pin, s_pin, 18);
            a_fadd(a, s_pin, s_pin, 5);
            a_fadd(a, s_pin, s_pin, 19);
            a_add_imm(a, X_RSTA, X_RSTA, 8);
            a_sub_imm(a, X_RLEN, X_RLEN, 8);
            int rel8 = u8_hdr - a->len;
            a_emit(a, 0x14000000U | ((uint32_t)rel8 & 0x03FFFFFFU));

            a_skip_end_bcond(a, sk_u8_done, CC_LT);
            a_cmp(a, X_RSTA, 6);
            int sk_no_ab2 = a_skip_begin(a);
            a_sub_imm(a, X_TMP0, 4, 8);
            a_ldr_d(a, D_TMP0, X_TMP0, 0);
            a_store_local(a, jc, a_loc, D_TMP0);
            a_sub_imm(a, X_TMP0, 5, 8);
            a_ldr_d(a, D_TMP1, X_TMP0, 0);
            a_store_local(a, jc, b_loc, D_TMP1);
            a_skip_end_bcond(a, sk_no_ab2, CC_EQ);
            a_skip_end_bcond(a, sk_lt8, CC_LT);
        }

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

        uint32_t sh0 = (jc->iter0_sit_kind == AJ_SIT_ARRAY && jc->iter0_buf_fmt == AJ_BUF_F32) ? 2U : 3U;
        uint32_t sh1 = (jc->iter1_sit_kind == AJ_SIT_ARRAY && jc->iter1_buf_fmt == AJ_BUF_F32) ? 2U : 3U;
        a_add_lsl(a, 4, X_RSTP, X_RSTA, sh0);
        a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, iter1_idx_end));
        a_sub(a, X_TMP0, X_TMP0, X_RLEN);
        a_ldr(a, 5, X_CTX, offsetof(AngeloJitCtx, iter1_ptr));
        a_add_lsl(a, 5, 5, X_TMP0, sh1);

        /* Load & unbox ALL 4 pairs BEFORE mutating s_pin, a_loc, b_loc, X_RSTA, or X_RLEN! */
        for (int k = 0; k < 4; k++) {
            if (jc->iter0_sit_kind == AJ_SIT_ARRAY) {
                if (jc->iter0_buf_fmt == AJ_BUF_F64) {
                    a_ldr_d(a, D_TMP0, 4, (size_t)k * 8U);
                }
                else {
                    a_mov_imm64(a, X_TMP0, k);
                    a_ldr_s_idx4(a, D_TMP0, 4, X_TMP0);
                    a_fcvt_ds(a, D_TMP0, D_TMP0);
                }
            }
            else {
                a_ldr(a, X_TMP0, 4, (size_t)k * 8U);
                a_emit_unbox_obj_ex(a, X_TMP0, 1, D_TMP0, jc->hoist_pyfloat_reg, LBL_LOOP_HEADER);
            }
            if (jc->iter1_sit_kind == AJ_SIT_ARRAY) {
                if (jc->iter1_buf_fmt == AJ_BUF_F64) {
                    a_ldr_d(a, D_TMP1, 5, (size_t)k * 8U);
                }
                else {
                    a_mov_imm64(a, X_TMP0, k);
                    a_ldr_s_idx4(a, D_TMP1, 5, X_TMP0);
                    a_fcvt_ds(a, D_TMP1, D_TMP1);
                }
            }
            else {
                a_ldr(a, X_TMP0, 5, (size_t)k * 8U);
                a_emit_unbox_obj_ex(a, X_TMP0, 1, D_TMP1, jc->hoist_pyfloat_reg, LBL_LOOP_HEADER);
            }
            if (jc->unroll_op == 0) a_fmul(a, k, D_TMP0, D_TMP1);
            else a_fmul(a, k, D_TMP1, D_TMP0);
            if (k == 3) {
                a_fmov(a, 6, D_TMP0);
                a_fmov(a, 7, D_TMP1);
            }
        }
        a_fadd(a, s_pin, s_pin, 0);
        a_fadd(a, s_pin, s_pin, 1);
        a_fadd(a, s_pin, s_pin, 2);
        a_fadd(a, s_pin, s_pin, 3);
        a_store_local(a, jc, a_loc, 6);
        a_store_local(a, jc, b_loc, 7);
        a_add_imm(a, X_RSTA, X_RSTA, 4);
        a_sub_imm(a, X_RLEN, X_RLEN, 4);
        int back_rel = u4_hdr - a->len;
        a_emit(a, 0x14000000U | ((uint32_t)back_rel & 0x03FFFFFFU));
    }
}

static inline int
aj_loop_store_ok(const AngeloJitCode *jc, const AJStackVal *v, uint8_t dst)
{
    if (v->type == AJ_T_BOOL) return 1;
    if (v->is_fresh && !v->is_local) return 1;
    if (v->iter_src == 1 && dst == jc->iter_target_local[0]) return 1;
    if (v->iter_src == 2 && dst == jc->iter_target_local[1]) return 1;
    return 0;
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
        a_emit_outer_unroll4(a, jc, code);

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
        else if (jc->loop_kind == AJ_LOOP_SEQBUF) {
            a_cmp_imm(a, X_RLEN, 0);
            a_bcond(a, CC_LE, LBL_LOOP_DONE);
            a_emit_seq_iter_load(a, jc, 0, jc->iter0_sit_kind, jc->iter0_buf_fmt,
                                 jc->iter_elem_type, 0, LBL_DEOPT_HEADER);
            a_emit_save_snapshot(a, jc);
            a_add_imm(a, X_RSTA, X_RSTA, 1);
            a_sub_imm(a, X_RLEN, X_RLEN, 1);
        }
        else if (jc->loop_kind == AJ_LOOP_ENUMERATE) {
            int r_val0 = (jc->iter_elem_type == AJ_T_FLOAT) ? 0 : 1; /* i (TOS) */
            a_cmp_imm(a, X_RLEN, 0);
            a_bcond(a, CC_LE, LBL_LOOP_DONE);
            /* Load/unbox x into reg 0 BEFORE mutating state (deopts cleanly on type mismatch) */
            a_emit_seq_iter_load(a, jc, 0, jc->iter0_sit_kind, jc->iter0_buf_fmt,
                                 jc->iter_elem_type, 0, LBL_DEOPT_HEADER);
            /* Compute i = iter1_idx_end - X_RLEN into r_val0 */
            a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, iter1_idx_end));
            a_sub(a, r_val0, X_TMP0, X_RLEN);
            a_emit_save_snapshot(a, jc);
            if (jc->iter0_sit_kind == AJ_SIT_RANGE) a_add(a, X_RSTA, X_RSTA, X_RSTP);
            else a_add_imm(a, X_RSTA, X_RSTA, 1);
            a_sub_imm(a, X_RLEN, X_RLEN, 1);
        }
        else if (jc->loop_kind == AJ_LOOP_ZIP2) {
            int r_val0 = (jc->iter_elem_type == jc->iter1_elem_type) ? 1 : 0; /* a (TOS) */
            a_cmp_imm(a, X_RLEN, 0);
            a_bcond(a, CC_LE, LBL_LOOP_DONE);
            /* Load/unbox BOTH elements BEFORE mutating state (clean deopt on type mismatch) */
            a_emit_seq_iter_load(a, jc, 0, jc->iter0_sit_kind, jc->iter0_buf_fmt,
                                 jc->iter_elem_type, r_val0, LBL_DEOPT_HEADER);
            a_emit_seq_iter_load(a, jc, 1, jc->iter1_sit_kind, jc->iter1_buf_fmt,
                                 jc->iter1_elem_type, 0, LBL_DEOPT_HEADER);
            a_emit_save_snapshot(a, jc);
            if (jc->iter0_sit_kind == AJ_SIT_RANGE) a_add(a, X_RSTA, X_RSTA, X_RSTP);
            else a_add_imm(a, X_RSTA, X_RSTA, 1);
            a_sub_imm(a, X_RLEN, X_RLEN, 1);
        }
        else {
            a_emit_save_snapshot(a, jc);
        }
    }

    int pc = start_pc;
    if (jc->loop_kind == AJ_LOOP_RANGE || jc->loop_kind == AJ_LOOP_LIST ||
        jc->loop_kind == AJ_LOOP_TUPLE || jc->loop_kind == AJ_LOOP_SEQBUF)
    {
        memset(&stk[0], 0, sizeof(AJStackVal));
        stk[0].type = (jc->loop_kind == AJ_LOOP_RANGE) ? AJ_T_INT : jc->iter_elem_type;
        stk[0].iv_loop_id = (jc->loop_kind == AJ_LOOP_RANGE && jc->outer_iv_local != 0xFF) ? 0 : -1;
        stk[0].is_fresh = (jc->loop_kind == AJ_LOOP_RANGE || jc->loop_kind == AJ_LOOP_SEQBUF) ? 1 : 0;
        stk[0].iter_src = (jc->loop_kind == AJ_LOOP_LIST || jc->loop_kind == AJ_LOOP_TUPLE) ? 1 : 0;
        sreg[0] = 0;
        sp = 1;
        pc += aj_instr_size(bc[start_pc].op.code);
        if (jc->loop_kind == AJ_LOOP_LIST || jc->loop_kind == AJ_LOOP_TUPLE) {
            if (jc->iter_elem_type == AJ_T_FLOAT) jc->uses_pyfloat_type = 1;
            else jc->uses_pylong_type = 1;
        }
    }
    else if (jc->loop_kind == AJ_LOOP_ENUMERATE) {
        int p_unp = start_pc + aj_instr_size(bc[start_pc].op.code);
        if (p_unp >= end_pc) return 0;
        memset(&stk[0], 0, sizeof(AJStackVal));
        memset(&stk[1], 0, sizeof(AJStackVal));
        stk[0].type = jc->iter_elem_type; /* val1 = x (below TOS) */
        stk[0].iv_loop_id = -1;
        stk[0].is_fresh = (jc->iter0_sit_kind != AJ_SIT_LIST && jc->iter0_sit_kind != AJ_SIT_TUPLE) ? 1 : 0;
        stk[0].iter_src = (jc->iter0_sit_kind == AJ_SIT_LIST || jc->iter0_sit_kind == AJ_SIT_TUPLE) ? 1 : 0;
        sreg[0] = 0;
        stk[1].type = AJ_T_INT;           /* val0 = i (TOS) */
        stk[1].iv_loop_id = -1;
        stk[1].is_fresh = 1;
        sreg[1] = (jc->iter_elem_type == AJ_T_FLOAT) ? 0 : 1;
        sp = 2;
        pc = p_unp + aj_instr_size(bc[p_unp].op.code);
        if (jc->iter0_sit_kind == AJ_SIT_LIST || jc->iter0_sit_kind == AJ_SIT_TUPLE) {
            if (jc->iter_elem_type == AJ_T_FLOAT) jc->uses_pyfloat_type = 1;
            else jc->uses_pylong_type = 1;
        }
    }
    else if (jc->loop_kind == AJ_LOOP_ZIP2) {
        int p_unp = start_pc + aj_instr_size(bc[start_pc].op.code);
        if (p_unp >= end_pc) return 0;
        memset(&stk[0], 0, sizeof(AJStackVal));
        memset(&stk[1], 0, sizeof(AJStackVal));
        stk[0].type = jc->iter1_elem_type; /* val1 = b (below TOS) */
        stk[0].iv_loop_id = -1;
        stk[0].is_fresh = (jc->iter1_sit_kind != AJ_SIT_LIST && jc->iter1_sit_kind != AJ_SIT_TUPLE) ? 1 : 0;
        stk[0].iter_src = (jc->iter1_sit_kind == AJ_SIT_LIST || jc->iter1_sit_kind == AJ_SIT_TUPLE) ? 2 : 0;
        sreg[0] = 0;
        stk[1].type = jc->iter_elem_type;  /* val0 = a (TOS) */
        stk[1].iv_loop_id = -1;
        stk[1].is_fresh = (jc->iter0_sit_kind != AJ_SIT_LIST && jc->iter0_sit_kind != AJ_SIT_TUPLE) ? 1 : 0;
        stk[1].iter_src = (jc->iter0_sit_kind == AJ_SIT_LIST || jc->iter0_sit_kind == AJ_SIT_TUPLE) ? 1 : 0;
        sreg[1] = (jc->iter_elem_type == jc->iter1_elem_type) ? 1 : 0;
        sp = 2;
        pc = p_unp + aj_instr_size(bc[p_unp].op.code);
        if (jc->iter0_sit_kind == AJ_SIT_LIST || jc->iter0_sit_kind == AJ_SIT_TUPLE) {
            if (jc->iter_elem_type == AJ_T_FLOAT) jc->uses_pyfloat_type = 1;
            else jc->uses_pylong_type = 1;
        }
        if (jc->iter1_sit_kind == AJ_SIT_LIST || jc->iter1_sit_kind == AJ_SIT_TUPLE) {
            if (jc->iter1_elem_type == AJ_T_FLOAT) jc->uses_pyfloat_type = 1;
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
                live_outer_range_ok = 1;
            }
        }
    }

    int reachable = 1;
    int seen_branch_or_inner = 0;
    uint8_t is_tgt[AJ_MAX_BC_LEN + 1];
    memset(is_tgt, 0, (size_t)(region_len + 1));
    for (int spc = start_pc; spc < end_pc; ) {
        uint8_t sop = bc[spc].op.code;
        int ssz = aj_instr_size(sop);
        if (sop == EXTENDED_ARG) return 0;
        int t = -1;
        if (sop == POP_JUMP_IF_FALSE || sop == POP_JUMP_IF_TRUE || sop == JUMP_FORWARD)
            t = spc + ssz + (int)bc[spc].op.arg;
        else if (sop == JUMP_BACKWARD || sop == JUMP_BACKWARD_NO_INTERRUPT)
            t = spc + ssz - (int)bc[spc].op.arg;
        else if (sop == FOR_ITER || sop == FOR_ITER_RANGE)
            t = spc + 2 + (int)bc[spc].op.arg + 2;
        if (t >= start_pc && t <= end_pc) is_tgt[t - start_pc] = 1;
        spc += ssz;
    }
    if (jc->loop_kind == AJ_LOOP_ENUMERATE || jc->loop_kind == AJ_LOOP_ZIP2) {
        int p_unp = start_pc + aj_instr_size(bc[start_pc].op.code);
        if (p_unp >= end_pc || is_tgt[p_unp - start_pc]) return 0;
    }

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
        if (cur_lid >= 0 || is_tgt[rel]) seen_branch_or_inner = 1;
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
                stk[sp].is_local = 1;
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
                stk[sp].is_fresh = ((cur_lid < 0 && (jc->local_fresh_mask & (1U << idx)) != 0) ||
                                    (cur_lid >= 0 && jc->inner_loops[cur_lid].is_for_range &&
                                     jc->inner_loops[cur_lid].iv_local == idx &&
                                     jc->inner_loops[cur_lid].iv_single_read)) ? 1 : 0;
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
            if (!aj_loop_store_ok(jc, &v, arg)) return 0;
            if (jc->local_types[arg] == AJ_T_UNDEF) {
                jc->local_types[arg] = v.type;
            }
            else if (jc->local_types[arg] != v.type) {
                return 0;
            }
            jc->local_written[arg] = 1;
            if (a == NULL && jc->loop_kind != AJ_LOOP_WHILE && !seen_branch_or_inner &&
                arg != jc->iter_target_local[0] && arg != jc->iter_target_local[1])
            {
                jc->local_always_written |= (1U << arg);
            }
            AJ_RECORD_LOCAL_STORE(pc, arg);
            if (a != NULL) {
                a_store_local(a, jc, arg, sreg[sp]);
                if ((jc->local_cond_written & (1U << arg)) != 0) {
                    a_emit_mark_written(a, 1ULL << arg);
                }
            }
            break;
        }

        case STORE_FAST_LOAD_FAST: {
            uint8_t st = arg >> 4, ld = arg & 15;
            if (st >= jc->nlocals || ld >= jc->nlocals || sp < 1) return 0;
            AJStackVal v = stk[--sp];
            if (v.type != AJ_T_INT && v.type != AJ_T_FLOAT && v.type != AJ_T_BOOL) return 0;
            if (!aj_loop_store_ok(jc, &v, st)) return 0;
            if (jc->local_types[st] == AJ_T_UNDEF) jc->local_types[st] = v.type;
            else if (jc->local_types[st] != v.type) return 0;
            jc->local_written[st] = 1;
            if (a == NULL && jc->loop_kind != AJ_LOOP_WHILE && !seen_branch_or_inner &&
                st != jc->iter_target_local[0] && st != jc->iter_target_local[1])
            {
                jc->local_always_written |= (1U << st);
            }
            AJ_RECORD_LOCAL_STORE(pc, st);
            if (a != NULL) {
                a_store_local(a, jc, st, sreg[sp]);
                if ((jc->local_cond_written & (1U << st)) != 0) {
                    a_emit_mark_written(a, 1ULL << st);
                }
            }

            uint8_t lt = jc->local_types[ld];
            if (lt == AJ_T_UNDEF) return 0;
            jc->local_read[ld] = 1;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = lt;
            stk[sp].local_idx = ld;
            stk[sp].is_local = 1;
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
            stk[sp].is_fresh = ((cur_lid < 0 && (jc->local_fresh_mask & (1U << ld)) != 0) ||
                                (cur_lid >= 0 && jc->inner_loops[cur_lid].is_for_range &&
                                 jc->inner_loops[cur_lid].iv_local == ld &&
                                 jc->inner_loops[cur_lid].iv_single_read)) ? 1 : 0;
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
                if (!aj_loop_store_ok(jc, &v, pair[k])) return 0;
                if (jc->local_types[pair[k]] == AJ_T_UNDEF) jc->local_types[pair[k]] = v.type;
                else if (jc->local_types[pair[k]] != v.type) return 0;
                jc->local_written[pair[k]] = 1;
                if (a == NULL && jc->loop_kind != AJ_LOOP_WHILE && !seen_branch_or_inner &&
                    pair[k] != jc->iter_target_local[0] && pair[k] != jc->iter_target_local[1])
                {
                    jc->local_always_written |= (1U << pair[k]);
                }
                AJ_RECORD_LOCAL_STORE(pc, pair[k]);
                if (a != NULL) {
                    a_store_local(a, jc, pair[k], sreg[sp]);
                    if ((jc->local_cond_written & (1U << pair[k])) != 0) {
                        a_emit_mark_written(a, 1ULL << pair[k]);
                    }
                }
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
                stk[sp].is_fresh = _PY_IS_SMALL_INT(iv) ? 1 : 0;
                sreg[sp] = next_x;
                if (a != NULL) a_mov_imm64(a, next_x, iv);
            }
            else if (PyBool_Check(c)) {
                if (next_x > 7) return 0;
                stk[sp].type = AJ_T_BOOL;
                stk[sp].is_fresh = 1;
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
            /* Duplicating a stack value means a single CPython object would be shared
             * across both uses (e.g. walrus `[(y := x*2) for x in xs]`), so clear is_fresh
             * on both source and copy to preserve exact `is` identity in LIST_APPEND! */
            stk[sp - arg].is_fresh = 0;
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
            aj_clear_val_meta(v);
            v->is_fresh = 1;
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
            aj_clear_val_meta(v);
            v->is_fresh = 1;
            if (a != NULL) a_mvn(a, sreg[sp - 1], sreg[sp - 1]);
            break;
        }

        case UNARY_NOT: {
            if (sp < 1) return 0;
            AJStackVal v = stk[sp - 1];
            aj_clear_val_meta(&stk[sp - 1]);
            stk[sp - 1].is_fresh = 1;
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
                stk[sp].is_fresh = 1;
                sreg[sp] = dst_d;
                sp++;
            }
            else if ((lhs.type == AJ_T_INT || lhs.type == AJ_T_BOOL) &&
                     (rhs.type == AJ_T_INT || rhs.type == AJ_T_BOOL))
            {
                if (base_op == NB_POWER || base_op == NB_MATRIX_MULTIPLY) return 0;
                int no_fault = (base_op == NB_AND || base_op == NB_OR || base_op == NB_XOR ||
                                (base_op == NB_RSHIFT && rhs.is_const_i64 && rhs.const_i64 >= 0));
                if (!no_fault) {
                    AJ_RECORD_FAULT(pc);
                }
                if (a != NULL) {
                    if (!a_emit_int_binop_ex(a, base_op, lr, lr, rr,
                                             rhs.is_const_i64, rhs.const_i64, deopt_lbl))
                        return 0;
                }
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = (lhs.type == AJ_T_BOOL && rhs.type == AJ_T_BOOL &&
                                (base_op == NB_AND || base_op == NB_OR || base_op == NB_XOR))
                               ? AJ_T_BOOL : AJ_T_INT;
                stk[sp].iv_loop_id = -1;
                /* CPython long_rem / long_rshift(x, 0) may return lhs itself (preserving `is`
                 * identity when |a|<|b| with multi-digit operands or a <= -2^30 for >> 0). */
                stk[sp].is_fresh = (base_op != NB_REMAINDER && base_op != NB_RSHIFT) ? 1 : 0;
                /* Track loop-invariant affine expressions: base + iv, iv + base, iv +/- const */
                if (stk[sp].type == AJ_T_INT) {
                    if (base_op == NB_ADD && lhs.iv_loop_id >= 0 &&
                        lhs.affine_base_p1 == 0 && lhs.affine_const_off == 0)
                    {
                        if (rhs.is_local && aj_is_invariant_int_local(jc, lhs.iv_loop_id, rhs.local_idx)) {
                            stk[sp].iv_loop_id = lhs.iv_loop_id;
                            stk[sp].affine_base_p1 = (uint8_t)(rhs.local_idx + 1U);
                        }
                        else if (rhs.is_const_i64 && rhs.const_i64 >= -1048576 && rhs.const_i64 <= 1048576) {
                            stk[sp].iv_loop_id = lhs.iv_loop_id;
                            stk[sp].affine_const_off = (int32_t)rhs.const_i64;
                        }
                    }
                    else if (base_op == NB_ADD && rhs.iv_loop_id >= 0 &&
                             rhs.affine_base_p1 == 0 && rhs.affine_const_off == 0)
                    {
                        if (lhs.is_local && aj_is_invariant_int_local(jc, rhs.iv_loop_id, lhs.local_idx)) {
                            stk[sp].iv_loop_id = rhs.iv_loop_id;
                            stk[sp].affine_base_p1 = (uint8_t)(lhs.local_idx + 1U);
                        }
                        else if (lhs.is_const_i64 && lhs.const_i64 >= -1048576 && lhs.const_i64 <= 1048576) {
                            stk[sp].iv_loop_id = rhs.iv_loop_id;
                            stk[sp].affine_const_off = (int32_t)lhs.const_i64;
                        }
                    }
                    else if (base_op == NB_SUBTRACT && lhs.iv_loop_id >= 0 &&
                             lhs.affine_base_p1 == 0 && lhs.affine_const_off == 0 &&
                             rhs.is_const_i64 && rhs.const_i64 >= -1048576 && rhs.const_i64 <= 1048576)
                    {
                        stk[sp].iv_loop_id = lhs.iv_loop_id;
                        stk[sp].affine_const_off = (int32_t)(-rhs.const_i64);
                    }
                }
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

            /* Fuse COMPARE_OP* + POP_JUMP_IF_FALSE/TRUE when POP_JUMP is not a branch target */
            int next_pc = pc + sz;
            int fused_j = (next_pc < end_pc && !is_tgt[next_pc - start_pc] &&
                           (bc[next_pc].op.code == POP_JUMP_IF_FALSE ||
                            bc[next_pc].op.code == POP_JUMP_IF_TRUE));
            if (fused_j) {
                seen_branch_or_inner = 1;
                uint8_t jop = bc[next_pc].op.code;
                int jsz = aj_instr_size(jop);
                int target_pc = next_pc + jsz + (int)bc[next_pc].op.arg;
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
                    if (is_flt) {
                        int dl = (lhs.type == AJ_T_FLOAT) ? lr : D_TMP0;
                        int dr = (rhs.type == AJ_T_FLOAT) ? rr : D_TMP1;
                        if (lhs.type == AJ_T_INT) a_emit_scvtf_exact(a, dl, lr, deopt_lbl);
                        else if (lhs.type == AJ_T_BOOL) a_scvtf(a, dl, lr);
                        if (rhs.type == AJ_T_INT) a_emit_scvtf_exact(a, dr, rr, deopt_lbl);
                        else if (rhs.type == AJ_T_BOOL) a_scvtf(a, dr, rr);
                        a_fcmp(a, dl, dr);
                    }
                    else if (rhs.is_const_i64 && rhs.const_i64 >= 0 && rhs.const_i64 < 4096) {
                        a_cmp_imm(a, lr, (uint32_t)rhs.const_i64);
                    }
                    else {
                        a_cmp(a, lr, rr);
                    }
                    int bcc = (jop == POP_JUMP_IF_TRUE) ? cc : (cc ^ 1);
                    if (is_exit) {
                        int sk_exit = a_skip_begin(a);
                        a_mov_imm64(a, X_TMP0, target_pc);
                        a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, exit_pc));
                        a_b(a, LBL_LOOP_BREAK);
                        a_skip_end_bcond(a, sk_exit, bcc ^ 1);
                    }
                    else {
                        a_bcond(a, bcc, target_pc - start_pc);
                    }
                }
                sz += jsz;
                break;
            }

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
                else if (rhs.is_const_i64 && rhs.const_i64 >= 0 && rhs.const_i64 < 4096) {
                    a_cmp_imm(a, lr, (uint32_t)rhs.const_i64);
                }
                else {
                    a_cmp(a, lr, rr);
                }
                a_cset(a, dst_x, cc);
            }
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = AJ_T_BOOL;
            stk[sp].iv_loop_id = -1;
            stk[sp].is_fresh = 1;
            sreg[sp] = dst_x;
            sp++;
            break;
        }

        case TO_BOOL:
        case TO_BOOL_INT:
        case TO_BOOL_BOOL: {
            if (sp < 1) return 0;
            AJStackVal v = stk[sp - 1];
            aj_clear_val_meta(&stk[sp - 1]);
            stk[sp - 1].is_fresh = 1;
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

            /* Loop-invariant BCE eligibility (both bare cont[iv] and affine cont[base + iv + off]) */
            int is_bce = 0;
            int is_affine = (idxv.affine_base_p1 != 0 || idxv.affine_const_off != 0);
            int8_t abase = (idxv.affine_base_p1 != 0) ? (int8_t)(idxv.affine_base_p1 - 1) : -1;
            if (idxv.iv_loop_id == 0) {
                if (!is_affine) {
                    if (a == NULL) {
                        if (live_outer_range_ok && live_outer_min >= 0 &&
                            live_clen >= 0 && live_outer_max < live_clen)
                        {
                            jc->outer_bce_cont_mask |= (uint8_t)(1U << objv.cont_idx);
                            is_bce = 1;
                        }
                    }
                    else if ((jc->outer_bce_cont_mask & (1U << objv.cont_idx)) != 0) {
                        is_bce = 1;
                    }
                }
                else {
                    if (a == NULL) {
                        int64_t live_bv = 0;
                        int bv_ok = (abase < 0) ? 1 : aj_unbox_i64(frame->localsplus[abase], &live_bv);
                        if (live_outer_range_ok && bv_ok && live_clen >= 0) {
                            __int128 lo = (__int128)live_bv + (__int128)idxv.affine_const_off + (__int128)live_outer_min;
                            __int128 hi = (__int128)live_bv + (__int128)idxv.affine_const_off + (__int128)live_outer_max;
                            if (lo >= 0 && hi < (__int128)live_clen &&
                                aj_add_affine_bce(jc->outer_affine_bce, &jc->n_outer_affine_bce,
                                                  objv.cont_idx, abase, idxv.affine_const_off))
                            {
                                if (abase >= 0) jc->local_read[abase] = 1;
                                is_bce = 1;
                            }
                        }
                    }
                    else if (aj_has_affine_bce(jc->outer_affine_bce, jc->n_outer_affine_bce,
                                               objv.cont_idx, abase, idxv.affine_const_off))
                    {
                        is_bce = 1;
                    }
                }
            }
            else if (idxv.iv_loop_id > 0) {
                int iv_lid = idxv.iv_loop_id - 1;
                if (!is_affine) {
                    if (a == NULL) {
                        jc->inner_loops[iv_lid].bce_cont_mask |= (uint8_t)(1U << objv.cont_idx);
                        is_bce = 1;
                    }
                    else if ((jc->inner_loops[iv_lid].bce_cont_mask & (1U << objv.cont_idx)) != 0) {
                        is_bce = 1;
                    }
                }
                else {
                    if (a == NULL) {
                        if (aj_add_affine_bce(jc->inner_loops[iv_lid].affine_bce,
                                              &jc->inner_loops[iv_lid].n_affine_bce,
                                              objv.cont_idx, abase, idxv.affine_const_off))
                        {
                            if (abase >= 0) jc->local_read[abase] = 1;
                            is_bce = 1;
                        }
                    }
                    else if (aj_has_affine_bce(jc->inner_loops[iv_lid].affine_bce,
                                               jc->inner_loops[iv_lid].n_affine_bce,
                                               objv.cont_idx, abase, idxv.affine_const_off))
                    {
                        is_bce = 1;
                    }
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
            stk[sp].is_fresh = (objv.type == AJ_T_BUFFER) ? 1 : 0;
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

            /* Check BCE eligibility (bare cont[iv] or affine cont[base + iv + off]) */
            int is_bce = 0;
            int is_affine = (idxv.affine_base_p1 != 0 || idxv.affine_const_off != 0);
            int8_t abase = (idxv.affine_base_p1 != 0) ? (int8_t)(idxv.affine_base_p1 - 1) : -1;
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
                    if (!is_affine) {
                        if (live_outer_range_ok && live_outer_min >= 0 &&
                            live_clen >= 0 && live_outer_max < live_clen)
                        {
                            jc->outer_bce_cont_mask |= (uint8_t)(1U << objv.cont_idx);
                            is_bce = 1;
                        }
                    }
                    else {
                        int64_t live_bv = 0;
                        int bv_ok = (abase < 0) ? 1 : aj_unbox_i64(frame->localsplus[abase], &live_bv);
                        if (live_outer_range_ok && bv_ok && live_clen >= 0) {
                            __int128 lo = (__int128)live_bv + (__int128)idxv.affine_const_off + (__int128)live_outer_min;
                            __int128 hi = (__int128)live_bv + (__int128)idxv.affine_const_off + (__int128)live_outer_max;
                            if (lo >= 0 && hi < (__int128)live_clen &&
                                aj_add_affine_bce(jc->outer_affine_bce, &jc->n_outer_affine_bce,
                                                  objv.cont_idx, abase, idxv.affine_const_off))
                            {
                                if (abase >= 0) jc->local_read[abase] = 1;
                                is_bce = 1;
                            }
                        }
                    }
                }
                else if (!is_affine) {
                    if ((jc->outer_bce_cont_mask & (1U << objv.cont_idx)) != 0) is_bce = 1;
                }
                else {
                    if (aj_has_affine_bce(jc->outer_affine_bce, jc->n_outer_affine_bce,
                                          objv.cont_idx, abase, idxv.affine_const_off))
                        is_bce = 1;
                }
            }
            else if (idxv.iv_loop_id > 0) {
                int iv_lid = idxv.iv_loop_id - 1;
                if (!is_affine) {
                    if (a == NULL) {
                        jc->inner_loops[iv_lid].bce_cont_mask |= (uint8_t)(1U << objv.cont_idx);
                        is_bce = 1;
                    }
                    else if ((jc->inner_loops[iv_lid].bce_cont_mask & (1U << objv.cont_idx)) != 0) {
                        is_bce = 1;
                    }
                }
                else {
                    if (a == NULL) {
                        if (aj_add_affine_bce(jc->inner_loops[iv_lid].affine_bce,
                                              &jc->inner_loops[iv_lid].n_affine_bce,
                                              objv.cont_idx, abase, idxv.affine_const_off))
                        {
                            if (abase >= 0) jc->local_read[abase] = 1;
                            is_bce = 1;
                        }
                    }
                    else if (aj_has_affine_bce(jc->inner_loops[iv_lid].affine_bce,
                                               jc->inner_loops[iv_lid].n_affine_bce,
                                               objv.cont_idx, abase, idxv.affine_const_off))
                    {
                        is_bce = 1;
                    }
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
            if (!(val.is_fresh && !val.is_local)) return 0;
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
            if (a == NULL && jc->loop_kind != AJ_LOOP_WHILE && !seen_branch_or_inner) {
                jc->slot_always_written |= (uint8_t)(1U << sidx);
            }
            AJ_RECORD_SLOT_STORE(pc, sidx);
            if (a != NULL) {
                a_store_slot(a, jc, sidx, sreg[sp - 2]);
                if ((jc->slot_cond_written & (1U << sidx)) != 0) {
                    a_emit_mark_written(a, 1ULL << (32 + sidx));
                }
            }
            sp -= 2;
            break;
        }

        case LOAD_ATTR_METHOD_NO_DICT: {
            if (sp < 1 || (arg & 1) == 0 || sp + 1 >= AJ_MAX_STACK) return 0;
            if (stk[sp - 1].type != AJ_T_SLOT_OBJ) return 0;
            uint8_t sloc = stk[sp - 1].local_idx;
            uint32_t tp_ver = read_u32(&bc[pc + 2].cache);
            PyObject *sobj = frame->localsplus[sloc];
            if (tp_ver == 0 || sobj == NULL || Py_TYPE(sobj)->tp_version_tag != tp_ver) return 0;
            PyObject *descr = read_obj(&bc[pc + 6].cache);
            if (descr == NULL || !PyFunction_Check(descr)) return 0;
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
                    while (pc2 < end_pc && bc[pc2].op.code == GET_ITER) {
                        pc2 += aj_instr_size(GET_ITER);
                    }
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
                        a_emit_vrange_setup(a, jc->inner_loops[tgt_lid].depth, 0, nargs,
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
                if (iid == AJ_INT_LEN || iid == AJ_INT_MATH_SQRT || iid == AJ_INT_MATH_FABS ||
                    iid == AJ_INT_MATH_FMA ||
                    ((iid == AJ_INT_MATH_FLOOR || iid == AJ_INT_MATH_CEIL ||
                      iid == AJ_INT_MATH_TRUNC || iid == AJ_INT_INT) &&
                     nargs == 1 && stk[mpos + 2].type != AJ_T_INT) ||
                    (iid == AJ_INT_FLOAT && nargs == 1 && stk[mpos + 2].type != AJ_T_FLOAT))
                {
                    retv.is_fresh = 1;
                }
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
                int caller_always_wr = (jc->loop_kind != AJ_LOOP_WHILE &&
                                        !seen_branch_or_inner && cur_lid < 0);
                if (!aj_inline_leaf_callable(jc, tstate, frame, mg->callee_func,
                                             has_self, mg->self_local, nargs,
                                             &stk[mpos + 2], &sreg[mpos + 2],
                                             rx, rd, caller_always_wr, a, &ms->inl, deopt_lbl,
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
            if (sp < 1) return 0;
            if (stk[sp - 1].type == AJ_T_VRANGE_IT) {
                /* Redundant GET_ITER emitted by CPython 3.13 for nested comprehensions */
                break;
            }
            if (stk[sp - 1].type != AJ_T_VRANGE) return 0;
            uint8_t lid = stk[sp - 1].inner_lid;
            if (a != NULL) {
                /* Emit inner-loop-invariant BCE check ONCE before entering inner FOR_ITER! */
                a_emit_inner_bce_guard(a, jc, &jc->inner_loops[lid], (int)lid);
                if (jc->inner_loops[lid].vec.kind != AJ_VEC_NONE) {
                    a_emit_vec_preloop(a, jc, &jc->inner_loops[lid].vec, (int)lid);
                }
            }
            stk[sp - 1].type = AJ_T_VRANGE_IT;
            stk[sp - 1].inner_lid = lid;
            break;
        }

        case LIST_APPEND: {
            /* PEP 709 inline list comprehension: (list, unused[arg-1], v -- list, unused[arg-1]).
             * Outer loop MUST be a FOR_ITER* loop (outer iter is at sp_hdr[-1], list at sp_hdr[-2]),
             * and every stack item below `v` MUST be an inner AJ_T_VRANGE_IT (zero live caller-saved
             * expression regs across BLR, AND exact stack distance arg == sp + 1!). */
            if (jc->loop_kind == AJ_LOOP_WHILE || sp < 1 || (int)arg != sp + 1) return 0;
            for (int k = 0; k < sp - 1; k++) {
                if (stk[k].type != AJ_T_VRANGE_IT) return 0;
            }
            AJStackVal v = stk[--sp];
            int vr = sreg[sp];
            if (v.type != AJ_T_FLOAT && v.type != AJ_T_INT && v.type != AJ_T_BOOL) return 0;
            /* Preserve CPython `is` object identity & memory footprint: only JIT LIST_APPEND
             * when CPython itself allocates a fresh object (or bool singleton), NOT pass-through
             * elements from a list/tuple/const/unmodified local (e.g. `[x for x in float_list]`). */
            if (v.type != AJ_T_BOOL && !v.is_fresh) return 0;
            jc->has_list_append = 1;
            AJ_RECORD_MEM_MUT(pc);
            AJ_RECORD_FAULT(pc);
            if (a != NULL) {
                if (v.type == AJ_T_FLOAT) {
                    if (vr != 0) a_fmov(a, 0, vr);
                    a_ldr(a, 0, X_CTX, offsetof(AngeloJitCtx, append_list));
                    a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, append_fn_f64));
                }
                else if (v.type == AJ_T_INT) {
                    if (vr != 1) a_mov(a, 1, vr);
                    a_ldr(a, 0, X_CTX, offsetof(AngeloJitCtx, append_list));
                    a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, append_fn_i64));
                }
                else {
                    if (vr != 1) a_mov(a, 1, vr);
                    a_ldr(a, 0, X_CTX, offsetof(AngeloJitCtx, append_list));
                    a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, append_fn_bool));
                }
                a_blr(a, X_TMP0);
                a_cbnz(a, 0, deopt_lbl);
            }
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
            stk[sp].is_fresh = 1;
            sreg[sp] = next_x;
            sp++;
            break;
        }

        case POP_JUMP_IF_FALSE:
        case POP_JUMP_IF_TRUE: {
            seen_branch_or_inner = 1;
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
            seen_branch_or_inner = 1;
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
            seen_branch_or_inner = 1;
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

        /* Compute dynamic written_mask sets for conditionally written locals/slots */
        jc->local_cond_written = 0;
        for (int i = 0; i < jc->nlocals; i++) {
            if (jc->local_written[i] &&
                i != jc->iter_target_local[0] && i != jc->iter_target_local[1] &&
                (jc->local_always_written & (1U << i)) == 0)
            {
                jc->local_cond_written |= (1U << i);
            }
        }
        jc->slot_cond_written = 0;
        for (int i = 0; i < jc->nslots; i++) {
            if (jc->slots[i].written && (jc->slot_always_written & (1U << i)) == 0) {
                jc->slot_cond_written |= (uint8_t)(1U << i);
            }
        }

        aj_detect_outer_unroll(jc, code, start_pc, end_pc);
        if (jc->unroll_kind == 0) {
            aj_detect_vec_kernel(jc, code, start_pc, end_pc, -1, &jc->outer_vec);
        }
        for (int li = 0; li < jc->n_inner_loops; li++) {
            AJInnerLoop *il = &jc->inner_loops[li];
            if (il->is_for_range) {
                aj_detect_vec_kernel(jc, code, il->hdr_pc, il->back_end_pc, li, &il->vec);
            }
        }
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
        if (jc->loop_kind == AJ_LOOP_RANGE ||
            ((jc->loop_kind == AJ_LOOP_ENUMERATE || jc->loop_kind == AJ_LOOP_ZIP2) &&
             jc->iter0_sit_kind == AJ_SIT_RANGE))
        {
            a_sub(a, X_RSTA, X_RSTA, X_RSTP);
            a_add_imm(a, X_RLEN, X_RLEN, 1);
        }
        else if (jc->loop_kind != AJ_LOOP_WHILE) {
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
    uint8_t iter1_elem_type = AJ_T_UNDEF;
    uint8_t iter0_sit_kind = AJ_SIT_NONE;
    uint8_t iter1_sit_kind = AJ_SIT_NONE;
    uint8_t iter0_buf_fmt = AJ_BUF_NONE;
    uint8_t iter1_buf_fmt = AJ_BUF_NONE;
    PyTypeObject *iter_tp[2] = { NULL, NULL };
    uint32_t iter_tp_ver[2] = { 0, 0 };
    PyTypeObject *iter_ao_tp[2] = { NULL, NULL };
    uint32_t iter_ao_tp_ver[2] = { 0, 0 };
    PyObject *live_outer_iter = NULL;

    if (hop == FOR_ITER_RANGE || hop == FOR_ITER) {
        PyObject *it = stack_pointer[-1];
        if (start_pc > 0 && base[start_pc - 1].op.code == EXTENDED_ARG) return NULL;
        if (it == NULL) return NULL;
        int for_end = start_pc + 2 + (int)target_instr->op.arg;
        if (for_end + 2 > code_len ||
            base[for_end].op.code != END_FOR ||
            base[for_end + 1].op.code != POP_TOP)
            return NULL;

        if (hop == FOR_ITER_RANGE || Py_TYPE(it) == &PyRangeIter_Type) {
            if (Py_TYPE(it) != &PyRangeIter_Type) return NULL;
            lkind = AJ_LOOP_RANGE;
            end_pc = for_end;
            exhausted_pc = for_end + 2;
            live_outer_iter = it;
        }
        else if (Py_TYPE(it) == &PyEnum_Type &&
                 PyEnum_Type.tp_basicsize == (Py_ssize_t)sizeof(AJEnumObject))
        {
            int p_unp = start_pc + aj_instr_size(hop);
            if (p_unp >= for_end) return NULL;
            uint8_t uop = base[p_unp].op.code;
            if ((uop != UNPACK_SEQUENCE && uop != UNPACK_SEQUENCE_TWO_TUPLE &&
                 uop != UNPACK_SEQUENCE_TUPLE) || base[p_unp].op.arg != 2)
                return NULL;
            AJEnumObject *en = (AJEnumObject *)it;
            if (en->en_longindex != NULL || en->en_index >= PY_SSIZE_T_MAX) return NULL;
            if (!aj_probe_seq_iter(tstate, en->en_sit, 1,
                                   &iter0_sit_kind, &iter0_buf_fmt, &iter_elem_type,
                                   &iter_tp[0], &iter_tp_ver[0], &iter_ao_tp[0], &iter_ao_tp_ver[0]))
                return NULL;
            lkind = AJ_LOOP_ENUMERATE;
            end_pc = for_end;
            exhausted_pc = for_end + 2;
        }
        else if (Py_TYPE(it) == &PyZip_Type &&
                 PyZip_Type.tp_basicsize == (Py_ssize_t)sizeof(AJZipObject))
        {
            int p_unp = start_pc + aj_instr_size(hop);
            if (p_unp >= for_end) return NULL;
            uint8_t uop = base[p_unp].op.code;
            if ((uop != UNPACK_SEQUENCE && uop != UNPACK_SEQUENCE_TWO_TUPLE &&
                 uop != UNPACK_SEQUENCE_TUPLE) || base[p_unp].op.arg != 2)
                return NULL;
            AJZipObject *zp = (AJZipObject *)it;
            if (zp->strict != 0 || zp->tuplesize != 2 ||
                zp->ittuple == NULL || !PyTuple_CheckExact(zp->ittuple) ||
                PyTuple_GET_SIZE(zp->ittuple) != 2)
                return NULL;
            PyObject *it0 = PyTuple_GET_ITEM(zp->ittuple, 0);
            PyObject *it1 = PyTuple_GET_ITEM(zp->ittuple, 1);
            if (it0 == it1) return NULL;
            if (!aj_probe_seq_iter(tstate, it0, 1,
                                   &iter0_sit_kind, &iter0_buf_fmt, &iter_elem_type,
                                   &iter_tp[0], &iter_tp_ver[0], &iter_ao_tp[0], &iter_ao_tp_ver[0]))
                return NULL;
            if (!aj_probe_seq_iter(tstate, it1, 1,
                                   &iter1_sit_kind, &iter1_buf_fmt, &iter1_elem_type,
                                   &iter_tp[1], &iter_tp_ver[1], &iter_ao_tp[1], &iter_ao_tp_ver[1]))
                return NULL;
            lkind = AJ_LOOP_ZIP2;
            end_pc = for_end;
            exhausted_pc = for_end + 2;
        }
        else if (aj_probe_seq_iter(tstate, it, 0,
                                   &iter0_sit_kind, &iter0_buf_fmt, &iter_elem_type,
                                   &iter_tp[0], &iter_tp_ver[0], &iter_ao_tp[0], &iter_ao_tp_ver[0]) &&
                 (iter0_sit_kind == AJ_SIT_BYTES || iter0_sit_kind == AJ_SIT_BYTEARRAY ||
                  iter0_sit_kind == AJ_SIT_ARRAY))
        {
            lkind = AJ_LOOP_SEQBUF;
            end_pc = for_end;
            exhausted_pc = for_end + 2;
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
        if (sz <= 0 || (size_t)lit->it_index >= (size_t)sz) return NULL;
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
        if (sz <= 0 || (size_t)tit->it_index >= (size_t)sz) return NULL;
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
    jc->iter1_elem_type = iter1_elem_type;
    jc->iter0_sit_kind = iter0_sit_kind;
    jc->iter1_sit_kind = iter1_sit_kind;
    jc->iter0_buf_fmt = iter0_buf_fmt;
    jc->iter1_buf_fmt = iter1_buf_fmt;
    for (int k = 0; k < 2; k++) {
        jc->iter_tp[k] = iter_tp[k];
        jc->iter_tp_ver[k] = iter_tp_ver[k];
        jc->iter_ao_tp[k] = iter_ao_tp[k];
        jc->iter_ao_tp_ver[k] = iter_ao_tp_ver[k];
    }
    jc->nlocals = (uint8_t)code->co_nlocals;
    jc->code = code;
    jc->co_version = code->co_version;
    jc->jump_instr = jump_instr;
    jc->target_instr = target_instr;
    jc->exhausted_pc = exhausted_pc;
    jc->outer_iv_local = 0xFF;
    jc->iter_target_local[0] = 0xFF;
    jc->iter_target_local[1] = 0xFF;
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

    if (jc->unroll_kind == 0 && jc->outer_vec.kind == AJ_VEC_NONE &&
        jc->n_inner_loops == 0 &&
        (jc->loop_kind == AJ_LOOP_RANGE || jc->loop_kind == AJ_LOOP_WHILE))
    {
        aj_detect_pure_alu_unroll(jc, code, start_pc, end_pc,
                                  jc->loop_kind == AJ_LOOP_RANGE, jc->outer_iv_local,
                                  1, 0, 0, &jc->outer_pure_alu);
    }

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
        exec_mem = aj_emit_to_exec(a->insns, (size_t)a->len, &jc->code_bytes,
                                   &jc->slab, &jc->slab_gen);
    }
    PyMem_RawFree(a);
    if (exec_mem == NULL) {
        PyMem_RawFree(jc);
        return NULL;
    }
    jc->entry = (AngeloJitEntryFn)exec_mem;
    jc->compiled = 1;
    aj_stat_inc(&g_stat_loops_compiled);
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
    PyThreadState *tstate,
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
    /* Inner stack frame size (only used when jc->is_recursive) */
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
        if (jc->is_recursive) {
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
            /* Inner returns result in x0/d0, status in x1 (0=OK fresh, 1=DEOPT, >=2=OK origin=x1-2) */
            a_cmp_imm(a, 1, 1);
            int sk_deopt = a_skip_begin(a);
            a_mov_imm64(a, X_TMP0, -1);
            int sk_fresh = a_skip_begin(a);
            a_sub_imm(a, X_TMP0, 1, 2);
            a_skip_end_cbz(a, sk_fresh, 1);
            a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, ret_origin));
            if (jc->ret_type == AJ_T_FLOAT) {
                a_str_d(a, 0, X_CTX, offsetof(AngeloJitCtx, ret_f64));
            }
            else if (jc->ret_type != AJ_T_NONE) {
                a_str(a, 0, X_CTX, offsetof(AngeloJitCtx, ret_i64));
            }
            a_mov_imm64(a, 0, 0); /* return status = 0 (OK) */
            a_emit_loop_epilogue_ret(a);
            a_skip_end_bcond(a, sk_deopt, CC_EQ);
            a_mov_imm64(a, 0, 1); /* return status = 1 (DEOPT) */
            a_emit_loop_epilogue_ret(a);

            /* Inner native recursive function */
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
        else {
            /* Non-recursive direct-body fast path: zero BL, zero inner frame!
             * X_TICK = breaker_tick; X_RSTA/X_RSTP/X_RLEN = depth-1 FOR_ITER_RANGE! */
            a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
            for (int i = 0; i < jc->arg_count; i++) {
                if (jc->local_reg[i] >= 0) {
                    if (jc->local_types[i] == AJ_T_FLOAT) {
                        a_ldr_d(a, jc->local_reg[i], X_CTX, offsetof(AngeloJitCtx, locals_f64) + (size_t)i * 8U);
                    }
                    else {
                        a_ldr(a, jc->local_reg[i], X_CTX, offsetof(AngeloJitCtx, locals_i64) + (size_t)i * 8U);
                    }
                }
            }
        }
    }

    int while_scalar_pos[AJ_MAX_INNER_LOOPS];
    for (int li = 0; li < AJ_MAX_INNER_LOOPS; li++) while_scalar_pos[li] = -1;

    int deopt_lbl = LBL_FUNC_DEOPT;
    int reachable = 1;
    uint8_t is_tgt[AJ_MAX_BC_LEN + 1];
    memset(is_tgt, 0, (size_t)(code_len + 1));
    for (int spc = 0; spc < code_len; ) {
        uint8_t sop = bc[spc].op.code;
        int ssz = aj_instr_size(sop);
        if (sop == EXTENDED_ARG) return 0;
        int t = -1;
        if (sop == POP_JUMP_IF_FALSE || sop == POP_JUMP_IF_TRUE || sop == JUMP_FORWARD)
            t = spc + ssz + (int)bc[spc].op.arg;
        else if (sop == JUMP_BACKWARD || sop == JUMP_BACKWARD_NO_INTERRUPT)
            t = spc + ssz - (int)bc[spc].op.arg;
        else if (sop == FOR_ITER || sop == FOR_ITER_RANGE)
            t = spc + 2 + (int)bc[spc].op.arg + 2;
        if (t >= 0 && t <= code_len) is_tgt[t] = 1;
        spc += ssz;
    }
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
            if (!jc->is_recursive) {
                for (int li = 0; li < jc->n_inner_loops; li++) {
                    const AJInnerLoop *il = &jc->inner_loops[li];
                    if (il->hdr_pc == pc && !il->is_for_range && il->pure_alu.valid) {
                        a_emit_pure_alu_unroll4(a, jc, code, &il->pure_alu, -1, LBL_FUNC_DEOPT, 1);
                        while_scalar_pos[li] = a->len;
                        break;
                    }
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
        case COPY_FREE_VARS:
        case RESUME:
        case RESUME_CHECK:
        case PUSH_NULL:
            if (op == PUSH_NULL) {
                if (sp >= AJ_MAX_STACK) return 0;
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = AJ_T_NONE;
                sreg[sp] = -1;
                sp++;
            }
            break;

        case END_FOR:
        case POP_TOP:
            if (sp < 1) return 0;
            sp--;
            break;

        case COPY: {
            if (arg == 0 || (int)arg > sp || sp >= AJ_MAX_STACK) return 0;
            AJStackVal src = stk[sp - (int)arg];
            int sr = sreg[sp - (int)arg];
            stk[sp] = src;
            if (src.type == AJ_T_FLOAT) {
                if (next_d > 7) return 0;
                sreg[sp] = next_d;
                if (a != NULL) a_fmov(a, next_d, sr);
            }
            else if (src.type == AJ_T_INT || src.type == AJ_T_BOOL) {
                if (next_x > 7) return 0;
                sreg[sp] = next_x;
                if (a != NULL) a_mov(a, next_x, sr);
            }
            else {
                sreg[sp] = -1;
            }
            sp++;
            break;
        }

        case SWAP: {
            if (arg < 2 || (int)arg > sp) return 0;
            int idx = sp - (int)arg;
            AJStackVal tmpv = stk[sp - 1];
            int tmpr = sreg[sp - 1];
            stk[sp - 1] = stk[idx];
            sreg[sp - 1] = sreg[idx];
            stk[idx] = tmpv;
            sreg[idx] = tmpr;
            break;
        }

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
            stk[sp].origin = (lt == AJ_T_BOOL) ? -1 : jc->func_local_origin[arg];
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
                stk[sp].origin = (lt == AJ_T_BOOL) ? -1 : jc->func_local_origin[idx];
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
            if (a == NULL) {
                int16_t vo = (v.type == AJ_T_BOOL) ? -1 : v.origin;
                if (jc->func_local_origin[arg] == -3) jc->func_local_origin[arg] = vo;
                else if (jc->func_local_origin[arg] != vo) jc->func_local_origin[arg] = -2;
            }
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
            if (a == NULL) {
                int16_t vo = (v.type == AJ_T_BOOL) ? -1 : v.origin;
                if (jc->func_local_origin[sidx] == -3) jc->func_local_origin[sidx] = vo;
                else if (jc->func_local_origin[sidx] != vo) jc->func_local_origin[sidx] = -2;
            }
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
            stk[sp].origin = (lt == AJ_T_BOOL) ? -1 : jc->func_local_origin[lidx];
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
                if (a == NULL) {
                    int16_t vo = (v.type == AJ_T_BOOL) ? -1 : v.origin;
                    if (jc->func_local_origin[pair[k]] == -3) jc->func_local_origin[pair[k]] = vo;
                    else if (jc->func_local_origin[pair[k]] != vo) jc->func_local_origin[pair[k]] = -2;
                }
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
            v->origin = -1;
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

        case UNARY_INVERT: {
            if (sp < 1) return 0;
            AJStackVal *v = &stk[sp - 1];
            if (v->type != AJ_T_INT) return 0;
            v->is_const_i64 = 0;
            v->origin = -1;
            if (a != NULL) a_mvn(a, sreg[sp - 1], sreg[sp - 1]);
            break;
        }

        case UNARY_NOT: {
            if (sp < 1) return 0;
            AJStackVal v = stk[sp - 1];
            stk[sp - 1].is_const_i64 = 0;
            stk[sp - 1].origin = -1;
            if (v.type == AJ_T_INT || v.type == AJ_T_BOOL) {
                if (a != NULL) {
                    a_cmp_imm(a, sreg[sp - 1], 0);
                    a_cset(a, sreg[sp - 1], CC_EQ);
                }
                stk[sp - 1].type = AJ_T_BOOL;
            }
            else if (v.type == AJ_T_FLOAT) {
                if (next_x > 7) return 0;
                if (a != NULL) {
                    a_fcmp0(a, sreg[sp - 1]);
                    a_cset(a, next_x, CC_EQ);
                }
                sreg[sp - 1] = next_x;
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
            stk[sp - 1].origin = -1;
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
                stk[sp].origin = (int16_t)(1024 + (int)arg);
                sreg[sp] = next_d;
                if (a != NULL) a_mov_f64(a, next_d, dv);
            }
            else if (aj_unbox_i64(c, &iv)) {
                if (next_x > 7) return 0;
                stk[sp].type = AJ_T_INT;
                stk[sp].is_const_i64 = 1;
                stk[sp].const_i64 = iv;
                stk[sp].origin = _PY_IS_SMALL_INT(iv) ? -1 : (int16_t)(1024 + (int)arg);
                sreg[sp] = next_x;
                if (a != NULL) a_mov_imm64(a, next_x, iv);
            }
            else if (PyBool_Check(c)) {
                if (next_x > 7) return 0;
                stk[sp].type = AJ_T_BOOL;
                stk[sp].origin = -1;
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
            int push_null = (arg & 1);
            if (sp + 1 + push_null > AJ_MAX_STACK) return 0;
            PyObject *gname = PyTuple_GET_ITEM(code->co_names, arg >> 1);
            if (gname == NULL || !PyUnicode_CheckExact(gname)) return 0;

            /* 1. Check direct self-recursion first */
            if (push_null) {
                PyDictObject *gdict = (PyDictObject *)frame->f_globals;
                if (gdict != NULL && PyDict_CheckExact(gdict) &&
                    gdict->ma_values == NULL && DK_IS_UNICODE(gdict->ma_keys))
                {
                    Py_ssize_t idx = _PyDictKeys_StringLookup(gdict->ma_keys, gname);
                    if (idx >= 0 && idx <= UINT16_MAX && idx < gdict->ma_keys->dk_nentries) {
                        PyDictUnicodeEntry *ep = &DK_UNICODE_ENTRIES(gdict->ma_keys)[idx];
                        if (ep->me_value == frame->f_funcobj) {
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
                    }
                }
            }

            /* 2. Builtin / module / numeric global (range, abs, min, max, float, int, math, consts) */
            int gi = aj_get_or_add_global(jc, tstate, frame, gname);
            if (gi < 0) return 0;
            const AJGlobalSpec *gs = &jc->globals[gi];
            uint8_t vt = gs->val_type;
            if (vt != AJ_T_INT && vt != AJ_T_FLOAT && vt != AJ_T_BOOL &&
                vt != AJ_T_MODULE && vt != AJ_T_INTRINSIC)
                return 0;
            if (vt == AJ_T_INTRINSIC && gs->intrinsic_id == AJ_INT_LEN) return 0;

            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = vt;
            stk[sp].src_kind = AJ_SRC_GLOBAL;
            stk[sp].src_idx = (uint8_t)gi;
            stk[sp].intrinsic_id = gs->intrinsic_id;
            stk[sp].origin = (vt == AJ_T_BOOL) ? -1 : -2;
            if (vt == AJ_T_FLOAT) {
                if (next_d > 7) return 0;
                sreg[sp] = next_d;
                if (a != NULL) a_ldr_d(a, next_d, X_CTX, offsetof(AngeloJitCtx, globals_f64) + (size_t)gi * 8U);
            }
            else if (vt == AJ_T_INT || vt == AJ_T_BOOL) {
                if (next_x > 7) return 0;
                sreg[sp] = next_x;
                if (a != NULL) a_ldr(a, next_x, X_CTX, offsetof(AngeloJitCtx, globals_i64) + (size_t)gi * 8U);
            }
            else {
                sreg[sp] = -1;
            }
            sp++;
            if (push_null) {
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = AJ_T_NONE;
                sreg[sp] = -1;
                sp++;
            }
            break;
        }

        case LOAD_ATTR:
        case LOAD_ATTR_MODULE: {
            int push_self = (arg & 1);
            if (sp < 1 || sp + push_self > AJ_MAX_STACK) return 0;
            if (stk[sp - 1].type != AJ_T_MODULE) return 0;
            PyObject *aname = PyTuple_GET_ITEM(code->co_names, arg >> 1);
            if (aname == NULL || !PyUnicode_CheckExact(aname)) return 0;
            int gi = aj_get_or_add_mod_attr(jc, tstate, frame,
                                            stk[sp - 1].src_kind, stk[sp - 1].src_idx, aname);
            if (gi < 0) return 0;
            const AJGlobalSpec *gs = &jc->globals[gi];
            uint8_t vt = gs->val_type;
            if (vt != AJ_T_INT && vt != AJ_T_FLOAT && vt != AJ_T_BOOL && vt != AJ_T_INTRINSIC)
                return 0;
            if (vt == AJ_T_INTRINSIC && gs->intrinsic_id == AJ_INT_LEN) return 0;
            sp--;
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = vt;
            stk[sp].src_kind = AJ_SRC_GLOBAL;
            stk[sp].src_idx = (uint8_t)gi;
            stk[sp].intrinsic_id = gs->intrinsic_id;
            stk[sp].origin = (vt == AJ_T_BOOL) ? -1 : -2;
            if (vt == AJ_T_FLOAT) {
                if (next_d > 7) return 0;
                sreg[sp] = next_d;
                if (a != NULL) a_ldr_d(a, next_d, X_CTX, offsetof(AngeloJitCtx, globals_f64) + (size_t)gi * 8U);
            }
            else if (vt == AJ_T_INT || vt == AJ_T_BOOL) {
                if (next_x > 7) return 0;
                sreg[sp] = next_x;
                if (a != NULL) a_ldr(a, next_x, X_CTX, offsetof(AngeloJitCtx, globals_i64) + (size_t)gi * 8U);
            }
            else {
                sreg[sp] = -1;
            }
            sp++;
            if (push_self) {
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = AJ_T_NONE;
                sreg[sp] = -1;
                sp++;
            }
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
        case CALL_BUILTIN_O:
        case CALL_BUILTIN_FAST:
        case CALL_BUILTIN_FAST_WITH_KEYWORDS:
        case CALL_BUILTIN_CLASS:
        case CALL: {
            int nargs = (int)arg;
            if (sp < nargs + 2) return 0;
            int fpos = sp - nargs - 2;

            if (stk[fpos].type == AJ_T_INTRINSIC) {
                if (stk[fpos + 1].type != AJ_T_NONE) return 0;
                uint8_t iid = stk[fpos].intrinsic_id;
                if (iid == AJ_INT_RANGE) {
                    if (jc->is_recursive || nargs < 1 || nargs > 3) return 0;
                    for (int i = 0; i < nargs; i++) {
                        uint8_t at = stk[fpos + 2 + i].type;
                        if (at != AJ_T_INT && at != AJ_T_BOOL) return 0;
                    }
                    int pc1 = pc + sz;
                    if (pc1 >= code_len || bc[pc1].op.code != GET_ITER) return 0;
                    int pc2 = pc1 + aj_instr_size(GET_ITER);
                    while (pc2 < code_len && bc[pc2].op.code == GET_ITER) {
                        pc2 += aj_instr_size(GET_ITER);
                    }
                    if (pc2 >= code_len || (bc[pc2].op.code != FOR_ITER && bc[pc2].op.code != FOR_ITER_RANGE))
                        return 0;
                    int tgt_lid = -1;
                    for (int li = 0; li < jc->n_inner_loops; li++) {
                        if (jc->inner_loops[li].hdr_pc == pc2 && jc->inner_loops[li].is_for_range) {
                            tgt_lid = li;
                            break;
                        }
                    }
                    if (tgt_lid < 0) return 0;
                    if (fpos + 1 != (int)jc->inner_loops[tgt_lid].n_enclosing_fors) return 0;
                    for (int k = 0; k < fpos; k++) {
                        if (stk[k].type != AJ_T_VRANGE_IT ||
                            stk[k].inner_lid >= jc->n_inner_loops ||
                            jc->inner_loops[stk[k].inner_lid].depth != jc->inner_loops[tgt_lid].enclosing_for_depths[k])
                            return 0;
                    }
                    if (a == NULL && nargs <= 2) {
                        jc->inner_loops[tgt_lid].is_unit_step = 1;
                    }
                    if (a != NULL) {
                        int d = jc->inner_loops[tgt_lid].depth;
                        a_emit_vrange_setup(a, d, (d == 1) ? 1 : 0, nargs,
                                            &sreg[fpos + 2], deopt_lbl);
                    }
                    sp = fpos;
                    memset(&stk[sp], 0, sizeof(AJStackVal));
                    stk[sp].type = AJ_T_VRANGE;
                    stk[sp].inner_lid = (uint8_t)tgt_lid;
                    sreg[sp] = -1;
                    sp++;
                    break;
                }

                int rx = 0, rd = 0;
                for (int k = 0; k < fpos; k++) {
                    if (stk[k].type == AJ_T_FLOAT && sreg[k] >= rd) rd = sreg[k] + 1;
                    else if ((stk[k].type == AJ_T_INT || stk[k].type == AJ_T_BOOL) && sreg[k] >= rx) rx = sreg[k] + 1;
                }
                AJStackVal retv;
                int rreg = -1, intr_faulted = 0;
                if (!aj_handle_intrinsic_call(a, iid, nargs, &stk[fpos + 2], &sreg[fpos + 2],
                                              rx, rd, deopt_lbl, &retv, &rreg, &intr_faulted))
                {
                    return 0;
                }
                int intr_fresh = (retv.type == AJ_T_BOOL ||
                                  iid == AJ_INT_LEN || iid == AJ_INT_MATH_SQRT ||
                                  iid == AJ_INT_MATH_FABS || iid == AJ_INT_MATH_FMA ||
                                  ((iid == AJ_INT_MATH_FLOOR || iid == AJ_INT_MATH_CEIL ||
                                    iid == AJ_INT_MATH_TRUNC || iid == AJ_INT_INT) &&
                                   nargs == 1 && stk[fpos + 2].type != AJ_T_INT) ||
                                  (iid == AJ_INT_FLOAT && nargs == 1 && stk[fpos + 2].type != AJ_T_FLOAT));
                retv.origin = intr_fresh ? -1 : -2;
                sp = fpos;
                stk[sp] = retv;
                sreg[sp] = rreg;
                sp++;
                break;
            }

            if (nargs != jc->arg_count) return 0;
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
                /* Check deopt sentinel (x1 == 1) BEFORE restoring stack (if deopt, fix SP!) */
                if (spill_bytes > 0) {
                    a_cmp_imm(a, 1, 1);
                    int sk_ok = a_skip_begin(a);
                    a_add_imm(a, X_SP, X_SP, (uint32_t)spill_bytes);
                    a_b(a, LBL_FUNC_DEOPT);
                    a_skip_end_bcond(a, sk_ok, CC_NE);
                }
                else {
                    a_cmp_imm(a, 1, 1);
                    a_bcond(a, CC_EQ, LBL_FUNC_DEOPT);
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
                stk[sp].origin = (jc->ret_type == AJ_T_BOOL) ? -1 : -2;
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
                stk[sp].origin = (jc->ret_type == AJ_T_BOOL) ? -1 : -2;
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
                stk[sp].origin = -1;
                sreg[sp] = dst_d;
                sp++;
            }
            else if ((lhs.type == AJ_T_INT || lhs.type == AJ_T_BOOL) &&
                     (rhs.type == AJ_T_INT || rhs.type == AJ_T_BOOL))
            {
                if (base_op == NB_POWER || base_op == NB_MATRIX_MULTIPLY) return 0;
                if (a != NULL) {
                    if (!a_emit_int_binop_ex(a, base_op, lr, lr, rr,
                                             rhs.is_const_i64, rhs.const_i64, deopt_lbl))
                        return 0;
                }
                memset(&stk[sp], 0, sizeof(AJStackVal));
                stk[sp].type = (lhs.type == AJ_T_BOOL && rhs.type == AJ_T_BOOL &&
                                (base_op == NB_AND || base_op == NB_OR || base_op == NB_XOR))
                               ? AJ_T_BOOL : AJ_T_INT;
                /* CPython long_rem / long_rshift(x, 0) may return lhs itself (preserving `is`
                 * identity); mark non-fresh so callers cannot observe wrong object identity. */
                stk[sp].origin = (base_op != NB_REMAINDER && base_op != NB_RSHIFT) ? -1 : -2;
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

            int next_pc = pc + sz;
            int fused_j = (next_pc < code_len && !is_tgt[next_pc] &&
                           (bc[next_pc].op.code == POP_JUMP_IF_FALSE ||
                            bc[next_pc].op.code == POP_JUMP_IF_TRUE));
            if (fused_j) {
                uint8_t jop = bc[next_pc].op.code;
                int jsz = aj_instr_size(jop);
                int target_pc = next_pc + jsz + (int)bc[next_pc].op.arg;
                if (target_pc < 0 || target_pc >= code_len) return 0;
                if (!aj_merge_edge(seen_sp, merge_stk, merge_sreg, merge_def,
                                   target_pc, sp, stk, sreg, def_locals))
                {
                    return 0;
                }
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
                    else if (rhs.is_const_i64 && rhs.const_i64 >= 0 && rhs.const_i64 < 4096) {
                        a_cmp_imm(a, lr, (uint32_t)rhs.const_i64);
                    }
                    else {
                        a_cmp(a, lr, rr);
                    }
                    int bcc = (jop == POP_JUMP_IF_TRUE) ? cc : (cc ^ 1);
                    a_bcond(a, bcc, target_pc);
                }
                sz += jsz;
                break;
            }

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
                else if (rhs.is_const_i64 && rhs.const_i64 >= 0 && rhs.const_i64 < 4096) {
                    a_cmp_imm(a, lr, (uint32_t)rhs.const_i64);
                }
                else {
                    a_cmp(a, lr, rr);
                }
                a_cset(a, dst_x, cc);
            }
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = AJ_T_BOOL;
            stk[sp].origin = -1;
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

        case GET_ITER: {
            if (sp < 1) return 0;
            if (stk[sp - 1].type == AJ_T_VRANGE_IT) break;
            if (stk[sp - 1].type != AJ_T_VRANGE) return 0;
            uint8_t lid = stk[sp - 1].inner_lid;
            if (a != NULL && !jc->is_recursive && jc->inner_loops[lid].pure_alu.valid) {
                a_emit_pure_alu_unroll4(a, jc, code, &jc->inner_loops[lid].pure_alu,
                                        jc->inner_loops[lid].hdr_pc, LBL_FUNC_DEOPT, 1);
            }
            stk[sp - 1].type = AJ_T_VRANGE_IT;
            stk[sp - 1].inner_lid = lid;
            break;
        }

        case FOR_ITER:
        case FOR_ITER_RANGE: {
            if (jc->is_recursive || sp < 1 || stk[sp - 1].type != AJ_T_VRANGE_IT || sp >= AJ_MAX_STACK)
                return 0;
            uint8_t lid = stk[sp - 1].inner_lid;
            const AJInnerLoop *il = &jc->inner_loops[lid];
            if (il->hdr_pc != pc || !il->is_for_range) return 0;
            if (sp != (int)il->n_enclosing_fors) return 0;
            for (int k = 0; k < sp; k++) {
                if (stk[k].type != AJ_T_VRANGE_IT ||
                    stk[k].inner_lid >= jc->n_inner_loops ||
                    jc->inner_loops[stk[k].inner_lid].depth != il->enclosing_for_depths[k])
                    return 0;
            }
            int ex_pc = il->exhausted_pc;
            if (ex_pc < 0 || ex_pc >= code_len) return 0;
            if (!aj_merge_edge(seen_sp, merge_stk, merge_sreg, merge_def,
                               ex_pc, sp - 1, stk, sreg, def_locals))
                return 0;
            if (next_x > 7) return 0;
            if (a != NULL) {
                /* Periodic eval_breaker on X_TICK */
                a_subs_imm(a, X_TICK, X_TICK, 1);
                int sk_fbrk = a_skip_begin(a);
                a_mov_imm64(a, X_TICK, AJ_BREAKER_PERIOD);
                a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
                a_ldr(a, X_TMP0, X_TMP0, 0);
                a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
                a_cmp(a, X_TMP0, X_TMP1);
                a_bcond(a, CC_NE, LBL_FUNC_DEOPT);
                a_skip_end_bcond(a, sk_fbrk, CC_GT);

                if (il->depth == 1) {
                    a_cmp_imm(a, X_RLEN, 0);
                    a_bcond(a, CC_LE, ex_pc);
                    a_mov(a, next_x, X_RSTA);
                    if (il->is_unit_step) a_add_imm(a, X_RSTA, X_RSTA, 1);
                    else a_add(a, X_RSTA, X_RSTA, X_RSTP);
                    a_sub_imm(a, X_RLEN, X_RLEN, 1);
                }
                else {
                    int d = il->depth;
                    a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, inner_len) + (size_t)d * 8U);
                    a_cmp_imm(a, X_TMP0, 0);
                    a_bcond(a, CC_LE, ex_pc);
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
            }
            memset(&stk[sp], 0, sizeof(AJStackVal));
            stk[sp].type = AJ_T_INT;
            stk[sp].iv_loop_id = -1;
            stk[sp].origin = -1;
            sreg[sp] = next_x;
            sp++;
            break;
        }

        case JUMP_BACKWARD:
        case JUMP_BACKWARD_NO_INTERRUPT: {
            int target_pc = pc + sz - (int)arg;
            if (target_pc < 0 || target_pc >= pc) return 0;
            int tgt_lid = -1;
            for (int li = 0; li < jc->n_inner_loops; li++) {
                if (jc->inner_loops[li].hdr_pc == target_pc) {
                    tgt_lid = li;
                    break;
                }
            }
            int expected_sp = (tgt_lid >= 0) ? (int)jc->inner_loops[tgt_lid].n_enclosing_fors : 0;
            if (sp != expected_sp) return 0;
            for (int k = 0; k < sp; k++) {
                if (stk[k].type != AJ_T_VRANGE_IT ||
                    stk[k].inner_lid >= jc->n_inner_loops ||
                    jc->inner_loops[stk[k].inner_lid].depth != jc->inner_loops[tgt_lid].enclosing_for_depths[k])
                    return 0;
            }
            if (pc_sp[target_pc] != sp || (pc_def[target_pc] & ~def_locals) != 0) return 0;
            if (seen_sp[target_pc] >= 0 && seen_sp[target_pc] != sp) return 0;
            if (a != NULL) {
                if (tgt_lid >= 0 && jc->inner_loops[tgt_lid].is_for_range) {
                    /* FOR_ITER header already performs periodic eval_breaker check */
                    a_b(a, target_pc);
                }
                else {
                    int tick_reg = jc->is_recursive ? X_RSTA : X_TICK;
                    a_subs_imm(a, tick_reg, tick_reg, 1);
                    int sk_lbrk = a_skip_begin(a);
                    a_mov_imm64(a, tick_reg, AJ_BREAKER_PERIOD);
                    a_ldr(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, eval_breaker_ptr));
                    a_ldr(a, X_TMP0, X_TMP0, 0);
                    a_ldr(a, X_TMP1, X_CTX, offsetof(AngeloJitCtx, expected_instr_ver));
                    a_cmp(a, X_TMP0, X_TMP1);
                    a_bcond(a, CC_NE, LBL_FUNC_DEOPT);
                    a_skip_end_bcond(a, sk_lbrk, CC_GT);
                    if (tgt_lid >= 0 && while_scalar_pos[tgt_lid] >= 0) {
                        int rel = while_scalar_pos[tgt_lid] - a->len;
                        a_emit(a, 0x14000000U | ((uint32_t)rel & 0x03FFFFFFU));
                    }
                    else {
                        a_b(a, target_pc);
                    }
                }
            }
            reachable = 0;
            break;
        }

        case RETURN_VALUE: {
            if (sp != 1) return 0;
            AJStackVal rv = stk[--sp];
            if (rv.type != AJ_T_INT && rv.type != AJ_T_FLOAT && rv.type != AJ_T_BOOL) return 0;
            int16_t ro = (rv.type == AJ_T_BOOL) ? -1 : rv.origin;
            if (ro == -2 || ro == -3) return 0; /* cannot prove exact `is` identity */
            if (jc->ret_type == AJ_T_UNDEF) jc->ret_type = rv.type;
            else if (jc->ret_type != rv.type) return 0;
            if (a != NULL) {
                if (jc->is_recursive) {
                    if (rv.type == AJ_T_FLOAT) a_fmov(a, 0, sreg[0]);
                    else a_mov(a, 0, sreg[0]);
                    a_mov_imm64(a, 1, (ro < 0) ? 0 : (int64_t)(2 + ro));
                }
                else {
                    a_mov_imm64(a, X_TMP0, (int64_t)ro);
                    a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, ret_origin));
                    if (rv.type == AJ_T_FLOAT) a_str_d(a, sreg[0], X_CTX, offsetof(AngeloJitCtx, ret_f64));
                    else a_str(a, sreg[0], X_CTX, offsetof(AngeloJitCtx, ret_i64));
                    a_mov_imm64(a, 0, 0);
                }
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
                int16_t ro = (int16_t)(1024 + (int)arg);
                if (jc->ret_type == AJ_T_UNDEF) jc->ret_type = AJ_T_FLOAT;
                else if (jc->ret_type != AJ_T_FLOAT) return 0;
                if (a != NULL) {
                    if (jc->is_recursive) { a_mov_f64(a, 0, dv); a_mov_imm64(a, 1, (int64_t)(2 + ro)); }
                    else { a_mov_imm64(a, X_TMP0, (int64_t)ro); a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, ret_origin)); a_mov_f64(a, D_TMP0, dv); a_str_d(a, D_TMP0, X_CTX, offsetof(AngeloJitCtx, ret_f64)); a_mov_imm64(a, 0, 0); }
                    a_b(a, LBL_FUNC_RET);
                }
            }
            else if (aj_unbox_i64(c, &iv)) {
                int16_t ro = _PY_IS_SMALL_INT(iv) ? -1 : (int16_t)(1024 + (int)arg);
                if (jc->ret_type == AJ_T_UNDEF) jc->ret_type = AJ_T_INT;
                else if (jc->ret_type != AJ_T_INT) return 0;
                if (a != NULL) {
                    if (jc->is_recursive) { a_mov_imm64(a, 0, iv); a_mov_imm64(a, 1, (ro < 0) ? 0 : (int64_t)(2 + ro)); }
                    else { a_mov_imm64(a, X_TMP0, (int64_t)ro); a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, ret_origin)); a_mov_imm64(a, X_TMP0, iv); a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, ret_i64)); a_mov_imm64(a, 0, 0); }
                    a_b(a, LBL_FUNC_RET);
                }
            }
            else if (PyBool_Check(c)) {
                if (jc->ret_type == AJ_T_UNDEF) jc->ret_type = AJ_T_BOOL;
                else if (jc->ret_type != AJ_T_BOOL) return 0;
                if (a != NULL) {
                    int64_t bv = (c == Py_True) ? 1 : 0;
                    if (jc->is_recursive) { a_mov_imm64(a, 0, bv); a_mov_imm64(a, 1, 0); }
                    else { a_mov_imm64(a, X_TMP0, -1); a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, ret_origin)); a_mov_imm64(a, X_TMP0, bv); a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, ret_i64)); a_mov_imm64(a, 0, 0); }
                    a_b(a, LBL_FUNC_RET);
                }
            }
            else if (c == Py_None) {
                if (jc->ret_type == AJ_T_UNDEF) jc->ret_type = AJ_T_NONE;
                else if (jc->ret_type != AJ_T_NONE) return 0;
                if (a != NULL) {
                    if (jc->is_recursive) { a_mov_imm64(a, 1, 0); }
                    else { a_mov_imm64(a, X_TMP0, -1); a_str(a, X_TMP0, X_CTX, offsetof(AngeloJitCtx, ret_origin)); a_mov_imm64(a, 0, 0); }
                    a_b(a, LBL_FUNC_RET);
                }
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
        if (jc->is_recursive) {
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
        else {
            jc->native_frame_bytes = 160;
            a_bind_special(a, LBL_FUNC_DEOPT);
            a_mov_imm64(a, 0, 1); /* status = DEOPT */
            a_bind_special(a, LBL_FUNC_RET);
            a_emit_loop_epilogue_ret(a);
        }
    }

    return 1;
}

static AngeloJitCode *
aj_compile_func(PyThreadState *tstate, PyCodeObject *code, _PyInterpreterFrame *frame)
{
    if (code->co_argcount > 6 || code->co_kwonlyargcount != 0 ||
        code->co_nlocals > AJ_MAX_LOCALS || code->_co_monitoring != NULL)
        return NULL;
    if ((code->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) != 0)
        return NULL;
    if (frame->f_funcobj == NULL || !PyFunction_Check(frame->f_funcobj))
        return NULL;

    int code_len = (int)Py_SIZE(code);
    if (code_len <= 0 || code_len >= AJ_MAX_BC_LEN) return NULL;

    AngeloJitCode *jc = (AngeloJitCode *)PyMem_RawCalloc(1, sizeof(AngeloJitCode));
    if (jc == NULL) return NULL;
    jc->is_loop = 0;
    jc->arg_count = (uint8_t)code->co_argcount;
    jc->nlocals = (uint8_t)code->co_nlocals;
    jc->code = code;
    jc->co_version = code->co_version;
    jc->outer_iv_local = 0xFF;
    jc->hoist_pyfloat_reg = -1;
    jc->hoist_pylong_reg = -1;
    for (int i = 0; i < AJ_MAX_LOCALS; i++) jc->local_reg[i] = -1;

    if (!aj_prescan_inner_loops(jc, code, 0, code_len)) {
        PyMem_RawFree(jc);
        return NULL;
    }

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

    /* Pre-scan which locals are ever assigned in the function for exact `is` provenance */
    uint32_t func_written_mask = 0;
    _Py_CODEUNIT *fbc = _PyCode_CODE(code);
    for (int spc = 0; spc < code_len; ) {
        uint8_t sop = fbc[spc].op.code;
        uint8_t sarg = fbc[spc].op.arg;
        if (sop == EXTENDED_ARG) { PyMem_RawFree(jc); return NULL; }
        if (sop == STORE_FAST && sarg < AJ_MAX_LOCALS) {
            func_written_mask |= (1U << sarg);
        }
        else if (sop == STORE_FAST_LOAD_FAST && (sarg >> 4) < AJ_MAX_LOCALS) {
            func_written_mask |= (1U << (sarg >> 4));
        }
        else if (sop == STORE_FAST_STORE_FAST) {
            if ((sarg >> 4) < AJ_MAX_LOCALS) func_written_mask |= (1U << (sarg >> 4));
            if ((sarg & 15) < AJ_MAX_LOCALS) func_written_mask |= (1U << (sarg & 15));
        }
        spc += aj_instr_size(sop);
    }
    for (int i = 0; i < AJ_MAX_LOCALS; i++) jc->func_local_origin[i] = -3;
    for (int i = 0; i < jc->arg_count; i++) {
        if (jc->local_types[i] == AJ_T_BOOL) {
            jc->func_local_origin[i] = -1;
        }
        else if ((func_written_mask & (1U << i)) == 0) {
            jc->func_local_origin[i] = (int16_t)i;
        }
        else {
            jc->func_local_origin[i] = -2;
        }
    }

    AJFuncMergeScratch *ms = (AJFuncMergeScratch *)PyMem_RawMalloc(sizeof(AJFuncMergeScratch));
    if (ms == NULL) {
        PyMem_RawFree(jc);
        return NULL;
    }

    /* Run pass 0 until func_local_origin reaches fixed point (handles loop back-edges). */
    for (int iter = 0; iter < 4; iter++) {
        int16_t prev_origin[AJ_MAX_LOCALS];
        memcpy(prev_origin, jc->func_local_origin, sizeof(prev_origin));
        if (!aj_compile_func_pass(jc, tstate, code, frame, NULL, ms)) {
            PyMem_RawFree(ms);
            PyMem_RawFree(jc);
            return NULL;
        }
        if (memcmp(prev_origin, jc->func_local_origin, sizeof(prev_origin)) == 0) {
            break;
        }
        if (iter == 3) {
            PyMem_RawFree(ms);
            PyMem_RawFree(jc);
            return NULL;
        }
    }
    /* Disallow FOR_ITER_RANGE inside recursive functions (ctx.inner_* is shared) */
    if (jc->is_recursive) {
        for (int li = 0; li < jc->n_inner_loops; li++) {
            if (jc->inner_loops[li].is_for_range) {
                PyMem_RawFree(ms);
                PyMem_RawFree(jc);
                return NULL;
            }
        }
    }
    /* Only JIT functions that actually contain loops or recursion (avoid compiling trivial 2-op functions) */
    if (!jc->is_recursive && jc->n_inner_loops == 0) {
        PyMem_RawFree(ms);
        PyMem_RawFree(jc);
        return NULL;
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
    else {
        /* Detect 4x pure-int64 ALU loops inside non-recursive whole functions */
        for (int li = 0; li < jc->n_inner_loops; li++) {
            AJInnerLoop *il = &jc->inner_loops[li];
            int has_child = 0;
            for (int lj = 0; lj < jc->n_inner_loops; lj++) {
                if (lj != li && jc->inner_loops[lj].hdr_pc > il->hdr_pc &&
                    jc->inner_loops[lj].hdr_pc < il->back_end_pc)
                {
                    has_child = 1;
                    break;
                }
            }
            if (!has_child) {
                aj_detect_pure_alu_unroll(jc, code, il->hdr_pc, il->back_end_pc,
                                          il->is_for_range, il->iv_local,
                                          (il->depth == 1) ? 1 : 0, il->depth,
                                          il->is_unit_step, &il->pure_alu);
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
    int ok = aj_compile_func_pass(jc, tstate, code, frame, a, ms);
    PyMem_RawFree(ms);
    if (ok) {
        ok = (a_finalize_patches(a) == 0);
    }
    void *exec_mem = NULL;
    if (ok) {
        exec_mem = aj_emit_to_exec(a->insns, (size_t)a->len, &jc->code_bytes,
                                   &jc->slab, &jc->slab_gen);
    }
    PyMem_RawFree(a);
    if (exec_mem == NULL) {
        PyMem_RawFree(jc);
        return NULL;
    }
    jc->entry = (AngeloJitEntryFn)exec_mem;
    jc->compiled = 1;
    aj_stat_inc(&g_stat_funcs_compiled);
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
        if (jump_instr[1].cache == AJ_LOOP_WARMUP_DONE) {
            jump_instr[1].cache = AJ_LOOP_WARMUP_INIT;
        }
        return 0;
    }

    PyCodeObject *code = _PyFrame_GetCode(frame);
    if ((code->co_flags & CO_NO_MONITORING_EVENTS) != 0 ||
        code->_co_monitoring != NULL ||
        _Py_atomic_load_uintptr_relaxed(&tstate->eval_breaker) != code->_co_instrumentation_version)
    {
        if (jump_instr[1].cache == AJ_LOOP_WARMUP_DONE) {
            jump_instr[1].cache = AJ_LOOP_WARMUP_INIT;
        }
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
            aj_free_code_now(jc);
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
            /* Slot was recycled for another loop: allow clean re-warmup into a fresh slot */
            jump_instr[1].cache = AJ_LOOP_WARMUP_INIT;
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

    /* Track acquired PEP 3118 buffer views (containers + sequence iterators) so EVERY exit path releases all! */
    Py_buffer views[AJ_MAX_CONTAINERS];
    int view_acquired[AJ_MAX_CONTAINERS];
    Py_buffer iter_views[2];
    int iter_view_acquired[2] = { 0, 0 };
    memset(view_acquired, 0, sizeof(view_acquired));
    #define AJ_RELEASE_ALL_VIEWS() do { \
        for (int _vi = 0; _vi < jc->nconts; _vi++) { \
            if (view_acquired[_vi]) { \
                PyBuffer_Release(&views[_vi]); \
                view_acquired[_vi] = 0; \
            } \
        } \
        for (int _ii = 0; _ii < 2; _ii++) { \
            if (iter_view_acquired[_ii]) { \
                PyBuffer_Release(&iter_views[_ii]); \
                iter_view_acquired[_ii] = 0; \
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
    ctx.written_mask = 0;
    for (int d = 0; d < AJ_MAX_NEST_DEPTH; d++) ctx.snap_written_mask[d] = 0;

    PyObject **sp = *stack_pointer_ptr;
    _PyRangeIterObject *rit = NULL;
    _PyListIterObject *lit = NULL;
    _PyTupleIterObject *tit = NULL;
    PyObject *outer_iter_obj = NULL;
    AJEnumObject *enum_obj = NULL;
    AJZipObject *zip_obj = NULL;
    PyObject *zip_its[2] = { NULL, NULL };
    PyObject *iter_seq_objs[2] = { NULL, NULL };
    int64_t orig_iter_len = 0;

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
        orig_iter_len = ctx.range_len;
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
        iter_seq_objs[0] = (PyObject *)lit->it_seq;
        orig_iter_len = ctx.range_len;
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
        iter_seq_objs[0] = (PyObject *)tit->it_seq;
        orig_iter_len = ctx.range_len;
    }
    else if (jc->loop_kind == AJ_LOOP_SEQBUF) {
        PyObject *it = sp[-1];
        AJSeqIterInfo si0;
        int rc0 = aj_acquire_seq_iter(tstate, it, jc->iter0_sit_kind, jc->iter0_buf_fmt,
                                      jc->iter_tp[0], jc->iter_tp_ver[0],
                                      jc->iter_ao_tp[0], jc->iter_ao_tp_ver[0],
                                      &iter_views[0], &iter_view_acquired[0], &si0);
        if (rc0 < 0) goto guard_miss;
        if (rc0 == 0) goto bail_no_miss;
        outer_iter_obj = it;
        iter_seq_objs[0] = si0.seq;
        ctx.range_start = si0.start;
        ctx.range_step  = (int64_t)(uintptr_t)si0.ptr;
        ctx.range_len   = si0.rem;
        ctx.snap_range_start = ctx.range_start;
        ctx.snap_range_len   = ctx.range_len;
        orig_iter_len = si0.rem;
    }
    else if (jc->loop_kind == AJ_LOOP_ENUMERATE) {
        PyObject *it = sp[-1];
        if (it == NULL || Py_TYPE(it) != &PyEnum_Type ||
            PyEnum_Type.tp_basicsize != (Py_ssize_t)sizeof(AJEnumObject))
            goto guard_miss;
        enum_obj = (AJEnumObject *)it;
        if (enum_obj->en_longindex != NULL || enum_obj->en_index >= PY_SSIZE_T_MAX)
            goto guard_miss;
        AJSeqIterInfo si0;
        int rc0 = aj_acquire_seq_iter(tstate, enum_obj->en_sit, jc->iter0_sit_kind, jc->iter0_buf_fmt,
                                      jc->iter_tp[0], jc->iter_tp_ver[0],
                                      jc->iter_ao_tp[0], jc->iter_ao_tp_ver[0],
                                      &iter_views[0], &iter_view_acquired[0], &si0);
        if (rc0 < 0) goto guard_miss;
        if (rc0 == 0) goto bail_no_miss;
        if ((__int128)enum_obj->en_index + (__int128)si0.rem > (__int128)PY_SSIZE_T_MAX)
            goto guard_miss;
        if (jc->iter0_sit_kind == AJ_SIT_RANGE) {
            __int128 end_v = (__int128)si0.start + (__int128)si0.rem * (__int128)si0.step;
            if (end_v < (__int128)INT64_MIN || end_v > (__int128)INT64_MAX) goto guard_miss;
        }
        outer_iter_obj = it;
        iter_seq_objs[0] = si0.seq;
        ctx.range_start = si0.start;
        ctx.range_step  = (jc->iter0_sit_kind == AJ_SIT_RANGE)
                          ? si0.step : (int64_t)(uintptr_t)si0.ptr;
        ctx.range_len   = si0.rem;
        ctx.snap_range_start = ctx.range_start;
        ctx.snap_range_len   = ctx.range_len;
        ctx.iter1_idx_end = (int64_t)enum_obj->en_index + si0.rem;
        orig_iter_len = si0.rem;
    }
    else if (jc->loop_kind == AJ_LOOP_ZIP2) {
        PyObject *it = sp[-1];
        if (it == NULL || Py_TYPE(it) != &PyZip_Type ||
            PyZip_Type.tp_basicsize != (Py_ssize_t)sizeof(AJZipObject))
            goto guard_miss;
        zip_obj = (AJZipObject *)it;
        if (zip_obj->strict != 0 || zip_obj->tuplesize != 2 ||
            zip_obj->ittuple == NULL || !PyTuple_CheckExact(zip_obj->ittuple) ||
            PyTuple_GET_SIZE(zip_obj->ittuple) != 2)
            goto guard_miss;
        zip_its[0] = PyTuple_GET_ITEM(zip_obj->ittuple, 0);
        zip_its[1] = PyTuple_GET_ITEM(zip_obj->ittuple, 1);
        if (zip_its[0] == zip_its[1]) goto guard_miss;
        AJSeqIterInfo si0, si1;
        int rc0 = aj_acquire_seq_iter(tstate, zip_its[0], jc->iter0_sit_kind, jc->iter0_buf_fmt,
                                      jc->iter_tp[0], jc->iter_tp_ver[0],
                                      jc->iter_ao_tp[0], jc->iter_ao_tp_ver[0],
                                      &iter_views[0], &iter_view_acquired[0], &si0);
        if (rc0 < 0) goto guard_miss;
        if (rc0 == 0) goto bail_no_miss;
        int rc1 = aj_acquire_seq_iter(tstate, zip_its[1], jc->iter1_sit_kind, jc->iter1_buf_fmt,
                                      jc->iter_tp[1], jc->iter_tp_ver[1],
                                      jc->iter_ao_tp[1], jc->iter_ao_tp_ver[1],
                                      &iter_views[1], &iter_view_acquired[1], &si1);
        if (rc1 < 0) goto guard_miss;
        if (rc1 == 0) goto bail_no_miss;
        int64_t min_rem = (si0.rem < si1.rem) ? si0.rem : si1.rem;
        if (jc->iter0_sit_kind == AJ_SIT_RANGE) {
            __int128 end0 = (__int128)si0.start + (__int128)min_rem * (__int128)si0.step;
            if (end0 < (__int128)INT64_MIN || end0 > (__int128)INT64_MAX) goto guard_miss;
        }
        if (jc->iter1_sit_kind == AJ_SIT_RANGE) {
            __int128 span1 = (__int128)min_rem * (__int128)si1.step;
            __int128 end1  = (__int128)si1.start + span1;
            if (span1 < (__int128)INT64_MIN || span1 > (__int128)INT64_MAX ||
                end1  < (__int128)INT64_MIN || end1  > (__int128)INT64_MAX)
                goto guard_miss;
        }
        outer_iter_obj = it;
        iter_seq_objs[0] = si0.seq;
        iter_seq_objs[1] = si1.seq;
        ctx.range_start = si0.start;
        ctx.range_step  = (jc->iter0_sit_kind == AJ_SIT_RANGE)
                          ? si0.step : (int64_t)(uintptr_t)si0.ptr;
        ctx.range_len   = min_rem;
        ctx.snap_range_start = ctx.range_start;
        ctx.snap_range_len   = ctx.range_len;
        ctx.iter0_orig_len = min_rem;
        ctx.iter1_start = si1.start;
        ctx.iter1_step  = si1.step;
        ctx.iter1_idx_end = (jc->iter1_sit_kind == AJ_SIT_RANGE) ? 0 : (si1.start + min_rem);
        ctx.iter1_ptr   = si1.ptr;
        orig_iter_len = min_rem;
    }

    /* Validate local object guards (local AJ_T_MODULE / AJ_T_INTRINSIC; ABA-safe) */
    for (int i = 0; i < jc->nlocal_obj_guards; i++) {
        const AJLocalObjGuard *lg = &jc->local_obj_guards[i];
        PyObject *lo = frame->localsplus[lg->local_idx];
        if (lo == NULL) goto guard_miss;
        if (lg->val_type == AJ_T_INTRINSIC) {
            if (aj_classify_intrinsic(tstate, lo) != lg->intrinsic_id) goto guard_miss;
        }
        else {
            if (lo != lg->expected_obj || !PyModule_CheckExact(lo)) goto guard_miss;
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
        else if (ds->val_type == AJ_T_INTRINSIC) {
            if (aj_classify_intrinsic(tstate, val) != ds->intrinsic_id) goto guard_miss;
        }
        else if (ds->val_type == AJ_T_MODULE) {
            if (val != ds->expected_obj || !PyModule_CheckExact(val)) goto guard_miss;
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
            int fast_hit = 0;
            if (gs->kind == AJ_G_MODULE) {
                if (gver_ok && gs->entry_idx < gdict->ma_keys->dk_nentries) {
                    PyDictUnicodeEntry *ep = &DK_UNICODE_ENTRIES(gdict->ma_keys)[gs->entry_idx];
                    if (ep->me_key == gs->name && ep->me_value != NULL) {
                        val = ep->me_value;
                        fast_hit = 1;
                    }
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
                    if (ep->me_key == gs->name && ep->me_value != NULL) {
                        val = ep->me_value;
                        fast_hit = 1;
                    }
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
                    if (ep->me_key == gs->name && ep->me_value != NULL) {
                        val = ep->me_value;
                        fast_hit = 1;
                    }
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
            else if (gs->val_type == AJ_T_INTRINSIC) {
                /* Always re-classify: fast_hit only checks dict key version, so replacing
                 * a dict value and reallocating an unrelated object at the same address
                 * could otherwise fool a bare pointer match against expected_obj. */
                (void)fast_hit;
                if (aj_classify_intrinsic(tstate, val) != gs->intrinsic_id) goto guard_miss;
            }
            else if (gs->val_type == AJ_T_MODULE) {
                if (!PyModule_CheckExact(val) || val != gs->expected_obj) goto guard_miss;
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

    /* Unbox ALL active (read OR written) locals */
    for (int i = 0; i < jc->nlocals; i++) {
        if (!jc->local_read[i] && !jc->local_written[i]) continue;
        uint8_t lt = jc->local_types[i];
        PyObject *obj = frame->localsplus[i];
        if (lt == AJ_T_FLOAT) {
            if (!aj_unbox_f64(obj, &ctx.locals_f64[i])) goto guard_miss;
            for (int d = 0; d < AJ_MAX_NEST_DEPTH; d++) ctx.snap_f64[d][i] = ctx.locals_f64[i];
        }
        else if (lt == AJ_T_INT) {
            if (!aj_unbox_i64(obj, &ctx.locals_i64[i])) goto guard_miss;
            for (int d = 0; d < AJ_MAX_NEST_DEPTH; d++) ctx.snap_i64[d][i] = ctx.locals_i64[i];
        }
        else if (lt == AJ_T_BOOL) {
            if (obj == NULL || !PyBool_Check(obj)) goto guard_miss;
            ctx.locals_i64[i] = (obj == Py_True) ? 1 : 0;
            for (int d = 0; d < AJ_MAX_NEST_DEPTH; d++) ctx.snap_i64[d][i] = ctx.locals_i64[i];
        }
    }

    /* Unbox promoted __slots__ fields */
    for (int i = 0; i < jc->nslots; i++) {
        PyObject *obj = frame->localsplus[jc->slots[i].local_idx];
        PyObject *sv = *(PyObject **)((char *)obj + jc->slots[i].slot_offset);
        if (jc->slots[i].val_type == AJ_T_FLOAT) {
            if (!aj_unbox_f64(sv, &ctx.slots_f64[i])) goto guard_miss;
            for (int d = 0; d < AJ_MAX_NEST_DEPTH; d++) ctx.snap_sf64[d][i] = ctx.slots_f64[i];
        }
        else {
            if (!aj_unbox_i64(sv, &ctx.slots_i64[i])) goto guard_miss;
            for (int d = 0; d < AJ_MAX_NEST_DEPTH; d++) ctx.snap_si64[d][i] = ctx.slots_i64[i];
        }
    }

    /* Unbox & acquire containers (lists, tuples, and PEP 3118 raw buffers). */
    PyObject *live_conts[AJ_MAX_CONTAINERS];
    for (int i = 0; i < jc->nconts; i++) {
        const AJContSpec *cs = &jc->conts[i];
        PyObject *cobj = NULL;
        if (cs->src_kind == AJ_SRC_LOCAL) cobj = frame->localsplus[cs->src_idx];
        else if (cs->src_kind == AJ_SRC_DEREF) cobj = live_derefs[cs->src_idx];
        else if (cs->src_kind == AJ_SRC_GLOBAL) cobj = live_globals[cs->src_idx];
        live_conts[i] = cobj;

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

    /* Ensure iterated list is not mutated in-place if we write back iter_target_local from ob_item */
    for (int s = 0; s < 2; s++) {
        if (jc->iter_target_local[s] != 0xFF && iter_seq_objs[s] != NULL &&
            PyList_CheckExact(iter_seq_objs[s]))
        {
            for (int ci = 0; ci < jc->nconts; ci++) {
                if (jc->conts[ci].written && live_conts[ci] == iter_seq_objs[s]) {
                    goto guard_miss;
                }
            }
        }
    }

    /* Outer loop-invariant BCE verification (bare + affine, proven once before entering native code!) */
    if (jc->outer_bce_cont_mask != 0 || jc->n_outer_affine_bce > 0) {
        if (jc->loop_kind != AJ_LOOP_RANGE || ctx.range_len <= 0) goto guard_miss;
        int64_t last = (int64_t)((__int128)ctx.range_start +
                                 (__int128)(ctx.range_len - 1) * (__int128)ctx.range_step);
        int64_t min_i = (ctx.range_step >= 0) ? ctx.range_start : last;
        int64_t max_i = (ctx.range_step >= 0) ? last : ctx.range_start;
        if (jc->outer_bce_cont_mask != 0) {
            if (min_i < 0) goto guard_miss;
            for (int ci = 0; ci < jc->nconts; ci++) {
                if ((jc->outer_bce_cont_mask & (1U << ci)) != 0) {
                    if (max_i >= ctx.cont_len[ci]) goto guard_miss;
                }
            }
        }
        for (int k = 0; k < jc->n_outer_affine_bce; k++) {
            const AJAffineBCE *ab = &jc->outer_affine_bce[k];
            __int128 base_v = (ab->base_local >= 0) ? (__int128)ctx.locals_i64[ab->base_local] : 0;
            __int128 lo = base_v + (__int128)ab->const_off + (__int128)min_i;
            __int128 hi = base_v + (__int128)ab->const_off + (__int128)max_i;
            if (lo < 0 || hi >= (__int128)ctx.cont_len[ab->cont_idx]) goto guard_miss;
        }
    }

    /* Validate PEP 709 LIST_APPEND output list (at sp[-2]) and non-aliasing! */
    if (jc->has_list_append) {
        if (sp - _PyFrame_Stackbase(frame) < 2) goto guard_miss;
        PyObject *out_list = sp[-2];
        if (out_list == NULL || !PyList_CheckExact(out_list)) goto guard_miss;
        if (out_list == iter_seq_objs[0] || out_list == iter_seq_objs[1]) goto guard_miss;
        for (int i = 0; i < jc->nconts; i++) {
            if (out_list == live_conts[i]) goto guard_miss;
        }
        ctx.append_list    = (void *)out_list;
        ctx.append_fn_f64  = (void *)aj_list_append_f64;
        ctx.append_fn_i64  = (void *)aj_list_append_i64;
        ctx.append_fn_bool = (void *)aj_list_append_bool;
    }

    /* Pre-declare writeback box arrays.
     * If the loop mutates any list/buffer (STORE_SUBSCR or LIST_APPEND), pre-allocate
     * worst-case writeback boxes & inner range iterators BEFORE entering native code so
     * that writeback after side effects is 100% infallible (zero OOM inconsistency)! */
    int ret_code = 0;
    PyObject *new_locals[AJ_MAX_LOCALS];
    PyObject *iter_wb_objs[AJ_MAX_LOCALS];
    PyObject *new_slots[AJ_MAX_SLOTS];
    _PyRangeIterObject *new_iters[AJ_MAX_NEST_DEPTH];
    uint8_t local_skip[AJ_MAX_LOCALS];
    uint8_t slot_skip[AJ_MAX_SLOTS];
    int64_t wb_li64[AJ_MAX_LOCALS];
    double  wb_lf64[AJ_MAX_LOCALS];
    int64_t wb_si64[AJ_MAX_SLOTS];
    double  wb_sf64[AJ_MAX_SLOTS];
    memset(new_locals, 0, sizeof(new_locals));
    memset(iter_wb_objs, 0, sizeof(iter_wb_objs));
    memset(new_slots, 0, sizeof(new_slots));
    memset(new_iters, 0, sizeof(new_iters));
    memset(local_skip, 0, sizeof(local_skip));
    memset(slot_skip, 0, sizeof(slot_skip));
    int n_new_iters = 0;

    int any_cont_written = jc->has_list_append ? 1 : 0;
    for (int i = 0; i < jc->nconts; i++) {
        if (jc->conts[i].written) {
            any_cont_written = 1;
            break;
        }
    }
    if (any_cont_written) {
        for (int i = 0; i < jc->nlocals; i++) {
            if (!jc->local_written[i]) continue;
            if (i == jc->iter_target_local[0] || i == jc->iter_target_local[1]) continue;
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
    aj_stat_inc(&g_stat_loop_entries);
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
        aj_stat_inc(&g_stat_deopts);
    }

    int64_t iter_consumed = (jc->loop_kind == AJ_LOOP_WHILE) ? 0 : (orig_iter_len - ctx.range_len);
    uint64_t dyn_written = use_outer_snap ? ctx.snap_written_mask[0]
                         : (use_inner_snap ? ctx.snap_written_mask[snap_depth] : ctx.written_mask);

    /* Atomic two-phase writeback with exact Python `is` provenance:
     *   - iter_target_local[0/1] writes back Py_NewRef(ob_item[last_idx]) directly.
     *   - Provenance-based skip: skips ONLY locals/slots that were NOT written at runtime
     *     (NEVER skips fresh arithmetic stores whose bits happen to equal the initial value!).
     *   - When any_cont_written: fills pre-allocated boxes (0 allocations -> 100% infallible!). */
    for (int i = 0; i < jc->nlocals; i++) {
        if (!jc->local_written[i]) continue;
        if (i == jc->iter_target_local[0] || i == jc->iter_target_local[1]) {
            int islot = (i == jc->iter_target_local[0]) ? 0 : 1;
            if (iter_consumed <= 0 || iter_seq_objs[islot] == NULL) {
                local_skip[i] = 1;
                Py_CLEAR(new_locals[i]);
                continue;
            }
            Py_ssize_t last_idx = (islot == 0)
                                  ? (Py_ssize_t)(ctx.range_start - 1)
                                  : (Py_ssize_t)(ctx.iter1_start + iter_consumed - 1);
            PyObject *seq = iter_seq_objs[islot];
            iter_wb_objs[i] = PyList_CheckExact(seq)
                              ? PyList_GET_ITEM(seq, last_idx)
                              : PyTuple_GET_ITEM(seq, last_idx);
            Py_CLEAR(new_locals[i]);
            continue;
        }
        int was_written = (((jc->local_always_written & (1U << i)) != 0) && iter_consumed > 0) ||
                          ((dyn_written & (1ULL << i)) != 0);
        if (!was_written) {
            local_skip[i] = 1;
            Py_CLEAR(new_locals[i]);
            continue;
        }
        int snap = (use_outer_snap && jc->local_snap[i]) ||
                   (use_inner_snap && deopt_il->local_snap[i]);
        uint8_t lt = jc->local_types[i];
        if (lt == AJ_T_FLOAT) {
            double v = snap ? ctx.snap_f64[snap_depth][i] : ctx.locals_f64[i];
            wb_lf64[i] = v;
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
        }
    }

    for (int i = 0; i < jc->nslots; i++) {
        if (!jc->slots[i].written) continue;
        int was_written = (((jc->slot_always_written & (1U << i)) != 0) && iter_consumed > 0) ||
                          ((dyn_written & (1ULL << (32 + i))) != 0);
        if (!was_written) {
            slot_skip[i] = 1;
            Py_CLEAR(new_slots[i]);
            continue;
        }
        int snap = (use_outer_snap && jc->slots[i].snap_needed) ||
                   (use_inner_snap && deopt_il->slot_snap[i]);
        PyObject *obj = frame->localsplus[jc->slots[i].local_idx];
        PyObject *cur_sv = *(PyObject **)((char *)obj + jc->slots[i].slot_offset);
        if (jc->slots[i].val_type == AJ_T_FLOAT) {
            double v = snap ? ctx.snap_sf64[snap_depth][i] : ctx.slots_f64[i];
            wb_sf64[i] = v;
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
    else if (jc->loop_kind == AJ_LOOP_SEQBUF) {
        aj_advance_seq_iter(outer_iter_obj, jc->iter0_sit_kind, iter_consumed);
    }
    else if (jc->loop_kind == AJ_LOOP_ENUMERATE) {
        enum_obj->en_index += (Py_ssize_t)iter_consumed;
        aj_advance_seq_iter(enum_obj->en_sit, jc->iter0_sit_kind, iter_consumed);
    }
    else if (jc->loop_kind == AJ_LOOP_ZIP2) {
        aj_advance_seq_iter(zip_its[0], jc->iter0_sit_kind, iter_consumed);
        aj_advance_seq_iter(zip_its[1], jc->iter1_sit_kind, iter_consumed);
    }

    for (int i = 0; i < jc->nlocals; i++) {
        if (!jc->local_written[i] || local_skip[i]) continue;
        if (iter_wb_objs[i] != NULL) {
            PyObject *o = Py_NewRef(iter_wb_objs[i]);
            Py_XSETREF(frame->localsplus[i], o);
            continue;
        }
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
        else if (jc->loop_kind == AJ_LOOP_SEQBUF || jc->loop_kind == AJ_LOOP_ENUMERATE ||
                 jc->loop_kind == AJ_LOOP_ZIP2)
        {
            /* Hand back to CPython at target_instr (FOR_ITER) to execute the single final
             * exhaustion step cleanly at the exact FOR_ITER PC (clears it_seq/ao, consumes
             * 1 extra item from zip it0 when rem0 > rem1, pops outer_iter_obj, and ensures
             * any OOM from zip_next attributes its traceback to FOR_ITER, not JUMP_BACKWARD!). */
            *next_instr_out = target_instr;
            ret_code = 0;
            goto done;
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
    /* Writeback OOM happens ONLY when !any_cont_written and BEFORE Phase 2 commit
     * (zero side effects): clear MemoryError and fall back cleanly to CPython so
     * MemoryError is raised at the exact bytecode offset! */
    PyErr_Clear();
    AJ_RELEASE_ALL_VIEWS();
    for (int i = 0; i < jc->nlocals; i++) Py_XDECREF(new_locals[i]);
    for (int i = 0; i < jc->nslots; i++) Py_XDECREF(new_slots[i]);
    for (int k = 0; k < n_new_iters; k++) Py_XDECREF(new_iters[k]);
    ret_code = 0;

done:
    if (--jc->in_use == 0 && jc->pending_free) {
        aj_free_code_now(jc);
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
    for (int _ii = 0; _ii < 2; _ii++) {
        if (iter_view_acquired[_ii]) {
            PyBuffer_Release(&iter_views[_ii]);
            iter_view_acquired[_ii] = 0;
        }
    }
    if (--jc->in_use == 0 && jc->pending_free) {
        aj_free_code_now(jc);
    }
    return 0;

guard_miss:
    for (int _vi = 0; _vi < jc->nconts; _vi++) {
        if (view_acquired[_vi]) {
            PyBuffer_Release(&views[_vi]);
            view_acquired[_vi] = 0;
        }
    }
    for (int _ii = 0; _ii < 2; _ii++) {
        if (iter_view_acquired[_ii]) {
            PyBuffer_Release(&iter_views[_ii]);
            iter_view_acquired[_ii] = 0;
        }
    }
    if (++jc->miss_count >= 64) {
        jump_instr[1].cache = AJ_LOOP_BLACKLIST;
    }
    if (--jc->in_use == 0 && jc->pending_free) {
        aj_free_code_now(jc);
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
    if ((code->co_flags & CO_NO_MONITORING_EVENTS) != 0 ||
        _Py_atomic_load_uintptr_relaxed(&tstate->eval_breaker) != code->_co_instrumentation_version)
    {
        return 0;
    }
    void *raw = (void *)code->co_executors;
    if (raw == AJ_FUNC_BLACKLIST || code->_co_monitoring != NULL) {
        return 0;
    }

    AngeloJitCode *jc = NULL;
    if (raw == NULL) {
        /* Zero-allocation tagged warmup counter stored directly in co_executors */
        if (code->co_argcount > 6 || code->co_kwonlyargcount != 0 ||
            code->co_nlocals > AJ_MAX_LOCALS ||
            (code->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) != 0 ||
            frame->f_funcobj == NULL || !PyFunction_Check(frame->f_funcobj))
        {
            code->co_executors = (_PyExecutorArray *)AJ_FUNC_BLACKLIST;
            return 0;
        }
        code->co_executors = (_PyExecutorArray *)AJ_MAKE_WARMUP_TAG(1U);
        return 0;
    }
    if (AJ_IS_WARMUP_TAG(raw)) {
        uintptr_t cnt = AJ_WARMUP_COUNT(raw) + 1U;
        if (cnt < AJ_FUNC_WARMUP) {
            code->co_executors = (_PyExecutorArray *)AJ_MAKE_WARMUP_TAG(cnt);
            return 0;
        }
        AngeloJitCode *compiled = aj_compile_func(tstate, code, frame);
        if (compiled == NULL) {
            code->co_executors = (_PyExecutorArray *)AJ_FUNC_BLACKLIST;
            return 0;
        }
        code->co_executors = (_PyExecutorArray *)compiled;
        jc = compiled;
    }
    else {
        jc = (AngeloJitCode *)raw;
        if (jc->slab_gen != _Py_atomic_load_uint64_relaxed(&g_slab_gen)) {
            code->co_executors = NULL;
            aj_free_code_now(jc);
            return 0;
        }
    }

    /* Verify self-recursion global/cell binding still equals this function */
    if (jc->self_ref_kind == 1) {
        PyDictObject *gdict = (PyDictObject *)frame->f_globals;
        if (gdict == NULL || !PyDict_CheckExact(gdict)) {
            goto func_guard_miss;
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
                goto func_guard_miss;
            }
        }
        if (gval != frame->f_funcobj) {
            goto func_guard_miss;
        }
    }
    else if (jc->self_ref_kind == 2) {
        PyObject *cell = frame->localsplus[jc->self_ref_cell];
        if (cell == NULL || !PyCell_Check(cell) || PyCell_GET(cell) != frame->f_funcobj) {
            goto func_guard_miss;
        }
    }

    AngeloJitCtx ctx;
    ctx.eval_breaker_ptr = (uintptr_t *)&tstate->eval_breaker;
    ctx.expected_instr_ver = code->_co_instrumentation_version;
    ctx.pyfloat_type = (uintptr_t)&PyFloat_Type;
    ctx.pylong_type  = (uintptr_t)&PyLong_Type;
    ctx.ret_origin   = -1;

    /* Validate globals / builtins / module attributes (e.g. `range`, `math`, constants; ABA-safe) */
    if (jc->nglobals > 0) {
        PyDictObject *gdict = (PyDictObject *)frame->f_globals;
        PyDictObject *bdict = (PyDictObject *)frame->f_builtins;
        if (gdict == NULL || !PyDict_CheckExact(gdict) ||
            gdict->ma_values != NULL || !DK_IS_UNICODE(gdict->ma_keys))
        {
            goto func_guard_miss;
        }
        int bdict_uni = (bdict != NULL && PyDict_CheckExact(bdict) &&
                         bdict->ma_values == NULL && DK_IS_UNICODE(bdict->ma_keys));
        int gver_ok = (jc->globals_dk_version != 0 &&
                       gdict->ma_keys->dk_version == jc->globals_dk_version);
        int bver_ok = (bdict_uni && jc->builtins_dk_version != 0 &&
                       bdict->ma_keys->dk_version == jc->builtins_dk_version);
        PyObject *live_globals[AJ_MAX_GLOBALS];
        for (int i = 0; i < jc->nglobals; i++) {
            const AJGlobalSpec *gs = &jc->globals[i];
            PyObject *val = NULL;
            int fast_hit = 0;
            if (gs->kind == AJ_G_MODULE) {
                if (gver_ok && gs->entry_idx < gdict->ma_keys->dk_nentries) {
                    PyDictUnicodeEntry *ep = &DK_UNICODE_ENTRIES(gdict->ma_keys)[gs->entry_idx];
                    if (ep->me_key == gs->name && ep->me_value != NULL) {
                        val = ep->me_value;
                        fast_hit = 1;
                    }
                }
                if (val == NULL && (!aj_dict_lookup_exact_unicode(gdict, gs->name, &val) || val == NULL))
                    goto func_guard_miss;
            }
            else if (gs->kind == AJ_G_BUILTIN) {
                if (gver_ok && bver_ok && gs->entry_idx < bdict->ma_keys->dk_nentries) {
                    PyDictUnicodeEntry *ep = &DK_UNICODE_ENTRIES(bdict->ma_keys)[gs->entry_idx];
                    if (ep->me_key == gs->name && ep->me_value != NULL) {
                        val = ep->me_value;
                        fast_hit = 1;
                    }
                }
                if (val == NULL) {
                    if (!bdict_uni) goto func_guard_miss;
                    PyObject *shadow = NULL;
                    if (!aj_dict_lookup_exact_unicode(gdict, gs->name, &shadow) || shadow != NULL)
                        goto func_guard_miss;
                    if (!aj_dict_lookup_exact_unicode(bdict, gs->name, &val) || val == NULL)
                        goto func_guard_miss;
                }
            }
            else { /* AJ_G_MOD_ATTR */
                if (gs->parent_src != AJ_SRC_GLOBAL || gs->parent_idx >= i) goto func_guard_miss;
                PyObject *mod = live_globals[gs->parent_idx];
                if (mod == NULL || !PyModule_CheckExact(mod)) goto func_guard_miss;
                PyDictObject *mdict = (PyDictObject *)((PyModuleObject *)mod)->md_dict;
                if (mdict == NULL || !PyDict_CheckExact(mdict) ||
                    mdict->ma_values != NULL || !DK_IS_UNICODE(mdict->ma_keys))
                    goto func_guard_miss;
                if (gs->mod_dk_version >= 2 &&
                    mdict->ma_keys->dk_version == gs->mod_dk_version &&
                    gs->entry_idx < mdict->ma_keys->dk_nentries)
                {
                    PyDictUnicodeEntry *ep = &DK_UNICODE_ENTRIES(mdict->ma_keys)[gs->entry_idx];
                    if (ep->me_key == gs->name && ep->me_value != NULL) {
                        val = ep->me_value;
                        fast_hit = 1;
                    }
                }
                if (val == NULL && (!aj_dict_lookup_exact_unicode(mdict, gs->name, &val) || val == NULL))
                    goto func_guard_miss;
            }
            live_globals[i] = val;
            if (gs->val_type == AJ_T_FLOAT) {
                if (!aj_unbox_f64(val, &ctx.globals_f64[i])) goto func_guard_miss;
            }
            else if (gs->val_type == AJ_T_INT) {
                if (!aj_unbox_i64(val, &ctx.globals_i64[i])) goto func_guard_miss;
            }
            else if (gs->val_type == AJ_T_BOOL) {
                if (!PyBool_Check(val)) goto func_guard_miss;
                ctx.globals_i64[i] = (val == Py_True) ? 1 : 0;
            }
            else if (gs->val_type == AJ_T_INTRINSIC) {
                (void)fast_hit;
                if (aj_classify_intrinsic(tstate, val) != gs->intrinsic_id) goto func_guard_miss;
            }
            else if (gs->val_type == AJ_T_MODULE) {
                if (!PyModule_CheckExact(val) || val != gs->expected_obj) goto func_guard_miss;
            }
            else {
                goto func_guard_miss;
            }
        }
    }

    /* Cap native ARM64 recursion depth from REAL remaining C thread stack headroom
     * (reserving 32 KiB for signals/CPython fallback and taking at most half of
     * remaining headroom, capped at 128 KiB). Deeper recursion cleanly deopts to
     * CPython heap frames even on tiny threading.stack_size(64*1024) threads! */
    ctx.rec_depth = 0;
    if (jc->is_recursive) {
        size_t avail = 0;
#ifdef __APPLE__
        {
            pthread_t self = pthread_self();
            void *sbase = pthread_get_stackaddr_np(self);
            size_t ssize = pthread_get_stacksize_np(self);
            uintptr_t high = (uintptr_t)sbase;
            uintptr_t low = (high >= ssize) ? (high - ssize) : 0U;
            uintptr_t cur = (uintptr_t)&ctx;
            if (cur > low && cur <= high && (size_t)(cur - low) > 32768U) {
                avail = (size_t)(cur - low) - 32768U;
            }
        }
#elif defined(__linux__)
        {
            static _Thread_local int aj_tls_stack_init = 0;
            static _Thread_local uintptr_t aj_tls_stack_low = 0;
            static _Thread_local uintptr_t aj_tls_stack_high = 0;
            if (!aj_tls_stack_init) {
                aj_tls_stack_init = 1;
                pthread_attr_t attr;
                if (pthread_getattr_np(pthread_self(), &attr) == 0) {
                    void *saddr = NULL;
                    size_t ssize = 0;
                    if (pthread_attr_getstack(&attr, &saddr, &ssize) == 0 && saddr != NULL) {
                        aj_tls_stack_low = (uintptr_t)saddr;
                        aj_tls_stack_high = aj_tls_stack_low + ssize;
                    }
                    pthread_attr_destroy(&attr);
                }
            }
            uintptr_t low = aj_tls_stack_low;
            uintptr_t high = aj_tls_stack_high;
            uintptr_t cur = (uintptr_t)&ctx;
            if (high > low && cur > low && cur <= high && (size_t)(cur - low) > 32768U) {
                avail = (size_t)(cur - low) - 32768U;
            }
        }
#endif
        if (avail < 8192U) {
            return 0;
        }
        size_t budget = avail / 2U;
        if (budget > 128U * 1024U) budget = 128U * 1024U;
        int64_t frame_bytes = (jc->native_frame_bytes >= 16) ? (int64_t)jc->native_frame_bytes : 128;
        int64_t max_native_depth = (int64_t)(budget / (size_t)frame_bytes);
        if (max_native_depth > 2048) max_native_depth = 2048;
        ctx.rec_depth = (tstate->py_recursion_remaining < max_native_depth)
                        ? (int64_t)tstate->py_recursion_remaining
                        : max_native_depth;
        if (ctx.rec_depth <= 4) {
            return 0;
        }
    }
    ctx.breaker_tick = AJ_BREAKER_PERIOD;

    /* Unbox positional arguments */
    for (int i = 0; i < jc->arg_count; i++) {
        PyObject *arg = frame->localsplus[i];
        if (jc->local_types[i] == AJ_T_FLOAT) {
            if (!aj_unbox_f64(arg, &ctx.locals_f64[i])) goto func_guard_miss;
        }
        else if (jc->local_types[i] == AJ_T_INT) {
            if (!aj_unbox_i64(arg, &ctx.locals_i64[i])) goto func_guard_miss;
        }
        else if (jc->local_types[i] == AJ_T_BOOL) {
            if (arg == NULL || !PyBool_Check(arg)) goto func_guard_miss;
            ctx.locals_i64[i] = (arg == Py_True) ? 1 : 0;
        }
        else {
            goto func_guard_miss;
        }
    }

    jc->in_use++;
    aj_stat_inc(&g_stat_func_entries);
    int64_t status = jc->entry(&ctx);
    uint8_t ret_type = jc->ret_type;
    uint8_t arg_count = jc->arg_count;
    int blacklist_func = 0;
    if (status != 0) {
        aj_stat_inc(&g_stat_deopts);
        if (++jc->miss_count >= 64) {
            blacklist_func = 1;
        }
    }
    else {
        jc->miss_count = 0;
    }
    if (blacklist_func) {
        PyMutex_Lock(&g_jit_mutex);
        if ((void *)code->co_executors == (void *)jc) {
            code->co_executors = (_PyExecutorArray *)AJ_FUNC_BLACKLIST;
            jc->pending_free = 1;
        }
        PyMutex_Unlock(&g_jit_mutex);
    }
    if (--jc->in_use == 0 && jc->pending_free) {
        aj_free_code_now(jc);
    }
    if (status != 0) {
        return 0; /* zero side effects -> fall back cleanly to CPython */
    }

    PyObject *ret = NULL;
    if (ctx.ret_origin >= 0 && ctx.ret_origin < (int64_t)arg_count) {
        ret = Py_NewRef(frame->localsplus[ctx.ret_origin]);
    }
    else if (ctx.ret_origin >= 1024 &&
             (ctx.ret_origin - 1024) < PyTuple_GET_SIZE(code->co_consts))
    {
        ret = Py_NewRef(PyTuple_GET_ITEM(code->co_consts, (Py_ssize_t)(ctx.ret_origin - 1024)));
    }
    else if (ret_type == AJ_T_FLOAT) {
        ret = PyFloat_FromDouble(ctx.ret_f64);
    }
    else if (ret_type == AJ_T_INT) {
        ret = aj_box_i64(ctx.ret_i64);
    }
    else if (ret_type == AJ_T_BOOL) {
        ret = PyBool_FromLong((long)(ctx.ret_i64 != 0));
    }
    else if (ret_type == AJ_T_NONE) {
        ret = Py_NewRef(Py_None);
    }
    if (ret == NULL) {
        /* Zero side effects -> clear MemoryError and let CPython raise at exact offset */
        PyErr_Clear();
        return 0;
    }
    *retval_out = ret;
    return 1;

func_guard_miss:
    if (++jc->miss_count >= 64) {
        PyMutex_Lock(&g_jit_mutex);
        if ((void *)code->co_executors == (void *)jc) {
            code->co_executors = (_PyExecutorArray *)AJ_FUNC_BLACKLIST;
            aj_release_code_locked(jc);
        }
        PyMutex_Unlock(&g_jit_mutex);
    }
    return 0;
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
        if (raw != AJ_FUNC_BLACKLIST && !AJ_IS_WARMUP_TAG(raw)) {
            aj_release_code_locked((AngeloJitCode *)raw);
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
            aj_release_code_locked(jc);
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
    _Py_atomic_store_int_relaxed(&g_jit_enabled, -1);
    _Py_atomic_store_uint64_relaxed(&g_slab_gen,
                                    _Py_atomic_load_uint64_relaxed(&g_slab_gen) + 1U);
    for (uint32_t i = 0; i < g_loop_high_water; i++) {
        if (g_loop_table[i] != NULL) {
            AngeloJitCode *jc = g_loop_table[i];
            g_loop_table[i] = NULL;
            jc->slab = NULL;
            aj_release_code_locked(jc);
        }
    }
    _Py_atomic_store_uint32_relaxed(&g_loop_active_count, 0);
    g_loop_high_water = 0;
    AJSlab *s = g_slabs;
    g_slabs = NULL;
    while (s != NULL) {
        AJSlab *next = s->next;
#ifndef __APPLE__
        if (s->rw_mem != NULL) {
            munmap(s->rw_mem, s->size);
        }
#endif
        munmap(s->mem, s->size);
        PyMem_RawFree(s);
        s = next;
    }
    _Py_atomic_store_uint64_relaxed(&g_total_code_bytes, 0);
    PyMutex_Unlock(&g_jit_mutex);
}

PyObject *
_PyAngeloJit_GetStats(void)
{
    PyObject *d = PyDict_New();
    if (d == NULL) return NULL;
    struct { const char *k; unsigned long long v; } items[] = {
        {"enabled",        (unsigned long long)aj_is_enabled()},
        {"loops_compiled", (unsigned long long)_Py_atomic_load_uint64_relaxed(&g_stat_loops_compiled)},
        {"funcs_compiled", (unsigned long long)_Py_atomic_load_uint64_relaxed(&g_stat_funcs_compiled)},
        {"loop_entries",   (unsigned long long)_Py_atomic_load_uint64_relaxed(&g_stat_loop_entries)},
        {"func_entries",   (unsigned long long)_Py_atomic_load_uint64_relaxed(&g_stat_func_entries)},
        {"deopts",         (unsigned long long)_Py_atomic_load_uint64_relaxed(&g_stat_deopts)},
        {"code_bytes",     (unsigned long long)_Py_atomic_load_uint64_relaxed(&g_total_code_bytes)},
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
