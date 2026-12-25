#ifndef Py_INTERNAL_ANGELO_JIT_H
#define Py_INTERNAL_ANGELO_JIT_H
#ifdef __cplusplus
extern "C" {
#endif

#ifndef Py_BUILD_CORE
#  error "this header requires Py_BUILD_CORE define"
#endif

#if !defined(_Py_TIER2) && !defined(Py_GIL_DISABLED) && \
    defined(__aarch64__) && !defined(__AARCH64EB__) && \
    defined(__LP64__) && !defined(__arm64e__) && !defined(__ILP32__) && \
    (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) && \
    (defined(__APPLE__) || defined(__linux__)) && \
    (defined(PYLONG_BITS_IN_DIGIT) && PYLONG_BITS_IN_DIGIT == 30)
#  define ANGELO_NATIVE_JIT 1
#endif

#ifdef ANGELO_NATIVE_JIT

#include "pycore_code.h"
#include "pycore_frame.h"

/* Transparent ARM64 unboxing native JIT for hot Python loops (OSR) and
 * hot/recursive functions. Preserves 100% cp313 C-API ABI, strict IEEE-754
 * semantics, exact Python overflow/exception/signal/tracing behavior. */

extern int _PyAngeloJit_TryLoopOSR(
    PyThreadState *tstate,
    _PyInterpreterFrame *frame,
    _Py_CODEUNIT *jump_instr,
    _Py_CODEUNIT *target_instr,
    PyObject ***stack_pointer_ptr,
    _Py_CODEUNIT **next_instr_out);

extern int _PyAngeloJit_TryCallFunc(
    PyThreadState *tstate,
    _PyInterpreterFrame *frame,
    PyObject **retval_out);

extern void _PyAngeloJit_FreeCode(PyCodeObject *co);
extern void _PyAngeloJit_InvalidateCode(PyCodeObject *co);
extern void _PyAngeloJit_Fini(void);
extern PyObject *_PyAngeloJit_GetStats(void);

#endif /* ANGELO_NATIVE_JIT */

#ifdef __cplusplus
}
#endif
#endif /* !Py_INTERNAL_ANGELO_JIT_H */
