#ifndef Py_INTERNAL_RANGE_H
#define Py_INTERNAL_RANGE_H
#ifdef __cplusplus
extern "C" {
#endif

#ifndef Py_BUILD_CORE
#  error "this header requires Py_BUILD_CORE define"
#endif

typedef struct {
    PyObject_HEAD
    long start;
    long step;
    long len;
} _PyRangeIterObject;

/* Hidden internal helper for Python/bltinmodule.c (builtin sum fast path). */
extern int _PyRange_GetComponents(PyObject *obj,
                                  PyObject **start,
                                  PyObject **step,
                                  PyObject **length);

#ifdef __cplusplus
}
#endif
#endif   /* !Py_INTERNAL_RANGE_H */
