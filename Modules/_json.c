/* JSON accelerator C extensor: _json module.
 *
 * It is built as a built-in module (Py_BUILD_CORE_BUILTIN define) on Windows
 * and as an extension module (Py_BUILD_CORE_MODULE define) on other
 * platforms. */

#ifndef Py_BUILD_CORE_BUILTIN
#  define Py_BUILD_CORE_MODULE 1
#endif

#include "Python.h"
#include "pycore_ceval.h"           // _Py_EnterRecursiveCall()
#include "pycore_dict.h"            // SHARED_KEYS_MAX_SIZE, _PyDict_FromItems()
#include "pycore_eisel_lemire.h"    // _py_el_compute_double(), _py_schubfach_format_repr(), _py_format_int64_ascii()
#include "pycore_list.h"            // _PyList_AppendTakeRef()
#include "pycore_long.h"            // _PyLong_IsCompact(), _PyLong_CompactValue(), _PyLong_SMALL_INTS
#include "pycore_runtime.h"         // _PyRuntime

#include "pycore_global_strings.h"  // _Py_ID()
#include <stdbool.h>                // bool

#if (defined(__ARM_NEON) || defined(__aarch64__)) && PY_LITTLE_ENDIAN && (defined(__GNUC__) || defined(__clang__))
#  include <arm_neon.h>
#  define JSON_SIMD_NEON 1
#elif defined(__SSE2__) || (defined(_MSC_VER) && defined(_M_X64))
#  include <emmintrin.h>
#  ifdef _MSC_VER
#    include <intrin.h>
#  endif
#  define JSON_SIMD_SSE2 1
#endif

static Py_NO_INLINE Py_ssize_t
json_find_first_special_scan_simd(const Py_UCS1 *data, Py_ssize_t i, Py_ssize_t len, int strict)
{
#if defined(JSON_SIMD_NEON)
    const uint8x16_t v_quote = vdupq_n_u8('"');
    const uint8x16_t v_bslash = vdupq_n_u8('\\');
    if (strict) {
        const uint8x16_t v_ctrl = vdupq_n_u8(0x20);
        while (i + 16 <= len) {
            uint8x16_t v = vld1q_u8(data + i);
            uint8x16_t hit = vorrq_u8(
                vorrq_u8(vceqq_u8(v, v_quote), vceqq_u8(v, v_bslash)),
                vcltq_u8(v, v_ctrl));
            uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(hit), 4);
            uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
            if (mask != 0) {
                return i + (__builtin_ctzll(mask) >> 2);
            }
            i += 16;
        }
    }
    else {
        while (i + 16 <= len) {
            uint8x16_t v = vld1q_u8(data + i);
            uint8x16_t hit = vorrq_u8(vceqq_u8(v, v_quote), vceqq_u8(v, v_bslash));
            uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(hit), 4);
            uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
            if (mask != 0) {
                return i + (__builtin_ctzll(mask) >> 2);
            }
            i += 16;
        }
    }
#elif defined(JSON_SIMD_SSE2)
    const __m128i v_quote = _mm_set1_epi8('"');
    const __m128i v_bslash = _mm_set1_epi8('\\');
    if (strict) {
        const __m128i v_ctrl_mask = _mm_set1_epi8((char)0xE0);
        const __m128i v_zero = _mm_setzero_si128();
        while (i + 16 <= len) {
            __m128i v = _mm_loadu_si128((const __m128i *)(data + i));
            __m128i hit = _mm_or_si128(
                _mm_or_si128(_mm_cmpeq_epi8(v, v_quote), _mm_cmpeq_epi8(v, v_bslash)),
                _mm_cmpeq_epi8(_mm_and_si128(v, v_ctrl_mask), v_zero));
            int mask = _mm_movemask_epi8(hit);
            if (mask != 0) {
#  ifdef _MSC_VER
                unsigned long idx;
                _BitScanForward(&idx, (unsigned long)mask);
                return i + (Py_ssize_t)idx;
#  else
                return i + __builtin_ctz((unsigned int)mask);
#  endif
            }
            i += 16;
        }
    }
    else {
        while (i + 16 <= len) {
            __m128i v = _mm_loadu_si128((const __m128i *)(data + i));
            __m128i hit = _mm_or_si128(_mm_cmpeq_epi8(v, v_quote), _mm_cmpeq_epi8(v, v_bslash));
            int mask = _mm_movemask_epi8(hit);
            if (mask != 0) {
#  ifdef _MSC_VER
                unsigned long idx;
                _BitScanForward(&idx, (unsigned long)mask);
                return i + (Py_ssize_t)idx;
#  else
                return i + __builtin_ctz((unsigned int)mask);
#  endif
            }
            i += 16;
        }
    }
#endif
    if (strict) {
        for (; i < len; i++) {
            Py_UCS1 c = data[i];
            if (c == '"' || c == '\\' || c <= 0x1f) {
                return i;
            }
        }
    }
    else {
        for (; i < len; i++) {
            Py_UCS1 c = data[i];
            if (c == '"' || c == '\\') {
                return i;
            }
        }
    }
    return len;
}

static inline Py_ssize_t
json_find_first_special_scan(const Py_UCS1 *data, Py_ssize_t i, Py_ssize_t len, int strict)
{
    if (len - i >= 16) {
        return json_find_first_special_scan_simd(data, i, len, strict);
    }
    if (strict) {
        for (; i < len; i++) {
            Py_UCS1 c = data[i];
            if (c == '"' || c == '\\' || c <= 0x1f) {
                return i;
            }
        }
    }
    else {
        for (; i < len; i++) {
            Py_UCS1 c = data[i];
            if (c == '"' || c == '\\') {
                return i;
            }
        }
    }
    return len;
}

static inline Py_ssize_t
json_find_first_escape_ascii(const Py_UCS1 *data, Py_ssize_t i, Py_ssize_t len)
{
#if defined(JSON_SIMD_NEON)
    const uint8x16_t v_quote = vdupq_n_u8('"');
    const uint8x16_t v_bslash = vdupq_n_u8('\\');
    const uint8x16_t v_space = vdupq_n_u8(0x20);
    const uint8x16_t v_range = vdupq_n_u8(0x5f); /* (uint8_t)(c - 0x20) >= 0x5f iff c < 0x20 || c >= 0x7f */
    while (i + 16 <= len) {
        uint8x16_t v = vld1q_u8(data + i);
        uint8x16_t out_of_range = vcgeq_u8(vsubq_u8(v, v_space), v_range);
        uint8x16_t hit = vorrq_u8(
            vorrq_u8(vceqq_u8(v, v_quote), vceqq_u8(v, v_bslash)),
            out_of_range);
        uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(hit), 4);
        uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
        if (mask != 0) {
            return i + (__builtin_ctzll(mask) >> 2);
        }
        i += 16;
    }
#elif defined(JSON_SIMD_SSE2)
    const __m128i v_quote = _mm_set1_epi8('"');
    const __m128i v_bslash = _mm_set1_epi8('\\');
    const __m128i v_bias = _mm_set1_epi8(0x60);    /* (int8_t)(c + 0x60) > -34 iff c < 0x20 || c >= 0x7f */
    const __m128i v_limit = _mm_set1_epi8((char)0xde); /* -34 */
    while (i + 16 <= len) {
        __m128i v = _mm_loadu_si128((const __m128i *)(data + i));
        __m128i out_of_range = _mm_cmpgt_epi8(_mm_add_epi8(v, v_bias), v_limit);
        __m128i hit = _mm_or_si128(
            _mm_or_si128(_mm_cmpeq_epi8(v, v_quote), _mm_cmpeq_epi8(v, v_bslash)),
            out_of_range);
        int mask = _mm_movemask_epi8(hit);
        if (mask != 0) {
#  ifdef _MSC_VER
            unsigned long idx;
            _BitScanForward(&idx, (unsigned long)mask);
            return i + (Py_ssize_t)idx;
#  else
            return i + __builtin_ctz((unsigned int)mask);
#  endif
        }
        i += 16;
    }
#endif
    for (; i < len; i++) {
        Py_UCS1 c = data[i];
        if (c < ' ' || c > '~' || c == '"' || c == '\\') {
            return i;
        }
    }
    return len;
}

static inline Py_ssize_t
json_find_first_special_scan_ucs2(const Py_UCS2 *data, Py_ssize_t i, Py_ssize_t len, int strict)
{
#if defined(JSON_SIMD_NEON)
    const uint16x8_t v_quote = vdupq_n_u16('"');
    const uint16x8_t v_bslash = vdupq_n_u16('\\');
    if (strict) {
        const uint16x8_t v_ctrl = vdupq_n_u16(0x20);
        while (i + 8 <= len) {
            uint16x8_t v = vld1q_u16(data + i);
            uint16x8_t hit = vorrq_u16(
                vorrq_u16(vceqq_u16(v, v_quote), vceqq_u16(v, v_bslash)),
                vcltq_u16(v, v_ctrl));
            uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(hit)), 0);
            if (mask != 0) {
                return i + (__builtin_ctzll(mask) >> 3);
            }
            i += 8;
        }
    }
    else {
        while (i + 8 <= len) {
            uint16x8_t v = vld1q_u16(data + i);
            uint16x8_t hit = vorrq_u16(vceqq_u16(v, v_quote), vceqq_u16(v, v_bslash));
            uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(hit)), 0);
            if (mask != 0) {
                return i + (__builtin_ctzll(mask) >> 3);
            }
            i += 8;
        }
    }
#elif defined(JSON_SIMD_SSE2)
    const __m128i v_quote = _mm_set1_epi16('"');
    const __m128i v_bslash = _mm_set1_epi16('\\');
    if (strict) {
        const __m128i v_ctrl_mask = _mm_set1_epi16((short)0xFFE0);
        const __m128i v_zero = _mm_setzero_si128();
        while (i + 8 <= len) {
            __m128i v = _mm_loadu_si128((const __m128i *)(data + i));
            __m128i hit = _mm_or_si128(
                _mm_or_si128(_mm_cmpeq_epi16(v, v_quote), _mm_cmpeq_epi16(v, v_bslash)),
                _mm_cmpeq_epi16(_mm_and_si128(v, v_ctrl_mask), v_zero));
            int mask = _mm_movemask_epi8(hit);
            if (mask != 0) {
#  ifdef _MSC_VER
                unsigned long idx;
                _BitScanForward(&idx, (unsigned long)mask);
                return i + (Py_ssize_t)(idx >> 1);
#  else
                return i + (Py_ssize_t)(__builtin_ctz((unsigned int)mask) >> 1);
#  endif
            }
            i += 8;
        }
    }
    else {
        while (i + 8 <= len) {
            __m128i v = _mm_loadu_si128((const __m128i *)(data + i));
            __m128i hit = _mm_or_si128(_mm_cmpeq_epi16(v, v_quote), _mm_cmpeq_epi16(v, v_bslash));
            int mask = _mm_movemask_epi8(hit);
            if (mask != 0) {
#  ifdef _MSC_VER
                unsigned long idx;
                _BitScanForward(&idx, (unsigned long)mask);
                return i + (Py_ssize_t)(idx >> 1);
#  else
                return i + (Py_ssize_t)(__builtin_ctz((unsigned int)mask) >> 1);
#  endif
            }
            i += 8;
        }
    }
#endif
    if (strict) {
        for (; i < len; i++) {
            Py_UCS2 c = data[i];
            if (c == '"' || c == '\\' || c <= 0x1f) {
                return i;
            }
        }
    }
    else {
        for (; i < len; i++) {
            Py_UCS2 c = data[i];
            if (c == '"' || c == '\\') {
                return i;
            }
        }
    }
    return len;
}


typedef struct _PyScannerObject {
    PyObject_HEAD
    signed char strict;
    PyObject *object_hook;
    PyObject *object_pairs_hook;
    PyObject *parse_float;
    PyObject *parse_int;
    PyObject *parse_constant;
} PyScannerObject;

static PyMemberDef scanner_members[] = {
    {"strict", Py_T_BOOL, offsetof(PyScannerObject, strict), Py_READONLY, "strict"},
    {"object_hook", _Py_T_OBJECT, offsetof(PyScannerObject, object_hook), Py_READONLY, "object_hook"},
    {"object_pairs_hook", _Py_T_OBJECT, offsetof(PyScannerObject, object_pairs_hook), Py_READONLY},
    {"parse_float", _Py_T_OBJECT, offsetof(PyScannerObject, parse_float), Py_READONLY, "parse_float"},
    {"parse_int", _Py_T_OBJECT, offsetof(PyScannerObject, parse_int), Py_READONLY, "parse_int"},
    {"parse_constant", _Py_T_OBJECT, offsetof(PyScannerObject, parse_constant), Py_READONLY, "parse_constant"},
    {NULL}
};

typedef struct _PyEncoderObject {
    PyObject_HEAD
    PyObject *markers;
    PyObject *defaultfn;
    PyObject *encoder;
    PyObject *indent;
    PyObject *key_separator;
    PyObject *item_separator;
    char sort_keys;
    char skipkeys;
    int allow_nan;
    PyCFunction fast_encode;
} PyEncoderObject;

static PyMemberDef encoder_members[] = {
    {"markers", _Py_T_OBJECT, offsetof(PyEncoderObject, markers), Py_READONLY, "markers"},
    {"default", _Py_T_OBJECT, offsetof(PyEncoderObject, defaultfn), Py_READONLY, "default"},
    {"encoder", _Py_T_OBJECT, offsetof(PyEncoderObject, encoder), Py_READONLY, "encoder"},
    {"indent", _Py_T_OBJECT, offsetof(PyEncoderObject, indent), Py_READONLY, "indent"},
    {"key_separator", _Py_T_OBJECT, offsetof(PyEncoderObject, key_separator), Py_READONLY, "key_separator"},
    {"item_separator", _Py_T_OBJECT, offsetof(PyEncoderObject, item_separator), Py_READONLY, "item_separator"},
    {"sort_keys", Py_T_BOOL, offsetof(PyEncoderObject, sort_keys), Py_READONLY, "sort_keys"},
    {"skipkeys", Py_T_BOOL, offsetof(PyEncoderObject, skipkeys), Py_READONLY, "skipkeys"},
    {NULL}
};

#define JSON_FAST_MARKERS_CAP 32

typedef struct {
    PyObject *stack[JSON_FAST_MARKERS_CAP];
    int depth;
    int synced;
} JsonFastMarkers;

static const uint8_t json_esc_ascii_lut[256] = {
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
};

static const uint8_t json_esc_utf8_lut[256] = {
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
};

static inline int
json_writer_reserve(_PyUnicodeWriter *writer, Py_ssize_t need, Py_UCS4 maxchar)
{
    if (writer->kind != 0 && maxchar <= writer->maxchar &&
        need <= writer->size - writer->pos)
    {
        return 0;
    }
    if (writer->pos <= PY_SSIZE_T_MAX - need) {
        Py_ssize_t req = writer->pos + need;
        Py_ssize_t target;
        if (writer->size == 0) {
            target = 64;
        }
        else {
            Py_ssize_t extra = writer->size >> 2;
            target = (writer->size <= PY_SSIZE_T_MAX - extra)
                     ? (writer->size + extra) : req;
        }
        if (target < req) {
            target = req;
        }
        if (target > writer->min_length) {
            writer->min_length = target;
        }
    }
    return _PyUnicodeWriter_Prepare(writer, need, maxchar);
}

static inline void
json_widen_ascii_to_ucs2(Py_UCS2 *dst, const char *s, Py_ssize_t len)
{
    for (Py_ssize_t k = 0; k < len; k++) {
        dst[k] = (Py_UCS2)(unsigned char)s[k];
    }
}

static inline int
json_write_char_fast(_PyUnicodeWriter *writer, char ch)
{
    if (writer->pos < writer->size) {
        if (writer->kind == PyUnicode_1BYTE_KIND) {
            ((Py_UCS1 *)writer->data)[writer->pos++] = (Py_UCS1)ch;
            return 0;
        }
        if (writer->kind == PyUnicode_2BYTE_KIND) {
            ((Py_UCS2 *)writer->data)[writer->pos++] = (Py_UCS2)(unsigned char)ch;
            return 0;
        }
    }
    if (json_writer_reserve(writer, 1, 127) < 0) {
        return -1;
    }
    if (writer->kind == PyUnicode_1BYTE_KIND) {
        ((Py_UCS1 *)writer->data)[writer->pos++] = (Py_UCS1)ch;
        return 0;
    }
    if (writer->kind == PyUnicode_2BYTE_KIND) {
        ((Py_UCS2 *)writer->data)[writer->pos++] = (Py_UCS2)(unsigned char)ch;
        return 0;
    }
    return _PyUnicodeWriter_WriteChar(writer, (Py_UCS4)(unsigned char)ch);
}

static inline int
json_write_ascii_fast(_PyUnicodeWriter *writer, const char *s, Py_ssize_t len)
{
    if (len == 0) {
        return 0;
    }
    if (json_writer_reserve(writer, len, 127) < 0) {
        return -1;
    }
    if (writer->kind == PyUnicode_1BYTE_KIND) {
        Py_UCS1 *dst = (Py_UCS1 *)writer->data + writer->pos;
        if (len == 1) {
            dst[0] = (Py_UCS1)s[0];
        }
        else if (len == 2) {
            dst[0] = (Py_UCS1)s[0];
            dst[1] = (Py_UCS1)s[1];
        }
        else {
            memcpy(dst, s, (size_t)len);
        }
        writer->pos += len;
        return 0;
    }
    if (writer->kind == PyUnicode_2BYTE_KIND) {
        json_widen_ascii_to_ucs2((Py_UCS2 *)writer->data + writer->pos, s, len);
        writer->pos += len;
        return 0;
    }
    return _PyUnicodeWriter_WriteASCIIString(writer, s, len);
}

static inline int
json_write_sep_fast(_PyUnicodeWriter *writer, PyObject *sep)
{
    if (PyUnicode_IS_ASCII(sep)) {
        Py_ssize_t len = PyUnicode_GET_LENGTH(sep);
        if (len == 0) {
            return 0;
        }
        if (json_writer_reserve(writer, len, 127) < 0) {
            return -1;
        }
        if (writer->kind == PyUnicode_1BYTE_KIND) {
            const Py_UCS1 *src = PyUnicode_1BYTE_DATA(sep);
            Py_UCS1 *dst = (Py_UCS1 *)writer->data + writer->pos;
            if (len == 1) {
                dst[0] = src[0];
            }
            else if (len == 2) {
                dst[0] = src[0];
                dst[1] = src[1];
            }
            else {
                memcpy(dst, src, (size_t)len);
            }
            writer->pos += len;
            return 0;
        }
        if (writer->kind == PyUnicode_2BYTE_KIND) {
            const Py_UCS1 *src = PyUnicode_1BYTE_DATA(sep);
            Py_UCS2 *dst = (Py_UCS2 *)writer->data + writer->pos;
            if (len == 1) {
                dst[0] = src[0];
            }
            else if (len == 2) {
                dst[0] = src[0];
                dst[1] = src[1];
            }
            else {
                json_widen_ascii_to_ucs2(dst, (const char *)src, len);
            }
            writer->pos += len;
            return 0;
        }
    }
    return _PyUnicodeWriter_WriteStr(writer, sep);
}

static inline int
json_write_compact_int_1byte(Py_UCS1 *dst, int64_t val)
{
    if ((uint64_t)val < 100ULL) {
        unsigned int u = (unsigned int)val;
        if (u < 10U) {
            dst[0] = (Py_UCS1)('0' + u);
            return 1;
        }
        unsigned int r = u * 2U;
        dst[0] = (Py_UCS1)_py_digits2_lut[r];
        dst[1] = (Py_UCS1)_py_digits2_lut[r + 1];
        return 2;
    }
    return _py_format_int64_ascii(val, (char *)dst);
}

static inline int
json_write_compact_int_fast(_PyUnicodeWriter *writer, PyObject *obj)
{
    int64_t val = (int64_t)_PyLong_CompactValue((const PyLongObject *)obj);
    if (json_writer_reserve(writer, 24, 127) < 0) {
        return -1;
    }
    if (writer->kind == PyUnicode_1BYTE_KIND) {
        int len = json_write_compact_int_1byte(
            (Py_UCS1 *)writer->data + writer->pos, val);
        writer->pos += len;
        return 0;
    }
    char sbuf[24];
    int len = json_write_compact_int_1byte((Py_UCS1 *)sbuf, val);
    if (writer->kind == PyUnicode_2BYTE_KIND) {
        json_widen_ascii_to_ucs2((Py_UCS2 *)writer->data + writer->pos, sbuf, len);
        writer->pos += len;
        return 0;
    }
    return _PyUnicodeWriter_WriteASCIIString(writer, sbuf, len);
}

static inline int
json_write_float_fast(PyEncoderObject *s, _PyUnicodeWriter *writer, PyObject *obj)
{
    double val = PyFloat_AS_DOUBLE(obj);
    if (!Py_IS_FINITE(val)) {
        if (!s->allow_nan) {
            PyErr_Format(
                    PyExc_ValueError,
                    "Out of range float values are not JSON compliant: %R",
                    obj
                    );
            return -1;
        }
        if (val > 0) {
            return json_write_ascii_fast(writer, "Infinity", 8);
        }
        else if (val < 0) {
            return json_write_ascii_fast(writer, "-Infinity", 9);
        }
        else {
            return json_write_ascii_fast(writer, "NaN", 3);
        }
    }
#ifdef _PY_HAVE_FAST_FLOAT
    if (json_writer_reserve(writer, 32, 127) < 0) {
        return -1;
    }
    if (writer->kind == PyUnicode_1BYTE_KIND) {
        int len = _py_schubfach_format_repr(
            val, (char *)((Py_UCS1 *)writer->data + writer->pos));
        writer->pos += len;
        return 0;
    }
    char sbuf[32];
    int len = _py_schubfach_format_repr(val, sbuf);
    if (writer->kind == PyUnicode_2BYTE_KIND) {
        json_widen_ascii_to_ucs2((Py_UCS2 *)writer->data + writer->pos, sbuf, len);
        writer->pos += len;
        return 0;
    }
    return _PyUnicodeWriter_WriteASCIIString(writer, sbuf, len);
#else
    PyObject *encoded = PyFloat_Type.tp_repr(obj);
    if (encoded == NULL)
        return -1;
    int rval = _PyUnicodeWriter_WriteStr(writer, encoded);
    Py_DECREF(encoded);
    return rval;
#endif
}

static int
json_markers_sync(PyEncoderObject *s, JsonFastMarkers *fm)
{
    if (fm->synced) {
        return 0;
    }
    for (int i = 0; i < fm->depth; i++) {
        PyObject *obj = fm->stack[i];
        PyObject *ident = PyLong_FromVoidPtr(obj);
        if (ident == NULL) {
            return -1;
        }
        int err = PyDict_SetItem(s->markers, ident, obj);
        Py_DECREF(ident);
        if (err < 0) {
            return -1;
        }
    }
    fm->synced = 1;
    return 0;
}

static inline Py_ssize_t
json_skip_ws_ucs1(const Py_UCS1 *data, Py_ssize_t idx, Py_ssize_t end_idx)
{
    while (idx <= end_idx) {
        Py_UCS1 c = data[idx];
        if (c > ' ') {
            break;
        }
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t') {
            break;
        }
        idx++;
    }
    return idx;
}

static inline Py_ssize_t
json_skip_ws_ucs2(const Py_UCS2 *data, Py_ssize_t idx, Py_ssize_t end_idx)
{
    while (idx <= end_idx) {
        Py_UCS2 c = data[idx];
        if (c > ' ') {
            break;
        }
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t') {
            break;
        }
        idx++;
    }
    return idx;
}

static int
encoder_listencode_obj(PyEncoderObject *s, _PyUnicodeWriter *writer,
                       PyObject *obj, PyObject *newline_indent,
                       JsonFastMarkers *fm);
static int
encoder_listencode_dict(PyEncoderObject *s, _PyUnicodeWriter *writer,
                        PyObject *dct, PyObject *newline_indent,
                        JsonFastMarkers *fm);
static int
encoder_listencode_list(PyEncoderObject *s, _PyUnicodeWriter *writer,
                        PyObject *seq, PyObject *newline_indent,
                        JsonFastMarkers *fm);

/* Forward decls */

#define JSON_KEY_CACHE_BITS 7
#define JSON_KEY_CACHE_SIZE (1 << JSON_KEY_CACHE_BITS)
#define JSON_KEY_CACHE_MASK (JSON_KEY_CACHE_SIZE - 1)
#define JSON_KEY_CACHE_MAXLEN 32

typedef struct {
    PyObject *keys[JSON_KEY_CACHE_SIZE];
    uint64_t hashes[JSON_KEY_CACHE_SIZE];
} JsonKeyCache;

#define JSON_SHAPE_CACHE_SIZE 8
#define JSON_SHAPE_MAX_KEYS SHARED_KEYS_MAX_SIZE
#define JSON_STAGE_INLINE_CAP 64

typedef struct {
    PyDictKeysObject *keys_obj;
    PyObject *key_ptrs[JSON_SHAPE_MAX_KEYS];
    uint64_t sig;
    uint8_t nkeys;
    uint8_t has_dup;
    uint8_t all_clean_ucs1;
} JsonShapeEntry;

typedef struct {
    JsonShapeEntry entries[JSON_SHAPE_CACHE_SIZE];
    uint8_t count;
    uint8_t next_evict;
    uint8_t obj_depth;
    int8_t last_by_depth[8];
    uint64_t evict_gen;
    struct _dictkeysobject *(*new_frozen_split_keys)(
        PyObject *const *keys, Py_ssize_t n, int *has_dup);
    PyObject *(*new_from_frozen_split_keys)(
        struct _dictkeysobject *keys, PyObject *const *values, Py_ssize_t n);
    void (*keys_decref)(struct _dictkeysobject *keys);
    /* Shared LIFO staging arena for _parse_object_unicode so recursive frames
       hold only a single Py_ssize_t base index instead of 480B of arrays. */
    PyObject **stage_keys;
    PyObject **stage_vals;
    Py_ssize_t stage_top;
    Py_ssize_t stage_cap;
    PyObject *inline_keys[JSON_STAGE_INLINE_CAP];
    PyObject *inline_vals[JSON_STAGE_INLINE_CAP];
} JsonShapeCache;

static inline void
json_shape_cache_init(JsonShapeCache *scache)
{
    scache->count = 0;
    scache->next_evict = 0;
    scache->obj_depth = 0;
    scache->evict_gen = 0;
    memset(scache->last_by_depth, -1, sizeof(scache->last_by_depth));
    scache->stage_keys = scache->inline_keys;
    scache->stage_vals = scache->inline_vals;
    scache->stage_top = 0;
    scache->stage_cap = JSON_STAGE_INLINE_CAP;
    /* Guard against loading this extension into a stock 3.13 interpreter whose
       _PyRuntimeState does not include the appended dict_split_ops field. */
    if (_PyRuntime.debug_offsets.runtime_state.size >=
        offsetof(_PyRuntimeState, dict_split_ops) + sizeof(_PyRuntime.dict_split_ops))
    {
        scache->new_frozen_split_keys = _PyRuntime.dict_split_ops.new_frozen_split_keys;
        scache->new_from_frozen_split_keys = _PyRuntime.dict_split_ops.new_from_frozen_split_keys;
        scache->keys_decref = _PyRuntime.dict_split_ops.keys_decref;
    }
    else {
        scache->new_frozen_split_keys = NULL;
        scache->new_from_frozen_split_keys = NULL;
        scache->keys_decref = NULL;
    }
}

static inline void
json_shape_cache_fini(JsonShapeCache *scache)
{
    for (uint8_t i = 0; i < scache->count; i++) {
        if (scache->entries[i].keys_obj != NULL) {
            scache->keys_decref(scache->entries[i].keys_obj);
            scache->entries[i].keys_obj = NULL;
        }
    }
    scache->count = 0;
    if (scache->stage_keys != scache->inline_keys) {
        PyMem_Free(scache->stage_keys);
        scache->stage_keys = scache->inline_keys;
        scache->stage_vals = scache->inline_vals;
        scache->stage_cap = JSON_STAGE_INLINE_CAP;
    }
    scache->stage_top = 0;
}

static Py_NO_INLINE int
json_stage_grow(JsonShapeCache *scache)
{
    if (scache->stage_cap > PY_SSIZE_T_MAX / 4 / (Py_ssize_t)sizeof(PyObject *)) {
        return -1;
    }
    Py_ssize_t new_cap = scache->stage_cap * 2;
    /* Allocate keys and vals in one contiguous block: [keys[new_cap], vals[new_cap]]. */
    PyObject **new_buf = (PyObject **)PyMem_Malloc(
        (size_t)new_cap * 2U * sizeof(PyObject *));
    if (new_buf == NULL) {
        return -1;
    }
    PyObject **new_keys = new_buf;
    PyObject **new_vals = new_buf + new_cap;
    if (scache->stage_top > 0) {
        memcpy(new_keys, scache->stage_keys, (size_t)scache->stage_top * sizeof(PyObject *));
        memcpy(new_vals, scache->stage_vals, (size_t)scache->stage_top * sizeof(PyObject *));
    }
    if (scache->stage_keys != scache->inline_keys) {
        PyMem_Free(scache->stage_keys);
    }
    scache->stage_keys = new_keys;
    scache->stage_vals = new_vals;
    scache->stage_cap = new_cap;
    return 0;
}

/* Build a dict from n (1 <= n <= JSON_SHAPE_MAX_KEYS) memo-canonical key ptrs
 * and owned value references.  On SUCCESS, consumes/decrefs values[0..n-1].
 * On FAILURE (NULL return), caller retains ownership of values[0..n-1].
 */
static PyObject *
json_build_object_dict(JsonShapeCache *scache,
                       PyObject *const *keys,
                       PyObject **values,
                       Py_ssize_t n,
                       uint64_t sig,
                       uint8_t all_clean_ucs1,
                       int8_t *matched_slot)
{
    *matched_slot = -1;
    if (scache->new_frozen_split_keys != NULL &&
        scache->new_from_frozen_split_keys != NULL &&
        scache->keys_decref != NULL)
    {
        for (uint8_t i = 0; i < scache->count; i++) {
            JsonShapeEntry *e = &scache->entries[i];
            if (e->nkeys == (uint8_t)n && e->sig == sig &&
                memcmp(e->key_ptrs, keys, (size_t)n * sizeof(PyObject *)) == 0)
            {
                if (e->has_dup) {
                    goto combined_fallback;
                }
                if (e->keys_obj == NULL) {
                    int has_dup = 0;
                    PyDictKeysObject *dk = scache->new_frozen_split_keys(
                        keys, n, &has_dup);
                    if (dk == NULL) {
                        if (has_dup) {
                            e->has_dup = 1;
                            e->all_clean_ucs1 = 0;
                            goto combined_fallback;
                        }
                        if (!PyErr_Occurred()) {
                            goto combined_fallback;
                        }
                        return NULL;
                    }
                    e->keys_obj = dk;
                }
                if (all_clean_ucs1) {
                    e->all_clean_ucs1 = 1;
                }
                *matched_slot = (int8_t)i;
                /* Steals values[0..n-1] on success; retains on failure. */
                return scache->new_from_frozen_split_keys(e->keys_obj, values, n);
            }
        }
    }

    /* Cache miss: allocate an exact-presized combined Unicode dict (no
       intermediate resize) and record this key shape for future hits. */
    {
        PyObject *d = _PyDict_FromItems(keys, 1, values, 1, n);
        if (d == NULL) {
            return NULL;
        }
        if (scache->new_frozen_split_keys != NULL &&
            scache->new_from_frozen_split_keys != NULL &&
            scache->keys_decref != NULL)
        {
            uint8_t slot;
            if (scache->count < JSON_SHAPE_CACHE_SIZE) {
                slot = scache->count++;
            }
            else {
                slot = scache->next_evict;
                scache->next_evict = (uint8_t)((slot + 1) & (JSON_SHAPE_CACHE_SIZE - 1));
                scache->evict_gen++;
                if (scache->entries[slot].keys_obj != NULL) {
                    scache->keys_decref(scache->entries[slot].keys_obj);
                }
            }
            JsonShapeEntry *e = &scache->entries[slot];
            e->keys_obj = NULL;
            e->sig = sig;
            e->nkeys = (uint8_t)n;
            e->has_dup = (PyDict_GET_SIZE(d) != n) ? 1 : 0;
            e->all_clean_ucs1 = (all_clean_ucs1 && !e->has_dup) ? 1 : 0;
            memcpy(e->key_ptrs, keys, (size_t)n * sizeof(PyObject *));
            if (!e->has_dup) {
                *matched_slot = (int8_t)slot;
            }
        }
        for (Py_ssize_t i = 0; i < n; i++) {
            Py_DECREF(values[i]);
        }
        return d;
    }

combined_fallback:
    {
        PyObject *d = _PyDict_FromItems(keys, 1, values, 1, n);
        if (d == NULL) {
            return NULL;
        }
        for (Py_ssize_t i = 0; i < n; i++) {
            Py_DECREF(values[i]);
        }
        return d;
    }
}

static PyObject *
scan_once_unicode(PyScannerObject *s, PyObject *memo, JsonKeyCache *kcache,
                  JsonShapeCache *scache,
                  PyObject *pystr, Py_ssize_t idx, Py_ssize_t *next_idx_ptr);

static PyObject *
ascii_escape_unicode(PyObject *pystr);
static PyObject *
py_encode_basestring_ascii(PyObject* Py_UNUSED(self), PyObject *pystr);
static PyObject *
_build_rval_index_tuple(PyObject *rval, Py_ssize_t idx);
static PyObject *
scanner_new(PyTypeObject *type, PyObject *args, PyObject *kwds);
static void
scanner_dealloc(PyObject *self);
static int
scanner_clear(PyScannerObject *self);
static PyObject *
encoder_new(PyTypeObject *type, PyObject *args, PyObject *kwds);
static void
encoder_dealloc(PyObject *self);
static int
encoder_clear(PyEncoderObject *self);
static PyObject *
_encoded_const(PyObject *obj);
static void
raise_errmsg(const char *msg, PyObject *s, Py_ssize_t end);
static PyObject *
encoder_encode_string(PyEncoderObject *s, PyObject *obj);
static PyObject *
encoder_encode_float(PyEncoderObject *s, PyObject *obj);

#define S_CHAR(c) (c >= ' ' && c <= '~' && c != '\\' && c != '"')
#define IS_WHITESPACE(c) (((c) == ' ') || ((c) == '\t') || ((c) == '\n') || ((c) == '\r'))

static Py_ssize_t
ascii_escape_unichar(Py_UCS4 c, unsigned char *output, Py_ssize_t chars)
{
    /* Escape unicode code point c to ASCII escape sequences
    in char *output. output must have at least 12 bytes unused to
    accommodate an escaped surrogate pair "\uXXXX\uXXXX" */
    output[chars++] = '\\';
    switch (c) {
        case '\\': output[chars++] = c; break;
        case '"': output[chars++] = c; break;
        case '\b': output[chars++] = 'b'; break;
        case '\f': output[chars++] = 'f'; break;
        case '\n': output[chars++] = 'n'; break;
        case '\r': output[chars++] = 'r'; break;
        case '\t': output[chars++] = 't'; break;
        default:
            if (c >= 0x10000) {
                /* UTF-16 surrogate pair */
                Py_UCS4 v = Py_UNICODE_HIGH_SURROGATE(c);
                output[chars++] = 'u';
                output[chars++] = Py_hexdigits[(v >> 12) & 0xf];
                output[chars++] = Py_hexdigits[(v >>  8) & 0xf];
                output[chars++] = Py_hexdigits[(v >>  4) & 0xf];
                output[chars++] = Py_hexdigits[(v      ) & 0xf];
                c = Py_UNICODE_LOW_SURROGATE(c);
                output[chars++] = '\\';
            }
            output[chars++] = 'u';
            output[chars++] = Py_hexdigits[(c >> 12) & 0xf];
            output[chars++] = Py_hexdigits[(c >>  8) & 0xf];
            output[chars++] = Py_hexdigits[(c >>  4) & 0xf];
            output[chars++] = Py_hexdigits[(c      ) & 0xf];
    }
    return chars;
}

static PyObject *
ascii_escape_unicode(PyObject *pystr)
{
    /* Take a PyUnicode pystr and return a new ASCII-only escaped PyUnicode */
    Py_ssize_t i;
    Py_ssize_t input_chars;
    Py_ssize_t output_size;
    Py_ssize_t chars;
    PyObject *rval;
    const void *input;
    Py_UCS1 *output;
    int kind;

    input_chars = PyUnicode_GET_LENGTH(pystr);
    input = PyUnicode_DATA(pystr);
    kind = PyUnicode_KIND(pystr);

    if (kind == PyUnicode_1BYTE_KIND) {
        const Py_UCS1 *data = (const Py_UCS1 *)input;
        Py_ssize_t first = json_find_first_escape_ascii(data, 0, input_chars);
        if (first == input_chars) {
            if (input_chars > PY_SSIZE_T_MAX - 2) {
                PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
                return NULL;
            }
            rval = PyUnicode_New(input_chars + 2, 127);
            if (rval == NULL) {
                return NULL;
            }
            output = PyUnicode_1BYTE_DATA(rval);
            output[0] = '"';
            if (input_chars > 0) {
                memcpy(output + 1, data, (size_t)input_chars);
            }
            output[input_chars + 1] = '"';
#ifdef Py_DEBUG
            assert(_PyUnicode_CheckConsistency(rval, 1));
#endif
            return rval;
        }

        if (first > PY_SSIZE_T_MAX - 2) {
            PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
            return NULL;
        }
        output_size = 2 + first;
        i = first;
        while (i < input_chars) {
            Py_UCS1 c = data[i];
            Py_ssize_t d;
            switch (c) {
            case '\\': case '"': case '\b': case '\f':
            case '\n': case '\r': case '\t':
                d = 2; break;
            default:
                d = 6;
            }
            if (output_size > PY_SSIZE_T_MAX - d) {
                PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
                return NULL;
            }
            output_size += d;
            Py_ssize_t next = json_find_first_escape_ascii(data, i + 1, input_chars);
            Py_ssize_t run = next - (i + 1);
            if (output_size > PY_SSIZE_T_MAX - run) {
                PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
                return NULL;
            }
            output_size += run;
            i = next;
        }

        rval = PyUnicode_New(output_size, 127);
        if (rval == NULL) {
            return NULL;
        }
        output = PyUnicode_1BYTE_DATA(rval);
        chars = 0;
        output[chars++] = '"';
        if (first > 0) {
            memcpy(output + chars, data, (size_t)first);
            chars += first;
        }
        i = first;
        while (i < input_chars) {
            chars = ascii_escape_unichar(data[i], output, chars);
            Py_ssize_t next = json_find_first_escape_ascii(data, i + 1, input_chars);
            Py_ssize_t run = next - (i + 1);
            if (run > 0) {
                memcpy(output + chars, data + i + 1, (size_t)run);
                chars += run;
            }
            i = next;
        }
        output[chars++] = '"';
#ifdef Py_DEBUG
        assert(_PyUnicode_CheckConsistency(rval, 1));
#endif
        return rval;
    }

    /* Compute the output size */
    for (i = 0, output_size = 2; i < input_chars; i++) {
        Py_UCS4 c = PyUnicode_READ(kind, input, i);
        Py_ssize_t d;
        if (S_CHAR(c)) {
            d = 1;
        }
        else {
            switch(c) {
            case '\\': case '"': case '\b': case '\f':
            case '\n': case '\r': case '\t':
                d = 2; break;
            default:
                d = c >= 0x10000 ? 12 : 6;
            }
        }
        if (output_size > PY_SSIZE_T_MAX - d) {
            PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
            return NULL;
        }
        output_size += d;
    }

    rval = PyUnicode_New(output_size, 127);
    if (rval == NULL) {
        return NULL;
    }
    output = PyUnicode_1BYTE_DATA(rval);
    chars = 0;
    output[chars++] = '"';
    for (i = 0; i < input_chars; i++) {
        Py_UCS4 c = PyUnicode_READ(kind, input, i);
        if (S_CHAR(c)) {
            output[chars++] = c;
        }
        else {
            chars = ascii_escape_unichar(c, output, chars);
        }
    }
    output[chars++] = '"';
#ifdef Py_DEBUG
    assert(_PyUnicode_CheckConsistency(rval, 1));
#endif
    return rval;
}

static PyObject *
escape_unicode(PyObject *pystr)
{
    /* Take a PyUnicode pystr and return a new escaped PyUnicode */
    Py_ssize_t i;
    Py_ssize_t input_chars;
    Py_ssize_t output_size;
    Py_ssize_t chars;
    PyObject *rval;
    const void *input;
    int kind;
    Py_UCS4 maxchar;

    maxchar = PyUnicode_MAX_CHAR_VALUE(pystr);
    input_chars = PyUnicode_GET_LENGTH(pystr);
    input = PyUnicode_DATA(pystr);
    kind = PyUnicode_KIND(pystr);

    if (kind == PyUnicode_1BYTE_KIND) {
        const Py_UCS1 *data = (const Py_UCS1 *)input;
        Py_ssize_t first = json_find_first_special_scan(data, 0, input_chars, 1);
        if (first == input_chars) {
            if (input_chars > PY_SSIZE_T_MAX - 2) {
                PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
                return NULL;
            }
            rval = PyUnicode_New(input_chars + 2, maxchar);
            if (rval == NULL) {
                return NULL;
            }
            Py_UCS1 *output = PyUnicode_1BYTE_DATA(rval);
            output[0] = '"';
            if (input_chars > 0) {
                memcpy(output + 1, data, (size_t)input_chars);
            }
            output[input_chars + 1] = '"';
#ifdef Py_DEBUG
            assert(_PyUnicode_CheckConsistency(rval, 1));
#endif
            return rval;
        }

        if (first > PY_SSIZE_T_MAX - 2) {
            PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
            return NULL;
        }
        output_size = 2 + first;
        i = first;
        while (i < input_chars) {
            Py_UCS1 c = data[i];
            Py_ssize_t d;
            switch (c) {
            case '\\': case '"': case '\b': case '\f':
            case '\n': case '\r': case '\t':
                d = 2; break;
            default:
                d = 6;
            }
            if (output_size > PY_SSIZE_T_MAX - d) {
                PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
                return NULL;
            }
            output_size += d;
            Py_ssize_t next = json_find_first_special_scan(data, i + 1, input_chars, 1);
            Py_ssize_t run = next - (i + 1);
            if (output_size > PY_SSIZE_T_MAX - run) {
                PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
                return NULL;
            }
            output_size += run;
            i = next;
        }

        rval = PyUnicode_New(output_size, maxchar);
        if (rval == NULL) {
            return NULL;
        }
        Py_UCS1 *output = PyUnicode_1BYTE_DATA(rval);
        chars = 0;
        output[chars++] = '"';
        if (first > 0) {
            memcpy(output + chars, data, (size_t)first);
            chars += first;
        }
        i = first;
        while (i < input_chars) {
            chars = ascii_escape_unichar(data[i], output, chars);
            Py_ssize_t next = json_find_first_special_scan(data, i + 1, input_chars, 1);
            Py_ssize_t run = next - (i + 1);
            if (run > 0) {
                memcpy(output + chars, data + i + 1, (size_t)run);
                chars += run;
            }
            i = next;
        }
        output[chars++] = '"';
#ifdef Py_DEBUG
        assert(_PyUnicode_CheckConsistency(rval, 1));
#endif
        return rval;
    }

    if (kind == PyUnicode_2BYTE_KIND) {
        const Py_UCS2 *data = (const Py_UCS2 *)input;
        Py_ssize_t first = json_find_first_special_scan_ucs2(data, 0, input_chars, 1);
        if (first == input_chars) {
            if (input_chars > PY_SSIZE_T_MAX - 2) {
                PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
                return NULL;
            }
            rval = PyUnicode_New(input_chars + 2, maxchar);
            if (rval == NULL) {
                return NULL;
            }
            Py_UCS2 *output = PyUnicode_2BYTE_DATA(rval);
            output[0] = '"';
            if (input_chars > 0) {
                memcpy(output + 1, data, (size_t)input_chars * sizeof(Py_UCS2));
            }
            output[input_chars + 1] = '"';
#ifdef Py_DEBUG
            assert(_PyUnicode_CheckConsistency(rval, 1));
#endif
            return rval;
        }
    }

    /* Compute the output size */
    for (i = 0, output_size = 2; i < input_chars; i++) {
        Py_UCS4 c = PyUnicode_READ(kind, input, i);
        Py_ssize_t d;
        switch (c) {
        case '\\': case '"': case '\b': case '\f':
        case '\n': case '\r': case '\t':
            d = 2;
            break;
        default:
            if (c <= 0x1f)
                d = 6;
            else
                d = 1;
        }
        if (output_size > PY_SSIZE_T_MAX - d) {
            PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
            return NULL;
        }
        output_size += d;
    }

    rval = PyUnicode_New(output_size, maxchar);
    if (rval == NULL)
        return NULL;

    kind = PyUnicode_KIND(rval);

#define ENCODE_OUTPUT do { \
        chars = 0; \
        output[chars++] = '"'; \
        for (i = 0; i < input_chars; i++) { \
            Py_UCS4 c = PyUnicode_READ(kind, input, i); \
            switch (c) { \
            case '\\': output[chars++] = '\\'; output[chars++] = c; break; \
            case '"':  output[chars++] = '\\'; output[chars++] = c; break; \
            case '\b': output[chars++] = '\\'; output[chars++] = 'b'; break; \
            case '\f': output[chars++] = '\\'; output[chars++] = 'f'; break; \
            case '\n': output[chars++] = '\\'; output[chars++] = 'n'; break; \
            case '\r': output[chars++] = '\\'; output[chars++] = 'r'; break; \
            case '\t': output[chars++] = '\\'; output[chars++] = 't'; break; \
            default: \
                if (c <= 0x1f) { \
                    output[chars++] = '\\'; \
                    output[chars++] = 'u'; \
                    output[chars++] = '0'; \
                    output[chars++] = '0'; \
                    output[chars++] = Py_hexdigits[(c >> 4) & 0xf]; \
                    output[chars++] = Py_hexdigits[(c     ) & 0xf]; \
                } else { \
                    output[chars++] = c; \
                } \
            } \
        } \
        output[chars++] = '"'; \
    } while (0)

    if (kind == PyUnicode_1BYTE_KIND) {
        Py_UCS1 *output = PyUnicode_1BYTE_DATA(rval);
        ENCODE_OUTPUT;
    } else if (kind == PyUnicode_2BYTE_KIND) {
        Py_UCS2 *output = PyUnicode_2BYTE_DATA(rval);
        ENCODE_OUTPUT;
    } else {
        Py_UCS4 *output = PyUnicode_4BYTE_DATA(rval);
        assert(kind == PyUnicode_4BYTE_KIND);
        ENCODE_OUTPUT;
    }
#undef ENCODE_OUTPUT

#ifdef Py_DEBUG
    assert(_PyUnicode_CheckConsistency(rval, 1));
#endif
    return rval;
}

static void
raise_errmsg(const char *msg, PyObject *s, Py_ssize_t end)
{
    /* Use JSONDecodeError exception to raise a nice looking ValueError subclass */
    _Py_DECLARE_STR(json_decoder, "json.decoder");
    PyObject *JSONDecodeError =
         _PyImport_GetModuleAttr(&_Py_STR(json_decoder), &_Py_ID(JSONDecodeError));
    if (JSONDecodeError == NULL) {
        return;
    }

    PyObject *exc;
    exc = PyObject_CallFunction(JSONDecodeError, "zOn", msg, s, end);
    if (exc) {
        PyErr_SetObject(JSONDecodeError, exc);
        Py_DECREF(exc);
    }

    Py_DECREF(JSONDecodeError);
}

static void
raise_stop_iteration(Py_ssize_t idx)
{
    PyObject *value = PyLong_FromSsize_t(idx);
    if (value != NULL) {
        PyErr_SetObject(PyExc_StopIteration, value);
        Py_DECREF(value);
    }
}

static PyObject *
_build_rval_index_tuple(PyObject *rval, Py_ssize_t idx) {
    /* return (rval, idx) tuple, stealing reference to rval */
    PyObject *tpl;
    PyObject *pyidx;
    /*
    steal a reference to rval, returns (rval, idx)
    */
    if (rval == NULL) {
        return NULL;
    }
    pyidx = PyLong_FromSsize_t(idx);
    if (pyidx == NULL) {
        Py_DECREF(rval);
        return NULL;
    }
    tpl = PyTuple_New(2);
    if (tpl == NULL) {
        Py_DECREF(pyidx);
        Py_DECREF(rval);
        return NULL;
    }
    PyTuple_SET_ITEM(tpl, 0, rval);
    PyTuple_SET_ITEM(tpl, 1, pyidx);
    return tpl;
}

static Py_NO_INLINE PyObject *
scanstring_unicode_escaped(PyObject *pystr, Py_ssize_t begin, Py_ssize_t end,
                           Py_ssize_t first_escape, int strict,
                           Py_ssize_t *next_end_ptr)
{
    PyObject *rval = NULL;
    Py_ssize_t len = PyUnicode_GET_LENGTH(pystr);
    const void *buf = PyUnicode_DATA(pystr);
    int kind = PyUnicode_KIND(pystr);

    /* Fast single-pass stack unescape for 1-byte strings with simple escapes
       (no \uXXXX, decoded length <= 256).  Bails cleanly to _PyUnicodeWriter
       on \uXXXX, length overflow, or any error so error offsets match 100%. */
    if (kind == PyUnicode_1BYTE_KIND) {
        const Py_UCS1 *data = (const Py_UCS1 *)buf;
        Py_UCS1 sbuf[256];
        Py_ssize_t out_len = first_escape - end;
        if (out_len <= (Py_ssize_t)sizeof(sbuf)) {
            if (out_len > 0) {
                memcpy(sbuf, data + end, (size_t)out_len);
            }
            Py_ssize_t cur = first_escape;
            while (1) {
                /* data[cur] == '\\' */
                cur++;
                if (cur >= len) {
                    goto writer_fallback;
                }
                Py_UCS1 esc = data[cur++];
                Py_UCS1 decoded;
                switch (esc) {
                    case '"':  decoded = '"';  break;
                    case '\\': decoded = '\\'; break;
                    case '/':  decoded = '/';  break;
                    case 'b':  decoded = '\b'; break;
                    case 'f':  decoded = '\f'; break;
                    case 'n':  decoded = '\n'; break;
                    case 'r':  decoded = '\r'; break;
                    case 't':  decoded = '\t'; break;
                    default:   goto writer_fallback;
                }
                if (out_len >= (Py_ssize_t)sizeof(sbuf)) {
                    goto writer_fallback;
                }
                sbuf[out_len++] = decoded;

                Py_ssize_t nxt = json_find_first_special_scan(data, cur, len, strict);
                if (nxt >= len) {
                    goto writer_fallback;
                }
                Py_UCS1 term = data[nxt];
                if (term != '"' && term != '\\') {
                    goto writer_fallback;
                }
                Py_ssize_t run = nxt - cur;
                if (run > (Py_ssize_t)sizeof(sbuf) - out_len) {
                    goto writer_fallback;
                }
                if (run > 0) {
                    memcpy(sbuf + out_len, data + cur, (size_t)run);
                    out_len += run;
                }
                if (term == '"') {
                    PyObject *ret;
                    if (out_len <= 1) {
                        ret = PyUnicode_FromKindAndData(PyUnicode_1BYTE_KIND, sbuf, out_len);
                    }
                    else if (PyUnicode_IS_ASCII(pystr)) {
                        ret = PyUnicode_New(out_len, 127);
                        if (ret != NULL) {
                            memcpy(PyUnicode_1BYTE_DATA(ret), sbuf, (size_t)out_len);
                        }
                    }
                    else {
                        Py_UCS1 max_c = 0;
                        for (Py_ssize_t k = 0; k < out_len; k++) {
                            max_c |= sbuf[k];
                        }
                        ret = PyUnicode_New(out_len, (max_c < 128) ? 127 : 255);
                        if (ret != NULL) {
                            memcpy(PyUnicode_1BYTE_DATA(ret), sbuf, (size_t)out_len);
                        }
                    }
                    if (ret == NULL) {
                        *next_end_ptr = -1;
                        return NULL;
                    }
                    *next_end_ptr = nxt + 1;
                    return ret;
                }
                cur = nxt;
            }
        }
    }

writer_fallback:;
    Py_ssize_t next = first_escape;
    Py_UCS4 c = '\\';

    _PyUnicodeWriter writer;
    _PyUnicodeWriter_Init(&writer);
    writer.overallocate = 1;

    goto handle_chunk;

    while (1) {
        /* Find the end of the string or the next escape */
        c = 0;
        if (kind == PyUnicode_1BYTE_KIND) {
            const Py_UCS1 *data = (const Py_UCS1 *)buf;
            next = json_find_first_special_scan(data, end, len, strict);
            if (next < len) {
                c = data[next];
                if (c <= 0x1f && strict) {
                    raise_errmsg("Invalid control character at", pystr, next);
                    goto bail;
                }
            }
        }
        else if (kind == PyUnicode_2BYTE_KIND) {
            const Py_UCS2 *data = (const Py_UCS2 *)buf;
            next = json_find_first_special_scan_ucs2(data, end, len, strict);
            if (next < len) {
                c = data[next];
                if (c <= 0x1f && strict) {
                    raise_errmsg("Invalid control character at", pystr, next);
                    goto bail;
                }
            }
        }
        else {
            Py_UCS4 d = 0;
            for (next = end; next < len; next++) {
                d = PyUnicode_READ(kind, buf, next);
                if (d == '"' || d == '\\') {
                    break;
                }
                if (d <= 0x1f && strict) {
                    raise_errmsg("Invalid control character at", pystr, next);
                    goto bail;
                }
            }
            c = d;
        }

        if (c != '"' && c != '\\') {
            raise_errmsg("Unterminated string starting at", pystr, begin);
            goto bail;
        }

    handle_chunk:
        /* Pick up this chunk if it's not zero length */
        if (next != end) {
            if (_PyUnicodeWriter_WriteSubstring(&writer, pystr, end, next) < 0) {
                goto bail;
            }
        }
        next++;
        if (c == '"') {
            end = next;
            break;
        }
        if (next == len) {
            raise_errmsg("Unterminated string starting at", pystr, begin);
            goto bail;
        }
        c = PyUnicode_READ(kind, buf, next);
        if (c != 'u') {
            /* Non-unicode backslash escapes */
            end = next + 1;
            switch (c) {
                case '"': break;
                case '\\': break;
                case '/': break;
                case 'b': c = '\b'; break;
                case 'f': c = '\f'; break;
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                default: c = 0;
            }
            if (c == 0) {
                raise_errmsg("Invalid \\escape", pystr, end - 2);
                goto bail;
            }
        }
        else {
            c = 0;
            next++;
            end = next + 4;
            if (end >= len) {
                raise_errmsg("Invalid \\uXXXX escape", pystr, next - 1);
                goto bail;
            }
            /* Decode 4 hex digits */
            for (; next < end; next++) {
                Py_UCS4 digit = PyUnicode_READ(kind, buf, next);
                c <<= 4;
                switch (digit) {
                    case '0': case '1': case '2': case '3': case '4':
                    case '5': case '6': case '7': case '8': case '9':
                        c |= (digit - '0'); break;
                    case 'a': case 'b': case 'c': case 'd': case 'e':
                    case 'f':
                        c |= (digit - 'a' + 10); break;
                    case 'A': case 'B': case 'C': case 'D': case 'E':
                    case 'F':
                        c |= (digit - 'A' + 10); break;
                    default:
                        raise_errmsg("Invalid \\uXXXX escape", pystr, end - 5);
                        goto bail;
                }
            }
            /* Surrogate pair */
            if (Py_UNICODE_IS_HIGH_SURROGATE(c) && end + 6 < len &&
                PyUnicode_READ(kind, buf, next++) == '\\' &&
                PyUnicode_READ(kind, buf, next++) == 'u') {
                Py_UCS4 c2 = 0;
                end += 6;
                /* Decode 4 hex digits */
                for (; next < end; next++) {
                    Py_UCS4 digit = PyUnicode_READ(kind, buf, next);
                    c2 <<= 4;
                    switch (digit) {
                        case '0': case '1': case '2': case '3': case '4':
                        case '5': case '6': case '7': case '8': case '9':
                            c2 |= (digit - '0'); break;
                        case 'a': case 'b': case 'c': case 'd': case 'e':
                        case 'f':
                            c2 |= (digit - 'a' + 10); break;
                        case 'A': case 'B': case 'C': case 'D': case 'E':
                        case 'F':
                            c2 |= (digit - 'A' + 10); break;
                        default:
                            raise_errmsg("Invalid \\uXXXX escape", pystr, end - 5);
                            goto bail;
                    }
                }
                if (Py_UNICODE_IS_LOW_SURROGATE(c2))
                    c = Py_UNICODE_JOIN_SURROGATES(c, c2);
                else
                    end -= 6;
            }
        }
        if (_PyUnicodeWriter_WriteChar(&writer, c) < 0) {
            goto bail;
        }
    }

    rval = _PyUnicodeWriter_Finish(&writer);
    *next_end_ptr = end;
    return rval;

bail:
    *next_end_ptr = -1;
    _PyUnicodeWriter_Dealloc(&writer);
    return NULL;
}

static PyObject *
scanstring_unicode(PyObject *pystr, Py_ssize_t end, int strict, Py_ssize_t *next_end_ptr)
{
    /* Read the JSON string from PyUnicode pystr.
    end is the index of the first character after the quote.
    if strict is zero then literal control characters are allowed
    *next_end_ptr is a return-by-reference index of the character
        after the end quote

    Return value is a new PyUnicode
    */
    Py_ssize_t len = PyUnicode_GET_LENGTH(pystr);
    const void *buf = PyUnicode_DATA(pystr);
    int kind = PyUnicode_KIND(pystr);
    Py_ssize_t begin = end - 1;
    Py_ssize_t next;
    Py_UCS4 c = 0;

    if (end < 0 || len < end) {
        PyErr_SetString(PyExc_ValueError, "end is out of bounds");
        *next_end_ptr = -1;
        return NULL;
    }

    if (kind == PyUnicode_1BYTE_KIND) {
        const Py_UCS1 *data = (const Py_UCS1 *)buf;
        Py_ssize_t limit = len - end > 32 ? end + 32 : len;
        for (next = end; next < limit; next++) {
            Py_UCS1 ch = data[next];
            if (ch == '"' || ch == '\\') {
                c = ch;
                goto found;
            }
            if (ch <= 0x1f && strict) {
                raise_errmsg("Invalid control character at", pystr, next);
                *next_end_ptr = -1;
                return NULL;
            }
        }
        if (next < len) {
            next = json_find_first_special_scan_simd(data, next, len, strict);
            if (next < len) {
                c = data[next];
                if (c <= 0x1f && strict) {
                    raise_errmsg("Invalid control character at", pystr, next);
                    *next_end_ptr = -1;
                    return NULL;
                }
            }
        }
    }
    else if (kind == PyUnicode_2BYTE_KIND) {
        const Py_UCS2 *data = (const Py_UCS2 *)buf;
        next = json_find_first_special_scan_ucs2(data, end, len, strict);
        if (next < len) {
            c = data[next];
            if (c <= 0x1f && strict) {
                raise_errmsg("Invalid control character at", pystr, next);
                *next_end_ptr = -1;
                return NULL;
            }
        }
    }
    else {
        Py_UCS4 d = 0;
        for (next = end; next < len; next++) {
            d = PyUnicode_READ(kind, buf, next);
            if (d == '"' || d == '\\') {
                break;
            }
            if (d <= 0x1f && strict) {
                raise_errmsg("Invalid control character at", pystr, next);
                *next_end_ptr = -1;
                return NULL;
            }
        }
        c = d;
    }

found:
    if (c == '"') {
        Py_ssize_t slen = next - end;
        PyObject *ret;
        if (PyUnicode_IS_ASCII(pystr) && slen >= 2) {
            ret = PyUnicode_New(slen, 127);
            if (ret != NULL) {
                Py_UCS1 *dst = PyUnicode_1BYTE_DATA(ret);
                const Py_UCS1 *src = (const Py_UCS1 *)buf + end;
                if (slen <= 16) {
                    if (slen >= 8) {
                        memcpy(dst, src, 8);
                        memcpy(dst + slen - 8, src + slen - 8, 8);
                    }
                    else if (slen >= 4) {
                        memcpy(dst, src, 4);
                        memcpy(dst + slen - 4, src + slen - 4, 4);
                    }
                    else {
                        dst[0] = src[0];
                        dst[1] = src[1];
                        dst[slen - 1] = src[slen - 1];
                    }
                }
                else {
                    memcpy(dst, src, (size_t)slen);
                }
            }
        }
        else {
            ret = PyUnicode_Substring(pystr, end, next);
        }
        if (ret == NULL) {
            *next_end_ptr = -1;
            return NULL;
        }
        *next_end_ptr = next + 1;
        return ret;
    }
    if (c == '\\') {
        return scanstring_unicode_escaped(pystr, begin, end, next, strict, next_end_ptr);
    }
    raise_errmsg("Unterminated string starting at", pystr, begin);
    *next_end_ptr = -1;
    return NULL;
}

PyDoc_STRVAR(pydoc_scanstring,
    "scanstring(string, end, strict=True) -> (string, end)\n"
    "\n"
    "Scan the string s for a JSON string. End is the index of the\n"
    "character in s after the quote that started the JSON string.\n"
    "Unescapes all valid JSON string escape sequences and raises ValueError\n"
    "on attempt to decode an invalid string. If strict is False then literal\n"
    "control characters are allowed in the string.\n"
    "\n"
    "Returns a tuple of the decoded string and the index of the character in s\n"
    "after the end quote."
);

static PyObject *
py_scanstring(PyObject* Py_UNUSED(self), PyObject *args)
{
    PyObject *pystr;
    PyObject *rval;
    Py_ssize_t end;
    Py_ssize_t next_end = -1;
    int strict = 1;
    if (!PyArg_ParseTuple(args, "On|p:scanstring", &pystr, &end, &strict)) {
        return NULL;
    }
    if (PyUnicode_Check(pystr)) {
        rval = scanstring_unicode(pystr, end, strict, &next_end);
    }
    else {
        PyErr_Format(PyExc_TypeError,
                     "first argument must be a string, not %.80s",
                     Py_TYPE(pystr)->tp_name);
        return NULL;
    }
    return _build_rval_index_tuple(rval, next_end);
}

PyDoc_STRVAR(pydoc_encode_basestring_ascii,
    "encode_basestring_ascii(string) -> string\n"
    "\n"
    "Return an ASCII-only JSON representation of a Python string"
);

static PyObject *
py_encode_basestring_ascii(PyObject* Py_UNUSED(self), PyObject *pystr)
{
    PyObject *rval;
    /* Return an ASCII-only JSON representation of a Python string */
    /* METH_O */
    if (PyUnicode_Check(pystr)) {
        rval = ascii_escape_unicode(pystr);
    }
    else {
        PyErr_Format(PyExc_TypeError,
                     "first argument must be a string, not %.80s",
                     Py_TYPE(pystr)->tp_name);
        return NULL;
    }
    return rval;
}


PyDoc_STRVAR(pydoc_encode_basestring,
    "encode_basestring(string) -> string\n"
    "\n"
    "Return a JSON representation of a Python string"
);

static PyObject *
py_encode_basestring(PyObject* Py_UNUSED(self), PyObject *pystr)
{
    PyObject *rval;
    /* Return a JSON representation of a Python string */
    /* METH_O */
    if (PyUnicode_Check(pystr)) {
        rval = escape_unicode(pystr);
    }
    else {
        PyErr_Format(PyExc_TypeError,
                     "first argument must be a string, not %.80s",
                     Py_TYPE(pystr)->tp_name);
        return NULL;
    }
    return rval;
}

static void
scanner_dealloc(PyObject *self)
{
    PyTypeObject *tp = Py_TYPE(self);
    /* bpo-31095: UnTrack is needed before calling any callbacks */
    PyObject_GC_UnTrack(self);
    scanner_clear((PyScannerObject *)self);
    tp->tp_free(self);
    Py_DECREF(tp);
}

static int
scanner_traverse(PyScannerObject *self, visitproc visit, void *arg)
{
    Py_VISIT(Py_TYPE(self));
    Py_VISIT(self->object_hook);
    Py_VISIT(self->object_pairs_hook);
    Py_VISIT(self->parse_float);
    Py_VISIT(self->parse_int);
    Py_VISIT(self->parse_constant);
    return 0;
}

static int
scanner_clear(PyScannerObject *self)
{
    Py_CLEAR(self->object_hook);
    Py_CLEAR(self->object_pairs_hook);
    Py_CLEAR(self->parse_float);
    Py_CLEAR(self->parse_int);
    Py_CLEAR(self->parse_constant);
    return 0;
}

static PyObject *
_match_number_unicode(PyScannerObject *s, PyObject *pystr, Py_ssize_t start, Py_ssize_t *next_idx_ptr);

static inline PyObject *
scan_once_ucs1_fast(PyScannerObject *s, PyObject *memo, JsonKeyCache *kcache,
                    JsonShapeCache *scache, PyObject *pystr,
                    const Py_UCS1 *data, Py_ssize_t length,
                    Py_ssize_t idx, Py_ssize_t *next_idx_ptr)
{
    if (idx < length) {
        Py_UCS1 ch = data[idx];
        if (ch == '"') {
            return scanstring_unicode(pystr, idx + 1, s->strict, next_idx_ptr);
        }
        if ((unsigned int)(ch - '0') <= 9U ||
            (ch == '-' && idx + 1 < length && (unsigned int)(data[idx + 1] - '0') <= 9U))
        {
            return _match_number_unicode(s, pystr, idx, next_idx_ptr);
        }
        if (ch == 't' && idx + 3 < length && memcmp(data + idx + 1, "rue", 3) == 0) {
            *next_idx_ptr = idx + 4;
            Py_RETURN_TRUE;
        }
        if (ch == 'f' && idx + 4 < length && memcmp(data + idx + 1, "alse", 4) == 0) {
            *next_idx_ptr = idx + 5;
            Py_RETURN_FALSE;
        }
        if (ch == 'n' && idx + 3 < length && memcmp(data + idx + 1, "ull", 3) == 0) {
            *next_idx_ptr = idx + 4;
            Py_RETURN_NONE;
        }
    }
    return scan_once_unicode(s, memo, kcache, scache, pystr, idx, next_idx_ptr);
}

static inline PyObject *
scan_once_ucs2_fast(PyScannerObject *s, PyObject *memo, JsonKeyCache *kcache,
                    JsonShapeCache *scache, PyObject *pystr,
                    const Py_UCS2 *data, Py_ssize_t length,
                    Py_ssize_t idx, Py_ssize_t *next_idx_ptr)
{
    if (idx < length) {
        Py_UCS2 ch = data[idx];
        if (ch == '"') {
            return scanstring_unicode(pystr, idx + 1, s->strict, next_idx_ptr);
        }
        if ((unsigned int)(ch - '0') <= 9U ||
            (ch == '-' && idx + 1 < length && (unsigned int)(data[idx + 1] - '0') <= 9U))
        {
            return _match_number_unicode(s, pystr, idx, next_idx_ptr);
        }
        if (ch == 't' && idx + 3 < length &&
            data[idx + 1] == 'r' && data[idx + 2] == 'u' && data[idx + 3] == 'e')
        {
            *next_idx_ptr = idx + 4;
            Py_RETURN_TRUE;
        }
        if (ch == 'f' && idx + 4 < length &&
            data[idx + 1] == 'a' && data[idx + 2] == 'l' &&
            data[idx + 3] == 's' && data[idx + 4] == 'e')
        {
            *next_idx_ptr = idx + 5;
            Py_RETURN_FALSE;
        }
        if (ch == 'n' && idx + 3 < length &&
            data[idx + 1] == 'u' && data[idx + 2] == 'l' && data[idx + 3] == 'l')
        {
            *next_idx_ptr = idx + 4;
            Py_RETURN_NONE;
        }
    }
    return scan_once_unicode(s, memo, kcache, scache, pystr, idx, next_idx_ptr);
}

static PyObject *
_parse_object_unicode(PyScannerObject *s, PyObject *memo, JsonKeyCache *kcache,
                      JsonShapeCache *scache,
                      PyObject *pystr, Py_ssize_t idx, Py_ssize_t *next_idx_ptr)
{
    /* Read a JSON object from PyUnicode pystr.
    idx is the index of the first character after the opening curly brace.
    *next_idx_ptr is a return-by-reference index to the first character after
        the closing curly brace.

    Returns a new PyObject (usually a dict, but object_hook can change that)
    */
    const void *str;
    int kind;
    Py_ssize_t length;
    Py_ssize_t end_idx;
    PyObject *val = NULL;
    PyObject *rval = NULL;
    PyObject *key = NULL;
    int has_pairs_hook = (s->object_pairs_hook != Py_None);
    int use_stack = (!has_pairs_hook && s->object_hook == Py_None);
    Py_ssize_t stage_base = scache->stage_top;
    Py_ssize_t stack_n = 0;
    uint64_t shape_sig = 14695981039346656037ULL;
    uint8_t all_clean_ucs1 = 0;
    uint8_t dslot = 0;
    JsonShapeEntry *pred_e = NULL;
    uint64_t pred_gen = 0;
    Py_ssize_t next_idx;
    Py_ssize_t comma_idx;

    str = PyUnicode_DATA(pystr);
    kind = PyUnicode_KIND(pystr);
    length = PyUnicode_GET_LENGTH(pystr);
    end_idx = length - 1;

    if (!use_stack) {
        if (has_pairs_hook)
            rval = PyList_New(0);
        else
            rval = PyDict_New();
        if (rval == NULL)
            return NULL;
    }
    else {
        dslot = scache->obj_depth & 7U;
        scache->obj_depth++;
    }

#define JSON_STAGE_OR_SET(use_key_expr)                                     \
    do {                                                                    \
        PyObject *_uk = (use_key_expr);                                     \
        if (use_stack && rval == NULL) {                                    \
            if (stack_n < JSON_SHAPE_MAX_KEYS &&                            \
                (scache->stage_top < scache->stage_cap ||                   \
                 json_stage_grow(scache) == 0))                             \
            {                                                               \
                Py_ssize_t _slot = scache->stage_top++;                     \
                scache->stage_keys[_slot] = _uk;                            \
                scache->stage_vals[_slot] = val;                            \
                val = NULL;                                                 \
                shape_sig = (shape_sig ^ ((uintptr_t)_uk >> 4))             \
                            * 1099511628211ULL;                             \
                stack_n++;                                                  \
                Py_CLEAR(key);                                              \
            }                                                               \
            else {                                                          \
                rval = _PyDict_FromItems(scache->stage_keys + stage_base, 1,\
                                         scache->stage_vals + stage_base, 1,\
                                         stack_n);                          \
                if (rval == NULL)                                           \
                    goto bail;                                              \
                for (Py_ssize_t _si = 0; _si < stack_n; _si++) {            \
                    Py_DECREF(scache->stage_vals[stage_base + _si]);        \
                }                                                           \
                scache->stage_top = stage_base;                             \
                stack_n = 0;                                                \
                if (PyDict_SetItem(rval, _uk, val) < 0)                     \
                    goto bail;                                              \
                Py_CLEAR(key);                                              \
                Py_CLEAR(val);                                              \
            }                                                               \
        }                                                                   \
        else if (has_pairs_hook) {                                          \
            PyObject *item = PyTuple_Pack(2, _uk, val);                     \
            if (item == NULL)                                               \
                goto bail;                                                  \
            Py_CLEAR(key);                                                  \
            Py_CLEAR(val);                                                  \
            if (PyList_Append(rval, item) == -1) {                          \
                Py_DECREF(item);                                            \
                goto bail;                                                  \
            }                                                               \
            Py_DECREF(item);                                                \
        }                                                                   \
        else {                                                              \
            if (PyDict_SetItem(rval, _uk, val) < 0)                         \
                goto bail;                                                  \
            Py_CLEAR(key);                                                  \
            Py_CLEAR(val);                                                  \
        }                                                                   \
    } while (0)

    if (kind == PyUnicode_1BYTE_KIND) {
        const Py_UCS1 *data = (const Py_UCS1 *)str;
        all_clean_ucs1 = 1;
        if (use_stack) {
            int8_t pidx = scache->last_by_depth[dslot];
            if (pidx >= 0 && (uint8_t)pidx < scache->count) {
                JsonShapeEntry *cand = &scache->entries[pidx];
                if (cand->all_clean_ucs1 && !cand->has_dup) {
                    pred_e = cand;
                    pred_gen = scache->evict_gen;
                }
            }
        }
        idx = json_skip_ws_ucs1(data, idx, end_idx);
        if (idx > end_idx || data[idx] != '}') {
            while (1) {
                PyObject *memokey;
                PyObject *borrowed_key = NULL;

                if (idx > end_idx || data[idx] != '"') {
                    raise_errmsg("Expecting property name enclosed in double quotes", pystr, idx);
                    goto bail;
                }

                if (pred_e != NULL) {
                    if (scache->evict_gen == pred_gen && stack_n < pred_e->nkeys) {
                        PyObject *ek = pred_e->key_ptrs[stack_n];
                        Py_ssize_t elen = PyUnicode_GET_LENGTH(ek);
                        if (idx + 1 + elen <= end_idx &&
                            data[idx + 1 + elen] == '"' &&
                            (elen == 0 || memcmp(data + idx + 1,
                                                 PyUnicode_1BYTE_DATA(ek),
                                                 (size_t)elen) == 0))
                        {
                            borrowed_key = ek;
                            next_idx = idx + 1 + elen + 1;
                        }
                        else {
                            pred_e = NULL;
                        }
                    }
                    else {
                        pred_e = NULL;
                    }
                }

                if (borrowed_key == NULL) {
                    Py_ssize_t kstart = idx + 1;
                    Py_ssize_t klimit = kstart + JSON_KEY_CACHE_MAXLEN;
                    if (klimit > end_idx + 1) {
                        klimit = end_idx + 1;
                    }
                    Py_ssize_t kend = kstart;
                    uint64_t kh = 14695981039346656037ULL;
                    bool clean_short = false;
                    while (kend < klimit) {
                        Py_UCS1 ch = data[kend];
                        if (ch == '"') {
                            clean_short = true;
                            break;
                        }
                        if (ch == '\\' || (ch <= 0x1f && s->strict)) {
                            break;
                        }
                        kh = (kh ^ ch) * 1099511628211ULL;
                        kend++;
                    }

                    if (clean_short) {
                        Py_ssize_t klen = kend - kstart;
                        size_t slot = (size_t)((kh ^ (kh >> 17)) & JSON_KEY_CACHE_MASK);
                        PyObject *cand = kcache->keys[slot];
                        if (cand != NULL && kcache->hashes[slot] == kh &&
                            PyUnicode_KIND(cand) == PyUnicode_1BYTE_KIND &&
                            PyUnicode_GET_LENGTH(cand) == klen &&
                            (klen == 0 || memcmp(PyUnicode_1BYTE_DATA(cand), data + kstart, (size_t)klen) == 0))
                        {
                            borrowed_key = cand;
                            next_idx = kend + 1;
                        }
                        else {
                            key = PyUnicode_Substring(pystr, kstart, kend);
                            if (key == NULL)
                                goto bail;
                            if (PyDict_SetDefaultRef(memo, key, key, &memokey) < 0)
                                goto bail;
                            Py_SETREF(key, memokey);
                            if (PyUnicode_KIND(key) == PyUnicode_1BYTE_KIND) {
                                kcache->keys[slot] = key;
                                kcache->hashes[slot] = kh;
                            }
                            else {
                                all_clean_ucs1 = 0;
                            }
                            next_idx = kend + 1;
                        }
                    }
                    else {
                        all_clean_ucs1 = 0;
                        key = scanstring_unicode(pystr, idx + 1, s->strict, &next_idx);
                        if (key == NULL)
                            goto bail;
                        if (PyDict_SetDefaultRef(memo, key, key, &memokey) < 0) {
                            goto bail;
                        }
                        Py_SETREF(key, memokey);
                    }
                }
                idx = json_skip_ws_ucs1(data, next_idx, end_idx);

                if (idx > end_idx || data[idx] != ':') {
                    raise_errmsg("Expecting ':' delimiter", pystr, idx);
                    goto bail;
                }
                idx = json_skip_ws_ucs1(data, idx + 1, end_idx);

                val = scan_once_ucs1_fast(s, memo, kcache, scache, pystr,
                                          data, length, idx, &next_idx);
                if (val == NULL)
                    goto bail;

                JSON_STAGE_OR_SET(borrowed_key != NULL ? borrowed_key : key);
                idx = json_skip_ws_ucs1(data, next_idx, end_idx);

                if (idx <= end_idx && data[idx] == '}')
                    break;
                if (idx > end_idx || data[idx] != ',') {
                    raise_errmsg("Expecting ',' delimiter", pystr, idx);
                    goto bail;
                }
                comma_idx = idx;
                idx = json_skip_ws_ucs1(data, idx + 1, end_idx);

                if (idx <= end_idx && data[idx] == '}') {
                    raise_errmsg("Illegal trailing comma before end of object", pystr, comma_idx);
                    goto bail;
                }
            }
        }
        goto obj_done;
    }

    if (kind == PyUnicode_2BYTE_KIND) {
        const Py_UCS2 *data = (const Py_UCS2 *)str;
        all_clean_ucs1 = 1;
        if (use_stack) {
            int8_t pidx = scache->last_by_depth[dslot];
            if (pidx >= 0 && (uint8_t)pidx < scache->count) {
                JsonShapeEntry *cand = &scache->entries[pidx];
                if (cand->all_clean_ucs1 && !cand->has_dup) {
                    pred_e = cand;
                    pred_gen = scache->evict_gen;
                }
            }
        }
        idx = json_skip_ws_ucs2(data, idx, end_idx);
        if (idx > end_idx || data[idx] != '}') {
            while (1) {
                PyObject *memokey;
                PyObject *borrowed_key = NULL;

                if (idx > end_idx || data[idx] != '"') {
                    raise_errmsg("Expecting property name enclosed in double quotes", pystr, idx);
                    goto bail;
                }

                if (pred_e != NULL) {
                    if (scache->evict_gen == pred_gen && stack_n < pred_e->nkeys) {
                        PyObject *ek = pred_e->key_ptrs[stack_n];
                        Py_ssize_t elen = PyUnicode_GET_LENGTH(ek);
                        if (idx + 1 + elen <= end_idx && data[idx + 1 + elen] == '"') {
                            int ek_kind = PyUnicode_KIND(ek);
                            if (ek_kind == PyUnicode_2BYTE_KIND) {
                                if (elen == 0 || memcmp(data + idx + 1,
                                                        PyUnicode_2BYTE_DATA(ek),
                                                        (size_t)elen * sizeof(Py_UCS2)) == 0)
                                {
                                    borrowed_key = ek;
                                    next_idx = idx + 1 + elen + 1;
                                }
                            }
                            else if (ek_kind == PyUnicode_1BYTE_KIND) {
                                const Py_UCS1 *edata = PyUnicode_1BYTE_DATA(ek);
                                Py_ssize_t ci = 0;
                                for (; ci < elen; ci++) {
                                    if (edata[ci] != data[idx + 1 + ci]) {
                                        break;
                                    }
                                }
                                if (ci == elen) {
                                    borrowed_key = ek;
                                    next_idx = idx + 1 + elen + 1;
                                }
                            }
                        }
                        if (borrowed_key == NULL) {
                            pred_e = NULL;
                        }
                    }
                    else {
                        pred_e = NULL;
                    }
                }

                if (borrowed_key == NULL) {
                    Py_ssize_t kstart = idx + 1;
                    Py_ssize_t klimit = kstart + JSON_KEY_CACHE_MAXLEN;
                    if (klimit > end_idx + 1) {
                        klimit = end_idx + 1;
                    }
                    Py_ssize_t kend = kstart;
                    uint64_t kh = 14695981039346656037ULL;
                    Py_UCS2 kmax = 0;
                    bool clean_short = false;
                    while (kend < klimit) {
                        Py_UCS2 ch = data[kend];
                        if (ch == '"') {
                            clean_short = true;
                            break;
                        }
                        if (ch == '\\' || (ch <= 0x1f && s->strict)) {
                            break;
                        }
                        kmax |= ch;
                        kh = (kh ^ ch) * 1099511628211ULL;
                        kend++;
                    }

                    if (clean_short) {
                        Py_ssize_t klen = kend - kstart;
                        size_t slot = (size_t)((kh ^ (kh >> 17)) & JSON_KEY_CACHE_MASK);
                        PyObject *cand = kcache->keys[slot];
                        if (cand != NULL && kcache->hashes[slot] == kh &&
                            PyUnicode_GET_LENGTH(cand) == klen)
                        {
                            if (kmax <= 0xFF) {
                                if (PyUnicode_KIND(cand) == PyUnicode_1BYTE_KIND) {
                                    const Py_UCS1 *cdata = PyUnicode_1BYTE_DATA(cand);
                                    Py_ssize_t ci = 0;
                                    for (; ci < klen; ci++) {
                                        if (cdata[ci] != data[kstart + ci]) {
                                            break;
                                        }
                                    }
                                    if (ci == klen) {
                                        borrowed_key = cand;
                                        next_idx = kend + 1;
                                    }
                                }
                            }
                            else if (PyUnicode_KIND(cand) == PyUnicode_2BYTE_KIND &&
                                     memcmp(PyUnicode_2BYTE_DATA(cand), data + kstart,
                                            (size_t)klen * sizeof(Py_UCS2)) == 0)
                            {
                                borrowed_key = cand;
                                next_idx = kend + 1;
                            }
                        }

                        if (borrowed_key == NULL) {
                            if (klen <= 1 && kmax <= 0xFF) {
                                Py_UCS1 ch1 = (klen == 1) ? (Py_UCS1)data[kstart] : 0;
                                key = PyUnicode_FromKindAndData(PyUnicode_1BYTE_KIND, &ch1, klen);
                                if (key == NULL)
                                    goto bail;
                            }
                            else if (kmax <= 0x7F) {
                                key = PyUnicode_New(klen, 127);
                                if (key == NULL)
                                    goto bail;
                                Py_UCS1 *dst = PyUnicode_1BYTE_DATA(key);
                                for (Py_ssize_t ci = 0; ci < klen; ci++) {
                                    dst[ci] = (Py_UCS1)data[kstart + ci];
                                }
                            }
                            else if (kmax <= 0xFF) {
                                key = PyUnicode_New(klen, 255);
                                if (key == NULL)
                                    goto bail;
                                Py_UCS1 *dst = PyUnicode_1BYTE_DATA(key);
                                for (Py_ssize_t ci = 0; ci < klen; ci++) {
                                    dst[ci] = (Py_UCS1)data[kstart + ci];
                                }
                            }
                            else {
                                key = PyUnicode_New(klen, kmax);
                                if (key == NULL)
                                    goto bail;
                                memcpy(PyUnicode_2BYTE_DATA(key), data + kstart,
                                       (size_t)klen * sizeof(Py_UCS2));
                            }
                            if (PyDict_SetDefaultRef(memo, key, key, &memokey) < 0)
                                goto bail;
                            Py_SETREF(key, memokey);
                            if (PyUnicode_KIND(key) != PyUnicode_4BYTE_KIND) {
                                kcache->keys[slot] = key;
                                kcache->hashes[slot] = kh;
                            }
                            else {
                                all_clean_ucs1 = 0;
                            }
                            next_idx = kend + 1;
                        }
                    }
                    else {
                        all_clean_ucs1 = 0;
                        key = scanstring_unicode(pystr, idx + 1, s->strict, &next_idx);
                        if (key == NULL)
                            goto bail;
                        if (PyDict_SetDefaultRef(memo, key, key, &memokey) < 0) {
                            goto bail;
                        }
                        Py_SETREF(key, memokey);
                    }
                }
                idx = json_skip_ws_ucs2(data, next_idx, end_idx);

                if (idx > end_idx || data[idx] != ':') {
                    raise_errmsg("Expecting ':' delimiter", pystr, idx);
                    goto bail;
                }
                idx = json_skip_ws_ucs2(data, idx + 1, end_idx);

                val = scan_once_ucs2_fast(s, memo, kcache, scache, pystr,
                                          data, length, idx, &next_idx);
                if (val == NULL)
                    goto bail;

                JSON_STAGE_OR_SET(borrowed_key != NULL ? borrowed_key : key);
                idx = json_skip_ws_ucs2(data, next_idx, end_idx);

                if (idx <= end_idx && data[idx] == '}')
                    break;
                if (idx > end_idx || data[idx] != ',') {
                    raise_errmsg("Expecting ',' delimiter", pystr, idx);
                    goto bail;
                }
                comma_idx = idx;
                idx = json_skip_ws_ucs2(data, idx + 1, end_idx);

                if (idx <= end_idx && data[idx] == '}') {
                    raise_errmsg("Illegal trailing comma before end of object", pystr, comma_idx);
                    goto bail;
                }
            }
        }
        goto obj_done;
    }

    /* skip whitespace after { */
    while (idx <= end_idx && IS_WHITESPACE(PyUnicode_READ(kind,str, idx))) idx++;

    /* only loop if the object is non-empty */
    if (idx > end_idx || PyUnicode_READ(kind, str, idx) != '}') {
        while (1) {
            PyObject *memokey;

            /* read key */
            if (idx > end_idx || PyUnicode_READ(kind, str, idx) != '"') {
                raise_errmsg("Expecting property name enclosed in double quotes", pystr, idx);
                goto bail;
            }
            key = scanstring_unicode(pystr, idx + 1, s->strict, &next_idx);
            if (key == NULL)
                goto bail;
            if (PyDict_SetDefaultRef(memo, key, key, &memokey) < 0) {
                goto bail;
            }
            Py_SETREF(key, memokey);
            idx = next_idx;

            /* skip whitespace between key and : delimiter, read :, skip whitespace */
            while (idx <= end_idx && IS_WHITESPACE(PyUnicode_READ(kind, str, idx))) idx++;
            if (idx > end_idx || PyUnicode_READ(kind, str, idx) != ':') {
                raise_errmsg("Expecting ':' delimiter", pystr, idx);
                goto bail;
            }
            idx++;
            while (idx <= end_idx && IS_WHITESPACE(PyUnicode_READ(kind, str, idx))) idx++;

            /* read any JSON term */
            val = scan_once_unicode(s, memo, kcache, scache, pystr, idx, &next_idx);
            if (val == NULL)
                goto bail;

            JSON_STAGE_OR_SET(key);
            idx = next_idx;

            /* skip whitespace before } or , */
            while (idx <= end_idx && IS_WHITESPACE(PyUnicode_READ(kind, str, idx))) idx++;

            /* bail if the object is closed or we didn't get the , delimiter */
            if (idx <= end_idx && PyUnicode_READ(kind, str, idx) == '}')
                break;
            if (idx > end_idx || PyUnicode_READ(kind, str, idx) != ',') {
                raise_errmsg("Expecting ',' delimiter", pystr, idx);
                goto bail;
            }
            comma_idx = idx;
            idx++;

            /* skip whitespace after , delimiter */
            while (idx <= end_idx && IS_WHITESPACE(PyUnicode_READ(kind, str, idx))) idx++;

            if (idx <= end_idx && PyUnicode_READ(kind, str, idx) == '}') {
                raise_errmsg("Illegal trailing comma before end of object", pystr, comma_idx);
                goto bail;
            }
        }
    }

#undef JSON_STAGE_OR_SET

obj_done:
    if (use_stack) {
        if (rval == NULL) {
            if (stack_n == 0) {
                rval = PyDict_New();
                if (rval == NULL) {
                    goto bail;
                }
            }
            else if (pred_e != NULL &&
                     scache->evict_gen == pred_gen &&
                     stack_n == pred_e->nkeys &&
                     pred_e->keys_obj != NULL &&
                     scache->new_from_frozen_split_keys != NULL)
            {
                rval = scache->new_from_frozen_split_keys(
                    pred_e->keys_obj, scache->stage_vals + stage_base, stack_n);
                if (rval == NULL) {
                    goto bail;
                }
                scache->stage_top = stage_base;
                stack_n = 0;
            }
            else {
                int8_t matched_slot = -1;
                rval = json_build_object_dict(scache,
                                              scache->stage_keys + stage_base,
                                              scache->stage_vals + stage_base,
                                              stack_n, shape_sig,
                                              all_clean_ucs1, &matched_slot);
                if (rval == NULL) {
                    goto bail;
                }
                if (matched_slot >= 0) {
                    scache->last_by_depth[dslot] = matched_slot;
                }
                scache->stage_top = stage_base;
                stack_n = 0;
            }
        }
        scache->obj_depth--;
    }

    *next_idx_ptr = idx + 1;

    if (has_pairs_hook) {
        val = PyObject_CallOneArg(s->object_pairs_hook, rval);
        Py_DECREF(rval);
        return val;
    }

    /* if object_hook is not None: rval = object_hook(rval) */
    if (s->object_hook != Py_None) {
        val = PyObject_CallOneArg(s->object_hook, rval);
        Py_DECREF(rval);
        return val;
    }
    return rval;
bail:
    if (use_stack) {
        scache->obj_depth--;
    }
    for (Py_ssize_t si = 0; si < stack_n; si++) {
        Py_DECREF(scache->stage_vals[stage_base + si]);
    }
    scache->stage_top = stage_base;
    Py_XDECREF(key);
    Py_XDECREF(val);
    Py_XDECREF(rval);
    return NULL;
}

static PyObject *
_parse_array_unicode(PyScannerObject *s, PyObject *memo, JsonKeyCache *kcache,
                     JsonShapeCache *scache,
                     PyObject *pystr, Py_ssize_t idx, Py_ssize_t *next_idx_ptr) {
    /* Read a JSON array from PyUnicode pystr.
    idx is the index of the first character after the opening brace.
    *next_idx_ptr is a return-by-reference index to the first character after
        the closing brace.

    Returns a new PyList
    */
    const void *str;
    int kind;
    Py_ssize_t end_idx;
    PyObject *val = NULL;
    PyObject *rval = NULL;
    PyObject *stack_items[16];
    Py_ssize_t stack_n = 0;
    Py_ssize_t next_idx;
    Py_ssize_t comma_idx;

    str = PyUnicode_DATA(pystr);
    kind = PyUnicode_KIND(pystr);
    end_idx = PyUnicode_GET_LENGTH(pystr) - 1;

    if (kind == PyUnicode_1BYTE_KIND) {
        const Py_UCS1 *data = (const Py_UCS1 *)str;
        Py_ssize_t length = end_idx + 1;
        idx = json_skip_ws_ucs1(data, idx, end_idx);
        if (idx <= end_idx && data[idx] == ']') {
            *next_idx_ptr = idx + 1;
            return PyList_New(0);
        }
        while (1) {
            val = scan_once_ucs1_fast(s, memo, kcache, scache, pystr,
                                      data, length, idx, &next_idx);
            if (val == NULL)
                goto bail;

            if (rval == NULL) {
                if (stack_n < 16) {
                    stack_items[stack_n++] = val;
                    val = NULL;
                }
                else {
                    rval = PyList_New(16);
                    if (rval == NULL)
                        goto bail;
                    for (Py_ssize_t si = 0; si < 16; si++) {
                        PyList_SET_ITEM(rval, si, stack_items[si]);
                    }
                    stack_n = 0;
                    PyObject *v = val;
                    val = NULL;
                    if (_PyList_AppendTakeRef((PyListObject *)rval, v) < 0)
                        goto bail;
                }
            }
            else {
                PyObject *v = val;
                val = NULL;
                if (_PyList_AppendTakeRef((PyListObject *)rval, v) < 0)
                    goto bail;
            }
            idx = json_skip_ws_ucs1(data, next_idx, end_idx);

            if (idx <= end_idx && data[idx] == ']')
                break;
            if (idx > end_idx || data[idx] != ',') {
                raise_errmsg("Expecting ',' delimiter", pystr, idx);
                goto bail;
            }
            comma_idx = idx;
            idx = json_skip_ws_ucs1(data, idx + 1, end_idx);

            if (idx <= end_idx && data[idx] == ']') {
                raise_errmsg("Illegal trailing comma before end of array", pystr, comma_idx);
                goto bail;
            }
        }
        if (idx > end_idx || data[idx] != ']') {
            raise_errmsg("Expecting value", pystr, end_idx);
            goto bail;
        }
        if (rval == NULL) {
            rval = PyList_New(stack_n);
            if (rval == NULL)
                goto bail;
            for (Py_ssize_t si = 0; si < stack_n; si++) {
                PyList_SET_ITEM(rval, si, stack_items[si]);
            }
            stack_n = 0;
        }
        *next_idx_ptr = idx + 1;
        return rval;
    }

    if (kind == PyUnicode_2BYTE_KIND) {
        const Py_UCS2 *data = (const Py_UCS2 *)str;
        Py_ssize_t length = end_idx + 1;
        idx = json_skip_ws_ucs2(data, idx, end_idx);
        if (idx <= end_idx && data[idx] == ']') {
            *next_idx_ptr = idx + 1;
            return PyList_New(0);
        }
        while (1) {
            val = scan_once_ucs2_fast(s, memo, kcache, scache, pystr,
                                      data, length, idx, &next_idx);
            if (val == NULL)
                goto bail;

            if (rval == NULL) {
                if (stack_n < 16) {
                    stack_items[stack_n++] = val;
                    val = NULL;
                }
                else {
                    rval = PyList_New(16);
                    if (rval == NULL)
                        goto bail;
                    for (Py_ssize_t si = 0; si < 16; si++) {
                        PyList_SET_ITEM(rval, si, stack_items[si]);
                    }
                    stack_n = 0;
                    PyObject *v = val;
                    val = NULL;
                    if (_PyList_AppendTakeRef((PyListObject *)rval, v) < 0)
                        goto bail;
                }
            }
            else {
                PyObject *v = val;
                val = NULL;
                if (_PyList_AppendTakeRef((PyListObject *)rval, v) < 0)
                    goto bail;
            }
            idx = json_skip_ws_ucs2(data, next_idx, end_idx);

            if (idx <= end_idx && data[idx] == ']')
                break;
            if (idx > end_idx || data[idx] != ',') {
                raise_errmsg("Expecting ',' delimiter", pystr, idx);
                goto bail;
            }
            comma_idx = idx;
            idx = json_skip_ws_ucs2(data, idx + 1, end_idx);

            if (idx <= end_idx && data[idx] == ']') {
                raise_errmsg("Illegal trailing comma before end of array", pystr, comma_idx);
                goto bail;
            }
        }
        if (idx > end_idx || data[idx] != ']') {
            raise_errmsg("Expecting value", pystr, end_idx);
            goto bail;
        }
        if (rval == NULL) {
            rval = PyList_New(stack_n);
            if (rval == NULL)
                goto bail;
            for (Py_ssize_t si = 0; si < stack_n; si++) {
                PyList_SET_ITEM(rval, si, stack_items[si]);
            }
            stack_n = 0;
        }
        *next_idx_ptr = idx + 1;
        return rval;
    }

    rval = PyList_New(0);
    if (rval == NULL)
        return NULL;

    /* skip whitespace after [ */
    while (idx <= end_idx && IS_WHITESPACE(PyUnicode_READ(kind, str, idx))) idx++;

    /* only loop if the array is non-empty */
    if (idx > end_idx || PyUnicode_READ(kind, str, idx) != ']') {
        while (1) {

            /* read any JSON term  */
            val = scan_once_unicode(s, memo, kcache, scache, pystr, idx, &next_idx);
            if (val == NULL)
                goto bail;

            if (PyList_Append(rval, val) == -1)
                goto bail;

            Py_CLEAR(val);
            idx = next_idx;

            /* skip whitespace between term and , */
            while (idx <= end_idx && IS_WHITESPACE(PyUnicode_READ(kind, str, idx))) idx++;

            /* bail if the array is closed or we didn't get the , delimiter */
            if (idx <= end_idx && PyUnicode_READ(kind, str, idx) == ']')
                break;
            if (idx > end_idx || PyUnicode_READ(kind, str, idx) != ',') {
                raise_errmsg("Expecting ',' delimiter", pystr, idx);
                goto bail;
            }
            comma_idx = idx;
            idx++;

            /* skip whitespace after , */
            while (idx <= end_idx && IS_WHITESPACE(PyUnicode_READ(kind, str, idx))) idx++;

            if (idx <= end_idx && PyUnicode_READ(kind, str, idx) == ']') {
                raise_errmsg("Illegal trailing comma before end of array", pystr, comma_idx);
                goto bail;
            }
        }
    }

    /* verify that idx < end_idx, PyUnicode_READ(kind, str, idx) should be ']' */
    if (idx > end_idx || PyUnicode_READ(kind, str, idx) != ']') {
        raise_errmsg("Expecting value", pystr, end_idx);
        goto bail;
    }
    *next_idx_ptr = idx + 1;
    return rval;
bail:
    for (Py_ssize_t si = 0; si < stack_n; si++) {
        Py_DECREF(stack_items[si]);
    }
    Py_XDECREF(val);
    Py_XDECREF(rval);
    return NULL;
}

static PyObject *
_parse_constant(PyScannerObject *s, const char *constant, Py_ssize_t idx, Py_ssize_t *next_idx_ptr) {
    /* Read a JSON constant.
    constant is the constant string that was found
        ("NaN", "Infinity", "-Infinity").
    idx is the index of the first character of the constant
    *next_idx_ptr is a return-by-reference index to the first character after
        the constant.

    Returns the result of parse_constant
    */
    PyObject *cstr;
    PyObject *rval;
    /* constant is "NaN", "Infinity", or "-Infinity" */
    cstr = PyUnicode_InternFromString(constant);
    if (cstr == NULL)
        return NULL;

    /* rval = parse_constant(constant) */
    rval = PyObject_CallOneArg(s->parse_constant, cstr);
    idx += PyUnicode_GET_LENGTH(cstr);
    Py_DECREF(cstr);
    *next_idx_ptr = idx;
    return rval;
}

static PyObject *
_match_number_unicode(PyScannerObject *s, PyObject *pystr, Py_ssize_t start, Py_ssize_t *next_idx_ptr) {
    /* Read a JSON number from PyUnicode pystr.
    idx is the index of the first character of the number
    *next_idx_ptr is a return-by-reference index to the first character after
        the number.

    Returns a new PyObject representation of that number:
        PyLong, or PyFloat.
        May return other types if parse_int or parse_float are set
    */
    const void *str;
    int kind;
    Py_ssize_t end_idx;
    Py_ssize_t idx = start;
    int is_float = 0;
    PyObject *rval;
    PyObject *numstr = NULL;
    PyObject *custom_func;

    str = PyUnicode_DATA(pystr);
    kind = PyUnicode_KIND(pystr);
    end_idx = PyUnicode_GET_LENGTH(pystr) - 1;

    if (kind == PyUnicode_1BYTE_KIND) {
        const Py_UCS1 *data = (const Py_UCS1 *)str;
        bool neg = false;
        uint64_t sig = 0;
        int sig_digits = 0;
        bool too_many_sig = false;
        int64_t exp10 = 0;

        if (data[idx] == '-') {
            neg = true;
            idx++;
            if (idx > end_idx) {
                raise_stop_iteration(start);
                return NULL;
            }
        }

        if (data[idx] >= '1' && data[idx] <= '9') {
            sig = (uint64_t)(data[idx] - '0');
            sig_digits = 1;
            idx++;
            while (idx <= end_idx && (unsigned int)(data[idx] - '0') <= 9U) {
                if (sig_digits < 19) {
                    sig = sig * 10ULL + (uint64_t)(data[idx] - '0');
                    sig_digits++;
                }
                else {
                    too_many_sig = true;
                }
                idx++;
            }
        }
        else if (data[idx] == '0') {
            idx++;
        }
        else {
            raise_stop_iteration(start);
            return NULL;
        }

        if (idx < end_idx && data[idx] == '.' &&
            (unsigned int)(data[idx + 1] - '0') <= 9U)
        {
            is_float = 1;
            idx++;
            while (idx <= end_idx && (unsigned int)(data[idx] - '0') <= 9U) {
                unsigned int d = (unsigned int)(data[idx] - '0');
                if (sig_digits == 0) {
                    if (d != 0U) {
                        sig = d;
                        sig_digits = 1;
                    }
                    exp10--;
                    if (exp10 < -1000000LL) {
                        too_many_sig = true;
                    }
                }
                else if (sig_digits < 19) {
                    sig = sig * 10ULL + d;
                    sig_digits++;
                    exp10--;
                }
                else {
                    too_many_sig = true;
                }
                idx++;
            }
        }

        if (idx < end_idx && (data[idx] == 'e' || data[idx] == 'E')) {
            Py_ssize_t e_start = idx;
            idx++;
            bool eneg = false;
            if (idx < end_idx && (data[idx] == '-' || data[idx] == '+')) {
                eneg = (data[idx] == '-');
                idx++;
            }
            Py_ssize_t edig_start = idx;
            int64_t eval = 0;
            while (idx <= end_idx && (unsigned int)(data[idx] - '0') <= 9U) {
                if (eval < 1000000LL) {
                    eval = eval * 10LL + (data[idx] - '0');
                }
                else {
                    too_many_sig = true;
                }
                idx++;
            }
            if (idx > edig_start) {
                is_float = 1;
                exp10 += eneg ? -eval : eval;
            }
            else {
                idx = e_start;
            }
        }

        if (is_float && s->parse_float != (PyObject *)&PyFloat_Type)
            custom_func = s->parse_float;
        else if (!is_float && s->parse_int != (PyObject *)&PyLong_Type)
            custom_func = s->parse_int;
        else
            custom_func = NULL;

        if (custom_func == NULL) {
            if (!is_float) {
                if (!too_many_sig && sig_digits <= 18) {
                    int64_t iv = neg ? -(int64_t)sig : (int64_t)sig;
                    *next_idx_ptr = idx;
                    if (_PY_IS_SMALL_INT(iv)) {
                        return Py_NewRef((PyObject *)&_PyLong_SMALL_INTS[_PY_NSMALLNEGINTS + iv]);
                    }
                    return PyLong_FromLongLong(iv);
                }
                Py_ssize_t n = idx - start;
                if (n < 128) {
                    char sbuf[128];
                    memcpy(sbuf, data + start, (size_t)n);
                    sbuf[n] = '\0';
                    rval = PyLong_FromString(sbuf, NULL, 10);
                    *next_idx_ptr = idx;
                    return rval;
                }
            }
            else {
#ifdef _PY_HAVE_FAST_FLOAT
                double dval;
                if (!too_many_sig && _py_el_compute_double(sig, exp10, neg, &dval)) {
                    *next_idx_ptr = idx;
                    return PyFloat_FromDouble(dval);
                }
#endif
                Py_ssize_t n = idx - start;
                if (n < 128) {
                    char sbuf[128];
                    memcpy(sbuf, data + start, (size_t)n);
                    sbuf[n] = '\0';
                    double dval = PyOS_string_to_double(sbuf, NULL, NULL);
                    if (dval == -1.0 && PyErr_Occurred()) {
                        return NULL;
                    }
                    *next_idx_ptr = idx;
                    return PyFloat_FromDouble(dval);
                }
            }
        }
        else {
            numstr = PyUnicode_FromKindAndData(kind,
                                               (const char *)data + start,
                                               idx - start);
            if (numstr == NULL)
                return NULL;
            rval = PyObject_CallOneArg(custom_func, numstr);
            Py_DECREF(numstr);
            *next_idx_ptr = idx;
            return rval;
        }

        /* Long (>= 128 chars) fallback */
        {
            Py_ssize_t n = idx - start;
            numstr = PyBytes_FromStringAndSize((const char *)data + start, n);
            if (numstr == NULL)
                return NULL;
            if (is_float)
                rval = PyFloat_FromString(numstr);
            else
                rval = PyLong_FromString(PyBytes_AS_STRING(numstr), NULL, 10);
            Py_DECREF(numstr);
            *next_idx_ptr = idx;
            return rval;
        }
    }

    if (kind == PyUnicode_2BYTE_KIND) {
        const Py_UCS2 *data = (const Py_UCS2 *)str;
        bool neg = false;
        uint64_t sig = 0;
        int sig_digits = 0;
        bool too_many_sig = false;
        int64_t exp10 = 0;

        if (data[idx] == '-') {
            neg = true;
            idx++;
            if (idx > end_idx) {
                raise_stop_iteration(start);
                return NULL;
            }
        }

        if (data[idx] >= '1' && data[idx] <= '9') {
            sig = (uint64_t)(data[idx] - '0');
            sig_digits = 1;
            idx++;
            while (idx <= end_idx && ((unsigned int)data[idx] - (unsigned int)'0') <= 9U) {
                if (sig_digits < 19) {
                    sig = sig * 10ULL + (uint64_t)(data[idx] - '0');
                    sig_digits++;
                }
                else {
                    too_many_sig = true;
                }
                idx++;
            }
        }
        else if (data[idx] == '0') {
            idx++;
        }
        else {
            raise_stop_iteration(start);
            return NULL;
        }

        if (idx < end_idx && data[idx] == '.' &&
            ((unsigned int)data[idx + 1] - (unsigned int)'0') <= 9U)
        {
            is_float = 1;
            idx++;
            while (idx <= end_idx && ((unsigned int)data[idx] - (unsigned int)'0') <= 9U) {
                unsigned int d = (unsigned int)(data[idx] - '0');
                if (sig_digits == 0) {
                    if (d != 0U) {
                        sig = d;
                        sig_digits = 1;
                    }
                    exp10--;
                    if (exp10 < -1000000LL) {
                        too_many_sig = true;
                    }
                }
                else if (sig_digits < 19) {
                    sig = sig * 10ULL + d;
                    sig_digits++;
                    exp10--;
                }
                else {
                    too_many_sig = true;
                }
                idx++;
            }
        }

        if (idx < end_idx && (data[idx] == 'e' || data[idx] == 'E')) {
            Py_ssize_t e_start = idx;
            idx++;
            bool eneg = false;
            if (idx < end_idx && (data[idx] == '-' || data[idx] == '+')) {
                eneg = (data[idx] == '-');
                idx++;
            }
            Py_ssize_t edig_start = idx;
            int64_t eval = 0;
            while (idx <= end_idx && ((unsigned int)data[idx] - (unsigned int)'0') <= 9U) {
                if (eval < 1000000LL) {
                    eval = eval * 10LL + (data[idx] - '0');
                }
                else {
                    too_many_sig = true;
                }
                idx++;
            }
            if (idx > edig_start) {
                is_float = 1;
                exp10 += eneg ? -eval : eval;
            }
            else {
                idx = e_start;
            }
        }

        if (is_float && s->parse_float != (PyObject *)&PyFloat_Type)
            custom_func = s->parse_float;
        else if (!is_float && s->parse_int != (PyObject *)&PyLong_Type)
            custom_func = s->parse_int;
        else
            custom_func = NULL;

        if (custom_func == NULL) {
            if (!is_float) {
                if (!too_many_sig && sig_digits <= 18) {
                    int64_t iv = neg ? -(int64_t)sig : (int64_t)sig;
                    *next_idx_ptr = idx;
                    if (_PY_IS_SMALL_INT(iv)) {
                        return Py_NewRef((PyObject *)&_PyLong_SMALL_INTS[_PY_NSMALLNEGINTS + iv]);
                    }
                    return PyLong_FromLongLong(iv);
                }
                Py_ssize_t n = idx - start;
                if (n < 128) {
                    char sbuf[128];
                    for (Py_ssize_t ni = 0; ni < n; ni++) {
                        sbuf[ni] = (char)data[start + ni];
                    }
                    sbuf[n] = '\0';
                    rval = PyLong_FromString(sbuf, NULL, 10);
                    *next_idx_ptr = idx;
                    return rval;
                }
            }
            else {
#ifdef _PY_HAVE_FAST_FLOAT
                double dval;
                if (!too_many_sig && _py_el_compute_double(sig, exp10, neg, &dval)) {
                    *next_idx_ptr = idx;
                    return PyFloat_FromDouble(dval);
                }
#endif
                Py_ssize_t n = idx - start;
                if (n < 128) {
                    char sbuf[128];
                    for (Py_ssize_t ni = 0; ni < n; ni++) {
                        sbuf[ni] = (char)data[start + ni];
                    }
                    sbuf[n] = '\0';
                    double dval = PyOS_string_to_double(sbuf, NULL, NULL);
                    if (dval == -1.0 && PyErr_Occurred()) {
                        return NULL;
                    }
                    *next_idx_ptr = idx;
                    return PyFloat_FromDouble(dval);
                }
            }
        }
        else {
            numstr = PyUnicode_FromKindAndData(PyUnicode_2BYTE_KIND,
                                               data + start,
                                               idx - start);
            if (numstr == NULL)
                return NULL;
            rval = PyObject_CallOneArg(custom_func, numstr);
            Py_DECREF(numstr);
            *next_idx_ptr = idx;
            return rval;
        }

        /* Long (>= 128 chars) fallback */
        {
            Py_ssize_t n = idx - start;
            numstr = PyBytes_FromStringAndSize(NULL, n);
            if (numstr == NULL)
                return NULL;
            char *buf = PyBytes_AS_STRING(numstr);
            for (Py_ssize_t ni = 0; ni < n; ni++) {
                buf[ni] = (char)data[start + ni];
            }
            if (is_float)
                rval = PyFloat_FromString(numstr);
            else
                rval = PyLong_FromString(buf, NULL, 10);
            Py_DECREF(numstr);
            *next_idx_ptr = idx;
            return rval;
        }
    }

    /* read a sign if it's there, make sure it's not the end of the string */
    if (PyUnicode_READ(kind, str, idx) == '-') {
        idx++;
        if (idx > end_idx) {
            raise_stop_iteration(start);
            return NULL;
        }
    }

    /* read as many integer digits as we find as long as it doesn't start with 0 */
    if (PyUnicode_READ(kind, str, idx) >= '1' && PyUnicode_READ(kind, str, idx) <= '9') {
        idx++;
        while (idx <= end_idx && PyUnicode_READ(kind, str, idx) >= '0' && PyUnicode_READ(kind, str, idx) <= '9') idx++;
    }
    /* if it starts with 0 we only expect one integer digit */
    else if (PyUnicode_READ(kind, str, idx) == '0') {
        idx++;
    }
    /* no integer digits, error */
    else {
        raise_stop_iteration(start);
        return NULL;
    }

    /* if the next char is '.' followed by a digit then read all float digits */
    if (idx < end_idx && PyUnicode_READ(kind, str, idx) == '.' && PyUnicode_READ(kind, str, idx + 1) >= '0' && PyUnicode_READ(kind, str, idx + 1) <= '9') {
        is_float = 1;
        idx += 2;
        while (idx <= end_idx && PyUnicode_READ(kind, str, idx) >= '0' && PyUnicode_READ(kind, str, idx) <= '9') idx++;
    }

    /* if the next char is 'e' or 'E' then maybe read the exponent (or backtrack) */
    if (idx < end_idx && (PyUnicode_READ(kind, str, idx) == 'e' || PyUnicode_READ(kind, str, idx) == 'E')) {
        Py_ssize_t e_start = idx;
        idx++;

        /* read an exponent sign if present */
        if (idx < end_idx && (PyUnicode_READ(kind, str, idx) == '-' || PyUnicode_READ(kind, str, idx) == '+')) idx++;

        /* read all digits */
        while (idx <= end_idx && PyUnicode_READ(kind, str, idx) >= '0' && PyUnicode_READ(kind, str, idx) <= '9') idx++;

        /* if we got a digit, then parse as float. if not, backtrack */
        if (PyUnicode_READ(kind, str, idx - 1) >= '0' && PyUnicode_READ(kind, str, idx - 1) <= '9') {
            is_float = 1;
        }
        else {
            idx = e_start;
        }
    }

    if (is_float && s->parse_float != (PyObject *)&PyFloat_Type)
        custom_func = s->parse_float;
    else if (!is_float && s->parse_int != (PyObject *) &PyLong_Type)
        custom_func = s->parse_int;
    else
        custom_func = NULL;

    if (custom_func) {
        /* copy the section we determined to be a number */
        numstr = PyUnicode_FromKindAndData(kind,
                                           (char*)str + kind * start,
                                           idx - start);
        if (numstr == NULL)
            return NULL;
        rval = PyObject_CallOneArg(custom_func, numstr);
    }
    else {
        Py_ssize_t i, n;
        char *buf;
        /* Straight conversion to ASCII, to avoid costly conversion of
           decimal unicode digits (which cannot appear here) */
        n = idx - start;
        numstr = PyBytes_FromStringAndSize(NULL, n);
        if (numstr == NULL)
            return NULL;
        buf = PyBytes_AS_STRING(numstr);
        for (i = 0; i < n; i++) {
            buf[i] = (char) PyUnicode_READ(kind, str, i + start);
        }
        if (is_float)
            rval = PyFloat_FromString(numstr);
        else
            rval = PyLong_FromString(buf, NULL, 10);
    }
    Py_DECREF(numstr);
    *next_idx_ptr = idx;
    return rval;
}

static PyObject *
scan_once_unicode(PyScannerObject *s, PyObject *memo, JsonKeyCache *kcache,
                  JsonShapeCache *scache,
                  PyObject *pystr, Py_ssize_t idx, Py_ssize_t *next_idx_ptr)
{
    /* Read one JSON term (of any kind) from PyUnicode pystr.
    idx is the index of the first character of the term
    *next_idx_ptr is a return-by-reference index to the first character after
        the number.

    Returns a new PyObject representation of the term.
    */
    PyObject *res;
    const void *str;
    int kind;
    Py_ssize_t length;

    str = PyUnicode_DATA(pystr);
    kind = PyUnicode_KIND(pystr);
    length = PyUnicode_GET_LENGTH(pystr);

    if (idx < 0) {
        PyErr_SetString(PyExc_ValueError, "idx cannot be negative");
        return NULL;
    }
    if (idx >= length) {
        raise_stop_iteration(idx);
        return NULL;
    }

    if (kind == PyUnicode_1BYTE_KIND) {
        const Py_UCS1 *data = (const Py_UCS1 *)str;
        switch (data[idx]) {
            case '"':
                return scanstring_unicode(pystr, idx + 1, s->strict, next_idx_ptr);
            case '{':
                if (_Py_EnterRecursiveCall(" while decoding a JSON object "
                                           "from a unicode string"))
                    return NULL;
                res = _parse_object_unicode(s, memo, kcache, scache, pystr, idx + 1, next_idx_ptr);
                _Py_LeaveRecursiveCall();
                return res;
            case '[':
                if (_Py_EnterRecursiveCall(" while decoding a JSON array "
                                           "from a unicode string"))
                    return NULL;
                res = _parse_array_unicode(s, memo, kcache, scache, pystr, idx + 1, next_idx_ptr);
                _Py_LeaveRecursiveCall();
                return res;
            case 'n':
                if (idx + 3 < length && memcmp(data + idx + 1, "ull", 3) == 0) {
                    *next_idx_ptr = idx + 4;
                    Py_RETURN_NONE;
                }
                break;
            case 't':
                if (idx + 3 < length && memcmp(data + idx + 1, "rue", 3) == 0) {
                    *next_idx_ptr = idx + 4;
                    Py_RETURN_TRUE;
                }
                break;
            case 'f':
                if (idx + 4 < length && memcmp(data + idx + 1, "alse", 4) == 0) {
                    *next_idx_ptr = idx + 5;
                    Py_RETURN_FALSE;
                }
                break;
            case 'N':
                if (idx + 2 < length && data[idx + 1] == 'a' && data[idx + 2] == 'N') {
                    return _parse_constant(s, "NaN", idx, next_idx_ptr);
                }
                break;
            case 'I':
                if (idx + 7 < length && memcmp(data + idx + 1, "nfinity", 7) == 0) {
                    return _parse_constant(s, "Infinity", idx, next_idx_ptr);
                }
                break;
            case '-':
                if (idx + 8 < length && memcmp(data + idx + 1, "Infinity", 8) == 0) {
                    return _parse_constant(s, "-Infinity", idx, next_idx_ptr);
                }
                break;
        }
        return _match_number_unicode(s, pystr, idx, next_idx_ptr);
    }

    if (kind == PyUnicode_2BYTE_KIND) {
        const Py_UCS2 *data = (const Py_UCS2 *)str;
        switch (data[idx]) {
            case '"':
                return scanstring_unicode(pystr, idx + 1, s->strict, next_idx_ptr);
            case '{':
                if (_Py_EnterRecursiveCall(" while decoding a JSON object "
                                           "from a unicode string"))
                    return NULL;
                res = _parse_object_unicode(s, memo, kcache, scache, pystr, idx + 1, next_idx_ptr);
                _Py_LeaveRecursiveCall();
                return res;
            case '[':
                if (_Py_EnterRecursiveCall(" while decoding a JSON array "
                                           "from a unicode string"))
                    return NULL;
                res = _parse_array_unicode(s, memo, kcache, scache, pystr, idx + 1, next_idx_ptr);
                _Py_LeaveRecursiveCall();
                return res;
            case 'n':
                if (idx + 3 < length &&
                    data[idx + 1] == 'u' && data[idx + 2] == 'l' && data[idx + 3] == 'l') {
                    *next_idx_ptr = idx + 4;
                    Py_RETURN_NONE;
                }
                break;
            case 't':
                if (idx + 3 < length &&
                    data[idx + 1] == 'r' && data[idx + 2] == 'u' && data[idx + 3] == 'e') {
                    *next_idx_ptr = idx + 4;
                    Py_RETURN_TRUE;
                }
                break;
            case 'f':
                if (idx + 4 < length &&
                    data[idx + 1] == 'a' && data[idx + 2] == 'l' &&
                    data[idx + 3] == 's' && data[idx + 4] == 'e') {
                    *next_idx_ptr = idx + 5;
                    Py_RETURN_FALSE;
                }
                break;
            case 'N':
                if (idx + 2 < length && data[idx + 1] == 'a' && data[idx + 2] == 'N') {
                    return _parse_constant(s, "NaN", idx, next_idx_ptr);
                }
                break;
            case 'I':
                if (idx + 7 < length &&
                    data[idx + 1] == 'n' && data[idx + 2] == 'f' &&
                    data[idx + 3] == 'i' && data[idx + 4] == 'n' &&
                    data[idx + 5] == 'i' && data[idx + 6] == 't' &&
                    data[idx + 7] == 'y') {
                    return _parse_constant(s, "Infinity", idx, next_idx_ptr);
                }
                break;
            case '-':
                if (idx + 8 < length &&
                    data[idx + 1] == 'I' && data[idx + 2] == 'n' &&
                    data[idx + 3] == 'f' && data[idx + 4] == 'i' &&
                    data[idx + 5] == 'n' && data[idx + 6] == 'i' &&
                    data[idx + 7] == 't' && data[idx + 8] == 'y') {
                    return _parse_constant(s, "-Infinity", idx, next_idx_ptr);
                }
                break;
        }
        return _match_number_unicode(s, pystr, idx, next_idx_ptr);
    }

    switch (PyUnicode_READ(kind, str, idx)) {
        case '"':
            /* string */
            return scanstring_unicode(pystr, idx + 1, s->strict, next_idx_ptr);
        case '{':
            /* object */
            if (_Py_EnterRecursiveCall(" while decoding a JSON object "
                                       "from a unicode string"))
                return NULL;
            res = _parse_object_unicode(s, memo, kcache, scache, pystr, idx + 1, next_idx_ptr);
            _Py_LeaveRecursiveCall();
            return res;
        case '[':
            /* array */
            if (_Py_EnterRecursiveCall(" while decoding a JSON array "
                                       "from a unicode string"))
                return NULL;
            res = _parse_array_unicode(s, memo, kcache, scache, pystr, idx + 1, next_idx_ptr);
            _Py_LeaveRecursiveCall();
            return res;
        case 'n':
            /* null */
            if ((idx + 3 < length) && PyUnicode_READ(kind, str, idx + 1) == 'u' && PyUnicode_READ(kind, str, idx + 2) == 'l' && PyUnicode_READ(kind, str, idx + 3) == 'l') {
                *next_idx_ptr = idx + 4;
                Py_RETURN_NONE;
            }
            break;
        case 't':
            /* true */
            if ((idx + 3 < length) && PyUnicode_READ(kind, str, idx + 1) == 'r' && PyUnicode_READ(kind, str, idx + 2) == 'u' && PyUnicode_READ(kind, str, idx + 3) == 'e') {
                *next_idx_ptr = idx + 4;
                Py_RETURN_TRUE;
            }
            break;
        case 'f':
            /* false */
            if ((idx + 4 < length) && PyUnicode_READ(kind, str, idx + 1) == 'a' &&
                PyUnicode_READ(kind, str, idx + 2) == 'l' &&
                PyUnicode_READ(kind, str, idx + 3) == 's' &&
                PyUnicode_READ(kind, str, idx + 4) == 'e') {
                *next_idx_ptr = idx + 5;
                Py_RETURN_FALSE;
            }
            break;
        case 'N':
            /* NaN */
            if ((idx + 2 < length) && PyUnicode_READ(kind, str, idx + 1) == 'a' &&
                PyUnicode_READ(kind, str, idx + 2) == 'N') {
                return _parse_constant(s, "NaN", idx, next_idx_ptr);
            }
            break;
        case 'I':
            /* Infinity */
            if ((idx + 7 < length) && PyUnicode_READ(kind, str, idx + 1) == 'n' &&
                PyUnicode_READ(kind, str, idx + 2) == 'f' &&
                PyUnicode_READ(kind, str, idx + 3) == 'i' &&
                PyUnicode_READ(kind, str, idx + 4) == 'n' &&
                PyUnicode_READ(kind, str, idx + 5) == 'i' &&
                PyUnicode_READ(kind, str, idx + 6) == 't' &&
                PyUnicode_READ(kind, str, idx + 7) == 'y') {
                return _parse_constant(s, "Infinity", idx, next_idx_ptr);
            }
            break;
        case '-':
            /* -Infinity */
            if ((idx + 8 < length) && PyUnicode_READ(kind, str, idx + 1) == 'I' &&
                PyUnicode_READ(kind, str, idx + 2) == 'n' &&
                PyUnicode_READ(kind, str, idx + 3) == 'f' &&
                PyUnicode_READ(kind, str, idx + 4) == 'i' &&
                PyUnicode_READ(kind, str, idx + 5) == 'n' &&
                PyUnicode_READ(kind, str, idx + 6) == 'i' &&
                PyUnicode_READ(kind, str, idx + 7) == 't' &&
                PyUnicode_READ(kind, str, idx + 8) == 'y') {
                return _parse_constant(s, "-Infinity", idx, next_idx_ptr);
            }
            break;
    }
    /* Didn't find a string, object, array, or named constant. Look for a number. */
    return _match_number_unicode(s, pystr, idx, next_idx_ptr);
}

static PyObject *
scanner_call(PyScannerObject *self, PyObject *args, PyObject *kwds)
{
    /* Python callable interface to scan_once_{str,unicode} */
    PyObject *pystr;
    PyObject *rval;
    Py_ssize_t idx;
    Py_ssize_t next_idx = -1;
    static char *kwlist[] = {"string", "idx", NULL};
    if (kwds == NULL && PyTuple_GET_SIZE(args) == 2 &&
        PyLong_CheckExact(PyTuple_GET_ITEM(args, 1)) &&
        _PyLong_IsCompact((const PyLongObject *)PyTuple_GET_ITEM(args, 1)))
    {
        pystr = PyTuple_GET_ITEM(args, 0);
        idx = _PyLong_CompactValue((const PyLongObject *)PyTuple_GET_ITEM(args, 1));
    }
    else if (!PyArg_ParseTupleAndKeywords(args, kwds, "On:scan_once", kwlist, &pystr, &idx))
        return NULL;

    if (!PyUnicode_Check(pystr)) {
        PyErr_Format(PyExc_TypeError,
                     "first argument must be a string, not %.80s",
                     Py_TYPE(pystr)->tp_name);
        return NULL;
    }

    PyObject *memo = PyDict_New();
    if (memo == NULL) {
        return NULL;
    }
    JsonKeyCache kcache;
    memset(&kcache, 0, sizeof(kcache));
    JsonShapeCache scache;
    json_shape_cache_init(&scache);
    rval = scan_once_unicode(self, memo, &kcache, &scache, pystr, idx, &next_idx);
    json_shape_cache_fini(&scache);
    Py_DECREF(memo);
    if (rval == NULL)
        return NULL;
    return _build_rval_index_tuple(rval, next_idx);
}

static PyObject *
scanner_new(PyTypeObject *type, PyObject *args, PyObject *kwds)
{
    PyScannerObject *s;
    PyObject *ctx;
    PyObject *strict;
    static char *kwlist[] = {"context", NULL};

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O:make_scanner", kwlist, &ctx))
        return NULL;

    s = (PyScannerObject *)type->tp_alloc(type, 0);
    if (s == NULL) {
        return NULL;
    }

    /* All of these will fail "gracefully" so we don't need to verify them */
    strict = PyObject_GetAttrString(ctx, "strict");
    if (strict == NULL)
        goto bail;
    s->strict = PyObject_IsTrue(strict);
    Py_DECREF(strict);
    if (s->strict < 0)
        goto bail;
    s->object_hook = PyObject_GetAttrString(ctx, "object_hook");
    if (s->object_hook == NULL)
        goto bail;
    s->object_pairs_hook = PyObject_GetAttrString(ctx, "object_pairs_hook");
    if (s->object_pairs_hook == NULL)
        goto bail;
    s->parse_float = PyObject_GetAttrString(ctx, "parse_float");
    if (s->parse_float == NULL)
        goto bail;
    s->parse_int = PyObject_GetAttrString(ctx, "parse_int");
    if (s->parse_int == NULL)
        goto bail;
    s->parse_constant = PyObject_GetAttrString(ctx, "parse_constant");
    if (s->parse_constant == NULL)
        goto bail;

    return (PyObject *)s;

bail:
    Py_DECREF(s);
    return NULL;
}

PyDoc_STRVAR(scanner_doc, "JSON scanner object");

static PyType_Slot PyScannerType_slots[] = {
    {Py_tp_doc, (void *)scanner_doc},
    {Py_tp_dealloc, scanner_dealloc},
    {Py_tp_call, scanner_call},
    {Py_tp_traverse, scanner_traverse},
    {Py_tp_clear, scanner_clear},
    {Py_tp_members, scanner_members},
    {Py_tp_new, scanner_new},
    {0, 0}
};

static PyType_Spec PyScannerType_spec = {
    .name = "_json.Scanner",
    .basicsize = sizeof(PyScannerObject),
    .itemsize = 0,
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .slots = PyScannerType_slots,
};

static PyObject *
encoder_new(PyTypeObject *type, PyObject *args, PyObject *kwds)
{
    static char *kwlist[] = {"markers", "default", "encoder", "indent", "key_separator", "item_separator", "sort_keys", "skipkeys", "allow_nan", NULL};

    PyEncoderObject *s;
    PyObject *markers, *defaultfn, *encoder, *indent, *key_separator;
    PyObject *item_separator;
    int sort_keys, skipkeys, allow_nan;

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOOOUUppp:make_encoder", kwlist,
        &markers, &defaultfn, &encoder, &indent,
        &key_separator, &item_separator,
        &sort_keys, &skipkeys, &allow_nan))
        return NULL;

    if (markers != Py_None && !PyDict_Check(markers)) {
        PyErr_Format(PyExc_TypeError,
                     "make_encoder() argument 1 must be dict or None, "
                     "not %.200s", Py_TYPE(markers)->tp_name);
        return NULL;
    }

    s = (PyEncoderObject *)type->tp_alloc(type, 0);
    if (s == NULL)
        return NULL;

    s->markers = Py_NewRef(markers);
    s->defaultfn = Py_NewRef(defaultfn);
    s->encoder = Py_NewRef(encoder);
    s->indent = Py_NewRef(indent);
    s->key_separator = Py_NewRef(key_separator);
    s->item_separator = Py_NewRef(item_separator);
    s->sort_keys = sort_keys;
    s->skipkeys = skipkeys;
    s->allow_nan = allow_nan;
    s->fast_encode = NULL;

    if (PyCFunction_Check(s->encoder)) {
        PyCFunction f = PyCFunction_GetFunction(s->encoder);
        if (f == (PyCFunction)py_encode_basestring_ascii ||
                f == (PyCFunction)py_encode_basestring) {
            s->fast_encode = f;
        }
    }

    return (PyObject *)s;
}

static PyObject *
_create_newline_indent(PyObject *indent, Py_ssize_t indent_level)
{
    PyObject *newline_indent = PyUnicode_FromOrdinal('\n');
    if (newline_indent != NULL && indent_level) {
        PyUnicode_AppendAndDel(&newline_indent,
                               PySequence_Repeat(indent, indent_level));
    }
    return newline_indent;
}

static PyObject *
encoder_call(PyEncoderObject *self, PyObject *args, PyObject *kwds)
{
    /* Python callable interface to encode_listencode_obj */
    static char *kwlist[] = {"obj", "_current_indent_level", NULL};
    PyObject *obj, *result;
    Py_ssize_t indent_level;
    _PyUnicodeWriter writer;

    if (kwds == NULL && PyTuple_GET_SIZE(args) == 2 &&
        PyLong_CheckExact(PyTuple_GET_ITEM(args, 1)) &&
        _PyLong_IsCompact((const PyLongObject *)PyTuple_GET_ITEM(args, 1)))
    {
        obj = PyTuple_GET_ITEM(args, 0);
        indent_level = _PyLong_CompactValue((const PyLongObject *)PyTuple_GET_ITEM(args, 1));
    }
    else if (!PyArg_ParseTupleAndKeywords(args, kwds, "On:_iterencode", kwlist,
        &obj, &indent_level))
        return NULL;

    _PyUnicodeWriter_Init(&writer);
    writer.overallocate = 1;

    PyObject *newline_indent = NULL;
    if (self->indent != Py_None) {
        newline_indent = _create_newline_indent(self->indent, indent_level);
        if (newline_indent == NULL) {
            _PyUnicodeWriter_Dealloc(&writer);
            return NULL;
        }
    }
    JsonFastMarkers fast_markers;
    JsonFastMarkers *fm = NULL;
    if (self->markers != Py_None && PyDict_CheckExact(self->markers) &&
        PyDict_GET_SIZE(self->markers) == 0 && self->fast_encode != NULL)
    {
        fast_markers.depth = 0;
        fast_markers.synced = 0;
        fm = &fast_markers;
    }
    if (encoder_listencode_obj(self, &writer, obj, newline_indent, fm)) {
        _PyUnicodeWriter_Dealloc(&writer);
        Py_XDECREF(newline_indent);
        return NULL;
    }
    Py_XDECREF(newline_indent);

    result = PyTuple_New(1);
    if (result == NULL ||
            PyTuple_SetItem(result, 0, _PyUnicodeWriter_Finish(&writer)) < 0) {
        Py_XDECREF(result);
        return NULL;
    }
    return result;
}

static PyObject *
_encoded_const(PyObject *obj)
{
    /* Return the JSON string representation of None, True, False */
    if (obj == Py_None) {
        return &_Py_ID(null);
    }
    else if (obj == Py_True) {
        return &_Py_ID(true);
    }
    else if (obj == Py_False) {
        return &_Py_ID(false);
    }
    else {
        PyErr_SetString(PyExc_ValueError, "not a const");
        return NULL;
    }
}

static PyObject *
encoder_encode_float(PyEncoderObject *s, PyObject *obj)
{
    /* Return the JSON representation of a PyFloat. */
    double i = PyFloat_AS_DOUBLE(obj);
    if (!Py_IS_FINITE(i)) {
        if (!s->allow_nan) {
            PyErr_Format(
                    PyExc_ValueError,
                    "Out of range float values are not JSON compliant: %R",
                    obj
                    );
            return NULL;
        }
        if (i > 0) {
            return PyUnicode_FromString("Infinity");
        }
        else if (i < 0) {
            return PyUnicode_FromString("-Infinity");
        }
        else {
            return PyUnicode_FromString("NaN");
        }
    }
    return PyFloat_Type.tp_repr(obj);
}

static PyObject *
encoder_encode_string(PyEncoderObject *s, PyObject *obj)
{
    /* Return the JSON representation of a string */
    PyObject *encoded;

    if (s->fast_encode) {
        return s->fast_encode(NULL, obj);
    }
    encoded = PyObject_CallOneArg(s->encoder, obj);
    if (encoded != NULL && !PyUnicode_Check(encoded)) {
        PyErr_Format(PyExc_TypeError,
                     "encoder() must return a string, not %.80s",
                     Py_TYPE(encoded)->tp_name);
        Py_DECREF(encoded);
        return NULL;
    }
    return encoded;
}

static int
_steal_accumulate(_PyUnicodeWriter *writer, PyObject *stolen)
{
    /* Append stolen and then decrement its reference count */
    int rval = _PyUnicodeWriter_WriteStr(writer, stolen);
    Py_DECREF(stolen);
    return rval;
}

static inline Py_UCS1 *
json_copy_short_sep(Py_UCS1 *dst, const Py_UCS1 *sep, Py_ssize_t sep_len)
{
    if (sep_len == 2) {
        dst[0] = sep[0];
        dst[1] = sep[1];
        return dst + 2;
    }
    if (sep_len == 1) {
        dst[0] = sep[0];
        return dst + 1;
    }
    if (sep_len > 0) {
        memcpy(dst, sep, (size_t)sep_len);
    }
    return dst + sep_len;
}

static int
encoder_write_string_1byte_escaped(_PyUnicodeWriter *writer,
                                   const Py_UCS1 *data, Py_ssize_t i,
                                   Py_ssize_t len, bool ensure_ascii,
                                   Py_UCS4 maxchar)
{
    /* Caller has already written opening '"' and prefix data[0..i) into
       a 1-byte writer with writer->maxchar >= maxchar. */
    if (len - i <= 64) {
        /* Single upfront reserve covers worst-case 6 bytes/char + closing '"' */
        if (json_writer_reserve(writer, (len - i) * 6 + 1, maxchar) < 0) {
            return -1;
        }
        Py_UCS1 *out = (Py_UCS1 *)writer->data;
        Py_ssize_t pos = writer->pos;
        const uint8_t *lut = ensure_ascii ? json_esc_ascii_lut : json_esc_utf8_lut;
        for (; i < len; i++) {
            Py_UCS1 c = data[i];
            if (!lut[c]) {
                out[pos++] = c;
            }
            else {
                pos = ascii_escape_unichar(c, out, pos);
            }
        }
        out[pos++] = '"';
        writer->pos = pos;
        return 0;
    }

    while (i < len) {
        if (json_writer_reserve(writer, 6, maxchar) < 0) {
            return -1;
        }
        writer->pos = ascii_escape_unichar(
            data[i], (Py_UCS1 *)writer->data, writer->pos);
        Py_ssize_t next = ensure_ascii
            ? json_find_first_escape_ascii(data, i + 1, len)
            : json_find_first_special_scan(data, i + 1, len, 1);
        Py_ssize_t run = next - (i + 1);
        if (run > 0) {
            if (json_writer_reserve(writer, run, maxchar) < 0) {
                return -1;
            }
            memcpy((Py_UCS1 *)writer->data + writer->pos,
                   data + i + 1, (size_t)run);
            writer->pos += run;
        }
        i = next;
    }
    return json_write_char_fast(writer, '"');
}

static int
encoder_write_string(PyEncoderObject *s, _PyUnicodeWriter *writer, PyObject *obj)
{
    if (s->fast_encode != NULL) {
        bool ensure_ascii = (s->fast_encode == (PyCFunction)py_encode_basestring_ascii);
        int kind = PyUnicode_KIND(obj);
        if (kind == PyUnicode_1BYTE_KIND) {
            Py_ssize_t len = PyUnicode_GET_LENGTH(obj);
            const Py_UCS1 *data = PyUnicode_1BYTE_DATA(obj);
            Py_UCS4 maxchar = ensure_ascii ? 127 : PyUnicode_MAX_CHAR_VALUE(obj);

            /* 1-pass optimistic copy+check for short strings into 1-byte writer */
            if (len <= 32 && writer->kind == PyUnicode_1BYTE_KIND &&
                maxchar <= writer->maxchar && len + 2 <= writer->size - writer->pos)
            {
                const uint8_t *lut = ensure_ascii ? json_esc_ascii_lut : json_esc_utf8_lut;
                Py_UCS1 *out = (Py_UCS1 *)writer->data + writer->pos;
                out[0] = '"';
                Py_ssize_t k = 0;
                for (; k < len; k++) {
                    Py_UCS1 c = data[k];
                    if (lut[c]) {
                        break;
                    }
                    out[k + 1] = c;
                }
                if (k == len) {
                    out[len + 1] = '"';
                    writer->pos += len + 2;
                    return 0;
                }
                writer->pos += k + 1;
                return encoder_write_string_1byte_escaped(
                    writer, data, k, len, ensure_ascii, maxchar);
            }

            Py_ssize_t first = ensure_ascii
                ? json_find_first_escape_ascii(data, 0, len)
                : json_find_first_special_scan(data, 0, len, 1);
            if (first == len) {
                if (len > PY_SSIZE_T_MAX - 2) {
                    PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
                    return -1;
                }
                if (json_writer_reserve(writer, len + 2, maxchar) < 0) {
                    return -1;
                }
                if (writer->kind == PyUnicode_1BYTE_KIND) {
                    Py_UCS1 *out = (Py_UCS1 *)writer->data + writer->pos;
                    out[0] = '"';
                    if (len > 0) {
                        memcpy(out + 1, data, (size_t)len);
                    }
                    out[len + 1] = '"';
                    writer->pos += len + 2;
                    return 0;
                }
                if (writer->kind == PyUnicode_2BYTE_KIND) {
                    Py_UCS2 *out = (Py_UCS2 *)writer->data + writer->pos;
                    out[0] = '"';
                    for (Py_ssize_t k = 0; k < len; k++) {
                        out[k + 1] = data[k];
                    }
                    out[len + 1] = '"';
                    writer->pos += len + 2;
                    return 0;
                }
                if (_PyUnicodeWriter_WriteChar(writer, '"') < 0) {
                    return -1;
                }
                if (len > 0 && _PyUnicodeWriter_WriteStr(writer, obj) < 0) {
                    return -1;
                }
                return _PyUnicodeWriter_WriteChar(writer, '"');
            }

            /* Direct-to-writer streaming escape for 1-byte strings (no temp PyUnicode) */
            if (first > PY_SSIZE_T_MAX - 8) {
                PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
                return -1;
            }
            if (writer->kind == PyUnicode_1BYTE_KIND || writer->buffer == NULL) {
                if (json_writer_reserve(writer, first + 7, maxchar) < 0) {
                    return -1;
                }
                if (writer->kind == PyUnicode_1BYTE_KIND) {
                    Py_UCS1 *out = (Py_UCS1 *)writer->data + writer->pos;
                    out[0] = '"';
                    if (first > 0) {
                        memcpy(out + 1, data, (size_t)first);
                    }
                    writer->pos += first + 1;
                    return encoder_write_string_1byte_escaped(
                        writer, data, first, len, ensure_ascii, maxchar);
                }
            }
        }
        else if (kind == PyUnicode_2BYTE_KIND) {
            Py_ssize_t len = PyUnicode_GET_LENGTH(obj);
            const Py_UCS2 *data = PyUnicode_2BYTE_DATA(obj);
            if (ensure_ascii) {
                if (writer->kind == PyUnicode_1BYTE_KIND || writer->buffer == NULL) {
                    if (json_writer_reserve(writer, 2, 127) < 0) {
                        return -1;
                    }
                    if (writer->kind == PyUnicode_1BYTE_KIND) {
                        ((Py_UCS1 *)writer->data)[writer->pos++] = '"';
                        Py_ssize_t i = 0;
                        while (i < len) {
                            Py_ssize_t chunk = len - i;
                            if (chunk > 64) {
                                chunk = 64;
                            }
                            if (json_writer_reserve(writer, chunk * 6 + 1, 127) < 0) {
                                return -1;
                            }
                            Py_UCS1 *out = (Py_UCS1 *)writer->data;
                            Py_ssize_t pos = writer->pos;
                            Py_ssize_t end = i + chunk;
                            for (; i < end; i++) {
                                Py_UCS2 c = data[i];
                                if (c < 0x80) {
                                    if (!json_esc_ascii_lut[c]) {
                                        out[pos++] = (Py_UCS1)c;
                                    }
                                    else {
                                        pos = ascii_escape_unichar(c, out, pos);
                                    }
                                }
                                else {
                                    out[pos++] = '\\';
                                    out[pos++] = 'u';
                                    out[pos++] = Py_hexdigits[(c >> 12) & 0xf];
                                    out[pos++] = Py_hexdigits[(c >>  8) & 0xf];
                                    out[pos++] = Py_hexdigits[(c >>  4) & 0xf];
                                    out[pos++] = Py_hexdigits[(c      ) & 0xf];
                                }
                            }
                            writer->pos = pos;
                        }
                        ((Py_UCS1 *)writer->data)[writer->pos++] = '"';
                        return 0;
                    }
                }
            }
            else {
                Py_ssize_t first = json_find_first_special_scan_ucs2(data, 0, len, 1);
                if (first == len) {
                    if (len > PY_SSIZE_T_MAX - 2) {
                        PyErr_SetString(PyExc_OverflowError, "string is too long to escape");
                        return -1;
                    }
                    Py_UCS4 maxchar = PyUnicode_MAX_CHAR_VALUE(obj);
                    if (json_writer_reserve(writer, len + 2, maxchar) < 0) {
                        return -1;
                    }
                    if (writer->kind == PyUnicode_2BYTE_KIND) {
                        Py_UCS2 *out = (Py_UCS2 *)writer->data + writer->pos;
                        out[0] = '"';
                        if (len > 0) {
                            memcpy(out + 1, data, (size_t)len * sizeof(Py_UCS2));
                        }
                        out[len + 1] = '"';
                        writer->pos += len + 2;
                        return 0;
                    }
                    if (_PyUnicodeWriter_WriteChar(writer, '"') < 0) {
                        return -1;
                    }
                    if (len > 0 && _PyUnicodeWriter_WriteStr(writer, obj) < 0) {
                        return -1;
                    }
                    return _PyUnicodeWriter_WriteChar(writer, '"');
                }
            }
        }
    }

    PyObject *encoded = encoder_encode_string(s, obj);
    if (encoded == NULL) {
        return -1;
    }
    return _steal_accumulate(writer, encoded);
}

static int
encoder_listencode_obj(PyEncoderObject *s, _PyUnicodeWriter *writer,
                       PyObject *obj, PyObject *newline_indent,
                       JsonFastMarkers *fm)
{
    /* Encode Python object obj to a JSON term */
    PyObject *newobj;
    int rv;

    if (obj == Py_None) {
        return json_write_ascii_fast(writer, "null", 4);
    }
    else if (obj == Py_True) {
        return json_write_ascii_fast(writer, "true", 4);
    }
    else if (obj == Py_False) {
        return json_write_ascii_fast(writer, "false", 5);
    }
    else if (PyUnicode_Check(obj)) {
        return encoder_write_string(s, writer, obj);
    }
    else if (PyLong_Check(obj)) {
        if (_PyLong_IsCompact((const PyLongObject *)obj)) {
            return json_write_compact_int_fast(writer, obj);
        }
        PyObject *encoded = PyLong_Type.tp_repr(obj);
        if (encoded == NULL)
            return -1;
        return _steal_accumulate(writer, encoded);
    }
    else if (PyFloat_Check(obj)) {
        return json_write_float_fast(s, writer, obj);
    }
    else if (PyList_Check(obj) || PyTuple_Check(obj)) {
        if (_Py_EnterRecursiveCall(" while encoding a JSON object"))
            return -1;
        rv = encoder_listencode_list(s, writer, obj, newline_indent, fm);
        _Py_LeaveRecursiveCall();
        return rv;
    }
    else if (PyDict_Check(obj)) {
        if (_Py_EnterRecursiveCall(" while encoding a JSON object"))
            return -1;
        rv = encoder_listencode_dict(s, writer, obj, newline_indent, fm);
        _Py_LeaveRecursiveCall();
        return rv;
    }
    else {
        PyObject *ident = NULL;
        if (s->markers != Py_None) {
            if (fm != NULL && !fm->synced) {
                if (json_markers_sync(s, fm) < 0)
                    return -1;
            }
            int has_key;
            ident = PyLong_FromVoidPtr(obj);
            if (ident == NULL)
                return -1;
            has_key = PyDict_Contains(s->markers, ident);
            if (has_key) {
                if (has_key != -1)
                    PyErr_SetString(PyExc_ValueError, "Circular reference detected");
                Py_DECREF(ident);
                return -1;
            }
            if (PyDict_SetItem(s->markers, ident, obj)) {
                Py_DECREF(ident);
                return -1;
            }
        }
        newobj = PyObject_CallOneArg(s->defaultfn, obj);
        if (newobj == NULL) {
            Py_XDECREF(ident);
            return -1;
        }

        if (_Py_EnterRecursiveCall(" while encoding a JSON object")) {
            Py_DECREF(newobj);
            Py_XDECREF(ident);
            return -1;
        }
        rv = encoder_listencode_obj(s, writer, newobj, newline_indent, fm);
        _Py_LeaveRecursiveCall();

        Py_DECREF(newobj);
        if (rv) {
            Py_XDECREF(ident);
            return -1;
        }
        if (ident != NULL) {
            if (PyDict_DelItem(s->markers, ident)) {
                Py_XDECREF(ident);
                return -1;
            }
            Py_XDECREF(ident);
        }
        return rv;
    }
}

static int
encoder_encode_key_value(PyEncoderObject *s, _PyUnicodeWriter *writer, bool *first,
                         PyObject *key, PyObject *value,
                         PyObject *newline_indent,
                         PyObject *item_separator,
                         JsonFastMarkers *fm)
{
    /* Fast direct-to-writer key formatting for bool/None/compact-int/float
       when using standard fast_encode (no temporary PyUnicodeObject). */
    if (s->fast_encode != NULL && !PyUnicode_Check(key)) {
        if (key == Py_True || key == Py_False || key == Py_None) {
            const char *lit;
            Py_ssize_t lit_len;
            if (key == Py_True) {
                lit = "\"true\"";
                lit_len = 6;
            }
            else if (key == Py_False) {
                lit = "\"false\"";
                lit_len = 7;
            }
            else {
                lit = "\"null\"";
                lit_len = 6;
            }
            if (*first) {
                *first = false;
                if (s->indent != Py_None &&
                    _PyUnicodeWriter_WriteStr(writer, newline_indent) < 0)
                {
                    return -1;
                }
            }
            else if (json_write_sep_fast(writer, item_separator) < 0) {
                return -1;
            }
            if (json_write_ascii_fast(writer, lit, lit_len) < 0) {
                return -1;
            }
            if (json_write_sep_fast(writer, s->key_separator) < 0) {
                return -1;
            }
            return encoder_listencode_obj(s, writer, value, newline_indent, fm);
        }
        if (PyLong_Check(key) && _PyLong_IsCompact((const PyLongObject *)key)) {
            if (*first) {
                *first = false;
                if (s->indent != Py_None &&
                    _PyUnicodeWriter_WriteStr(writer, newline_indent) < 0)
                {
                    return -1;
                }
            }
            else if (json_write_sep_fast(writer, item_separator) < 0) {
                return -1;
            }
            if (json_write_char_fast(writer, '"') < 0 ||
                json_write_compact_int_fast(writer, key) < 0 ||
                json_write_char_fast(writer, '"') < 0 ||
                json_write_sep_fast(writer, s->key_separator) < 0)
            {
                return -1;
            }
            return encoder_listencode_obj(s, writer, value, newline_indent, fm);
        }
        if (PyFloat_Check(key)) {
            double val = PyFloat_AS_DOUBLE(key);
            if (!Py_IS_FINITE(val) && !s->allow_nan) {
                PyErr_Format(
                        PyExc_ValueError,
                        "Out of range float values are not JSON compliant: %R",
                        key
                        );
                return -1;
            }
            if (*first) {
                *first = false;
                if (s->indent != Py_None &&
                    _PyUnicodeWriter_WriteStr(writer, newline_indent) < 0)
                {
                    return -1;
                }
            }
            else if (json_write_sep_fast(writer, item_separator) < 0) {
                return -1;
            }
            if (json_write_char_fast(writer, '"') < 0 ||
                json_write_float_fast(s, writer, key) < 0 ||
                json_write_char_fast(writer, '"') < 0 ||
                json_write_sep_fast(writer, s->key_separator) < 0)
            {
                return -1;
            }
            return encoder_listencode_obj(s, writer, value, newline_indent, fm);
        }
    }

    PyObject *keystr = NULL;
    bool owned_keystr = false;

    if (PyUnicode_CheckExact(key)) {
        keystr = key;
    }
    else if (PyUnicode_Check(key)) {
        keystr = Py_NewRef(key);
        owned_keystr = true;
    }
    else if (PyFloat_Check(key)) {
        keystr = encoder_encode_float(s, key);
        owned_keystr = true;
    }
    else if (key == Py_True || key == Py_False || key == Py_None) {
                    /* This must come before the PyLong_Check because
                       True and False are also 1 and 0.*/
        keystr = _encoded_const(key);
        owned_keystr = true;
    }
    else if (PyLong_Check(key)) {
        keystr = PyLong_Type.tp_repr(key);
        owned_keystr = true;
    }
    else if (s->skipkeys) {
        return 0;
    }
    else {
        PyErr_Format(PyExc_TypeError,
                     "keys must be str, int, float, bool or None, "
                     "not %.100s", Py_TYPE(key)->tp_name);
        return -1;
    }

    if (keystr == NULL) {
        return -1;
    }

    if (*first) {
        *first = false;
        if (s->indent != Py_None) {
            if (_PyUnicodeWriter_WriteStr(writer, newline_indent) < 0) {
                if (owned_keystr) Py_DECREF(keystr);
                return -1;
            }
        }
    }
    else {
        if (json_write_sep_fast(writer, item_separator) < 0) {
            if (owned_keystr) Py_DECREF(keystr);
            return -1;
        }
    }

    int rv = encoder_write_string(s, writer, keystr);
    if (owned_keystr) {
        Py_DECREF(keystr);
    }
    if (rv < 0) {
        return -1;
    }
    if (json_write_sep_fast(writer, s->key_separator) < 0) {
        return -1;
    }
    if (encoder_listencode_obj(s, writer, value, newline_indent, fm) < 0) {
        return -1;
    }
    return 0;
}

static int
encoder_listencode_dict(PyEncoderObject *s, _PyUnicodeWriter *writer,
                        PyObject *dct, PyObject *newline_indent,
                        JsonFastMarkers *fm)
{
    /* Encode Python dict dct a JSON term */
    PyObject *ident = NULL;
    PyObject *items = NULL;
    PyObject *key, *value;
    bool first = true;
    bool used_fast_marker = false;
    PyObject *new_newline_indent = NULL;
    PyObject *separator_indent = NULL;

    if (PyDict_GET_SIZE(dct) == 0)  /* Fast path */
        return json_write_ascii_fast(writer, "{}", 2);

    if (s->markers != Py_None) {
        if (fm != NULL && !fm->synced) {
            for (int mi = 0; mi < fm->depth; mi++) {
                if (fm->stack[mi] == dct) {
                    PyErr_SetString(PyExc_ValueError, "Circular reference detected");
                    goto bail;
                }
            }
            if (fm->depth < JSON_FAST_MARKERS_CAP) {
                fm->stack[fm->depth++] = Py_NewRef(dct);
                used_fast_marker = true;
            }
            else if (json_markers_sync(s, fm) < 0) {
                goto bail;
            }
        }
        if (!used_fast_marker) {
            int has_key;
            ident = PyLong_FromVoidPtr(dct);
            if (ident == NULL)
                goto bail;
            has_key = PyDict_Contains(s->markers, ident);
            if (has_key) {
                if (has_key != -1)
                    PyErr_SetString(PyExc_ValueError, "Circular reference detected");
                goto bail;
            }
            if (PyDict_SetItem(s->markers, ident, dct)) {
                goto bail;
            }
        }
    }

    if (json_write_char_fast(writer, '{'))
        goto bail;

    PyObject *current_item_separator = s->item_separator; // borrowed reference
    if (s->indent != Py_None) {
        new_newline_indent = PyUnicode_Concat(newline_indent, s->indent);
        if (new_newline_indent == NULL) {
            goto bail;
        }
        separator_indent = PyUnicode_Concat(current_item_separator, new_newline_indent);
        if (separator_indent == NULL) {
            goto bail;
        }
        // update item separator with a borrowed reference
        current_item_separator = separator_indent;
    }

    if (s->sort_keys || !PyDict_CheckExact(dct)) {
        if (!PyDict_CheckExact(dct) && fm != NULL && !fm->synced) {
            if (json_markers_sync(s, fm) < 0)
                goto bail;
        }
        items = PyMapping_Items(dct);
        if (items == NULL || (s->sort_keys && PyList_Sort(items) < 0))
            goto bail;

        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(items); i++) {
            PyObject *item = PyList_GET_ITEM(items, i);

            if (!PyTuple_Check(item) || PyTuple_GET_SIZE(item) != 2) {
                PyErr_SetString(PyExc_ValueError, "items must return 2-tuples");
                goto bail;
            }

            key = PyTuple_GET_ITEM(item, 0);
            value = PyTuple_GET_ITEM(item, 1);
            if (encoder_encode_key_value(s, writer, &first, key, value,
                                         new_newline_indent,
                                         current_item_separator, fm) < 0)
                goto bail;
        }
        Py_CLEAR(items);

    } else if (s->indent == Py_None && s->fast_encode != NULL &&
               PyUnicode_IS_ASCII(current_item_separator) &&
               PyUnicode_IS_ASCII(s->key_separator) &&
               PyUnicode_GET_LENGTH(current_item_separator) <= 16 &&
               PyUnicode_GET_LENGTH(s->key_separator) <= 16)
    {
        const Py_UCS1 *isep_data = PyUnicode_1BYTE_DATA(current_item_separator);
        Py_ssize_t isep_len = PyUnicode_GET_LENGTH(current_item_separator);
        const Py_UCS1 *ksep_data = PyUnicode_1BYTE_DATA(s->key_separator);
        Py_ssize_t ksep_len = PyUnicode_GET_LENGTH(s->key_separator);
        bool ensure_ascii = (s->fast_encode == (PyCFunction)py_encode_basestring_ascii);
        const uint8_t *esc_lut = ensure_ascii ? json_esc_ascii_lut : json_esc_utf8_lut;

        Py_ssize_t pos = 0;
        while (PyDict_Next(dct, &pos, &key, &value)) {
            if (writer->kind == PyUnicode_1BYTE_KIND &&
                PyUnicode_CheckExact(key) &&
                PyUnicode_KIND(key) == PyUnicode_1BYTE_KIND)
            {
                Py_ssize_t klen = PyUnicode_GET_LENGTH(key);
                Py_UCS4 kmax = ensure_ascii ? 127 : PyUnicode_MAX_CHAR_VALUE(key);
                if (klen <= 32 && kmax <= writer->maxchar) {
                    /* Reserve space for item_sep + "key" + key_sep + scalar value (<= 34 bytes) */
                    Py_ssize_t need = isep_len + klen + 2 + ksep_len + 34;
                    if (need > writer->size - writer->pos) {
                        if (json_writer_reserve(writer, need, kmax) < 0)
                            goto bail;
                    }
                    if (writer->kind == PyUnicode_1BYTE_KIND) {
                        const Py_UCS1 *kdata = PyUnicode_1BYTE_DATA(key);
                        Py_UCS1 *base = (Py_UCS1 *)writer->data + writer->pos;
                        Py_UCS1 *p = base;
                        if (!first) {
                            p = json_copy_short_sep(p, isep_data, isep_len);
                        }
                        *p++ = '"';
                        Py_ssize_t ki = 0;
                        for (; ki < klen; ki++) {
                            Py_UCS1 c = kdata[ki];
                            if (esc_lut[c]) {
                                break;
                            }
                            p[ki] = c;
                        }
                        if (ki == klen) {
                            p += klen;
                            *p++ = '"';
                            p = json_copy_short_sep(p, ksep_data, ksep_len);
                            first = false;

                            /* Inline fast value encoding using already-reserved 34 bytes */
                            if (PyUnicode_CheckExact(value) &&
                                PyUnicode_KIND(value) == PyUnicode_1BYTE_KIND)
                            {
                                Py_ssize_t vlen = PyUnicode_GET_LENGTH(value);
                                Py_UCS4 vmax = ensure_ascii ? 127 : PyUnicode_MAX_CHAR_VALUE(value);
                                if (vlen <= 32 && vmax <= writer->maxchar) {
                                    const Py_UCS1 *vdata = PyUnicode_1BYTE_DATA(value);
                                    p[0] = '"';
                                    Py_ssize_t vi = 0;
                                    for (; vi < vlen; vi++) {
                                        Py_UCS1 vc = vdata[vi];
                                        if (esc_lut[vc]) {
                                            break;
                                        }
                                        p[vi + 1] = vc;
                                    }
                                    if (vi == vlen) {
                                        p[vlen + 1] = '"';
                                        writer->pos = (p + vlen + 2) - (Py_UCS1 *)writer->data;
                                        continue;
                                    }
                                    /* Escaped short string: keep key + opening '"' + clean prefix */
                                    writer->pos = (p + vi + 1) - (Py_UCS1 *)writer->data;
                                    if (encoder_write_string_1byte_escaped(
                                            writer, vdata, vi, vlen, ensure_ascii, vmax) < 0)
                                        goto bail;
                                    continue;
                                }
                            }
                            else if (PyLong_CheckExact(value) &&
                                     _PyLong_IsCompact((const PyLongObject *)value))
                            {
                                int n = json_write_compact_int_1byte(
                                    p, (int64_t)_PyLong_CompactValue((const PyLongObject *)value));
                                writer->pos = (p + n) - (Py_UCS1 *)writer->data;
                                continue;
                            }
#ifdef _PY_HAVE_FAST_FLOAT
                            else if (PyFloat_CheckExact(value)) {
                                double dval = PyFloat_AS_DOUBLE(value);
                                if (Py_IS_FINITE(dval)) {
                                    int n = _py_schubfach_format_repr(dval, (char *)p);
                                    writer->pos = (p + n) - (Py_UCS1 *)writer->data;
                                    continue;
                                }
                            }
#endif
                            else if (value == Py_True) {
                                memcpy(p, "true", 4);
                                writer->pos = (p + 4) - (Py_UCS1 *)writer->data;
                                continue;
                            }
                            else if (value == Py_False) {
                                memcpy(p, "false", 5);
                                writer->pos = (p + 5) - (Py_UCS1 *)writer->data;
                                continue;
                            }
                            else if (value == Py_None) {
                                memcpy(p, "null", 4);
                                writer->pos = (p + 4) - (Py_UCS1 *)writer->data;
                                continue;
                            }

                            /* Commit key + key_separator and delegate value */
                            writer->pos = p - (Py_UCS1 *)writer->data;
                            if (encoder_listencode_obj(s, writer, value, NULL, fm) < 0)
                                goto bail;
                            continue;
                        }
                    }
                }
            }
            else if (writer->kind == PyUnicode_2BYTE_KIND && !ensure_ascii &&
                     PyUnicode_CheckExact(key))
            {
                int kkind = PyUnicode_KIND(key);
                Py_ssize_t klen = PyUnicode_GET_LENGTH(key);
                if (klen <= 32 &&
                    (kkind == PyUnicode_1BYTE_KIND || kkind == PyUnicode_2BYTE_KIND))
                {
                    Py_ssize_t need = isep_len + klen + 2 + ksep_len + 34;
                    if (need > writer->size - writer->pos) {
                        if (json_writer_reserve(writer, need, 65535) < 0)
                            goto bail;
                    }
                    if (writer->kind == PyUnicode_2BYTE_KIND) {
                        Py_UCS2 *p = (Py_UCS2 *)writer->data + writer->pos;
                        if (!first) {
                            for (Py_ssize_t si = 0; si < isep_len; si++) {
                                *p++ = isep_data[si];
                            }
                        }
                        *p++ = '"';
                        Py_ssize_t ki = 0;
                        if (kkind == PyUnicode_1BYTE_KIND) {
                            const Py_UCS1 *kdata = PyUnicode_1BYTE_DATA(key);
                            for (; ki < klen; ki++) {
                                Py_UCS1 c = kdata[ki];
                                if (json_esc_utf8_lut[c]) {
                                    break;
                                }
                                p[ki] = c;
                            }
                        }
                        else {
                            const Py_UCS2 *kdata = PyUnicode_2BYTE_DATA(key);
                            for (; ki < klen; ki++) {
                                Py_UCS2 c = kdata[ki];
                                if (c <= 0x5C && (c < 0x20 || c == '"' || c == '\\')) {
                                    break;
                                }
                                p[ki] = c;
                            }
                        }
                        if (ki == klen) {
                            p += klen;
                            *p++ = '"';
                            for (Py_ssize_t si = 0; si < ksep_len; si++) {
                                *p++ = ksep_data[si];
                            }
                            first = false;

                            if (PyUnicode_CheckExact(value)) {
                                int vkind = PyUnicode_KIND(value);
                                Py_ssize_t vlen = PyUnicode_GET_LENGTH(value);
                                if (vlen <= 32 &&
                                    (vkind == PyUnicode_1BYTE_KIND || vkind == PyUnicode_2BYTE_KIND))
                                {
                                    p[0] = '"';
                                    Py_ssize_t vi = 0;
                                    if (vkind == PyUnicode_1BYTE_KIND) {
                                        const Py_UCS1 *vdata = PyUnicode_1BYTE_DATA(value);
                                        for (; vi < vlen; vi++) {
                                            Py_UCS1 vc = vdata[vi];
                                            if (json_esc_utf8_lut[vc]) {
                                                break;
                                            }
                                            p[vi + 1] = vc;
                                        }
                                    }
                                    else {
                                        const Py_UCS2 *vdata = PyUnicode_2BYTE_DATA(value);
                                        for (; vi < vlen; vi++) {
                                            Py_UCS2 vc = vdata[vi];
                                            if (vc <= 0x5C && (vc < 0x20 || vc == '"' || vc == '\\')) {
                                                break;
                                            }
                                            p[vi + 1] = vc;
                                        }
                                    }
                                    if (vi == vlen) {
                                        p[vlen + 1] = '"';
                                        writer->pos = (p + vlen + 2) - (Py_UCS2 *)writer->data;
                                        continue;
                                    }
                                }
                            }
                            else if (PyLong_CheckExact(value) &&
                                     _PyLong_IsCompact((const PyLongObject *)value))
                            {
                                char nbuf[24];
                                int n = json_write_compact_int_1byte(
                                    (Py_UCS1 *)nbuf,
                                    (int64_t)_PyLong_CompactValue((const PyLongObject *)value));
                                json_widen_ascii_to_ucs2(p, nbuf, n);
                                writer->pos = (p + n) - (Py_UCS2 *)writer->data;
                                continue;
                            }
#ifdef _PY_HAVE_FAST_FLOAT
                            else if (PyFloat_CheckExact(value)) {
                                double dval = PyFloat_AS_DOUBLE(value);
                                if (Py_IS_FINITE(dval)) {
                                    char nbuf[32];
                                    int n = _py_schubfach_format_repr(dval, nbuf);
                                    json_widen_ascii_to_ucs2(p, nbuf, n);
                                    writer->pos = (p + n) - (Py_UCS2 *)writer->data;
                                    continue;
                                }
                            }
#endif
                            else if (value == Py_True) {
                                p[0] = 't'; p[1] = 'r'; p[2] = 'u'; p[3] = 'e';
                                writer->pos = (p + 4) - (Py_UCS2 *)writer->data;
                                continue;
                            }
                            else if (value == Py_False) {
                                p[0] = 'f'; p[1] = 'a'; p[2] = 'l'; p[3] = 's'; p[4] = 'e';
                                writer->pos = (p + 5) - (Py_UCS2 *)writer->data;
                                continue;
                            }
                            else if (value == Py_None) {
                                p[0] = 'n'; p[1] = 'u'; p[2] = 'l'; p[3] = 'l';
                                writer->pos = (p + 4) - (Py_UCS2 *)writer->data;
                                continue;
                            }

                            writer->pos = p - (Py_UCS2 *)writer->data;
                            if (encoder_listencode_obj(s, writer, value, NULL, fm) < 0)
                                goto bail;
                            continue;
                        }
                    }
                }
            }
            if (encoder_encode_key_value(s, writer, &first, key, value,
                                         NULL, current_item_separator, fm) < 0)
                goto bail;
        }
    } else {
        Py_ssize_t pos = 0;
        while (PyDict_Next(dct, &pos, &key, &value)) {
            if (encoder_encode_key_value(s, writer, &first, key, value,
                                         new_newline_indent,
                                         current_item_separator, fm) < 0)
                goto bail;
        }
    }

    if (used_fast_marker) {
        fm->depth--;
        used_fast_marker = false;
        if (fm->synced) {
            ident = PyLong_FromVoidPtr(dct);
            if (ident == NULL || PyDict_DelItem(s->markers, ident)) {
                Py_DECREF(dct);
                goto bail;
            }
            Py_CLEAR(ident);
        }
        Py_DECREF(dct);
    }
    else if (ident != NULL) {
        if (PyDict_DelItem(s->markers, ident))
            goto bail;
        Py_CLEAR(ident);
    }
    if (s->indent != Py_None) {
        Py_CLEAR(new_newline_indent);
        Py_CLEAR(separator_indent);

        if (!first) {
            if (_PyUnicodeWriter_WriteStr(writer, newline_indent) < 0) {
                goto bail;
            }
        }
    }

    if (json_write_char_fast(writer, '}'))
        goto bail;
    return 0;

bail:
    if (used_fast_marker) {
        fm->depth--;
        Py_DECREF(dct);
    }
    Py_XDECREF(items);
    Py_XDECREF(ident);
    Py_XDECREF(separator_indent);
    Py_XDECREF(new_newline_indent);
    return -1;
}

static int
encoder_listencode_list(PyEncoderObject *s, _PyUnicodeWriter *writer,
                        PyObject *seq, PyObject *newline_indent,
                        JsonFastMarkers *fm)
{
    PyObject *ident = NULL;
    PyObject *s_fast = NULL;
    Py_ssize_t i;
    bool used_fast_marker = false;
    bool is_exact_list = PyList_CheckExact(seq);
    bool is_exact_tuple = !is_exact_list && PyTuple_CheckExact(seq);
    PyObject *new_newline_indent = NULL;
    PyObject *separator_indent = NULL;

    if (is_exact_list) {
        if (PyList_GET_SIZE(seq) == 0) {
            return json_write_ascii_fast(writer, "[]", 2);
        }
        s_fast = Py_NewRef(seq);
    }
    else if (is_exact_tuple) {
        if (PyTuple_GET_SIZE(seq) == 0) {
            return json_write_ascii_fast(writer, "[]", 2);
        }
        s_fast = Py_NewRef(seq);
    }
    else {
        if (fm != NULL && !fm->synced) {
            if (json_markers_sync(s, fm) < 0)
                return -1;
        }
        s_fast = PySequence_Fast(seq, "_iterencode_list needs a sequence");
        if (s_fast == NULL)
            return -1;
        if (PySequence_Fast_GET_SIZE(s_fast) == 0) {
            Py_DECREF(s_fast);
            return json_write_ascii_fast(writer, "[]", 2);
        }
    }

    if (s->markers != Py_None) {
        if (fm != NULL && !fm->synced) {
            for (int mi = 0; mi < fm->depth; mi++) {
                if (fm->stack[mi] == seq) {
                    PyErr_SetString(PyExc_ValueError, "Circular reference detected");
                    goto bail;
                }
            }
            if (fm->depth < JSON_FAST_MARKERS_CAP) {
                fm->stack[fm->depth++] = Py_NewRef(seq);
                used_fast_marker = true;
            }
            else if (json_markers_sync(s, fm) < 0) {
                goto bail;
            }
        }
        if (!used_fast_marker) {
            int has_key;
            ident = PyLong_FromVoidPtr(seq);
            if (ident == NULL)
                goto bail;
            has_key = PyDict_Contains(s->markers, ident);
            if (has_key) {
                if (has_key != -1)
                    PyErr_SetString(PyExc_ValueError, "Circular reference detected");
                goto bail;
            }
            if (PyDict_SetItem(s->markers, ident, seq)) {
                goto bail;
            }
        }
    }

    if (json_write_char_fast(writer, '['))
        goto bail;

    PyObject *separator = s->item_separator; // borrowed reference
    if (s->indent != Py_None) {
        new_newline_indent = PyUnicode_Concat(newline_indent, s->indent);
        if (new_newline_indent == NULL) {
            goto bail;
        }

        if (_PyUnicodeWriter_WriteStr(writer, new_newline_indent) < 0) {
            goto bail;
        }

        separator_indent = PyUnicode_Concat(separator, new_newline_indent);
        if (separator_indent == NULL) {
            goto bail;
        }
        separator = separator_indent; // assign separator with borrowed reference
    }
    if (is_exact_list) {
        if (s->indent == Py_None && s->fast_encode != NULL &&
            PyUnicode_IS_ASCII(separator) &&
            PyUnicode_GET_LENGTH(separator) <= 16)
        {
            const Py_UCS1 *sep_data = PyUnicode_1BYTE_DATA(separator);
            Py_ssize_t sep_len = PyUnicode_GET_LENGTH(separator);
            bool ensure_ascii = (s->fast_encode == (PyCFunction)py_encode_basestring_ascii);
            const uint8_t *esc_lut = ensure_ascii ? json_esc_ascii_lut : json_esc_utf8_lut;

            for (i = 0; i < PyList_GET_SIZE(s_fast); i++) {
                PyObject *obj = PyList_GET_ITEM(s_fast, i);
                if (writer->kind == PyUnicode_1BYTE_KIND) {
                    if (PyLong_CheckExact(obj) &&
                        _PyLong_IsCompact((const PyLongObject *)obj))
                    {
                        if (sep_len + 24 > writer->size - writer->pos) {
                            if (json_writer_reserve(writer, sep_len + 24, 127) < 0)
                                goto bail;
                        }
                        if (writer->kind == PyUnicode_1BYTE_KIND) {
                            Py_UCS1 *p = (Py_UCS1 *)writer->data + writer->pos;
                            if (i) {
                                p = json_copy_short_sep(p, sep_data, sep_len);
                            }
                            int n = json_write_compact_int_1byte(
                                p, (int64_t)_PyLong_CompactValue((const PyLongObject *)obj));
                            writer->pos = (p + n) - (Py_UCS1 *)writer->data;
                            continue;
                        }
                    }
#ifdef _PY_HAVE_FAST_FLOAT
                    else if (PyFloat_CheckExact(obj)) {
                        double dval = PyFloat_AS_DOUBLE(obj);
                        if (Py_IS_FINITE(dval)) {
                            if (sep_len + 32 > writer->size - writer->pos) {
                                if (json_writer_reserve(writer, sep_len + 32, 127) < 0)
                                    goto bail;
                            }
                            if (writer->kind == PyUnicode_1BYTE_KIND) {
                                Py_UCS1 *p = (Py_UCS1 *)writer->data + writer->pos;
                                if (i) {
                                    p = json_copy_short_sep(p, sep_data, sep_len);
                                }
                                int n = _py_schubfach_format_repr(dval, (char *)p);
                                writer->pos = (p + n) - (Py_UCS1 *)writer->data;
                                continue;
                            }
                        }
                    }
#endif
                    else if (PyUnicode_CheckExact(obj) &&
                             PyUnicode_KIND(obj) == PyUnicode_1BYTE_KIND)
                    {
                        Py_ssize_t slen = PyUnicode_GET_LENGTH(obj);
                        Py_UCS4 smax = ensure_ascii ? 127 : PyUnicode_MAX_CHAR_VALUE(obj);
                        if (slen <= 32 && smax <= writer->maxchar) {
                            if (sep_len + slen + 2 > writer->size - writer->pos) {
                                if (json_writer_reserve(writer, sep_len + slen + 2, smax) < 0)
                                    goto bail;
                            }
                            if (writer->kind == PyUnicode_1BYTE_KIND) {
                                const Py_UCS1 *sdata = PyUnicode_1BYTE_DATA(obj);
                                Py_UCS1 *p = (Py_UCS1 *)writer->data + writer->pos;
                                if (i) {
                                    p = json_copy_short_sep(p, sep_data, sep_len);
                                }
                                p[0] = '"';
                                Py_ssize_t si = 0;
                                for (; si < slen; si++) {
                                    Py_UCS1 sc = sdata[si];
                                    if (esc_lut[sc]) {
                                        break;
                                    }
                                    p[si + 1] = sc;
                                }
                                if (si == slen) {
                                    p[slen + 1] = '"';
                                    writer->pos = (p + slen + 2) - (Py_UCS1 *)writer->data;
                                    continue;
                                }
                                writer->pos = (p + si + 1) - (Py_UCS1 *)writer->data;
                                if (encoder_write_string_1byte_escaped(
                                        writer, sdata, si, slen, ensure_ascii, smax) < 0)
                                    goto bail;
                                continue;
                            }
                        }
                    }
                    else if (obj == Py_True || obj == Py_False || obj == Py_None) {
                        if (sep_len + 5 > writer->size - writer->pos) {
                            if (json_writer_reserve(writer, sep_len + 5, 127) < 0)
                                goto bail;
                        }
                        if (writer->kind == PyUnicode_1BYTE_KIND) {
                            Py_UCS1 *p = (Py_UCS1 *)writer->data + writer->pos;
                            if (i) {
                                p = json_copy_short_sep(p, sep_data, sep_len);
                            }
                            if (obj == Py_True) {
                                memcpy(p, "true", 4);
                                p += 4;
                            }
                            else if (obj == Py_False) {
                                memcpy(p, "false", 5);
                                p += 5;
                            }
                            else {
                                memcpy(p, "null", 4);
                                p += 4;
                            }
                            writer->pos = p - (Py_UCS1 *)writer->data;
                            continue;
                        }
                    }
                }
                if (i) {
                    if (json_write_sep_fast(writer, separator) < 0)
                        goto bail;
                }
                if (encoder_listencode_obj(s, writer, obj, NULL, fm))
                    goto bail;
            }
        }
        else {
            for (i = 0; i < PyList_GET_SIZE(s_fast); i++) {
                PyObject *obj = PyList_GET_ITEM(s_fast, i);
                if (i) {
                    if (json_write_sep_fast(writer, separator) < 0)
                        goto bail;
                }
                if (encoder_listencode_obj(s, writer, obj, new_newline_indent, fm))
                    goto bail;
            }
        }
    }
    else if (is_exact_tuple) {
        Py_ssize_t len = PyTuple_GET_SIZE(s_fast);
        for (i = 0; i < len; i++) {
            PyObject *obj = PyTuple_GET_ITEM(s_fast, i);
            if (i) {
                if (json_write_sep_fast(writer, separator) < 0)
                    goto bail;
            }
            if (encoder_listencode_obj(s, writer, obj, new_newline_indent, fm))
                goto bail;
        }
    }
    else {
        for (i = 0; i < PySequence_Fast_GET_SIZE(s_fast); i++) {
            PyObject *obj = PySequence_Fast_GET_ITEM(s_fast, i);
            if (i) {
                if (json_write_sep_fast(writer, separator) < 0)
                    goto bail;
            }
            if (encoder_listencode_obj(s, writer, obj, new_newline_indent, fm))
                goto bail;
        }
    }
    if (used_fast_marker) {
        fm->depth--;
        used_fast_marker = false;
        if (fm->synced) {
            ident = PyLong_FromVoidPtr(seq);
            if (ident == NULL || PyDict_DelItem(s->markers, ident)) {
                Py_DECREF(seq);
                goto bail;
            }
            Py_CLEAR(ident);
        }
        Py_DECREF(seq);
    }
    else if (ident != NULL) {
        if (PyDict_DelItem(s->markers, ident))
            goto bail;
        Py_CLEAR(ident);
    }

    if (s->indent != Py_None) {
        Py_CLEAR(new_newline_indent);
        Py_CLEAR(separator_indent);
        if (_PyUnicodeWriter_WriteStr(writer, newline_indent) < 0) {
            goto bail;
        }
    }

    if (json_write_char_fast(writer, ']'))
        goto bail;
    Py_DECREF(s_fast);
    return 0;

bail:
    if (used_fast_marker) {
        fm->depth--;
        Py_DECREF(seq);
    }
    Py_XDECREF(ident);
    Py_DECREF(s_fast);
    Py_XDECREF(separator_indent);
    Py_XDECREF(new_newline_indent);
    return -1;
}

static void
encoder_dealloc(PyObject *self)
{
    PyTypeObject *tp = Py_TYPE(self);
    /* bpo-31095: UnTrack is needed before calling any callbacks */
    PyObject_GC_UnTrack(self);
    encoder_clear((PyEncoderObject *)self);
    tp->tp_free(self);
    Py_DECREF(tp);
}

static int
encoder_traverse(PyEncoderObject *self, visitproc visit, void *arg)
{
    Py_VISIT(Py_TYPE(self));
    Py_VISIT(self->markers);
    Py_VISIT(self->defaultfn);
    Py_VISIT(self->encoder);
    Py_VISIT(self->indent);
    Py_VISIT(self->key_separator);
    Py_VISIT(self->item_separator);
    return 0;
}

static int
encoder_clear(PyEncoderObject *self)
{
    /* Deallocate Encoder */
    Py_CLEAR(self->markers);
    Py_CLEAR(self->defaultfn);
    Py_CLEAR(self->encoder);
    Py_CLEAR(self->indent);
    Py_CLEAR(self->key_separator);
    Py_CLEAR(self->item_separator);
    return 0;
}

PyDoc_STRVAR(encoder_doc, "Encoder(markers, default, encoder, indent, key_separator, item_separator, sort_keys, skipkeys, allow_nan)");

static PyType_Slot PyEncoderType_slots[] = {
    {Py_tp_doc, (void *)encoder_doc},
    {Py_tp_dealloc, encoder_dealloc},
    {Py_tp_call, encoder_call},
    {Py_tp_traverse, encoder_traverse},
    {Py_tp_clear, encoder_clear},
    {Py_tp_members, encoder_members},
    {Py_tp_new, encoder_new},
    {0, 0}
};

static PyType_Spec PyEncoderType_spec = {
    .name = "_json.Encoder",
    .basicsize = sizeof(PyEncoderObject),
    .itemsize = 0,
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .slots = PyEncoderType_slots
};

static PyMethodDef speedups_methods[] = {
    {"encode_basestring_ascii",
        (PyCFunction)py_encode_basestring_ascii,
        METH_O,
        pydoc_encode_basestring_ascii},
    {"encode_basestring",
        (PyCFunction)py_encode_basestring,
        METH_O,
        pydoc_encode_basestring},
    {"scanstring",
        (PyCFunction)py_scanstring,
        METH_VARARGS,
        pydoc_scanstring},
    {NULL, NULL, 0, NULL}
};

PyDoc_STRVAR(module_doc,
"json speedups\n");

static int
_json_exec(PyObject *module)
{
    PyObject *PyScannerType = PyType_FromSpec(&PyScannerType_spec);
    if (PyModule_Add(module, "make_scanner", PyScannerType) < 0) {
        return -1;
    }

    PyObject *PyEncoderType = PyType_FromSpec(&PyEncoderType_spec);
    if (PyModule_Add(module, "make_encoder", PyEncoderType) < 0) {
        return -1;
    }

    return 0;
}

static PyModuleDef_Slot _json_slots[] = {
    {Py_mod_exec, _json_exec},
    {Py_mod_multiple_interpreters, Py_MOD_PER_INTERPRETER_GIL_SUPPORTED},
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
    {0, NULL}
};

static struct PyModuleDef jsonmodule = {
    .m_base = PyModuleDef_HEAD_INIT,
    .m_name = "_json",
    .m_doc = module_doc,
    .m_methods = speedups_methods,
    .m_slots = _json_slots,
};

PyMODINIT_FUNC
PyInit__json(void)
{
    return PyModuleDef_Init(&jsonmodule);
}
