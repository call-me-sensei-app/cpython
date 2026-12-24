/* stringlib: split implementation */

#ifndef STRINGLIB_FASTSEARCH_H
#error must include "stringlib/fastsearch.h" before including this module
#endif

/* Overallocate the initial list to reduce the number of reallocs for small
   split sizes.  Eg, "A A A A A A A A A A".split() (10 elements) has three
   resizes, to sizes 4, 8, then 16.  Most observed string splits are for human
   text (roughly 11 words per line) and field delimited data (usually 1-10
   fields).  For large strings the split algorithms are bandwidth limited
   so increasing the preallocation likely will not improve things.*/

#define MAX_PREALLOC 12

/* 5 splits gives 6 elements */
#define PREALLOC_SIZE(maxsplit) \
    (maxsplit >= MAX_PREALLOC ? MAX_PREALLOC : maxsplit+1)

#define SPLIT_APPEND(data, left, right)         \
    sub = STRINGLIB_NEW((data) + (left),        \
                        (right) - (left));      \
    if (sub == NULL)                            \
        goto onError;                           \
    if (PyList_Append(list, sub)) {             \
        Py_DECREF(sub);                         \
        goto onError;                           \
    }                                           \
    else                                        \
        Py_DECREF(sub);

#define SPLIT_ADD(data, left, right) {          \
    sub = STRINGLIB_NEW((data) + (left),        \
                        (right) - (left));      \
    if (sub == NULL)                            \
        goto onError;                           \
    if (count < MAX_PREALLOC) {                 \
        PyList_SET_ITEM(list, count, sub);      \
    } else {                                    \
        if (PyList_Append(list, sub)) {         \
            Py_DECREF(sub);                     \
            goto onError;                       \
        }                                       \
        else                                    \
            Py_DECREF(sub);                     \
    }                                           \
    count++; }


/* Always force the list to the expected size. */
#define FIX_PREALLOC_SIZE(list) Py_SET_SIZE(list, count)

#if STRINGLIB_SIZEOF_CHAR == 1 && defined(STRINGLIB_SIMD_SSE2)
static inline int
STRINGLIB(simd_ctz32)(unsigned int mask)
{
#  ifdef _MSC_VER
    unsigned long bit_ul;
    _BitScanForward(&bit_ul, mask);
    return (int)bit_ul;
#  else
    return __builtin_ctz(mask);
#  endif
}
#endif

Py_LOCAL_INLINE(PyObject *)
STRINGLIB(split_whitespace)(PyObject* str_obj,
                           const STRINGLIB_CHAR* str, Py_ssize_t str_len,
                           Py_ssize_t maxcount)
{
    Py_ssize_t i, j, count=0;
    PyObject *list = PyList_New(PREALLOC_SIZE(maxcount));
    PyObject *sub;

    if (list == NULL)
        return NULL;

    i = j = 0;
#if STRINGLIB_SIZEOF_CHAR == 1 && (defined(STRINGLIB_SIMD_NEON) || defined(STRINGLIB_SIMD_SSE2))
    if (str_len >= 16 && maxcount > 0) {
        const uint8_t *u = (const uint8_t *)str;
        Py_ssize_t pos = 0;
        Py_ssize_t tok = -1;
#  if defined(STRINGLIB_SIMD_NEON)
        const uint8x16_t v09 = vdupq_n_u8(0x09);
        const uint8x16_t v04 = vdupq_n_u8(0x04);
#    if STRINGLIB_IS_UNICODE
        const uint8x16_t v1c = vdupq_n_u8(0x1C);
#      if STRINGLIB_MAX_CHAR > 0x7Fu
        const uint8x16_t v85 = vdupq_n_u8(0x85);
        const uint8x16_t va0 = vdupq_n_u8(0xA0);
#      endif
#    else
        const uint8x16_t v20 = vdupq_n_u8(0x20);
#    endif
        while (pos + 16 <= str_len) {
            uint8x16_t v = vld1q_u8(u + pos);
            uint8x16_t is_ws = vcleq_u8(vsubq_u8(v, v09), v04);
#    if STRINGLIB_IS_UNICODE
            is_ws = vorrq_u8(is_ws, vcleq_u8(vsubq_u8(v, v1c), v04));
#      if STRINGLIB_MAX_CHAR > 0x7Fu
            is_ws = vorrq_u8(is_ws, vorrq_u8(vceqq_u8(v, v85), vceqq_u8(v, va0)));
#      endif
#    else
            is_ws = vorrq_u8(is_ws, vceqq_u8(v, v20));
#    endif
            uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(is_ws), 4);
            uint64_t ws_mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
            uint64_t non_ws = ~ws_mask;
            if (tok >= 0) {
                if (ws_mask == 0) {
                    pos += 16;
                    continue;
                }
                int lane = __builtin_ctzll(ws_mask) >> 2;
                SPLIT_ADD(str, tok, pos + lane);
                maxcount--;
                tok = -1;
                if (maxcount == 0) {
                    i = pos + lane;
                    goto after_simd_ws;
                }
                if (lane == 15) {
                    pos += 16;
                    continue;
                }
                non_ws &= (~UINT64_C(0) << ((lane + 1) * 4));
            }
            while (non_ws != 0) {
                int start_lane = __builtin_ctzll(non_ws) >> 2;
                tok = pos + start_lane;
                if (start_lane == 15) {
                    break;
                }
                uint64_t ws_after = ws_mask & (~UINT64_C(0) << ((start_lane + 1) * 4));
                if (ws_after == 0) {
                    break;
                }
                int end_lane = __builtin_ctzll(ws_after) >> 2;
                SPLIT_ADD(str, tok, pos + end_lane);
                maxcount--;
                tok = -1;
                if (maxcount == 0) {
                    i = pos + end_lane;
                    goto after_simd_ws;
                }
                if (end_lane == 15) {
                    break;
                }
                non_ws &= (~UINT64_C(0) << ((end_lane + 1) * 4));
            }
            pos += 16;
        }
#  else /* STRINGLIB_SIMD_SSE2 */
        const __m128i v_lim = _mm_set1_epi8((char)-123);
        const __m128i v_b09 = _mm_set1_epi8((char)(0x80 - 0x09));
#    if STRINGLIB_IS_UNICODE
        const __m128i v_b1c = _mm_set1_epi8((char)(0x80 - 0x1C));
#      if STRINGLIB_MAX_CHAR > 0x7Fu
        const __m128i v85 = _mm_set1_epi8((char)0x85);
        const __m128i va0 = _mm_set1_epi8((char)0xA0);
#      endif
#    else
        const __m128i v20 = _mm_set1_epi8(0x20);
#    endif
        while (pos + 16 <= str_len) {
            __m128i v = _mm_loadu_si128((const __m128i *)(u + pos));
            __m128i is_ws = _mm_cmpgt_epi8(v_lim, _mm_add_epi8(v, v_b09));
#    if STRINGLIB_IS_UNICODE
            is_ws = _mm_or_si128(is_ws, _mm_cmpgt_epi8(v_lim, _mm_add_epi8(v, v_b1c)));
#      if STRINGLIB_MAX_CHAR > 0x7Fu
            is_ws = _mm_or_si128(is_ws,
                                 _mm_or_si128(_mm_cmpeq_epi8(v, v85),
                                              _mm_cmpeq_epi8(v, va0)));
#      endif
#    else
            is_ws = _mm_or_si128(is_ws, _mm_cmpeq_epi8(v, v20));
#    endif
            unsigned int ws_mask = (unsigned int)_mm_movemask_epi8(is_ws);
            unsigned int non_ws = ws_mask ^ 0xFFFFU;
            if (tok >= 0) {
                if (ws_mask == 0) {
                    pos += 16;
                    continue;
                }
                int lane = STRINGLIB(simd_ctz32)(ws_mask);
                SPLIT_ADD(str, tok, pos + lane);
                maxcount--;
                tok = -1;
                if (maxcount == 0) {
                    i = pos + lane;
                    goto after_simd_ws;
                }
                if (lane == 15) {
                    pos += 16;
                    continue;
                }
                non_ws &= (~0U << (lane + 1));
            }
            while (non_ws != 0) {
                int start_lane = STRINGLIB(simd_ctz32)(non_ws);
                tok = pos + start_lane;
                if (start_lane == 15) {
                    break;
                }
                unsigned int ws_after = ws_mask & (~0U << (start_lane + 1));
                if (ws_after == 0) {
                    break;
                }
                int end_lane = STRINGLIB(simd_ctz32)(ws_after);
                SPLIT_ADD(str, tok, pos + end_lane);
                maxcount--;
                tok = -1;
                if (maxcount == 0) {
                    i = pos + end_lane;
                    goto after_simd_ws;
                }
                if (end_lane == 15) {
                    break;
                }
                non_ws &= (~0U << (end_lane + 1));
            }
            pos += 16;
        }
#  endif
        i = pos;
        if (tok >= 0) {
            while (i < str_len && !STRINGLIB_ISSPACE(str[i]))
                i++;
#if !STRINGLIB_MUTABLE
            if (tok == 0 && i == str_len && STRINGLIB_CHECK_EXACT(str_obj)) {
                /* No whitespace in str_obj, so just use it as list[0] */
                Py_INCREF(str_obj);
                PyList_SET_ITEM(list, 0, (PyObject *)str_obj);
                count++;
                maxcount = 0;
                i = str_len;
            }
            else
#endif
            {
                SPLIT_ADD(str, tok, i);
                maxcount--;
            }
        }
    }
after_simd_ws:
#endif
    while (maxcount-- > 0) {
        while (i < str_len && STRINGLIB_ISSPACE(str[i]))
            i++;
        if (i == str_len) break;
        j = i; i++;
        while (i < str_len && !STRINGLIB_ISSPACE(str[i]))
            i++;
#if !STRINGLIB_MUTABLE
        if (j == 0 && i == str_len && STRINGLIB_CHECK_EXACT(str_obj)) {
            /* No whitespace in str_obj, so just use it as list[0] */
            Py_INCREF(str_obj);
            PyList_SET_ITEM(list, 0, (PyObject *)str_obj);
            count++;
            break;
        }
#endif
        SPLIT_ADD(str, j, i);
    }

    if (i < str_len) {
        /* Only occurs when maxcount was reached */
        /* Skip any remaining whitespace and copy to end of string */
        while (i < str_len && STRINGLIB_ISSPACE(str[i]))
            i++;
        if (i != str_len)
            SPLIT_ADD(str, i, str_len);
    }
    FIX_PREALLOC_SIZE(list);
    return list;

  onError:
    Py_DECREF(list);
    return NULL;
}

Py_LOCAL_INLINE(PyObject *)
STRINGLIB(split_char)(PyObject* str_obj,
                     const STRINGLIB_CHAR* str, Py_ssize_t str_len,
                     const STRINGLIB_CHAR ch,
                     Py_ssize_t maxcount)
{
    Py_ssize_t i, j, count=0;
    PyObject *list = PyList_New(PREALLOC_SIZE(maxcount));
    PyObject *sub;

    if (list == NULL)
        return NULL;

    i = j = 0;
#if STRINGLIB_SIZEOF_CHAR == 1 && (defined(STRINGLIB_SIMD_NEON) || defined(STRINGLIB_SIMD_SSE2))
    if (str_len >= 16 && maxcount > 0) {
        const uint8_t *u = (const uint8_t *)str;
        Py_ssize_t pos = 0;
#  if defined(STRINGLIB_SIMD_NEON)
        const uint8x16_t vch = vdupq_n_u8((uint8_t)ch);
        while (pos + 16 <= str_len && maxcount > 0) {
            uint8x16_t eq = vceqq_u8(vld1q_u8(u + pos), vch);
            uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
            uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
            while (mask != 0 && maxcount > 0) {
                int bit = __builtin_ctzll(mask);
                j = pos + (bit >> 2);
                SPLIT_ADD(str, i, j);
                i = j + 1;
                maxcount--;
                mask &= ~(UINT64_C(0xF) << (bit & ~3));
            }
            pos += 16;
        }
#  else /* STRINGLIB_SIMD_SSE2 */
        const __m128i vch = _mm_set1_epi8((char)ch);
        while (pos + 16 <= str_len && maxcount > 0) {
            int mask = _mm_movemask_epi8(
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(u + pos)), vch));
            while (mask != 0 && maxcount > 0) {
#    ifdef _MSC_VER
                unsigned long bit_ul;
                _BitScanForward(&bit_ul, (unsigned long)mask);
                int bit = (int)bit_ul;
#    else
                int bit = __builtin_ctz((unsigned int)mask);
#    endif
                j = pos + bit;
                SPLIT_ADD(str, i, j);
                i = j + 1;
                maxcount--;
                mask &= (mask - 1);
            }
            pos += 16;
        }
#  endif
        j = (i > pos) ? i : pos;
    }
#endif
    while ((j < str_len) && (maxcount-- > 0)) {
        for(; j < str_len; j++) {
            /* I found that using memchr makes no difference */
            if (str[j] == ch) {
                SPLIT_ADD(str, i, j);
                i = j = j + 1;
                break;
            }
        }
    }
#if !STRINGLIB_MUTABLE
    if (count == 0 && STRINGLIB_CHECK_EXACT(str_obj)) {
        /* ch not in str_obj, so just use str_obj as list[0] */
        Py_INCREF(str_obj);
        PyList_SET_ITEM(list, 0, (PyObject *)str_obj);
        count++;
    } else
#endif
    if (i <= str_len) {
        SPLIT_ADD(str, i, str_len);
    }
    FIX_PREALLOC_SIZE(list);
    return list;

  onError:
    Py_DECREF(list);
    return NULL;
}

Py_LOCAL_INLINE(PyObject *)
STRINGLIB(split)(PyObject* str_obj,
                const STRINGLIB_CHAR* str, Py_ssize_t str_len,
                const STRINGLIB_CHAR* sep, Py_ssize_t sep_len,
                Py_ssize_t maxcount)
{
    Py_ssize_t i, j, pos, count=0;
    PyObject *list, *sub;

    if (sep_len == 0) {
        PyErr_SetString(PyExc_ValueError, "empty separator");
        return NULL;
    }
    else if (sep_len == 1)
        return STRINGLIB(split_char)(str_obj, str, str_len, sep[0], maxcount);

    list = PyList_New(PREALLOC_SIZE(maxcount));
    if (list == NULL)
        return NULL;

    i = j = 0;
    while (maxcount-- > 0) {
        pos = FASTSEARCH(str+i, str_len-i, sep, sep_len, -1, FAST_SEARCH);
        if (pos < 0)
            break;
        j = i + pos;
        SPLIT_ADD(str, i, j);
        i = j + sep_len;
    }
#if !STRINGLIB_MUTABLE
    if (count == 0 && STRINGLIB_CHECK_EXACT(str_obj)) {
        /* No match in str_obj, so just use it as list[0] */
        Py_INCREF(str_obj);
        PyList_SET_ITEM(list, 0, (PyObject *)str_obj);
        count++;
    } else
#endif
    {
        SPLIT_ADD(str, i, str_len);
    }
    FIX_PREALLOC_SIZE(list);
    return list;

  onError:
    Py_DECREF(list);
    return NULL;
}

Py_LOCAL_INLINE(PyObject *)
STRINGLIB(rsplit_whitespace)(PyObject* str_obj,
                            const STRINGLIB_CHAR* str, Py_ssize_t str_len,
                            Py_ssize_t maxcount)
{
    Py_ssize_t i, j, count=0;
    PyObject *list = PyList_New(PREALLOC_SIZE(maxcount));
    PyObject *sub;

    if (list == NULL)
        return NULL;

    i = j = str_len - 1;
    while (maxcount-- > 0) {
        while (i >= 0 && STRINGLIB_ISSPACE(str[i]))
            i--;
        if (i < 0) break;
        j = i; i--;
        while (i >= 0 && !STRINGLIB_ISSPACE(str[i]))
            i--;
#if !STRINGLIB_MUTABLE
        if (j == str_len - 1 && i < 0 && STRINGLIB_CHECK_EXACT(str_obj)) {
            /* No whitespace in str_obj, so just use it as list[0] */
            Py_INCREF(str_obj);
            PyList_SET_ITEM(list, 0, (PyObject *)str_obj);
            count++;
            break;
        }
#endif
        SPLIT_ADD(str, i + 1, j + 1);
    }

    if (i >= 0) {
        /* Only occurs when maxcount was reached */
        /* Skip any remaining whitespace and copy to beginning of string */
        while (i >= 0 && STRINGLIB_ISSPACE(str[i]))
            i--;
        if (i >= 0)
            SPLIT_ADD(str, 0, i + 1);
    }
    FIX_PREALLOC_SIZE(list);
    if (PyList_Reverse(list) < 0)
        goto onError;
    return list;

  onError:
    Py_DECREF(list);
    return NULL;
}

Py_LOCAL_INLINE(PyObject *)
STRINGLIB(rsplit_char)(PyObject* str_obj,
                      const STRINGLIB_CHAR* str, Py_ssize_t str_len,
                      const STRINGLIB_CHAR ch,
                      Py_ssize_t maxcount)
{
    Py_ssize_t i, j, count=0;
    PyObject *list = PyList_New(PREALLOC_SIZE(maxcount));
    PyObject *sub;

    if (list == NULL)
        return NULL;

    i = j = str_len - 1;
    while ((i >= 0) && (maxcount-- > 0)) {
        for(; i >= 0; i--) {
            if (str[i] == ch) {
                SPLIT_ADD(str, i + 1, j + 1);
                j = i = i - 1;
                break;
            }
        }
    }
#if !STRINGLIB_MUTABLE
    if (count == 0 && STRINGLIB_CHECK_EXACT(str_obj)) {
        /* ch not in str_obj, so just use str_obj as list[0] */
        Py_INCREF(str_obj);
        PyList_SET_ITEM(list, 0, (PyObject *)str_obj);
        count++;
    } else
#endif
    if (j >= -1) {
        SPLIT_ADD(str, 0, j + 1);
    }
    FIX_PREALLOC_SIZE(list);
    if (PyList_Reverse(list) < 0)
        goto onError;
    return list;

  onError:
    Py_DECREF(list);
    return NULL;
}

Py_LOCAL_INLINE(PyObject *)
STRINGLIB(rsplit)(PyObject* str_obj,
                 const STRINGLIB_CHAR* str, Py_ssize_t str_len,
                 const STRINGLIB_CHAR* sep, Py_ssize_t sep_len,
                 Py_ssize_t maxcount)
{
    Py_ssize_t j, pos, count=0;
    PyObject *list, *sub;

    if (sep_len == 0) {
        PyErr_SetString(PyExc_ValueError, "empty separator");
        return NULL;
    }
    else if (sep_len == 1)
        return STRINGLIB(rsplit_char)(str_obj, str, str_len, sep[0], maxcount);

    list = PyList_New(PREALLOC_SIZE(maxcount));
    if (list == NULL)
        return NULL;

    j = str_len;
    while (maxcount-- > 0) {
        pos = FASTSEARCH(str, j, sep, sep_len, -1, FAST_RSEARCH);
        if (pos < 0)
            break;
        SPLIT_ADD(str, pos + sep_len, j);
        j = pos;
    }
#if !STRINGLIB_MUTABLE
    if (count == 0 && STRINGLIB_CHECK_EXACT(str_obj)) {
        /* No match in str_obj, so just use it as list[0] */
        Py_INCREF(str_obj);
        PyList_SET_ITEM(list, 0, (PyObject *)str_obj);
        count++;
    } else
#endif
    {
        SPLIT_ADD(str, 0, j);
    }
    FIX_PREALLOC_SIZE(list);
    if (PyList_Reverse(list) < 0)
        goto onError;
    return list;

  onError:
    Py_DECREF(list);
    return NULL;
}

Py_LOCAL_INLINE(PyObject *)
STRINGLIB(splitlines)(PyObject* str_obj,
                     const STRINGLIB_CHAR* str, Py_ssize_t str_len,
                     int keepends)
{
    /* This does not use the preallocated list because splitlines is
       usually run with hundreds of newlines.  The overhead of
       switching between PyList_SET_ITEM and append causes about a
       2-3% slowdown for that common case.  A smarter implementation
       could move the if check out, so the SET_ITEMs are done first
       and the appends only done when the prealloc buffer is full.
       That's too much work for little gain.*/

    Py_ssize_t i;
    Py_ssize_t j;
    PyObject *list = PyList_New(0);
    PyObject *sub;

    if (list == NULL)
        return NULL;

    for (i = j = 0; i < str_len; ) {
        Py_ssize_t eol;

        /* Find a line and append it */
        while (i < str_len && !STRINGLIB_ISLINEBREAK(str[i]))
            i++;

        /* Skip the line break reading CRLF as one line break */
        eol = i;
        if (i < str_len) {
            if (str[i] == '\r' && i + 1 < str_len && str[i+1] == '\n')
                i += 2;
            else
                i++;
            if (keepends)
                eol = i;
        }
#if !STRINGLIB_MUTABLE
        if (j == 0 && eol == str_len && STRINGLIB_CHECK_EXACT(str_obj)) {
            /* No linebreak in str_obj, so just use it as list[0] */
            if (PyList_Append(list, str_obj))
                goto onError;
            break;
        }
#endif
        SPLIT_APPEND(str, j, eol);
        j = i;
    }
    return list;

  onError:
    Py_DECREF(list);
    return NULL;
}

