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

#if STRINGLIB_IS_UNICODE && STRINGLIB_MAX_CHAR == 0x7Fu
#  define SPLIT_NEW(data, len) unicode_split_new_ascii((const Py_UCS1 *)(data), (len))
#elif STRINGLIB_IS_UNICODE && STRINGLIB_MAX_CHAR == 0xFFu
#  define SPLIT_NEW(data, len) unicode_split_new_ucs1((const Py_UCS1 *)(data), (len))
#else
#  define SPLIT_NEW(data, len) STRINGLIB_NEW((data), (len))
#endif

#define SPLIT_APPEND(data, left, right)         \
    sub = SPLIT_NEW((data) + (left),            \
                    (right) - (left));          \
    if (sub == NULL)                            \
        goto onError;                           \
    if (_PyList_AppendTakeRef((PyListObject *)list, sub) < 0) \
        goto onError;

#define SPLIT_ADD(data, left, right) {          \
    sub = SPLIT_NEW((data) + (left),            \
                    (right) - (left));          \
    if (sub == NULL)                            \
        goto onError;                           \
    if (count < MAX_PREALLOC) {                 \
        PyList_SET_ITEM(list, count, sub);      \
    } else {                                    \
        if (_PyList_AppendTakeRef((PyListObject *)list, sub) < 0) \
            goto onError;                       \
    }                                           \
    count++; }


/* Always force the list to the expected size. */
#define FIX_PREALLOC_SIZE(list) Py_SET_SIZE(list, count)

#if STRINGLIB_IS_UNICODE && STRINGLIB_SIZEOF_CHAR == 1
#  define SPLIT_TOK_CACHE_SIZE 256
#  define SPLIT_TOK_CACHE_MASK (SPLIT_TOK_CACHE_SIZE - 1)
#  define SPLIT_TOK_CACHE_MAXLEN 24

typedef struct {
    PyObject **slots;
    unsigned int probes;
    unsigned int hits;
} STRINGLIB(SplitTokCache);

static inline PyObject *
STRINGLIB(split_new_cached)(STRINGLIB(SplitTokCache) *tc,
                            const Py_UCS1 *s, Py_ssize_t len)
{
    if (len >= 2 && len <= SPLIT_TOK_CACHE_MAXLEN) {
        uint32_t h = ((uint32_t)s[0] * 31U) ^
                     ((uint32_t)s[len - 1] * 131U) ^
                     ((uint32_t)s[len >> 1] * 17U) ^
                     ((uint32_t)len * 257U);
        size_t slot = (size_t)((h ^ (h >> 8)) & SPLIT_TOK_CACHE_MASK);
        PyObject *cand = tc->slots[slot];
        if (cand != NULL && PyUnicode_GET_LENGTH(cand) == len) {
            const Py_UCS1 *cdata = PyUnicode_1BYTE_DATA(cand);
            if (cdata[0] == s[0] && memcmp(cdata, s, (size_t)len) == 0) {
                tc->hits++;
                return Py_NewRef(cand);
            }
        }
        PyObject *sub = SPLIT_NEW(s, len);
        if (sub != NULL) {
            tc->slots[slot] = sub;
            if (++tc->probes == 64U && tc->hits < 4U) {
                /* Low reuse (unique tokens): disable cache to avoid probe/miss overhead. */
                tc->slots = NULL;
            }
        }
        return sub;
    }
    return SPLIT_NEW(s, len);
}
#  define SPLIT_DECL_CACHE(n_est)                               \
       PyObject *tok_cache_buf[SPLIT_TOK_CACHE_SIZE];           \
       STRINGLIB(SplitTokCache) tok_cache = {NULL, 0U, 0U};     \
       if ((n_est) >= 32) {                                     \
           memset(tok_cache_buf, 0, sizeof(tok_cache_buf));     \
           tok_cache.slots = tok_cache_buf;                     \
       }
#  define SPLIT_EMIT_NEW(ptr, len)                              \
       (tok_cache.slots != NULL                                 \
            ? STRINGLIB(split_new_cached)(&tok_cache,           \
                                          (const Py_UCS1 *)(ptr), (len)) \
            : SPLIT_NEW((ptr), (len)))
#else
#  define SPLIT_DECL_CACHE(n_est) (void)0
#  define SPLIT_EMIT_NEW(ptr, len) SPLIT_NEW((ptr), (len))
#endif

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

#  if !STRINGLIB_MUTABLE
static inline unsigned int
STRINGLIB(simd_popcount16)(unsigned int m)
{
    m = m - ((m >> 1) & 0x5555U);
    m = (m & 0x3333U) + ((m >> 2) & 0x3333U);
    m = (m + (m >> 4)) & 0x0F0FU;
    return (m + (m >> 8)) & 0x1FU;
}
#  endif
#endif

#if !STRINGLIB_MUTABLE && STRINGLIB_SIZEOF_CHAR == 1 && (defined(STRINGLIB_SIMD_NEON) || defined(STRINGLIB_SIMD_SSE2))
static Py_ssize_t
STRINGLIB(simd_count_char)(const uint8_t *u, Py_ssize_t str_len, uint8_t ch)
{
    Py_ssize_t total = 0;
    Py_ssize_t pos = 0;
#  if defined(STRINGLIB_SIMD_NEON)
    const uint8x16_t vch = vdupq_n_u8(ch);
    while (pos + 64 <= str_len) {
        Py_ssize_t chunks = (str_len - pos) >> 6;
        if (chunks > 63) {
            chunks = 63; /* 63 * 4 = 252 <= 255, zero uint8 overflow */
        }
        uint8x16_t acc = vdupq_n_u8(0);
        for (Py_ssize_t c = 0; c < chunks; c++) {
            acc = vsubq_u8(acc, vceqq_u8(vld1q_u8(u + pos), vch));
            acc = vsubq_u8(acc, vceqq_u8(vld1q_u8(u + pos + 16), vch));
            acc = vsubq_u8(acc, vceqq_u8(vld1q_u8(u + pos + 32), vch));
            acc = vsubq_u8(acc, vceqq_u8(vld1q_u8(u + pos + 48), vch));
            pos += 64;
        }
        total += (Py_ssize_t)vaddlvq_u8(acc);
    }
    while (pos + 16 <= str_len) {
        uint8x16_t eq = vceqq_u8(vld1q_u8(u + pos), vch);
        total += (Py_ssize_t)vaddlvq_u8(vshrq_n_u8(eq, 7));
        pos += 16;
    }
#  else /* STRINGLIB_SIMD_SSE2 */
    const __m128i vch = _mm_set1_epi8((char)ch);
    while (pos + 16 <= str_len) {
        unsigned int m = (unsigned int)_mm_movemask_epi8(
            _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(u + pos)), vch));
        total += (Py_ssize_t)STRINGLIB(simd_popcount16)(m);
        pos += 16;
    }
#  endif
    for (; pos < str_len; pos++) {
        if (u[pos] == ch) {
            total++;
        }
    }
    return total;
}

static Py_ssize_t
STRINGLIB(simd_count_ws_words)(const uint8_t *u, Py_ssize_t str_len)
{
    Py_ssize_t total = 0;
    Py_ssize_t pos = 0;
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
    uint8x16_t last_ws = vdupq_n_u8(0xFF);
    while (pos + 16 <= str_len) {
        Py_ssize_t iters = (str_len - pos) >> 4;
        if (iters > 255) {
            iters = 255;
        }
        uint8x16_t acc = vdupq_n_u8(0);
        for (Py_ssize_t c = 0; c < iters; c++) {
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
            uint8x16_t prev_ws = vextq_u8(last_ws, is_ws, 15);
            uint8x16_t starts = vbicq_u8(prev_ws, is_ws);
            acc = vsubq_u8(acc, starts);
            last_ws = is_ws;
            pos += 16;
        }
        total += (Py_ssize_t)vaddlvq_u8(acc);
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
    unsigned int prev_ws = 1U;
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
        unsigned int starts = (((ws_mask << 1) | prev_ws) & ~ws_mask) & 0xFFFFU;
        total += (Py_ssize_t)STRINGLIB(simd_popcount16)(starts);
        prev_ws = (ws_mask >> 15) & 1U;
        pos += 16;
    }
#  endif
    int in_ws = (pos == 0) ? 1 : (STRINGLIB_ISSPACE((STRINGLIB_CHAR)u[pos - 1]) ? 1 : 0);
    for (; pos < str_len; pos++) {
        int w = STRINGLIB_ISSPACE((STRINGLIB_CHAR)u[pos]) ? 1 : 0;
        if (in_ws && !w) {
            total++;
        }
        in_ws = w;
    }
    return total;
}

static Py_ssize_t
STRINGLIB(simd_count_lines)(const uint8_t *u, Py_ssize_t str_len)
{
    assert(str_len > 0);
    Py_ssize_t breaks = 0;
    Py_ssize_t pos = 0;
#  if defined(STRINGLIB_SIMD_NEON)
    const uint8x16_t v_lf = vdupq_n_u8('\n');
    const uint8x16_t v_cr = vdupq_n_u8('\r');
#    if STRINGLIB_IS_UNICODE
    const uint8x16_t v_0a = vdupq_n_u8(0x0A);
    const uint8x16_t v_03 = vdupq_n_u8(0x03);
    const uint8x16_t v_1c = vdupq_n_u8(0x1C);
    const uint8x16_t v_02 = vdupq_n_u8(0x02);
#      if STRINGLIB_MAX_CHAR > 0x7Fu
    const uint8x16_t v_85 = vdupq_n_u8(0x85);
#      endif
#    endif
    uint8x16_t last_cr = vdupq_n_u8(0);
    while (pos + 16 <= str_len) {
        Py_ssize_t iters = (str_len - pos) >> 4;
        if (iters > 255) {
            iters = 255;
        }
        uint8x16_t acc = vdupq_n_u8(0);
        for (Py_ssize_t c = 0; c < iters; c++) {
            uint8x16_t v = vld1q_u8(u + pos);
            uint8x16_t is_lf = vceqq_u8(v, v_lf);
            uint8x16_t is_cr = vceqq_u8(v, v_cr);
#    if STRINGLIB_IS_UNICODE
            uint8x16_t is_lb = vorrq_u8(
                vcleq_u8(vsubq_u8(v, v_0a), v_03),
                vcleq_u8(vsubq_u8(v, v_1c), v_02));
#      if STRINGLIB_MAX_CHAR > 0x7Fu
            is_lb = vorrq_u8(is_lb, vceqq_u8(v, v_85));
#      endif
#    else
            uint8x16_t is_lb = vorrq_u8(is_lf, is_cr);
#    endif
            uint8x16_t prev_cr = vextq_u8(last_cr, is_cr, 15);
            uint8x16_t crlf_lf = vandq_u8(is_lf, prev_cr);
            uint8x16_t real_lb = vbicq_u8(is_lb, crlf_lf);
            acc = vsubq_u8(acc, real_lb);
            last_cr = is_cr;
            pos += 16;
        }
        breaks += (Py_ssize_t)vaddlvq_u8(acc);
    }
#  else /* STRINGLIB_SIMD_SSE2 */
    const __m128i v_lf = _mm_set1_epi8('\n');
    const __m128i v_cr = _mm_set1_epi8('\r');
#    if STRINGLIB_IS_UNICODE
    const __m128i v_lim4 = _mm_set1_epi8((char)-124);
    const __m128i v_b0a = _mm_set1_epi8((char)(0x80 - 0x0A));
    const __m128i v_lim3 = _mm_set1_epi8((char)-125);
    const __m128i v_b1c = _mm_set1_epi8((char)(0x80 - 0x1C));
#      if STRINGLIB_MAX_CHAR > 0x7Fu
    const __m128i v_85 = _mm_set1_epi8((char)0x85);
#      endif
#    endif
    unsigned int prev_cr = 0U;
    while (pos + 16 <= str_len) {
        __m128i v = _mm_loadu_si128((const __m128i *)(u + pos));
        __m128i is_lf = _mm_cmpeq_epi8(v, v_lf);
        __m128i is_cr = _mm_cmpeq_epi8(v, v_cr);
#    if STRINGLIB_IS_UNICODE
        __m128i is_lb = _mm_or_si128(
            _mm_cmpgt_epi8(v_lim4, _mm_add_epi8(v, v_b0a)),
            _mm_cmpgt_epi8(v_lim3, _mm_add_epi8(v, v_b1c)));
#      if STRINGLIB_MAX_CHAR > 0x7Fu
        is_lb = _mm_or_si128(is_lb, _mm_cmpeq_epi8(v, v_85));
#      endif
#    else
        __m128i is_lb = _mm_or_si128(is_lf, is_cr);
#    endif
        unsigned int lb_m = (unsigned int)_mm_movemask_epi8(is_lb);
        unsigned int lf_m = (unsigned int)_mm_movemask_epi8(is_lf);
        unsigned int cr_m = (unsigned int)_mm_movemask_epi8(is_cr);
        unsigned int crlf_lf = lf_m & (((cr_m << 1) | prev_cr) & 0xFFFFU);
        unsigned int real_lb = lb_m & ~crlf_lf;
        breaks += (Py_ssize_t)STRINGLIB(simd_popcount16)(real_lb);
        prev_cr = (cr_m >> 15) & 1U;
        pos += 16;
    }
#  endif
    int prev_was_cr = (pos > 0 && u[pos - 1] == '\r');
    for (; pos < str_len; pos++) {
        uint8_t c = u[pos];
        if (STRINGLIB_ISLINEBREAK((STRINGLIB_CHAR)c)) {
            if (!(c == '\n' && prev_was_cr)) {
                breaks++;
            }
        }
        prev_was_cr = (c == '\r');
    }
    if (!STRINGLIB_ISLINEBREAK((STRINGLIB_CHAR)u[str_len - 1])) {
        breaks++;
    }
    return breaks;
}
#endif

Py_LOCAL_INLINE(PyObject *)
STRINGLIB(split_whitespace)(PyObject* str_obj,
                           const STRINGLIB_CHAR* str, Py_ssize_t str_len,
                           Py_ssize_t maxcount)
{
    Py_ssize_t i, j, count=0;
    PyObject *list;
    PyObject *sub;

#if !STRINGLIB_MUTABLE && STRINGLIB_SIZEOF_CHAR == 1 && (defined(STRINGLIB_SIMD_NEON) || defined(STRINGLIB_SIMD_SSE2))
    if (str_len >= 64 && maxcount >= (str_len - 1) / 2 + 1) {
        const uint8_t *u = (const uint8_t *)str;
        Py_ssize_t nwords = STRINGLIB(simd_count_ws_words)(u, str_len);
        if (nwords == 0) {
            return PyList_New(0);
        }
        if (nwords == 1 && STRINGLIB_CHECK_EXACT(str_obj) &&
            !STRINGLIB_ISSPACE(str[0]) && !STRINGLIB_ISSPACE(str[str_len - 1]))
        {
            list = PyList_New(1);
            if (list == NULL) {
                return NULL;
            }
            PyList_SET_ITEM(list, 0, Py_NewRef(str_obj));
            return list;
        }
        list = PyList_New(nwords);
        if (list == NULL) {
            return NULL;
        }
        SPLIT_DECL_CACHE(nwords);
        PyObject **items = ((PyListObject *)list)->ob_item;
        Py_ssize_t idx = 0;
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
                sub = SPLIT_EMIT_NEW(str + tok, (pos + lane) - tok);
                if (sub == NULL) {
                    goto onError;
                }
                items[idx++] = sub;
                tok = -1;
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
                sub = SPLIT_EMIT_NEW(str + tok, (pos + end_lane) - tok);
                if (sub == NULL) {
                    goto onError;
                }
                items[idx++] = sub;
                tok = -1;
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
                sub = SPLIT_EMIT_NEW(str + tok, (pos + lane) - tok);
                if (sub == NULL) {
                    goto onError;
                }
                items[idx++] = sub;
                tok = -1;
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
                sub = SPLIT_EMIT_NEW(str + tok, (pos + end_lane) - tok);
                if (sub == NULL) {
                    goto onError;
                }
                items[idx++] = sub;
                tok = -1;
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
            sub = SPLIT_EMIT_NEW(str + tok, i - tok);
            if (sub == NULL) {
                goto onError;
            }
            items[idx++] = sub;
        }
        while (i < str_len) {
            while (i < str_len && STRINGLIB_ISSPACE(str[i]))
                i++;
            if (i == str_len)
                break;
            j = i++;
            while (i < str_len && !STRINGLIB_ISSPACE(str[i]))
                i++;
            sub = SPLIT_EMIT_NEW(str + j, i - j);
            if (sub == NULL) {
                goto onError;
            }
            items[idx++] = sub;
        }
        assert(idx == nwords);
        return list;
    }
#endif

    list = PyList_New(PREALLOC_SIZE(maxcount));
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
    PyObject *list;
    PyObject *sub;

#if !STRINGLIB_MUTABLE && STRINGLIB_SIZEOF_CHAR == 1 && (defined(STRINGLIB_SIMD_NEON) || defined(STRINGLIB_SIMD_SSE2))
    if (str_len >= 64 && maxcount >= str_len) {
        const uint8_t *u = (const uint8_t *)str;
        Py_ssize_t nsep = STRINGLIB(simd_count_char)(u, str_len, (uint8_t)ch);
        if (nsep == 0) {
            list = PyList_New(1);
            if (list == NULL) {
                return NULL;
            }
            if (STRINGLIB_CHECK_EXACT(str_obj)) {
                PyList_SET_ITEM(list, 0, Py_NewRef(str_obj));
                return list;
            }
            sub = SPLIT_NEW(str, str_len);
            if (sub == NULL) {
                Py_DECREF(list);
                return NULL;
            }
            PyList_SET_ITEM(list, 0, sub);
            return list;
        }
        list = PyList_New(nsep + 1);
        if (list == NULL) {
            return NULL;
        }
        SPLIT_DECL_CACHE(nsep + 1);
        PyObject **items = ((PyListObject *)list)->ob_item;
        Py_ssize_t idx = 0;
        Py_ssize_t pos = 0;
        i = 0;
#  if defined(STRINGLIB_SIMD_NEON)
        const uint8x16_t vch = vdupq_n_u8((uint8_t)ch);
        while (pos + 16 <= str_len) {
            uint8x16_t eq = vceqq_u8(vld1q_u8(u + pos), vch);
            uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
            uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
            while (mask != 0) {
                int bit = __builtin_ctzll(mask);
                j = pos + (bit >> 2);
                sub = SPLIT_EMIT_NEW(str + i, j - i);
                if (sub == NULL) {
                    goto onError;
                }
                items[idx++] = sub;
                i = j + 1;
                mask &= ~(UINT64_C(0xF) << (bit & ~3));
            }
            pos += 16;
        }
#  else /* STRINGLIB_SIMD_SSE2 */
        const __m128i vch = _mm_set1_epi8((char)ch);
        while (pos + 16 <= str_len) {
            unsigned int mask = (unsigned int)_mm_movemask_epi8(
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(u + pos)), vch));
            while (mask != 0) {
                int bit = STRINGLIB(simd_ctz32)(mask);
                j = pos + bit;
                sub = SPLIT_EMIT_NEW(str + i, j - i);
                if (sub == NULL) {
                    goto onError;
                }
                items[idx++] = sub;
                i = j + 1;
                mask &= (mask - 1U);
            }
            pos += 16;
        }
#  endif
        for (j = pos; j < str_len; j++) {
            if (str[j] == ch) {
                sub = SPLIT_EMIT_NEW(str + i, j - i);
                if (sub == NULL) {
                    goto onError;
                }
                items[idx++] = sub;
                i = j + 1;
            }
        }
        sub = SPLIT_EMIT_NEW(str + i, str_len - i);
        if (sub == NULL) {
            goto onError;
        }
        items[idx++] = sub;
        assert(idx == nsep + 1);
        return list;
    }
#endif

    list = PyList_New(PREALLOC_SIZE(maxcount));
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
            unsigned int mask = (unsigned int)_mm_movemask_epi8(
                _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(u + pos)), vch));
            while (mask != 0 && maxcount > 0) {
                int bit = STRINGLIB(simd_ctz32)(mask);
                j = pos + bit;
                SPLIT_ADD(str, i, j);
                i = j + 1;
                maxcount--;
                mask &= (mask - 1U);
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
    Py_ssize_t i;
    Py_ssize_t j;
    PyObject *list;
    PyObject *sub;

#if !STRINGLIB_MUTABLE && STRINGLIB_SIZEOF_CHAR == 1 && (defined(STRINGLIB_SIMD_NEON) || defined(STRINGLIB_SIMD_SSE2))
    if (str_len >= 16) {
        const uint8_t *u = (const uint8_t *)str;
        Py_ssize_t nlines = STRINGLIB(simd_count_lines)(u, str_len);
        if (nlines == 1 && STRINGLIB_CHECK_EXACT(str_obj) &&
            (keepends || !STRINGLIB_ISLINEBREAK(str[str_len - 1])))
        {
            list = PyList_New(1);
            if (list == NULL) {
                return NULL;
            }
            PyList_SET_ITEM(list, 0, Py_NewRef(str_obj));
            return list;
        }
        list = PyList_New(nlines);
        if (list == NULL) {
            return NULL;
        }
        PyObject **items = ((PyListObject *)list)->ob_item;
        Py_ssize_t idx = 0;
        Py_ssize_t line_start = 0;
        Py_ssize_t pos = 0;
        int skip_lf = 0;
#  if defined(STRINGLIB_SIMD_NEON)
#    if STRINGLIB_IS_UNICODE
        const uint8x16_t v_0a = vdupq_n_u8(0x0A);
        const uint8x16_t v_03 = vdupq_n_u8(0x03);
        const uint8x16_t v_1c = vdupq_n_u8(0x1C);
        const uint8x16_t v_02 = vdupq_n_u8(0x02);
#      if STRINGLIB_MAX_CHAR > 0x7Fu
        const uint8x16_t v_85 = vdupq_n_u8(0x85);
#      endif
#    else
        const uint8x16_t v_lf = vdupq_n_u8('\n');
        const uint8x16_t v_cr = vdupq_n_u8('\r');
#    endif
        while (pos + 16 <= str_len) {
            uint8x16_t v = vld1q_u8(u + pos);
#    if STRINGLIB_IS_UNICODE
            uint8x16_t is_lb = vorrq_u8(
                vcleq_u8(vsubq_u8(v, v_0a), v_03),
                vcleq_u8(vsubq_u8(v, v_1c), v_02));
#      if STRINGLIB_MAX_CHAR > 0x7Fu
            is_lb = vorrq_u8(is_lb, vceqq_u8(v, v_85));
#      endif
#    else
            uint8x16_t is_lb = vorrq_u8(vceqq_u8(v, v_lf), vceqq_u8(v, v_cr));
#    endif
            uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(is_lb), 4);
            uint64_t mask = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
            if (skip_lf) {
                mask &= ~UINT64_C(0xF);
                skip_lf = 0;
            }
            while (mask != 0) {
                int bit = __builtin_ctzll(mask);
                int lane = bit >> 2;
                Py_ssize_t brk = pos + lane;
                Py_ssize_t next_start;
                mask &= ~(UINT64_C(0xF) << (lane * 4));
                if (u[brk] == '\r' && brk + 1 < str_len && u[brk + 1] == '\n') {
                    next_start = brk + 2;
                    if (lane < 15) {
                        mask &= ~(UINT64_C(0xF) << ((lane + 1) * 4));
                    }
                    else {
                        skip_lf = 1;
                    }
                }
                else {
                    next_start = brk + 1;
                }
                Py_ssize_t eol = keepends ? next_start : brk;
                sub = SPLIT_NEW(str + line_start, eol - line_start);
                if (sub == NULL) {
                    goto onError;
                }
                items[idx++] = sub;
                line_start = next_start;
            }
            pos += 16;
        }
#  else /* STRINGLIB_SIMD_SSE2 */
#    if STRINGLIB_IS_UNICODE
        const __m128i v_lim4 = _mm_set1_epi8((char)-124);
        const __m128i v_b0a = _mm_set1_epi8((char)(0x80 - 0x0A));
        const __m128i v_lim3 = _mm_set1_epi8((char)-125);
        const __m128i v_b1c = _mm_set1_epi8((char)(0x80 - 0x1C));
#      if STRINGLIB_MAX_CHAR > 0x7Fu
        const __m128i v_85 = _mm_set1_epi8((char)0x85);
#      endif
#    else
        const __m128i v_lf = _mm_set1_epi8('\n');
        const __m128i v_cr = _mm_set1_epi8('\r');
#    endif
        while (pos + 16 <= str_len) {
            __m128i v = _mm_loadu_si128((const __m128i *)(u + pos));
#    if STRINGLIB_IS_UNICODE
            __m128i is_lb = _mm_or_si128(
                _mm_cmpgt_epi8(v_lim4, _mm_add_epi8(v, v_b0a)),
                _mm_cmpgt_epi8(v_lim3, _mm_add_epi8(v, v_b1c)));
#      if STRINGLIB_MAX_CHAR > 0x7Fu
            is_lb = _mm_or_si128(is_lb, _mm_cmpeq_epi8(v, v_85));
#      endif
#    else
            __m128i is_lb = _mm_or_si128(_mm_cmpeq_epi8(v, v_lf), _mm_cmpeq_epi8(v, v_cr));
#    endif
            unsigned int mask = (unsigned int)_mm_movemask_epi8(is_lb);
            if (skip_lf) {
                mask &= ~1U;
                skip_lf = 0;
            }
            while (mask != 0) {
                int lane = STRINGLIB(simd_ctz32)(mask);
                Py_ssize_t brk = pos + lane;
                Py_ssize_t next_start;
                mask &= ~(1U << lane);
                if (u[brk] == '\r' && brk + 1 < str_len && u[brk + 1] == '\n') {
                    next_start = brk + 2;
                    if (lane < 15) {
                        mask &= ~(1U << (lane + 1));
                    }
                    else {
                        skip_lf = 1;
                    }
                }
                else {
                    next_start = brk + 1;
                }
                Py_ssize_t eol = keepends ? next_start : brk;
                sub = SPLIT_NEW(str + line_start, eol - line_start);
                if (sub == NULL) {
                    goto onError;
                }
                items[idx++] = sub;
                line_start = next_start;
            }
            pos += 16;
        }
#  endif
        j = line_start;
        i = (line_start > pos) ? line_start : pos;
        while (j < str_len) {
            Py_ssize_t eol;
            while (i < str_len && !STRINGLIB_ISLINEBREAK(str[i]))
                i++;
            eol = i;
            if (i < str_len) {
                if (str[i] == '\r' && i + 1 < str_len && str[i + 1] == '\n')
                    i += 2;
                else
                    i++;
                if (keepends)
                    eol = i;
            }
            sub = SPLIT_NEW(str + j, eol - j);
            if (sub == NULL) {
                goto onError;
            }
            items[idx++] = sub;
            j = i;
        }
        assert(idx == nlines);
        return list;
    }
#endif

    list = PyList_New(0);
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

#undef SPLIT_DECL_CACHE
#undef SPLIT_EMIT_NEW
#ifdef SPLIT_TOK_CACHE_SIZE
#  undef SPLIT_TOK_CACHE_SIZE
#  undef SPLIT_TOK_CACHE_MASK
#  undef SPLIT_TOK_CACHE_MAXLEN
#endif
#undef SPLIT_NEW
#undef SPLIT_APPEND
#undef SPLIT_ADD
#undef FIX_PREALLOC_SIZE
#undef PREALLOC_SIZE
#undef MAX_PREALLOC
