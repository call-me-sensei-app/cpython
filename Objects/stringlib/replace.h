/* stringlib: replace implementation */

#ifndef STRINGLIB_FASTSEARCH_H
#error must include "stringlib/fastsearch.h" before including this module
#endif

Py_LOCAL_INLINE(void)
STRINGLIB(replace_1char_inplace)(STRINGLIB_CHAR* s, STRINGLIB_CHAR* end,
                                 Py_UCS4 u1, Py_UCS4 u2, Py_ssize_t maxcount)
{
#if defined(STRINGLIB_SIMD_NEON) || defined(STRINGLIB_SIMD_SSE2)
    /* Branchless SIMD full replacement when maxcount covers the entire slice. */
    if (maxcount >= end - s && (end - s) >= (16 / STRINGLIB_SIZEOF_CHAR)) {
        const STRINGLIB_CHAR c1 = (STRINGLIB_CHAR)u1;
        const STRINGLIB_CHAR c2 = (STRINGLIB_CHAR)u2;
#  if STRINGLIB_SIZEOF_CHAR == 1
        uint8_t *p = (uint8_t *)s;
        uint8_t *pe = (uint8_t *)end;
#    if defined(STRINGLIB_SIMD_NEON)
        const uint8x16_t vu1 = vdupq_n_u8((uint8_t)c1);
        const uint8x16_t vu2 = vdupq_n_u8((uint8_t)c2);
        while (pe - p >= 64) {
            uint8x16_t v0 = vld1q_u8(p);
            uint8x16_t v1 = vld1q_u8(p + 16);
            uint8x16_t v2 = vld1q_u8(p + 32);
            uint8x16_t v3 = vld1q_u8(p + 48);
            vst1q_u8(p, vbslq_u8(vceqq_u8(v0, vu1), vu2, v0));
            vst1q_u8(p + 16, vbslq_u8(vceqq_u8(v1, vu1), vu2, v1));
            vst1q_u8(p + 32, vbslq_u8(vceqq_u8(v2, vu1), vu2, v2));
            vst1q_u8(p + 48, vbslq_u8(vceqq_u8(v3, vu1), vu2, v3));
            p += 64;
        }
        while (pe - p >= 16) {
            uint8x16_t v = vld1q_u8(p);
            vst1q_u8(p, vbslq_u8(vceqq_u8(v, vu1), vu2, v));
            p += 16;
        }
#    else /* STRINGLIB_SIMD_SSE2 */
        const __m128i vu1 = _mm_set1_epi8((char)c1);
        const __m128i vxor = _mm_set1_epi8((char)(c1 ^ c2));
        while (pe - p >= 64) {
            __m128i v0 = _mm_loadu_si128((const __m128i *)p);
            __m128i v1 = _mm_loadu_si128((const __m128i *)(p + 16));
            __m128i v2 = _mm_loadu_si128((const __m128i *)(p + 32));
            __m128i v3 = _mm_loadu_si128((const __m128i *)(p + 48));
            _mm_storeu_si128((__m128i *)p, _mm_xor_si128(v0, _mm_and_si128(_mm_cmpeq_epi8(v0, vu1), vxor)));
            _mm_storeu_si128((__m128i *)(p + 16), _mm_xor_si128(v1, _mm_and_si128(_mm_cmpeq_epi8(v1, vu1), vxor)));
            _mm_storeu_si128((__m128i *)(p + 32), _mm_xor_si128(v2, _mm_and_si128(_mm_cmpeq_epi8(v2, vu1), vxor)));
            _mm_storeu_si128((__m128i *)(p + 48), _mm_xor_si128(v3, _mm_and_si128(_mm_cmpeq_epi8(v3, vu1), vxor)));
            p += 64;
        }
        while (pe - p >= 16) {
            __m128i v = _mm_loadu_si128((const __m128i *)p);
            _mm_storeu_si128((__m128i *)p, _mm_xor_si128(v, _mm_and_si128(_mm_cmpeq_epi8(v, vu1), vxor)));
            p += 16;
        }
#    endif
        s = (STRINGLIB_CHAR *)p;
#  elif STRINGLIB_SIZEOF_CHAR == 2
        uint16_t *p = (uint16_t *)s;
        uint16_t *pe = (uint16_t *)end;
#    if defined(STRINGLIB_SIMD_NEON)
        const uint16x8_t vu1 = vdupq_n_u16((uint16_t)c1);
        const uint16x8_t vu2 = vdupq_n_u16((uint16_t)c2);
        while (pe - p >= 16) {
            uint16x8_t v0 = vld1q_u16(p);
            uint16x8_t v1 = vld1q_u16(p + 8);
            vst1q_u16(p, vbslq_u16(vceqq_u16(v0, vu1), vu2, v0));
            vst1q_u16(p + 8, vbslq_u16(vceqq_u16(v1, vu1), vu2, v1));
            p += 16;
        }
        while (pe - p >= 8) {
            uint16x8_t v = vld1q_u16(p);
            vst1q_u16(p, vbslq_u16(vceqq_u16(v, vu1), vu2, v));
            p += 8;
        }
#    else /* STRINGLIB_SIMD_SSE2 */
        const __m128i vu1 = _mm_set1_epi16((short)c1);
        const __m128i vxor = _mm_set1_epi16((short)(c1 ^ c2));
        while (pe - p >= 16) {
            __m128i v0 = _mm_loadu_si128((const __m128i *)p);
            __m128i v1 = _mm_loadu_si128((const __m128i *)(p + 8));
            _mm_storeu_si128((__m128i *)p, _mm_xor_si128(v0, _mm_and_si128(_mm_cmpeq_epi16(v0, vu1), vxor)));
            _mm_storeu_si128((__m128i *)(p + 8), _mm_xor_si128(v1, _mm_and_si128(_mm_cmpeq_epi16(v1, vu1), vxor)));
            p += 16;
        }
        while (pe - p >= 8) {
            __m128i v = _mm_loadu_si128((const __m128i *)p);
            _mm_storeu_si128((__m128i *)p, _mm_xor_si128(v, _mm_and_si128(_mm_cmpeq_epi16(v, vu1), vxor)));
            p += 8;
        }
#    endif
        s = (STRINGLIB_CHAR *)p;
#  elif STRINGLIB_SIZEOF_CHAR == 4
        uint32_t *p = (uint32_t *)s;
        uint32_t *pe = (uint32_t *)end;
#    if defined(STRINGLIB_SIMD_NEON)
        const uint32x4_t vu1 = vdupq_n_u32((uint32_t)c1);
        const uint32x4_t vu2 = vdupq_n_u32((uint32_t)c2);
        while (pe - p >= 4) {
            uint32x4_t v = vld1q_u32(p);
            vst1q_u32(p, vbslq_u32(vceqq_u32(v, vu1), vu2, v));
            p += 4;
        }
#    else /* STRINGLIB_SIMD_SSE2 */
        const __m128i vu1 = _mm_set1_epi32((int)c1);
        const __m128i vxor = _mm_set1_epi32((int)(c1 ^ c2));
        while (pe - p >= 4) {
            __m128i v = _mm_loadu_si128((const __m128i *)p);
            _mm_storeu_si128((__m128i *)p, _mm_xor_si128(v, _mm_and_si128(_mm_cmpeq_epi32(v, vu1), vxor)));
            p += 4;
        }
#    endif
        s = (STRINGLIB_CHAR *)p;
#  endif
        for (; s < end; s++) {
            if (*s == c1) {
                *s = c2;
            }
        }
        return;
    }
#endif
    *s = u2;
    while (--maxcount && ++s != end) {
        /* Find the next character to be replaced.

           If it occurs often, it is faster to scan for it using an inline
           loop.  If it occurs seldom, it is faster to scan for it using a
           function call; the overhead of the function call is amortized
           across the many characters that call covers.  We start with an
           inline loop and use a heuristic to determine whether to fall back
           to a function call. */
        if (*s != u1) {
            int attempts = 10;
            /* search u1 in a dummy loop */
            while (1) {
                if (++s == end)
                    return;
                if (*s == u1)
                    break;
                if (!--attempts) {
                    /* if u1 was not found for attempts iterations,
                       use FASTSEARCH() or memchr() */
#ifdef STRINGLIB_FAST_MEMCHR
                    s++;
                    s = STRINGLIB_FAST_MEMCHR(s, u1, end - s);
                    if (s == NULL)
                        return;
#else
                    Py_ssize_t i;
                    STRINGLIB_CHAR ch1 = (STRINGLIB_CHAR) u1;
                    s++;
                    i = FASTSEARCH(s, end - s, &ch1, 1, 0, FAST_SEARCH);
                    if (i < 0)
                        return;
                    s += i;
#endif
                    /* restart the dummy loop */
                    break;
                }
            }
        }
        *s = u2;
    }
}
