# Benchmarks & Verification — `call-me-sensei-app/cpython` (`angelo/3.13`)

---

## 0. `2026.12.2` Native Kernel & SIMD Release vs `2026.12.1` (`angelo/3.13`, Apple M5 Max)

Measured on **Apple M5 Max (macOS 26.6 arm64)** using [`Tools/angelo/benchmark.py`](../Tools/angelo/benchmark.py) with **7 interleaved ABAB rounds** (`PYTHONHASHSEED=42`) and hardware retired-instruction and CPU-cycle counters via `proc_pid_rusage(RUSAGE_INFO_V4)`.

Both binaries are full **PGO + ThinLTO + `--with-tail-call-interp` + `--seal-bytecode`** builds of `angelo/3.13` with static **OpenSSL 3.5.6** and **`zlib-ng 2.3.3`**. Candidate (`2026.12.2`) adds **Angelo Clang 24 + `ld64.lld` + Ext-TSP ThinLTO**, **NEON/SSE2 `_sre` + 2-byte Teddy prefilter**, **Eisel-Lemire + Schubfach float I/O**, **zero-alloc `_json` parser/encoder + `JsonKeyCache`**, **NEON/SSE2 `fastsearch` + UTF-8 widening**, **one-shot `libdeflate 1.27`**, and **inline compact-int `BINARY_OP` fast paths**:

| Workload | `2026.12.1` (ms) | **`2026.12.2` (ms)** | Wall Speedup | Cycle Speedup | Retired Insn Δ | Attribution |
|---|---:|---:|---:|---:|---:|---|
| **`regex_findall`** | 120.30 | **18.26** | **6.59x** | **6.20x** | **-83.7%** | NEON/SSSE3 `_sre` 2-byte Teddy prefilter + `\b` fast skip + NEON bitmap |
| **`str_find_count`** | 31.12 | **5.27** | **5.91x** | **6.00x** | **-71.4%** | 64B/iter NEON `count_char` + adaptive 2-byte `simd_find_u8` |
| **`float_repr`** | 49.90 | **11.20** | **4.46x** | **4.78x** | **-79.0%** | Bit-exact Schubfach shortest-roundtrip + zero-malloc stack `float_repr` |
| **`json_dumps_ascii`** | 23.13 | **7.68** | **3.01x** | **2.83x** | **-62.6%** | Direct Schubfach float / 2-digit-LUT int + stack `JsonFastMarkers` + fast separators |
| **`json_dumps_utf8`** | 24.09 | **8.54** | **2.82x** | **2.88x** | **-62.8%** | Direct Schubfach float / 2-digit-LUT int + stack `JsonFastMarkers` |
| **`float_parse`** | 11.64 | **5.24** | **2.22x** | **2.04x** | **-44.2%** | Bit-exact Clinger + 128-bit Eisel-Lemire double parser |
| **`zlib_decompress`** | 9.29 | **5.91** | **1.57x** | **1.90x** | **-39.7%** | Static `libdeflate 1.27` one-shot inflate (eliminates earlier `zlib-ng` deficit) |
| **`json_loads`** (short keys) | 23.57 | **16.51** | **1.43x** | **1.55x** | **-36.7%** | 128-slot `JsonKeyCache` + zero-alloc `int64`/Eisel-Lemire + 16-item stack array + UCS1 loop |
| **`zlib_compress_l6`** | 20.66 | **15.47** | **1.34x** | **1.34x** | +5.3% | Static `libdeflate 1.27` one-shot deflate (also ~6% smaller output) |
| **`json_loads_longstr`** | 1.41 | **1.16** | **1.22x** | **1.25x** | **-20.7%** | Compounds on `2026.12.1`'s `5.81x` vs upstream default (~7.1x total) |
| **`json_dumps_longstr`** | 1.11 | **0.97** | **1.14x** | **1.21x** | **-22.0%** | Compounds on `2026.12.1`'s `9.12x` vs upstream default (~10.4x total) |
| **`utf8_decode_mixed`** | 6.37 | **5.75** | **1.11x** | **1.11x** | **-21.8%** | Unaligned 16B/iter NEON ASCII→UCS1/2/4 widening in `codecs.h` |
| **`utf8_decode_1mb`** | 1.41 | **1.26** | **1.11x** | **1.06x** | -0.2% | Angelo Clang 24 + Ext-TSP ThinLTO |
| **`pure_py_loop`** | 8.76 | **8.29** | **1.06x** | 1.00x | +0.6% | Tail-call + Ext-TSP |
| **`pure_py_int_arith`** | 9.90 | **9.39** | **1.05x** | **1.04x** | **-5.2%** | Inline compact-int + refcount-1 reuse fast paths (`_BINARY_OP_*_INT`) |
| **`sha256_64mb`** | 40.11 | 39.74 | 1.01x | 1.00x | -0.1% | Identical OpenSSL 3.5.6 ARMv8 ASM |
| **`pure_py_recursion`** | 15.58 | 15.85 | 0.98x | **1.01x** | -0.0% | Parity with `2026.12.1` tail-call interp |
| **`ast_compile_marshal`** | 54.74 | 57.74 | 0.95x | 0.99x | -0.2% | Parity (`-0.2%` insns) |
| **`utf8_decode_small`** | 3.59 | 3.90 | 0.92x | 0.96x | +1.1% | Clang 24 vs Apple Clang 21 codegen on short ASCII loop |

---

## Historical `2026.12.1` Baseline vs Upstream `v3.13.13` (Apple M4 Pro)

All measurements in Sections 1–5 below were collected on a **quiet, dedicated Apple M4 Pro (14-core, 48 GB RAM, macOS 26.3 arm64)** using [`Tools/angelo/benchmark.py`](../Tools/angelo/benchmark.py) with **interleaved ABAB rounds** (`PYTHONHASHSEED=42`) and hardware retired-instruction and CPU-cycle counters via macOS `libproc` `proc_pid_rusage(RUSAGE_INFO_V4)`.

---

## Test Configurations (Same Machine, Same Compiler)

Every binary below was compiled from the exact same checkout on the same Apple M4 Pro using **Apple clang 21.0.0 (`clang-2100.1.1.101`)**, `MACOSX_DEPLOYMENT_TARGET=13.0`, and **OpenSSL 3.5.6 with ARMv8 assembly enabled**:

| Label | Source | PGO | LTO | Interpreter Dispatch | `zlib` |
|---|---|---|---|---|---|
| `upstream-default` | Upstream `v3.13.13` (`01104ce1be`) | Off | Off | Computed gotos | Apple system `zlib 1.2.12` |
| `upstream-pgo-lto` | Upstream `v3.13.13` (`01104ce1be`) | `pgo_workload.py` | ThinLTO | Computed gotos | Apple system `zlib 1.2.12` |
| `fork-cgoto` | `angelo/3.13` | `pgo_workload.py` | ThinLTO | Computed gotos (`--no-tail-call`) | `zlib-ng 2.3.3` compat |
| `fork-tailcall` | `angelo/3.13` | `pgo_workload.py` | ThinLTO | **Tail-calling (`--with-tail-call-interp`)** | `zlib-ng 2.3.3` compat |

---

## 1. End-to-End Speedup: `fork-tailcall` vs `upstream-default` (7 ABAB Rounds)

Measures total combined speedup over a default `./configure` build of CPython 3.13.13:

| Workload | `upstream-default` | `fork-tailcall` | Wall Speedup | Cycle Speedup | Retired Insn Δ |
|---|---:|---:|---:|---:|---:|
| `json_dumps_longstr` | 5.40 ms | **0.59 ms** | **9.12x** | **9.10x** | **-91.6%** |
| `json_loads_longstr` | 3.89 ms | **0.67 ms** | **5.81x** | **5.90x** | **-77.9%** |
| `utf8_decode_1mb` | 1.33 ms | **0.73 ms** | **1.83x** | **1.82x** | **-77.3%** |
| `regex_findall` | 83.84 ms | **48.01 ms** | **1.75x** | **1.75x** | **-21.9%** |
| `json_dumps_utf8` | 17.28 ms | **10.93 ms** | **1.58x** | **1.58x** | **-30.6%** |
| `json_dumps_ascii` | 16.16 ms | **11.06 ms** | **1.46x** | **1.46x** | **-30.3%** |
| `json_loads` (short keys) | 14.90 ms | **10.65 ms** | **1.40x** | **1.40x** | **-15.8%** |
| `ast_compile_marshal` | 24.44 ms | **17.64 ms** | **1.39x** | **1.39x** | **-23.4%** |
| `zlib_compress_l6` | 9.04 ms | **6.65 ms** | **1.36x** | **1.36x** | **-38.4%** |
| `utf8_decode_small` | 2.13 ms | **1.63 ms** | **1.30x** | **1.30x** | **-9.5%** |
| `pure_py_recursion` | 10.32 ms | **8.03 ms** | **1.29x** | **1.28x** | **-11.5%** |
| `pure_py_loop` | 4.14 ms | **3.98 ms** | **1.04x** | **1.04x** | **-4.6%** |
| `sha256_64mb` *(both ASM OpenSSL 3.5.6)* | 19.42 ms | 19.43 ms | 1.00x | 1.00x | -0.1% |
| `zlib_decompress` *(macOS system zlib vs zlib-ng)* | 2.20 ms | 2.55 ms | 0.86x | 0.86x | -8.6% |

> **Note on OpenSSL ASM:** Both builds above used ASM-enabled OpenSSL 3.5.6 (hence `sha256_64mb` = `1.00x` between them). Compared against a `no-asm` OpenSSL 3.5.6 build (such as older Blender dependency recipes), ARMv8 hardware-crypto OpenSSL 3.5.6 delivers **~10x** faster SHA-256 (`19.4 ms` vs `~195 ms` for 64 MiB).

---

## 2. Isolated Fork C-Patch + `zlib-ng` Gain: `fork-tailcall` vs `upstream-pgo-lto` (7 ABAB Rounds)

Removes PGO and ThinLTO from the comparison by comparing against upstream `v3.13.13` built with the **exact same PGO workload and ThinLTO flags**:

| Workload | `upstream-pgo-lto` | `fork-tailcall` | Wall Speedup | Cycle Speedup | Retired Insn Δ | Attribution |
|---|---:|---:|---:|---:|---:|---|
| `json_dumps_longstr` | 4.96 ms | **0.59 ms** | **8.36x** | **8.40x** | **-90.8%** | NEON `_json` escape scan + direct writer |
| `json_loads_longstr` | 2.68 ms | **0.66 ms** | **4.03x** | **4.12x** | **-70.2%** | NEON `_json` scanstring + deferred writer |
| `utf8_decode_1mb` | 1.33 ms | **0.73 ms** | **1.83x** | **1.83x** | **-77.3%** | 64-byte NEON `ascii_decode()` |
| `json_dumps_utf8` | 14.32 ms | **10.74 ms** | **1.33x** | **1.33x** | **-27.9%** | Direct-to-`_PyUnicodeWriter` + NEON `_json` |
| `zlib_compress_l6` | 8.72 ms | **6.65 ms** | **1.31x** | **1.31x** | **-38.4%** | `zlib-ng 2.3.3` ARMv8 CRC32 + NEON |
| `json_dumps_ascii` | 14.01 ms | **10.92 ms** | **1.28x** | **1.28x** | **-26.9%** | Direct-to-`_PyUnicodeWriter` + NEON `_json` |
| `pure_py_recursion` | 9.63 ms | **7.92 ms** | **1.22x** | **1.22x** | **-4.5%** | Backported `--with-tail-call-interp` |
| `json_loads` (short keys) | 10.74 ms | **10.72 ms** | **1.00x** | **1.01x** | **-1.1%** | 32-byte scalar prologue + zero-writer fast path |
| `utf8_decode_small` | 1.66 ms | **1.65 ms** | 1.00x | 1.00x | -1.2% | 16B/8B `ascii_decode()` |
| `pure_py_loop` | 3.99 ms | **3.98 ms** | 1.00x | 1.00x | +2.3% | Tail-call vs computed goto |
| `sha256_64mb` | 19.41 ms | 19.36 ms | 1.00x | 1.00x | -0.0% | Identical OpenSSL 3.5.6 |
| `regex_findall` | 47.01 ms | 47.57 ms | 0.99x | 0.99x | -0.2% | Identical `_sre` |
| `ast_compile_marshal` | 17.50 ms | 17.63 ms | 0.99x | 0.99x | -0.2% | Identical parser/compiler |
| `zlib_decompress` | 2.21 ms | 2.54 ms | 0.87x | 0.86x | -8.6% | Apple system `libz` arm64 inflate vs `zlib-ng` |

---

## 3. Isolated Tail-Calling Interpreter Backport: `fork-tailcall` vs `fork-cgoto` (7 ABAB Rounds)

Identical `angelo/3.13` source, identical PGO + ThinLTO + `zlib-ng` + OpenSSL, toggling **only** `--with-tail-call-interp`:

| Workload | `fork-cgoto` | `fork-tailcall` | Wall Speedup | Cycle Speedup | Retired Insn Δ |
|---|---:|---:|---:|---:|---:|
| **`pure_py_recursion`** | 9.61 ms | **7.98 ms** | **1.21x** | **1.19x** | **-3.7%** |
| **`utf8_decode_small`** *(Python loop)* | 1.69 ms | **1.63 ms** | **1.04x** | **1.04x** | +0.1% |
| **`pure_py_loop`** | 4.12 ms | **3.99 ms** | **1.03x** | **1.03x** | +2.4% |
| `json_dumps_ascii` | 11.01 ms | **10.88 ms** | **1.01x** | **1.01x** | -0.0% |
| `json_loads` | 10.76 ms | **10.66 ms** | **1.01x** | **1.01x** | -0.1% |
| `json_dumps_utf8` | 10.78 ms | **10.73 ms** | 1.00x | 1.00x | -0.0% |
| `ast_compile_marshal` | 17.68 ms | **17.66 ms** | 1.00x | 1.00x | -0.1% |
| `regex_findall` | 46.85 ms | 47.66 ms | 0.98x | 0.98x | +0.6% |

**Conclusion:** On Apple Clang 21 arm64 under PGO + ThinLTO, the backported `--with-tail-call-interp` delivers a clear **+21% speedup** on call/recursion-heavy Python and **+3–4%** on Python loop benchmarks with no meaningful regressions elsewhere. `build_macos.sh` and `build_linux.sh` enable `--with-tail-call-interp` automatically when the compiler supports `preserve_none` + `musttail`.

---

## 4. Opt-In Sealed Bytecode Cold Startup (`PYTHONSEALEDBYTECODE=1`, 15 ABAB Rounds)

Stdlib precompiled with `compileall -f -x '/test/' --invalidation-mode=checked-hash`, measuring cold subprocess import of **37 stdlib modules** (`argparse`, `ast`, `asyncio`, `collections`, `concurrent.futures`, `configparser`, `csv`, `dataclasses`, `datetime`, `decimal`, `email.message`, `functools`, `glob`, `gzip`, `hashlib`, `http.client`, `inspect`, `itertools`, `json`, `logging`, `pathlib`, `plistlib`, `re`, `shutil`, `socket`, `sqlite3`, `ssl`, `subprocess`, `tarfile`, `tempfile`, `typing`, `unittest`, `urllib.parse`, `uuid`, `zipfile`, `zlib`):

| Mode | Median Cold Startup (15 ABAB rounds) | Delta |
|---|---:|---:|
| Normal PEP 552 `checked-hash` `.pyc` | 58.07 ms | baseline |
| **`PYTHONSEALEDBYTECODE=1`** | **54.72 ms** | **1.06x (-5.8%)** |

Savings scale linearly with the number of imported Python modules (embedded applications importing hundreds of first-party and third-party `.py` modules eliminate all `.py` `stat()` + read + SipHash calls on every module).

---

## 5. Allocator Evaluation: `pymalloc` vs `PYTHONMALLOC=mimalloc` (7 ABAB Rounds on `fork-tailcall`)

CPython 3.13 bundles `mimalloc` and exposes it at runtime via `PYTHONMALLOC=mimalloc`. We benchmarked both allocators on `fork-tailcall`:

| Workload | `pymalloc` (default) | `PYTHONMALLOC=mimalloc` | Wall Speedup | Retired Insn Δ |
|---|---:|---:|---:|---:|
| `json_loads_longstr` | 0.67 ms | **0.56 ms** | **1.19x** | -11.2% |
| `utf8_decode_small` | 1.67 ms | **1.56 ms** | **1.07x** | -6.7% |
| `json_dumps_utf8` | 11.25 ms | **10.71 ms** | **1.05x** | -2.6% |
| `json_dumps_ascii` | 11.40 ms | **10.92 ms** | **1.04x** | -2.6% |
| `json_loads` | 10.65 ms | **10.21 ms** | **1.04x** | -4.5% |
| `zlib_decompress` | 2.55 ms | **2.44 ms** | **1.04x** | -3.7% |
| `utf8_decode_1mb` | 0.73 ms | **0.71 ms** | **1.03x** | -1.4% |
| `regex_findall` | 47.77 ms | **46.15 ms** | **1.03x** | -3.0% |
| `ast_compile_marshal` | 17.63 ms | **17.34 ms** | **1.02x** | -3.1% |
| `pure_py_recursion` | 7.97 ms | 7.94 ms | 1.00x | -0.0% |
| `pure_py_loop` | 4.00 ms | 4.09 ms | 0.98x | -1.6% |
| `json_dumps_longstr` | **0.59 ms** | 0.75 ms | 0.79x | +15.8% |

**Decision:** Keep `pymalloc` as the default allocator on GIL builds (matching upstream CPython 3.13 and avoiding the `-21%` large-buffer reallocation regression on `json_dumps_longstr`). Applications with heavy small-object allocation churn can opt in at runtime via `PYTHONMALLOC=mimalloc` with zero rebuild required.

---

## 6. Correctness & `cp313` ABI Verification Summary

- **CPython regression suite (`./python3.13 -m test -j8 ...`):** **40/40 suites OK (`8,300+` tests, `0` failures)** across `test_re`, `test_json`, `test_float`, `test_str`, `test_bytes`, `test_codecs`, `test_zlib`, `test_gzip`, `test_zipfile`, `test_int`, `test_opcodes`, `test_opcache`, `test_monitoring`, `test_sys_settrace`, `test_sys`, `test_compile`, `test_ast`, `test_marshal`, `test_ssl`, `test_hashlib`, `test_collections`, `test_dict`, `test_list`, `test_tuple`, `test_math`, `test_struct`, `test_decimal`, `test_sqlite3`, `test_import`, `test_ctypes`, `test_importlib` (including `test_sealed_bytecode`), `test_utf8_mode`, `test_capi`, `test_gc`, `test_generators`, `test_coroutines`, `test_asyncgen`, `test_exceptions`, `test_frame`, `test_dis`, plus `test_generated_cases` (`34/34` OK).
- **Strict IEEE-754 float parity:** Standalone exhaustive verification against David Gay's `_Py_dg_strtod` / `_Py_dg_dtoa`: Eisel-Lemire `246,039 / 246,039` (`98.57%` fast hits, `0` mismatches) and Schubfach `507,319 / 507,319` (including all subnormals, powers of 2/10, ties-to-even boundaries, `0` mismatches).
- **Exported C-API symbol parity (`nm -gU`):** `1,679` exported `_Py*`/`Py*` symbols in baseline, `1,679` in `2026.12.2`, **`0` missing**.
- **Unmodified `cp313` binary wheels:** Verified live executing `numpy 2.3.4` (`100x100` float64 matmul + `rfft`) and `zstandard 0.25.0` (compress + decompress) directly against `angelo/3.13`.
- **Exhaustive SIMD boundary tests:** Verified every byte `0x00..0xFF` across 16-byte SIMD lane boundaries against pure-Python `json.encoder`/`json.decoder` references, unaligned `memoryview` offsets `0..15` × lengths `0..140` for `ascii_decode`, and adversarial inputs for `simd_find_u8` / `_sre` Teddy prefilter.
