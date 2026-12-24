# CPython 3.13 — High-Performance ABI-Compatible Fork (`call-me-sensei-app/cpython`)

> [!IMPORTANT]
> **Independently Maintained Fork Notice (PSF License v2):**
> This repository is an **independently maintained fork of CPython 3.13** (`python/cpython`, branch `angelo/3.13` based on `v3.13.13`) maintained by `call-me-sensei-app`, and is **not** affiliated with, endorsed by, or maintained by the Python Software Foundation (PSF).
>
> All Python source code and modifications in this repository remain governed by the **Python Software Foundation License Version 2** in [LICENSE](LICENSE). Upstream CPython documentation and build instructions remain intact in [README.rst](README.rst).

---

## Why This Fork Exists

Standard CPython 3.13 binaries leave substantial single-threaded performance on the table across interpreter dispatch, JSON serialization/parsing, UTF-8/ASCII decoding, compression, and embedded startup — yet production apps and studios cannot break **`cp313` C-API / PyPI binary wheel ABI compatibility** (NumPy, PyTorch, Blender/Angelo `bpy`, `zstandard`, etc.).

This fork ships a small, rebaseable, **100% `cp313` ABI-compatible** C patch stack + turnkey PGO/ThinLTO/SIMD toolchain on **CPython 3.13.13** while keeping `main` and `3.13` cleanly synced with upstream `python/cpython` for zero-friction security rebases.

---

## Headline Features

1. **CPython 3.14 Tail-Calling Interpreter Backport (`--with-tail-call-interp`)**
   - Backports `gh-128563` (`__attribute__((preserve_none))` + `__attribute__((musttail))`) to CPython 3.13.13 (`Python/ceval.c`, `Python/ceval_macros.h`, `Tools/cases_generator/`), with automatic configure detection and full computed-goto fallback.
   - Emits dual normal/instrumented tail-call bodies for the 4 `GO_TO_INSTRUCTION` targets (`CALL`, `CALL_KW`, `CALL_FUNCTION_EX`, `LOAD_SUPER_ATTR`), preserving 100% `sys.monitoring` / `sys.settrace` parity.
   - Measured **`1.21x–1.22x`** faster on call/recursion-heavy Python and **`1.03x–1.04x`** faster on tight Python loops *on top of* PGO + ThinLTO.
2. **ARM64 NEON + x86-64 SSE2/SSSE3 SIMD `_sre` Regex Engine & 2-Byte Teddy Prefilter (`Modules/_sre/`)**
   - 1-byte `memchr`, 2-byte first+last SIMD scan, zero-copy 256-bit NEON bitmap scan, cached `SRE_STATE` 2-byte Teddy multi-literal prefilter (`pf1_*`), and sound ASCII `\b` word-boundary fast skip.
   - Measured **`6.59x`** faster (`6.20x` cycles, **`-83.7%`** retired instructions) on `regex_findall` vs `2026.12.1` (~**`11.5x`** vs upstream default).
3. **Bit-Exact Eisel-Lemire Float Parsing & Schubfach Shortest-Roundtrip Formatting (`Include/internal/pycore_eisel_lemire.h`, `Python/pystrtod.c`, `Objects/floatobject.c`)**
   - Shared 667-entry 128-bit `5^q` table powering Clinger + 128-bit Eisel-Lemire double parsing (`2.22x` `float_parse`, `-44.2%` insns; fuzz-verified `246,039/246,039` with `0` mismatches) and Schubfach shortest-roundtrip formatting + zero-malloc stack-buffered `float_repr` (`4.46x` `float_repr`, `-79.0%` insns; fuzz-verified `507,319/507,319` including all subnormals and powers of 2/10). Strict IEEE-754 parity with automatic David Gay fallback on rare boundary cases.
4. **ARM64 NEON + x86-64 SSE2 SIMD `_json` + Zero-Alloc Fast Paths (`Modules/_json.c`)**
   - 16-byte SIMD string scanner and ASCII/UTF-8 escaper (`shrn` nibble-mask on NEON, `pmovmskb` on SSE2) + direct-to-`_PyUnicodeWriter` emission.
   - Zero-alloc 1-byte UCS1 number parser (`int64_t` + Eisel-Lemire), 128-slot stack `JsonKeyCache`, 16-item stack array buffer, direct Schubfach float & 2-digit-LUT compact-int encoding, and 32-deep stack `JsonFastMarkers` circular-reference guard.
   - Measured **`3.01x`** (`json_dumps_ascii`), **`2.82x`** (`json_dumps_utf8`), and **`1.43x`** (`json_loads`) on top of `2026.12.1` (compounding to **`4.4x–10.4x`** vs upstream default on JSON workloads).
5. **ARM64 NEON + x86-64 SSE2 `fastsearch` & UTF-8/ASCII Decoders (`Objects/stringlib/`, `Objects/unicodeobject.c`)**
   - 64B/iter NEON/SSE2 `count_char` and adaptive 2-byte `simd_find_u8` (bails to Two-Way on adversarial inputs to preserve `O(n)` worst-case), delivering **`5.91x`** (`6.00x` cycles, **`-71.4%`** insns) on `str_find_count`.
   - 64-byte SIMD `ascii_decode()` (`1.83x` on 1 MiB UTF-8/ASCII) plus unaligned 16B/iter NEON/SSE2 ASCII→UCS1/UCS2/UCS4 widening in `codecs.h` (`1.11x`, **`-21.8%`** insns on `utf8_decode_mixed`).
6. **One-Shot `libdeflate 1.27` Acceleration in `zlib` + Inline Compact-Int Bytecode Fast Paths (`Modules/zlibmodule.c`, `Python/ceval_macros.h`)**
   - Static `libdeflate 1.27` one-shot `zlib.compress`/`zlib.decompress` with per-state cached handles and seamless `zlib-ng` fallback (`1.57x` wall / `1.90x` cycles `zlib_decompress`, `1.34x` `zlib_compress_l6` with ~6% smaller output).
   - Inline compact-int + small-int singleton + refcount-1 heap-int reuse fast paths for `_BINARY_OP_{ADD,SUBTRACT,MULTIPLY}_INT` (`1.05x`, `-5.2%` insns on `pure_py_int_arith`).
7. **Opt-In Sealed Checked-Hash Bytecode Fast Path (`PYTHONSEALEDBYTECODE=1`)**
   - Native support in `Lib/importlib/_bootstrap_external.py` (`SourceLoader.get_code()`) activated via `PYTHONSEALEDBYTECODE=1` or a `.python_sealed_bytecode` marker file in `sys.prefix` (overridden by `PYTHONCHECKBYTECODE=1` or `--check-hash-based-pycs always`; completely inactive by default).
   - Strictly validates `.pyc` magic number and PEP 552 header flags before skipping `.py` `stat()` + read + hash on precompiled hash-based `.pyc` files, while continuing normal mtime+size validation for timestamp `.pyc` files.
8. **Turnkey Angelo Clang 24 + PGO + ThinLTO + Ext-TSP + `libdeflate` + `zlib-ng` + Hardware-ASM OpenSSL 3.5.6 Toolchain (`Tools/angelo/`)**
   - Deterministic multi-domain PGO training script ([`Tools/angelo/pgo_workload.py`](Tools/angelo/pgo_workload.py)), turnkey [`build_macos.sh`](Tools/angelo/build_macos.sh) and [`build_linux.sh`](Tools/angelo/build_linux.sh) (auto-preferring `~/.compiler-toolchain/llvm` Clang 24 + LLD + `-Wl,-mllvm,-enable-ext-tsp-block-placement=1`, static `libdeflate 1.27`, `zlib-ng 2.3.3` compat mode, hardware-ASM OpenSSL 3.5.6, and optional LLVM BOLT on Linux), and an ABAB hardware-counter benchmark runner ([`Tools/angelo/benchmark.py`](Tools/angelo/benchmark.py)).

---

## Verified Benchmarks

### `2026.12.2` vs `2026.12.1` (`angelo/3.13`, Apple M5 Max, 7 ABAB Rounds, PGO + ThinLTO + Ext-TSP)

| Workload | `2026.12.1` | **`2026.12.2`** | Wall Speedup | Cycle Speedup | Retired Insn Δ |
|---|---:|---:|---:|---:|---:|
| **`regex_findall`** | 120.30 ms | **18.26 ms** | **6.59x** | **6.20x** | **-83.7%** |
| **`str_find_count`** | 31.12 ms | **5.27 ms** | **5.91x** | **6.00x** | **-71.4%** |
| **`float_repr`** | 49.90 ms | **11.20 ms** | **4.46x** | **4.78x** | **-79.0%** |
| **`json_dumps_ascii`** | 23.13 ms | **7.68 ms** | **3.01x** | **2.83x** | **-62.6%** |
| **`json_dumps_utf8`** | 24.09 ms | **8.54 ms** | **2.82x** | **2.88x** | **-62.8%** |
| **`float_parse`** | 11.64 ms | **5.24 ms** | **2.22x** | **2.04x** | **-44.2%** |
| **`zlib_decompress`** | 9.29 ms | **5.91 ms** | **1.57x** | **1.90x** | **-39.7%** |
| **`json_loads`** (short keys) | 23.57 ms | **16.51 ms** | **1.43x** | **1.55x** | **-36.7%** |
| **`zlib_compress_l6`** | 20.66 ms | **15.47 ms** | **1.34x** | **1.34x** | +5.3% |
| **`json_loads_longstr`** | 1.41 ms | **1.16 ms** | **1.22x** | **1.25x** | **-20.7%** |
| **`json_dumps_longstr`** | 1.11 ms | **0.97 ms** | **1.14x** | **1.21x** | **-22.0%** |
| **`utf8_decode_mixed`** | 6.37 ms | **5.75 ms** | **1.11x** | **1.11x** | **-21.8%** |
| **`utf8_decode_1mb`** | 1.41 ms | **1.26 ms** | **1.11x** | **1.06x** | -0.2% |
| **`pure_py_loop`** | 8.76 ms | **8.29 ms** | **1.06x** | 1.00x | +0.6% |
| **`pure_py_int_arith`** | 9.90 ms | **9.39 ms** | **1.05x** | **1.04x** | **-5.2%** |

### Historical `2026.12.1` Baseline vs Upstream `v3.13.13` (Idle Apple M4 Pro, macOS arm64, Apple Clang 21.0.0)

All measurements use **7 interleaved ABAB rounds** on an idle 14-core Apple M4 Pro with hardware retired-instruction and CPU-cycle counters via `proc_pid_rusage(RUSAGE_INFO_V4)`. All binaries were compiled on the same machine with the same compiler (`Apple clang 21.0.0`) and ASM-enabled OpenSSL 3.5.6.

| Workload | Upstream Default (`v3.13.13`) | Upstream PGO + ThinLTO (`v3.13.13`) | **This Fork (`angelo/3.13`)** | Speedup vs Upstream PGO+LTO | Speedup vs Upstream Default | Retired Insn Δ vs Default |
|---|---:|---:|---:|---:|---:|---:|
| **`json_dumps_longstr`** | 5.40 ms | 4.96 ms | **0.59 ms** | **8.36x** | **9.12x** | **-91.6%** |
| **`json_loads_longstr`** | 3.89 ms | 2.68 ms | **0.67 ms** | **4.03x** | **5.81x** | **-77.9%** |
| **`utf8_decode_1mb`** | 1.33 ms | 1.33 ms | **0.73 ms** | **1.83x** | **1.83x** | **-77.3%** |
| **`regex_findall`** | 83.84 ms | 47.01 ms | **48.01 ms** | 0.99x | **1.75x** | **-21.9%** |
| **`json_dumps_utf8`** | 17.28 ms | 14.32 ms | **10.93 ms** | **1.33x** | **1.58x** | **-30.6%** |
| **`json_dumps_ascii`** | 16.16 ms | 14.01 ms | **11.06 ms** | **1.28x** | **1.46x** | **-30.3%** |
| **`json_loads` (short keys)** | 14.90 ms | 10.74 ms | **10.65 ms** | **1.00x** | **1.40x** | **-15.8%** |
| **`ast_compile_marshal`** | 24.44 ms | 17.50 ms | **17.64 ms** | 0.99x | **1.39x** | **-23.4%** |
| **`zlib_compress_l6`** | 9.04 ms | 8.72 ms | **6.65 ms** | **1.31x** | **1.36x** | **-38.4%** |
| **`utf8_decode_small`** | 2.13 ms | 1.66 ms | **1.63 ms** | **1.00x** | **1.30x** | **-9.5%** |
| **`pure_py_recursion`** | 10.32 ms | 9.63 ms | **8.03 ms** | **1.22x** | **1.29x** | **-11.5%** |
| **`pure_py_loop`** | 4.14 ms | 3.99 ms | **3.98 ms** | **1.00x–1.03x** | **1.04x** | **-4.6%** |
| **`zlib_decompress`*** | 2.20 ms | 2.21 ms | 2.55 ms | 0.87x | 0.86x | -8.6% |
| **Cold startup (37 stdlib imports, sealed)** | — | 58.07 ms (checked-hash) | **54.72 ms** (`PYTHONSEALEDBYTECODE=1`) | **1.06x (-5.8%)** | — | — |

*\*`zlib_decompress` note: In `2026.12.2`, static `libdeflate 1.27` accelerates one-shot `zlib.compress`/`zlib.decompress` by `1.34x` / `1.57x` (`1.90x` cycles) over `zlib-ng`, eliminating the earlier `2026.12.1` `zlib-ng` vs Apple `libz` decompression deficit.*

See [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md) for the complete empirical breakdown (including `2026.12.2` M5 Max results, isolated `--with-tail-call-interp` vs computed-goto, `pymalloc` vs `PYTHONMALLOC=mimalloc`, and ABI verification).

---

## 100% `cp313` C-API & PyPI Wheel ABI Compatibility

Verified on macOS arm64 (`v3.13.13` / `2026.12.1` vs `angelo/3.13` `2026.12.2`):

- **C-API exported symbols:** `1,679 / 1,679` `_Py*`/`Py*` symbols matched (`0` missing).
- **ABI tags:** `SOABI = cpython-313-darwin`, `sys.abiflags = ""`, `cache_tag = cpython-313` (identical to upstream).
- **Unmodified `cp313` binary wheels:** Verified live importing and executing `numpy 2.3.4` (matrix multiply + FFT) and `zstandard 0.25.0` (compress + decompress) directly against the fork binary.
- **CPython regression suite:** **41/41 core suites passed (`8,336` tests, `0` failures)** — including `test_re`, `test_json`, `test_float`, `test_str`, `test_bytes`, `test_codecs`, `test_zlib`, `test_gzip`, `test_zipfile`, `test_int`, `test_opcodes`, `test_opcache`, `test_monitoring`, `test_sys_settrace`, `test_sys`, `test_compile`, `test_ast`, `test_marshal`, `test_ssl`, `test_hashlib`, `test_collections`, `test_dict`, `test_list`, `test_tuple`, `test_math`, `test_struct`, `test_decimal`, `test_sqlite3`, `test_import`, `test_ctypes`, `test_importlib` (including `test_sealed_bytecode`), `test_utf8_mode`, `test_capi`, `test_gc`, `test_generators`, `test_coroutines`, `test_asyncgen`, `test_exceptions`, `test_frame`, `test_dis`, and `test_generated_cases` (`34/34`).

---

## Quick Start — Building From Source

### macOS (Apple Silicon / Intel)

```bash
git clone -b angelo/3.13 https://github.com/call-me-sensei-app/cpython.git
cd cpython
./Tools/angelo/build_macos.sh --prefix "$PWD/dist/python-3.13" --seal-bytecode
```

Useful flags:
- `--openssl-dir DIR` / `--zlibng-dir DIR` / `--libdeflate-dir DIR`: reuse prebuilt static OpenSSL 3.5.6, `zlib-ng`, or `libdeflate 1.27` installs.
- `--no-zlibng` / `--no-libdeflate`: disable `zlib-ng` or `libdeflate` acceleration.
- `--no-tail-call`: build with computed gotos instead of `--with-tail-call-interp`.
- `--seal-bytecode`: precompile stdlib with PEP 552 `checked-hash` `.pyc` files and write `<prefix>/.python_sealed_bytecode`.

### Linux (x86-64 / arm64)

```bash
git clone -b angelo/3.13 https://github.com/call-me-sensei-app/cpython.git
cd cpython
./Tools/angelo/build_linux.sh --prefix "$PWD/dist/python-3.13" --seal-bytecode
```

Auto-prefers Angelo Clang 24 (`~/.compiler-toolchain/llvm`) with `--with-tail-call-interp`, `--with-lto=thin`, Ext-TSP block placement, `-fno-semantic-interposition`, static `libdeflate 1.27`, static `zlib-ng 2.3.3`, ASM-enabled OpenSSL 3.5.6, and optional `--with-bolt` for LLVM BOLT post-link optimization.

### Manual `./configure`

```bash
CC=clang CXX=clang++ ./configure \
  --with-tail-call-interp \
  --enable-optimizations \
  --with-lto=thin
make -j$(nproc 2>/dev/null || sysctl -n hw.ncpu) PROFILE_TASK=Tools/angelo/pgo_workload.py
```

---

## Embedding Notes (Static ThinLTO `libpython3.13.a` on macOS)

When statically embedding a `--with-lto=thin` build of `libpython3.13.a` into a native C/C++ host application (such as Blender or Angelo) that dynamically loads `.so` CPython extension modules, Apple `ld64` strips unreferenced bitcode C-API symbols unless the host executable links with:

```text
-flto=thin -Wl,-export_dynamic -Wl,-force_load,/path/to/libpython3.13.a
```

---

## Branch Layout & Syncing With Upstream `python/cpython`

| Branch | Purpose |
|---|---|
| `angelo/3.13` *(default)* | Maintained patch stack on top of upstream `v3.13.13` (rebased onto future `3.13.x` security releases). |
| `3.13` | Clean mirror of `python/cpython` `3.13` (no fork commits). |
| `main` | Clean mirror of `python/cpython` `main` (no fork commits). |

To pull upstream `3.13.x` security updates and rebase the fork stack:

```bash
git remote add upstream https://github.com/python/cpython.git
git fetch upstream --tags
git checkout 3.13 && git merge --ff-only upstream/3.13
git checkout angelo/3.13 && git rebase v3.13.14   # or upstream/3.13
```

---

## Upstream CPython Documentation

For complete upstream build instructions, platform notes, and PSF copyright/license details, see [README.rst](README.rst) and [LICENSE](LICENSE).
