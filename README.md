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
2. **ARM64 NEON + x86-64 SSE2 SIMD `_json` + Zero-Temp-Object Direct Writer (`Modules/_json.c`)**
   - 16-byte SIMD string scanner and ASCII/UTF-8 escaper with `shrn` nibble-mask lane extraction on ARM64 NEON and `pmovmskb` on x86-64 SSE2 (portable scalar fallback everywhere else).
   - Direct-to-`_PyUnicodeWriter` string emission eliminates temporary `PyUnicodeObject` allocation and double copies for unescaped JSON keys and string values.
   - Deferred `_PyUnicodeWriter_Init()` + 32-byte scalar prologue in `scanstring_unicode()` keeps short-key JSON parsing at parity/faster while accelerating long-string parsing by **`4.03x–5.81x`** and long-string encoding by **`8.36x–9.12x`**.
3. **ARM64 NEON + x86-64 SSE2 64-Byte SIMD `ascii_decode()` (`Objects/unicodeobject.c`)**
   - Unaligned 64-byte and 16-byte SIMD loops (plus 8-byte word and scalar tails) for `bytes.decode("utf-8")` and `bytes.decode("ascii")`.
   - Measured **`1.83x`** faster on 1 MiB UTF-8/ASCII decoding with **`-77.3%` fewer retired instructions** vs upstream PGO + ThinLTO.
4. **Opt-In Sealed Checked-Hash Bytecode Fast Path (`PYTHONSEALEDBYTECODE=1`)**
   - Native support in `Lib/importlib/_bootstrap_external.py` (`SourceLoader.get_code()`) activated via `PYTHONSEALEDBYTECODE=1` or a `.python_sealed_bytecode` marker file in `sys.prefix` (overridden by `PYTHONCHECKBYTECODE=1` or `--check-hash-based-pycs always`; completely inactive by default).
   - Strictly validates `.pyc` magic number and PEP 552 header flags before skipping `.py` `stat()` + read + hash on precompiled hash-based `.pyc` files, while continuing normal mtime+size validation for timestamp `.pyc` files.
5. **Turnkey PGO + ThinLTO + `zlib-ng` + Hardware-ASM OpenSSL 3.5.6 Toolchain (`Tools/angelo/`)**
   - Deterministic multi-domain PGO training script ([`Tools/angelo/pgo_workload.py`](Tools/angelo/pgo_workload.py)), turnkey [`build_macos.sh`](Tools/angelo/build_macos.sh) and [`build_linux.sh`](Tools/angelo/build_linux.sh) (with `zlib-ng 2.3.3` compat mode, hardware-ASM OpenSSL 3.5.6, and optional LLVM BOLT on Linux), and an ABAB hardware-counter benchmark runner ([`Tools/angelo/benchmark.py`](Tools/angelo/benchmark.py)).

---

## Verified Benchmarks (Idle Apple M4 Pro, macOS arm64, Apple Clang 21.0.0)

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

*\*`zlib_decompress` nuance on macOS arm64: Apple's `/usr/lib/libz.1.dylib` uses proprietary arm64 inflate assembly that beats `zlib-ng 2.3.3` on small ~15 KiB streams while `zlib-ng` is **1.31x–1.36x faster** (`-38.4%` instructions) on `zlib.compress`. Pass `--no-zlibng` to `build_macos.sh` if your macOS workload is strictly decompression-dominated.*

See [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md) for the complete 5-table empirical breakdown (including isolated `--with-tail-call-interp` vs computed-goto, `pymalloc` vs `PYTHONMALLOC=mimalloc`, and ABI verification).

---

## 100% `cp313` C-API & PyPI Wheel ABI Compatibility

Verified on macOS arm64 (`v3.13.13` vs `angelo/3.13`):

- **C-API exported symbols:** `1,679 / 1,679` `_Py*`/`Py*` symbols matched (`0` missing).
- **ABI tags:** `SOABI = cpython-313-darwin`, `sys.abiflags = ""`, `cache_tag = cpython-313` (identical to upstream).
- **Unmodified `cp313` binary wheels:** Verified live importing and executing `numpy 2.3.4` (matrix multiply + FFT) and `zstandard 0.25.0` (compress + decompress) directly against the fork binary.
- **CPython regression suite:** **28/28 core suites passed (`6,019` tests, `0` failures)** — including `test_monitoring`, `test_sys_settrace`, `test_generators`, `test_coroutines`, `test_asyncgen`, `test_exceptions`, `test_frame`, `test_dis`, `test_opcodes`, `test_opcache`, `test_json`, `test_codecs`, `test_str`, `test_bytes`, `test_utf8_mode`, `test_unicodedata`, `test_zlib`, `test_gzip`, `test_hashlib`, `test_ssl`, `test_re`, `test_importlib` (including `test_sealed_bytecode`), `test_ctypes`, `test_capi`, `test_gc`, `test_marshal`, `test_ast`, and `test_compile`.

---

## Quick Start — Building From Source

### macOS (Apple Silicon / Intel)

```bash
git clone -b angelo/3.13 https://github.com/call-me-sensei-app/cpython.git
cd cpython
./Tools/angelo/build_macos.sh --prefix "$PWD/dist/python-3.13" --seal-bytecode
```

Useful flags:
- `--openssl-dir DIR` / `--zlibng-dir DIR`: reuse prebuilt static OpenSSL 3.5.6 or `zlib-ng` installs.
- `--no-zlibng`: link macOS system `libz` instead of `zlib-ng`.
- `--no-tail-call`: build with computed gotos instead of `--with-tail-call-interp`.
- `--seal-bytecode`: precompile stdlib with PEP 552 `checked-hash` `.pyc` files and write `<prefix>/.python_sealed_bytecode`.

### Linux (x86-64 / arm64)

```bash
git clone -b angelo/3.13 https://github.com/call-me-sensei-app/cpython.git
cd cpython
./Tools/angelo/build_linux.sh --prefix "$PWD/dist/python-3.13" --seal-bytecode
```

Uses Clang (`--with-tail-call-interp` + `--with-lto=thin` when Clang >= 19 is available) or GCC (`--with-lto` + `-ffat-lto-objects`), static `zlib-ng 2.3.3`, ASM-enabled OpenSSL 3.5.6, and optional `--with-bolt` for LLVM BOLT post-link optimization.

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
