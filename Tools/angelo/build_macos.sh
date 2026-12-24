#!/usr/bin/env bash
# Turnkey macOS build script for call-me-sensei-app/cpython (CPython 3.13.13).
# Builds static zlib-ng (compat mode) + static libdeflate + ASM-enabled OpenSSL 3.5.6
# + CPython 3.13 with Angelo Clang 24 (when installed) or Xcode Clang,
# --with-tail-call-interp, PGO, ThinLTO, and Ext-TSP block placement.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

PREFIX=""
WORK_DIR=""
OPENSSL_DIR=""
ZLIBNG_DIR=""
LIBDEFLATE_DIR=""
COMPILER="auto"
JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"
ENABLE_TAIL_CALL="auto"
ENABLE_PGO="1"
ENABLE_LTO="thin"
ENABLE_ZLIBNG="1"
ENABLE_LIBDEFLATE="1"
SEAL_BYTECODE="0"
DISABLE_TEST_MODULES="0"
MACOSX_TARGET="${MACOSX_DEPLOYMENT_TARGET:-13.0}"

ZLIBNG_VERSION="2.3.3"
ZLIBNG_SHA256="f9c65aa9c852eb8255b636fd9f07ce1c406f061ec19a2e7d508b318ca0c907d1"
LIBDEFLATE_VERSION="1.27"
LIBDEFLATE_SHA256="ba2050017be82bac2b18b0bb0e27f1991fc2365cbe5ad5582e05371c617ab1cb"
OPENSSL_VERSION="3.5.6"
OPENSSL_SHA256="deae7c80cba99c4b4f940ecadb3c3338b13cb77418409238e57d7f31f2a3b736"

usage() {
    cat <<EOF
Usage: $0 --prefix <install-dir> [options]

Options:
  --prefix DIR            Installation prefix (required)
  --work-dir DIR          Out-of-tree scratch build dir (default: <prefix>.build)
  --cc COMPILER           C compiler path or 'auto' (prefers Angelo Clang 24 if installed)
  --openssl-dir DIR       Use existing OpenSSL prefix instead of building 3.5.6
  --zlibng-dir DIR        Use existing zlib-ng compat prefix instead of building 2.3.3
  --no-zlibng             Link system zlib instead of zlib-ng
  --libdeflate-dir DIR    Use existing libdeflate prefix instead of building 1.27
  --no-libdeflate         Disable libdeflate one-shot zlib acceleration
  --tail-call             Force --with-tail-call-interp
  --no-tail-call          Disable --with-tail-call-interp (use computed gotos)
  --no-pgo                Skip Profile-Guided Optimization
  --no-lto                Disable Link-Time Optimization
  --seal-bytecode         Precompile stdlib with checked-hash .pyc and write .python_sealed_bytecode
  --disable-test-modules  Pass --disable-test-modules to configure
  --jobs N                Parallel build jobs (default: $JOBS)
EOF
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix) PREFIX="$2"; shift 2 ;;
        --work-dir) WORK_DIR="$2"; shift 2 ;;
        --cc) COMPILER="$2"; shift 2 ;;
        --openssl-dir) OPENSSL_DIR="$2"; shift 2 ;;
        --zlibng-dir) ZLIBNG_DIR="$2"; shift 2 ;;
        --no-zlibng) ENABLE_ZLIBNG="0"; shift ;;
        --libdeflate-dir) LIBDEFLATE_DIR="$2"; shift 2 ;;
        --no-libdeflate) ENABLE_LIBDEFLATE="0"; shift ;;
        --tail-call) ENABLE_TAIL_CALL="1"; shift ;;
        --no-tail-call) ENABLE_TAIL_CALL="0"; shift ;;
        --no-pgo) ENABLE_PGO="0"; shift ;;
        --no-lto) ENABLE_LTO="no"; shift ;;
        --seal-bytecode) SEAL_BYTECODE="1"; shift ;;
        --disable-test-modules) DISABLE_TEST_MODULES="1"; shift ;;
        --jobs) JOBS="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $1" >&2; usage ;;
    esac
done

[[ -n "$PREFIX" ]] || usage
PREFIX="$(mkdir -p "$PREFIX" && cd "$PREFIX" && pwd)"
WORK_DIR="${WORK_DIR:-${PREFIX}.build}"
mkdir -p "$WORK_DIR/downloads" "$WORK_DIR/build-python"

SDKROOT="$(xcrun --show-sdk-path)"
export SDKROOT
export MACOSX_DEPLOYMENT_TARGET="$MACOSX_TARGET"
ARCH="$(uname -m)"

# Prefer Angelo Clang 24 when installed (and capable of PGO if requested).
# Put Angelo bin first on PATH and pass portable CC=clang/CXX=clang++ so
# _sysconfigdata does not embed machine-specific absolute compiler paths.
USE_ANGELO_LLVM="0"
ANGELO_LLVM_BIN=""
if [[ "$COMPILER" == "auto" ]]; then
    for cand_root in "${COMPILER_TOOLCHAIN_LLVM_DIR:-}" "$HOME/.compiler-toolchain/llvm"; do
        if [[ -n "$cand_root" && -x "$cand_root/bin/clang" && -x "$cand_root/bin/ld64.lld" ]]; then
            pgo_ok="1"
            if [[ "$ENABLE_PGO" == "1" ]]; then
                if ! echo 'int main(void){return 0;}' \
                    | "$cand_root/bin/clang" -isysroot "$SDKROOT" -fprofile-instr-generate -fuse-ld=lld -x c - -o "$WORK_DIR/.pgo_probe" 2>/dev/null; then
                    pgo_ok="0"
                fi
                rm -f "$WORK_DIR/.pgo_probe"
            fi
            if [[ "$pgo_ok" == "1" ]]; then
                ANGELO_LLVM_BIN="$cand_root/bin"
                export PATH="$ANGELO_LLVM_BIN:$PATH"
                export CC=clang
                export CXX=clang++
                USE_ANGELO_LLVM="1"
                break
            fi
        fi
    done
    if [[ "$USE_ANGELO_LLVM" == "0" ]]; then
        # Explicit /usr/bin/clang avoids re-selecting Angelo clang if env.sh added it to PATH.
        export CC=/usr/bin/clang
        export CXX=/usr/bin/clang++
    fi
else
    if [[ "$COMPILER" == */clang && -x "$(dirname "$COMPILER")/ld64.lld" ]]; then
        ANGELO_LLVM_BIN="$(dirname "$COMPILER")"
        export PATH="$ANGELO_LLVM_BIN:$PATH"
        export CC=clang
        export CXX=clang++
        USE_ANGELO_LLVM="1"
    else
        export CC="$COMPILER"
        export CXX="${COMPILER%clang}clang++"
    fi
fi

echo "Using C compiler: $(command -v "$CC") ($("$CC" --version | head -n 1))"

# Keep build-only flags in *_NODIST so installed _sysconfigdata stays portable
# for third-party C-extension builds (pip install) on machines without lld.
NODIST_CFLAGS=""
NODIST_LDFLAGS=""
if [[ "$USE_ANGELO_LLVM" == "1" ]]; then
    export AR="llvm-ar"
    export RANLIB="llvm-ranlib"
    export LLVM_AR="llvm-ar"
    export LLVM_PROFDATA="llvm-profdata"
    NODIST_CFLAGS="-isysroot $SDKROOT"
    NODIST_LDFLAGS="-isysroot $SDKROOT -fuse-ld=lld"
fi

if [[ "$ENABLE_LTO" == "thin" ]]; then
    NODIST_LDFLAGS="${NODIST_LDFLAGS:+$NODIST_LDFLAGS }-Wl,-mllvm,-enable-ext-tsp-block-placement=1"
fi

download_verified() {
    local url="$1" dest="$2" expected="$3"
    if [[ ! -f "$dest" ]]; then
        echo "Downloading $url ..."
        curl -fsSL "$url" -o "$dest.tmp"
        mv "$dest.tmp" "$dest"
    fi
    local actual
    actual="$(shasum -a 256 "$dest" | awk '{print $1}')"
    if [[ "$actual" != "$expected" ]]; then
        echo "SHA-256 mismatch for $dest: got $actual, expected $expected" >&2
        exit 1
    fi
}

# 1. Build static zlib-ng (compat mode) unless provided or disabled.
ZLIB_ENV_CFLAGS=""
ZLIB_ENV_LIBS=""
if [[ "$ENABLE_ZLIBNG" == "1" ]]; then
    if [[ -z "$ZLIBNG_DIR" ]]; then
        ZLIBNG_DIR="$WORK_DIR/deps/zlib-ng"
        if [[ ! -f "$ZLIBNG_DIR/lib/libz.a" ]]; then
            local_tar="$WORK_DIR/downloads/zlib-ng-${ZLIBNG_VERSION}.tar.gz"
            download_verified \
                "https://github.com/zlib-ng/zlib-ng/archive/refs/tags/${ZLIBNG_VERSION}.tar.gz" \
                "$local_tar" "$ZLIBNG_SHA256"
            rm -rf "$WORK_DIR/src-zlibng" "$WORK_DIR/build-zlibng"
            mkdir -p "$WORK_DIR/src-zlibng"
            tar -xzf "$local_tar" -C "$WORK_DIR/src-zlibng" --strip-components=1
            cmake -S "$WORK_DIR/src-zlibng" -B "$WORK_DIR/build-zlibng" \
                -DCMAKE_C_COMPILER="$CC" \
                -DCMAKE_BUILD_TYPE=Release \
                -DCMAKE_INSTALL_PREFIX="$ZLIBNG_DIR" \
                -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOSX_TARGET" \
                -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
                -DBUILD_SHARED_LIBS=OFF \
                -DZLIB_COMPAT=ON \
                -DZLIB_ENABLE_TESTS=OFF \
                -DWITH_GTEST=OFF
            cmake --build "$WORK_DIR/build-zlibng" -j "$JOBS"
            cmake --install "$WORK_DIR/build-zlibng"
        fi
    fi
    ZLIB_ENV_CFLAGS="-I${ZLIBNG_DIR}/include"
    ZLIB_ENV_LIBS="${ZLIBNG_DIR}/lib/libz.a"
fi

# 1b. Build static libdeflate for one-shot zlib.compress/zlib.decompress acceleration.
if [[ "$ENABLE_LIBDEFLATE" == "1" ]]; then
    if [[ -z "$LIBDEFLATE_DIR" ]]; then
        LIBDEFLATE_DIR="$WORK_DIR/deps/libdeflate"
        if [[ ! -f "$LIBDEFLATE_DIR/lib/libdeflate.a" ]]; then
            local_tar="$WORK_DIR/downloads/libdeflate-v${LIBDEFLATE_VERSION}.tar.gz"
            download_verified \
                "https://github.com/ebiggers/libdeflate/archive/refs/tags/v${LIBDEFLATE_VERSION}.tar.gz" \
                "$local_tar" "$LIBDEFLATE_SHA256"
            rm -rf "$WORK_DIR/src-libdeflate" "$WORK_DIR/build-libdeflate"
            mkdir -p "$WORK_DIR/src-libdeflate"
            tar -xzf "$local_tar" -C "$WORK_DIR/src-libdeflate" --strip-components=1
            cmake -S "$WORK_DIR/src-libdeflate" -B "$WORK_DIR/build-libdeflate" \
                -DCMAKE_C_COMPILER="$CC" \
                -DCMAKE_BUILD_TYPE=Release \
                -DCMAKE_INSTALL_PREFIX="$LIBDEFLATE_DIR" \
                -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOSX_TARGET" \
                -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
                -DLIBDEFLATE_BUILD_STATIC_LIB=ON \
                -DLIBDEFLATE_BUILD_SHARED_LIB=OFF \
                -DLIBDEFLATE_BUILD_GZIP=OFF \
                -DLIBDEFLATE_BUILD_TESTS=OFF
            cmake --build "$WORK_DIR/build-libdeflate" -j "$JOBS"
            cmake --install "$WORK_DIR/build-libdeflate"
        fi
    fi
    ZLIB_ENV_CFLAGS="${ZLIB_ENV_CFLAGS:+$ZLIB_ENV_CFLAGS }-DHAVE_LIBDEFLATE=1 -I${LIBDEFLATE_DIR}/include"
    if [[ "$ENABLE_ZLIBNG" == "0" ]]; then
        ZLIB_ENV_LIBS="${LIBDEFLATE_DIR}/lib/libdeflate.a -lz"
    else
        ZLIB_ENV_LIBS="${ZLIB_ENV_LIBS:+$ZLIB_ENV_LIBS }${LIBDEFLATE_DIR}/lib/libdeflate.a"
    fi
fi

# 2. Build static OpenSSL 3.5.6 with hardware ASM (ARMv8 / x86_64) unless provided.
if [[ -z "$OPENSSL_DIR" ]]; then
    OPENSSL_DIR="$WORK_DIR/deps/openssl"
    if [[ ! -f "$OPENSSL_DIR/lib/libcrypto.a" ]]; then
        local_tar="$WORK_DIR/downloads/openssl-${OPENSSL_VERSION}.tar.gz"
        download_verified \
            "https://www.openssl.org/source/openssl-${OPENSSL_VERSION}.tar.gz" \
            "$local_tar" "$OPENSSL_SHA256"
        rm -rf "$WORK_DIR/src-openssl"
        mkdir -p "$WORK_DIR/src-openssl"
        tar -xzf "$local_tar" -C "$WORK_DIR/src-openssl" --strip-components=1
        (
            cd "$WORK_DIR/src-openssl"
            if [[ "$ARCH" == "arm64" ]]; then
                ./Configure darwin64-arm64-cc no-shared no-tests --prefix="$OPENSSL_DIR" --libdir=lib
            else
                ./Configure darwin64-x86_64-cc no-shared no-tests --prefix="$OPENSSL_DIR" --libdir=lib
            fi
            make -j "$JOBS" build_libs
            make install_sw
        )
    fi
fi

# 3. Configure CPython 3.13.13.
CFG_ARGS=(
    "--prefix=$PREFIX"
    "--with-openssl=$OPENSSL_DIR"
    "--without-system-libmpdec"
    "--enable-loadable-sqlite-extensions"
)

if [[ "$ENABLE_PGO" == "1" ]]; then
    CFG_ARGS+=("--enable-optimizations")
fi
if [[ "$ENABLE_LTO" != "no" ]]; then
    CFG_ARGS+=("--with-lto=$ENABLE_LTO")
fi
if [[ "$ENABLE_TAIL_CALL" == "1" ]]; then
    CFG_ARGS+=("--with-tail-call-interp")
elif [[ "$ENABLE_TAIL_CALL" == "auto" ]]; then
    if echo 'int f(int x); __attribute__((preserve_none)) int g(int x) { __attribute__((musttail)) return g(x); }' \
        | "$CC" -isysroot "$SDKROOT" -x c -c - -o /dev/null 2>/dev/null; then
        CFG_ARGS+=("--with-tail-call-interp")
    fi
fi
if [[ "$DISABLE_TEST_MODULES" == "1" ]]; then
    CFG_ARGS+=("--disable-test-modules")
fi

# Prevent weak-import crashes when building on newer Xcode SDKs targeting older macOS.
export ac_cv_func_pipe2=no
export ac_cv_func_dup3=no
if [[ "$ARCH" == "arm64" ]]; then
    export PYTHON_DECIMAL_WITH_MACHINE=ansi64
fi
if [[ -n "$ZLIB_ENV_CFLAGS" ]]; then
    export ZLIB_CFLAGS="$ZLIB_ENV_CFLAGS"
    export ZLIB_LIBS="$ZLIB_ENV_LIBS"
fi

cd "$WORK_DIR/build-python"
CFLAGS_NODIST="${CFLAGS_NODIST:+$CFLAGS_NODIST }${NODIST_CFLAGS}" \
LDFLAGS_NODIST="${LDFLAGS_NODIST:+$LDFLAGS_NODIST }${NODIST_LDFLAGS}" \
    "$SRC_DIR/configure" "${CFG_ARGS[@]}"

MAKE_ARGS=()
if [[ "$ENABLE_PGO" == "1" ]]; then
    MAKE_ARGS+=("PROFILE_TASK=$SRC_DIR/Tools/angelo/pgo_workload.py")
fi

make -j "$JOBS" ${MAKE_ARGS[@]+"${MAKE_ARGS[@]}"}
make install

if [[ "$SEAL_BYTECODE" == "1" ]]; then
    echo "Sealing stdlib bytecode (PEP 552 checked-hash + .python_sealed_bytecode)..."
    "$PREFIX/bin/python3.13" -m compileall -q -f -x '/test/' --invalidation-mode=checked-hash "$PREFIX/lib/python3.13"
    printf "sealed\n" > "$PREFIX/.python_sealed_bytecode"
fi

echo "Done! Installed optimized CPython to: $PREFIX/bin/python3.13"
