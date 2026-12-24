#!/usr/bin/env bash
# Turnkey Linux build script for call-me-sensei-app/cpython (CPython 3.13.13).
# Builds static zlib-ng (compat mode) + static libdeflate + ASM-enabled OpenSSL 3.5.6
# + CPython 3.13 with Angelo Clang 24 (when installed), PGO, ThinLTO + Ext-TSP
# + --with-tail-call-interp, -fno-semantic-interposition, and optional LLVM BOLT.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

PREFIX=""
WORK_DIR=""
OPENSSL_DIR=""
ZLIBNG_DIR=""
LIBDEFLATE_DIR=""
JOBS="$(nproc 2>/dev/null || echo 8)"
COMPILER="auto"
ENABLE_TAIL_CALL="auto"
ENABLE_PGO="1"
ENABLE_LTO="auto"
ENABLE_ZLIBNG="1"
ENABLE_LIBDEFLATE="1"
ENABLE_BOLT="0"
SEAL_BYTECODE="0"
DISABLE_TEST_MODULES="0"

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
  --cc COMPILER           C compiler: auto, clang, gcc, or explicit path (default: auto)
  --openssl-dir DIR       Use existing OpenSSL prefix instead of building 3.5.6
  --zlibng-dir DIR        Use existing zlib-ng compat prefix instead of building 2.3.3
  --no-zlibng             Link system zlib instead of zlib-ng
  --libdeflate-dir DIR    Use existing libdeflate prefix instead of building 1.27
  --no-libdeflate         Disable libdeflate one-shot zlib acceleration
  --tail-call             Force --with-tail-call-interp (requires Clang >= 19)
  --no-tail-call          Disable --with-tail-call-interp
  --no-pgo                Skip Profile-Guided Optimization
  --no-lto                Disable Link-Time Optimization
  --with-bolt             Pass --enable-bolt (requires llvm-bolt + perf)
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
        --with-bolt) ENABLE_BOLT="1"; shift ;;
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

USE_ANGELO_LLVM="0"
USE_LLD="0"
ANGELO_LLVM_BIN=""
if [[ "$COMPILER" == "auto" ]]; then
    for cand_root in "${COMPILER_TOOLCHAIN_LLVM_DIR:-}" "$HOME/.compiler-toolchain/llvm"; do
        if [[ -n "$cand_root" && -x "$cand_root/bin/clang" ]]; then
            pgo_ok="1"
            if [[ "$ENABLE_PGO" == "1" ]]; then
                probe_ld=()
                [[ -x "$cand_root/bin/ld.lld" ]] && probe_ld=(-fuse-ld=lld)
                if ! echo 'int main(void){return 0;}' \
                    | "$cand_root/bin/clang" -fprofile-instr-generate "${probe_ld[@]}" -x c - -o "$WORK_DIR/.pgo_probe" 2>/dev/null; then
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
        sys_clang="$(command -v clang || true)"
        if [[ -n "$sys_clang" && "$sys_clang" != *"/.compiler-toolchain/llvm/"* ]] && \
            echo '__attribute__((preserve_none)) int g(int x) { __attribute__((musttail)) return g(x); }' \
            | "$sys_clang" -x c -c - -o /dev/null 2>/dev/null; then
            export CC=clang
            export CXX=clang++
        else
            export CC="${CC:-gcc}"
            export CXX="${CXX:-g++}"
        fi
    fi
elif [[ "$COMPILER" == "clang" ]]; then
    export CC=clang
    export CXX=clang++
elif [[ "$COMPILER" == "gcc" ]]; then
    export CC=gcc
    export CXX=g++
else
    if [[ "$COMPILER" == */clang && -x "$(dirname "$COMPILER")/ld.lld" ]]; then
        ANGELO_LLVM_BIN="$(dirname "$COMPILER")"
        export PATH="$ANGELO_LLVM_BIN:$PATH"
        export CC=clang
        export CXX=clang++
        USE_ANGELO_LLVM="1"
    else
        export CC="$COMPILER"
        if [[ "$COMPILER" == *clang* ]]; then
            export CXX="${COMPILER%clang}clang++"
        elif [[ "$COMPILER" == *gcc* ]]; then
            export CXX="${COMPILER%gcc}g++"
        else
            export CXX="${CXX:-g++}"
        fi
    fi
fi

NODIST_CFLAGS="-fno-semantic-interposition"
NODIST_LDFLAGS=""
if [[ "$USE_ANGELO_LLVM" == "1" ]]; then
    [[ -x "$ANGELO_LLVM_BIN/llvm-ar" ]] && export AR="llvm-ar" LLVM_AR="llvm-ar"
    [[ -x "$ANGELO_LLVM_BIN/llvm-ranlib" ]] && export RANLIB="llvm-ranlib"
    [[ -x "$ANGELO_LLVM_BIN/llvm-profdata" ]] && export LLVM_PROFDATA="llvm-profdata"
    if [[ -x "$ANGELO_LLVM_BIN/ld.lld" ]]; then
        NODIST_LDFLAGS="-fuse-ld=lld"
        USE_LLD="1"
    fi
elif [[ "$CC" == *clang* ]] && command -v ld.lld >/dev/null 2>&1; then
    NODIST_LDFLAGS="-fuse-ld=lld"
    USE_LLD="1"
fi

download_verified() {
    local url="$1" dest="$2" expected="$3"
    if [[ ! -f "$dest" ]]; then
        echo "Downloading $url ..."
        curl -fsSL "$url" -o "$dest.tmp"
        mv "$dest.tmp" "$dest"
    fi
    local actual
    actual="$(sha256sum "$dest" | awk '{print $1}')"
    if [[ "$actual" != "$expected" ]]; then
        echo "SHA-256 mismatch for $dest: got $actual, expected $expected" >&2
        exit 1
    fi
}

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
                -DCMAKE_INSTALL_LIBDIR=lib \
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
                -DCMAKE_INSTALL_LIBDIR=lib \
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
            ./config no-shared no-tests -fPIC --prefix="$OPENSSL_DIR" --libdir=lib
            make -j "$JOBS" build_libs
            make install_sw
        )
    fi
fi

CFG_ARGS=(
    "--prefix=$PREFIX"
    "--with-openssl=$OPENSSL_DIR"
    "--enable-loadable-sqlite-extensions"
)

if [[ "$ENABLE_PGO" == "1" ]]; then
    CFG_ARGS+=("--enable-optimizations")
fi

if [[ "$ENABLE_LTO" == "auto" ]]; then
    if [[ "$CC" == *clang* ]]; then
        CFG_ARGS+=("--with-lto=thin")
        if [[ "$USE_LLD" == "1" ]]; then
            NODIST_LDFLAGS="${NODIST_LDFLAGS:+$NODIST_LDFLAGS }-Wl,-mllvm,-enable-ext-tsp-block-placement=1"
        fi
    else
        CFG_ARGS+=("--with-lto")
        NODIST_CFLAGS="${NODIST_CFLAGS:+$NODIST_CFLAGS }-ffat-lto-objects"
    fi
elif [[ "$ENABLE_LTO" != "no" ]]; then
    CFG_ARGS+=("--with-lto=$ENABLE_LTO")
    if [[ "$ENABLE_LTO" == "thin" && "$USE_LLD" == "1" ]]; then
        NODIST_LDFLAGS="${NODIST_LDFLAGS:+$NODIST_LDFLAGS }-Wl,-mllvm,-enable-ext-tsp-block-placement=1"
    fi
fi

if [[ "$ENABLE_TAIL_CALL" == "1" ]]; then
    CFG_ARGS+=("--with-tail-call-interp")
elif [[ "$ENABLE_TAIL_CALL" == "auto" ]]; then
    if echo '__attribute__((preserve_none)) int g(int x) { __attribute__((musttail)) return g(x); }' \
        | "$CC" -x c -c - -o /dev/null 2>/dev/null; then
        CFG_ARGS+=("--with-tail-call-interp")
    fi
fi

if [[ "$ENABLE_BOLT" == "1" ]]; then
    CFG_ARGS+=("--enable-bolt")
fi
if [[ "$DISABLE_TEST_MODULES" == "1" ]]; then
    CFG_ARGS+=("--disable-test-modules")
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
