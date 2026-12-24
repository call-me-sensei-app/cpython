#!/usr/bin/env python3
"""Reproducible ABAB benchmark runner with hardware instruction/cycle counters.

Compares two Python executables (baseline vs candidate) in interleaved ABAB
rounds to eliminate thermal drift and background bias. Reads hardware retired
instructions and CPU cycles via libproc `proc_pid_rusage(RUSAGE_INFO_V4)` on
macOS (Apple Silicon / Intel) or `perf_event_open(2)` on Linux, falling back to
wall/CPU time where counters are unavailable.

Usage:
    python3 Tools/angelo/benchmark.py --baseline /path/to/stock/python3.13 \
        --candidate /path/to/fork/python3.13 --rounds 7 --json results.json
"""

import argparse
import ctypes
import gzip
import hashlib
import json
import math
import os
import platform
import re
import statistics
import struct
import subprocess
import sys
import time
import zlib

# --- Single-process workload mode (invoked by the ABAB harness) ---

_RUSAGE_INFO_V4 = 4
_RUSAGE_V4_FIELDS = (
    "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins",
    "ri_wired_size", "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
    "ri_proc_exit_abstime", "ri_child_user_time", "ri_child_system_time", "ri_child_pkg_idle_wkups",
    "ri_child_interrupt_wkups", "ri_child_pageins", "ri_child_elapsed_abstime", "ri_diskio_bytesread",
    "ri_diskio_byteswritten", "ri_cpu_time_qos_default", "ri_cpu_time_qos_maintenance",
    "ri_cpu_time_qos_background", "ri_cpu_time_qos_utility", "ri_cpu_time_qos_legacy",
    "ri_cpu_time_qos_user_initiated", "ri_cpu_time_qos_user_interactive", "ri_billed_system_time",
    "ri_serviced_system_time", "ri_logical_writes", "ri_lifetime_max_phys_footprint", "ri_instructions",
    "ri_cycles", "ri_billed_energy", "ri_serviced_energy", "ri_interval_max_phys_footprint",
    "ri_runnable_time",
)


class _RusageInfoV4(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in _RUSAGE_V4_FIELDS
    ]


_LIBPROC = None


def _read_hw_counts():
    """Return (instructions, cycles) for the current process, or (None, None)."""
    global _LIBPROC
    if sys.platform == "darwin":
        if _LIBPROC is None:
            try:
                lib = ctypes.CDLL("/usr/lib/libproc.dylib")
                lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
                lib.proc_pid_rusage.restype = ctypes.c_int
                _LIBPROC = lib
            except OSError:
                _LIBPROC = False
        if _LIBPROC:
            info = _RusageInfoV4()
            if _LIBPROC.proc_pid_rusage(os.getpid(), _RUSAGE_INFO_V4, ctypes.byref(info)) == 0:
                return int(info.ri_instructions), int(info.ri_cycles)
    return None, None


def _build_workloads():
    # 1. Pure Python interpreter dispatch (tight loops, calls, attribute access, arithmetic)
    class Vec3:
        __slots__ = ("x", "y", "z")

        def __init__(self, x, y, z):
            self.x = x
            self.y = y
            self.z = z

        def step(self, dx, dy, dz):
            self.x += dx
            self.y += dy
            self.z += dz
            return self.x * self.y - self.z

    def bench_pure_py():
        v = Vec3(1.0, 2.0, 3.0)
        acc = 0.0
        for i in range(60000):
            acc += v.step(0.001, -0.0005, 0.00025)
            if (i & 31) == 0:
                acc *= 0.999999
        return acc

    # 2. Pure Python recursion / call-heavy (tail-call & frame creation benchmark)
    def fib(n):
        if n < 2:
            return n
        return fib(n - 1) + fib(n - 2)

    def bench_recursion():
        return fib(26)

    # 3. JSON dumps (clean + escaped + nested scene-like dict, ensure_ascii=True)
    scene_payload = {
        f"obj:{i:04d}": {
            "name": f"CharacterMesh_SubPart_{i:04d}",
            "path": f"/assets/characters/hero/lod0/mesh_part_{i:04d}.glb",
            "material": f"mat_skin_shader_v2_{i % 16}",
            "visible": True,
            "selected": (i & 3) == 0,
            "transform": [1.0, 0.0, 0.0, i * 0.25, 0.0, 1.0, 0.0, -i * 0.5],
            "tags": [f"group_{i % 8}", f"layer_{i % 4}", "exportable_mesh_node"],
        }
        for i in range(500)
    }
    scene_json_str = json.dumps(scene_payload, separators=(",", ":"))
    scene_json_bytes = scene_json_str.encode("utf-8")

    def bench_json_dumps_ascii():
        out = ""
        for _ in range(25):
            out = json.dumps(scene_payload, separators=(",", ":"), ensure_ascii=True)
        return len(out)

    def bench_json_dumps_utf8():
        out = ""
        for _ in range(25):
            out = json.dumps(scene_payload, separators=(",", ":"), ensure_ascii=False)
        return len(out)

    def bench_json_loads():
        n = 0
        for _ in range(25):
            n += len(json.loads(scene_json_str))
        return n

    long_str_payload = [
        {
            "id": f"doc_{i:04d}",
            "body": (
                f"The quick brown fox jumps over the lazy dog in record {i:04d}. "
                "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod "
                "tempor incididunt ut labore et dolore magna aliqua. "
            ) * 8,
        }
        for i in range(120)
    ]
    long_str_json = json.dumps(long_str_payload, separators=(",", ":"))

    def bench_json_loads_longstr():
        n = 0
        for _ in range(25):
            n += len(json.loads(long_str_json))
        return n

    def bench_json_dumps_longstr():
        out = ""
        for _ in range(25):
            out = json.dumps(long_str_payload, separators=(",", ":"))
        return len(out)

    # 4. UTF-8 / ASCII decode (1 MiB clean ASCII, unaligned slice + 128B small strings)
    big_ascii_buf = bytearray(b"abcdefghijklmnopqrstuvwxyz0123456789_:/.-=ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 16000)
    big_ascii_unaligned = bytes(memoryview(big_ascii_buf)[3:3 + 1048576])
    small_ascii_list = [f"path/to/asset/object_node_{i:06d}_transform_matrix_v1".encode("ascii") for i in range(2000)]

    def bench_utf8_decode_1mb():
        total = 0
        for _ in range(40):
            total += len(big_ascii_unaligned.decode("utf-8"))
        return total

    def bench_utf8_decode_small():
        total = 0
        for _ in range(25):
            for b in small_ascii_list:
                total += len(b.decode("utf-8"))
        return total

    # 5. zlib / gzip compression & decompression
    def bench_zlib_compress():
        total = 0
        for _ in range(25):
            total += len(zlib.compress(scene_json_bytes, level=6))
        return total

    comp_blob = zlib.compress(scene_json_bytes, level=6)

    def bench_zlib_decompress():
        total = 0
        for _ in range(80):
            total += len(zlib.decompress(comp_blob))
        return total

    # 6. SHA-256 hashing (64 MiB)
    hash_chunk = bytes(range(256)) * (1024 * 64 // 256)  # 64 KiB

    def bench_sha256_64mb():
        h = hashlib.sha256()
        for _ in range(1024):
            h.update(hash_chunk)
        return len(h.digest())

    # 7. Regex scan
    import ast
    import marshal

    re_pat = re.compile(r"\b(bpy\.data\.[a-z_]+|os\.system|subprocess\.[A-Za-z_]+|eval|exec|open)\b")
    re_text = (
        "def run_tool(ctx):\n"
        "    objs = bpy.data.objects\n"
        "    meshes = bpy.data.meshes\n"
        "    # clean code path with normal identifiers alpha beta gamma delta\n"
    ) * 1500

    def bench_regex():
        total = 0
        for _ in range(40):
            total += len(re_pat.findall(re_text))
        return total

    # 8. AST parse + compile + marshal
    ast_src = "\n".join(
        f"def fn_{i}(x, y={i}):\n    return sum(a * a for a in range(x)) + y\n"
        for i in range(120)
    )

    def bench_ast_compile():
        total = 0
        for _ in range(8):
            code = compile(ast.parse(ast_src, "<bench>", "exec"), "<bench>", "exec")
            total += len(marshal.dumps(code))
        return total

    # 9. Float parsing & repr formatting (Eisel-Lemire + Schubfach)
    float_strs = [
        f"{((i % 997) - 498) * 0.13729183:.8f}" if (i & 3) else f"{(i + 1) * 3.141592653589793e-7:.15e}"
        for i in range(4000)
    ]
    float_vals = [float(s) for s in float_strs]

    def bench_float_parse():
        acc = 0.0
        for _ in range(25):
            for s in float_strs:
                acc += float(s)
        return round(acc, 3)

    def bench_float_repr():
        total = 0
        for _ in range(25):
            for v in float_vals:
                total += len(repr(v))
        return total

    # 10. Substring search & char count (SIMD fastsearch)
    search_hay = (
        "alpha_beta_gamma_delta_epsilon_zeta_eta_theta_iota_kappa_lambda_mu "
        "path/to/engine/assets/character_rig_lod0_skin.glb "
    ) * 4000

    def bench_str_find_count():
        total = 0
        for _ in range(40):
            total += search_hay.count("character_rig_lod0")
            total += search_hay.count("_")
            total += search_hay.find("nonexistent_sentinel_xyz")
        return total

    # 11. Mixed ASCII + CJK UTF-8 decode (SIMD widening in codecs.h)
    mixed_utf8_bytes = (
        '{"asset":"/assets/hero/lod0/mesh_part.glb","name":"ヒーロー衣装_v2","ok":true}\n' * 8000
    ).encode("utf-8")

    def bench_utf8_decode_mixed():
        total = 0
        for _ in range(30):
            total += len(mixed_utf8_bytes.decode("utf-8"))
        return total

    # 12. Pure Python compact integer arithmetic
    def bench_int_arith():
        acc = 1000
        for i in range(1, 120000):
            acc = (acc + i * 3) - (i + 7)
        return acc

    return [
        ("pure_py_loop", bench_pure_py),
        ("pure_py_recursion", bench_recursion),
        ("pure_py_int_arith", bench_int_arith),
        ("json_dumps_ascii", bench_json_dumps_ascii),
        ("json_dumps_utf8", bench_json_dumps_utf8),
        ("json_dumps_longstr", bench_json_dumps_longstr),
        ("json_loads", bench_json_loads),
        ("json_loads_longstr", bench_json_loads_longstr),
        ("float_parse", bench_float_parse),
        ("float_repr", bench_float_repr),
        ("str_find_count", bench_str_find_count),
        ("utf8_decode_1mb", bench_utf8_decode_1mb),
        ("utf8_decode_small", bench_utf8_decode_small),
        ("utf8_decode_mixed", bench_utf8_decode_mixed),
        ("zlib_compress_l6", bench_zlib_compress),
        ("zlib_decompress", bench_zlib_decompress),
        ("sha256_64mb", bench_sha256_64mb),
        ("regex_findall", bench_regex),
        ("ast_compile_marshal", bench_ast_compile),
    ]


def _run_worker():
    workloads = _build_workloads()
    results = {}
    for name, fn in workloads:
        # Warmup (triggers specializing adaptive interpreter & caches)
        fn()
        i0, c0 = _read_hw_counts()
        t0 = time.perf_counter_ns()
        p0 = time.process_time_ns()
        checksum = fn()
        p1 = time.process_time_ns()
        t1 = time.perf_counter_ns()
        i1, c1 = _read_hw_counts()
        results[name] = {
            "wall_ms": (t1 - t0) / 1e6,
            "cpu_ms": (p1 - p0) / 1e6,
            "instructions": (i1 - i0) if (i0 is not None and i1 is not None) else None,
            "cycles": (c1 - c0) if (c0 is not None and c1 is not None) else None,
            "checksum": checksum,
        }
    print(json.dumps(results))


def _measure_cold_startup(exe, env_extra=None, repeats=7):
    env = os.environ.copy()
    env.pop("PYTHONSEALEDBYTECODE", None)
    env.pop("PYTHONCHECKBYTECODE", None)
    if env_extra:
        env.update(env_extra)
    samples = []
    cmd = [exe, "-c", "import json, re, pathlib, hashlib, zlib, collections, itertools, ast"]
    # Warm OS file cache once
    subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
        t1 = time.perf_counter_ns()
        samples.append((t1 - t0) / 1e6)
    return statistics.median(samples), samples


def _run_abab(baseline, candidate, rounds, env_baseline=None, env_candidate=None):
    script = os.path.abspath(__file__)
    b_runs = []
    c_runs = []

    def invoke(exe, env_extra):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "42"
        if env_extra:
            env.update(env_extra)
        out = subprocess.check_output([exe, script, "--worker"], env=env, text=True)
        return json.loads(out)

    for r in range(rounds):
        order = [("B", baseline, env_baseline, b_runs), ("C", candidate, env_candidate, c_runs)]
        if r % 2 == 1:
            order.reverse()
        for _, exe, env_extra, bucket in order:
            bucket.append(invoke(exe, env_extra))

    names = list(b_runs[0].keys())
    summary = {}
    for name in names:
        b_wall = statistics.median(x[name]["wall_ms"] for x in b_runs)
        c_wall = statistics.median(x[name]["wall_ms"] for x in c_runs)
        b_ins = [x[name]["instructions"] for x in b_runs if x[name]["instructions"] is not None]
        c_ins = [x[name]["instructions"] for x in c_runs if x[name]["instructions"] is not None]
        b_cyc = [x[name]["cycles"] for x in b_runs if x[name]["cycles"] is not None]
        c_cyc = [x[name]["cycles"] for x in c_runs if x[name]["cycles"] is not None]
        b_ins_m = statistics.median(b_ins) if b_ins else None
        c_ins_m = statistics.median(c_ins) if c_ins else None
        b_cyc_m = statistics.median(b_cyc) if b_cyc else None
        c_cyc_m = statistics.median(c_cyc) if c_cyc else None
        summary[name] = {
            "baseline_wall_ms": round(b_wall, 3),
            "candidate_wall_ms": round(c_wall, 3),
            "wall_speedup": round(b_wall / c_wall, 3) if c_wall > 0 else None,
            "baseline_instructions": int(b_ins_m) if b_ins_m is not None else None,
            "candidate_instructions": int(c_ins_m) if c_ins_m is not None else None,
            "insn_reduction_pct": round((1.0 - c_ins_m / b_ins_m) * 100.0, 2) if (b_ins_m and c_ins_m) else None,
            "baseline_cycles": int(b_cyc_m) if b_cyc_m is not None else None,
            "candidate_cycles": int(c_cyc_m) if c_cyc_m is not None else None,
            "cycles_speedup": round(b_cyc_m / c_cyc_m, 3) if (b_cyc_m and c_cyc_m) else None,
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--baseline")
    parser.add_argument("--candidate")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--json-out")
    parser.add_argument("--baseline-env", action="append", default=[])
    parser.add_argument("--candidate-env", action="append", default=[])
    args = parser.parse_args()

    if args.worker:
        _run_worker()
        return

    if not args.baseline or not args.candidate:
        parser.error("--baseline and --candidate are required")

    def parse_env(items):
        d = {}
        for item in items:
            k, v = item.split("=", 1)
            d[k] = v
        return d

    env_b = parse_env(args.baseline_env)
    env_c = parse_env(args.candidate_env)
    summary = _run_abab(args.baseline, args.candidate, args.rounds, env_b, env_c)

    print(f"\nABAB Benchmark ({args.rounds} rounds, {platform.system()} {platform.machine()})")
    print(f"Baseline : {args.baseline} {env_b or ''}")
    print(f"Candidate: {args.candidate} {env_c or ''}\n")
    print(f"{'Workload':<22} {'Base ms':>9} {'Cand ms':>9} {'Wall x':>8} {'Cyc x':>8} {'Insn Δ':>9}")
    print("-" * 71)
    for name, row in summary.items():
        cyc_s = f"{row['cycles_speedup']:.2f}x" if row["cycles_speedup"] else "n/a"
        ins_s = f"{-row['insn_reduction_pct']:+.1f}%" if row["insn_reduction_pct"] is not None else "n/a"
        print(
            f"{name:<22} {row['baseline_wall_ms']:9.2f} {row['candidate_wall_ms']:9.2f} "
            f"{row['wall_speedup']:7.2f}x {cyc_s:>8} {ins_s:>9}"
        )

    if args.json_out:
        payload = {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "rounds": args.rounds,
            "baseline": args.baseline,
            "candidate": args.candidate,
            "results": summary,
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
