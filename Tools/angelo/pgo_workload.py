"""Deterministic, stdlib-only PGO training workload for call-me-sensei-app/cpython.

Exercises hot CPython interpreter, allocator, regex, JSON, Unicode, compression,
crypto, AST/marshal, and import paths so Profile-Guided Optimization builds hot
basic blocks and tail-call dispatch edges representative of real workloads.
"""

import ast
import collections
import gzip
import hashlib
import heapq
import json
import marshal
import math
import pathlib
import re
import struct
import zlib


class _Record:
    __slots__ = ("uid", "name", "coords", "flags")

    def __init__(self, uid, name, coords, flags=0):
        self.uid = uid
        self.name = name
        self.coords = coords
        self.flags = flags

    @property
    def key(self):
        return f"rec:1:{self.uid}"

    def norm2(self):
        x, y, z = self.coords
        return x * x + y * y + z * z


def _bench_pure_python_and_dispatch():
    # Tight arithmetic, recursion, generators, and attribute/method dispatch.
    def fib_iter(n):
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return a

    def ack_small(m, n):
        if m == 0:
            return n + 1
        if n == 0:
            return ack_small(m - 1, 1)
        return ack_small(m - 1, ack_small(m, n - 1))

    assert fib_iter(120) > 0
    assert ack_small(3, 5) == 253

    # Tight integer arithmetic (both small ints and refcount-1 compact heap ints)
    iacc = 1000
    for i in range(1, 20000):
        iacc = (iacc + i * 3) - (i >> 1)
    assert iacc > 0

    # N-body-like float loop + generator pipeline
    xs = [float(i) * 0.01 for i in range(400)]
    ys = [math.sin(x) for x in xs]
    total = 0.0
    for _ in range(15):
        total += sum(a * b + 0.5 for a, b in zip(xs, ys))
    assert total != 0.0


def _bench_json_unicode_and_zlib():
    objects = {}
    records = []
    for i in range(600):
        uid = 100000 + i
        rec = _Record(uid, f"Item_{i:04d}", (i * 0.125, -i * 0.25, (i % 17) * 0.05), i & 7)
        records.append(rec)
        fields = {
            "name": f"hash:{uid:032x}",
            "path": f"/workspace/assets/models/character_{i % 32}/mesh_{i:04d}.glb",
            "note": 'line1\nline2\t"quoted"\\escaped' if (i % 11 == 0) else f"clean_ascii_payload_{i:06d}",
            "label": f"日本語_{i}" if (i % 19 == 0) else f"label_{i:04d}",
            "flags": i & 15,
            "coords": [round(i * 0.1234567, 6), round(-i * 0.987654, 6), 1.0, 0.0, float(i) * 1e-4],
        }
        parts = ["v1", rec.key, fields["name"], fields["path"], fields["note"]]
        rev = hashlib.blake2b("|".join(parts).encode("utf-8"), digest_size=32).hexdigest()
        objects[rec.key] = {
            "summary": {
                "id": rec.key,
                "name": rec.name,
                "active": (i & 3) == 0,
                "revision": rev,
                "tags": [f"tag_{i % 16}", f"group_{i % 8}"],
            },
            "fields": fields,
        }

    total_norm = sum(r.norm2() for r in records if (r.flags & 1) == 0)
    assert total_norm > 0.0

    for _ in range(4):
        s_ascii = json.dumps(objects, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        s_utf8 = json.dumps(objects, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        blob = s_utf8.encode("utf-8")
        comp = zlib.compress(blob, level=3)
        raw = zlib.decompress(comp)
        comp6 = zlib.compress(blob, level=6)
        assert zlib.decompress(comp6) == blob
        raw_d = zlib.compress(blob, level=6, wbits=-15)
        assert zlib.decompress(raw_d, -15) == blob
        gz = gzip.compress(blob, compresslevel=3)
        assert gzip.decompress(gz) == blob
        decoded = raw.decode("utf-8")
        # Train predominantly on 1-byte ASCII JSON (matching real-world traffic)
        # while still covering 2-byte Unicode strings so PGO lays out the 1-byte
        # fast path as fallthrough in _json's scanner/encoder.
        for _ in range(5):
            parsed1 = json.loads(s_ascii)
            assert len(parsed1) == 600
        parsed2 = json.loads(decoded)
        assert len(parsed2) == 600

    # Pure ASCII + mixed UTF-8 decode + fastsearch find/count + float parse/repr
    ascii_buf = (b"abcdefghijklmnopqrstuvwxyz0123456789_:/.-=" * 4000)
    mv = memoryview(ascii_buf)
    for off in range(0, 16, 3):
        s = bytes(mv[off:]).decode("utf-8")
        assert len(s) == len(ascii_buf) - off
        s2 = bytes(mv[off:off + 4096]).decode("ascii")
        assert len(s2) == 4096

    mixed_utf8 = ("{\"path\":\"/assets/characters/hero/mesh_01.glb\",\"label\":\"日本語テキスト\"}\n" * 600).encode("utf-8")
    for _ in range(15):
        ms = mixed_utf8.decode("utf-8")
        assert ms.count("mesh_01") == 600 and ms.find("label") > 0 and ms.count('"') > 0
    assert ascii_buf.count(b"0123456789") == 4000 and ascii_buf.find(b"XYZ") == -1

    fstrs = [f"{(i - 500) * 0.1372915:.7f}" for i in range(1000)] + [f"{i * 1.23456789e-7:.12e}" for i in range(1, 300)]
    fvals = [float(fs) for fs in fstrs]
    freprs = [repr(v) for v in fvals]
    assert len(freprs) == len(fstrs)


def _bench_graph_and_spatial():
    n = 1500
    adj = [[] for _ in range(n)]
    grid = collections.defaultdict(list)
    for i in range(n):
        x = (i % 50) * 0.02
        y = (i // 50) * 0.02
        z = math.sin(x * 3.0) * math.cos(y * 3.0) * 0.1
        key = (int(math.floor(x / 0.05)), int(math.floor(y / 0.05)), int(math.floor(z / 0.05)))
        grid[key].append((i, x, y, z))
        if (i % 50) + 1 < 50:
            adj[i].append((i + 1, 0.02))
            adj[i + 1].append((i, 0.02))
        if i + 50 < n:
            adj[i].append((i + 50, 0.02))
            adj[i + 50].append((i, 0.02))
    for src in (0, 25, 749, 1499):
        dist = [1e30] * n
        dist[src] = 0.0
        pq = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
    hits = 0
    for gx in range(20):
        for gy in range(12):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    hits += len(grid.get((gx + dx, gy + dy, 0), ()))
    assert hits > 0


def _bench_ast_regex_crypto_and_exceptions():
    src = "\n".join(
        f"def f_{i}(a, b={i}):\n"
        f"    vals = [a + j for j in range(10) if (j & 1) == 0]\n"
        f"    return sum(vals) + (a + b) * {(i % 7) + 1}\n"
        for i in range(180)
    )
    compiled = None
    for _ in range(10):
        tree = ast.parse(src, "<pgo>", "exec")
        compiled = compile(tree, "<pgo>", "exec")
        assert compiled is not None
    raw_code = marshal.dumps(compiled)
    for _ in range(40):
        assert marshal.loads(raw_code) is not None

    pat_id = re.compile(r"(?:^|[._-])(cor|helper|corrective|fan|jcm|def_cor)(?:$|[._\d-])", re.I)
    pat_policy = re.compile(
        r"\b(bpy\.data\.[a-z_]+|os\.system|subprocess\.[A-Za-z_]+|__import__|eval|exec|open)\b"
    )
    pat_kv = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([-+]?\d+(?:\.\d+)?|\"[^\"]*\")")
    pat_ws = re.compile(r"\s+")
    names = [f"def_cor_arm_{i:03d}.L" if i % 3 == 0 else f"upper_arm_{i:03d}.R" for i in range(4000)]
    assert sum(1 for nm in names if pat_id.search(nm)) > 0

    haystack = (
        src + '\n# bpy.data.objects bpy.data.meshes os.system subprocess.Popen key="val" count=42\n'
    ) * 16
    total_hits = 0
    for _ in range(8):
        total_hits += len(pat_policy.findall(haystack))
        total_hits += sum(1 for _m in pat_kv.finditer(haystack))
    assert total_hits > 0 and len(pat_ws.sub(" ", haystack[:16384])) > 0

    paths = [pathlib.PurePosixPath(f"/opt/runtime/lib/python3.13/site-packages/pkg/mod_{i}.py") for i in range(400)]
    assert len([p.stem for p in paths if p.suffix == ".py"]) == 400

    caught = 0
    table = {f"k{i}": i for i in range(200)}
    for i in range(600):
        try:
            _ = table[f"k{i}"]
        except KeyError:
            caught += 1
    assert caught == 400

    buf = bytearray(struct.pack("<3000f", *[float(i) * 0.001 for i in range(3000)]))
    for _ in range(200):
        hashlib.sha256(buf).digest()
        hashlib.blake2b(buf, digest_size=32).digest()


def main():
    for _ in range(3):
        _bench_pure_python_and_dispatch()
        _bench_json_unicode_and_zlib()
        _bench_graph_and_spatial()
        _bench_ast_regex_crypto_and_exceptions()


if __name__ == "__main__":
    main()
