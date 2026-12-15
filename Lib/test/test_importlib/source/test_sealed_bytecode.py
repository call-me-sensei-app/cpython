import importlib._bootstrap_external as _bootstrap_external
import importlib.machinery
import os
import py_compile
import subprocess
import sys
import tempfile
import unittest


class CountingSourceFileLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname, path):
        super().__init__(fullname, path)
        self.stat_paths = []
        self.read_paths = []

    def path_stats(self, path):
        self.stat_paths.append(path)
        return super().path_stats(path)

    def get_data(self, path):
        self.read_paths.append(path)
        return super().get_data(path)


class SealedBytecodeTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self._orig_cache = _bootstrap_external._SEALED_BYTECODE_MARKER_CACHE
        self._orig_prefix = _bootstrap_external._SEALED_BYTECODE_PREFIX_CACHE
        self.addCleanup(self._restore_cache)

    def _restore_cache(self):
        _bootstrap_external._SEALED_BYTECODE_MARKER_CACHE = self._orig_cache
        _bootstrap_external._SEALED_BYTECODE_PREFIX_CACHE = self._orig_prefix

    def _write_module(self, name, source, mode):
        src_path = os.path.join(self.tmpdir.name, f"{name}.py")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(source)
        pyc_path = py_compile.compile(src_path, invalidation_mode=mode)
        return src_path, pyc_path

    def _run_child(self, code, env_updates=None, extra_args=()):
        env = os.environ.copy()
        env.pop("PYTHONSEALEDBYTECODE", None)
        env.pop("PYTHONCHECKBYTECODE", None)
        if env_updates:
            env.update(env_updates)
        return subprocess.run(
            [sys.executable, *extra_args, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )

    def test_default_validates_checked_hash_pyc(self):
        src_path, _ = self._write_module(
            "mod_default", "VALUE = 1\n", py_compile.PycInvalidationMode.CHECKED_HASH
        )
        with open(src_path, "w", encoding="utf-8") as f:
            f.write("VALUE = 2\n")
        res = self._run_child(
            f"import importlib.machinery as m; "
            f"ns = {{}}; exec(m.SourceFileLoader('mod_default', {src_path!r}).get_code('mod_default'), ns); "
            f"print(ns['VALUE'])"
        )
        self.assertEqual(res.stdout.strip(), "2")

    def test_sealed_env_skips_source_stat_and_hash_for_hash_pyc(self):
        src_path, pyc_path = self._write_module(
            "mod_sealed", "VALUE = 10\n", py_compile.PycInvalidationMode.CHECKED_HASH
        )
        # Mutate source after sealing; sealed mode must trust checked-hash .pyc
        # without statting or reading the source file.
        with open(src_path, "w", encoding="utf-8") as f:
            f.write("VALUE = 99\n")

        code = f"""
import importlib.machinery as m

class Loader(m.SourceFileLoader):
    def __init__(self, n, p):
        super().__init__(n, p)
        self.stats = []
        self.reads = []
    def path_stats(self, p):
        self.stats.append(p)
        return super().path_stats(p)
    def get_data(self, p):
        self.reads.append(p)
        return super().get_data(p)

loader = Loader('mod_sealed', {src_path!r})
ns = {{}}
exec(loader.get_code('mod_sealed'), ns)
assert ns['VALUE'] == 10, ns['VALUE']
assert {src_path!r} not in loader.stats, loader.stats
assert {src_path!r} not in loader.reads, loader.reads
assert {pyc_path!r} in loader.reads, loader.reads
print('OK')
"""
        res = self._run_child(code, env_updates={"PYTHONSEALEDBYTECODE": "1"})
        self.assertEqual(res.stdout.strip(), "OK")

    def test_check_override_and_cli_always_disable_sealed_mode(self):
        src_path, _ = self._write_module(
            "mod_override", "VALUE = 10\n", py_compile.PycInvalidationMode.CHECKED_HASH
        )
        with open(src_path, "w", encoding="utf-8") as f:
            f.write("VALUE = 42\n")

        snippet = (
            f"import importlib.machinery as m; "
            f"ns = {{}}; exec(m.SourceFileLoader('mod_override', {src_path!r}).get_code('mod_override'), ns); "
            f"print(ns['VALUE'])"
        )
        res_env = self._run_child(
            snippet,
            env_updates={"PYTHONSEALEDBYTECODE": "1", "PYTHONCHECKBYTECODE": "1"},
        )
        self.assertEqual(res_env.stdout.strip(), "42")

        # Re-seal so pyc has VALUE=10 again, then test --check-hash-based-pycs=always
        src_path2, _ = self._write_module(
            "mod_override2", "VALUE = 10\n", py_compile.PycInvalidationMode.CHECKED_HASH
        )
        with open(src_path2, "w", encoding="utf-8") as f:
            f.write("VALUE = 77\n")
        snippet2 = (
            f"import importlib.machinery as m; "
            f"ns = {{}}; exec(m.SourceFileLoader('mod_override2', {src_path2!r}).get_code('mod_override2'), ns); "
            f"print(ns['VALUE'])"
        )
        res_cli = self._run_child(
            snippet2,
            env_updates={"PYTHONSEALEDBYTECODE": "1"},
            extra_args=("--check-hash-based-pycs", "always"),
        )
        self.assertEqual(res_cli.stdout.strip(), "77")

    def test_sealed_mode_still_validates_timestamp_pyc_and_rejects_bad_magic(self):
        src_path, _ = self._write_module(
            "mod_ts", "VALUE = 1\n", py_compile.PycInvalidationMode.TIMESTAMP
        )
        with open(src_path, "w", encoding="utf-8") as f:
            f.write("VALUE = 123456\n")
        res = self._run_child(
            f"import importlib.machinery as m; "
            f"ns = {{}}; exec(m.SourceFileLoader('mod_ts', {src_path!r}).get_code('mod_ts'), ns); "
            f"print(ns['VALUE'])",
            env_updates={"PYTHONSEALEDBYTECODE": "1"},
        )
        self.assertEqual(res.stdout.strip(), "123456")

        # Corrupt magic number on hash-based pyc must fall back to compiling source.
        src_bad, pyc_bad = self._write_module(
            "mod_bad", "VALUE = 5\n", py_compile.PycInvalidationMode.CHECKED_HASH
        )
        with open(pyc_bad, "r+b") as f:
            f.write(b"\x00\x00\x00\x00")
        with open(src_bad, "w", encoding="utf-8") as f:
            f.write("VALUE = 88\n")
        res_bad = self._run_child(
            f"import importlib.machinery as m; "
            f"ns = {{}}; exec(m.SourceFileLoader('mod_bad', {src_bad!r}).get_code('mod_bad'), ns); "
            f"print(ns['VALUE'])",
            env_updates={"PYTHONSEALEDBYTECODE": "1"},
        )
        self.assertEqual(res_bad.stdout.strip(), "88")

    def test_prefix_marker_file_enables_sealed_mode(self):
        src_path, _ = self._write_module(
            "mod_marker", "VALUE = 314\n", py_compile.PycInvalidationMode.CHECKED_HASH
        )
        with open(src_path, "w", encoding="utf-8") as f:
            f.write("VALUE = 999\n")
        marker = os.path.join(self.tmpdir.name, ".python_sealed_bytecode")
        with open(marker, "w", encoding="utf-8") as f:
            f.write("sealed\n")

        code = f"""
import importlib._bootstrap_external as be
import importlib.machinery as m
import sys

sys.prefix = {self.tmpdir.name!r}
be._SEALED_BYTECODE_MARKER_CACHE = None
be._SEALED_BYTECODE_PREFIX_CACHE = None
ns = {{}}
exec(m.SourceFileLoader('mod_marker', {src_path!r}).get_code('mod_marker'), ns)
assert ns['VALUE'] == 314, ns['VALUE']
print('MARKER_OK')
"""
        res = self._run_child(code)
        self.assertEqual(res.stdout.strip(), "MARKER_OK")


if __name__ == "__main__":
    unittest.main()
