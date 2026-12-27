"""No GPU, network, models or builds required."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.build import current, location
from scripts.core import PROJECT, VARIANTS, archives, digest, inside, inventory, read
from scripts.prepare import LAYERS, expand, inputs
from scripts.native import configure
from scripts.runtime import TURBO_ENV, arguments, environment
from bench.pressure import exceeded, budget


class Isolation(unittest.TestCase):
    def test_separate_sources(self):
        a = inputs("exact")
        b = inputs("turbo")
        for arm, other, paths in (("exact", "turbo", a), ("turbo", "exact", b)):
            self.assertIn(f"optimizations/glimmer/{arm}/native.patch", paths)
            self.assertFalse(any(p.startswith((f"optimizations/glimmer/{other}/", "checks/")) for p in paths))
        self.assertIn("optimizations/glimmer/common/tokenizer.inc", a.keys() & b.keys())
        self.assertEqual(VARIANTS, ("exact", "turbo"))
        self.assertEqual(set(LAYERS), {"exact", "turbo", "test-exact", "test-reference"})

    def test_patch_and_fragment_digests(self):
        import hashlib
        for group in {p for names in LAYERS.values() for p in names}:
            root = PROJECT / group
            for name, part in read(root / "layer.json").items():
                if "patch" in part:
                    self.assertEqual(digest(root / (name + ".patch")), part["patch"])
                for f, spec in part["files"].items():
                    inside(PROJECT, f)
                    if spec["before"] is None:
                        data = ((PROJECT.parent / spec["checkout"]).read_bytes()
                                if "checkout" in spec else expand(PROJECT / spec["copy"]))
                        self.assertEqual(hashlib.sha256(data).hexdigest(), spec["after"])
        common = PROJECT / "optimizations/glimmer/common"
        self.assertEqual(digest(common / "native.patch"), read(common / "portable.json")["patch"])

    def test_no_ambient_switch(self):
        with TemporaryDirectory() as d, patch.dict(os.environ, dict(TURBO_ENV, OX_TEACHER="/dev/null",
                                                                    PYTHONPATH="untrusted",
                                                                    EX9_OPTION="1")):
            exact = environment("exact", Path(d))
            self.assertTrue(exact.keys().isdisjoint(TURBO_ENV))
            self.assertTrue(exact.keys().isdisjoint({"OX_TEACHER", "PYTHONPATH", "EX9_OPTION"}))
            turbo = environment("turbo", Path(d))
            self.assertTrue(TURBO_ENV.items() <= turbo.items())
            self.assertEqual(turbo["MUSE_ULTRA_SPLITS"], "64")
            self.assertRaises(ValueError, environment, "mystery", Path(d))

    def test_build_flags(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            src = base / "src/executorch"
            kernels = src / "examples/models/muse-glimmer/helion_kernels"
            kernels.mkdir(parents=True)
            for n in (4, 5):
                for dtype in ("bf16", "q4"):
                    (kernels / f"m{n}_max_offgraph_{dtype}_kernels.cpp").touch()
            self.assertRaises(FileNotFoundError, configure, base, "turbo")
            extra = src / "backends/mlx/runtime/m5ultra_registry.cpp"
            extra.parent.mkdir(parents=True)
            extra.touch()
            for kind in LAYERS:
                flags = configure(base, kind)
                registry, = [s for s in flags if "ET_MLX_CACHE_KERNEL_SOURCES=" in s]
                self.assertEqual(str(extra) in registry, kind == "turbo")
                self.assertEqual("muse_metal" in " ".join(flags), kind == "turbo")
                self.assertIn("-DFETCHCONTENT_FULLY_DISCONNECTED=ON", flags)

    def test_mismatch_rejected(self):
        with TemporaryDirectory() as d:
            work = Path(d)
            root = location(work, "exact")
            root.mkdir()
            (root / "current.json").write_text(json.dumps({"variant": "turbo"}))
            self.assertRaisesRegex(ValueError, "pointer", current, work, "exact")
            self.assertRaises(ValueError, location, work, "../../x")
            self.assertRaises(ValueError, inside, work, "/etc")
            (work / "turbo").symlink_to(root)
            self.assertRaises(ValueError, location, work, "turbo")
            self.assertRaises(ValueError, inventory, work)

    def test_corrupt_download_rejected_offline(self):
        with TemporaryDirectory() as d:
            target = Path(d) / read(PROJECT / "sources.lock.json")["upstream"][0]["file"]
            target.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                archives(Path(d))
            self.assertEqual(target.read_bytes(), b"broken")

    def test_loopback(self):
        cli = arguments("/model", 18761)
        self.assertEqual(cli[cli.index("--host") + 1], "127.0.0.1")
        self.assertRaises(ValueError, arguments, "/model", 8082)
        self.assertRaises(ValueError, arguments, "/model", 80)
        self.assertRaises(ValueError, arguments, "/model", 18761, 1048577)

    def test_monitor_thresholds(self):
        start = [105, 68, 2, 12]
        self.assertEqual(budget(start, 1, True, 136, 300), 140)
        self.assertRaises(RuntimeError, budget, [74, 78, 1, 10], 1, True, 136, 300)
        self.assertRaises(RuntimeError, budget, start, 2, True, 136, 300)
        self.assertFalse(exceeded(start, [5, 31, 3, 12], 1, 134, 140, 300, 0))
        for x in ([4, 21, 3, 12], [4, 32, 9, 12], [4, 33, 2, 50]):
            self.assertTrue(exceeded(start, x, 1, 120, 140, 300, 0))
        self.assertTrue(exceeded(start, start, 1, 120, 140, 300, 33))


if __name__ == "__main__":
    unittest.main()
