"""Verify direct fork sources, one-variant recipes and isolated assembly."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.core import PROJECT, archives, digest, read
from scripts.prepare import (
    CHAT, CMAKE, CONFIG, LAYERS, PACKAGE, REPO, apply_group, check_config, inputs, shared_frontend,
)


class Checkout(unittest.TestCase):
    def test_common_application_files_match_the_pinned_sources(self):
        common = {name: (path, sha) for name, path, sha in shared_frontend()}
        self.assertTrue({"glimmer.py", "models.yaml", "default_config.toml"} <= common.keys())
        self.assertNotIn(CHAT, common)
        for path, sha in common.values():
            self.assertEqual(digest(REPO / path), sha, path)
        for kind in LAYERS:
            inventory = inputs(kind)
            self.assertEqual(inventory["@repo/" + CMAKE], digest(REPO / CMAKE))
            for path, sha in common.values():
                self.assertEqual(inventory["@repo/" + path], sha)
            for name in (CHAT, "_m5_requests.py"):
                self.assertEqual("@repo/" + PACKAGE + name in inventory, kind == "turbo")

    def test_vendored_patches_exclude_direct_sources(self):
        layer = PROJECT / LAYERS["turbo"][0]
        files = read(layer / "layer.json")["python"]["files"]
        direct = {key for key, row in files.items() if "checkout" in row}
        self.assertEqual(direct, {CHAT, "_m5_requests.py"})
        self.assertEqual(files[CHAT]["before"], read(PROJECT / "wheel.lock.json")["files"][CHAT])
        for name in direct:
            self.assertEqual(files[name]["checkout"], PACKAGE + name)
            self.assertEqual(digest(REPO / PACKAGE / name), files[name]["after"])
        for variant in ("exact", "turbo"):
            diff = (PROJECT / LAYERS[variant][0] / "python.patch").read_text()
            files = [s.split()[2] for s in diff.splitlines() if s.startswith("diff --git")]
            self.assertTrue(files)
            self.assertTrue(all(f.startswith("a/_vendor/") for f in files))

    def test_post_release_config_is_cuda_only(self):
        with tempfile.TemporaryDirectory() as folder:
            release = Path(folder) / "release.toml"
            checkout = Path(folder) / CONFIG
            cfg = "dflash_n_draft = 7\n[backends.cuda]\ndflash = false\n"
            release.write_text(cfg)
            checkout.write_text(cfg.replace("false", "true"))
            check_config(release, checkout)
            checkout.write_text(cfg.replace("false", "true").replace("7", "15"))
            with self.assertRaisesRegex(ValueError, "CUDA DFlash"):
                check_config(release, checkout)
            checkout.write_text(cfg)
            with self.assertRaisesRegex(ValueError, "CUDA DFlash"):
                check_config(release, checkout)

    def test_cross_variant_or_unknown_checkout_copy_rejected(self):
        name = "_m5_requests.py"
        spec = {"files": {name: {"before": None, "checkout": PACKAGE + name,
                                 "after": digest(REPO / PACKAGE / name)}}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for kind in ("exact", "test-reference"):
                with self.assertRaisesRegex(ValueError, "direct source"):
                    apply_group(PROJECT / LAYERS[kind][0], "python", path, spec)
            self.assertFalse((path / name).exists())
            apply_group(PROJECT / LAYERS["turbo"][0], "python", path, spec)
            self.assertEqual(digest(path / name), spec["files"][name]["after"])
            spec["files"][name]["checkout"] = "../somewhere"
            with self.assertRaisesRegex(ValueError, "direct source"):
                apply_group(PROJECT / LAYERS["turbo"][0], "python", path, spec)

    def test_original_muse_tar_is_audit_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("scripts.core.checked") as check:
                normal = archives(root)
                self.assertEqual(check.call_count, 22)
                self.assertNotIn("muse", {r["dir"] for r in normal["upstream"]})
                check.reset_mock()
                extended = archives(root, include_reference=True)
                self.assertEqual(check.call_count, 23)
                self.assertIn("muse", {r["dir"] for r in extended["upstream"]})

