"""Exercise documented commands on recorded subsets. No worker or network."""
import csv
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.etree import ElementTree

from bench.schedule import schedule

ROOT = Path(__file__).resolve().parents[1]
MEASURED = ROOT / "docs/data/measured"


def subset(dest, names):
    selected = {n.replace(":", "-") for n in names}
    dest.mkdir()
    files = sorted(MEASURED.glob("*.csv"))
    for file in files:
        with file.open(newline="", encoding="utf-8") as src, (dest/file.name).open(
                "x", newline="", encoding="utf-8") as out:
            reader = csv.DictReader(src)
            writer = csv.DictWriter(out, fieldnames=reader.fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(row for row in reader if row["run"] in selected)


def regenerate(source, out, *extra):
    return subprocess.run(
        [sys.executable, "-BS", str(ROOT/"summarize.py"), "render",
         "--data", str(source), "--out", str(out), *extra],
        capture_output=True, text=True, cwd=out.parent,
    )


class OfflineReports(TestCase):
    def check_output(self, out):
        self.assertTrue((out/"README.md").is_file())
        targets = re.findall(r"\]\(([^)]+)\)", (out/"README.md").read_text())
        if (out/"compare.html").exists():
            targets += re.findall(r'href="([^"]+)"', (out/"compare.html").read_text())
        for target in targets:
            self.assertTrue((out/target).resolve().is_relative_to(out.resolve()))
            self.assertTrue((out/target).is_file(), target)
        for path in out.glob("*.svg"):
            ElementTree.parse(path)

    def test_all_tables_and_plots(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"out"
            cmd = regenerate(MEASURED, out, "--full")
            self.assertEqual(cmd.returncode, 0, cmd.stderr)
            self.check_output(out)
            published = ROOT/"docs/results"
            self.assertEqual(sorted(p.name for p in published.iterdir() if p.is_file() and not p.name.startswith(".")),
                             sorted(p.name for p in out.iterdir()))
            for p in out.iterdir():
                self.assertTrue(p.read_bytes() == (published/p.name).read_bytes(), p.name)

    def test_subsets(self):
        quick = [f"{engine}:8:shared:0" for engine in ("official", "exact", "turbo")]
        groups = {key: list(schedule(key)) for key in ("short", "natural", "solo512", "warm512", "private512")}
        groups.update(quick=quick, one=["exact:8:private:0"], anonymous=["turbo:512:shared:0"],
                      rp=["official:8:rp:0"])
        for name, cases in groups.items():
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                root = Path(tmp)
                subset(root/"data", cases)
                out = root/"out"
                cmd = regenerate(root/"data", out)
                self.assertEqual(cmd.returncode, 0, cmd.stderr)
                self.check_output(out)
                self.assertFalse((out/"compare.html").exists())
                if name == "quick":
                    self.assertIn("9 measured intervals", (out/"README.md").read_text())
                if name == "rp":
                    self.assertNotIn("three seeds", (out/"rp.svg").read_text())

    def test_no_overwrite_or_partial_report(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            subset(root/"data", ["official:8:private:0"])
            out = root/"out"
            cmd = regenerate(root/"data", out, "--full")
            self.assertNotEqual(cmd.returncode, 0)
            self.assertFalse(out.exists())
            out.mkdir()
            (out/"summary.csv").write_text("keep")
            cmd = regenerate(root/"data", out)
            self.assertNotEqual(cmd.returncode, 0)
            self.assertIn("new output directory", cmd.stderr)
            self.assertEqual((out/"summary.csv").read_text(), "keep")
            self.assertEqual(list(out.iterdir()), [out/"summary.csv"])
