"""Local invariants for published notice files. External archives are optional."""
import csv
import hashlib
import json
import tempfile
import unittest

from audit_notices import ROOT, affected_files
from pathlib import Path

IN = ROOT / "notices/inputs"


def records(name):
    with (IN / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Notices(unittest.TestCase):
    def test_source_and_wheel_pins(self):
        data = json.loads((ROOT/"sources.lock.json").read_text())
        upstream = data["upstream"] + list(data["mlx"].values())
        self.assertCountEqual(((x["file"],x["sha256"]) for x in upstream),
                              ((x["archive"],x["sha256"]) for x in records("sources.csv")))
        pins = [s.split("--hash=sha256:")[1] for s in (ROOT/"requirements.lock").read_text().splitlines()
                if s.strip() and not s.lstrip().startswith("#")]
        self.assertCountEqual(pins, [x["sha256"] for x in records("wheels.csv")])
        self.assertEqual(["tokenizers"],[x["package"] for x in records("wheels.csv")
                                        if int(x["notice_files"])==0])

    def test_layer_attributions(self):
        with tempfile.TemporaryDirectory() as path:
            affected_files(Path(path))
            self.assertEqual((Path(path)/"file-map.csv").read_bytes(), (IN/"file-map.csv").read_bytes())
        for row in records("file-map.csv"):
            self.assertTrue((ROOT / row["file"]).is_file(), row["file"])

    def test_native_notices(self):
        combined = (IN/"native-inputs.txt").read_bytes()
        for row in records("source-files.csv"):
            if row["notice"] == "native-inputs.txt":
                prefix = "--- {component}/{source_file} ---\n\n".format(**row).encode()
                self.assertEqual(combined.count(prefix),1)
                data = combined.split(prefix)[1][:int(row["bytes"])]
            else:
                data = (IN / row["notice"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(),row["sha256"],row["source_file"])
        self.assertEqual(hashlib.sha256((IN.parent / "Helion-BSD.txt").read_bytes()).hexdigest(),
                         "4fce2b0a1989015a96f625fe1eeed8d1450e35a4c7319a47f0788f7c54d2814f")

