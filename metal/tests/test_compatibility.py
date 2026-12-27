"""Negative controls for trace alignment and bytewise comparison, CPU only."""
import csv
import tempfile
import unittest
from pathlib import Path

from bench.verify import (WIDTH, arrange, csv_out, difference, draws, input_chunks, load_row,
                          plan, score_report, sha, teacher)


class Compatibility(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.rows = {583:dict(prompt=11, cached=3, ids=[4, 11], c=1, label="unit",index=0)}
        self.targets = teacher(self.rows,self.root/"teacher.txt")
        self.blocks = {583:[(3,8,"abc")]}

    def panel(self, label, bit=0, change=False):
        p = self.root/label
        p.mkdir()
        d = bytearray(WIDTH)
        rows = []
        with (p/"s").open("wb") as f:
            for serial,i in enumerate((1,0)):
                d[0] = bit if i==1 else 0
                f.write(d)
                target = self.targets[583,11+i]
                rows.append(dict(seed=583,position=11+i,draw=target+int(change and i==1),
                                 forced=target,rows=8,row=i,serial=serial,sha256=sha(d)))
        csv_out(p,"draws.csv",rows)
        return p/"s",draws(p,p/"s",self.targets),self.blocks

    def test_byte_and_draw_are_separate(self):
        a = self.panel("a")
        b = self.panel("b",bit=1)
        c = self.panel("c",change=True)
        ab, = score_report("ab",self.rows,self.rows,a,b,self.rows)
        ac, = score_report("ac",self.rows,self.rows,a,c,self.rows)
        self.assertEqual((ab["score_equal"],ab["draw_equal"],ab["first_score_diff"]),(1,2,1))
        self.assertEqual((ac["score_equal"],ac["draw_equal"],ac["first_draw_diff"]),(2,1,1))
        self.assertFalse(ac["same_divergence"])

    def test_corrupt_sidecar_or_mismatched_size_fails(self):
        p,rows,_=self.panel("a")
        rows[583,11]["sha256"]="00"*32
        with p.open("rb") as f, self.assertRaises(ValueError):
            load_row(f,rows[583,11])
        with p.open("ab") as f:
            f.write(b"!")
        with self.assertRaises(ValueError):
            draws(p.parent,p,self.targets)

    def test_reject_duplicate_seed_and_position(self):
        p,_,_ = self.panel("a")
        log = p.parent/"draws.csv"
        with log.open() as f:
            records = list(csv.DictReader(f))
        with log.open("a") as f:
            csv.DictWriter(f, fieldnames=records[0]).writerow(records[0])
        with self.assertRaises(ValueError):
            draws(p.parent,p,self.targets)

    def test_block_gap(self):
        csv_out(self.root,"events.csv",[dict(stage="input",seed=583,position=4,n=7,hash="x")])
        with self.assertRaises(ValueError):
            input_chunks(self.root,self.rows)

    def test_first_id_mismatch(self):
        self.assertIsNone(difference([1,2],[1,2]))
        self.assertEqual(difference([1,2],[1]),1)
        self.assertEqual(difference([1,2],[1,3]),1)

    def test_same_requests_different_dispatch(self):
        for suite in ("single","shared","independent","boundary","bridge","serial"):
            groups, runs, context = plan(suite,8)
            ref = [x for label,g in groups for x in g]
            for r in runs:
                actual = arrange(groups,r.cap)
                self.assertEqual(ref,[x for label,g in actual for x in g])
                self.assertLessEqual(max(len(g) for label,g in actual),r.cap)
                if r.decode_control:
                    self.assertEqual((r.cap,r.keep,context),(8,8 if suite in ("bridge","serial") else 0,327680))
                    self.assertNotEqual(r.kind,"exact")

