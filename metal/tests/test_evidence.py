"""CPU-only checks of replay inputs, negative controls and evidence accounting."""
import json
import unittest

from bench.archive import metadata
from bench.fixtures import sha
from bench.low import groups, inspect_calls, SECTIONS, history
from bench.verify import plan
from verify_compatibility import (DATA, agree, chunk_sizes, fixed_check, mismatch_ranges, read,
                                  render, summarize, turbo_numerics, unique)


class Inputs(unittest.TestCase):
    def test_one_slot_history_and_intentional_retry(self):
        previous=history("official")
        requests={label:(meta,body) for section in SECTIONS for label,[(meta,body)] in groups(section)}
        self.assertEqual(list(previous),list(requests))
        self.assertEqual(len(requests),23)
        self.assertEqual(len(set(m["seed"] for m,b in requests.values())),22)
        self.assertEqual(requests["tool4-2"],requests["tool4-retry"])
        for key,(m,b) in requests.items():
            self.assertEqual(previous[key]["req"],sha(b))
            self.assertEqual(json.loads(b)["reasoning_effort"],"low")

    def test_tool_arguments_and_identifier(self):
        target=["check",dict(warehouse=11,code="A")]
        stream=[dict(index=0,id="unstable",type="function",function=dict(name="check",arguments='{"warehouse":11,')),
                dict(index=0,function=dict(arguments='"code":"A"}'))]
        digest,ok=inspect_calls(stream,target)
        self.assertTrue(ok)
        stream[0]["id"]="different"
        self.assertEqual(inspect_calls(stream,target),(digest,True))
        self.assertFalse(inspect_calls(stream+stream,target)[1])
        self.assertFalse(inspect_calls(stream+[dict(index=1)],target)[1])
        self.assertFalse(inspect_calls(stream+[dict(index=0,id="new")],target)[1])
        stream[0]["function"]["arguments"]='{"warehouse":12,"warehouse":11,'
        self.assertFalse(inspect_calls(stream,target)[1])
        stream[0]["function"]["arguments"]='{"warehouse":11.0,'
        self.assertFalse(inspect_calls(stream,target)[1])
        self.assertFalse(inspect_calls(stream[:1],target)[1])

    def test_archive_plans(self):
        m=metadata()
        self.assertEqual(sum(map(len,m.values())),306)
        self.assertEqual(len({r["request_sha"] for rows in m.values() for r in rows}),305)
        for trial in ("vxedge","vxs4","vxmodes","vxp3"):
            archived,runs,context=plan("archive",8,trial)
            self.assertEqual([sha(raw) for _,g in archived for meta,raw in g],
                             [r["request_sha"] for r in m[trial]])
            self.assertEqual(len({meta["seed"] for _,g in archived for meta,b in g}),len(m[trial]))
            self.assertTrue(all(json.loads(b)["reasoning_effort"]=="xhigh" for _,g in archived for meta,b in g))
            self.assertEqual([run.keep for run in runs],[1]*4)
            self.assertEqual([run.cap for run in runs],[1,int(m[trial][0]["exact_cap"])]*2)
        with self.assertRaises(ValueError):
            plan("archive",8,"not-a-test")

    def test_known_blocks(self):
        self.assertEqual(chunk_sizes("2x511 8"),[511,511,8])
        self.assertEqual(mismatch_ranges("0 3..7 10",11),[0,3,4,5,6,7,10])
        for s in ("10..11","3..6 6","4 3","4..0","-1","4..5..6"):
            with self.assertRaises(ValueError):
                mismatch_ranges(s,11)

    def test_same_exact_requests_different_arrival(self):
        shared,arms,ctx=plan("bridge",8)
        serial,others,other_ctx=plan("serial",8)
        self.assertEqual((arms,ctx),(others,other_ctx))
        self.assertEqual([e for _,g in shared for e in g],[e for _,g in serial for e in g])
        self.assertEqual([len(g) for _,g in shared],[1,1,8])
        self.assertEqual([len(g) for _,g in serial],[1]*10)


class Evidence(unittest.TestCase):
    def test_counterexample_is_detected(self):
        data=DATA/"compatibility"
        normal=unique(read(data/"ordinary.csv"),"suite","run","seed")
        trace,=(r for r in read(data/"fixed.csv") if r["suite"]=="boundary-8"
                and r["run"]=="rc8-d8-trace" and r["prompt"]=="513")
        row=normal["boundary-8","rc8-d8",trace["seed"]]
        self.assertFalse(agree(row))
        fixed_check(trace,row)
        self.assertEqual(trace["first_score_diff"],"0")
        self.assertEqual(trace["first_draw_diff"],"24")
        for k,v in (("first_score_diff",""),("draw_equal","128"),("bytes_per_side","1"),
                    ("chunks","512"),("fp32_sha",trace["fp32_ref_sha"]),("seed","0")):
            with self.assertRaises(ValueError):
                fixed_check({**trace,k:v},row)

    def test_summary(self):
        path=DATA/"compatibility"/"summary.csv"
        self.assertEqual(render(summarize()),path.read_text(encoding="utf-8"))

    def test_archived_turbo(self):
        z=turbo_numerics()
        self.assertEqual((z["same_argmax"],z["same_draw"],z["same_replayed_draw"]),(2869,1975,2676))
        self.assertEqual(z["positions"]-z["same_turbo_draw"],1104)
        self.assertAlmostEqual(z["tv"],.062437303833106965)


if __name__=="__main__":
    unittest.main()
