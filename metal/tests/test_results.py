"""CPU checks for latency, rate denominators and trial pairing."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from xml.etree import ElementTree

from bench.schedule import schedule
from results.charts import plot
from results.paired import compare
from results.tables import charges, grouped, METRICS, quantile, wave


def case(trial=0, engine="official", phase="shared", k=512):
    w = dict(phase=phase, k=k, c=2, wall_s=8., engine=engine, label=phase, trial=trial, run=engine,
             peak_gib=4., peak_rss_gib=3.)
    rows = []
    for i, start, end in ((0,1.,4.),(1,5.,8.)):
        r = dict(**w, index=i, post=i, seed=i, request_sha=str(i), prompt_sha=str(i), limit=7,
                 id_sha="a", reasoning_sha="b", answer_sha="c", finish="length", ttft_s=start,
                 body_s=2. if i==0 else None, new=1, cached=31, generated=7, done_s=end,
                 decode_tps=6/(end-start), start_s=0., worker_submitted_s=0., worker_first_s=start,
                 worker_done_s=end, natural=0, words=None, question=None, answer_chars=5,
                 answer_tokens=2, reason_tokens=4, after_eot=0)
        rows.append(r)
    return wave(w, rows), rows


class Measurements(TestCase):
    def test_label_comes_from_the_measured_worker(self):
        from results.report import official_label
        from scripts.core import PROJECT, WORKER, read
        legacy = read(PROJECT / "docs/data/compatibility/legacy-builds.json")
        old = dict(engine="official", worker_sha=legacy["official"][WORKER])
        current = read(PROJECT / "wheel.lock.json")
        new = dict(engine="official", worker_sha=current["files"]["_native/" + WORKER])
        self.assertEqual(official_label([old]), "Meta rc6")
        self.assertEqual(official_label([new]), "Meta rc7")
        with self.assertRaisesRegex(ValueError, "mixed"):
            official_label([old, new])

    def test_unfinished_next_header(self):
        from results.channels import measure
        from bench.fixtures import ids,sha
        initial = ids(" to=self<|message|>abc<|eom|>")
        end = ids("<|start|>assistant to")
        r = {"text_sha":sha(""),"reason_sha":sha("abc")}
        a,b = measure(initial,r), measure(initial + end,r)
        self.assertEqual(b["partial_header"],len(end))
        self.assertEqual(a["reason_tokens"],b["reason_tokens"])
        self.assertEqual(a["frame_tokens"]+len(end),b["frame_tokens"])
        self.assertEqual(a["reason_match"],1)
        self.assertEqual(b["reason_match"],1)

    def test_window_rates(self):
        w, _ = case()
        self.assertEqual(w["prefill_tps"], 2/5)
        self.assertEqual(w["total_tps"], 14/8)
        self.assertEqual(w["decode_tps"], 12/7)
        self.assertEqual(w["individual_tps"], 2)
        self.assertEqual(w["mean_body_s"], 2.)
        self.assertEqual(w["bodies"], 1)
        self.assertEqual(w["all_native_stream_s"], 0)
        self.assertEqual(w["stream_peak"], 1)
        self.assertEqual(w["pending_peak"], 2)
        self.assertTrue(w["started_early"])

    def test_primary_and_control_costs(self):
        a, _ = case()
        b = {**a, "phase":"shared_anon", "run":"second", "wall_s":10.}
        reg = {**a, "phase":"register", "generated":1, "wall_s":100.}
        first = {**b, "phase":"first", "generated":256, "wall_s":120.}
        independent = {**b, "phase":"independent", "run":"separate", "wall_s":864.}
        main, control = charges([a,b,reg,first,independent])
        self.assertEqual(main["with_owner_s"],108.)
        self.assertEqual(main["independent_over_owner"],8.)
        self.assertEqual(main["with_256_s"],128.)
        self.assertEqual(control["with_owner_s"],130.)
        with self.assertRaises(ValueError):
            charges([a,{**reg,"run":"failed"}])

    def test_median_of_ratios(self):
        with TemporaryDirectory() as root:
            windows, data = [], []
            for trial, (x,y) in enumerate(((10.,4.),(12.,1.),(15.,10.))):
                for engine, wall in (("official", x), ("exact", y)):
                    w, points = case(trial,engine)
                    setup, setup_points = case(trial,engine,phase="register")
                    windows.append({**setup,"wall_s":2.0})
                    data.extend(setup_points)
                    windows.append({**w,"wall_s":wall})
                    data.extend(points)
            paired, = [r for r in compare(windows,data,Path(root)) if r["phase"] == "shared"]
            self.assertEqual(paired["with_owner_s_median"],2.)
            self.assertEqual(paired["wall_s_median"],2.5)
            self.assertEqual(paired["mean_body_s_n"],0)
            self.assertEqual(paired["same_ids"],6)
            from results.report import paired as render_pairs
            self.assertIn("512K · Exact", "\n".join(render_pairs([paired])))
            data[-1]["seed"] = 17
            with self.assertRaises(ValueError):
                compare(windows,data,Path(root))

    def test_plot_and_complete_counts(self):
        self.assertEqual(quantile([3.,1.,2.,4.],.25),1.75)
        self.assertEqual(quantile([1.],.75),1.)
        row, _ = case()
        g, = grouped([row],METRICS)
        self.assertEqual(g["mean_body_s_n"],1)
        self.assertEqual(g["total_bodies"],1)
        with TemporaryDirectory() as root:
            p = Path(root)/"out.svg"
            plot(p,"One & two","Heat < power",(("wall_s","Time"),("decode_tps","Rate")),
                 [("512K",[g])],"No sites")
            doc = ElementTree.parse(p)
            self.assertEqual(len(doc.findall(".//{*}circle")),2)
            self.assertEqual(doc.find("{*}title").text,"One & two")

    def test_serial_plan(self):
        cases = list(schedule("all"))
        self.assertEqual(len(cases),102)
        self.assertEqual(len(set(cases)),102)
        for engine in ("official","exact","turbo"):
            self.assertEqual(sum(x.startswith(f"{engine}:") for x in cases),34)
            self.assertEqual(sum(x.startswith(f"{engine}:512:private:") for x in cases),1)
            self.assertEqual(sum(x.startswith(f"{engine}:") for x in schedule("warm512")),5)

    def test_overview_uses_paired_speedups_and_measured_version(self):
        from results.overview import overview
        rows = [dict(k=512, phase="shared", engine=name, n=3, trials=3, total_c=24,
                     wall_s_median=seconds)
                for name, seconds in (("official", 20), ("exact", 15), ("turbo", 4))]
        pairs = [dict(k=512, phase="shared", reference="official", variant=name,
                      waves=3, same_cache=24, wall_s_median=factor)
                 for name, factor in (("exact", 1.25), ("turbo", 4.5))]
        with TemporaryDirectory() as root:
            target = Path(root)
            overview(target, rows, pairs, "Meta rc7")
            svg = ElementTree.parse(target / "overview.svg")
            labels = [node.text for node in svg.findall(".//{*}text")]
            self.assertIn("Meta rc7", labels)
            self.assertIn("4.00 s", labels)
            self.assertIn("4.50×", labels)
            self.assertNotIn("5.00×", labels)

    def test_overview_skips_partial_or_mismatched_runs(self):
        from results.overview import overview
        rows = [dict(k=512, phase="shared", engine=name, n=2, trials=2, total_c=16)
                for name in ("official", "exact", "turbo")]
        pairs = [dict(k=512, phase="shared", reference="official", variant=name,
                      waves=2, same_cache=16) for name in ("exact", "turbo")]
        with TemporaryDirectory() as root:
            target = Path(root)
            overview(target, rows[:-1], pairs, "Meta rc7")
            pairs[-1]["same_cache"] -= 1
            overview(target, rows, pairs, "Meta rc7")
            self.assertFalse((target / "overview.svg").exists())

    def test_throughput_shows_only_matched_cold_runs(self):
        from results.overview import throughput
        rows = [dict(k=k, phase="first", engine=name, n=5, trials=5, total_c=5,
                     prefill_tps_n=5, decode_tps_n=5, prefill_tps_median=rate,
                     decode_tps_median=rate / 20)
                for k in (8, 64, 512)
                for name, rate in (("official", 1000), ("exact", 1500), ("turbo", 2000))]
        pairs = [dict(k=k, phase="first", reference="official", variant=name,
                      waves=5, same_cache=5)
                 for k in (8, 64, 512) for name in ("exact", "turbo")]
        rows.append(dict(rows[-1], phase="repeat", prefill_tps_median=9999))
        with TemporaryDirectory() as root:
            target = Path(root)
            chart = target / "throughput.svg"
            throughput(target, rows[:-2], pairs, "Meta rc7")
            self.assertFalse(chart.exists())
            throughput(target, rows, pairs[:-1], "Meta rc7")
            self.assertFalse(chart.exists())
            throughput(target, rows, pairs, "Meta rc7")
            doc = ElementTree.parse(chart)
            labels = [node.text for node in doc.findall(".//{*}text")]
            for label in ("8K", "64K", "512K", "Prefill", "Decode"):
                self.assertIn(label, labels)
            for label in ("Meta rc7", "2,000", "100.0"):
                self.assertEqual(labels.count(label), 3)
            self.assertNotIn("9,999", labels)
