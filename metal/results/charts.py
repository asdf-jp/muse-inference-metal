"""Small dependency-free paired dot plots with trial ranges and printed medians."""
from html import escape
from .tables import ORDER

COLORS = {"official": "#455a79", "exact": "#146bd1", "turbo": "#00835f"}
NAMES = {"official": "Meta", "exact": "Exact", "turbo": "Turbo"}
INK, MUTED, RULE = "#10243b", "#486075", "#d5dfea"


def number(n):
    if n is None:
        return "–"
    pattern = ",.0f" if n >= 1000 else ".1f" if n >= 10 else ".2f" if n >= 1 else ".3f"
    return format(n, pattern)


def upper(n):
    step = 1
    while n / step > 10:
        step *= 10
    while n / step < 1:
        step /= 10
    return step * next(v for v in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if v >= n / step)


def plot(path, title, note, panels, rows, foot):
    rows = [(caption, data) for caption, data in rows if data]
    if not rows:
        return
    description = [note, foot]
    out = []

    def label(x, y, txt, size=15, color=INK, weight=450, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(txt))}</text>')

    def line(x1, y1, x2, y2, color=RULE, width=1):
        out.append(f'<path d="M{x1:.2f},{y1:.2f} L{x2:.2f},{y2:.2f}" stroke="{color}" '
                   f'stroke-width="{width}" stroke-linecap="round"/>')

    stride, band, left, graph_width = 445, 35, 252, 341
    height = 204 + sum(band * len(v) + 24 for _, v in rows)
    out.append(f'<rect width="1140" height="{height}" rx="12" fill="#f7f9fc"/>')
    label(25, 40, title, 25, weight=730)
    label(25, 67, note, 16, MUTED)
    label(25, 104, "Workload", 14, MUTED, 650)
    label(125, 104, "Runtime", 14, MUTED, 650)
    label(222, 104, "n", 14, MUTED, 650, "end")
    maximum = {}
    for j, (metric, caption) in enumerate(panels):
        x = left + j*stride
        samples = [r[metric+"_max"] for _, values in rows for r in values if r[metric+"_max"] is not None]
        maximum[metric] = scale = upper(max(samples)) if samples and max(samples) > 0 else 1
        label(x, 104, caption, 16, INK, 670)
        for b in (0, 0.5, 1):
            xx = x + b*graph_width
            line(xx, 137, xx, height-74)
            label(xx, 127, f"{scale*b:g}", 13, MUTED, anchor="middle")
    start = 141
    for caption, values in rows:
        label(25, start+22, caption, 15, INK, 650)
        for item in sorted(values, key=lambda r: ORDER[r["engine"]]):
            engine, n = item["engine"], item["n"]
            y = start + 17
            color = COLORS[engine]
            label(125, y+5, NAMES[engine], 15, color, 660)
            label(222, y+5, n, 14, MUTED, anchor="end")
            for j, (metric, name) in enumerate(panels):
                x = left + j*stride
                lo, med, hi = [item[metric+"_"+p] for p in ("min","median","max")]
                if med is not None:
                    description.append(f"{caption} {engine}. {name} {number(med)}, range {number(lo)} to {number(hi)}.")
                    a, b, c = [x+v/maximum[metric]*graph_width for v in (lo, med, hi)]
                    line(x, y, x+graph_width, y, "#e7edf4", 2)
                    line(a, y, c, y, color, 3)
                    line(a, y-5, a, y+5, color, 1.5)
                    line(c, y-5, c, y+5, color, 1.5)
                    out.append(f'<circle cx="{b:.2f}" cy="{y}" r="6" fill="{color}" stroke="white" stroke-width="1.5"/>')
                label(x+graph_width+74, y+5, number(med), 15, INK, 655, "end")
            start += band
        line(24, start+9, 1115, start+9)
        start += 24
    label(25, height-43, foot, 14, MUTED)
    label(25, height-19, "M5 Ultra   /   80 GPU cores   /   256 GiB   ·   Muse Glimmer 1.5 30B   ·   low   ·   Each dot is a median. Bars span the observed range.", 14, MUTED)
    prefix = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 {height}" width="1140" height="{height}" '
              'role="img" aria-labelledby="title desc">\n'
              f'<title id="title">{escape(title)}</title>\n<desc id="desc">{escape(" ".join(description))}</desc>\n'
              '<g font-family="Helvetica Neue, Helvetica, Arial, sans-serif" style="font-variant-numeric:tabular-nums">')
    path.write_text(prefix + "\n" + "\n".join(out) + "\n</g>\n</svg>\n", encoding="utf-8")


def draw(target, data, costs):
    def group(p, k, src=data):
        return [r for r in src if r["phase"] == p and r["k"] == k]

    def contexts(p, src=data):
        return [(f"{k}K", group(p,k,src)) for k in (8,64,512)]

    plot(target / "solo.svg", "One reader, empty cache", "First 256 generated tokens. Each trial starts a new server with eight active slots.",
         (("prefill_tps", "Effective prefill · tokens/s ↑"), ("decode_tps", "Output after first event · tokens/s ↑")),
         contexts("first"), "Effective prefill includes transport, tokenization and the first notification. The generated continuation can change by runtime.")
    plot(target / "shared.svg", "Eight questions on a cached document", "Eight simultaneous users, 256 generated tokens each. Each user reads 13 new input tokens.",
         (("decode_tps", "Aggregate decode · tokens/s ↑"), ("wall_s", "Last completion · seconds ↓")),
         contexts("shared"), "Registration excluded. At 512K the primary series uses eight named sessions after a one-token registration in every runtime.")
    plot(target / "cost.svg", "One document, eight readers", "Cost of registering the document and answering eight new questions. The single-reader replay is excluded.",
         (("owner_s", "Registration · seconds ↓"), ("with_owner_s", "Registration + eight answers · seconds ↓")),
         contexts("shared", costs), "Registration generates 256 tokens at 8K and 64K, one at 512K. Charging the full registration changes the practical speedup.")
    plot(target / "long.svg", "512K per reader, after prefill", "Shared document versus replay of eight different documents. Each reader generates 256 tokens.",
         (("mean_s", "Mean first notification · seconds ↓"), ("peak_gib", "Sampled process footprint · GiB ↓")),
         [("Shared",group("shared",512)),("Own",group("personal",512))],
         "The replay of private documents is a single control per runtime. The footprint includes memory retained by the same worker.")
    rp = group("rp",8)
    full_rp = rp and all(r["trials"] == 3 and r["n"] == 12 for r in rp)
    rp_note = ("Four scenes × three seeds" if full_rp else "Four scenes per trial") + ", about 8K input per scene. Completion includes reasoning and response."
    plot(target / "rp.svg", "Japanese role play, natural stopping", rp_note,
         (("mean_body_s", "First answer text · seconds ↓"), ("wall_s", "Completion · seconds ↓")),
         [("C = 1",rp)], "Time to first answer includes only streams that reached visible text. See the table for lengths and stop counts.")
