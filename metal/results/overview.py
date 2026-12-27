"""README figures from the same matched trials and medians as the tables."""
from html import escape


COLORS = {"official": "#a3b6cd", "exact": "#73b8ff", "turbo": "#50e3bb"}


def _canvas(title, desc, height):
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}" '
           'role="img" aria-labelledby="title desc">',
           f'<title id="title">{title}</title><desc id="desc">{escape(desc)}</desc>',
           f'<rect width="1000" height="{height}" rx="18" fill="#0c1a2c"/>',
           '<g font-family="Helvetica Neue, Helvetica, Arial, sans-serif" fill="#f5f9ff">']

    def label(x, y, value, size=18, color="#b6c8dc", weight=400, align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{align}">{escape(value)}</text>')

    return svg, label


def overview(target, summary, pairs, reference):
    rows = {r["engine"]: r for r in summary if r["phase"] == "shared" and r["k"] == 512}
    matched = {r["variant"]: r for r in pairs if r["phase"] == "shared" and r["k"] == 512
               and r["reference"] == "official"}
    if set(rows) != {"official", "exact", "turbo"} or set(matched) != {"exact", "turbo"}:
        return
    count = rows["official"]["trials"]
    # Avoid comparing an incomplete subset against medians from a larger set.
    if any(r["n"] != count or r["trials"] != count or r["total_c"] != 8 * count
           for r in rows.values()) or any(r["waves"] != count or r["same_cache"] != 8 * count
                                         for r in matched.values()):
        return
    longest = max(r["wall_s_median"] for r in rows.values())
    names = {"official": reference, "exact": "Exact", "turbo": "Turbo"}
    title = "Eight questions on one cached 512K document"
    desc = "Median time to finish all requests. " + ", ".join(
        f'{name} {rows[key]["wall_s_median"]:.2f} seconds' for key, name in names.items())
    svg, label = _canvas(title, desc, 392)
    label(36, 48, title, 33, "#ffffff", 700)
    label(36, 82, 'Muse Glimmer 1.5 30B   ·   M5 Ultra (80 GPU cores)   ·   256 tokens per request   ·   low', 20)
    label(36, 133, "Runtime", 19)
    label(215, 133, "Time to finish all eight  ↓", 19)
    label(958, 133, "Speedup", 19, align="end")
    for i, (key, name) in enumerate(names.items()):
        y = 175 + 56 * i
        seconds = rows[key]["wall_s_median"]
        color = COLORS[key]
        label(36, y + 8, name, 25, color, 700)
        svg.append(f'<rect x="215" y="{y-12}" width="{470*seconds/longest:.2f}" height="24" rx="5" fill="{color}"/>')
        label(818, y + 8, f"{seconds:.2f} s", 25, "#ffffff", 500, "end")
        factor = 1 if key == "official" else matched[key]["wall_s_median"]
        label(958, y + 9, f"{factor:.2f}×", 30, color, 700, "end")
    svg.append('<path d="M36 325H964" stroke="#324961"/>')
    label(36, 363, f'Medians of {count} matched sets. Speedups use per-set ratios. Initial document load excluded.', 19)
    svg.extend(["</g>", "</svg>"])
    (target / "overview.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


def throughput(target, summary, pairs, reference):
    """Plot a single cold request at each length, with a shared scale per metric."""
    lengths = (8, 64, 512)
    names = {"official": reference, "exact": "Exact", "turbo": "Turbo"}
    rows = {(r["k"], r["engine"]): r for r in summary if r["phase"] == "first"}
    matches = {(r["k"], r["variant"]): r for r in pairs
               if r["phase"] == "first" and r["reference"] == "official"}
    count = rows.get((8, "official"), {}).get("trials", 0)
    if not count:
        return
    for k in lengths:
        for key in names:
            row = rows.get((k, key))
            if not row or row["trials"] != count or row["n"] != count or row["total_c"] != count:
                return
            if row["prefill_tps_n"] != count or row["decode_tps_n"] != count:
                return
            if key != "official":
                pair = matches.get((k, key))
                if not pair or pair["waves"] != count or pair["same_cache"] != count:
                    return

    title = "Single-request throughput"
    prefill = "prefill_tps_median"
    decode = "decode_tps_median"
    desc = "Median prefill and decode in tokens per second, respectively. " + " ".join(
        f'{k}K {name} {rows[k, key][prefill]:,.0f} and {rows[k, key][decode]:.1f}.'
        for k in lengths for key, name in names.items())
    svg, label = _canvas(title, desc, 524)
    label(36, 47, title, 33, "#ffffff", 700)
    label(962, 45, "Cold cache   ·   256 output tokens   ·   low", 20, align="end")
    label(36, 99, "Input", 19)
    label(142, 99, "Runtime", 19)
    for x, metric, heading, fmt in ((302, prefill, "Prefill", ",.0f"), (654, decode, "Decode", ".1f")):
        maximum = max(rows[k, key][metric] for k in lengths for key in names)
        label(x, 99, heading, 24, "#ffffff", 700)
        label(x + 307, 99, "tok/s  ↑", 19, align="end")
        for i, k in enumerate(lengths):
            top = 117 + 117 * i
            if metric == prefill:
                svg.append(f'<path d="M36 {top}H964" stroke="#324961"/>')
                label(36, top + 65, f"{k}K", 25, "#ffffff", 700)
            for j, (key, name) in enumerate(names.items()):
                y = top + 27 + 31 * j
                color = COLORS[key]
                if metric == prefill:
                    label(142, y + 7, name, 21, color, 600)
                value = rows[k, key][metric]
                svg.append(f'<rect x="{x}" y="{y-8}" width="{220*value/maximum:.2f}" '
                           f'height="16" rx="4" fill="{color}"/>')
                label(x + 307, y + 7, format(value, fmt), 22, color, 700, "end")
    svg.append('<path d="M36 468H964" stroke="#324961"/>')
    label(36, 504, "M5 Ultra   ·   80 GPU cores   ·   One active request, eight slots", 18)
    label(962, 504, f"Median of {count} runs per input" if count > 1 else "One run per input", 18, align="end")
    svg.extend(["</g>", "</svg>"])
    (target / "throughput.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")
