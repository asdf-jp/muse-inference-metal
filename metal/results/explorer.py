"""Offline comparison viewer. CSS-only filtering, no remote resources or telemetry."""
from html import escape
from .charts import NAMES, COLORS, number
from .tables import ORDER

VIEWS = {
    "first": ("First read", "One reader · cold", "No prior inference. The first answer also registers this document."),
    "repeat": ("One replay", "One reader · replay", "Same prompt and new seed. Only one position needs fresh input processing."),
    "shared": ("Shared × 8", "Eight questions · registered", "One prefix, eight different endings. Each reader adds 13 new input positions."),
    "charge": ("Include setup", "Registration + eight questions", "One registration and eight new answers. Rates exclude the registration output."),
    "independent": ("Independent × 8", "Eight documents · cold", "All documents are new. Decode can overlap pending prefill, so interpret its speed with caution."),
    "personal": ("Own replay × 8", "Eight documents · replay", "Each reader repeats their own input and seed. No cross-reader prefix is assumed."),
}

STYLE = """
*{box-sizing:border-box}
body{margin:0;color:#152c41;background:#f1f5f9;font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
  font-variant-numeric:tabular-nums}
main{max-width:1096px;margin:auto;padding:clamp(16px,4vw,44px) 22px 30px}
h1,h2,h3,p{margin:0}h1{font-size:clamp(28px,4vw,42px);letter-spacing:-.035em;line-height:1.12;margin:6px 0 10px}
h2{font-size:clamp(22px,3.2vw,28px);letter-spacing:-.025em;line-height:1.25;margin:0 0 7px}h3{font-size:16px}
small,p,footer{color:#445e76}small{display:block;font-size:14px}b,th,strong{font-weight:630}
code{color:#144e62}a{color:#134caf;text-underline-offset:3px}.eyebrow{font-weight:700;letter-spacing:.13em;color:#006951;font-size:12px}
nav{display:flex;gap:16px;flex-wrap:wrap;margin:15px 0 26px;font-size:14px}
.prompt{display:block;margin:10px 0 4px;font-size:14px;font-weight:650}
input{width:1px;height:1px;position:absolute;opacity:0}
label{display:inline-block;padding:8px 14px;border:1px solid #c5d4e0;border-radius:10px;background:white;
  font-weight:550;cursor:pointer;line-height:1.4;margin:0 5px 6px 0}
input:checked+label{color:white;background:#123954;border-color:#123954}
label:hover{background:#e4eff9}
input:focus-visible+label{outline:3px solid #0a67d6;outline-offset:2px}
article{display:none;padding:clamp(14px,3vw,30px);border-radius:16px;background:#fff;margin-top:17px;border:1px solid #d5dfea}
.top{display:flex;gap:10px;justify-content:space-between;align-items:baseline;flex-wrap:wrap}
.top span{background:#eef6fa;color:#17496b;border-radius:8px;padding:6px 12px;font-size:14px;font-weight:620}
.grid{display:grid;grid-template-columns:100px 1fr 190px;align-items:center;gap:15px 16px;padding:22px 0}
.grid small{font-size:13px}.track{height:13px;background:#e9eff4;border-radius:3px;position:relative}
.track i{display:block;height:100%;background:var(--ink);border-radius:3px}
.track span{display:block;position:absolute;top:5px;height:3px;background:#0c263f;min-width:1px;
  border-radius:2px;outline:1px solid #fff}
.value{text-align:right;font-size:19px;font-weight:670}.value small{font-weight:400}
.table{overflow-x:auto;max-width:100%}table{border-collapse:collapse;width:100%;font-size:15px;white-space:nowrap}
th,td{padding:12px 10px;text-align:right;border-bottom:1px solid #d5dfea}th:first-child,td:first-child{text-align:left}
thead th{background:#f4f7fb;color:#3d5872;font-size:13px}tbody th{color:var(--ink)}
article p{font-size:15px}.note{background:#f5f9fc;border-radius:10px;padding:13px 16px;margin-top:18px}
aside{border-top:1px solid #cad8e3;margin:24px 0 15px;padding-top:18px}aside p,footer{font-size:14px}footer{line-height:1.8}
@media(max-width:650px){main{padding:20px 12px}label{padding:8px 10px;font-size:14px}.grid{grid-template-columns:78px 1fr 109px;gap:14px 6px}
.grid b{font-size:14px}.grid small{font-size:11px}.value{font-size:16px}.value small{white-space:normal}th,td{padding:10px 7px}}
@media print{body{background:white}label,input,.prompt,nav{display:none}main{padding:0}article{border:none;padding:0}}
"""


def time(s):
    if s is None:
        return "—"
    if s < 1:
        return f"{s*1000:.0f} ms"
    if s >= 90:
        m, t = divmod(round(s),60)
        return f"{m:d}m {t:02d}s"
    return f"{s:.2f} s"


def choice(group, value, label, on):
    checked = " checked" if on else ""
    return (f'<input type="radio" id="{value}" name="{group}"{checked}>'
            f'<label for="{value}">{escape(label)}</label>')


def panel(k, phase, rows):
    _, title, description = VIEWS[phase]
    charge = phase == "charge"
    field = "with_owner_s" if charge else "wall_s"
    top = max(r[field+"_max"] for r in rows)
    parts = [f'<article class="len{k} {phase}"><div class="top"><h2>{title}</h2><span>{k}K per reader</span></div>',
             f'<p>{description}</p>']
    if phase in ("charge","shared"):
        n = 1 if k==512 else 256
        parts.append(f'<p>Registration generates {n} {"token" if n==1 else "tokens"}. '
                     f'Its time is {"included" if charge else "excluded"}.</p>')
    parts.append('<div class="grid"><small>Runtime</small><small>Time until all finish · lower is faster</small>'
                 '<small style="text-align:right">Median and range</small>')
    headers = (("Runtime","Trials","Owner","8 questions","End-to-end /s") if charge else
               ("Runtime","Trials","TTFT","Answer","Seen","Input/s","Decode/s","Per user/s","All /s","Peak GiB"))
    result = ['<div class="table" role="region" aria-label="Metrics" tabindex="0">'
              '<table><thead><tr>' + "".join("<th>"+a+"</th>" for a in headers) + '</tr></thead><tbody>']
    for row in sorted(rows,key=lambda r:ORDER[r["engine"]]):
        arm = row["engine"]
        style = "--ink:"+COLORS[arm]
        name = NAMES[arm]
        lo, mid, hi = [row[field+suffix] for suffix in ("_min","_median","_max")]
        desc = f'{time(lo)} – {time(hi)}' if row["n"]>1 else "single observation"
        marker = (f'<span style="width:{100*(hi-lo)/top:.4f}%;left:{100*lo/top:.4f}%"></span>'
                  if row["n"]>1 else "")
        parts.append(f'<b style="color:{COLORS[arm]}">{name}</b>'
                     f'<div class="track" aria-hidden="true" style="{style}"><i style="width:{100*mid/top:.4f}%"></i>'
                     f'{marker}</div><div class="value">{time(mid)}<small>{desc}</small></div>')
        if charge:
            cells = (time(row["owner_s_median"]),time(row["shared_s_median"]),number(row["with_owner_tps_median"]))
        else:
            cells = (time(row["mean_s_median"]),time(row["mean_body_s_median"]),
                     f'{row["total_bodies"]}/{row["total_c"]}',
                     *(number(row[m+"_median"]) for m in ("prefill_tps","decode_tps","individual_tps","total_tps","peak_gib")))
        result.append(f'<tr style="{style}"><th scope="row">{name}</th><td>{row["n"]}</td>'
                      + "".join("<td>"+s+"</td>" for s in cells) + "</tr>")
    parts += ["</div>", *result, "</tbody></table></div>"]
    if charge:
        note = ("Sum within each trial before taking the median. Owner and group medians may not add up. "
                "End-to-end divides the eight readers’ 2,048 IDs by combined time.")
    else:
        note = ("TTFT includes reasoning. Answer gives the mean wait among readers with visible text. Seen counts those readers. "
                "Input/s counts fresh input only. Decode/s starts at the first event. All /s includes input waiting. "
                "The process footprint includes retained allocations.")
    parts += [f'<p class="note">{note}</p>', "</article>"]
    return "".join(parts)


def build(target, grouped, costs):
    widgets, rules = [], []
    for k in (512,64,8):
        for phase in VIEWS:
            source = costs if phase == "charge" else grouped
            rows = [r for r in source if r["k"] == k and r["phase"] == ("shared" if phase=="charge" else phase)]
            if rows:
                widgets.append((k,phase,rows))
                rules.append(f'#k{k}:checked ~ #{phase}:checked ~ .len{k}.{phase}'+'{display:block}')
    if len(widgets) != 18 or not (target/"rp.svg").is_file() or any(
            {r["engine"] for r in rows} != set(ORDER) for _,_,rows in widgets):
        return
    reference = escape(NAMES["official"]) + " reference · " if NAMES["official"] != "Meta" else ""
    lines = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; base-uri \'none\'">',
             '<title>Glimmer performance · M5 Ultra</title><style>',STYLE,*rules,'</style></head><body><main>',
             '<div class="eyebrow">MUSE GLIMMER 1.5 30B &nbsp; / &nbsp; LOCAL MEASUREMENTS</div>',
             '<h1>How long do readers wait?</h1>',
             f'<p>{reference}Apple M5 Ultra · 80 GPU cores · 256 GiB · Metal INT4 · low effort · 256 output IDs per reader</p>',
             '<nav><a href="README.md">All tables</a><a href="waves.csv">Trials</a>'
             '<a href="summary.csv">Download CSV</a><a href="rp.svg">Natural role play</a></nav>',
             '<span class="prompt">Input per reader</span>']
    lines.extend(choice("length",f"k{k}",str(k)+"K",k==512) for k in (8,64,512))
    lines.append('<span class="prompt">Workload</span>')
    lines.extend(choice("workload",p,a[0],p=="shared") for p,a in VIEWS.items())
    lines.extend(panel(*v) for v in widgets)
    lines += ['<aside><h3>Reading the comparison</h3><p>Each bar starts at zero. The thin span covers observed extremes. '
              'The scale resets for each workload. Each server accepts eight requests. The 512K Meta run uses one shared '
              'save slot and one temporary capture slot. Exact and Turbo have eight of each. All three use named sessions '
              'for the main groups of eight at 512K. The 512K independent read and personal replay are single trials.</p></aside>',
              '<footer>All data are local. No scripts, accounts or external requests. Open the CSVs for unrounded values. '
              'Fixed workloads measure computing time. They do not assess response quality.</footer></main></body></html>']
    (target/"compare.html").write_text("\n".join(lines)+"\n",encoding="utf-8")
