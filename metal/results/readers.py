"""A common-scale timeline for each of the 120 main long-document answers."""
from collections import defaultdict
from html import escape
from .charts import COLORS, INK, MUTED, NAMES, RULE, upper
from .tables import ORDER


def plot(target, requests):
    draw(target/"readers.svg", requests, "shared", 512)
    draw(target/"private.svg", requests, "independent", 64)


def draw(path, requests, phase, k):
    rows = defaultdict(list)
    for r in requests:
        if (r["phase"], r["k"]) == (phase, k):
            rows[r["trial"], r["engine"]].append(r)
    if not rows or len(rows)!=15 or any(len(v)!=8 for v in rows.values()):
        return
    scale = upper(max(r["done_s"] for group in rows.values() for r in group))
    markup, alt = [], []

    def txt(x,y,msg,size=14,weight=475,color=INK,align="start"):
        markup.append(f'<text x="{x}" y="{y}" font-weight="{weight}" font-size="{size}" '
                      f'fill="{color}" text-anchor="{align}">{escape(str(msg))}</text>')

    def line(x1,y1,x2,y2,col=RULE,width=1):
        markup.append(f'<path d="M{x1:.2f},{y1:.2f} L{x2:.2f},{y2:.2f}" stroke="{col}" stroke-width="{width}"/>')

    def circle(x,y):
        markup.append(f'<circle cx="{x:.2f}" cy="{y}" r="3.4" fill="#ffffff" stroke="#132c40" stroke-width="1.7"/>')

    def bar(x,y,length,color):
        line(x,y,x+length,y,color,4.8)

    shared = phase == "shared"
    title = "When each reader gets a reply" if shared else "Different documents, different wait times"
    txt(24,38,title,26,710)
    note = ("Eight readers per set · same 512K document, independent endings" if shared
            else "Eight readers per set · eight cold 64K prompts, no cache hits")
    txt(24,66,note+" · all panels share a time scale",16,485,MUTED)
    bar(25,94,38,"#b3c3cf")
    txt(73,99,"Waiting for first event")
    bar(273,94,38,COLORS["exact"])
    txt(321,99,"First event to finish")
    circle(525,94)
    txt(538,99,"Start of visible answer, when present")
    txt(1142,99,"All times in seconds",14,520,MUTED,"end")
    for j, engine in enumerate(ORDER):
        color = COLORS[engine]
        x0, width = 100+j*364, 310
        txt(x0,143,NAMES[engine],20,700,color)
        for t in (0,.25,.5,.75,1):
            txt(x0+t*width,169,f"{scale*t:g}",13,450,MUTED,"middle")
        for trial in range(5):
            y0=187+trial*175
            readers = sorted(rows[trial,engine], key=lambda r:r["index"])
            if j==0:
                txt(24,y0+6,f"Set {trial+1}",15,680)
            for t in (0,.25,.5,.75,1):
                line(x0+t*width,y0-5,x0+t*width,y0+119)
            for i,r in enumerate(readers):
                y = y0+i*16
                first, end = [x0+r[k]/scale*width for k in ("ttft_s","done_s")]
                txt(x0-9,y+4,str(r["index"]+1),11,480,MUTED,"end")
                bar(x0,y,first-x0,"#b3c3cf")
                bar(first,y,end-first,color)
                line(end,y-3.5,end,y+3.5,color,1.6)
                if r["body_s"] is not None:
                    circle(x0+r["body_s"]/scale*width,y)
            count = sum(r["body_s"] is not None for r in readers)
            done = max(r["done_s"] for r in readers)
            caption = f"{count}/8 with answer text    ·    last reader {done:.2f} s"
            txt(x0,y0+143,caption,14,580,MUTED)
            alt.append(f"Set {trial+1}, {NAMES[engine]}, {caption}.")
            if trial < 4:
                line(x0,y0+157,x0+width,y0+157)
    extra = ("The one-output registration is excluded." if shared else
             "An early reader can finish before others get a first event.")
    txt(24,1064,"Rows follow question order. "+extra+" Fixed generation stops at 256 IDs.",14,475,MUTED)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1170" height="1090" viewBox="0 0 1170 1090" role="img" aria-labelledby="t d">',
           f'<title id="t">{title}. Five sets of eight simultaneous {k}K questions</title>',
           '<desc id="d">'+escape(" ".join(alt))+'</desc>',
           '<rect width="1170" height="1090" rx="14" fill="#f7f9fc"/>',
           '<g font-family="Helvetica Neue, Helvetica, Arial, sans-serif">',*markup,'</g></svg>']
    path.write_text("\n".join(svg)+"\n",encoding="utf-8")
