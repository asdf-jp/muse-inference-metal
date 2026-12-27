"""Generate the rc6 one-flag control figure from the released comparison rows."""
import argparse
from html import escape
from pathlib import Path
from .charts import INK, MUTED, RULE
from verify_compatibility import DATA, mismatch_ranges, read, require, unique


def figure():
    records=read(DATA/"compatibility"/"fixed.csv")
    controls=[r for r in records if r["suite"]=="boundary-8"]
    by=unique(controls,"run","seed")
    sample=sorted([r for r in controls if r["run"]=="rc8-d8-trace"],key=lambda r:int(r["prompt"]))
    require(len(sample)==10, "Expected the ten storage-free controls")
    w,h=1080,630
    change="#a43e16"
    ok="#006548"
    title="When does a different prompt split change the answer?"
    desc=[]
    objects=[]
    def box(x,y,width,height,color):
        objects.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}"/>')
    def text(x,y,s,size=15,bold=False,color=INK,align="start"):
        weight=650 if bold else 400
        objects.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                       f'fill="{color}" text-anchor="{align}">{escape(str(s))}</text>')
    box(0,0,w,h,"#ffffff")
    text(26,39,title,26,True)
    text(26,68,"Meta rc6   /   8 slots   /   1 request at a time   /   no prefix storage   /   128 generated IDs",16,False,MUTED)
    text(26,96,"Only max_decode_sequences changes. Both launches use the same seed and prompt within a row.",15)
    box(22,116,w-44,37,"#ecf1f7")
    for x,label in ((34,"Input"),(123,"Blocks at 1"),(290,"Blocks at 8"),(455,"Equal rows"),(570,"Equal draws"),(674,"Mismatching draws"),(959,"First ID Δ")):
        text(x,140,label,14,True)
    for i,r in enumerate(sample):
        a=by["rc8-d1-trace",r["seed"]]
        require(a["score_equal"]==a["draw_equal"]==a["positions"]==r["positions"]=="128"
                and a["fp32_sha"]==r["fp32_ref_sha"] and a["same_chunks"]=="1"
                and a["first_free_diff"]=="" and r["same_divergence"]=="1","Broken control")
        errors=mismatch_ranges(r["draw_mismatch"],128)
        y=178+36*i
        color=change if errors else ok
        if errors:
            box(22,y-21,w-44,33,"#fff5ed")
        text(34,y,f'{int(r["prompt"]):,}',16,True)
        for x,s in ((123,a["chunks"]),(290,r["chunks"])):
            text(x,y," + ".join(s.replace("x","×").split()),15)
        text(455,y,r["score_equal"]+"/128",15,True,color)
        text(573,y,r["draw_equal"]+"/128",15,True,color)
        box(674,y-11,256,10,"#e0e9ee")
        for j in errors:
            box(674+2*j,y-14,2,16,change)
        first=r["first_free_diff"] or "—"
        text(990,y,first,16,True,color,"middle")
        desc.append(f'{r["prompt"]} input positions, {r["score_equal"]} identical score rows, '
                    f'{r["draw_equal"]} equal draws, first ID difference {first}.')
        box(22,y+12,w-44,1,RULE)
    for x,s in ((674,"0"),(802,"64"),(929,"127")):
        text(x,536,s,12,False,MUTED,"middle")
    text(26,563,"FP32 and draw counts use the same forced history. Bars mark unequal draws before forcing, by output offset.",15)
    text(26,587,"First ID Δ is the first different ID in ordinary free generation, starting at zero. A dash means all 128 match.",15)
    text(26,611,"One prompt and seed per input size. The table does not establish a universal length threshold.",14,False,MUTED)
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
                     'role="img" aria-labelledby="title desc">',
                     '<title id="title">'+escape(title)+'</title>',
                     '<desc id="desc">'+escape(" ".join(desc))+'</desc>',
                     '<g font-family="Helvetica Neue, Arial, sans-serif">',*objects,'</g></svg>',''])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    body=figure()
    if args.out:
        with args.out.open("x",encoding="utf-8") as f:
            f.write(body)
    else:
        require(body==(DATA/"compatibility"/"blocks.svg").read_text(encoding="utf-8"),"Figure changed")
    print("Checked the ten scheduler controls")


if __name__=="__main__":
    main()
