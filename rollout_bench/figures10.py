"""Two deterministic SVGs from sealed individual-level history replay tables."""
from __future__ import annotations
import csv
from html import escape
from statistics import median
from .lock10 import OUT, read, require, publish

F = OUT/"factor"
NAVY, BLUE, LIGHT = "#132c44", "#215d9c", "#d6e0e7"
TEAL, RUST, MUTED, BG = "#00796b", "#bd492d", "#4b6475", "#f3f7f8"
W = 1220
CMD = "python -B -m rollout_bench.reproduce10 --full"


def table(folder,name):
    with (folder/name).open(encoding="utf8",newline="") as fp:
        return list(csv.DictReader(fp))


class Plot:
    def __init__(self,h,title,desc):
        self.h=h
        self.parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" '
                    f'viewBox="0 0 {W} {h}" role="img" aria-labelledby="title desc">',
                    f'<title id="title">{title}</title><desc id="desc">{desc}</desc>',
                    '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC","PingFang SC",sans-serif;'
                    'font-variant-numeric:tabular-nums}.n{font-family:Consolas,monospace}</style>']
        self.box(0,0,W,h,"#fff")
        self.box(0,0,W,7,TEAL)
        self.t(44,47,"ROLLOUT BENCH     /     10       +       CPU REPLAY",16,TEAL,700,mono=True)
        self.t(44,98,title,34,NAVY,700)
        self.t(44,134,desc,18,MUTED)

    def t(self,x,y,s,size=17,color=NAVY,weight=400,anchor="start",mono=False):
        cls = ' class="n"' if mono else ""
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                          f'font-weight="{weight}" text-anchor="{anchor}"{cls}>{escape(str(s))}</text>')

    def box(self,x,y,w,h,fill,r=0):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" rx="{r}"/>')

    def line(self,x1,y1,x2,y2,c=LIGHT,width=1):
        self.parts.append(f'<path d="M {x1} {y1} L {x2} {y2}" stroke="{c}" stroke-width="{width}"/>')

    def dot(self,x,y,r,c):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')

    def end(self,source):
        self.line(44,self.h-75,W-44,self.h-75)
        self.t(44,self.h-47,source,15,MUTED,mono=True)
        self.t(44,self.h-21,CMD,15,MUTED,mono=True)
        return ("\n".join(self.parts+["</svg>"])+"\n").encode("utf8")


def savings():
    rows=[r for r in table(F,"shadow.csv") if r["section"]=="main"]
    require(len(rows)==16 and all(r["valid"]=="True" and (r["baseline"],r["variant"])==
            ("off","original") for r in rows),"main shadows")
    p=Plot(1056,"同样开启保护，轮换等待时更多收益被抵销",
           "固定第八轮已执行轨迹，只替换空闲块回收顺序。每行对应一次启动的一个来源窗，单位为历史词元。")
    p.t(1176,47,"01    /    02",16,MUTED,700,"end",True)
    p.box(44,155,1132,53,BG,8)
    for x,c,s in ((65,TEAL,"净省 G−C"),(243,RUST,"转移 C")):
        p.box(x,174,32,15,c,3)
        p.t(x+42,188,s,17,NAVY,600)
    p.t(410,188,"条长为总节省 G，橙段是其他身份多补的部分。最差列取单条回访的最大增量。",17)
    for x,s in ((46,"来源 / 等待"),(248,"启动"),(790,"总节省"),(907,"转移"),(1025,"净省"),(1160,"最差")):
        p.t(x,243,s,17,MUTED,600,"start" if x==46 else "end")
    for n in range(0,601,200):
        p.t(288+n*.665,243,n,15,MUTED,400,"middle",True)
    groups=[("affinity","fixed"),("affinity","rotating"),("hard","fixed"),("hard","rotating")]
    for j,(src,cond) in enumerate(groups):
        records=sorted([r for r in rows if r["source"]==src and r["condition"]==cond],
                       key=lambda r:int(r["repeat"]))
        require(len(records)==4, "startup pairing")
        y=259+j*161
        g,c=[sum(int(r[k]) for r in records) for k in ("G","C")]
        md=int(median(int(r["net"]) for r in records))
        if j%2:
            p.box(32,y,1156,161,"#f6f9fa",6)
        p.line(44,y,1176,y)
        p.t(46,y+39,("A" if src=="affinity" else "H")+"  /  "+("固定" if cond=="fixed" else "轮换"),20,NAVY,700)
        p.t(46,y+79,"抵销 "+format(c/g,".1%"),17,RUST,600)
        p.t(46,y+112,f"净省中位 {md}",16,MUTED)
        for n in range(0,601,200):
            x=288+n*.665
            p.line(x,y+6,x,y+154)
        for k,r in enumerate(records):
            a,b,net,worst=[int(r[t]) for t in ("G","C","net","worst")]
            require(a-b==net and 0<=net<=a<=600, "stack domain")
            center=y+24+38*k
            p.t(248,center+6,r["repeat"],18,MUTED,400,"end",True)
            p.box(288,center-8,net*.665,16,TEAL)
            p.box(288+net*.665,center-8,b*.665,16,RUST)
            for x,n,color in ((790,a,NAVY),(907,b,RUST),(1025,net,TEAL),(1160,worst,NAVY)):
                p.t(x,center+6,n,20,color,700 if x==1025 else 400,"end",True)
    p.line(44,903,1176,903)
    p.t(44,932,"A 源自 Affinity 关闭保护的实测窗，H 源自 hard 开启原保护的实测窗。各自仅有另一侧是影子。",17,NAVY,600)
    p.t(44,960,"抵销比例按同来源、同等待条件的 ΣC / ΣG 计算。组间共享启动，不能按 16 次独立实验解释。",16,MUTED)
    return p.end("R8  dev-00..03   /   R10  factor/shadow.csv   +   factor/by_identity.csv")


def pos(at):
    return str(at[0])+" / "+str(at[1])


def timeline():
    t=read(F/"timeline.json")
    require(t["observed"]==t["baseline"]=="original" and t["variant"]=="stable" and
            (t["before"],t["after"],t["G"],t["C"],t["worst"])==(1408,1408,208,208,112),"tie")
    p=Plot(1020,"整窗都补算 1,408 个词元，六条回访的代价变了",
           "813-fixed3-hard     原保护为历史实测，稳定分区为同轨迹影子。时间按相对步 / 步内位置标注，事件间距不按比例。")
    p.t(1176,47,"02    /    02",16,MUTED,700,"end",True)
    p.box(44,160,1132,115,NAVY,10)
    v=t["first_victims"]
    seq=[(68,"首次队列分叉",t["first_queue"]["at"]),(342,"首次牺牲集合不同",v["at"]),
         (650,"首个可追溯覆盖",t["first_linked_take"]),(940,"首次命中改变",t["first_effect"])]
    for j,(x,label,a) in enumerate(seq):
        p.t(x,194,label,17,"#c2d7e2",600)
        p.t(x,239,pos(a),28,"#ffffff",700,mono=True)
        if j<3:
            p.t(x+211,234,"→",24,"#74d8c7")
    slot=lambda side:".".join(map(str,v[side+"_only"][0][:2]))
    p.t(46,310,f'最早被换走的版本分别是原保护的 {slot("baseline")} 和稳定分区的 {slot("variant")}。下图追踪另外两个有后效的共同版本。',17,MUTED)
    people={i["identity"]:i for i in t["identities"]}
    for j,who in enumerate(("g0001-s001","g0003-s001")):
        r=people[who]
        ver=r["version"]
        require(r["strict"] and r["common"] and not r["missing_copies"] and r["continuous"],"strict")
        good=r["saved"]>0
        color=TEAL if good else RUST
        side="原保护" if good else "稳定分区"
        other="稳定分区" if good else "原保护"
        y=335+j*210
        p.box(44,y,1132,188,"#edf7f4" if good else "#fdf2ec",10)
        p.t(68,y+37,who,22,NAVY,700,mono=True)
        p.t(1149,y+38,("少补 " if good else "多补 ")+str(abs(r["saved"]))+" 个词元",23,color,700,"end")
        p.line(80,y+76,1130,y+76,"#b5cbc9" if good else "#e3c3b8",2)
        for x,a,title,s in (
          (80,ver["full"],"完整发布",f'槽 {ver["slot"]}  ·  代次 {ver["generation"]}  ·  深度 {r["gap_depth"]}'),
          (423,r["overwritten_at"],"覆盖",side+"取走，"+other+"保留"),
          (818,r["lookup"],"回访",f'连续命中 {r["before_hits"]} → {r["after_hits"]} 块')):
            p.dot(x,y+76,7,color)
            p.t(x-8,y+113,pos(a)+"   "+title,19,NAVY,700)
            p.t(x-8,y+151,s,17,MUTED)
    p.t(46,791,"全部八条回访",18,NAVY,700)
    p.t(1148,791,"正数为少补，负数为多补",16,MUTED,400,"end")
    for j,(name,r) in enumerate(sorted(people.items())):
        x=46+j*143
        c=TEAL if r["saved"]>0 else RUST if r["saved"]<0 else MUTED
        p.box(x,808,127,66,BG,5)
        p.t(x+63,832,name,15,MUTED,400,"middle",True)
        p.t(x+63,861,format(r["saved"],"+d") if r["saved"] else "0",21,c,700,"middle",True)
    p.t(46,907,"总节省 208，转移 208，净省 0。逐人最大增量 112。共同代次严格证据覆盖少补 96 和多补 208。",17,NAVY,600)
    p.t(46,933,"g0002-s000 少补的 112 涉及分叉后形成的版本，不能计入严格证据。图中两条的缺口在回访时都无替代副本。",16,MUTED)
    return p.end(t["source_path"]+"   /   R10  factor/timeline.json")


def run(write=False):
    for name,data in (("balance.svg",savings()),("versions.svg",timeline())):
        path=OUT/"figures"/name
        if write:
            publish(path,data)
        require(path.read_bytes()==data,"figure "+name)
    print("2 SVGs verified")


if __name__=="__main__":
    import sys
    run(sys.argv[1:]==["--write"])
