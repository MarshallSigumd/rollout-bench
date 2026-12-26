"""Reproducible vector charts for Markdown. No browser, model or plotting packages."""
from __future__ import annotations

import argparse
import csv
from html import escape
from statistics import median

from .round3_audit import require
from .study3 import ROOT


def table(folder, name):
    with (ROOT/"experiments"/folder/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


ink, muted, green, red, blue = "#11323b", "#506571", "#027467", "#ae431d", "#365eb0"


class Plot:
    def __init__(self, title, subtitle, height):
        self.items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}" '
                      f'viewBox="0 0 1100 {height}" role="img" aria-labelledby="caption">',
                      f'<title id="caption">{escape(title)}</title>',
                      '<style>text{font-family:"Segoe UI","Microsoft YaHei","Noto Sans CJK SC",'
                      'sans-serif;font-variant-numeric:tabular-nums}</style>',
                      '<rect width="100%" height="100%" rx="14" fill="#f7fafb"/>']
        self.text(36,48,title,26,bold=True)
        self.text(36,81,subtitle,16,muted)

    def text(self,x,y,text,size=16,color=ink,anchor="start",bold=False):
        self.items.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                          f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">'
                          f'{escape(str(text))}</text>')

    def line(self,x,y,u,v,color="#dbe6eb",width=1):
        self.items.append(f'<line x1="{x:.2f}" y1="{y}" x2="{u:.2f}" y2="{v}" '
                          f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')

    def dot(self,x,y,color):
        self.items.append(f'<circle cx="{x:.2f}" cy="{y}" r="6" fill="{color}" '
                          'stroke="#fff" stroke-width="1.5"/>')

    def svg(self):
        return "\n".join(self.items+["</svg>",""]).encode("utf-8")


def effects():
    rows = {(r["scenario"],r["control"]):r for r in table("round4","aggregate.csv")
            if r["job"]=="main-qwen" and r["strategy"]=="adaptive"}
    cases = [("four","四题交错"),("fanout","两题八采样"),("random","随机打散"),
             ("grouped","按题排列"),("compact","短前缀"),("independent","无同题"),
             ("mixed_c8","长短混排"),("tool_wait","固定两轮工具")]
    g=Plot("同一个 Adaptive，换一个对照，收益有多大？",
           "Qwen  ·  148 块  ·  每个条件 10 组等量配对  ·  点为吞吐变化中位数，线为按批次重采样的 95% 区间",600)
    for i,(_,label) in enumerate(cases):
        y=188+46*i
        g.text(36,y+6,label,17,bold=True)
        g.line(34,y+23,1066,y+23)
    for control, title, x0, ticks in [
        ("baseline","相对 Baseline",210,[-25,0,25,50,75,100]),
        ("affinity","相对 Affinity",672,[-25,-15,-5,0,10,20])]:
        g.text(x0,122,title,18,ink,bold=True)
        x=lambda v:x0+(v-ticks[0])*296/(ticks[-1]+5-ticks[0])
        for tick in ticks:
            g.text(x(tick),153,str(tick)+"%",13,muted,"middle")
            g.line(x(tick),165,x(tick),532,muted if tick==0 else "#dee7eb",1.6 if tick==0 else 1)
        for i,(case,_) in enumerate(cases):
            r=rows[case,control]
            mid,lo,hi=(float(r["output_tokens_s_pct_"+k]) for k in ("median","p025","p975"))
            require(r["groups"]=="10" and x0<=x(lo)<=x(mid)<=x(hi)<=x0+296, "plot interval")
            color=green if mid>0 else red
            y=188+46*i
            g.line(x(lo),y,x(hi),y,color,3)
            g.dot(x(mid),y,color)
            g.text(x0+393,y+6,f"{mid:+.2f}%",17,color,"end",True)
    g.text(36,574,"两栏横轴尺度不同。零线右侧表示更快，左侧表示更慢。自然停止样本不参与这张图。",15,muted)
    return g.svg()


def waiting():
    rows=[r for r in table("round4-wave","latency.csv")
          if r["job"]=="wave-qwen" and r["scenario"]=="mixed_c8"]
    g=Plot("把中等预算请求重新放回第一批",
           "独立追加验证  ·  Qwen  ·  每个策略 6 个完整窗口  ·  分档就绪至完成 P95 的中位数，单位为秒",590)
    arms=[("span","Span",muted),("adaptive","Adaptive",blue),("wave","Wave",green)]
    for i,(_,label,color) in enumerate(arms):
        g.dot(45+167*i,117,color)
        g.text(60+167*i,123,label,16,color,bold=True)
    for sec in range(6):
        x=195+157*sec
        g.line(x,161,x,528)
        g.text(x,150,str(sec),14,muted,"middle")
    for j,bucket in enumerate(["64","128","192","256","all"]):
        y=175+75*j
        g.text(36,y+23,"全体" if bucket=="all" else bucket+" token",17,ink,bold=True)
        for i,(arm,_,color) in enumerate(arms):
            values=[float(r[f"ready_latency_ms_{bucket}_p95"])/1000 for r in rows if r["strategy"]==arm]
            require(len(values)==6,"missing latency")
            value=median(values)
            require(0<value<5.2,"latency scale")
            end=195+157*value
            g.line(195,y+19*i,end,y+19*i,color,8)
            g.text(round(end)+12,y+19*i+5,f"{value:.2f}",14,color,bold=True)
    g.text(36,566,"每窗共 8 条请求，四档分别为 4、1、2、1 条。128 和 256 档每窗仅有一条，读数为该条耗时。",15,muted)
    return g.svg()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    folder=ROOT/"docs"/"figures"
    for name,draw in (("effects",effects),("waiting",waiting)):
        path=folder/("round4-"+name+".svg")
        data=draw()
        if args.check:
            require(path.read_bytes()==data,"figure mismatch")
        else:
            folder.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
        print("Verified" if args.check else "Generated",path.name)


if __name__=="__main__":
    main()
