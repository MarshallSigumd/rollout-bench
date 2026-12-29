"""Local read-only progress display. It never starts, resets or stops an experiment."""
from __future__ import annotations

import argparse
from datetime import datetime
from html import escape
import json
import os
from pathlib import Path
from statistics import median
import time

from .study3 import load
from .runner import percentile

WATCH={
    ("core","four"):"baseline",("core","grouped"):"cohort",("core","mixed_c8"):"span",
    ("core","tool_wait"):"affinity",("core","long_tool"):"affinity",("core","multi_eos"):"affinity",
    ("large-shared","shared_c32"):"cohort",("large-mixed","mixed_c32"):"adaptive",
    ("large-long","long_c32"):"baseline",("large-tool","tool_c32"):"cohort",
    ("large-extra","independent_c32"):"baseline",("transfer","unseen6"):"affinity",
    ("arrival","stream_front"):"span",("arrival","stream_tail"):"span"}


def read(path):
    return json.loads(path.read_bytes())


def values(raw):
    calls=raw["requests"]
    hist=sum(r["history_tokens"] for r in calls)
    return dict(tps=sum(r["output_tokens"] for r in calls)/raw["duration"],
                miss=sum(r["history_refill_tokens"] for r in calls)/hist if hist else None,
                first=percentile([r["ready_latency_ms"] for r in calls if r["turn"]==1],.95),
                second=percentile([r["ready_latency_ms"] for r in calls if r["turn"]==2],.95),
                pre=int(raw["server"]["preemptions"]),
                replay=sum(json.loads(r)["replayed"] for r in raw["scheduler"].splitlines()))


def display(value):
    return "—" if value is None else f"{value:.2%}"


class Status:
    def __init__(self,root):
        self.root=root
        self.plan=read(root/"frozen/protocol.json")
        self.jobs=self.plan["jobs"]
        self.order=self.plan["design"].get("sequence",list(self.jobs))
        self.complete={}
        self.metrics={}
        self.total=sum(len(group) for job in self.jobs.values() for group in job["groups"])

    def scan(self,key):
        job=self.jobs[key]
        attempts=sorted((self.root/key).glob("attempt-*"))
        paths={}
        flags=[]
        retained=False
        for i,folder in enumerate(attempts):
            if i and (folder/"manifest.json").exists():
                for rep,case,arm,label,_ in read(folder/"manifest.json")["order"]:
                    paths.pop(label,None)
                    self.metrics.pop((job["series"],case,rep,arm),None)
                retained=any(label[0].isdigit() for label in paths)
            paths.update({p.name[:-8]:p for p in (folder/"raw").glob("*.json.gz")})
            if (folder/"finished.json").is_file():
                receipt=read(folder/"finished.json")
                flags.append(abs(receipt["drift"])>.10 or any(r["stall"]>.01 for r in receipt["rows"]))
        done=bool(attempts and (attempts[-1]/"finished.json").is_file())
        n=0
        last=""
        for group in job["groups"]:
            for rep,case,arm,label,_ in group:
                path=paths.get(label)
                if path is None or not path.stat().st_size:
                    continue
                n+=1
                last=label
                ref=WATCH.get((job["series"],case))
                if ref and arm in ("tide",ref):
                    k=(job["series"],case,rep,arm)
                    if k not in self.metrics or self.metrics[k][0]!=path:
                        self.metrics[k]=(path,values(load(path)))
        row=(n,done,any(flags) or retained,last)
        if done:
            self.complete[key]=row
        return row

    def snapshot(self):
        results={}
        current="全部已闭合"
        for key in self.order:
            results[key]=self.complete.get(key) or self.scan(key)
            if not results[key][1]:
                current=key
                break
        n=sum(r[0] for r in results.values())
        last=next((r[3] for r in reversed(list(results.values())) if r[3]),"等待首个窗口")
        return n,len(self.complete),sum(r[2] for r in self.complete.values()),current,last

    def pairs(self):
        for (job,case),ref in WATCH.items():
            pairs=[]
            for key,(_,r) in sorted(self.metrics.items()):
                if key[:2]!=(job,case) or key[3]!="tide":
                    continue
                other=self.metrics.get((*key[:3],ref))
                if other:
                    pairs.append((r,other[1]))
            if not pairs:
                continue
            def ratio(k):
                if not all(b[k] for a,b in pairs):
                    return "—"
                return display(median(a[k]/b[k] for a,b in pairs))
            def counts(k):
                return f"{sum(a[k] for a,b in pairs):,} / {sum(b[k] for a,b in pairs):,}"
            speed=ratio("tps") if self.plan["cases"][case]["fixed"] else "—"
            yield [case,ref,len(pairs),speed,ratio("first"),ratio("second"),
                   ratio("miss"),counts("pre"),counts("replay")]


def write(path,html):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(html,encoding="utf-8")
    os.replace(tmp,path)


def render(status,snap,extra,watch):
    n,closed,flag,current,last=snap
    pct=100*n/status.total
    refresh='<meta http-equiv="refresh" content="20">' if watch else ""
    rows="".join("<tr>"+"".join("<td>"+escape(str(v))+"</td>" for v in row)+"</tr>"
                 for row in status.pairs())
    dt=datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>第六轮实验进度 · RolloutBench</title>
<style>body{{margin:0;background:#f2f6f6;color:#163644;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}}
main{{max-width:1170px;margin:4vh auto;padding:0 18px}}header,article{{border-radius:14px;background:white;padding:22px;margin-bottom:18px}}
header{{background:#123644;color:white}}h1,h2,p{{margin:5px 0 12px}}h1{{font-size:32px}}h2{{font-size:20px}}small{{color:#a8e4d6;font-size:14px}}
section{{height:12px;background:#38606a;margin:14px 0 18px;border-radius:9px}}section div{{height:100%;background:#75ddc7;border-radius:9px}}
table{{border-collapse:collapse;width:100%;white-space:nowrap}}td,th{{padding:8px;text-align:right;border-bottom:1px solid #e1e9eb}}th:first-child,td:first-child{{text-align:left}}
th{{background:#e6f1ef}}aside{{overflow-x:auto}}p{{line-height:1.7}}article p{{color:#49626e}}tr:hover{{background:#f2f7f6}}</style>
<main><header><small>ROLLOUTBENCH　/　06　·　进度快照　{dt}</small>
<h1>正式窗口　{n:,} / {status.total:,}　·　{pct:.1f}%</h1>
<section><div style="width:{pct:.3f}%"></div></section>
<p>已收齐首尾参照　{closed} / {len(status.order)} 次启动　　其中 {flag} 次有波动标记</p>
当前批次　{escape(current)}　　最近落盘　{escape(last)}<br>{escape(extra)}</header>
<article><h2>已配对的阶段数据</h2>
<p>仅列已落盘的同批 Tide 和对照。比值按配对批次取中位数，100% 为持平。吞吐比越高越好，延迟比与历史未命中比越低越好。自然结束不比较吞吐。抢占和重调位置显示双方合计，Tide 在前。</p>
<aside><table><thead><tr><th>负载</th><th>对照</th><th>配对</th><th>吞吐比</th><th>首轮 P95 比</th><th>二轮 P95 比</th><th>未命中比</th><th>抢占</th><th>重调位置</th></tr></thead><tbody>{rows}</tbody></table></aside>
<p>数据仅供查看进度，包含有波动标记的批次。当前行可能尚未完成整组校验，最终请以通过回放的归档为准。页面时间为最近一次进度变化，不代表设备最后响应时间。</p></article></main></html>"""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal",type=Path)
    parser.add_argument("--protection",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--watch",action="store_true")
    a=parser.parse_args()
    a.output.parent.mkdir(exist_ok=True,parents=True)
    status=Status(a.formal)
    extra=None
    previous=None
    while True:
        try:
            snap=status.snapshot()
            done=snap[1]==len(status.order)
            info=""
            if a.protection:
                if not extra and (a.protection/"frozen/protocol.json").exists():
                    extra=Status(a.protection)
                if extra:
                    part=extra.snapshot()
                    info=f"独立缓存保护对照　{part[0]} / {extra.total}　　已闭合 {part[1]} 次启动"
                    done=done and part[1]==len(extra.order)
                else:
                    info="独立缓存保护对照等待主实验完成"
                    done=False
            if (snap,info)!=previous:
                write(a.output,render(status,snap,info,a.watch and not done))
                print(datetime.now().isoformat(timespec="seconds"),*snap,info,flush=True)
                previous=snap,info
            if not a.watch or done:
                break
        except (OSError,EOFError,json.JSONDecodeError) as e:
            if not a.watch:
                raise
            print(type(e).__name__,flush=True)
        time.sleep(6)


if __name__=="__main__":
    main()
