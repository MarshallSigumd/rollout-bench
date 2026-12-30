"""Build a self-contained comparison reader and link the two offline vector plates."""
from collections import defaultdict
import json
from .figures10 import F, table
from .lock10 import OUT, publish, require

TEMPLATE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>空闲块回收与补算转移 · 第十轮</title>
<style>
:root{--ink:#132c44;--muted:#526b7c;--accent:#007366;--cost:#ac4022;--line:#d9e3e7;--paper:#f2f6f7}*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.65 'Microsoft YaHei','PingFang SC',sans-serif;font-variant-numeric:tabular-nums}
main,header>div{width:min(1156px,94%);margin:auto}header{background:#122c42;color:white;border-top:6px solid #18ae99;padding:30px 0 32px}
nav,.flex,.choices{display:flex;align-items:center;gap:14px;flex-wrap:wrap}nav{justify-content:space-between}nav b,.eyebrow{letter-spacing:.12em;font:bold 14px Consolas,monospace;color:#81e4cc}
nav a{color:#fff}a{color:#096f65;text-underline-offset:4px}h1{font-size:clamp(26px,3.1vw,39px);margin:22px 0 7px;line-height:1.3}
header p{max-width:850px;color:#dde8ef;margin:0}h2{font-size:23px;margin:0 0 14px}section{margin:22px 0;padding:24px 30px;border-radius:12px;background:white;border:1px solid var(--line)}
label{display:flex;flex-direction:column;color:var(--muted);font-size:14px;gap:6px;flex:1;min-width:245px}
select,button{font:inherit;color:var(--ink);background:#fff;border:1px solid #b3c8d2;border-radius:7px;padding:9px 11px;cursor:pointer}
select{width:100%;font-size:16px}button{font-size:14px;padding:6px 12px}button:hover,button:focus{background:#ddf1ec;border-color:#11887c}
button:focus-visible,select:focus-visible{outline:3px solid #18ae99}small,.note,footer{font-size:14px;color:var(--muted)}
.note{margin:12px 0}.choices{margin-bottom:18px;gap:9px}.stat{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:18px 0}
.stat div{background:var(--paper);padding:11px 15px;border-radius:7px}.stat strong{font-size:28px;display:block}.win{color:var(--accent)}.loss{color:var(--cost)}
#result{font-weight:600}#ref{font:15px/1.65 Consolas,monospace}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:15px}
th{background:#f6f8f9;color:var(--muted);font-size:14px}td,th{text-align:right;padding:9px 12px;border-bottom:1px solid var(--line)}
td:first-child,th:first-child,td:last-child,th:last-child{text-align:left}td:first-child{font:15px Consolas,monospace}
td:nth-child(4){font-weight:700}strong,th{font-weight:600}.meter{display:grid;grid-template-columns:1fr 1fr;align-items:center;width:130px;margin:0 auto}
.meter i{height:9px;background:var(--accent);border-radius:0 6px 6px 0}.meter>i:first-child{justify-self:end;background:var(--cost);border-radius:6px 0 0 6px}
.meter span{border-left:1px solid #808e99;height:16px;display:flex;align-items:center}.evidence{border-left:3px solid var(--accent);padding:1px 14px;background:#f1f9f7;margin-top:17px}
details summary{cursor:pointer;font-weight:600}details{margin:13px 0}figure{margin:22px 0;background:#fff}img{display:block;width:100%;height:auto}footer{padding:12px 0 35px}
@media(max-width:760px){section{padding:16px 14px}.stat{grid-template-columns:repeat(2,1fr)}.stat div:last-child{grid-column:span 2}.stat strong{font-size:23px}main,header>div{width:94%}.flex{gap:10px}nav a{font-size:14px}h2{font-size:20px}}
@media print{body,header{background:#fff;color:var(--ink)}nav,.choices,header p{display:none}figure{break-before:page}}
</style></head><body><header><div><nav><b>ROLLOUT BENCH &nbsp; / &nbsp; R10</b>
<div class="flex"><a href="#split">逐窗复核</a><a href="#gross">收益与转移</a><a href="#chain">版本轨迹</a><a href="../../docs/round10.md">研究报告</a></div></nav>
<h1>谁少算了，谁又多算了？</h1>
<p>把第八轮同一批请求的推进顺序和终点固定，只改变零引用 KV 块的回收顺序。72 个部分共享窗各核 14 组比较。另有 8 个多副本窗单独核验。本轮没有新增模型实测。</p>
</div></header><main>
<section id="split"><h2>从整批补算看到每条回访</h2><div class="choices">
<button data-case="813-fixed3-hard|original|stable">总量打平，六人改变</button>
<button data-case="810-fixed0-V|depth|coverage">覆盖两人，只省一份</button>
<button data-case="810-rotate0-affinity|original|depth">改选后命中不变</button>
<button data-case="810-fixed0-affinity|off|original">开启保护的代价</button></div>
<div class="flex"><label>来源窗 · 按旧归档顺序<select id="win"></select></label><label>基准 → 候选 · 同轨迹回放<select id="pair"></select></label></div>
<p id="meta" class="note"></p><div aria-live="polite"><div id="result"></div><div class="stat" id="stat"></div></div>
<div class="scroll"><table><thead><tr><th>回访身份</th><th>基准补算</th><th>候选补算</th><th>净省</th><th>← 多补　少补 →</th><th>命中块数</th><th>归因证据</th></tr></thead><tbody id="people"></tbody></table></div>
<p class="note">单位为词元。每格横条按本窗最大绝对变化缩放。共同版本须在分叉前已形成，丢失侧首个缺口无替代副本，保留侧按原代次连续命中。</p>
<div class="evidence"><p id="pivots"></p><p id="foot"></p></div>
<details><summary>核对来源、时间与工作量</summary><p id="source"></p><a id="ref">归档</a>
<p class="note">步骤按首个调度步为 0，斜线后是步内位置。原始时钟只属于历史实测侧，影子不产生新的吞吐或延迟。两条影子也可互比。</p></details>
<div class="flex"><a href="factor/shadow.csv">开关表</a><a href="factor/substitutions.csv">替换表</a><a href="factor/factorial.csv">四格消融</a><a href="factor/witnesses.csv">版本明细</a><a href="factor/copies.csv">多副本</a><a href="actual/windows.csv">实际成本</a></div>
</section>
<figure id="gross"><a href="figures/balance.svg"><img width="1220" height="1056" src="figures/balance.svg" alt="按服务和等待条件比较总节省、转移、净省和最差损失"></a></figure>
<figure id="chain"><a href="figures/versions.svg"><img width="1220" height="1020" src="figures/versions.svg" alt="两个回访者的共同版本、覆盖与后续命中"></a></figure>
<footer>所有比较来自同一批已知轨迹。时间与速度只在原实测日志中有定义。　<a href="status.md">阶段记录</a>　<a href="../../docs/round10-reproduction.md">复算方法</a></footer>
</main><script id="archive" type="application/json">ARCHIVE</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('archive').textContent);
const get=id=>document.getElementById(id),win=get('win'),pair=get('pair');
const names={off:'关闭保护',original:'原保护',stable:'稳定分区 AS',depth:'仅深度 AD',coverage:'覆盖＋深度',depth_time:'深度＋时间',time:'旧 time',early:'较早完成先出',late:'较晚完成先出'};
const show=n=>n>0?'+'+n:String(n), point=a=>a?a.join(' / '):'未出现';
for(const w of Object.keys(data)){win.add(new Option(w,w))}
for(const k of Object.keys(data[win.value].pairs)){pair.add(new Option(k.split('|').map(t=>names[t]).join(' → '),k))}
function draw(){
 const w=data[win.value], p=w.pairs[pair.value], [a,b]=pair.value.split('|'), m=Math.max(1,...p.people.map(x=>Math.abs(x[3])));
 get('meta').textContent='历史实测采用'+names[w.mode]+'。'+(w.mode===a?'候选为影子。':w.mode===b?'基准为影子。':'两侧均为影子。')+' 当前窗口属于'+(w.section==='main'?' 16 个主来源。':'其他 56 个部分共享来源。');
 get('result').textContent='整窗补算从 '+p.before+' 变为 '+p.after+'，'+p.changed+' 条回访发生变化，其中 '+p.harmed+' 条多补。';
 get('stat').replaceChildren();
 for(const [label,v,cls] of [['总节省 G',p.G,'win'],['转移 C',p.C,'loss'],['净省 G−C',show(p.net),p.net>=0?'win':'loss'],['单人最多增加',p.worst,'loss'],['转移 / 节省',p.G?(p.C/p.G*100).toFixed(1)+'%':'无定义','']]){
  const d=document.createElement('div'),t=document.createElement('small'),vnode=document.createElement('strong');
  t.textContent=label;vnode.className=cls;vnode.textContent=v;d.append(t,vnode);get('stat').append(d);
 }
 get('people').replaceChildren();
 for(const [who,old,now,delta,h1,h2,reason] of p.people){
  const row=get('people').insertRow();
  for(const x of [who,old,now,show(delta)])row.insertCell().textContent=x;
  row.cells[3].className=delta<0?'loss':delta>0?'win':'';
  const cell=row.insertCell(),bar=document.createElement('div'),left=document.createElement('i'),right=document.createElement('i'),z=document.createElement('span');
  bar.className='meter';left.style.width=Math.max(-delta/m*100,0)+'%';right.style.width=Math.max(delta/m*100,0)+'%';
  z.append(right);bar.append(left,z);cell.append(bar);row.insertCell().textContent=h1+' → '+h2;
  row.insertCell().textContent=reason==='direct'?'共同版本':reason==='unchanged'?'未变':'分叉后或重写';
 }
 get('pivots').textContent='队列分叉 '+point(p.first_queue)+'　 · 　牺牲集合变化 '+point(p.first_victims)+'　 · 　首次可追后效 '+point(p.first_effect);
 get('foot').textContent='共同版本证据覆盖少补 '+p.linked_G+' 与多补 '+p.linked_C+' 个词元。';
 get('source').textContent='实测整窗 '+w.steps+' 步，'+w.calls+' 次调用，输出 '+w.output+' 个词元，用时 '+w.duration.toFixed(3)+' 秒。最晚起步的回访在第 '+w.last+' 步。';
 get('ref').textContent=win.value+'.json.gz';get('ref').href='../../'+w.path;
}
function choose(code){const [w,a,b]=code.split('|');win.value=w;pair.value=a+'|'+b;draw()}
win.onchange=pair.onchange=draw;
for(const btn of document.querySelectorAll('[data-case]'))btn.onclick=()=>choose(btn.dataset.case);
choose(document.querySelector('[data-case]').dataset.case);
</script></body></html>'''


def archive():
    data = {}
    people = defaultdict(list)
    for r in table(F,"by_identity.csv"):
        key = r["window"],r["baseline"],r["variant"]
        people[key].append([r["identity"],*[int(r[k]) for k in
            ("before","after","saved","before_hits","after_hits")],r["reason"]])
    for w in table(F,"measured.csv"):
        if w["section"]=="copies":
            continue
        data[w["window"]] = dict(pairs={},mode=w["observed"],section=w["section"],
             calls=int(w["calls"]),output=int(w["output"]),path=w["source_path"],steps=int(w["steps"]),
             duration=float(w["duration_s"]),last=int(w["last_start"]))
    for r in table(F,"shadow.csv")+table(F,"substitutions.csv"):
        key = r["window"],r["baseline"],r["variant"]
        p = dict(people=sorted(people.pop(key)),**{k:int(r[k]) for k in
            "before after G C net changed harmed worst linked_G linked_C".split()})
        for k in ("first_queue","first_victims","first_effect"):
            p[k]=json.loads(r[k]) if r[k] else None
        require(len(p["people"])==8 and r["valid"]=="True","reader expects valid observations")
        data[key[0]]["pairs"]["|".join(key[1:])]=p
    require(not people and len(data)==72 and all(len(w["pairs"])==14 for w in data.values()),"page count")
    return data


def run(write=False):
    raw = json.dumps(archive(),ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    doc = TEMPLATE.replace("ARCHIVE",raw).encode()
    target=OUT/"index.html"
    if write:
        publish(target,doc)
    require(target.read_bytes()==doc,"page differs")
    print("72 windows, 1008 contrasts, 8064 identity deltas")


if __name__ == "__main__":
    import sys
    run(sys.argv[1:]==["--write"])
