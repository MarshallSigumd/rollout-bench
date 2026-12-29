"""Portable dashboard, no CDN or web server."""
import csv
import gzip
import io
import json
from collections import defaultdict
from .archive5 import add
from .audit7 import OUT
from .comparisons7 import read_csv
from .study7 import DEST, read


def packed_windows(stage):
    folder = OUT/stage
    calls = defaultdict(list)
    data = defaultdict(list)
    starts = {}
    for c in read_csv(folder/"calls.csv"):
        calls[c["window"]].append([int(c["seed"]), c["trajectory"],int(c["turn"]),
                   int(c["first_step"]),int(c["release_step"]),round(float(c["issue_ms"])),
                   round(float(c["end_ms"])),int(c["replaced_miss"])])
    for path in sorted(folder.glob("*-steps.csv.gz")):
        with gzip.open(path,"rt",encoding="utf-8-sig",newline="") as f:
            for s in csv.DictReader(f):
                data[s["window"]].append([int(s["peak"]),int(s["return_output_width"]),
                    int(s["pure_return_width"]),round(float(s["adjacent_ms"] or 0),2),
                    int(s["client_return_inflight"])])
    for row in read_csv(folder/"interventions.csv"):
        starts.setdefault(row["window"],int(row["elapsed"]))
    out = []
    for w in read_csv(folder/"windows.csv"):
        if w["role"]!="test":
            continue
        k = w["window"]
        out.append(dict(key=k,job=w["job"],group=w["case"],arm=w["strategy"],
           speed=round(float(w["output_tokens_s"]),2),sec=round(float(w["makespan_s"]),3),
           queue=round(float(w["return_queue_p95"])),miss=round(100*float(w["history_miss"]),2),
           pure=int(w["four_decode_steps"]),wide=int(w["four_output_steps"]),
           loss=int(w["block_replaced_miss_tokens"]),out=int(w["output_tokens"]),flag=w["flags"],
           step=data[k],calls=calls[k],change=starts.get(k)))
    return out


HTML = r"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第七轮 · 回访时间线</title><style>
body{margin:0;background:#f2f5f6;color:#172c3f;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1200px;margin:auto;padding:32px 3%}h1,h2{line-height:1.25}h1{font-size:30px}
nav{display:flex;gap:14px;flex-wrap:wrap;position:sticky;top:0;background:#f2f5f6;z-index:2;padding:10px 0}
select{font:inherit;border:1px solid #a8bcc8;border-radius:6px;padding:6px;color:#172c3f;background:white}
article{background:white;border-radius:14px;margin:12px 0;padding:14px 22px;box-shadow:0 1px 4px #4561}
div.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap}
td,th{padding:7px 9px;border-bottom:1px solid #e1eaed;font-variant-numeric:tabular-nums}
td:first-child,th:first-child{text-align:left}tr.active{background:#e0f5f1}small{color:#436178}
svg{width:100%;display:block;min-width:720px}text{font:13px system-ui,"Microsoft YaHei",sans-serif;fill:#274152}
strong{color:#126863}input{width:100%;accent-color:#127c76}a{color:#126863}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:14px}#readout{font-variant-numeric:tabular-nums}
</style></head><body><main>
<small>ROLLOUTBENCH　/　07　/　0.5B · 148 个 KV 块</small>
<h1>四路回访恢复后，整批何时完成？</h1>
<p>选择同次启动中的两个策略，用相同横轴比较每题占用区间、真实活跃块与回访产出。选择自然结束时，各策略的输出工作量可能不同。</p>
<nav><label>启动 <select id="job"></select></label><label>负载 <select id="scenario"></select></label>
<label>策略一 <select id="one"></select></label><label>策略二 <select id="two"></select></label></nav>
<article><h2>整窗数据</h2><div class="scroll"><table><thead><tr><th>策略</th><th>输出</th><th>秒</th><th>token/s</th>
<th>步数</th><th>四路产出步</th><th>纯解码步 ≥4</th><th>回访排队 P95 · ms</th><th>历史未命中</th><th>覆盖补算</th></tr></thead>
<tbody id="rows"></tbody></table></div><p id="note"></p></article>
<article><h2>同一引擎步的实际执行</h2>
<div class="legend"><span style="color:#5985b2">■ 首轮</span><span style="color:#107963">■ 回访</span>
<span style="color:#a44a16">┆ 首次局部放宽</span><span>实线为物理峰值或含首 token 产出，浅线为客户端在途</span></div>
<div id="plots"></div><label>逐步检查 <input id="cursor" type="range" min="0" max="700" value="130"></label><div id="readout"></div>
<p><small>每题上下两条对应同题两个采样。色条从引擎首次调度到对应调用释放。步号从 0 起，竖线画在快照步之后。灰线表示 148 块与 4 条产出，末步缺少相邻打点。滑块对齐步号，未对齐墙钟时间。</small></p></article>
<article><h2>开发放行条件</h2><p id="choice"></p><div class="scroll"><table><thead><tr>
<th>指标</th><th>对照</th><th>估计</th><th>95% 区间</th><th>开发门槛</th><th>判定</th></tr></thead><tbody id="criteria"></tbody></table></div>
<p>每次独立启动是一组配对样本。四次启动枚举 256 个有序重采样。单窗只用于追踪机制。通过开发后仍需独立确认。</p>
<p><a href="analysis/base/effects.csv">原始组配对表</a>　<a href="analysis/early/effects.csv">早放组配对表</a>　<a href="analysis/early/next.csv">下一题首次可行与实际提交</a></p></article></main>
<script>
const all=__DATA__, gate=__GATE__, el=id=>document.getElementById(id),uniq=a=>[...new Set(a)];
const sel=(id,arr,wish)=>{const x=el(id),prev=wish||x.value;x.innerHTML=arr.map(v=>'<option>'+v+'</option>').join('');x.value=arr.includes(prev)?prev:arr[0]};
let active=[],width=0;const left=102, span=933;
function chart(w,n){
let x=i=>left+span*i/width, lines='<text x="4" y="18" style="font-size:15px;font-weight:bold">'+w.arm+'　'+w.step.length+' 步　'+w.sec+' 秒</text>';
for(let i=0;i<=width;i+=100)lines+='<path stroke="#e5ebed" d="M'+x(i)+' 30v236"/><text x="'+x(i)+'" y="282" text-anchor="middle">'+i+'</text>';
for(let j=0;j<4;j++)lines+='<text x="5" y="'+(44+j*23)+'">第 '+(j+1)+' 题</text>';
for(let c of w.calls){let topic=parseInt(c[1].slice(1,5)),sample=parseInt(c[1].split('-s')[1]);
lines+='<rect x="'+x(c[3])+'" y="'+(31+topic*23+sample*9)+'" width="'+(x(c[4]+1)-x(c[3]))+'" height="7" fill="'+(c[2]==1?'#5985b2':'#107963')+'"><title>'+c[1]+' 第 '+c[2]+' 轮，'+c[3]+'–'+c[4]+' 步，发出 '+c[5]+' ms，结束 '+c[6]+' ms，覆盖补算 '+c[7]+'</title></rect>'}
function curve(k,bottom,h,max,col){let p=w.step.map((s,i)=>x(i).toFixed(1)+','+(bottom-Math.min(s[k],max)*h/max).toFixed(1)).join(' ');
return '<polyline fill="none" stroke="'+col+'" stroke-width="1.6" points="'+p+'"/>'}
lines+='<text x="4" y="151">活跃块</text><text x="4" y="198">回访条数</text><text x="4" y="246">步时 · ms</text>';
for(let y of [127,195,221])lines+='<path stroke="#a8bbc4" stroke-dasharray="3 4" d="M102 '+y+'h933"/>';
lines+=curve(0,167,40,148,'#426c9b')+curve(4,215,40,8,'#b1c9c4')+curve(1,215,40,8,'#087966')+curve(3,263,42,50,'#794e93');
if(w.change!=null)lines+='<path stroke="#c3501d" stroke-dasharray="4 3" d="M'+x(w.change)+' 28v236"/>';
return '<div class="scroll"><svg viewBox="0 0 1050 292" role="img" aria-label="'+w.arm+' 的逐步执行时间线">'+lines+'<line id="mark'+n+'" y1="25" y2="265" stroke="#1f2735"/></svg></div>'}
function inspect(){let i=+el('cursor').value;el('readout').innerHTML=active.map((w,n)=>{let x=left+span*i/width;
for(let k of ['x1','x2'])el('mark'+n).setAttribute(k,x);let a=w.step[i];
return '<p><strong>'+w.arm+'</strong>　第 '+i+' 步　'+(a?'峰值 '+a[0]+' 块，回访在途 '+a[4]+' 条，产出 '+a[1]+' 条，纯解码回访 '+a[2]+' 条，相邻步时 '+(i===w.step.length-1?'缺失':a[3]+' ms'):'已结束')+'</p>'}).join('')}
function render(){let arr=all.filter(w=>w.job==el('job').value);sel('scenario',uniq(arr.map(w=>w.group)));
arr=arr.filter(w=>w.group==el('scenario').value);for(let k of ['one','two'])sel(k,arr.map(w=>w.arm));
active=['one','two'].map(k=>arr.find(w=>w.arm==el(k).value));
width=Math.max(...arr.map(w=>w.step.length));el('cursor').max=width-1;
el('rows').innerHTML=arr.map(w=>'<tr class="'+(active.includes(w)?'active':'')+'">'+[w.arm,w.out,w.sec,w.speed,w.step.length,w.wide,w.pure,w.queue,w.miss+'%',w.loss].map(y=>'<td>'+y+'</td>').join('')+'</tr>').join('');
el('note').textContent='按本次实际执行顺序排列。设备标记为 '+(arr[0].flag||'无')+'。';
el('plots').innerHTML=active.map(chart).join('');inspect()}
sel('job',uniq(all.map(w=>w.job)),'early-00');render();
el('one').value='keep_root6';el('two').value=gate.candidate;el('scenario').value='long_tool';render();
for(let x of document.querySelectorAll('select'))x.onchange=render;
el('cursor').oninput=inspect;
el('choice').textContent='预定规则选出 '+gate.candidate+'，同批最快合格简单对照为 '+gate.strongest+'。'+(gate.passed?'达到开发条件。':'未满足全部开发条件。');
const label={four_output_steps:'四路产出步差',four_decode_steps:'四路纯解码步差',steps:'整窗步数差',return_queue_p95:'回访排队差 · ms',output_tokens_s:'定长吞吐比',first_p95:'自然首轮 P95 比',second_p95:'自然二轮 P95 比',history_miss:'自然历史未命中率比'};
el('criteria').innerHTML=gate.criteria.map(g=>'<tr>'+[label[g.metric],g.control,g.median.toFixed(3),g.lo.toFixed(3)+' – '+g.hi.toFixed(3),g.operator+' '+g.threshold,g.passed?'过线':'未过'].map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('');
</script></body></html>"""


def main():
    records = packed_windows("base")+packed_windows("early")
    gate = read(DEST/"gates"/"development.json")
    material = HTML.replace("__DATA__",json.dumps(records,separators=(",",":")))
    material = material.replace("__GATE__",json.dumps(gate,separators=(",",":")))
    add(DEST/"index.html",material.encode())


if __name__=="__main__":
    main()
