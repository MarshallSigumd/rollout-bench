"""Standalone, data-only R8 timeline. No requests to websites or model services."""
import json
from html import escape
from .study8 import ROOT8, read, require
from .contrasts8 import loads, read_csv, family
from .choice8 import ARMS
from .audit8 import OUT
from .archive5 import add


def data():
    calls = read_csv(OUT/"dev"/"calls.csv")
    by = {}
    paired = {(r["job"],r["case"]):r for r in read_csv(OUT/"dev"/"comparison.csv")}
    for w in loads("dev"):
        key = w["case"]
        row = paired[w["job"],key]
        view = by.setdefault(key,dict(ok=row["success"]=="True",delta=int(row["delta"]),
                                     save=int(row["saved"]),arms={}))
        a = w["strategy"]
        group = [x for x in calls if x["window"]==w["window"] and x["turn"]=="2"]
        tasks = [dict(id=x["trajectory"],g=int(x["group"][1:]),sample=int(x["sample"]),
                      start=int(x["first_step"]),end=int(x["release_step"])+1,
                      output=int(x["first_output_step"]),queue=float(x["client_queue_ms"]),
                      redo=int(x["history_refill_tokens"]),blocks=int(x["full_blocks"]))
                 for x in sorted(group,key=lambda x:int(x["decision"]))]
        require(len(tasks)==8 and sorted(x["start"] for x in tasks)==json.loads(w["t"]),"task view")
        view["arms"][a] = dict(tasks=tasks,t=json.loads(w["t"]),g=int(w["G"]),steps=int(w["steps"]),
                 queue=round(float(w["ready_queue_p95"])),seconds=round(float(w["duration"]),3),
                 refill=int(w["refill"]),hit=w["hit"]=="True",assigned=w["assigned"]=="True",
                 valid=w["valid"]=="True",same=w["same"]=="True",order=w["window"],
                 price=w["p16"],other=w["p18"],hard=w["hard"],sent=w["sent"]=="True",
                 overlap=int(w["actual_overlap"]),flags=w["flags"])
    require(len(by)==8 and all(set(v["arms"])==set(ARMS) for v in by.values()),"timeline coverage")
    return by


HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>第四条回访与整窗步数 · RolloutBench</title>
<style>
*{box-sizing:border-box}body{background:#f3f5f4;color:#102e38;margin:0;font:15px/1.55 system-ui,"Microsoft Yahei",sans-serif}
main{max-width:1150px;margin:0 auto;padding:34px 22px 54px}h1,h2,p{margin:0}
small,.muted{color:#48626d}small{font-weight:700;letter-spacing:.09em}h1{font-size:clamp(24px,4vw,37px);margin:6px 0 8px}
h2{font-size:20px}header,nav,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
nav{justify-content:flex-start;margin:22px 0}label{font-weight:650}select{font:inherit;margin-left:8px;padding:7px 14px;border:1px solid #c4d4d3;border-radius:6px;background:white;color:inherit}
.sheet{background:white;border:1px solid #dbe4e3;padding:20px 22px;border-radius:12px;margin:14px 0}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.cards div{padding:16px 22px;border-radius:10px;background:#103b49;color:#eafbf9}
.cards b{display:block;font-size:27px}.cards span{font-size:13px;color:#c4e6e0}
button{background:none;border:0;color:#135c74;font:inherit;font-weight:700;cursor:pointer;padding:7px}
button:hover{text-decoration:underline}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{font-size:14px;padding:7px;text-align:right;border-bottom:1px solid #e4eceb;white-space:nowrap}
th:first-child,td:first-child{text-align:left}tr.chosen{background:#e7f4f2}
th{font-weight:550;color:#516670}th:nth-child(2){text-align:left;width:38%}td.track{position:relative;text-align:left;padding-left:0}
.bar{background:#a5bdc6;height:13px;border-radius:3px;position:relative;display:block}.gap{display:block;height:13px;background:#d46330;position:absolute;top:0;min-width:1px}
.axis{height:4px;background:#d46330;width:20px;display:inline-block;vertical-align:middle;margin:0 4px}.wide{overflow:auto}table,svg{min-width:815px}
svg{display:block;width:100%;height:auto}svg text{font:13px system-ui,"Microsoft Yahei";fill:#153945}
#note{margin-top:12px}#explain{font-size:14px;margin:9px 0 0}.pill{background:#d8eee7;border-radius:5px;padding:5px 11px;font-weight:bold}
@media(max-width:650px){.cards{gap:6px}.cards div{padding:9px}.cards b{font-size:20px}.cards span{font-size:12px}main{padding:18px 10px}.sheet{padding:15px 12px} }
</style><main>
<header><small>ROLLOUTBENCH　/　08　·　单卡推理</small><small>0.5B　·　148 块　·　8 路客户端</small></header>
<h1>第四条回访提前，整窗省了多少步？</h1>
<p class="muted">每窗 4 题 × 2 样本 × 2 轮，实际输出 2,048 个 token。S 与 D 只检验顺序机制。工程比较请同时查看 V、V18、hard 和 Affinity。</p>
<nav><label>工具等待<select id="condition"><option value="fixed">全 250 ms · 开发门</option><option value="rotate">轮换等待 · 敏感性</option></select></label>
<label>独立启动<select id="batch"><option value="0">01</option><option value="1">02</option><option value="2">03</option><option value="3">04</option></select></label>
<span class="pill" id="status"></span></nav>
<div class="cards"><div><span>间隔差 Δ16　D − S</span><b id="delta"></b></div><div><span>整窗节步　D − S</span><b id="saved"></b></div><div><span>该批最少步数</span><b id="best"></b></div></div>
<section class="sheet"><div class="row"><h2>同批八臂</h2><p class="muted"><span class="axis"></span> 第三至第四个实际起步的间隔 G</p></div>
<p id="explain">点击策略名查看八条回访。整条长度代表总步数，橙色区间按步号定位。G 为零时不着色。</p>
<div class="wide"><table><thead><tr><th>策略</th><th>执行步，从 0 计</th><th>G</th><th>总步</th><th>秒</th><th>补算位置</th><th>排队 P95 / ms</th><th>第二条</th></tr></thead><tbody id="rows"></tbody></table></div>
<p id="note" class="muted"></p></section>
<section class="sheet"><div class="row"><h2 id="title"></h2><p id="tag" class="muted"></p></div>
<p id="offer"></p>
<div class="wide"><svg id="timeline" viewBox="0 0 990 338" role="img" aria-label="八条回访从首次调度到释放的时间线"></svg></div>
<p class="muted">按提交顺序排列，同题同色。横条从首次进入 step.tasks 到释放步结束，黑点为首个含产出步。时间线不把等待或空隙计为连续解码。实际共同执行另按逐步任务交集计算。</p></section>
<p id="guard"></p><p class="muted">只展示四次开发启动。逐进程显存缺失与长工具盲标签不稳定阻止了升级，绝对耗时仅作描述。工具等待轮换不参与开发判定。</p>
</main><script>
const DATA=__DATA__, arms=['S16','D16','S18','D18','V','V18','hard','affinity'];
const id=s=>document.getElementById(s), colors=['#11756e','#476ca7','#a15f2c','#705998'];
let selected='S16';
function draw(){
 const fixed=id('condition').value==='fixed', d=DATA[id('condition').value+id('batch').value], vals=d.arms;
 const max=Math.max(...arms.map(a=>vals[a].steps)), best=Math.min(...arms.map(a=>vals[a].steps));
 id('status').textContent=(fixed?'主门 · ':'诊断 · ')+(d.ok?'联合条件满足':'联合条件未满足');
 id('delta').textContent=d.delta+' 步'; id('saved').textContent=d.save+' 步'; id('best').textContent=best+' 步';
 id('rows').innerHTML=arms.map(a=>{
 let x=vals[a],width=x.steps/max*100,marker=x.g?'<span class="gap" style="left:'+x.t[2]/x.steps*100+'%;width:'+x.g/x.steps*100+'%"></span>':'';
 return '<tr class="'+(a===selected?'chosen':'')+'"><td><button data-name="'+a+'">'+(a==='affinity'?'Affinity':a)+'</button></td><td class="track"><span class="bar" style="width:'+width+'%">'+marker+'</span></td>'+
 [x.g,x.steps,x.seconds.toFixed(3),x.refill,x.queue,(x.same?'同题':'异题')+(x.assigned?' ✓':'')].map(v=>'<td>'+v+'</td>').join('')+'</tr>'}).join('');
 id('note').textContent='✓ 表示按分配提交第二条。补算指历史未命中的输入位置。排队指工具就绪到客户端请求发出。';
 let x=vals[selected];id('title').textContent=selected+'　·　回访执行';id('tag').textContent=x.order;
 id('offer').textContent=x.price?'第三条提交后的首次检查，最低硬价 '+x.hard+'，16 额度最低价 '+x.price+'，18 额度最低价 '+x.other+'。'+(x.valid?'快照有效。':'快照失效，撤销折扣。')+(x.sent?'已提交。':'等待。'):'Affinity 依原策略运行，无软保护报价。';
 let t='',X=n=>130+625*n/x.steps;
 for(let j=0;j<=4;j++){let n=Math.round(x.steps*j/4),a=X(n);t+='<path d="M'+a+' 35V314" stroke="#dce8e8"/><text x="'+a+'" y="24" text-anchor="middle">'+n+'</text>'}
 t+='<text x="0" y="24">提交　题 / 样本</text><text x="785" y="24">起步</text><text x="853" y="24">释放</text><text x="920" y="24">补算</text>';
 x.tasks.forEach((p,i)=>{let y=55+i*35;
 t+='<text x="3" y="'+y+'">'+(i+1)+'</text><text x="48" y="'+y+'">'+String.fromCharCode(65+p.g)+' / '+p.sample+'</text><rect x="'+X(p.start)+'" y="'+(y-13)+'" width="'+(X(p.end)-X(p.start))+'" rx="4" height="16" fill="'+colors[p.g]+'"/><circle cx="'+X(p.output)+'" cy="'+(y-5)+'" r="4" fill="#102733"/>';
 [p.start,p.end-1,p.redo].forEach((a,j)=>{t+='<text x="'+(785+68*j)+'" y="'+y+'">'+a+'</text>'})});
 id('timeline').innerHTML=t;id('guard').textContent='第三、四个提交身份共同执行 '+x.overlap+' 步。该启动标记 '+(x.flags||'无')+'。';
}
id('rows').addEventListener('click',e=>{if(e.target.dataset.name){selected=e.target.dataset.name;draw()}});
id('condition').onchange=id('batch').onchange=draw;draw()
</script></html>"""


def main(dest=ROOT8):
    content = HTML.replace("__DATA__",json.dumps(data(),ensure_ascii=False,separators=(",",":")))
    add(dest/"index.html",content.encode())


if __name__=="__main__":
    main()
