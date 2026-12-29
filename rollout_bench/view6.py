"""Generate a standalone Chinese dashboard. No fetches, CDN, or model text."""
from __future__ import annotations

import json


def render(tables):
    selected=("summary","targets","sensitivity","guard","launches")
    data={k:tables[k+".csv"] for k in selected}
    data["interruptions"]=tables.get("interruptions.csv",[])
    data["ready"]=[{k:r[k] for k in ("job","scenario","strategy","repeat","flag",
        "speed_vs_grouped","same_issue_order","delta_1_ms","delta_2_ms","delta_3_ms","delta_4_ms")}
        for r in tables.get("group_ready.csv",[])]
    data["natural"]=[{k:r[k] for k in ("job","scenario","reference","metric","paired_median",
                                     "low","high","clean_n","clean_median")}
                     for r in tables.get("effects.csv",[]) if r["metric"] in
                     ("first_p95","second_p95","history_miss")]
    data["windows"]=[{k:r[k] for k in ("job","scenario","strategy","repeat","flag","role","fixed",
           "output_tokens_s","output_tokens","steps","first_p95","second_p95","history_miss",
           "ref_speed","scheduler_preemptions","rescheduled_tokens","prefill","kv_active_blocks_peak")}
           for r in tables["windows.csv"] if r["phase"]=="formal" and r["role"]=="test"]
    return HTML.replace("__DATA__",json.dumps(data,separators=(",",":"),ensure_ascii=False,
                                              allow_nan=False).replace("<","\\u003c"))


HTML="""<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RolloutBench · 第六轮观测台</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f5;color:#18313b;font:15px/1.58 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main,header>div{max-width:1240px;margin:auto;padding:22px 32px}header{background:#123644;color:white;border-bottom:5px solid #59c4b3}
header a{color:#beeee3}header b{letter-spacing:2px;color:#93dbce}a{color:#146b70;text-decoration:none}
nav{display:flex;flex-wrap:wrap;gap:10px 20px}a:hover{text-decoration:underline}
h1{font-size:clamp(26px,3vw,39px);margin:10px 0;line-height:1.28}h2{font-size:21px;margin:0 0 8px}
p{margin:6px 0 14px}header p{color:#c8dce1}small,.note{font-size:13px;color:#536971}
article,.card{background:white;border:1px solid #d9e3e5;border-radius:12px;padding:20px;margin-bottom:18px;min-width:0}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.card{display:grid;padding:16px 19px}
strong{color:#0c7063;font-size:29px}.scroll{overflow:auto;max-height:560px}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}
th,td{padding:8px 10px;border-bottom:1px solid #e7eded;text-align:right}th{position:sticky;top:0;background:#eaf0f1;color:#43606a;z-index:1}
th:first-child,td:first-child{text-align:left}tr:hover td{background:#f1f9f8}tr.hl{background:#e4f6ef;font-weight:650}
select{background:white;font:inherit;padding:6px 12px;border:1px solid #9fb2b9;border-radius:6px;color:inherit;max-width:100%}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:10px 0 14px}.bar{display:inline-block;vertical-align:middle;background:#618599;height:11px;border-radius:2px}
.hl .bar{background:#158673}.warn{color:#9d4520;font-weight:650}.ok{color:#086653;font-weight:650}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.rail{display:grid;grid-template-columns:120px 1fr 80px;gap:8px;align-items:center;margin:10px 0}
.track{height:12px;background:#e5edef;border-radius:3px;overflow:hidden}.track div{height:100%;background:#2e8a83}.rail span:last-child{text-align:right}
footer{margin:12px 0 32px} @media(max-width:850px){.grid{display:block}.cards{grid-template-columns:1fr 1fr}main,header>div{padding:18px 12px}article{padding:13px}}
@media(max-width:480px){.card{padding:10px}.card small{font-size:11px}strong{font-size:23px}.cards{gap:8px}}
</style>
<header><div><b>ROLLOUTBENCH　/　06</b>
<h1>历史复用与首轮等待</h1><p>单卡实测 · Qwen2.5 0.5B / 3B · SmolLM2 迁移 · vLLM 0.12.0</p>
<nav><a href="#compare">策略对照</a><a href="#trade">两轮取舍</a><a href="#completion">成组完成</a><a href="#device">设备波动</a><a href="#checks">验收明细</a><a href="../../docs/round6.md">分析报告 ↗</a></nav></div></header>
<main>
<div class="cards" id="totals"></div>
<article id="compare"><h2>同一负载下的策略表现</h2>
<div class="controls">实验组 <select aria-label="实验组" id="job"></select> 场景 <select aria-label="场景" id="case"></select> <a href="summary.csv">下载汇总表</a></div>
<p class="note" id="message"></p><div id="arms" class="scroll"></div>
<div class="controls">Tide 对照 <select aria-label="对照策略" id="control"></select> <span id="effect"></span></div>
<p class="note">星号表示该次启动有标记，主估计保留这些批次。各列以 Tide 在前、对照在后。P95 从该轮就绪开始计时。</p>
<div id="rep" class="scroll"></div></article>
<div class="grid" id="trade">
<article><h2>自然两轮 · 等待与补算</h2><p class="note">按 16 个配对批次分别取中位数。首轮与二轮计时均从各自就绪开始，包括排队和调用。</p>
<div id="history"></div><nav><a href="revisits.csv">逐次回访</a><a href="stages.csv">分档时间线</a><a href="natural_stops.csv">结束原因变化</a></nav></article>
<article><h2>引擎实验 · 空闲块回收顺序</h2><p class="note">独立四次启动，每行只切换对应策略的空闲块排序。下表给出保护开启相对关闭的配对比值，低于 1 表示减少。</p>
<div class="controls"><select id="guardCase" aria-label="缓存实验场景"><option value="multi_eos">自然两轮</option><option value="long_tool">固定长工具</option></select><a href="guard.csv">完整数据</a></div>
<div class="scroll" id="guard"></div></article></div>
<article id="completion"><h2>凑齐一组采样，到底快了多少</h2>
<p class="note">事后诊断 · 每题 4 条，4 题共 16 条，各生成 128 个 token。对照始终是简单按题排序后直接提交的 Baseline。每题最后一条完成时整组才可用，按完成先后计时。横轴是配对时间差的中位数，负数表示提前。</p>
<div class="controls">配置 <select id="capacity" aria-label="成组配置"><option value="core">Qwen 148 块</option><option value="pool128">Qwen 128 块</option><option value="pool212">Qwen 212 块</option><option value="pool511">Qwen 511 块</option><option value="off">Qwen 关闭 APC</option><option value="smol">SmolLM2 148 块</option></select>
<select id="order" aria-label="原始排列"><option value="grouped">按题排列</option><option value="four">交错排列</option></select>
<select id="policy" aria-label="成组策略"></select>
<select id="clean" aria-label="启动筛选"><option value="all">所有配对</option><option value="clean">仅无标记配对</option></select>
<a href="group_ready.csv">就绪时刻与原始配对</a></div>
<p id="groupText"></p><div class="scroll" id="progression"></div></article>
<article id="device"><h2>同一服务启动前后的参照漂移</h2><p id="devices"></p>
<p class="note">前后采用同一输入、采样种子与生成量。吞吐漂移绝对值超过 10%、任一窗口内存完全阻塞比例超过 1% 或参照不完整时标记整次启动。进程显存缺读保留为空。</p>
<div class="scroll" id="drifts" style="max-height:260px"></div>
<nav><a href="launches.csv">全部启动</a><a href="sensitivity.csv">无标记配对与插值校正</a><a href="components.csv">步数与耗时分解</a><a href="structure.csv">同工作量对照</a><a href="windows.csv">窗口记录</a></nav></article>
<article id="checks"><h2>验收明细</h2><p class="note">吞吐越高越好，耗时和重计算越低越好。零对零按没有新增判断，比例与区间留空。稳定列要求 95% 配对区间也达标。</p>
<div class="controls"><select id="status" aria-label="验收筛选"><option value="all">全部指标</option><option value="fail">未达标</option><option value="point">仅点估计通过</option><option value="stable">区间通过</option></select>
<a href="targets.csv">验收表</a><a href="ablation.csv">消融</a><a href="regressions.csv">退化与最差配对</a></div><div class="scroll" id="gates"></div></article>
<footer><nav><a href="work.csv">工作量</a><a href="overshoot.csv">超额准入</a><a href="preemptions.csv">抢占与重调</a><a href="feedback_groups.csv">反馈判分</a><a href="checksums.sha256">校验清单</a></nav></footer>
</main>
<script>
const data=__DATA__
const el=id=>document.getElementById(id), n=(x,d=1)=>x==null?'—':x.toFixed(d), pct=x=>x==null?'—':n(x*100)+'%', ratio=(a,b)=>b&&a!=null?n(a/b,3):'—'
const uniq=a=>[...new Set(a)], opt=(id,names,active)=>{el(id).replaceChildren(...names.map(x=>new Option(x,x,false,x===active)))}
const tbl=(key,head,rows)=>el(key).innerHTML='<table><thead><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr class="'+(row[0]==='tide'?'hl':'')+'">'+row.map(x=>'<td>'+(x??'—')+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
const label=(s,warn)=>'<span class="'+(warn?'warn':'ok')+'">'+s+'</span>'
const launches=data.launches.filter(x=>x.phase==='formal'), flags=launches.filter(x=>x.flag).length
const batches=uniq(launches.map(r=>r.launch)).length, interrupted=data.interruptions.filter(x=>x.phase==='formal').length
const cards=[['正式测试窗口',data.windows.length.toLocaleString('en-US'),'定长与自然结束分开统计'],['纳入分析的启动',launches.length,batches+' 个计划批次，'+flags+' 次启动有标记'],['点估计达标',data.targets.filter(x=>x.passed).length+' / '+data.targets.length,'含零对照无新增检查'],['配对区间达标',data.targets.filter(x=>x.stable).length+' / '+data.targets.filter(x=>x.stable!=null).length,'仅计可计算区间的指标']]
el('totals').innerHTML=cards.map(a=>'<div class="card"><span>'+a[0]+'</span><strong>'+a[1]+'</strong><small>'+a[2]+'</small></div>').join('')
const current=r=>r.job===el('job').value&&r.scenario===el('case').value
function job(){const cases=uniq(data.summary.filter(r=>r.job===el('job').value).map(r=>r.scenario));opt('case',cases,'multi_eos');scenario()}
function scenario(){
 const rows=data.summary.filter(current), fixed=rows[0].fixed,key=fixed?'output_tokens_s':'first_p95', max=Math.max(...rows.map(r=>r[key]))
 rows.sort((a,b)=>(fixed?-1:1)*(a[key]-b[key]))
 el('message').textContent=(fixed?'定长组 · 吞吐按窗口取中位数。':'自然结束组 · 实际生成量可变，条形长度表示首轮 P95。')+' 首轮最短档预算为 '+rows[0].shortest_budget+' 个 token。抢占、重调和输出为各批合计，延迟为各批 P95 的中位数。'
 tbl('arms',['策略',fixed?'吞吐 (token/s)':'首轮 P95 (ms)','批数','输出','抢占','重调位置','最短档 P95 (ms)','二轮 P95 (ms)','历史未命中'],rows.map(r=>[r.strategy,'<span class="bar" style="width:'+n(105*r[key]/max)+'px"></span>　'+n(r[key]),r.n,r.sum_output_tokens,r.sum_scheduler_preemptions,r.sum_rescheduled_tokens,n(r.shortest_p95),n(r.second_p95),pct(r.history_miss)]))
 opt('control',rows.map(r=>r.strategy).filter(k=>k!=='tide'),({mixed_c32:'adaptive',mixed_c8:'span',grouped:'cohort',long_c32:'baseline'})[el('case').value]||'affinity');compare()
}
function compare(){
 const ref=el('control').value,rows=data.windows.filter(current), fixed=rows[0].fixed
 const effect=data.sensitivity.find(r=>current(r)&&r.reference===ref)
 const terms={first_p95:'首轮 P95',second_p95:'二轮 P95',history_miss:'历史未命中率'}
 el('effect').textContent=effect?'吞吐比 '+n(effect.paired_median,3)+'　95% 区间 ['+n(effect.low,3)+', '+n(effect.high,3)+']　无标记 '+n(effect.clean_median,3)+'（'+effect.clean_n+' 批）　插值校正 '+n(effect.adjusted_median,3):
  '配对比值及 95% 区间　'+data.natural.filter(r=>current(r)&&r.reference===ref).map(r=>terms[r.metric]+' '+n(r.paired_median,3)+' ['+n(r.low,3)+', '+n(r.high,3)+']').join('　')
 const newRows=rows.filter(r=>r.strategy==='tide').sort((a,b)=>a.repeat-b.repeat)
 tbl('rep',['重复',fixed?'吞吐比':'生成量 / 对照','首轮 P95 比','二轮 P95 比','执行步 / 对照','预填充 / 对照','峰值块 / 对照','抢占 / 对照','重调 / 对照'],newRows.map(a=>{
 const b=rows.find(x=>x.repeat===a.repeat&&x.strategy===ref),pair=k=>a[k]+' / '+b[k]
 return [(a.flag||b.flag)?label(a.repeat+' *',true):a.repeat,fixed?ratio(a.output_tokens_s,b.output_tokens_s):pair('output_tokens'),ratio(a.first_p95,b.first_p95),ratio(a.second_p95,b.second_p95),...['steps','prefill','kv_active_blocks_peak','scheduler_preemptions','rescheduled_tokens'].map(pair)]}))
}
function renderHistory(){
 const rows=data.summary.filter(r=>r.job==='core'&&r.scenario==='multi_eos'&&['affinity','cohort','tide'].includes(r.strategy))
 el('history').innerHTML=[['first_p95','首轮 P95 · ms'],['second_p95','二轮 P95 · ms'],['history_miss','历史未命中比例']].map(([k,t])=>'<b>'+t+'</b>'+rows.map(r=>'<div class="rail"><span>'+r.strategy+'</span><div class="track"><div style="width:'+pct(r[k]/Math.max(...rows.map(x=>x[k])))+'"></div></div><span>'+(k==='history_miss'?pct(r[k]):n(r[k]))+'</span></div>').join('')).join('')
}
function guard(){
 const rows=data.guard.filter(x=>x.scenario===el('guardCase').value&&x.within_policy)
 tbl('guard',['准入策略','历史补算比','首轮 P95 比','二轮 P95 比'],uniq(rows.map(r=>r.reference)).map(a=>[a,...['history_refill_tokens','first_p95','second_p95'].map(m=>n(rows.find(r=>r.reference===a&&r.metric===m).paired_median,3))]))
}
function completion(){
 const rows=data.ready.filter(r=>r.job===el('capacity').value&&r.scenario===el('order').value&&r.strategy===el('policy').value&&(el('clean').value==='all'||!r.flag))
 if(!rows.length){el('groupText').textContent='没有符合条件的配对';el('progression').innerHTML='';return}
 function mid(arr){const a=arr.slice().sort((x,y)=>x-y);return (a[Math.floor((a.length-1)/2)]+a[Math.floor(a.length/2)])/2}
 const vals=[1,2,3,4].map(k=>rows.map(r=>r['delta_'+k+'_ms'])),centers=vals.map(mid),bound=Math.max(1,...centers.map(Math.abs))
 el('groupText').textContent=rows.length+' 对，客户端提交顺序与对照相同 '+rows.filter(r=>r.same_issue_order).length+' 对。相对简单排序的吞吐比中位数为 '+n(mid(rows.map(r=>r.speed_vs_grouped)),3)+'。'
 tbl('progression',['已完成题数','← 提前　　　0　　　推迟 →','时间差 (ms)','提前批数','推迟批数','范围 (ms)'],vals.map((a,j)=>{
   const v=centers[j],w=49*Math.abs(v)/bound
   const bar='<div style="position:relative;background:#f1f4f4;min-width:205px;height:19px"><div style="position:absolute;left:50%;height:100%;border-left:1px solid #425c64"></div><div style="position:absolute;top:3px;height:13px;background:'+(v<0?'#148074':'#bb6034')+';left:'+(v<0?50-w:50)+'%;width:'+w+'%"></div></div>'
   return [(j+1)+' / 4',bar,label(n(v),v>0),a.filter(x=>x<0).length,a.filter(x=>x>0).length,n(Math.min(...a))+' 至 '+n(Math.max(...a))]
 }))
}
function checks(){
 const filter=el('status').value, names={history_miss:'历史未命中',output_tokens_s:'生成吞吐',first_p95:'首轮 P95',second_p95:'二轮 P95',scheduler_preemptions:'抢占次数',rescheduled_tokens:'重调位置',group_span_ms:'同题完成跨度',ready_latency_ms_p95:'整体 P95',min_preemption_replay_ratio:'抢占或重调'}
 tbl('gates',['场景','对照','指标','比值','95% 区间','目标','点估计','稳定'],data.targets.filter(t=>filter==='all'||filter===(!t.passed?'fail':t.stable?'stable':'point')).map(t=>[t.scenario,t.reference,names[t.metric]||t.metric,n(t.ratio,3),t.low==null?'—':n(t.low,3)+' – '+n(t.high,3),t.relation+' '+n(t.threshold,2),label(t.passed?'通过':'未过',!t.passed),t.stable==null?'—':label(t.stable?'通过':'未过',!t.stable)]))
}
el('devices').textContent='主实验共 '+batches+' 个批次，经历 '+interrupted+' 次中断。纳入分析的 '+launches.length+' 次启动中有 '+flags+' 次标记。无标记配对和首尾插值只用于敏感性分析。'
tbl('drifts',['批次 / 尝试号','模型','起始 token/s','结束 token/s','漂移','最大阻塞','整卡峰值 MiB','采样间隙 >400 ms'],launches.map(r=>[label(r.launch+' / '+r.attempt,r.flag),r.model,n(r.before),n(r.after),pct(r.drift),pct(r.peak_stall),r.board_mib,r.gaps]))
opt('job',uniq(data.summary.map(r=>r.job)),'core')
opt('policy',uniq(data.ready.map(r=>r.strategy)),'tide')
for(const [id,fn] of Object.entries({job,case:scenario,control:compare,guardCase:guard,status:checks,capacity:completion,order:completion,policy:completion,clean:completion}))el(id).onchange=fn
job();renderHistory();guard();completion();checks()
</script></html>"""
