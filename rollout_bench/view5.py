"""Static Chinese dashboard, generated exclusively from audited handoffs and paired results."""
import json


def render(data):
    def select(name,fields):
        return [{k:r.get(k) for k in fields.split()} for r in data[name]]
    payload=dict(
        rows=select("summary","job scenario strategy model pool apc fixed n output_tokens_s "
            "sum_scheduler_preemptions sum_rescheduled_tokens first_p95 second_p95 p95_64 p95_128 "
            "p95_192 p95_256 ready_latency_ms_p95 history_miss sum_history_refill_tokens "
            "sum_block_replaced_miss_tokens sum_block_tail_miss_tokens steps kv_active_blocks_peak "
            "sum_requests sum_output_tokens sum_budget_tokens sum_final_reward sum_length warnings"),
        windows=select("windows","job scenario strategy repeat window fixed output_tokens_s "
            "scheduler_preemptions rescheduled_tokens kv_active_blocks_peak first_p95 second_p95 "
            "history_refill_tokens output_tokens budget_tokens memory_stall warnings"),
        effects=[r for r in data["effects"] if r["metric"] in
                 ("output_tokens_s","first_p95","second_p95","history_miss","p95_64",
                  "p95_128","p95_192","p95_256","ready_latency_ms_p95")],
        targets=data["targets"])
    encoded=json.dumps(payload,ensure_ascii=False,allow_nan=False,
                       separators=(",",":")).replace("<",r"\u003c")
    return PAGE.replace("@@DATA@@",encoded)


PAGE=r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>第五轮 · KV Cache 与成组准入</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f4;color:#182c35;font:15px/1.62 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main,header div{max-width:1240px;margin:auto;padding:20px 30px}header{background:#102e36;color:#f3faf8}header div{padding-top:32px;padding-bottom:28px}
h1,h2,p{margin:0}h1{font-size:clamp(24px,3vw,38px);margin:5px 0}h2{font-size:19px}a{color:#006a64;text-underline-offset:3px}
header p{color:#b5d6d3}header a{color:#8aebd5} small,.quiet{color:#516773;font-size:13px}
.tag{color:#83dbc9;letter-spacing:.15em;font-weight:700;font-size:12px}nav{display:flex;flex-wrap:wrap;gap:8px 22px;margin-top:15px}
.panel,.controls{background:white;border:1px solid #dae4e0;border-radius:12px;padding:21px;margin-bottom:17px}
.controls{display:flex;align-items:flex-end;flex-wrap:wrap;gap:14px}label{font-weight:600;flex:1;min-width:170px}
select{display:block;margin-top:4px;font:inherit;width:100%;padding:9px;background:#f9fbfa;border:1px solid #b6cac8;border-radius:7px;color:#17343a}
.grid{display:grid;grid-template-columns:1.2fr 1fr;gap:17px}.grid .panel{min-width:0} #bars{margin:21px 0}
.bar{display:grid;grid-template-columns:100px auto 78px;gap:9px;align-items:center;margin:12px 0}.bar .stat{text-align:right}
.track{background:#f0f3f5;border-radius:4px;height:18px}.fill{background:#8ba5b0;height:100%;border-radius:4px}.focus .fill{background:#008574}
.focus{color:#006d60;font-weight:700}.big{font-size:36px;line-height:1.35;font-weight:750;margin:11px 0;color:#006d60}
.warn,.bad{color:#a6431c}.caption{font-weight:600;padding:0 0 4px}.wrap{overflow:auto;max-height:510px;margin-top:12px}
table{border-collapse:separate;border-spacing:0;white-space:nowrap;width:100%;text-align:right;font-size:14px}
th,td{padding:9px 10px;border-bottom:1px solid #e3e9ea}th{color:#45606b;background:#edf4f3;position:sticky;top:0}
th:first-child,td:first-child{text-align:left}tr:hover{background:#eef9f6}.focus td{background:#e7f6ef}
hr{border:0;border-top:1px solid #dfe8e8;margin:18px 0}summary{cursor:pointer;font-weight:bold}footer{margin:7px 0 26px}
@media(max-width:830px){.grid{grid-template-columns:1fr;gap:0}main,header div{padding:16px}.panel,.controls{padding:15px}.bar{grid-template-columns:93px auto 72px;font-size:14px}}
</style></head>
<body><header><div><span class="tag">ROLLOUTBENCH　/　05</span>
<h1>KV Cache 释放与成组准入</h1>
<p id="scope"></p>
<nav><a href="../../docs/round5.md">分析报告</a><a href="summary.csv">策略统计 CSV</a><a href="pairs.csv">逐组配对</a><a href="requests.csv">逐请求记录</a><a href="decisions.csv">调度决策</a><a href="formal/frozen/protocol.json">冻结协议</a><a href="../round4/index.html">第四轮看板</a><a href="../../docs/round6-plan.md">第六轮任务书</a></nav>
</div></header>
<main>
<div class="controls"><label>实验批次<select id="job"></select></label><label>负载<select id="scenario"></select></label><label>相对哪种策略<select id="reference"></select></label><label>对照指标<select id="metric"></select></label></div>
<div class="grid">
<section class="panel"><h2 id="title"></h2><small id="setting"></small><div id="bars"></div><p id="desc" class="quiet"></p></section>
<section class="panel"><h2 id="effectTitle"></h2><div class="big" id="ratio"></div><p id="ci"></p><p id="wins" class="quiet"></p><hr><p id="trade"></p><p id="quality" class="quiet"></p></section>
</div>
<section class="panel"><h2>计算量与等待</h2><p class="quiet">吞吐、延迟和峰值使用各窗口中位数。抢占、重调、生成和补算列为总量。等待从任务就绪算至完成。</p><div id="stats" class="wrap"></div></section>
<section class="panel"><h2 id="gateTitle">主实验验收</h2><p class="quiet">全部按原配置配对。逐项比较 Cohort 和指定对照。比值 1 表示持平。通过点估计门槛仍可能存在较大不确定性。</p><div id="goals" class="wrap"></div></section>
<section class="panel"><details><summary id="rawTitle">逐窗口与原始记录</summary><p class="quiet">点击编号打开压缩记录。保留所有带监测警告的窗口。</p><div id="raw" class="wrap"></div></details></section>
<footer class="quiet">单张 RTX 3060 Laptop 6 GiB · vLLM 0.12.0 · FP16 KV · 每块 16 token。3B 的 AWQ 量化作用于权重。跨模型的绝对速度只作环境记录。</footer>
</main>
<script>
const data=@@DATA@@;
const el=id=>document.getElementById(id),pick=id=>el(id).value;
const jobs={'qwen-main':'原配置 · 核心七策略','large-main':'3B · 七策略','qwen-ablate':'原配置 · 消融','large-ablate':'3B · 消融','qwen-edge':'到达与工具时长','qwen-feedback':'反馈与奖励','holdout':'独立题组','smol':'SmolLM2 迁移','apc-off':'关闭前缀缓存','pool128':'容量 128 块','pool212':'容量 212 块','pool511':'容量 511 块'};
const cases={four:'四题交错',grouped:'按题排列',random:'随机打散',fanout:'两题八采样',mixed_c8:'长短混排',tool_wait:'固定短工具',long_tool:'固定长工具',multi_eos:'自然两轮',shared_c32:'四题八采样 · 32 并发',shared_c16:'四题八采样 · 16 并发',gsm_c32:'GSM8K 长前缀交错',mixed_c32:'64 轨迹混排',tool_c32:'长历史工具',long_c32:'满上下文',fanout_c32:'单题 32 采样',independent_c32:'32 道独立题',independent:'无同题',stream_front:'在线到达 · 长任务先到',stream_tail:'在线到达 · 长任务后到',mixed_odd:'异长输入与奇数短档',tool_now:'无工具等待',wait80:'工具 80 ms',wait1000:'工具 1,000 ms',jitter:'工具等待抖动',heldout:'独立数学题',verify:'旧反馈',verify_example:'数字示例',plain:'无示例格式',arith_dev:'程序题开发组',arith_eval:'程序题验证组'};
const metrics={output_tokens_s:'输出 token/s',first_p95:'首轮 P95 · ms',second_p95:'二轮 P95 · ms',history_miss:'历史未命中率',ready_latency_ms_p95:'全体 P95 · ms',p95_64:'64 档 P95 · ms',p95_128:'128 档 P95 · ms',p95_192:'192 档 P95 · ms',p95_256:'256 档 P95 · ms',group_span_ms:'同题完成跨度 P95',scheduler_preemptions:'抢占次数',rescheduled_tokens:'重调位置'};
const model={qwen:'Qwen2.5-0.5B',qwen3b:'Qwen2.5-3B-AWQ',smol:'SmolLM2-135M'};
const fmt=(x,p=0)=>x==null?'—':x.toLocaleString('zh-CN',{maximumFractionDigits:p,minimumFractionDigits:p});
const pct=x=>x==null?'—':(x>=1?'+':'')+fmt(100*(x-1),2)+'%';
const rate=x=>x==null?'—':fmt(x*100,2)+'%';
const unique=a=>[...new Set(a)];
const text=(id,s)=>el(id).textContent=s;
function opts(k,keys,labels={},pref=''){const select=el(k);select.replaceChildren();for(const key of keys)select.add(new Option(labels[key]||key,key));if(keys.includes(pref))select.value=pref}
function grid(id,head,rows){el(id).innerHTML='<table><thead><tr>'+head.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr class="'+(r[0]==='cohort'?'focus':'')+'">'+r.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function chooseJob(){let keys=unique(data.rows.filter(r=>r.job==pick('job')).map(r=>r.scenario));opts('scenario',keys,cases,'grouped');chooseCase()}
const relevant=r=>r.job===pick('job')&&r.scenario===pick('scenario');
function chooseCase(){let rows=data.rows.filter(relevant);opts('reference',rows.map(r=>r.strategy).filter(k=>k!=='cohort'),{},'adaptive');opts('metric',unique(data.effects.filter(relevant).map(e=>e.metric)),metrics,rows[0].fixed?'output_tokens_s':'history_miss');paint()}
function paint(){
 const m=pick('metric'),ref=pick('reference'),rows=data.rows.filter(relevant),a=rows.find(r=>r.strategy==='cohort'),b=rows.find(r=>r.strategy===ref),speed=m==='output_tokens_s';
 const raw=data.windows.filter(relevant),eff=data.effects.find(r=>relevant(r)&&r.reference===ref&&r.metric===m);
 text('title',(cases[a.scenario]||a.scenario)+' · '+metrics[m]);
 text('setting',model[a.model]+'　'+a.pool+' 块　APC '+a.apc+'　每策略 '+a.n+' 个窗口');
 const max=Math.max(...rows.map(r=>r[m]||0),.0000001);
 el('bars').innerHTML=rows.map(r=>'<div class="bar '+(r.strategy==='cohort'?'focus':'')+'"><span>'+r.strategy+'</span><div class="track"><div class="fill" style="width:'+100*(r[m]||0)/max+'%"></div></div><span class="stat">'+(m==='history_miss'?rate(r[m]):fmt(r[m],1))+'</span></div>').join('');
 text('desc',(speed?'越高越好。':'越低越好。')+(a.fixed?'固定预算，逐请求核对实际长度。':'自然结束，仅分析行为。各策略实际输出可能不同。'));
 text('effectTitle','Cohort 相对 '+ref+' 的配对变化');
 const v=eff?.paired_median;
 text('ratio',v==null?'分母为零':pct(v));
 el('ratio').className='big '+(v!=null&&(speed?v<1:v>1)?'warn':'');
 text('ci',eff?.low!=null?'95% 配对重采样区间 '+pct(eff.low)+' 至 '+pct(eff.high):a.n===1?'仅一组实测，无法估计重复间波动。':'请查看双方原始数值。');
 text('wins',eff?'改善 '+eff.wins+' / '+eff.n+' 组　持平 '+eff.ties+' 组　最差 '+pct(eff.worst):'');
 text('trade','抢占 '+fmt(b.sum_scheduler_preemptions)+' → '+fmt(a.sum_scheduler_preemptions)+' 次，重调 '+fmt(b.sum_rescheduled_tokens)+' → '+fmt(a.sum_rescheduled_tokens)+' 个位置。');
 text('quality','每策略 '+fmt(a.sum_requests)+' 次调用。Cohort 实际生成 '+fmt(a.sum_output_tokens)+' / '+fmt(a.sum_budget_tokens)+' 个 token，'+a.warnings+' 个窗口有监测警告。');
 grid('stats',['策略','吞吐','抢占','重调','峰值块','首轮 P95','二轮 P95','历史补算','生成','达到 length'],rows.map(r=>[r.strategy,r.fixed?fmt(r.output_tokens_s,2):'—',fmt(r.sum_scheduler_preemptions),fmt(r.sum_rescheduled_tokens),fmt(r.kv_active_blocks_peak,1),fmt(r.first_p95),fmt(r.second_p95),fmt(r.sum_history_refill_tokens),fmt(r.sum_output_tokens),fmt(r.sum_length)]));
 text('rawTitle','逐窗口与原始记录（'+raw.length+'）');
 grid('raw',['编号','策略','输出 / 预算','峰值块','抢占','重调','首轮 P95','二轮 P95','警告'],raw.map(r=>['<a href="formal/'+r.job+'/raw/'+r.window+'.json.gz">'+r.window+'</a>',r.strategy,r.output_tokens+' / '+r.budget_tokens,r.kv_active_blocks_peak,r.scheduler_preemptions,r.rescheduled_tokens,fmt(r.first_p95),fmt(r.second_p95),r.warnings.length]));
}
text('scope',fmt(data.windows.length)+' 个正式窗口 · '+fmt(data.rows.reduce((n,r)=>n+r.sum_requests,0))+' 次模型调用 · 逐组配对，开发与校准单列');
text('gateTitle','原配置验收 · '+data.targets.filter(t=>t.passed).length+' / '+data.targets.length+' 项达到点估计门槛');
grid('goals',['场景','对照','指标','比值','门槛','结果'],data.targets.map(t=>[cases[t.scenario],t.reference,metrics[t.metric],t.ratio==null?t.cohort_sum+' / '+t.reference_sum:fmt(t.ratio,3),t.relation+' '+t.threshold,t.passed?'达到':'<b class="bad">未达到</b>']));
opts('job',Object.keys(jobs).filter(k=>data.rows.some(r=>r.job===k)),jobs,'qwen-main');
el('job').onchange=chooseJob;el('scenario').onchange=chooseCase;el('metric').onchange=el('reference').onchange=paint;chooseJob();
</script></body></html>"""
