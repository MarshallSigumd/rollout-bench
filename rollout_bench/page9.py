"""Standalone experiment explorer. No network dependencies or model invocation."""
import json


def page(rows,summary,result):
    rows = [{k:r[k] for k in ("window","actual_refill","mode","floor","proof")} for r in rows]
    outcomes = result["finished"]
    body = '''<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RolloutBench · 第九轮 · 节省与转移</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f1;color:#142f3d;font:15px/1.65 "Microsoft YaHei","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1190px;padding:32px;margin:auto}header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #c8d5d1;padding:6px 0 16px}
header strong{letter-spacing:1.8px;font-size:13px}nav{display:flex;gap:18px;flex-wrap:wrap}a{color:#086555;text-decoration-thickness:1px;text-underline-offset:4px}
h1{font-size:clamp(29px,4vw,44px);letter-spacing:-1px;line-height:1.22;margin:19px 0 12px}h2{margin:0 0 8px;font-size:20px}p{margin:6px 0 14px}small,.hint{color:#536974;font-size:13px}.intro{max-width:770px}
.alert{font-weight:bold;color:#8e3b22;border-left:4px solid #cc6137;background:#fae9dc;padding:12px 17px;margin:22px 0}
.grid{display:grid;grid-template-columns:1.7fr 1fr;gap:16px;margin-top:16px}.card{padding:22px;border:1px solid #d7e0db;border-radius:12px;background:#fff;min-width:0}
#pick{margin-top:20px}.tags{display:flex;flex-wrap:wrap;gap:9px;margin:12px 0 20px}button,select{border-radius:7px;padding:8px 12px;border:1px solid #afc7c0;background:white;color:#142f3d;font:inherit;cursor:pointer}
button[aria-pressed=true],button:hover{background:#143949;color:white;border-color:#143949}select{max-width:100%;width:100%;margin-top:5px}label{color:#435f69;font-size:14px}.choose{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;border-top:1px solid #dce4e1;margin-top:16px;padding-top:14px}
.kpis span{font-size:13px;color:#566d73}.kpis strong{display:block;font-size:28px;line-height:1.25}.gain{color:#026d57}.cost{color:#ae4825}
.wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}td,th{text-align:right;border-bottom:1px solid #e5ebe8;padding:8px}
td:first-child,th:first-child{text-align:left;padding-left:1px}th{color:#50636a;font-size:13px;font-weight:500}
.scale{min-width:112px;width:36%}.line{display:block;position:relative;width:100%;height:17px;background:linear-gradient(to right,transparent 49.7%,#adbebd 49.7%,#adbebd 50.3%,transparent 50.3%)}.bar{position:absolute;top:2px;bottom:2px;border-radius:2px}.bar.plus{background:#087e69}.bar.minus{background:#d86d43}
.path{list-style:none;padding:0;margin:18px 0}.path li{border-left:2px solid #c4d5d1;padding:0 0 18px 15px;position:relative}.path li:before{content:"";width:9px;height:9px;border-radius:50%;background:#087e69;position:absolute;left:-5.5px;top:8px}.path b{display:block}
#status{display:block;margin:15px 0 0;background:#edf5f2;padding:10px 14px;border-radius:6px}#proof{overflow-wrap:anywhere}.summary{margin-top:16px}footer{font-size:13px;margin:18px 0;color:#50636a}
@media(max-width:820px){main{padding:14px}.grid,.choose{grid-template-columns:1fr}header{align-items:flex-start;flex-direction:column;gap:10px}.card{padding:14px}.kpis strong{font-size:23px}nav{gap:12px}.tags{gap:6px}button{font-size:13px}}
</style></head><body><main>
<header><strong>ROLLOUTBENCH　/　09</strong><nav><a href="status.md">阶段记录</a><a href="analysis/paired.csv">逐窗数据</a><a href="analysis/savings.svg">静态图</a><a href="../../docs/round9.md">中文报告</a></nav></header>
<h1>节省的计算，转给了谁？</h1>
<p class="intro">锁定同一窗口的分配顺序、释放时点和生成内容，改变零引用块的回收顺序。比较八条回访各自要补算多少历史位置，每块最多包含 16 个位置。</p>
<div class="alert">本轮仅完成 3 个 GPU 参照窗，第二次冷校准在预热前中止。以下使用第八轮的 80 个原始窗作离线回放，不能推算实测提速。</div>
<section class="card" id="pick">
<h2>选择一条真实轨迹</h2>
<div class="tags" id="quick"></div>
<div class="choose"><label>历史窗口<select id="window"></select></label><label>在相同轨迹上切换回收方式<select id="mode"></select></label></div>
<p id="status"></p></section>
<div class="grid"><section class="card" aria-live="polite"><h2>回访的补算差</h2>
<div class="hint">每行对应一条真实回访。条形向右代表节省，向左代表多补算。</div>
<div class="kpis" id="totals"></div><div class="wrap"><table><thead><tr><th>身份</th><th>切换前</th><th>切换后</th><th class="scale">多补　│　节省</th><th>净省</th></tr></thead><tbody id="people"></tbody></table></div>
<small id="lim"></small></section>
<aside class="card"><h2>追踪同一代物理块</h2><div id="proof"></div>
<small>位置写作“步号 / 步内序号”，均从 0 计。槽号按该窗首次分配顺序重建，不可跨窗对齐。连续命中还取决于此前每一块。</small></aside></div>
<section class="card summary"><h2>等待改变后，哪一种顺序更省？</h2>
<p class="hint">每格取四次启动的中位数。末列先在同窗算原回收减去历史保护，再取中位。各列均固定历史时序。</p>
<div class="wrap"><table><thead><tr><th>轨迹来源</th><th>原回收</th><th>历史保护</th><th>稳定分区</th><th>深度优先</th><th>乐观下界</th><th>净省中位</th></tr></thead><tbody id="summary"></tbody></table></div></section>
<section class="card summary"><h2>本轮单卡参照实测</h2><p id="cal"></p>
<small>中参照的分母按三个窗口的时间中点插值。逐进程显存缺报。第一轮完整服务只能用于检查采集路径。第二次服务在核对进程归属时中止，缺失观察无法补证。</small></section>
<footer>数据嵌入本页，可离线使用。<a href="offline/recovery/README.md">复算口径</a> · <a href="analysis/by-identity.csv">下载逐身份表</a> · <a href="analysis/calibration.csv">下载参照表</a></footer>
</main><script>
const all=__RECORDS__, summary=__SUMMARY__, service=__SERVICE__
const id=k=>document.getElementById(k)
const names={off:"原回收",original:"历史保护",stable:"稳定分区",depth:"浅层优先",time:"时间优先",reprice:"取槽前重排",hold:"保留至触碰",mark:"重排加等待标记",hold_mark:"保留至触碰加标记",release_mark:"原保护加标记"}
const num=v=>v.toLocaleString("zh-CN"), pos=a=>a.join(" / "), val=x=>(x>0?"+":"")+x
const choose=id("window"),mode=id("mode")
for(const row of all) choose.add(new Option(row.window,row.window))
let examples=[["810 固定 · 代价转移","810-fixed0-affinity","original_vs_off"],["810 固定 · 实际命中","810-fixed0-hard","original_vs_off"],["813 固定 · 总量持平","813-fixed3-hard","stable_vs_original"],["811 轮换 · 稳定分区","811-rotate1-hard","stable_vs_original"]]
function selectWindow(wanted){
 const item=all.find(x=>x.window===choose.value)
 mode.replaceChildren()
 for (const [k,v] of Object.entries(item.proof)) if(v.by_identity)
   mode.add(new Option(names[v.baseline]+" → "+names[v.variant],k))
 mode.value=Object.hasOwn(item.proof,wanted)?wanted:"original_vs_off"
 render()
}
function render(){
 const item=all.find(x=>x.window===choose.value), q=item.proof[mode.value]
 const marked=mode.value.includes("mark")
 id("status").textContent="旧窗实测用"+names[item.mode]+"，补算 "+num(item.actual_refill)+" 个位置。"+(item.floor===null?"多副本长工具窗，未套用区间界。":"同轨迹乐观下界为 "+num(item.floor)+"。")+(marked?" 等待者来自事后名单，无法证明当时可见。":"")
 for(let i=0;i<examples.length;i++) id("quick").children[i].setAttribute("aria-pressed",String(choose.value===examples[i][1]&&mode.value===examples[i][2]))
 id("totals").innerHTML=[["救回",q.saved,"gain"],["转给其他回访",q.transferred,"cost"],["整窗净省",q.net_saved,q.net_saved<0?"cost":""]].map(([a,b,c])=>'<div><span>'+a+'</span><strong class="'+c+'">'+num(b)+'</strong></div>').join("")
 const max=Math.max(16,...q.by_identity.map(x=>Math.abs(x.saved)))
 id("people").innerHTML=q.by_identity.map(p=>{
  const width=Math.abs(p.saved)*50/max,left=p.saved<0?50-width:50
  return '<tr><td>'+p.identity+'</td><td>'+p.before+'</td><td>'+p.after+'</td><td class="scale"><span class="line"><span class="bar '+(p.saved>=0?"plus":"minus")+'" style="left:'+left+'%;width:'+width+'%"></span></span></td><td class="'+(p.saved>=0?"gain":"cost")+'">'+val(p.saved)+'</td></tr>'
 }).join("")
 id("lim").textContent="左右各 "+max+" 个位置。单人最多多补 "+q.worst_cost+"。有 "+q.changed_width_steps+" 步的计算量发生变化。"
 let h=q.links?.[0]
 if (h) {
  let parts=[[pos(q.first_queue.at),"空闲队列的顺序首次不同"],[pos(q.first_victims.at),"被覆盖的有效版本集合首次不同"],[pos(h.overwritten_at),"关保护时覆盖槽 "+h.slot_version[0]+" 的第 "+h.slot_version[1]+" 代"],[pos(h.at),h.identity+" 的连续命中由 "+h.baseline_hits+" 增至 "+h.variant_hits+" 块，少补 "+h.local_saving+" 个位置"]]
  id("proof").innerHTML='<p class="hint">展示首条能追到后续连续命中的证据。只对应这一条回访。</p><ol class="path">'+parts.map(([t,s])=>'<li><b>'+t+'</b>'+s+'</li>').join("")+'</ol>'
 } else {
  id("proof").innerHTML='<p>当前对照的实际取槽集合'+(q.different_set?'有变化':'相同')+'，取走的版本集合'+(q.different_versions?'有变化。':'相同。')+'</p><p>本项用于离线敏感性分析。请选择“原回收 → 历史保护”查看该窗可追溯的版本链。</p>'
 }
}
for(const [label,name,key] of examples){const btn=document.createElement("button");btn.textContent=label;btn.onclick=()=>{choose.value=name;selectWindow(key)};id("quick").appendChild(btn)}
choose.onchange=()=>selectWindow(mode.value);mode.onchange=render
choose.value=examples[0][1];selectWindow(examples[0][2])
id("summary").innerHTML=summary.map(r=>'<tr><td>'+(r.condition==="fixed"?"固定":"轮换")+" · "+r.arm+'</td>'+["off","original","stable","depth","floor","net"].map(k=>'<td>'+num(r[k])+'</td>').join("")+'</tr>').join("")
id("cal").textContent="首、中、尾吞吐分别为 "+service.ref.map(x=>x.toFixed(2)).join("、")+" token/s。首尾漂移 "+(100*service.drift).toFixed(3)+"%，中段漂移 "+(100*service.mid).toFixed(5)+"%。"
</script></body></html>'''
    for k,v in (("RECORDS",rows),("SUMMARY",summary),("SERVICE",outcomes)):
        body = body.replace("__"+k+"__",json.dumps(v,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c"))
    return body
