"""Deterministic, data-driven SVGs for the repository report."""
from __future__ import annotations

from html import escape
from math import ceil
from .round3_audit import require


class Plot:
    def __init__(self,w,h,title,subtitle):
        self.commands=[
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">',
            f"<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>",
            '<rect width="100%" height="100%" fill="#fff"/>',
            '<g font-family="Inter,Segoe UI,Microsoft YaHei,Noto Sans CJK SC,sans-serif">']
        self.text(30,44,title,27,weight=700)
        self.text(30,79,subtitle,17,color="#4c626d")

    def text(self,x,y,value,size=17,color="#173c4c",weight=400,anchor="start"):
        self.commands.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')

    def line(self,x,y,x2,y2,color,width=1,dash="none"):
        self.commands.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                             f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def point(self,x,y,color):
        self.commands.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6.5" fill="{color}" '
                             'stroke="white" stroke-width="1.5"/>')

    def render(self):
        return ("\n".join(self.commands)+"\n</g></svg>\n").encode("utf-8")


def supplement(effects, targets):
    """Only the independent six-arm contrasts, each against plain Affinity."""
    arms = ("tide", "queue6", "keep_queue6", "root6", "keep_root6")
    panels = (("multi_eos", "first_p95", "首轮 P95", "≤"),
              ("multi_eos", "second_p95", "二轮 P95", "≤"),
              ("multi_eos", "history_miss", "历史未命中率", "≤"),
              ("long_tool", "output_tokens_s", "定长吞吐", "≥"))
    chart = Plot(1200, 695, "独立补测　·　保护历史时，首轮和二轮各等多久",
                 "六次启动分别与同批 Affinity 相除。圆点为中位数，横线为 95% 配对区间。前三图越低越好，定长吞吐越高越好。")
    for i, (case, metric, label, op) in enumerate(panels):
        def match(row):
            return (row["scenario"] == case and row["metric"] == metric
                    and row["reference"] == "affinity")

        checks = [r for r in targets if match(r) and r["strategy"] == "keep_root6"]
        rows = [r for r in effects if match(r)]
        require(len(checks) == 1 and len(rows) == len(arms)
                and {r["strategy"] for r in rows} == set(arms)
                and all(int(r["n"]) == 6 for r in rows), "supplemental figure coverage")
        limit = float(checks[0]["threshold"])
        values = {r["strategy"]: tuple(float(r[k]) for k in ("low", "paired_median", "high"))
                  for r in rows}
        require(all(0 <= a <= b <= c for a, b, c in values.values()), "supplemental interval")
        x0, y0 = 30 + i % 2 * 595, 125 + i // 2 * 270
        hi = max(limit, 1.0, *(v[2] for v in values.values()))
        cap = ceil(hi * 4) / 4
        x = lambda v: x0 + 135 + 235 * v / cap
        chart.text(x0, y0, label, 21, weight=700)
        chart.text(x0+540, y0, f"预设 {op} {limit:.2f}", 16, "#a74b19", 600, "end")
        for tick in (0, cap):
            chart.text(x(tick), y0+31, f"{tick:g}", 14, "#536c76", anchor="middle")
        chart.line(x(1), y0+40, x(1), y0+220, "#7a919a", 1.6)
        chart.line(x(limit), y0+40, x(limit), y0+220, "#d97720", 2.6, "6 4")
        chart.text(x0+403, y0+31, "比值与区间", 15, "#536c76")
        for j, arm in enumerate(arms):
            a, b, c = values[arm]
            y = y0 + 58 + j*36
            color = "#087969" if arm.startswith("keep_") else "#345e94"
            chart.line(x(0), y, x(cap), y, "#dce6e7")
            chart.line(x(a), y, x(c), y, color, 3)
            chart.point(x(b), y, color)
            chart.text(x0, y+5, arm, 16, color, 650)
            chart.text(x0+385, y+5, f"{b:.2f}  [{a:.2f}, {c:.2f}]", 16)
    chart.text(30, 665, "灰线为 Affinity 的 1 倍，橙色虚线为 keep_root6 的门槛。绿色表示打开回收重排。此图不计入主实验 39 项验收。", 16)
    return chart.render()


def throughput(tables):
    cases={"tool_wait":"短工具","long_tool":"长工具","grouped":"按题排列",
           "mixed_c8":"原序混排","stream_front":"长请求先到","stream_tail":"长请求后到",
           "four":"四题交错","random":"随机顺序","fanout":"两题八采样",
           "unseen6":"未见题","mixed_c32":"3B 混排","long_c32":"3B 满上下文",
           "independent_c32":"3B 独立题","shared_c32":"3B 四题","tool_c32":"3B 两轮"}
    rows=[r for r in tables["targets.csv"] if r["metric"]=="output_tokens_s"]
    require(rows and all(r["low"] is not None and r["high"] is not None for r in rows),
            "incomplete intervals")
    upper=max(2.5,ceil(2*max(r["high"] for r in rows))/2)
    bottom=149+len(rows)*42
    plot=Plot(1150,bottom+55,"定长吞吐　·　Tide 相对各项预定对照",
              "圆点为配对中位数，横线为 95% 配对区间，橙色短线为对应门槛。高于 1 表示快于对照。")
    x=lambda v:350+480*v/upper
    for i in range(int(2*upper)+1):
        value=i/2
        plot.text(x(value),120,f"{value:.1f}",15,anchor="middle")
        plot.line(x(value),132,x(value),bottom-16,"#75919d" if value==1 else "#dce6e7",
                  1.6 if value==1 else 1)
    for a,label in ((30,"场景"),(188,"对照"),(870,"比值与区间"),(1080,"批次")):
        plot.text(a,120,label,17,weight=600)
    for i,r in enumerate(rows):
        y=151+i*42
        c="#087969" if r["stable"] else "#3260a0" if r["passed"] else "#a34426"
        plot.text(30,y+6,cases[r["scenario"]])
        plot.text(188,y+6,r["reference"].title())
        goal=x(r["threshold"])
        plot.line(goal,y-13,goal,y+13,"#e68b2d",3)
        plot.line(x(r["low"]),y,x(r["high"]),y,c,4)
        plot.point(x(r["ratio"]),y,c)
        plot.text(870,y+6,f'{r["ratio"]:.2f}  [{r["low"]:.2f}, {r["high"]:.2f}]',17,c,600)
        plot.text(1097,y+6,r["n"],anchor="middle")
    plot.text(30,bottom+21,"绿色为区间也达标，蓝色为仅点估计达标，棕色为点估计未达标。含全部波动批次。",16)
    return plot.render()


def history(tables):
    cols=(("first_p95","首轮 P95",1.5),("history_miss","历史未命中率",.3),
          ("second_p95","二轮 P95",1.))
    lookup={(r["strategy"],r["metric"]):r["paired_median"] for r in tables["guard.csv"]
            if r["scenario"]=="multi_eos" and r["reference"]=="affinity"}
    order=(("affinity","Affinity"),("queue6","提前让位"),("nearest6","保留休眠历史"),
           ("cohort","Cohort"),("tide","Tide"))
    plot=Plot(1150,509,"独立缓存保护实验　·　双轮等待与历史补算",
              "每点为四批自然结束任务相对同批普通 Affinity 的配对中位数。三项均越低越好，橙线为第六轮门槛。")
    plot.point(37,112,"#607e92")
    plot.text(53,118,"原回收次序",16)
    plot.point(214,112,"#007e69")
    plot.text(230,118,"保护可复用前缀",16)
    for i,(_,label) in enumerate(order):
        plot.text(30,202+61*i,label,18,weight=600)
    for j,(metric,title,goal) in enumerate(cols):
        left=184+318*j
        top=max(1.2*goal,1.08*max(lookup[name,metric] for arm,_ in order for name in (arm,"keep_"+arm)))
        x=lambda v:left+215*v/top
        plot.text(left,156,title+"  ≤ "+f"{goal:.2f}",18,weight=600)
        plot.line(x(goal),166,x(goal),469,"#e68b2d",2,"5 5")
        for i,(arm,_) in enumerate(order):
            for offset,(name,color) in enumerate(((arm,"#607e92"),("keep_"+arm,"#007e69"))):
                v=lookup[name,metric]
                y=186+i*61+offset*22
                plot.line(left,y,x(v),y,color,2)
                plot.point(x(v),y,color)
                plot.text(left+278,y+6,f"{v:.2f}",16,color,600,"end")
    plot.text(30,493,"各列刻度独立。对照和保护组使用相同的准入策略、请求数、采样种子与逐轮上限。",16)
    return plot.render()


def timeline(tables, repeat=100):
    """Unpooled example from the first main repeat. Time is window-relative."""
    order = ("affinity", "cohort", "tide")
    rows = [r for r in tables["revisits.csv"] if r["phase"]=="formal" and r["job"]=="core"
            and r["scenario"]=="multi_eos" and r["repeat"]==repeat and r["strategy"] in order]
    ids = sorted({r["trajectory"] for r in rows})
    records = {(r["strategy"],r["trajectory"]):r for r in rows}
    require(len(ids)==8 and len(records)==len(rows)==24, "unpaired timeline")
    end = ceil(max(r["end_s"] for r in rows))
    plot = Plot(1150, 942, f"自然两轮的发出时刻　·　第 {repeat} 批",
                "每行是一条轨迹。各策略的窗口从 0 秒分别开始，按相同题目和采样序号排列。右列为回访补算位置数。")
    colors = ("#cddde1", "#3066a1", "#d9aa43", "#168776")
    for i,title in enumerate(("客户端排队", "首轮调用", "工具等待", "二轮调用")):
        x=36+i*188
        plot.line(x,116,x+30,116,colors[i],12)
        plot.text(x+43,122,title,16)
    plot.text(1100,122,"单位　秒",16,anchor="end")
    def x(t):
        return 155+820*t/end
    for i,arm in enumerate(order):
        top=168+255*i
        plot.text(30,top,arm.title(),20,weight=700)
        plot.text(1103,top,"补算",16,anchor="end")
        for t in range(0,end+1, max(1,ceil(end/11))):
            plot.text(x(t),top,t,15,anchor="middle")
            plot.line(x(t),top+10,x(t),top+216,"#dce6e7")
        for j,tr in enumerate(ids):
            r=records[arm,tr]
            y=top+28+j*25
            label=f"题 {j//2+1}  ·  {chr(65+j%2)}"
            plot.text(30,y+5,label,15)
            plot.text(1103,y+5,r["refill"],16,anchor="end")
            cuts=(0,r["first_s"],r["first_end_s"],r["ready_s"],r["second_s"],r["end_s"])
            require(all(a<=b+1e-6 for a,b in zip(cuts,cuts[1:])), "reversed client interval")
            for a,b,c in zip(cuts,cuts[1:],(0,1,2,0,3)):
                if b>a:
                    plot.line(x(a),y,x(b),y,colors[c],13)
    plot.text(30,922,"图中为同一批的实际调用，工具等待为 250 毫秒。各自首答可能不同，整批统计见正文。",16)
    return plot.render()
