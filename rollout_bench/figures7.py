"""Stand-alone, printable charts read the same CSVs as the audit."""
from html import escape
from .archive5 import add
from .audit7 import OUT
from .comparisons7 import read_csv
from .study7 import require

INK = "#183044"
TEXT = "#476274"
GREEN = "#007567"
RED = "#b04426"
PURPLE = "#6053ad"
GRID = "#dbe4e5"


class Sheet:
    def __init__(self, height, title, subtitle):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 {height}" '
                      f'width="1120" height="{height}" role="img" aria-labelledby="title desc">',
                      f'<title id="title">{escape(title)}</title><desc id="desc">{escape(subtitle)}</desc>',
                      '<rect width="100%" height="100%" fill="#fff"/>',
                      '<g font-family="system-ui, Microsoft YaHei, sans-serif" style="font-variant-numeric:tabular-nums">']
        self.text(39,48,title,26,INK,True)
        self.text(40,80,subtitle,16)

    def text(self,x,y,label,size=15,color=TEXT,bold=False,align="start"):
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                          f'font-weight="{650 if bold else 400}" text-anchor="{align}">{escape(label)}</text>')

    def line(self,x,y,x2,y2,color=GRID,width=1):
        self.parts.append(f'<path stroke="{color}" stroke-width="{width}" d="M{x:.2f} {y:.2f}L{x2:.2f} {y2:.2f}"/>')

    def rect(self,x,y,w,h,color,tip):
        self.parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h}" rx="3" '
                          f'fill="{color}"><title>{escape(tip)}</title></rect>')

    def save(self,file):
        add(OUT/file,("\n".join(self.parts+["</g></svg>"])+"\n").encode("utf8"))


def estimates():
    fig = Sheet(775,"第七轮  ·  换一个对照，结论如何变化",
          "各行在相同条件和启动内配对。圆点为四批比值的中位数，线段为双侧 95% 区间，竖线 1 表示与对照相同。")
    rows = [
        ("定长回访  ·  EH","early","long_tool","EH","keep_root6","output_tokens_s"),
        ("定长回访  ·  EH","early","long_tool","EH","affinity","output_tokens_s"),
        ("定长回访  ·  EH","early","long_tool","EH","ER","output_tokens_s"),
        ("按题排列  ·  width7","group","grouped","width7","adaptive","output_tokens_s"),
        ("按题排列  ·  width7","group","grouped","width7","cohort","output_tokens_s"),
        ("按题排列  ·  width7","group","grouped","width7","sorted7","output_tokens_s"),
        ("同步混排  ·  short7","arrival","mixed_c8","short7","span","output_tokens_s"),
        ("自然首轮 P95  ·  EH","early","multi_eos","EH","affinity","first_p95"),
        ("自然回访 P95  ·  EH","early","multi_eos","EH","affinity","second_p95"),
        ("历史未命中率  ·  EH","early","multi_eos","EH","affinity","history_miss"),
        ("64 档 P95  ·  short7","arrival","mixed_c8","short7","span","p95_64"),
        ("全体 P95  ·  short7","arrival","mixed_c8","short7","span","ready_latency_ms_p95")]
    data = {s:read_csv(OUT/s/"effects.csv") for s in sorted({x[1] for x in rows})}
    x = lambda v:356+v*285
    fig.text(239,119,"对照",15,INK,True)
    fig.text(850,119,"中位比      [下界， 上界]",15,INK,True)
    for t in (.25,.50,.75,1,1.25,1.50):
        fig.text(x(t),119,f"{t:.2f}",14,INK,t==1,"middle")
        for a,b in ((161,438),(509,705)):
            fig.line(x(t),a,x(t),b,INK if t==1 else GRID,1.6 if t==1 else 1)
    fig.text(40,149,"输出吞吐   /   越大越好",17,GREEN,True)
    fig.text(40,495,"等待与复用损失   /   越小越好",17,GREEN,True)
    fig.line(40,458,1080,458)
    for i,(name,s,c,a,b,k) in enumerate(rows):
        y = 179+40*i+(67 if i>=7 else 0)
        item, = [t for t in data[s] if (t["case"],t["arm"],t["control"],t["metric"])==(c,a,b,k)]
        require(item["quantity"]=="ratio","undefined ratio")
        m,l,h = [float(item[t]) for t in ("estimate","lo","hi")]
        color = PURPLE if l<=1<=h else GREEN if (m>1)==(i<7) else RED
        fig.text(40,y+5,name,16,INK)
        fig.text(239,y+5,{"affinity":"Affinity","cohort":"Cohort","adaptive":"Adaptive","span":"Span"}.get(b,b))
        fig.line(x(l),y,x(h),y,color,3)
        for e in (l,h):
            fig.line(x(e),y-6,x(e),y+6,color,2)
        fig.parts.append(f'<circle cx="{x(m):.2f}" cy="{y}" r="6" fill="{color}" stroke="#fff" stroke-width="1.3"/>')
        fig.text(850,y+5,f"{m:.3f}",16,color,True)
        fig.text(925,y+5,f"[{l:.3f},  {h:.3f}]",15,INK)
    fig.line(40,720,1080,720)
    fig.text(40,748,"紫色区间包含 1。绿色仅表示区间落在有利一侧，达到预设幅度还需另查门槛。全部异常启动均保留。")
    fig.save("effects.svg")


def schedule():
    fig = Sheet(772,"最短档先完成时，谁留在最后",
        "同步原序的第一个预定启动。每行一条请求，按身份对齐。色条从引擎首次调度延伸至释放，横轴为窗口内步号。")
    calls = read_csv(OUT/"arrival"/"calls.csv")
    rows = [r for r in calls if r["job"]=="arrival-00" and r["case"]=="mixed_c8"]
    palette = {64:GREEN,128:"#407aab",192:PURPLE,256:RED}
    ids = sorted({r["trajectory"] for r in rows})
    require(len(ids)==8,"mixed trajectories")
    for n,budget in enumerate(palette):
        fig.rect(40+140*n,104,20,12,palette[budget],str(budget))
        fig.text(69+140*n,116,f"{budget} token")
    fig.text(1080,116,"零抢占   /   零重调",15,TEXT,False,"end")
    for n,(arm,title) in enumerate((("span","Span"),("short7","固定短档优先"))):
        y0=175+274*n
        data = {r["trajectory"]:r for r in rows if r["strategy"]==arm}
        fig.text(40,y0,title,19,INK,True)
        for tick in (0,64,128,192,256,320):
            x=210+tick*2.55
            fig.line(x,y0+13,x,y0+232)
            fig.text(x,y0-1,str(tick),14,TEXT,False,"middle")
        for j,tid in enumerate(ids):
            r=data[tid]
            a,b,m = [int(r[k]) for k in ("first_step","release_step","budget")]
            y=y0+20+27*j
            fig.text(40,y+13,tid,14)
            fig.text(180,y+13,str(m),14,palette[m],True,"end")
            fig.rect(210+2.55*a,y,(b-a+1)*2.55,16,palette[m],f"{tid}  第 {a} 至 {b} 步")
            fig.text(220+(b+1)*2.55,y+13,str(b),14,INK)
    fig.line(40,708,1080,708)
    fig.text(40,739,"条末数字为从 0 开始的释放步号。256 档从第 0 步移到第 66 步，整批从 256 步延长到 322 步。",16,INK,True)
    fig.save("mixed.svg")


def main():
    estimates()
    schedule()


if __name__=="__main__":
    main()
