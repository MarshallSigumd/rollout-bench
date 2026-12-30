"""Static figures for the written report. Every dot is one independent service."""
from statistics import median
from html import escape
from .contrasts8 import family, read_csv, loads
from .audit8 import OUT
from .archive5 import add

INK = "#143747"
SUB = "#496472"
BLUE = "#216a98"
TEAL = "#08786b"
RED = "#b64f22"
LIGHT = "#dbe6e7"


class Plot:
    def __init__(self,h,title,text):
        self.items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{h}" viewBox="0 0 1120 {h}">',
                      f'<title>{escape(title)}</title><desc>{escape(text)}</desc>',
                      '<rect width="100%" height="100%" fill="#f6f8f7"/>',
                      '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
        self.text(36,39,"ROLLOUTBENCH   /   08     +     QWEN 0.5B",14,TEAL,700)
        self.text(36,82,title,29,INK,700)
        self.text(36,114,text,16,SUB)

    def text(self,x,y,label,size=16,fill=INK,weight=400,anchor="start"):
        self.items.append(f'<text x="{x}" y="{y}" fill="{fill}" font-weight="{weight}" '
                          f'font-size="{size}" text-anchor="{anchor}">{escape(str(label))}</text>')

    def bar(self,x,y,w,h,color,r=0):
        self.items.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{color}"/>')

    def dot(self,x,y,r,c):
        self.items.append(f'<circle cx="{x:.2f}" cy="{y}" r="{r}" stroke="white" stroke-width="1" fill="{c}"/>')

    def save(self,path):
        add(path,("\n".join(self.items)+"\n</g></svg>\n").encode("utf8"))


def main(dest=OUT):
    data = loads("dev")
    rows = [w for w in data if family(w["case"])=="fixed"]
    fig = Plot(748,"第四条更早执行，整窗仍比简单对照长",
               "原 250 ms 条件　·　每臂 4 次启动　·　每窗 16 次调用、2,048 个输出位置　·　圆点为各次实测，数字为中位数")
    fig.bar(28,137,1064,505,"#ffffff",10)
    for x,name in [(48,"策略"),(176,"第四与第三条起步间隔 G"),(498,"整窗总步数"),(936,"补算位置")]:
        fig.text(x,175,name,16,INK,700)
    for x,w,cap in [(180,220,200),(505,275,1100)]:
        for n in (0,cap//2,cap):
            a = x+w*n/cap
            fig.bar(a,210,1,413,LIGHT)
            fig.text(a,204,n,13,SUB,400,"middle")
    for i,a in enumerate(("D16","S16","D18","S18","V","V18","hard","affinity")):
        y = 239+i*51
        v = [row for row in rows if row["strategy"]==a]
        color = RED if a.startswith("D") else BLUE if a.startswith("S") else TEAL
        fig.text(48,y+5,"Affinity" if a=="affinity" else a,18,color,700)
        for x,w,cap,k in [(180,220,200,"G"),(505,275,1100,"steps")]:
            values = [int(z[k]) for z in v]
            mid = median(values)
            fig.bar(x,y-3,w*mid/cap,6,LIGHT,3)
            for j,value in enumerate(values):
                fig.dot(x+w*value/cap,y+(-12,-4,4,12)[j],4.5,color)
            fig.text(x+w+65,y+5,f"{mid:g}",17,color,700,"end")
        fig.text(1030,y+5,f"{median(int(z['refill']) for z in v):g}",17,INK,700,"end")
    fig.text(40,684,"G 按真实首次执行步排序，允许并列。补算为未命中的历史输入位置，不含抢占后的重调。",16,SUB)
    fig.text(40,717,"S 与 D 是机制对照。判断工程价值时，同时参考自然排序 V、固定额度 V18、只验硬价 hard 和系统基准 Affinity。",16,SUB)
    fig.save(dest/"dispatch.svg")

    rows = read_csv(OUT/"summary"/"dev-paths.csv")
    fig = Plot(812,"相同起步间隔并不保证相同完成步数",
               "固定 250 ms　·　同一启动内对照 V 与 V18　·　每个彩色区间按实际首次起步和末步切分，横轴为调度步")
    cols = [("to_first","首条之前","#a3bcc3"),("first_to_second","首至二","#417892"),
            ("second_to_third","二至三","#265069"),("G","三至四","#d06432"),
            ("fourth_to_last","四至末","#098375"),("after_last","末条以后","#9ccfbe")]
    for i,(_,s,col) in enumerate(cols):
        fig.bar(42+170*i,147,20,16,col,2)
        fig.text(70+170*i,161,s,15)
    for i in range(6):
        x = 172+143*i
        fig.bar(x,208,1,484,LIGHT)
        fig.text(x,200,200*i,14,SUB,400,"middle")
    for j in range(4):
        for i,a in enumerate(("V","V18")):
            z, = [r for r in rows if r["arm"]==a and r["case"]=="fixed"+str(j)]
            y = 242+j*120+45*i
            fig.text(38,y+5,f"{j+1:02d}    {a}",17,INK,700)
            x = 172
            for k,s,col in cols:
                w = .715*int(z[k])
                fig.bar(x,y-14,w,28,col)
                if w>41:
                    fig.text(x+w/2,y+5,z[k],14,INK if k in ("to_first","after_last") else "white",700,"middle")
                x += w
            fig.text(1072,y+5,z["steps"]+" 步",17,INK,700,"end")
    fig.text(38,746,"每行六段之和等于该窗口的完整步数。橙色为 G，少于显示宽度的段保留实际比例。",16,SUB)
    fig.text(38,779,"两臂分别真实闭环，工具时钟和首答可能不同。各段差异描述全窗路径，不能单独归因于某一次改选。",16,SUB)
    fig.save(dest/"segments.svg")


if __name__=="__main__":
    main()
