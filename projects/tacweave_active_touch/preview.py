"""Plot recorded MuJoCo contacts and displacement, not synthetic camera images."""
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont


def render(report, out):
    episodes = json.loads(report.read_text(encoding="utf-8"))["episodes"]
    pair = sorted((e for e in episodes if e["policy"] == "coverage" and e["shape"] == "cylinder"),
                  key=lambda e: e["mobile"])
    assert len(pair) == 2 and pair[0]["seed"] == pair[1]["seed"]
    im = Image.new("RGB", (1400, 1000), "#ffffff")
    d = ImageDraw.Draw(im)
    ink, gray, teal, rust, line = "#132b40", "#465d70", "#087c72", "#ad5734", "#d4dfe1"

    def label(x,y,s,size=25,color=ink,bold=False,anchor="la"):
        f = ImageFont.truetype("C:/Windows/Fonts/" + ("msyhbd.ttc" if bold else "msyh.ttc"),size)
        d.text((x,y),s,font=f,fill=color,anchor=anchor)

    label(55,37,"Active Touch v0：同一圆柱，两种物体约束",42,bold=True)
    label(55,103,"MuJoCo 实跑记录  |  相同初始条件和覆盖率策略",25,gray)
    top_mm = 15
    for col, episode in enumerate(pair):
        x = 60 + col*680
        label(x,179,"允许移动" if episode["mobile"] else "固定不动",30,teal,True)
        label(x,225,f"{episode['contacts']}/{episode['attempts']} 次有效接触",23,gray)
        box = (x+60,276,x+570,604)
        l,t,r,b = box
        xc,yc=(l+r)/2,(t+b)/2
        d.rectangle(box,outline=line,width=2)
        d.line((xc,t,xc,b),fill=line,width=2)
        d.line((l,yc,r,yc),fill=line,width=2)
        label(l-10,t-4,"Y",20,gray,anchor="ra")
        label(r,b+8,"X",20,gray,anchor="ra")
        label(xc,616,"采到的接触点（俯视）",21,gray,anchor="ma")
        for k,e in enumerate(episode["events"],1):
            if e["hit_xyz_m"] is not None:
                a,c,_=e["hit_xyz_m"]
                u,v=xc+2370*a,yc-2370*c
                d.ellipse((u-8,v-8,u+8,v+8),fill=teal,outline="white",width=2)
                if k in (1,len(episode["events"])):
                    label(u+11,v-16,str(k),17,gray)
        label(x,674,"每次探触后，物体离初始位置的距离",25,bold=True)
        y0,h,w=733,140,r-l
        for tick in (0,5,10,15):
            yy=y0+h*(1-tick/top_mm)
            d.line((l,yy,r,yy),fill=line,width=2)
            label(l-12,yy-9,str(tick),17,gray,anchor="ra")
        label(l-30,y0-30,"mm",16,gray)
        pts=[(l,y0+h)]
        for k,e in enumerate(episode["events"],1):
            mm=e["sim_displacement_m"]*1000
            assert mm<=top_mm
            pts.append((l+k*w/16,y0+h*(1-mm/top_mm)))
        d.line(pts,fill=rust,width=4)
        for u,v in pts:
            d.ellipse((u-4,v-4,u+4,v+4),fill=rust)
        label(l,y0+h+12,"0",17,gray)
        label(r,y0+h+12,"16 次探触",17,gray,anchor="ra")
    label(57,945,"底部位移来自仿真评估真值，不输入策略。上图为触点投影，不是相机图像。",22,gray)
    im.save(out)


if __name__=="__main__":
    render(*(Path(p) for p in sys.argv[1:]))
