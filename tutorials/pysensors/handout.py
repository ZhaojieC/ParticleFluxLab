"""Rebuild the lesson PDF from the archived comparison plot. No new data."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.backends.backend_pdf import PdfPages
mpl.rcParams.update({"pdf.fonttype":42, "font.family":"DejaVu Sans"})
navy, teal, orange, grey = "#17334A","#006F66","#AD3B1F","#446173"

def page(num, title, sub):
    global fig, ax
    fig = plt.figure(figsize=(8.5,11))
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,612),ylim=(792,0))
    ax.axis("off")
    t(43,38,"PARTICLEFLUXLAB     /     MEASUREMENT LAB",9,teal,True)
    t(569,38,f"{num}   /   2",9,teal,True,"right")
    t(43,78,title,22,navy,True)
    t(43,104,sub,11,grey)
    ax.plot([43,569],[744,744],color="#c6d6df",lw=.7)
    t(43,763,"PySensors SSPOR   •   Known exchange rates   •   Synthetic states",9,grey)
    t(569,763,"ParticleFluxLab",9,teal,True,"right")

def t(x,y,s,size=11,c=navy,b=False,ha="left"):
    ax.text(x,y,s,ha=ha,va="baseline",fontsize=size,color=c,weight="bold" if b else "normal")
def txt(y,s):
    for j,line in enumerate(s.split("|")):t(43,y+j*15,line,10.6)
def box(y,h):
    ax.add_patch(Rectangle((42,y),528,h,facecolor="#eaf5f4",edgecolor="none"))
def end():
    fig.canvas.draw()
    for a in ax.texts:
        p = a.get_window_extent().transformed(ax.transData.inverted())
        if p.xmin<30 or p.xmax>582: raise ValueError(a.get_text())
    pdf.savefig(fig)
    plt.close(fig)

with PdfPages("LESSON.pdf",metadata={"CreationDate":None,"Title":"Two sensors, two decisions"}) as pdf:
    page(1,"Where would you put two sensors?","Choose a pair for the whole chain. Would you pick the same pair for one edge?")
    box(127,164)
    t(60,149,"A    Five sites with sealed ends",11,teal,True)
    x=[98,202,306,410,514]
    for j in range(4):
        color=orange if j==1 else grey
        ax.annotate("",xy=(x[j+1]-20,190),xytext=(x[j]+20,190),
                    arrowprops=dict(arrowstyle="->",color=color,lw=2.2))
    for j,u in enumerate(x):
        ax.add_patch(Circle((u,190),17,color=orange if j in (1,2) else navy))
        t(u,194,str(j+1),12,"white",True,"center")
        t(u,233,str([1,2,1,1,0][j]),13,navy,True,"center")
    t(306,260,"Initial concentrations in mM",10,grey,False,"center")
    t(306,279,"Arrows define positive flow. The orange edge is the target.",10,orange,False,"center")
    t(43,322,"1    Do one time step by hand",14,teal,True)
    txt(344,"Each site has unit capacity. A concentration difference drives exchange at a known|rate of 1 per second. The signed flux per unit capacity is positive to the right.|No solute crosses the ends. Update all sites together over 0.2 seconds.")
    t(65,410,r"$q_i=k(c_i-c_{i+1}),\quad q_0=q_5=0,\quad c_i^+=c_i+0.2\,\mathrm{s}\,(q_{i-1}-q_i)$",14)
    txt(438,"Before the step the four signed fluxes are −1, 1, 0 and 1 mM/s. Site 2 loses solute|to both neighbors, so its concentration falls from 2 to 1.6 mM. Find the new value|at site 3. Then compute the new flux from 2 to 3. Check that the sum stays at 5.")
    t(43,508,"2    Freeze a rule before seeing the test states",14,teal,True)
    txt(531,"Start with five separate pulses, one per site. Each starts at 1.4 mM on one site and|0.9 elsewhere. After one step subtract the known mean of 1 mM. Keep the first two|singular vectors across sites. PySensors uses pivoted QR to select two rows of this|basis. Compare that choice with sites 2 and 4 and with all ten pairs.")
    txt(609,"For every pair, solve for the two mode amplitudes from the two measured deviations.|Rebuild all five concentrations and add back the mean. Compare this estimate with|the simulated field. For the other score, compare only the signed flux on edge 2 to 3.")
    box(663,65)
    t(56,685,"Check your arithmetic",11,teal,True)
    t(56,706,"The new field is (1.2, 1.6, 1.2, 0.8, 0.2) mM. The new target flux is 0.4 mM/s.",10.4)
    end()
    page(2,"The best pair depends on the score","Run python lesson.py after setup. Compare rows within each panel.")
    plot=fig.add_axes([.049,.496,.902,.35])
    plot.imshow(plt.imread(Path("data/two/errors.png")))
    plot.axis("off")
    txt(415,"Each row gives two site labels. QR and the development field rule choose 1 and 5.|The development flux rule and direct endpoint rule both choose 2 and 3. Fixed uses|2 and 4. In 14 of 45 comparisons the two errors order the layouts differently.")
    txt(474,"Each score is a root mean square error over 64 new starts and four equally likely|sensor error patterns (±0.01 mM on each site). Panel A also averages squared errors|over five sites. Panel B uses mM/s. Only 64 starts are independent.")
    t(43,537,"3    Change just the noise",14,teal,True)
    txt(558,"Try python lesson.py --noise 0. Can two exact readings give a perfect flux and still|miss the field? The sampled pair 2 and 3 has zero flux error but field RMSE 0.1200 mM.|At noise magnitude a, the two endpoint errors subtract. The four flux errors are|0, 2a, −2a and 0 times the exchange rate. Their RMS is √2 times a at unit rate.")
    box(626,103)
    t(56,648,"What breaks?",11,orange,True)
    t(56,667,"Try python lesson.py --budget 1. One reading leaves two amplitudes underdetermined.",10)
    t(56,684,"Even two readings can give negative concentrations for pairs 1,4 and 2,5. Conserving",10)
    t(56,701,"the sum does not guarantee a physical field. These examples assume known rates.",10)
    t(56,718,"For a follow-up with blocked sites, see the post hoc exercise in ACCESS.md.",10)
    end()
