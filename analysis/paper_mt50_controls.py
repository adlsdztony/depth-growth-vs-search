"""Fixed-graph timing and matched activation contrasts, at native page width."""
import json
from decimal import Decimal, ROUND_HALF_UP
from paper_figures import D, plt, tidy, label, save, ink, gray, pale, teal, grayblue

d = json.loads((D/'mt50_controls_aggregate.json').read_text())
def r1(x):
    return str(Decimal(str(x)).quantize(Decimal('.1'), rounding=ROUND_HALF_UP))

def render():
    fig = plt.figure(figsize=(5.5, 2.78))
    label(fig, .018, .957, 'A   Five schedules, one final actor')
    label(fig, .610, .957, 'B   Does 4M/6M replicate?')
    fig.text(.018, .887, 'Two matched comparisons per schedule', va='top', size=7.1, color=gray)
    fig.text(.610, .887, 'Wins against both blocks from the start', va='top', size=7.1, color=gray)
    A = fig.add_axes([.26,.202,.27,.58]); tidy(A)
    A.spines['left'].set_visible(False)
    A.set(xlim=(64.5,72.6),ylim=(-.54,4.53),yticks=[],xticks=[65,67,69,71])
    A.tick_params(axis='x',pad=3); A.set_axisbelow(True); A.grid(axis='x',color=pale,lw=.44)
    A.set_xlabel('Held-out success (%)',labelpad=4)
    for y, row in zip(range(4,-1,-1), d['grid']):
        name = row['schedule']; x = row['mean_pct']
        col = teal if name == 'At 4M and 6M' else grayblue
        yf = fig.transFigure.inverted().transform(A.transData.transform((0,y)))[1]
        fig.text(.018, yf, name, va='center', size=7.4, color=col, weight='semibold' if col==teal else 'normal')
        A.plot([65,x],[y,y],color=col,lw=.9)
        A.plot(x,y,marker='o' if col==teal else 's',ms=4.1,color=col)
        A.annotate(r1(x),(x,y),xytext=(4.5,0), textcoords='offset points',va='center',size=7.35,color=col,
                   weight='semibold' if col==teal else 'normal')
    fig.add_artist(plt.Line2D([.56,.56],[.18,.966],transform=fig.transFigure,color=pale,lw=.65))
    r=d['timing_cohorts']
    for y,k,name in [(.795,'exploratory','Exploratory grid'),(.705,'locked','Locked follow-up')]:
        color=teal if k=='exploratory' else grayblue
        fig.text(.610,y,name,size=7.25,color=color,va='center')
        x=r[k]
        fig.text(.967,y,f"{x['wins']} of {x['n']} wins",size=7.8,color=color,va='center',ha='right',weight='semibold')
    fig.add_artist(plt.Line2D([.61,.965],[.641,.641],transform=fig.transFigure,color=pale,lw=.62))
    label(fig,.610,.594,'C   Matched activation tests')
    fig.text(.610,.517,'Two wins in each two-comparison test',size=7.1,color=gray,va='top')
    B=fig.add_axes([.627,.202,.327,.263]);tidy(B)
    B.spines['left'].set_visible(False)
    B.set(xlim=(-.42,7.4),ylim=(-.2,1.92),yticks=[],xticks=[0,2,4,6])
    B.axvline(0,color='#8F9FA4',lw=.7,zorder=1)
    B.set_axisbelow(True); B.grid(axis='x',color=pale,lw=.44)
    B.set_xlabel('Mean gain (percentage points)',labelpad=4)
    for (key,name),y,mark in zip([('relu_vs_linear','ReLU vs. linear'),('relu_vs_silu','ReLU vs. SiLU')],[1.32,.38],['s','o']):
        row=d['effects'][key]; x=row['mean_pp']; col=grayblue if mark=='s' else teal
        B.text(.10,y+.24,name,va='bottom',size=7.05,color=ink)
        B.plot([0,x],[y,y],color=col,lw=1)
        B.plot(x,y,mark,color=col,ms=4.6)
        B.annotate('+'+r1(x),(x,y),xytext=(4,0),textcoords='offset points',va='center',size=7.5,color=col,weight='semibold')
    save(fig,'redesign_mt50_controls')
