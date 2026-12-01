"""Figure implementations for build_submission.py. Aggregate-only exports.
Figures have native NeurIPS text width: 5.5 inches. Type is embedded vector text.
"""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import json,csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,Rectangle,Circle
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import blended_transform_factory
D = Path(__file__).resolve().parents[1] / 'results' / 'paper'
O = None
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.linewidth':.52,'pdf.fonttype':42,'mathtext.fontset':'dejavusans','axes.unicode_minus':True,'text.color':'#17262F','axes.labelcolor':'#243741','xtick.color':'#42535B','ytick.color':'#42535B','axes.edgecolor':'#99A6AB','hatch.linewidth':.6})
ink='#17262F'; gray='#4D616B'; pale='#D8E0E1'; teal='#006B60'; orange='#9C4A12'; grayblue='#405B78'
style={'Delayed growth':(teal,'-', 'o','Growth'), 'Fixed depth 2':(grayblue,(0,(4,2.25)),'s','Fixed depth 2'), 'Paid depth search':(orange,(0,(1.3,1.8)),'^','Paid search')}
def save(fig,basename):
    fig.savefig(O/(basename+'.pdf'),facecolor='white',metadata={'Creator':'When to Grow figure sources','CreationDate':None,'ModDate':None});plt.close(fig)
def tidy(ax):
    ax.spines[['right','top']].set_visible(False);ax.tick_params(length=2.5,width=.5,labelsize=7.3,pad=3)
def label(f,x,y,t): f.text(x,y,t,fontsize=8.8,weight='bold',va='top')
rows=list(csv.DictReader((D/'aggregate_learning_curves.csv').open())); m=json.loads((D/'aggregate_learning_curves_metadata.json').read_text())
assert {r['independent_training_runs'] for r in rows}=={'2'}
def rnd(v): return Decimal(str(v)).quantize(Decimal('.1'),rounding=ROUND_HALF_UP)
def results():
    f=plt.figure(figsize=(5.5,2.45));ax=f.add_axes([.085,.235,.56,.59]);p=f.add_axes([.725,.235,.252,.59])
    label(f,.02,.985,'A   During training');label(f,.699,.985,'B   Held-out evaluation')
    f.text(.02,.905,'Online MT50 success (%)',size=7.6,color=gray,va='top');f.text(.699,.905,'Budget: 1.036 PFLOPs',size=7.6,color=gray,va='top')
    tidy(ax);ax.set_xlim(.286,1.055);ax.set_ylim(6,73);ax.set_yticks([10,30,50,70]);ax.set_xticks([.30,.50,.75,1.00],['0.30','0.50','0.75','1.00']);ax.grid(axis='y',color=pale,lw=.5);ax.set_axisbelow(True);ax.set_xlabel('Charged compute (PFLOPs)')
    scores={}
    for i,n in enumerate(style):
        c,ls,marker,_=style[n];r=[v for v in rows if v['strategy']==n and v['stream']=='online_train'];end,=[v for v in rows if v['strategy']==n and v['stream']=='heldout_final']
        x=[float(v['charged_pf']) for v in r];y=[float(v['mean_success_pct']) for v in r];scores[n]=float(end['mean_success_pct'])
        ax.plot(x,y,ls=ls,color=c,lw=1.65 if i==0 else 1.35,zorder=3+i*.2);ax.plot(x[-1],y[-1],marker,color=c,ms=3.8,mec='white',mew=.4,zorder=5)
    def annotate(x,y,t,xytext,c):
        ax.scatter([x],[y],s=17,marker='o',fc='white',ec=c,lw=.9,zorder=6)
        ax.annotate(t,(x,y),xytext=xytext,textcoords='data',fontsize=7.1,color=c,ha='left',va='bottom',arrowprops=dict(arrowstyle='-',color=c,lw=.65,shrinkA=2,shrinkB=3),zorder=7)
    annotate(m['growth_inserted_after_pf'],44.6,'Insert block',(.345,57),teal); annotate(m['paid_search_usable_after_pf'],12.05,'Select depth',(.393,9),orange)
    tidy(p);p.set_xlim(49,72);p.set_ylim(-.50,3.57);p.set_xticks([50,60,70]);p.set_xlabel('Success (%)');p.spines['left'].set_visible(False);p.set_yticks([])
    for j,n in enumerate(['Delayed growth','Static block','Fixed depth 2','Paid depth search']):
        only=n=='Static block'
        c,ls,marker,short=('#505661','-','D','Same block from start') if only else style[n];y=3-j;x=json.loads((D/'static_residual_aggregate.json').read_text())['mean_success_pct'] if only else scores[n]
        p.plot([50,70],[y,y],color=pale,lw=.7,zorder=1);p.plot(x,y,marker,color=c,ms=4.9,mfc='white' if only else c,zorder=3)
        if not only: p.plot([45.9,48.05],[y+.355,y+.355],ls=ls,color=c,lw=1.65,clip_on=False)
        p.text(49.7,y+.245,short,size=7.6,color=c,va='bottom',weight='semibold',clip_on=False);p.annotate(str(rnd(x)),(x,y),xytext=(5,0),textcoords='offset points',va='center',size=7.8,color=c,weight='bold',bbox={'boxstyle':'square,pad=.06','facecolor':'white','edgecolor':'none'})
    save(f,'redesign_main_result')
def method():
    f=plt.figure(figsize=(5.5,2.55));ax=f.add_axes([0,0,1,1]);ax.set_xlim(0,5.5);ax.set_ylim(0,2.55);ax.set_aspect('equal');ax.axis('off')
    def tx(x,y,s,**kw):ax.text(x,y,s,**dict({'va':'center','ha':'left','size':7.5,'color':ink}|kw))
    def ln(x1,y1,x2,y2,c=gray,w=1.2,**kw):ax.plot([x1,x2],[y1,y2],color=c,lw=w,**kw)
    def arrow(x1,y1,x2,y2,c=gray):ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=6.5,lw=.9,color=c,shrinkA=0,shrinkB=0))
    def box(x,y,w,h,s):ax.add_patch(Rectangle((x,y-h/2),w,h,fc='white',ec=teal,lw=.85));tx(x+w/2,y,s,ha='center',size=7.8,color=teal)
    tx(.04,2.43,'A   Insert a residual without changing the policy',weight='bold',size=8.8)
    tx(.09,1.94,r'$h$',size=11);ln(.24,1.94,.52,1.94);arrow(.52,1.94,2.80,1.94);ax.add_patch(Circle((.52,1.94),.025,fc=ink,ec='none'))
    ln(.52,1.94,.52,1.61,teal,.9);arrow(.52,1.61,.72,1.61,teal);box(.72,1.61,.35,.22,r'$D$');arrow(1.07,1.61,1.26,1.61,teal);box(1.26,1.61,.48,.22,'ReLU');arrow(1.74,1.61,1.93,1.61,teal);box(1.93,1.61,.61,.22,r'$U=0$');ln(2.54,1.61,2.9,1.61,teal,.9);arrow(2.9,1.61,2.9,1.84,teal)
    ax.add_patch(Circle((2.9,1.94),.082,fc='white',ec=gray,lw=.8));tx(2.9,1.941,'+',ha='center',size=8.4);arrow(2.99,1.94,3.30,1.94);tx(3.35,1.94,'Action head',size=8,weight='semibold');tx(.68,2.045,'Identity path',size=7,color=gray)
    tx(3.35,1.64,'Actor, critic and existing Adam\nstate carry forward.',size=7.2,linespacing=1.2)
    ln(.045,1.398,5.46,1.398,pale,.65);tx(.04,1.251,'B   Spend the same training budget',weight='bold',size=8.8)
    # Each stacked row is scaled to total charged FLOPs. Segments of the search
    # prefix partition *cost*, not wall-clock order; the pilots can run in parallel.
    start,end=.84,5.40;cap=1.035571325;scale=(end-start)/cap
    def bar(x,y,v,color,h=.118,hatch=None,ec='none'):
        ax.add_patch(Rectangle((start+x*scale,y-h/2),v*scale,h,fc=color,ec=ec if hatch else 'none',hatch=hatch,lw=0))
    gp=m['growth_inserted_after_pf'];sp=m['paid_search_usable_after_pf'];discard=.2344587125;select=.0003079;livepilot=sp-discard-select
    x=lambda v:start+scale*v
    tx(.045,.94,'Growth',color=teal,weight='semibold');bar(0,.94,gp,'#AAD3C9');bar(gp,.94,cap-gp,teal);ln(x(gp),.861,x(gp),1.015,'white',1);tx(start,1.065,'Train depth 2',size=7,color=gray);tx(x(gp)+.03,1.065,'Continue with new block',size=7,color=teal)
    tx(.045,.63,'Search',color=orange,weight='semibold');bar(0,.63,livepilot,'#E5B48E');bar(livepilot,.63,discard+select,'#F3DCC9',hatch='////',ec=orange);bar(sp,.63,cap-sp,orange);ln(x(sp),.55,x(sp),.703,'white',1);tx(start,.78,'Winner',size=7,color=orange);tx(x(livepilot)+.04,.78,'Other pilots + eval.',size=7,color=orange);tx(x(sp)+.06,.78,'Continue depth-2 winner',size=7,color=orange)
    ln(x(0),.50,x(sp),.50,gray,.6);ln(x(0),.50,x(0),.54,gray,.6);ln(x(sp),.50,x(sp),.54,gray,.6);tx(start,.363,'Depths 2, 3, 5 + selection: 0.352 PFLOPs',size=7)
    tx(start,.150,'Hatched: discarded pilots (0.2345) + selection forwards (0.0003 PFLOPs).',size=7,color=gray)
    save(f,'redesign_main_method')
def walker():
    time=json.loads((D/'walker_cohort_means.json').read_text())
    paid=json.loads((D/'walker_paid_aggregate.json').read_text())
    f=plt.figure(figsize=(5.5,2.7));ax=f.add_axes([.194,.205,.342,.57]);tidy(ax);ax.spines['left'].set_visible(False)
    label(f,.018,.96,'A   Same architecture, different timing')
    f.text(.018,.885,'Three matched comparisons per cohort and budget',va='top',size=7.1,color=gray)
    label(f,.565,.96,'B   Search over residual actors')
    f.text(.565,.885,'Three fresh comparisons, same compute cap',va='top',size=7.1,color=gray)
    ax.set_xlim(-1150,1195);ax.set_ylim(-.4,3.8);ax.set_yticks([]);ax.set_xticks([-1000,0,1000],['−1,000','0','1,000']);ax.set_xlabel('Mean return change\n(staged − static)',labelpad=3)
    ax.axvline(0,color='#8A989C',lw=.7);ax.set_axisbelow(True);ax.grid(axis='x',color=pale,lw=.44)
    def textlab(x,y,t,**kwargs): ax.text(x,y,t,transform=blended_transform_factory(ax.transAxes,ax.transData),va='center',**kwargs)
    for top,k,b in [(3.38,'short','1.095 TFLOPs'),(1.30,'long','2.189 TFLOPs')]:
        textlab(-.512,top,b,weight='bold',size=7.25)
        for j,(co,c,name,marker) in enumerate([('initial',grayblue,'Initial','o'),('confirmation',teal,'Replication','D')]):
            y=top-.57-.59*j;x=time[co][k];textlab(-.512,y,name,size=7.15,color=c);ax.plot([0,x],[y,y],color=c,lw=1.03);ax.plot(x,y,marker,ms=4,color=c)
            ax.annotate(f'{x:+,.0f}'.replace('-','−'),(x,y),xytext=(0.4,5),textcoords='offset points',ha='center',va='bottom',color=c,size=7.0,weight='semibold',bbox={'boxstyle':'square,pad=.08','facecolor':'white','edgecolor':'none'})
    f.add_artist(plt.Line2D([.548,.548],[.18,.966],transform=f.transFigure,color=pale,lw=.65))
    bx=f.add_axes([.755,.205,.212,.57]);tidy(bx);bx.spines['left'].set_visible(False)
    fresh=paid['multirung']['strategy_means']; bx.set(xlim=(1450,4200),ylim=(-.58,3.55),yticks=[],xticks=[1500,2500,3500])
    bx.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:,.0f}'))
    bx.set_axisbelow(True);bx.grid(axis='x',color=pale,lw=.46)
    bx.set_xlabel('Mean held-out return',labelpad=3)
    ranking=[('shallow','Fixed shallow',grayblue,'s'),('staggered_growth','Staged growth',teal,'o'),
             ('multirung','Two-rung search',orange,'D'),('single_rung','One-rung search',gray,'^')]
    for y,(k,name,c,mk) in zip(range(3,-1,-1),ranking):
        x=fresh[k];yf=f.transFigure.inverted().transform(bx.transData.transform((0,y)))[1]
        f.text(.567,yf,name,va='center',size=7.15,color=c,weight='semibold' if k=='shallow' else 'normal')
        bx.plot(x,y,marker=mk,color=c,ms=4.35,zorder=4)
        bx.annotate(f'{x:,.0f}',(x,y),xytext=(5,0),textcoords='offset points',ha='left',va='center',color=c,size=7.0,weight='semibold',bbox={'boxstyle':'square,pad=.05','facecolor':'white','edgecolor':'none'})
    save(f,'redesign_walker_timing')
def render_all(output):
    global O
    O = output
    results()
    method()
    walker()
