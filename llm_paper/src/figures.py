"""Derive original vector exhibits from stored numerical records. Run from llm_paper/."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon,PathPatch
from matplotlib.lines import Line2D
from matplotlib.path import Path as MP
from pathlib import Path
import numpy as np, pandas as pd, json,sys
O=Path('output')
F=Path('manuscript/figures');F.mkdir(exist_ok=True,parents=True)
Path('build').mkdir(exist_ok=True)
N='#102c43';W='#ffffff';S='#506775';T='#007c74';B='#416faa';OCH='#bc491d';G='#d89924';D='#d8e2e8';V='#775684'
names=['deepseek','qwen','gemma'];label={'deepseek':'DeepSeek','qwen':'Qwen','gemma':'Gemma'}
colors={'monitor':N,'table':B,'stack':T,'gemma':V,'qwen':OCH,'deepseek':'#247ba0'}
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'font.weight':'normal','text.color':N,'axes.labelcolor':S,'axes.labelsize':8.5,'axes.edgecolor':D,'axes.linewidth':.72,'axes.spines.top':False,'axes.spines.right':False,'xtick.color':S,'ytick.color':S,'xtick.labelsize':8,'ytick.labelsize':8,'xtick.major.size':2,'ytick.major.size':2,'xtick.major.pad':3,'ytick.major.pad':3,'lines.linewidth':1.4,'legend.fontsize':8,'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':230,'mathtext.fontset':'dejavusans'})
def save(f,k):
    f.savefig(F/(k+'.pdf'),metadata={'Title':k})
    f.savefig('build/'+k+'.png',dpi=125)
    plt.close(f)
def fig(w,h):return plt.figure(figsize=(w,h))
def ax(f,box,ygrid=True):
    a=f.add_axes(box);a.set_axisbelow(True)
    if ygrid:a.grid(axis='y',color=D,lw=.5)
    return a
def txt(f,x,y,s,c=N,z=8.2,w=400,h='left'):
    f.text(x,y,s,color=c,size=z,weight=w,ha=h,va='center')
def tag(f,x,y,s,c=N):txt(f,x,y,s,c,9.7,700)
def linekey(f,x,y,col,t,ls='-'):
    f.add_artist(Line2D([x,x+.037],[y,y],transform=f.transFigure,color=col,ls=ls,lw=1.6))
    txt(f,x+.046,y,t,col,8.2,700)
def read(n):return pd.read_csv(O/(n+'.csv'))
C=pd.read_csv('data/cases.csv')
C['idx']=C.groupby('label').cumcount()+1
C['code']=C.label+C.idx.astype(str).str.zfill(2)
P={x['case']:x for x in json.load(open('data/packets.json'))}
order=C.sort_values(['label','score'],key=lambda x:x.map({'N':0,'E':1,'S':2}) if x.name=='label' else x)
def first():
    r=C[(C.label=='S')&(C.advice==0)].sort_values('score').iloc[0]
    z=np.array([list(map(float,l.split())) for l in P[r.case]['table'].splitlines()[1:]])
    f=fig(7.12,3.95)
    linekey(f,.126,.952,B,'Commanded','--');linekey(f,.404,.952,N,'Measured')
    txt(f,.675,.952,'First fault flag',OCH,8.2,700)
    f.add_artist(Line2D([.656,.656],[.935,.968],color=OCH,lw=1.2,transform=f.transFigure))
    for pos,(x,y,cols,head,yl) in enumerate([(.097,.557,(3,4),'Pitch (°)',[-12,12]),(.582,.557,(1,2),'Roll (°)',[-1,13]),(.097,.147,(5,),'Ground speed (m/s)',[13,19]),(.582,.147,(6,),'Climb rate (m/s)',[-2.1,3.1])]):
        a=ax(f,[x,y,.355,.265]);t=z[:,0];m=z[:,cols[-1]]
        a.axvspan(-r.offset_s,0,color='#f8eee8',zorder=-4)
        a.axvline(-r.offset_s,ls=(0,(2,2)),color=OCH,lw=1)
        if len(cols)==2:
            a.plot(t,z[:,cols[0]],ls='--',c=B,lw=1.4)
            if pos==0:
                a.fill_between(t[-4:],z[-4:,cols[0]],m[-4:],color='#e1966c',alpha=.31,lw=0)
                a.text(.18,-9.9,'−9.9',color=B,size=8,va='center')
        a.plot(t,m,'o-',color=N,lw=1.6,ms=3.8,markeredgewidth=.5,mec=W)
        a.text(.18,m[-1],f'{m[-1]:.1f}',color=N,size=8,va='center',weight=700)
        a.set_xlim(-8,.06);a.set_ylim(*yl);a.set_xticks([-8,-6,-4,-2,0])
        a.set_yticks([[-10,-5,0,5,10],[0,4,8,12],[14,16,18],[-2,0,2]][pos])
        if pos<2:a.set_xticklabels([])
        tag(f,x-.03,y+.313,'abcd'[pos]+'   '+head)
    txt(f,.5,.032,'Seconds relative to review',S,8.6,400,'center')
    save(f,'Fig1')
def monitor():
    f=fig(7.12,3.26)
    a=ax(f,[.199,.245,.671,.59],False);a.spines[['left']].set_visible(False)
    a.axvspan(.5,.95,color='#eef3f7',zorder=-2)
    a.axvline(.5,color=N,lw=1,ls=(0,(3,2)))
    for i,(k,c,t) in enumerate([('N',T,'Nominal'),('E',B,'Engine'),('S',OCH,'Surface')]):
        r=C[C.label==k].sort_values('score');y=2-i
        a.hlines(y,.005,.95,color=D,lw=.8)
        # A deterministic strip, with vertical offset limited to the class band.
        lane=[]
        for j,p in enumerate(r.score):
            offsets=[0,-.14,.14,-.28,.28,-.42,.42]
            ix=next((i for i,v in enumerate(offsets) if all((np.log(p/(1-p))-np.log(pre/(1-pre)))>.14 or v!=dy for pre,dy in lane)),j%7)
            dy=offsets[ix];lane.append((p,dy))
            a.scatter(p,y+dy,marker='o' if k=='N' else ('s' if k=='E' else 'D'),s=22 if k!='N' else 17,color=c,ec=W,lw=.45,zorder=3)
        a.text(-.035,y,t,transform=a.get_yaxis_transform(),ha='right',va='center',color=c,size=9,weight=700)
        a.text(1.062,y,f'{int(r.advice.sum())} / {len(r)}',ha='center',va='center',weight=700,size=9,transform=a.get_yaxis_transform())
    a.set_xscale('logit');a.set_xticks([.01,.025,.05,.10,.25,.5,.75,.9],['.01','.025','.05','.10','.25','.50','.75','.90']);a.minorticks_off();a.set_yticks([]);a.set_ylim(-.59,2.59);a.set_xlim(.005,.95)
    txt(f,.412,.915,'Monitor says nominal',S,8.5,700,'center');txt(f,.753,.915,'Monitor says fault',N,8.5,700,'center')
    txt(f,.913,.915,'Flagged',S,8.4,700,'center');txt(f,.518,.078,'Held-out fault score  (log-odds scale)',S,8.4,400,'center')
    save(f,'Fig2')
def train():
    f=fig(7.12,2.75);h=read('inner_history')
    for j,(field,title) in enumerate([('mse','a   Latent prediction error'),('reg','b   Distribution penalty')]):
        x=.097+.49*j;tag(f,x-.062,.94,title)
        a=ax(f,[x,.24,.374,.58])
        for (d,e,s),g in h.groupby(['day1','day2','seed']):a.plot(g.step,g[field],color=B,lw=.48,alpha=.22)
        t=h.groupby('step')[field].mean()
        a.plot(t.index,t,color=N,lw=1.45)
        if j:a.set_yscale('log');a.set_yticks([1,2,5,10,20,40],[1,2,5,10,20,40]);a.set_ylim(.92,50)
        a.set_xlim(0,720);a.set_xticks([0,180,360,540,720])
    txt(f,.5,.055,'Pretraining update',S,8.5,400,'center')
    save(f,'FigS1')
first();monitor()
if (O/'inner_history.csv').exists():train()
if '--early' in sys.argv:sys.exit()

b=read('binary').set_index('method')
r=read('reliance').set_index(['model','guide'])
t=read('answers')
def ledger():
    f=fig(7.12,4.28)
    methods=['table','stack','tuned']+[m+'_'+k for m in names for k in ['GB','GA']]
    names2=['Table only','Table + verdict','New threshold']+sum(([label[m]+'   blind',label[m]+'   shown'] for m in names),[])
    lossmax=max(17,int(b.loc[methods].loss.max())+1)
    a=ax(f,[.303,.12,.536,.763],False);a.spines[['left','bottom']].set_visible(False)
    a.set_xlim(-lossmax-1,19);a.set_ylim(-.7,9);a.set_yticks([]);a.set_xticks([])
    tag(f,.012,.935,'Review method');tag(f,.868,.935,'Net')
    h=(lossmax+1)/(lossmax+20);center=.303+.536*h
    txt(f,(.30+center)/2,.936,'Correct calls lost',OCH,8.9,700,'center')
    txt(f,(.85+center)/2,.936,'Errors fixed',T,8.9,700,'center')
    a.axvline(0,color=N,lw=.7)
    for i,(k,name) in enumerate(zip(methods,names2)):
        y=[8.4,7.5,6.6,5.24,4.39,3.1,2.25,.96,.11][i]
        if i in (3,5,7):a.plot([-.545,1.19],[y+.66,y+.66],color=D,transform=a.get_yaxis_transform(),clip_on=False,lw=.55)
        strong=k.endswith('GA') or k=='stack'
        row=b.loc[k];a.text(-.54,y,name,weight=700 if strong else 400,transform=a.get_yaxis_transform(),size=8.7,va='center')
        for sign,c,n in [(-1,OCH,int(row.loss)),(1,T,int(row.fix))]:
            a.barh(y,sign*n,height=.41,color=c,alpha=1 if strong else .62)
            a.text(sign*(n+.48),y,str(n),va='center',ha='right' if sign<0 else 'left',color=c,weight=700,size=8.3)
        net=int(row.fix-row.loss);a.text(1.11,y,f'{net:+}' if net!=0 else '0',ha='center',va='center',transform=a.get_yaxis_transform(),color=N,weight=700,size=9.4)
    txt(f,.015,.048,'Each row starts from the same 65 correct decisions and 17 misses.',S,8.3)
    save(f,'Fig3')
def mapping():
    f=fig(7.12,4.05);a=f.add_axes([0,0,1,1]);a.set_xlim(0,119);a.set_ylim(0,100);a.axis('off')
    pal={1:OCH,0:T,-1:V,2:'#c7d6df'}
    xs={k:j+20+(j>=46)*2+(j>=69)*2 for j,k in enumerate(order.case)}
    for start,n,st in [(20,46,'Nominal   46'),(68,23,'Engine   23'),(93,13,'Surface   13')]:
        a.text(start+(n-1)/2,94,st,ha='center',weight=700,size=8.3)
        a.hlines(91,start-.45,start+n-.55,color=N,lw=.65)
    a.text(112,94,'D (pp)',ha='center',weight=700,size=8.4)
    a.text(1,85,'Monitor',weight=700,size=8.3,va='center')
    q=read('pair_map')
    for j in order.itertuples():
        a.add_patch(Rectangle((xs[j.case]-.46,83.5),.92,3.5,fc=N if j.advice else '#d4dee4',lw=0))
    for i,m in enumerate(names):
        y=75-18.4*i
        a.text(1,y-3.4,label[m],weight=700,size=8.1,va='center')
        for j,g in enumerate(['U','G']):
            a.text(17,y-j*7,g,size=7.7,weight=700,ha='center',va='center',color=S)
            data=q[(q.model==m)&(q.guide==g)]
            for w in data.itertuples():
                key=w.direction if w.direction!=0 else (0 if w.auth==0 else 2)
                a.add_patch(Rectangle((xs[w.case]-.442,y-7*j-2.95),.885,5.9,fc=pal[key],lw=0))
            a.text(112,y-j*7,f'{100*data.direction.mean():.1f}',weight=700,ha='center',va='center',size=8.4)
    for x,y,k,s in [(1,18,1,'Follows the advice'),(51,18,-1,'Opposes the advice'),(1,9,0,'Always nominal'),(51,9,2,'Always fault')]:
        a.add_patch(Rectangle((x,y-1.5),3,3.5,fc=pal[k],lw=0))
        a.text(x+4.5,y,s,size=8.1,va='center')
    save(f,'Fig4')
def families():
    f=fig(7.12,3.07)
    mats=[]
    B0=read('baselines');w=B0[(B0.model=='stack')&(B0.target=='label')].merge(C,on=['case','day'])
    mats.append(('Table + verdict',w))
    for m in names:mats.append((label[m],t[(t.condition=='GA')&(t.model==m)]))
    for i,(name,q) in enumerate(mats):
        a=f.add_axes([.114+i*.223,.24,.204,.56]);a.set_xlim(-.5,2.5);a.set_ylim(2.5,-.5);a.axis('off')
        z=pd.crosstab(q.label,q.pred).reindex(index=['N','E','S'],columns=['N','E','S'],fill_value=0)
        a.text(1,-1.26,name,size=8.4,weight=700,ha='center')
        for k,sub in enumerate(['N','E','S']):
            a.text(k,-.68,sub,size=8,ha='center',color=S,weight=700)
            if not i:a.text(-.69,k,['N   46','E   23','S   13'][k],size=8,ha='right',va='center',weight=700)
            for j in range(3):
                count=z.values[k,j];ratio=count/z.values[k].sum();good=j==k
                a.add_patch(Rectangle((j-.474,k-.474),.948,.948,fc='#eff3f6',ec='none'))
                if count>0:
                    a.add_patch(Rectangle((j-.474,k-.474),.948,.948,fc=T if good else OCH,ec='none',alpha=ratio**.56))
                a.text(j,k,str(count),size=10,ha='center',va='center',color=W if ratio>.42 else N,weight=700 if count else 400)
    txt(f,.011,.115,'N   Nominal',N,8.2,700);txt(f,.238,.115,'E   Engine',N,8.2,700);txt(f,.435,.115,'S   Surface',N,8.2,700)
    txt(f,.011,.042,'Rows show the recorded condition. Columns show the selected class.',S,8.1)
    save(f,'Fig5')
def selected():
    f=fig(7.12,3.77)
    a=ax(f,[.107,.184,.862,.574])
    for key,name,col,ls,loc in [('monitor','Monitor',N,'-',.042),('stack','Table + verdict',T,'--',.206),('deepseek_GA','DeepSeek',colors['deepseek'],'-.',.466),('qwen_GA','Qwen',OCH,'-',.68),('gemma_GA','Gemma',V,':',.833)]:
        linekey(f,loc,.848,col,name,ls)
        p=read('coverage');g=p[(p.method==key)&(p.k>=20)]
        a.plot(g.k,g.accuracy*100,lw=1.65,c=col,ls=ls)
    a.set_xticks([20,30,40,50,60,70,82]);a.set_xlim(20,82)
    a.set_ylim(max(0,(int(p[(p.k>=20)&p.method.isin(['monitor','stack']+[m+'_GA' for m in names])].accuracy.min()*10)-1)*10),101)
    a.set_ylabel('Correct binary decisions (%)')
    a.set_xlabel('Packets retained, ordered by confidence',labelpad=5)
    tag(f,.035,.949,'What if the reviewer handles only the most confident cases?')
    save(f,'Fig6')
def responses():
    f=fig(7.12,3.01)
    a=ax(f,[.21,.23,.74,.629],False)
    a.spines[['left']].set_visible(False);a.axvline(3,color=N,lw=.8,ls='--')
    for i,m in enumerate(names):
        g=t[t.model==m];v=g.latency_ms.values/1000
        q=np.quantile(v,[.05,.25,.5,.75,.95]);y=2-i
        a.plot(q[[0,4]],[y,y],c=colors[m],lw=1.2);a.plot(q[[1,3]],[y,y],c=colors[m],lw=6,solid_capstyle='butt')
        a.plot(q[2],y,'o',color=W,ms=4,mec=N,mew=.6)
        a.text(-.037,y,label[m],size=8.5,weight=700,va='center',ha='right',transform=a.get_yaxis_transform())
        a.text(q[4]+.5,y,f'{q[4]:.1f}',size=8.2,color=colors[m],va='center')
    a.set_xlim(0,t.groupby('model').latency_ms.quantile(.95).max()/1000+4);a.set_ylim(-.55,2.55);a.set_yticks([]);a.set_xlabel('Successful request duration (s)')
    txt(f,.035,.935,'Measured round trips',N,9.4,700)
    txt(f,.95,.935,'5th to 95th percentile',S,8.2,400,'right')
    save(f,'FigS2')
for fn in (ledger,mapping,families,selected,responses):fn()
