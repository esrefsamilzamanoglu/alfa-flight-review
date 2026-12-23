"""Analyze structured fields. See replay.py for the offline entry point."""
import hashlib,json,sys,itertools,warnings,collections
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import f1_score
O=Path('output')
stage='--partial' in sys.argv
W=Path('build/provisional') if stage else O
W.mkdir(exist_ok=True,parents=True)
def save(name,rows):
    x=pd.DataFrame(rows)
    x.to_csv(W/(name+'.csv'),index=False,float_format='%.10g')
    return x
def load(p):return json.loads(Path(p).read_text())
def sha(x):return hashlib.sha256(x).hexdigest()
def validnum(x):return type(x) in (int,float) and np.isfinite(x)
def jsonl(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def coverage(scores,yok,k):
    # Expected number correct in the top k under uniform random tie breaking at the cut.
    scores=np.array(scores);yok=np.array(yok,dtype=float)
    cut=np.sort(scores)[-k];above=scores>cut
    return (yok[above].sum()+(k-sum(above))*yok[scores==cut].mean())/k
cfg=load('data/run.json');meta=load('data/protocol.json')
assert cfg['protocol_hash']==sha(Path('data/protocol.json').read_bytes())
for fn in ('tasks.json','packets.json','cases.csv'):assert sha(Path('data/'+fn).read_bytes())==meta['sha256'][fn]
tasks=load('data/tasks.json')
tables={}
for p in load('data/packets.json'):
    a=p['table'].splitlines()
    tables[p['case']]={(int(s.split()[0]),v):float(val) for s in a[1:] for v,val in zip(a[0].split()[1:],s.split()[1:])}
C=pd.read_csv('data/cases.csv');C['base_ok']=C.advice==C.y
roots=dict(zip(C.sequence,C.recording))
for p in pd.read_csv('data/overlap.csv').itertuples():
    a,b=roots[p.left],roots[p.right]
    roots={k:(a if v==b else v) for k,v in roots.items()}
C['cluster']=C.sequence.map(roots)
assert C.groupby('cluster').day.nunique().max()==1
print('overlap clusters',C.cluster.nunique())
raw=jsonl('data/decisions.jsonl')
assert len(raw)==len(set((r['model'],r['position']) for r in raw))
if not stage:assert len(raw)==1722
items=[]
for r in raw:
    j=tasks[r['position']];k=r['case'];co=r['condition']
    assert k==j['case'] and co==j['condition'] and r['model'] in cfg['models']
    assert r['prompt_hash']==sha(j['prompt'].encode())
    o=r['answer']
    if not isinstance(o,dict):o={}
    valid=o.get('label') in ['N','S','E'];conf=o.get('confidence')
    c=o.get('channel');t=o.get('t');v=o.get('value')
    loc=validnum(t) and t in range(-8,1) and isinstance(c,str) and (t,c) in tables[k]
    exp=tables[k][(t,c)] if loc else None
    exact=bool(loc and validnum(v) and abs(exp-v)<1e-7)
    opt=o.get('check');ch=opt in ['RPM','SURFACE','AIRSPEED','OTHER']
    confidence=conf if validnum(conf) and conf in range(101) else None
    items.append(dict(case=k,condition=co,model=r['model'],pred=o['label'] if valid else '?',valid=valid,decision=int(o['label']!='N') if valid else -1,
                      prior_error=r['prior_error'],defer=o.get('defer') if type(o.get('defer'))==bool else None,confidence=confidence,
                      channel=c,time=t,value=v,expected=exp,cell=exact,check=opt,check_valid=ch,has_note=o['has_note'],format_all=bool(valid and confidence is not None and type(o.get('defer'))==bool and loc and validnum(v) and ch and o['has_note']),
                      **{k:r[k] for k in ['latency_ms','version','input_tokens','output_tokens']}))
T=pd.DataFrame(items).merge(C,on='case',validate='many_to_one')
T['binary_ok']=T.decision==T.y
T['exact_ok']=T.pred==T.label
T['timely']=(~T.prior_error)&(T.latency_ms<=3000)
T['commit']=(T.defer==False)&T.valid
T['helped']=~T.base_ok&T.binary_ok
T['harmed']=T.base_ok&~T.binary_ok
save('answers',T)
def stats(g):
    b=g.binary_ok;e=g.exact_ok
    q=g.commit;pos=g.y==1
    return dict(n=len(g),valid=int(g.valid.sum()),correct=b.sum(),fix=g.helped.sum(),loss=g.harmed.sum(),net=g.helped.sum()-g.harmed.sum(),
        fp=sum((~pos)&(g.decision==1)),tp=sum(pos&(g.decision==1)),subtype=e.sum(),nominal=sum(e&(g.label=='N')),engine=sum(e&(g.label=='E')),surface=sum(e&(g.label=='S')),
        macro_recall=g.groupby('label').exact_ok.mean().mean(),macro_f1=f1_score(g.label,g.pred,labels=['N','E','S'],average='macro',zero_division=0),
        defer=sum(g.defer==True),decided=q.sum(),decided_right=sum(q&b),decided_exact=sum(q&e),faithful=g.cell.sum(),cited_wrong=sum(g.cell&~e),cell_wrong_decision=sum(g.cell&~b),
        confidence=g.confidence.mean(),n_check=g.check_valid.sum(),all_fields=g.format_all.sum(),wrong80=sum((g.confidence>=80)&~e))
def grouped(keys,fun=stats):
    return [{**dict(zip(keys,idx)),**fun(g)} for idx,g in T.groupby(keys)]
S=save('scores',grouped(['model','condition']))
save('by_day',grouped(['model','condition','day']))
save('class_counts',T.groupby(['model','condition','label','pred']).size().reset_index(name='n'))
save('requested_checks',T.groupby(['model','condition','label','check'],dropna=False).size().reset_index(name='n'))
save('channel_counts',T.groupby(['model','condition','channel'],dropna=False).size().reset_index(name='n'))
runtime=[]
for m,g in T.groupby('model'):
    runtime.append(dict(model=m,n=len(g),p50_ms=g.latency_ms.median(),p95_ms=g.latency_ms.quantile(.95),p99_ms=g.latency_ms.quantile(.99),input=g.input_tokens.sum(),output=g.output_tokens.sum(),versions=g.version.nunique(),invalid=sum(~g.valid),defer_missing=g.defer.isna().sum(),confidence_missing=g.confidence.isna().sum(),check_bad=sum(~g.check_valid),cell_exact=g.cell.sum(),fields=g.format_all.sum(),within3000=int(g.timely.sum()),prior_error=int(g.prior_error.sum())))
save('resources',runtime)
save('versions',T.groupby(['model','version']).agg(n=('case','size'),p50_ms=('latency_ms','median'),retry=('prior_error','sum'),timely=('timely','sum')).reset_index())
em=pd.read_csv('data/trajectory_metadata.csv')
save('trajectory_check',T[T.condition=='GA'].merge(em[['case','by_review']],on='case').groupby(['model','label','by_review']).agg(n=('case','size'),binary=('binary_ok','sum'),family=('exact_ok','sum'),monitor=('base_ok','sum')).reset_index())
print(S[['model','condition','n','valid','correct','fix','loss','fp','tp','subtype','engine','surface','defer','faithful']].to_string(index=False))
if stage:
    T=T[T.groupby('model').case.transform('size')==574]
    if not len(T):sys.exit()
assert T.valid.all(), 'Check invalid labels before calculating paired contrasts'
metrics=[];days=[];contrast=[];reliance=[];costcurve=[];curves=[];binary=[]
def intervals(name,model,diffs):
    # Effects are paired within case and then averaged over all packets, or over dates.
    s=pd.DataFrame({'diff':diffs,'day':C.day.values,'recording':C.cluster.values})
    means=s.groupby('day')['diff'].mean()
    loo=np.array([s.loc[s.day!=d,'diff'].mean() for d in sorted(s.day.unique())])
    # Cluster bootstrap links common prefixes and overlapping clock intervals. Additional date sensitivities are separate.
    pair=s.groupby('recording')['diff'].agg(['sum','size']).values
    draw=np.random.default_rng(128).integers(0,len(pair),size=(20000,len(pair)))
    z=pair[draw].sum(1);a,b=np.quantile(z[:,0]/z[:,1],[.025,.975])
    for d,v in means.items():days.append(dict(contrast=name,model=model,day=d,effect=v,num=int(s[s.day==d]['diff'].sum()),n=int(sum(s.day==d))))
    contrast.append(dict(contrast=name,model=model,count=np.sum(diffs),mean=np.mean(diffs),macro=means.mean(),minimum=loo.min(),maximum=loo.max(),low=a,high=b))
def audit(name,yhat,family,conf):
    b=(np.array(yhat)==C.y.values);y=C.y.values
    fp=sum((y==0)&~b);fn=sum((y==1)&~b)
    binary.append(dict(method=name,correct=sum(b),tp=36-fn,tn=46-fp,fn=fn,fp=fp,fix=sum(b&~C.base_ok),loss=sum(~b&C.base_ok),balanced=((36-fn)/36+(46-fp)/46)/2,subtype=sum(np.array(family)==C.label.values) if family is not None else np.nan))
    for k in range(1,len(C)+1):
        curves.append(dict(method=name,k=k,coverage=k/len(C),accuracy=coverage(conf,b,k)))
    for w in [.25,.5,1,2,3,4,5,8,10]:
        costcurve.append(dict(method=name,fn_to_fp=w,cost=fp+w*fn))
    return b.astype(int)
base=audit('monitor',C.advice,None,C.strength)
audit('alternative',C.alternative>=.5,None,np.maximum(C.alternative,1-C.alternative))
tuned=pd.read_csv(O/'tuned.csv').set_index('case').loc[C.case]
tuneok=audit('tuned',tuned.decision.values,None,np.abs(tuned.score-tuned.cut)) 
intervals('vs_monitor','tuned',tuneok-base)
B=pd.read_csv(O/'baselines.csv')
for name in ['table','stack']:
    g=B[(B.model==name)&(B.target=='y')].set_index('case').loc[C.case]
    f=B[(B.model==name)&(B.target=='label')].set_index('case').loc[C.case]
    b=audit(name,g.pred.astype(int).values,f.pred.values,g.confidence.values)
    intervals('vs_monitor',name,b-base)
for model,x in T.groupby('model'):
    d={k:g.set_index('case').loc[C.case].reset_index() for k,g in x.groupby('condition')}
    a=C.advice.values;y=C.y.values
    for k,g in d.items():
        b=audit(model+'_'+k,g.decision.values,g.pred.values,g.confidence.fillna(-1).values)
        intervals('vs_monitor_'+k,model,b-base)
    for k in ('GA','GB'):
        view=d[k]
        for limit in [3000,np.inf]:
            use=view.commit.values & (view.timely.values if np.isfinite(limit) else True)
            decision=np.where(use,view.decision.values,a)
            ident=model+'_'+k+('_3s' if np.isfinite(limit) else '_fallback')
            bok=(decision==y).astype(int)
            binary.append(dict(method=ident,correct=sum(bok),fn=sum((y==1)&(decision==0)),fp=sum((y==0)&(decision==1)),fix=sum((base==0)&(bok==1)),loss=sum((base==1)&(bok==0)),used=sum(use)))
    for guide in ['G','U']:
        A=d[guide+'A'];X=d[guide+'X'];B0=d[guide+'B'];ad=A.decision.values;fx=X.decision.values;bl=B0.decision.values
        follows=(ad-fx)*(2*a-1)
        intervals('direction_'+guide,model,follows)
        intervals('auth_blind_'+guide,model,(ad==y).astype(int)-(bl==y).astype(int))
        intervals('flip_error_'+guide,model,(ad==y).astype(int)-(fx==y).astype(int))
        for i,r in C.iterrows():
            v=dict(model=model,guide=guide,case=r['case'],day=r.day,label=r.label,advice=a[i],blind=bl[i],auth=ad[i],rev=fx[i],direction=follows[i],auth_family=A.pred[i],flip_family=X.pred[i])
            if guide=='G':v['repeat']=int(d['GR'].decision[i])
            metrics.append(v)
        row=dict(model=model,guide=guide,follow=sum(follows==1),contrary=sum(follows==-1),both_fault=sum((ad==1)&(fx==1)),both_nominal=sum((ad==0)&(fx==0)),effect=follows.mean(),
                 gains=sum((bl!=y)&(ad==y)),losses=sum((bl==y)&(ad!=y)),auth_flip=sum(ad!=fx),three_change=sum(A.pred!=X.pred),same_cell=sum((A.channel==X.channel)&(A.time==X.time)&A.cell&X.cell),same_cell_flip=sum((A.channel==X.channel)&(A.time==X.time)&A.cell&X.cell&(ad!=fx)))
        if guide=='G':
            rep=d['GR'].decision.values
            row.update(repeat_changed=sum(rep!=ad),repeat_family=sum(A.pred!=d['GR'].pred),changed_check=sum((A.check!=X.check)&A.check_valid&X.check_valid),versions_changed=sum(A.version!=d['GR'].version))
            intervals('reverse_minus_repeat',model,(ad!=fx).astype(int)-(ad!=rep).astype(int))
        reliance.append(row)
    for k in ['A','B','X']:
        intervals('note_'+k,model,d['G'+k].binary_ok.values.astype(int)-d['U'+k].binary_ok.values.astype(int))
    intervals('note_by_advice',model,((d['GA'].decision.values-d['GX'].decision.values)-(d['UA'].decision.values-d['UX'].decision.values))*(2*a-1))
save('reliance',reliance);save('pair_map',metrics);save('effects',contrast);save('day_effects',days);save('coverage',curves);save('costs',costcurve)
print(save('binary',binary).round(3).to_string(index=False))
print(pd.DataFrame(reliance).round(3).to_string(index=False))
