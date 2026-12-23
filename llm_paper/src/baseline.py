"""Independent replay and strictly held-day linear comparisons. No LLM response is read here."""
from pathlib import Path
import pandas as pd,numpy as np,json,sys,warnings
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore',category=FutureWarning)
C=pd.read_csv('data/cases.csv');packets={x['case']:x for x in json.load(open('data/packets.json'))}
Z=np.array([[list(map(float,s.split()[1:])) for s in packets[k]['table'].splitlines()[1:]] for k in C.case]);assert Z.shape==(82,9,6)
assert len(set(packets[k]['table'] for k in C.case))==len(C)
X=Z.reshape(len(C),-1)
# For the comparison using the same two input types, train with out-of-inner-day scores.
inner=[];history=[]
for path in sorted(Path('output/nested').glob('*.json')):
    obj=json.load(open(path))
    u,v=obj['held']
    for row,pr in zip(obj['rows'],obj['scores']):
        r=C[C.row==row].iloc[0]; assert r.day in (u,v)
        inner.append(dict(test=v if r.day==u else u,inner=r.day,row=row,case=r.case,seed=obj['seed'],p=pr))
    for step,mse,reg,spread in obj['history']:
        history.append(dict(day1=u,day2=v,seed=obj['seed'],training=obj['ntrain'],eligible=obj['neligible'],step=step,mse=mse,reg=reg,sd=spread))
inn=pd.DataFrame(inner)
assert len(inn)==82*4*3 and inn.groupby(['test','case']).seed.nunique().eq(3).all()
inn.to_csv('output/inner_scores.csv',index=False)
pd.DataFrame(history).to_csv('output/inner_history.csv',index=False)
b=[];thresholds=[]
for d in sorted(C.day.unique()):
    tr=(C.day!=d).values;te=~tr
    assert not set(C.recording[tr])&set(C.recording[te])
    inner_p=inn[inn.test==d].groupby('case').p.mean().reindex(C.case[tr]).values
    assert len(inner_p)==sum(tr) and np.isfinite(inner_p).all()
    # Displayed strength is rounded to two decimal places in both training and test.
    p=C.score.values.copy();p[tr]=inner_p
    xa=np.c_[X,(p>=.5).astype(float),np.maximum(p,1-p).round(2)]
    assert np.array_equal(xa[te,-1],np.array([packets[k]['strength'] for k in C.case[te]]))
    # Exploratory alternative threshold. Tune only within the outer training days.
    grid=np.arange(1,100)/100
    val=np.array([np.mean((inner_p>=q)==C.y.values[tr]) for q in grid])
    best=max(grid[val==max(val)])
    for i in np.flatnonzero(te):
        thresholds.append(dict(case=C.case[i],day=d,cut=best,training_accuracy=max(val),score=C.score[i],decision=int(C.score[i]>=best)))
    for model,data in [('table',X),('stack',xa)]:
        for target in ['y','label']:
            y=C[target].values
            pipe=make_pipeline(StandardScaler(),LogisticRegression(C=0.1,max_iter=2000,solver='lbfgs'))
            pipe.fit(data[tr],y[tr]);p=pipe.predict_proba(data[te]);cl=pipe.classes_
            for ii,i in enumerate(np.where(te)[0]):
                b.append(dict(case=C.case[i],day=d,model=model,target=target,pred=cl[np.argmax(p[ii])],confidence=np.max(p[ii]),**{'p'+str(k):v for k,v in zip(cl,p[ii])}))
pd.DataFrame(thresholds).to_csv('output/tuned.csv',index=False)
B=pd.DataFrame(b)
B.to_csv('output/baselines.csv',index=False)
for name,a in B.groupby(['model','target']):
    a=a.merge(C,on=['case','day'])
    print(name,(a.pred==a[name[1]]).sum(),pd.crosstab(a[name[1]],a.pred).to_string())
print('original',sum(C.advice==C.y),'alternative',sum((C.alternative>=.5)==C.y))
print('readouts fitted',len(B))
