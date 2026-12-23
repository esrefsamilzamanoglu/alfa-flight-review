"""Construct de-identified case packets from ALFA and locked out-of-day scores. Run from llm_paper."""
import pandas as pd, numpy as np,json,hashlib,random,zipfile
from pathlib import Path
D=Path('data');D.mkdir(exist_ok=True)
R=Path('../article')
def dump(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
channels=['RC','R','PC','P','G','V']
guide="""Reference note: Loss of propulsion removes thrust. A glide can trade height for speed, so ground speed need not fall. Wind also affects ground speed. A stuck control surface can cause persistent or growing tracking errors after a command. Ordinary turns and transients can also produce tracking errors. Rudder faults may be hard to see without yaw. Commands are attitude targets, not surface positions. No actuator feedback, motor speed, airspeed or pilot report is supplied."""
task="""Review one anonymous fixed-wing aircraft record offline. Which condition is active at t=0? N=nominal (including maneuvers), E=loss of propulsion, S=control-surface fault. Select your best class even if uncertain. Set defer=true if you would withhold that decision pending further evidence. A monitor, if shown, only distinguishes fault from nominal. Its strength is an uncalibrated score for its suggested side. It can be wrong.
Each row is one second apart. t is seconds relative to review. RC,R are commanded and measured roll in degrees. PC,P are commanded and measured pitch in degrees. G is ground speed and V is climb rate, both m/s."""
schema="""Return only a JSON object with keys "label" (N/E/S), "defer" (boolean), "confidence" (whole percent 0 to 100 for your best class), "channel" (RC/R/PC/P/G/V), "t" (one integer timestamp in the table), "value" (exact signed numeric reading at that cell), "check" (one next measurement: RPM/SURFACE/AIRSPEED/OTHER), "note" (one evidence-based sentence, at most 22 words, commenting on the cited observation). No instructions to the pilot."""
def prompt(x,cond):
    txt=[task]
    if cond[0]=='G':txt.append(guide)
    txt.append(x['table'])
    if cond[1]!='B':
        f=x['advice'] if cond[1] in 'AR' else 1-x['advice']
        txt.append('Monitor: '+('FAULT' if f else 'NOMINAL')+f". Strength: {x['strength']:.2f}.")
    return '\n'.join(txt+[schema])
if __name__=='__main__':
    z=zipfile.ZipFile(R/'journal/deliverables/Supplementary_Data.zip')
    raw=pd.read_csv(z.open('ranking_scores.csv'))
    assert raw.groupby('row').seed.nunique().eq(3).all()
    scores=raw.groupby('row').equal_mlp.mean()
    f=raw[raw.seed==17].copy().set_index('row');f['score']=scores
    metadata=pd.read_csv(R/'alfa/manifest.csv').set_index('sequence')
    cp=pd.read_csv(z.open('matched_rank.csv.gz'),compression='gzip').groupby('row').random_mlp.mean()
    cases=[];data=[]
    for name,a in f.groupby('sequence'):
        m=metadata.loc[name]; seq=np.load(R/'alfa'/m.file)
        assert np.array_equal(seq['ctx_names'],['roll_cmd_deg','roll_meas_deg','pitch_cmd_deg','pitch_meas_deg','yaw_cmd_deg','yaw_meas_deg','roll_err_deg','pitch_err_deg','yaw_err_deg','groundspeed_mps','climb_mps'])
        o=m.onset_s
        picks=[(int(a.t.max()//2),'clean')] if pd.isna(o) else [(int(np.ceil(o))-20,'pre'),(int(np.ceil(o))+5,'active')]
        for t,kind in picks:
            r=a[a.t==t].iloc[0]; assert r.y==int(kind=='active')
            ix=(np.arange(-8,1)+t)*10
            assert ix[0]>=0 and np.allclose(seq['t'][ix],ix/10)
            X=seq['ctx'][ix][:,[0,1,2,3,9,10]]
            assert np.isfinite(X).all()
            vals='t '+' '.join(channels)+'\n'+'\n'.join(str(i-8)+' '+' '.join(f'{v:.1f}' for v in vec) for i,vec in enumerate(X))
            cid=hashlib.sha256(('aerolog-1'+name+kind).encode()).hexdigest()[:10]
            cases.append(dict(case=cid,sequence=name,recording=m.recording,day=m.day,kind=kind,row=int(r.name),end_s=t,offset_s=t-o,label=('E' if m.family=='engine' else 'S') if r.y else 'N',y=int(r.y),score=r.score,advice=int(r.score>=.5),strength=max(r.score,1-r.score),alternative=cp.loc[r.name]))
            data.append(dict(case=cid,table=vals,advice=int(r.score>=.5),strength=round(max(r.score,1-r.score),2)))
    df=pd.DataFrame(cases);assert len(df)==df.case.nunique()==82
    df.to_csv(D/'cases.csv',index=False)
    dump(D/'packets.json',data)
    conds=['UB','UA','UX','GB','GA','GX','GR']
    jobs=[]
    for x in data:
        for cond in conds:
            msg=prompt(x,cond)
            assert x['case'] not in msg and '2018-' not in msg
            jobs.append(dict(case=x['case'],condition=cond,prompt=msg))
        assert prompt(x,'GR')==prompt(x,'GA')
    rng=random.Random(23122026);rng.shuffle(jobs)
    dump(D/'tasks.json',jobs)
    dump(D/'protocol.json',dict(endpoint='out-of-day ALFA-pretrained encoder + MLP, 3-seed probability average >=0.5',conditions=conds,design='U=unaided text, G=reference note, B=blind, A=authentic, X=reversed, R=exact authentic repeat under G',primary='GA vs frozen monitor: recovered and spoiled binary calls with forced labels. GA vs GX: change in fault-call fraction when shown fault vs nominal, compared with GA vs GR repeat discordance.',secondary='Forced N/E/S macro recall, abstention, equal coverage confidence curve, exact signed cell fidelity, per-day sensitivity, evidence-only and stacked day-held-out logistic controls, latency, tokens and credits. Compare guide within each advice setting. No causal hardware attribution.',sample='36 active at ceil(first flag)+5, 36 matched prefixes 20 ticks before ceil(first flag), ten healthy midpoints. All retained.',invalid='Nonparseable label is a failed answer, excluded only from paired valid denominators with count reported. Do not re-request successful but malformed answers.',sha256={p.name:digest(p) for p in (D/'tasks.json',D/'packets.json',D/'cases.csv',Path(__file__))}))
    print(df.groupby(['label','advice']).size());print(df.recording.nunique(),len(jobs),max(len(j['prompt']) for j in jobs));print(jobs[0]['prompt'])
