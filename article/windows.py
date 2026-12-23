"""Build causal windows on the original evaluation grid; state at t-.5s predicts t."""
import numpy as np, csv
from pathlib import Path
def wrap(a):return (a+180.)%360.-180.
def file_windows(p):
    with np.load(p,allow_pickle=False) as a:
        x,c,t,y,rows=[a[k] for k in ['x','ctx','t','y','pilot_row']]
        s=str(a['sequence'].item()); day=str(a['day'].item())
        onset=float(a['onset_s'])
    assert c.shape[1]==11 and x.shape[1]==6
    assert np.allclose(t,np.arange(len(t))/10,atol=.0001)
    # Preserve 2 s start-up. Missing left edge padded with earliest observed value.
    for i in np.where(rows>=0)[0]:
        k=i-5
        if y[i]<0 or k<5:continue
        raw=x[max(0,i-49):i+1]
        hist=c[max(0,i-49):i+1]
        if not np.isfinite(raw[-15:]).all() or not np.isfinite(c[[i,k]]).all():continue
        # Only leading missing values. Fill by replicating first available row in the observed past.
        ok=np.where(np.isfinite(raw).all(1)&np.isfinite(hist).all(1))[0]
        if not len(ok):continue
        a=ok[0]
        raw=raw[a:];hist=hist[a:]
        if not np.isfinite(raw).all() or not np.isfinite(hist).all():continue
        z=np.pad(raw,((50-len(raw),0),(0,0)),mode='edge')
        h=np.pad(hist,((50-len(hist),0),(0,0)),mode='edge')
        assert len(raw)>=10
        state=np.c_[h[:,[0,1,2,3]],np.sin(np.deg2rad(h[:,4:6])),np.cos(np.deg2rad(h[:,4:6])),h[:,6:]]
        # Features at k and earlier, never the endpoint, are used for the auxiliary forecast.
        feat=np.r_[state[-6],z[-10:-5].mean(0),z[-10:-5].std(0),wrap(h[-6,[1,3,5]]-h[-10,[1,3,5]])]
        target=wrap(c[i,[1,3,5]]-c[k,[1,3,5]])
        simple=np.r_[z.mean(0),z.std(0),z[-1]-z[0],z[-10:].std(0)]
        # Unit conversion only, independent of other flights.
        z=z.copy();z[:,3:]/=9.80665;z[:,5]+=1.
        yield dict(x=z,history=simple,physical=state[-1],u=feat,change=target,day=day,seq=s,t=t[i],onset=onset,y=y[i],row=rows[i])
if __name__=='__main__':
    ds=[r for p in sorted(Path('alfa/data').glob('*.npz')) for r in file_windows(p)]
    data={k:np.asarray([r[k] for r in ds]) for k in ds[0]}
    assert len(set(data['row']))==len(ds)
    df=list(csv.DictReader(open('alfa/alignment.csv')))
    assert len(ds)==len(df)
    for r in ds:
        f=df[int(r['row'])]
        assert f['sequence']==r['seq'] and int(f['y'])==r['y'] and int(f['second'])==r['t']
    Path('input').mkdir(exist_ok=True)
    np.savez_compressed('input/alfa.npz',**data)
    print(len(ds),int(data['y'].sum()),len(set(data['seq'])),len(set(data['day'])))
