"""ALFA causal 10 Hz flight tensors. Requires numpy and the unmodified CMU ZIP."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,zipfile,csv,io,json,sys
import numpy as np

HERE=Path(__file__).resolve().parent
ARC=HERE.parent.parent/'feasibility'/'processed.zip'
ALIGNMENT=HERE/'alignment.csv'
DATA=HERE/'data'
SEC=10**9
STEP=SEC//10
SHA='02562756b9428aa24fbd27105f91687b38541ced8d5432766c14176573d0b4c9'
AXES=('roll','pitch','yaw')
IMU=['field.'+name+'.'+ax for name in ('angular_velocity','linear_acceleration') for ax in 'xyz']
FRD=np.array([1,-1,-1,1,-1,-1],dtype=float)
X_NAMES=['gyro_'+ax+'_radps' for ax in 'xyz']+['accel_'+ax+'_mps2' for ax in 'xyz']
CTX_NAMES=[f'{a}_{v}_deg' for a in AXES for v in ('cmd','meas')]+[a+'_err_deg' for a in AXES]+['groundspeed_mps','climb_mps']
CHANNELS=['imu-data_raw','nav_info-roll','nav_info-pitch','nav_info-yaw','vfr_hud']
TTL_MS=[250,250,250,250,800]
def check_arc():
    with ARC.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    if h.hexdigest()!=SHA:raise ValueError("Archive checksum mismatched")
def load(z,key,fields,frame=None):
    with io.TextIOWrapper(z.open(key),newline='') as f:
        rows=csv.reader(f)
        head=next(rows)
        t_idx=head.index('%time')
        if frame:frame_idx=head.index('field.header.frame_id')
        ids=[head.index(x) for x in fields]
        t=[];x=[]
        for row in rows:
            if frame:assert row[frame_idx]==frame,(key,row[frame_idx])
            t.append(int(row[t_idx]))
            x.append([float(row[i]) for i in ids])
    t=np.asarray(t,dtype=np.int64);x=np.array(x,dtype=float)
    assert np.isfinite(x).all() and len(t)>0 and (np.diff(t)>=0).all(),key
    return t,x

def causal(t,x,grid,ttl_ms):
    """No interpolation. The last available observation expires at a fixed age."""
    idx=t.searchsorted(grid,side='right')-1
    age=grid-t[np.maximum(0,idx)]
    valid=(idx>=0)&(age<=ttl_ms*10**6)
    val=x[np.maximum(0,idx)].copy()
    val[~valid]=np.nan
    assert (age[valid]>=0).all()
    age=age.astype('float64')/SEC
    age[idx<0]=np.nan
    return val,age,valid

def wrap_deg(a):
    return (a+180.)%360.-180.
def frame_check(x,ctx):
    """Offline sign check only. Euler angle derivatives compared to body rates."""
    a=ctx[:,[1,3,5]]
    delta=np.deg2rad(wrap_deg(a[2:]-a[:-2]))/0.2
    dr,dp,dy=delta.T
    roll,pitch=np.deg2rad(a[1:-1,:2]).T
    c,s=np.cos(roll),np.sin(roll)
    pqr=np.column_stack([dr-dy*np.sin(pitch),dp*c+dy*s*np.cos(pitch),-dp*s+dy*c*np.cos(pitch)])
    ok=np.isfinite(pqr).all(axis=1)&np.isfinite(x[1:-1,:3]).all(axis=1)
    return np.column_stack([x[1:-1,:3],pqr])[ok]
def write_csv(file,rows):
    with (HERE/file).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def main():
    check_arc()
    DATA.mkdir(exist_ok=True)
    old=defaultdict(list)
    with ALIGNMENT.open(encoding='utf-8') as f:
        for p in csv.DictReader(f):
            old[p['sequence']].append((int(p['row']),int(p['second']),int(p['y'])))
    manifest=[];audit=[];faults=[];cross=[];frames=[];rawz=[];labels=[];validity=[]
    with zipfile.ZipFile(ARC) as z:
        names=z.namelist()
        for f in sorted(k for k in names if k.endswith('-mavros-imu-data_raw.csv')):
            stub=f.removesuffix('-mavros-imu-data_raw.csv')
            sequence=stub.split('/')[-1].removeprefix("carbonZ_")
            if 'no_ground_truth' in sequence:continue
            day=sequence[:10];rec=sequence[:19]
            t0,x0=load(z,f,IMU,'base_link')
            rawz.append(x0[:,5])
            start=int(t0[0]);end=int(t0[-1])
            grid=np.arange(start,end+1,STEP,dtype=np.int64)
            t=(grid-start).astype('float64')/SEC
            assert grid[-1]<=end
            chirps=[(t0,x0*FRD)]
            for axis in AXES:
                chirps.append(load(z,stub+'-mavros-nav_info-'+axis+'.csv',['field.commanded','field.measured'],'NED'))
            chirps.append(load(z,stub+'-mavros-vfr_hud.csv',['field.groundspeed','field.climb']))
            vals=[];ages=[];valid=[];within=np.ones(len(grid),bool)
            for k,(ts,data),ttl in zip(CHANNELS,chirps,TTL_MS):
                v,age,ok=causal(ts,data,grid,ttl)
                vals.append(v);ages.append(age);valid.append(ok)
                within&=(grid>=ts[0])&(grid<=ts[-1])
                audit.append(dict(sequence=sequence,channel=k,n_raw=len(ts),hz=(len(ts)-1)*SEC/(ts[-1]-ts[0]),
                                  max_gap_ms=np.diff(ts).max()/1.e6,before_start=int((grid<ts[0]).sum()),after_end=int((grid>ts[-1]).sum()),
                                  ttl_ms=ttl,n_invalid=int((~ok).sum()),n_stale=int(np.sum((grid>=ts[0])&(~ok))),
                                  max_held_ms=float(np.max(age[ok]))*1000,n_zero_diff=int((np.diff(ts)==0).sum())))
            age=np.column_stack(ages)
            valid=np.column_stack(valid)
            x=vals[0]
            angles=np.column_stack(vals[1:4])
            ctx=np.column_stack([angles,wrap_deg(angles[:,::2]-angles[:,1::2]),vals[4]])
            xvalid=valid[:,0]; cvalid=valid[:,1:].all(axis=1)
            frames.append(frame_check(x,ctx))
            assert np.all(cvalid==np.isfinite(ctx).all(axis=1)) and np.all(xvalid==np.isfinite(x).all(axis=1))
            spans=[]
            for key in names:
                if not key.startswith(stub+'-failure_status-') or not key.endswith('.csv'):continue
                ts,yy=load(z,key,['field.data'])
                assert yy.min()>0 and np.diff(ts).max()<600_000_000
                spans.append((int(ts[0]),int(ts[-1])))
                faults.append(dict(sequence=sequence,channel=key.split('failure_status-')[-1][:-4],
                                   first_s=(int(ts[0])-start)/SEC,last_s=(int(ts[-1])-start)/SEC,
                                   codes=','.join(str(int(z)) for z in sorted(set(yy.ravel()))),
                                   messages=len(ts),max_gap_ms=np.max(np.diff(ts))/1.e6))
            assert bool(spans)==('no_failure' not in sequence)
            y=np.zeros(len(t),np.int8)
            onset=np.nan
            if spans:
                first=min(lo for lo,hi in spans);onset=(first-start)/SEC
                y[grid>=first-200_000_000]=-1
                for lo,hi in spans:y[(grid>=lo)&(grid<=hi)]=1
            labels.append(y)
            family='healthy' if not spans else 'engine' if 'engine_failure' in sequence else 'surface'
            pilot_row=np.full(len(t),-1,dtype=np.int32)
            for rid,second,label in old[sequence]:
                j=second*10
                assert t[j]==float(second) and y[j]==label,(sequence,second,label)
                pilot_row[j]=rid
                cross.append(dict(row=rid,sequence=sequence,second=second,sample=j,y=label,x_valid=int(xvalid[j]),ctx_valid=int(cvalid[j]),within_all_streams=int(within[j])))
            file=DATA/(sequence+'.npz')
            np.savez_compressed(file,x=x.astype('float32'),ctx=ctx.astype('float32'),t=t,y=y,onset_s=onset,
                                x_valid=xvalid,ctx_valid=cvalid,within_all_streams=within,age_s=age.astype('float32'),
                                pilot_row=pilot_row,channel_valid=valid,sequence=sequence,recording=rec,day=day,family=family,
                                x_names=X_NAMES,ctx_names=CTX_NAMES,age_names=CHANNELS)
            validity.append(valid)
            manifest.append(dict(sequence=sequence,file=file.relative_to(HERE).as_posix(),day=day,recording=rec,family=family,
                                 onset_s=onset if spans else '',n=len(t),start_ns=start,end_ns=end,duration_s=(end-start)/SEC,
                                 n_raw_imu=len(t0),n_positive=int((y==1).sum()),n_negative=int((y==0).sum()),n_ambiguous=int((y<0).sum()),
                                 n_invalid_imu=int((~xvalid).sum()),n_invalid_ctx=int((~cvalid).sum()),n_pilot=len(old[sequence]),
                                 n_pilot_ctx_invalid=int(((pilot_row>=0)&(~cvalid)).sum()),
                                 n_pilot_past_end=int(((pilot_row>=0)&(~within)).sum())))
    manifest.sort(key=lambda r:r['sequence'])
    cross.sort(key=lambda r:r['row'])
    assert [x['row'] for x in cross]==list(range(4625)) and sum(x['y'] for x in cross)==766
    assert len(manifest)==len(old)==46
    overlaps=[dict(left=a['sequence'],right=b['sequence'],overlap_s=(min(a['end_ns'],b['end_ns'])-max(a['start_ns'],b['start_ns']))/SEC)
              for i,a in enumerate(manifest) for b in manifest[i+1:]
              if min(a['end_ns'],b['end_ns'])>=max(a['start_ns'],b['start_ns'])]
    print('Overlap pairs:',len(overlaps),overlaps[:2])
    assert all(x['left'][:10]==x['right'][:10] for x in overlaps)
    if overlaps:write_csv('clock_overlaps.csv',overlaps)
    write_csv('manifest.csv',manifest)
    write_csv('channel_qc.csv',audit)
    write_csv('fault_intervals.csv',faults)
    write_csv('pilot_alignment.csv',cross)
    corr=np.diag(np.corrcoef(np.vstack(frames).T)[:3,3:])
    vz=np.concatenate(rawz)
    Y=np.concatenate(labels);V=np.vstack(validity)
    summary=dict(source='https://doi.org/10.1184/R1/12707963',file_id=24095870,sha256=SHA,grid_hz=10,
                 frame='FRD',x_names=X_NAMES,ctx_names=CTX_NAMES,age_names=CHANNELS,ttl_ms=TTL_MS,
                 clock_overlap_pairs=len(overlaps),sequences=len(manifest),families=dict(Counter(row['family'] for row in manifest)),
                 days=dict(Counter(row['day'] for row in manifest)),recordings=len({x['recording'] for x in manifest}),
                 raw_imu_rows=len(vz),duration_sec=sum(d['duration_s'] for d in manifest),
                 samples=len(Y),label_count={str(i):int((Y==i).sum()) for i in (-1,0,1)},
                 valid_all=int(V.all(1).sum()),valid_imu=int(V[:,0].sum()),invalid_ctx=int((~V[:,1:].all(1)).sum()),
                 pilot_matches=len(cross),pilot_positive=sum(x['y'] for x in cross),
                 pilot_fresh_ctx=sum(x['ctx_valid'] for x in cross),pilot_within_all_streams=sum(x['within_all_streams'] for x in cross),
                 max_gap_ms={k:float(max(q['max_gap_ms'] for q in audit if q['channel']==k)) for k in CHANNELS},
                 median_hz={k:float(np.median([q['hz'] for q in audit if q['channel']==k])) for k in CHANNELS},
                 median_raw_flu_az=float(np.median(vz)),median_frd_az=float(np.median(-vz)),
                 gyro_vs_euler_derivative_corr=corr.tolist())
    (HERE/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
