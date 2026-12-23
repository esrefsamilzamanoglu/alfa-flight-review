"""Optional audit of metadata. Reads the original public ALFA archive. The retained CSV is included."""
import pandas as pd,zipfile
m=pd.read_csv('../article/alfa/manifest.csv')
C=pd.read_csv('data/cases.csv')
z=zipfile.ZipFile('../feasibility/processed.zip')
arr=[]
for r in C[C.kind=='active'].itertuples():
    seq='carbonZ_'+r.sequence
    name=f'processed/{seq}/{seq}-emergency_responder-traj_file.csv'
    start=int(m.loc[m.sequence==r.sequence,'start_ns'].iloc[0])
    u=pd.read_csv(z.open(name)) if name in z.namelist() else []
    t=(int(u['%time'].min())-start)*1e-9 if len(u) else None
    arr.append(dict(case=r.case,sequence=r.sequence,label=r.label,available=name in z.namelist(),messages=len(u),first_s=t,relative_to_review=t-r.end_s if t is not None else None,by_review=t is not None and t<=r.end_s))
x=pd.DataFrame(arr);print(x.groupby(['label','available','by_review']).size());print(x.relative_to_review.describe());x.to_csv('data/trajectory_metadata.csv',index=False)
