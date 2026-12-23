"""The html companion is fully offline. Only structured fields are embedded."""
from pathlib import Path
import json,csv,sys
from design import task,guide,schema,prompt
D=Path('data');O=Path('output');delivery=Path('delivery')
delivery.mkdir(exist_ok=True)
def rows(f):return list(csv.DictReader(f.open()))
def jsons(f):return json.loads(f.read_text())
raw=[json.loads(s) for s in (D/'decisions.jsonl').read_text().splitlines()]
partial='--preview' in sys.argv
if not partial:assert len(raw)==1722
pack={p['case']:p for p in jsons(D/'packets.json')}
tasks=jsons(D/'tasks.json')
root=dict(start=task,guide=guide,end=schema,cases=[])
series={}
for c in rows(D/'cases.csv'):
    x=pack[c['case']];k=c['label'];series[k]=series.get(k,0)+1
    x.update(code=k+str(series[k]).zfill(2),sequence=c['sequence'],end_s=int(c['end_s']),p=float(c['score']),label=k,day=c['day'],z=[[float(n) for n in v.split()] for v in x['table'].splitlines()[1:]],reviews={s:{} for s in ['deepseek','qwen','gemma']})
    root['cases'].append(x)
for r in raw:
    x=pack[r['case']]
    assert prompt(x,r['condition'])==tasks[r['position']]['prompt']
    v=r['answer']
    a={n:v.get(n) for n in ['label','confidence','t','channel','value','check','defer']}
    try:a['cell']=bool(a['t'] in range(-8,1) and a['value']==x['z'][int(a['t'])+8][['t','RC','R','PC','P','G','V'].index(a['channel'])] and a['channel']!='t')
    except Exception:a['cell']=False
    x['reviews'][r['model']][r['condition']]=a
html=Path('src/browser.html').read_text().replace('DATAJSON',json.dumps(root,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c'))
((Path('build') if partial else delivery)/'Flight_Reviews.html').write_text(html,encoding='utf8')
print(len(raw),len(html))
