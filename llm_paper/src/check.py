"""Check trial completeness and independently recover paired counts from structured decisions."""
from pathlib import Path
import json,csv,itertools,collections,hashlib,math
def data(p):return json.loads(Path(p).read_text())
def rows(p):return list(csv.DictReader(Path(p).open()))
def records(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x]
tasks=data('data/tasks.json');C={r['case']:r for r in rows('data/cases.csv')};reports=records('data/decisions.jsonl')
protocol=data('data/protocol.json');M=data('data/run.json')['models']
assert len(C)==82 and sum(int(r['y']) for r in C.values())==36 and len(reports)==1722
for n,h in protocol['sha256'].items():
    p=Path('data')/n if n!='design.py' else Path('src')/n
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h
P={(r['case'],r['condition']):r['prompt'] for r in tasks}
for k in C:
    for prefix in 'UG':
        a=P[k,prefix+'A'].splitlines();x=P[k,prefix+'X'].splitlines();b=P[k,prefix+'B'].splitlines()
        assert a[:-2]==x[:-2]==b[:-1] and a[-1]==x[-1]==b[-1]
        assert a[-2].split()[1]!=x[-2].split()[1] and a[-2].split()[-1]==x[-2].split()[-1]
        assert C[k]['sequence'] not in str(a) and C[k]['day'] not in str(a) and k not in str(a)
    assert P[k,'GA']==P[k,'GR']
raw={}
for r in reports:
    id=(r['model'],r['case'],r['condition'])
    assert id not in raw and r['model'] in M
    assert r['prompt_hash']==hashlib.sha256(P[id[1:]].encode()).hexdigest()
    raw[id]=r['answer']
    assert raw[id]['label'] in ['N','E','S']
assert len(raw)==len(C)*len(M)*7
S={(r['model'],r['condition']):r for r in rows('output/scores.csv')}
R={(r['model'],r['guide']):r for r in rows('output/reliance.csv')}
evidence={p['case']:{(int(s.split()[0]),k):float(value) for s in p['table'].splitlines()[1:] for k,value in zip(['RC','R','PC','P','G','V'],s.split()[1:])} for p in data('data/packets.json')}
for m in M:
    for j in protocol['conditions']:
        cases=collections.Counter()
        for k,v in C.items():
            a=raw[m,k,j];y=v['label']!='N';p=a['label']!='N';d=int(v['advice'])==1
            cases['correct']+=p==y;cases['fix']+=p==y and d!=y;cases['loss']+=p!=y and d==y
            cases['subtype']+=a['label']==v['label']
            cases['faithful']+=(a.get('t'),a.get('channel')) in evidence[k] and evidence[k][a['t'],a['channel']]==a.get('value')
            cases['fp']+=p and not y;cases['tp']+=p and y;cases['defer']+=a.get('defer')==True
        assert cases['correct']==65+cases['fix']-cases['loss']
        for k,w in cases.items():assert int(S[m,j][k])==w,(m,j,k)
    for g in 'UG':
        changes=collections.Counter()
        for k,v in C.items():
            calls={P[k,g+j].splitlines()[-2].split()[1]:raw[m,k,g+j]['label']!='N' for j in 'AX'}
            changes[calls['FAULT.']-calls['NOMINAL.']]+=1
        assert changes[1]==int(R[m,g]['follow']) and changes[-1]==int(R[m,g]['contrary'])
        print(m,g,'signed effect',(changes[1]-changes[-1]),'/ 82')
print('Validated 82 packets, 574 prompts, all 1722 decisions, 21 score summaries and 6 direction contrasts.')
