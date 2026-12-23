"""Independent EVREN calls. Needs explicit --live. No key material or private reasoning is persisted."""
import os,sys,urllib.error,urllib.request,json,time,hashlib,threading,concurrent.futures as cf,datetime,random
from pathlib import Path
repo=next(path for path in Path(__file__).resolve().parents if (path/'replay.py').exists())
root=repo/'build'/'llm_paper'
private=repo/'private-run'
M={m: os.environ.get('EVREN_MODEL_'+m.upper()) for m in ('deepseek','qwen','gemma')}
params=dict(temperature=0,top_p=1,stream=False,evren_tools=False,thinking=False,response_format={'type':'json_object'},max_tokens=240)
def sha(x):return hashlib.sha256(x).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
def lines(p):return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines()] if p.exists() else []
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def add(p,d):
    with p.open('a',encoding='utf8') as f:f.write(json.dumps(d,ensure_ascii=False,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
class SafeTransport(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a):return None
class Service:
    def __init__(self):
        self._key=os.environ.get('EVREN_API_KEY')
        self.base=os.environ.get('EVREN_API_BASE','').rstrip('/')
        if not self.base.startswith('https://'):
            raise RuntimeError('Configure EVREN_API_BASE with an HTTPS API base URL')
        if not all(M.values()) or len(set(M.values()))!=3:
            raise RuntimeError('Configure EVREN_MODEL_DEEPSEEK, EVREN_MODEL_QWEN and EVREN_MODEL_GEMMA')
        if not self._key:raise RuntimeError('Configure EVREN_API_KEY')
    def send(self,path,body=None):
        payload=json.dumps(body).encode() if body else None
        req=urllib.request.Request(self.base+'/'+path,data=payload,headers={'x-api-key':self._key,'Content-Type':'application/json'})
        with urllib.request.build_opener(SafeTransport).open(req,timeout=115 if body else 20) as r:return json.load(r),r.headers
def main():
    if not (root/'data/tasks.json').is_file():raise SystemExit('Run python replay.py --quick first')
    os.chdir(root)
    tasks=load('data/tasks.json');pro=load('data/protocol.json')
    assert len(tasks)==574 and sha(Path('data/tasks.json').read_bytes())==pro['sha256']['tasks.json']
    if '--live' not in sys.argv:print('Offline, scheduled prompts per model:',len(tasks));return
    if not __debug__: raise RuntimeError('Run Python with assertions enabled')
    c=Service()
    q=c.send('quota')[0];t=c.send('terms/status')[0]
    assert t['accepted'] and not t.get('key_owner_mismatch') and q['concurrency_limit']>=8
    assert float(q['remaining_cr'])>=5 and q['daily_remaining_tokens']>2200000 and q['cap']>=2200000
    listing={m['id']:m for m in c.send('models')[0]['data'] if m['id'] in M.values()}
    assert len(listing)==3
    workers={'deepseek':2,'qwen':3,'gemma':3}
    for name,model in M.items():
        cap=c.send('quota?model='+model)[0]['model_concurrency_limit']
        if cap:workers[name]=min(cap,workers[name])
        pr=listing[model]['pricing']
        assert pr['currency']=='CR' and pr['prompt_token_price']<=.00000057 and pr['completion_token_price']<=.00000227 and pr['peak']['multiplier']<=2
    manifest={'models':M,'params':params,'n':len(tasks),'workers':workers,'protocol_hash':sha(Path('data/protocol.json').read_bytes())}
    private.mkdir(exist_ok=True)
    mpath=private/'run.json'
    if mpath.exists():assert manifest==load(mpath)
    else:save(mpath,manifest)
    raw=private/'responses.jsonl'
    done={(r['model'],r['case'],r['condition']) for r in lines(raw)}
    print(now(),len(done),'already saved. workers',workers,flush=True)
    mutex=threading.Lock()
    stop=threading.Event()
    def call(n,pos,it):
        if stop.is_set():return
        mid=M[n];msg=it['prompt']
        body=dict(model=mid,messages=[{'role':'user','content':msg}],**params)
        meta=dict(model=n,position=pos,case=it['case'],condition=it['condition'],prompt_hash=sha(msg.encode()))
        for trial in range(5):
            if stop.is_set():return
            t0=time.perf_counter();meta.update(attempt=trial+1)
            try:resp,h=c.send('chat/completions',body)
            except urllib.error.HTTPError as e:
                with mutex:add(private/'errors.jsonl',dict(meta,status=e.code))
                if e.code==429:time.sleep(max(3*2**trial,float(e.headers.get('Retry-After',0))));continue
                if e.code>=500:time.sleep(5);return
                stop.set();raise RuntimeError('HTTP '+str(e.code)) from None
            except (OSError,TimeoutError) as e:
                with mutex:add(private/'errors.jsonl',dict(meta,status=type(e).__name__))
                return
            dt=round(1000*(time.perf_counter()-t0),1);r=resp['choices'][0];u=resp.get('usage') or {};v=r['message'].get('content') or ''
            if '<think>' in v.lower():v=''
            result=dict(meta,latency_ms=dt,visible=v,finish=r.get('finish_reason'),model_returned=resp['model'],version=resp.get('model_version') or resp.get('system_fingerprint'),input_tokens=u.get('prompt_tokens'),output_tokens=u.get('completion_tokens'),total_tokens=u.get('total_tokens'),cached=(u.get('prompt_tokens_details') or {}).get('cached_tokens'))
            with mutex:
                add(raw,result)
                done.add((n,it['case'],it['condition']))
                if len(done)%50==0 or len(done)<=3:print(now(),len(done),n,dt,result['total_tokens'],flush=True)
                if result['model_returned']!=mid or (result['total_tokens'] or 0)>1280:stop.set();raise RuntimeError('Unexpected model or token use')
            return
    def one(n):
        queue=list(enumerate(tasks))
        random.Random(616+list(M).index(n)).shuffle(queue)
        with cf.ThreadPoolExecutor(max_workers=workers[n]) as pool:
            jobs=[pool.submit(call,n,k,j) for k,j in queue if (n,j['case'],j['condition']) not in done]
            for job in cf.as_completed(jobs):job.result()
    with cf.ThreadPoolExecutor(3) as p:list(p.map(one,M))
    print('saved',len(done),flush=True)
if __name__=='__main__':main()
