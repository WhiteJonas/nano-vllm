"""Upload this experiment's files with resumable hash-verified chunks."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
local=Path(sys.argv[1]);remote=sys.argv[2];pod=sys.argv[3]
k=['kubectl','--request-timeout=180s','--kubeconfig','/Users/kevin.xu15/.kube/idchl-gpu.kubeconfig.yaml','-n','inference-dc-stg','exec','-i',pod,'--','python3','-c']
def call(code,payload=b''):
    p=subprocess.run(k+[code],input=payload,capture_output=True,timeout=240)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-1500:])
    return json.loads(p.stdout)
for name in ['candidates.jsonl.gz','sources.json']:
    path=local/name;dest=remote+'/'+name;data=path.read_bytes()
    state=call('from pathlib import Path;import hashlib,json;p=Path('+repr(dest)+');p.parent.mkdir(parents=True,exist_ok=True);b=p.read_bytes() if p.exists() else b"";print(json.dumps(dict(n=len(b),sha=hashlib.sha256(b).hexdigest())))')
    offset=state['n'];assert hashlib.sha256(data[:offset]).hexdigest()==state['sha'] and offset<=len(data)
    while offset<len(data):
        chunk=data[offset:offset+8*1024*1024];digest=hashlib.sha256(chunk).hexdigest()
        code='''import sys,hashlib,json,os
from pathlib import Path
p=Path(DEST);b=sys.stdin.buffer.read();offset=OFFSET;n=N
assert len(b)==n and hashlib.sha256(b).hexdigest()==DIGEST
current=p.stat().st_size if p.exists() else 0
if current==offset+n:
 with p.open('rb') as f:f.seek(offset);assert hashlib.sha256(f.read(n)).hexdigest()==DIGEST
else:
 assert current==offset,(current,offset)
 with p.open('ab') as f:f.write(b);f.flush();os.fsync(f.fileno())
print(json.dumps(dict(n=offset+n)))
'''.replace('DEST',repr(dest)).replace('OFFSET',str(offset)).replace('DIGEST',repr(digest)).replace('N',str(len(chunk)))
        for attempt in range(8):
            try:assert call(code,chunk)['n']==offset+len(chunk);break
            except Exception:
                if attempt==7:raise
                time.sleep(10)
        offset+=len(chunk);print(name,offset,len(data),flush=True)
    actual=call('import hashlib,json;print(json.dumps(dict(sha=hashlib.sha256(open('+repr(dest)+',"rb").read()).hexdigest())))')
    assert actual['sha']==hashlib.sha256(data).hexdigest()
print('ALL VERIFIED',flush=True)
