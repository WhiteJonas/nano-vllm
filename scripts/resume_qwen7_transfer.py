"""Resume verified prefixes and transfer SHA256-checked chunks; never trust cp success."""
import concurrent.futures,hashlib,json,os,subprocess,threading,time,traceback
from pathlib import Path
from run_inferlength_qwen7_full import LOCAL,MODEL,REMOTE,POD
K=['kubectl','--request-timeout=180s','--kubeconfig','/Users/kevin.xu15/.kube/idchl-gpu.kubeconfig.yaml','-n','inference-dc-stg','exec','-i',POD,'--','/usr/bin/python3','-c']
lock=threading.Lock();status={'phase':'resuming_transfer','files':{},'started_unix':time.time()}
def save(name=None,info=None):
 with lock:
  if name:status['files'][name]=info
  p=LOCAL/'resume-status.tmp';p.write_text(json.dumps(status,indent=2));p.replace(LOCAL/'resume-status.json')
def call(code,payload=b''):
 result=subprocess.run(K+[code],input=payload,capture_output=True,timeout=240)
 if result.returncode:raise RuntimeError(result.stderr.decode(errors='replace')[-1500:])
 return json.loads(result.stdout)
def file_state(name):
 return call("from pathlib import Path\nimport hashlib,json\np=Path("+repr(REMOTE+'/model/'+name)+")\nh=hashlib.sha256()\nif p.exists():\n with p.open('rb') as f:\n  while b:=f.read(8388608):h.update(b)\nprint(json.dumps({'size':p.stat().st_size if p.exists() else 0,'sha':h.hexdigest()}))")
def local_hash(p,n):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while n:
   b=f.read(min(n,8388608));assert b;n-=len(b);h.update(b)
 return h.hexdigest()
def send(name,expected):
 p=MODEL/name;total=p.stat().st_size;assert local_hash(p,total)==expected
 remote=file_state(name);offset=remote['size'];assert offset<=total
 assert local_hash(p,offset)==remote['sha'],f'Existing prefix differs: {name}; preserving file'
 with p.open('rb') as f:
  f.seek(offset)
  while offset<total:
   chunk=f.read(16*1024*1024);sha=hashlib.sha256(chunk).hexdigest();size=len(chunk)
   save(name,{'verified_bytes':offset,'total':total,'stage':'transferring'})
   code="""import sys,hashlib,json,os
from pathlib import Path
p=Path(PATH);offset=OFFSET;n=SIZE;sha=SHA
b=sys.stdin.buffer.read()
assert len(b)==n and hashlib.sha256(b).hexdigest()==sha,'Received incomplete or corrupt chunk'
current=p.stat().st_size if p.exists() else 0
if current==offset+n:
 with p.open('rb') as f:f.seek(offset);assert hashlib.sha256(f.read(n)).hexdigest()==sha
else:
 assert current==offset,(current,offset)
 with p.open('ab') as f:f.write(b);f.flush();os.fsync(f.fileno())
print(json.dumps({'verified_offset':offset+n}))
""".replace('PATH',repr(REMOTE+'/model/'+name)).replace('OFFSET',str(offset)).replace('SIZE',str(size)).replace('SHA',repr(sha))
   for attempt in range(8):
    try:
     result=call(code,chunk);assert result['verified_offset']==offset+size;break
    except Exception as e:
     save(name,{'verified_bytes':offset,'total':total,'stage':'retrying','attempt':attempt+1,'error':str(e)})
     if attempt==7:raise
     time.sleep(min(5*(attempt+1),30))
   offset+=size
 final=file_state(name);assert final=={'size':total,'sha':expected}
 save(name,{'verified_bytes':total,'total':total,'stage':'complete','sha256':expected})
def main():
 save();hashes=json.loads((LOCAL/'model-sha256.json').read_text())
 # Check complete files first; concurrent missing weight streams remain independent.
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  futures=[pool.submit(send,n,h) for n,h in hashes.items()]
  for f in futures:f.result()
 status['phase']='all_remote_files_verified';save()
 call("from pathlib import Path\nimport json\np=Path("+repr(REMOTE+'/transfer-verified.json')+")\np.write_text("+repr(json.dumps(hashes,indent=2))+")\nprint(json.dumps({'ready':True}))")
if __name__=='__main__':
 try:main()
 except Exception:
  status['phase']='failed';status['failure']=traceback.format_exc();save();raise
