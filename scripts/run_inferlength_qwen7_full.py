"""Download verified official weights, upload, and run isolated full-prompt experiment."""
import concurrent.futures,hashlib,json,os,shlex,subprocess,tarfile,threading,time,traceback
from pathlib import Path
LOCAL=Path(__file__).resolve().parents[1]/'experiments/inferlength_qwen7_fullprompt'
MODEL=Path('/private/tmp/qwen25-7b-instruct-original')
REMOTE='/vllm-workspace/nano-vllm-experiments/inferlength-qwen7-fullprompt-v1'
POD='qwen3-122b-a10b-test911-vllm0290-5-predictor-6bb6d69bd9-9cdrq'
K=['kubectl','--request-timeout=60s','--kubeconfig','/Users/kevin.xu15/.kube/idchl-gpu.kubeconfig.yaml','-n','inference-dc-stg']
REV='a09a35458c702b33eeacc393d103063234e8bc28'
lock=threading.Lock();state={'phase':'starting','files':{},'model_revision':REV,'remote':REMOTE,'started_unix':time.time()}
def update(phase=None,name=None,info=None):
 with lock:
  if phase:state['phase']=phase
  if name:state['files'][name]=info
  p=LOCAL/'status.tmp';p.write_text(json.dumps(state,indent=2));p.replace(LOCAL/'status.json')
def run(args,**kw):return subprocess.run(args,check=True,**kw)
def remote(code):
 return run(K+['exec','-i',POD,'--','/usr/bin/python3','-'],input=code,text=True,capture_output=True).stdout

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 return h.hexdigest()
def download(row):
 name=row['path'];p=MODEL/name;update(name=name,info={'stage':'downloading','expected_bytes':row['size']})
 url='https://hf-mirror.com/Qwen/Qwen2.5-7B-Instruct/resolve/'+REV+'/'+name
 if not p.exists() or p.stat().st_size!=row['size']:
  with (LOCAL/(name+'.download.log')).open('a') as log:
   run(['curl','-fL','-C','-','--retry','4','--retry-all-errors','--connect-timeout','15','--max-time','3600','-o',str(p),url],stdout=log,stderr=log)
 assert p.stat().st_size==row['size'],name
 sha=digest(p)
 if row.get('lfs'):assert sha==row['lfs']['oid'],name
 else:
  b=p.read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==row['oid'],name
 update(name=name,info={'stage':'verified','bytes':row['size'],'sha256':sha})
 return name,sha

def main():
 LOCAL.mkdir(parents=True,exist_ok=True);MODEL.mkdir(exist_ok=True);update('preparing_remote')
 run(K+['cp','/private/tmp/inferlength-qwen7-full-package.tar.gz',POD+':/vllm-workspace/nano-vllm-experiments/inferlength-qwen7-full-package.tar.gz'])
 remote('''from pathlib import Path
import tarfile
root=Path('''+repr(REMOTE)+''');root.mkdir(exist_ok=False)
with tarfile.open(root.parent/'inferlength-qwen7-full-package.tar.gz') as t:t.extractall(root,filter='data')
(root/'model').mkdir()
''')
 rows=[r for r in json.loads(Path('/private/tmp/qwen25-7b-tree.json').read_text()) if r['type']=='file' and r['path']!='.gitattributes']
 update('downloading_model')
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:hashes=dict(pool.map(download,rows))
 (LOCAL/'model-sha256.json').write_text(json.dumps(hashes,indent=2));update('uploading_model')
 for name,sha in hashes.items():
  update(name=name,info={'stage':'uploading','sha256':sha})
  run(K+['cp',str(MODEL/name),POD+':'+REMOTE+'/model/'+name])
  update(name=name,info={'stage':'uploaded','sha256':sha})
 result=remote('''from pathlib import Path
import hashlib,json,subprocess,os
root=Path('''+repr(REMOTE)+''');hashes='''+repr(hashes)+'''
for name,expected in hashes.items():
 h=hashlib.sha256()
 with (root/'model'/name).open('rb') as f:
  while b:=f.read(8*1024*1024):h.update(b)
 assert h.hexdigest()==expected,name
(root/'model-sha256.json').write_text(json.dumps(hashes,indent=2))
python='/vllm-workspace/nano-vllm-experiments/inferlength-original-run-v1/env/bin/python'
env=os.environ.copy();env.update(PYTHONPATH=str(root/'src'),CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
with (root/'tests.log').open('w') as log:subprocess.run([python,'-m','pytest','-q'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
args=[python,'-m','inferlength.cli','train','--data-mode','forelen','--forelen-config','qwen2.5-7b-longseq','--cache-dir',str(root/'hf-cache'),'--model-id',str(root/'model'),'--artifact-dir',str(root/'artifact')]
with (root/'train.log').open('w') as log:p=subprocess.Popen(args,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'train.pid').write_text(str(p.pid));(root/'launch.json').write_text(json.dumps({'pid':p.pid,'args':args,'defaults_unchanged_except_fullprompt_extractor':True},indent=2));print(p.pid)
''')
 state['remote_training_pid']=int(result.strip());update('training')
 while True:
  time.sleep(15)
  status=json.loads(remote('''from pathlib import Path
import json
r=Path('''+repr(REMOTE)+''');pid=(r/'train.pid').read_text();p=Path('/proc')/pid/'cmdline'
print(json.dumps({'live':p.exists() and bool(p.read_bytes()),'artifact':(r/'artifact/metrics.json').exists(),'log_tail':(r/'train.log').read_text()[-1500:]}))
'''))
  state['remote_status']=status;update()
  if not status['live']:
   if not status['artifact']:raise RuntimeError('Training exited without metrics: '+status['log_tail'])
   break
 for name in ['artifact/metrics.json','artifact/manifest.json','launch.json','experiment.json','fullprompt.patch','tests.log']:
  run(K+['cp',POD+':'+REMOTE+'/'+name,str(LOCAL/name.replace('/','-'))])
 update('complete')
if __name__=='__main__':
 try:main()
 except Exception:
  state['failure']=traceback.format_exc();update('failed');raise
