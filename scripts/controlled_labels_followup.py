"""Automatically train after all controlled-label shards finish successfully."""
import json,time,pathlib,hashlib,subprocess,os,sys
root=pathlib.Path('/vllm-workspace/nano-vllm-experiments');labels=root/'qwen3-controlled-labels-v1';out=root/'controlled-followup-v2';out.mkdir(exist_ok=False)
def status(phase,**kw):(out/'status.json').write_text(json.dumps({'phase':phase,'time':time.time(),'test_accessed':False,**kw},indent=2))
try:
 jobs=[j for j in json.loads((root/'wave2_jobs.json').read_text()) if j['task']=='controlled_labels']
 status('waiting_for_labels')
 while True:
  complete=all((labels/f'{split}-{i}.complete.json').exists() for split in ['train','eval'] for i in range(4))
  if complete:break
  for j in jobs:
   if not (labels/f"eval-{j['shard']}.complete.json").exists():
    try:os.kill(j['pid'],0)
    except ProcessLookupError:raise RuntimeError(f"Label worker {j['shard']} exited without completion; inspect its log")
  time.sleep(30)
 data=out/'data';data.mkdir();seen=set();manifest={}
 for split,n in [('train',5000),('eval',1000)]:
  rows=[]
  for i in range(4):
   c=json.loads((labels/f'{split}-{i}.config.json').read_text());assert c['thinking'] is True and c['temperature']==0 and c['max_tokens']==16384
   p=labels/f'{split}-{i}.jsonl';m=json.loads((labels/f'{split}-{i}.complete.json').read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==m['sha256'];rows.extend(json.loads(x) for x in p.open())
  assert len(rows)==n
  for r in rows:
   k=' '.join(r['prompt'].lower().split());assert k not in seen;seen.add(k)
  p=data/f'{split}.jsonl';p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows));manifest[split]={'n':n,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
 (data/'manifest.json').write_text(json.dumps(manifest,indent=2))
 board=[]
 for name,loss,tuning,lr in [('huber_lora','huber','lora','1e-4'),('l1_lora','l1','lora','3e-5'),('huber_full','huber','full','1e-5')]:
  while int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())>=100:status('waiting_for_gpu1');time.sleep(30)
  command=[sys.executable,'-u',str(root/'gemma_length_regression_v2.py'),'--data',str(data),'--output',str(out/name),'--epochs','6','--patience','2','--pooling','last_mean','--loss',loss,'--tuning',tuning,'--lr',lr,'--head-lr','0.0003']
  status('training',trial=name,command=command)
  with (out/(name+'.log')).open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='1'))
  best=json.loads((out/name/'best.json').read_text());board.append(dict(run=name,**best));(out/'leaderboard.json').write_text(json.dumps(board,indent=2))
  if best['mae']<100 and best['acc50']>=.45 and best['acc100']>=.65:status('validation_pass_requires_sealed_test',best=best);break
 else:status('wave_complete_requires_diagnosis',best=min(board,key=lambda x:x['mae']))
except Exception:
 import traceback
 status('failed',traceback=traceback.format_exc());raise
