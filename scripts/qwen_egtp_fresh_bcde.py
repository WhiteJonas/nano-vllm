"""Re-extract Qwen3 full-prompt features, then train independent B/C/D/E heads."""
import hashlib,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path

ROOT=Path('/vllm-workspace/nano-vllm-experiments/qwen3-egtp-fresh-bcde-v2')
def save(p,obj):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)
def launch(args,gpu,log):
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
 with log.open('w') as f:return subprocess.Popen([sys.executable,'-u']+args,env=env,stdout=f,stderr=subprocess.STDOUT)
def wait_all(children):
 while any(p.poll() is None for p in children):
  if any(p.poll() not in (None,0) for p in children):
   for p in children:
    if p.poll() is None:p.terminate()
   for p in children:p.wait()
   raise RuntimeError('Child failed; inspect logs')
  time.sleep(5)
 assert all(p.returncode==0 for p in children)
def main():
 ROOT.mkdir(exist_ok=False);features=ROOT/'features';features.mkdir()
 for name in ['qwen_egtp_fresh_bcde.py','qwen_egtp_train.py','qwen_egtp_head_trials.py','inferlength_upstream_head.py']:
  shutil.copy2(Path(__file__).with_name(name),ROOT/name)
 save(ROOT/'config.json',{'fresh_feature_extraction':True,'old_feature_cache_read':False,'model':'/dc-hl/share_model_zoo/Qwen/Qwen3-8B','prompt':'complete native thinking template; no truncation','train_rows':20000,'eval_rows':1000,'head_initialization':'fresh seed42 per trial; no checkpoint initialization','test_accessed':False})
 started=time.time();jobs=[];children=[]
 for shard,gpu in enumerate([1,2]):
  p=launch([str(ROOT/'qwen_egtp_train.py'),'--stage','extract','--output',str(features),'--shard',str(shard),'--world','2','--chunk','64'],gpu,features/f'extract-{shard}.log')
  children.append(p);jobs.append({'pid':p.pid,'shard':shard,'gpu':gpu})
 save(ROOT/'extraction-jobs.json',jobs);save(ROOT/'status.json',{'phase':'fresh_feature_extraction','started_unix':started})
 wait_all(children)
 counts={'train':0,'eval':0}
 for i in range(2):
  meta=json.loads((features/f'extract-complete-{i}.json').read_text())
  for split in counts:counts[split]+=meta['rows'][split]
 assert counts=={'train':20000,'eval':1000}
 save(features/'complete.json',{'stage':'fresh_feature_extraction','rows':counts,'elapsed_seconds':time.time()-started,'test_accessed':False,'feature_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in features.glob('*-features-*.pt')}})
 jobs=[];children=[]
 for letter,bins,kl,gpu in [('B',329,.95,1),('C',329,.5,2),('D',64,.5,3),('E',20,.5,4)]:
  out=ROOT/letter
  p=launch([str(ROOT/'qwen_egtp_head_trials.py'),'--features',str(features),'--output',str(out),'--bins',str(bins),'--kl-weight',str(kl),'--lr','2e-5'],gpu,ROOT/f'{letter}.log')
  children.append(p);jobs.append({'trial':letter,'pid':p.pid,'gpu':gpu,'bins':bins,'kl_weight':kl,'lr':2e-5,'mse_scale':1000})
 save(ROOT/'training-jobs.json',jobs);save(ROOT/'status.json',{'phase':'parallel_head_training','jobs':jobs})
 wait_all(children)
 report=[];hashes=[]
 for j in jobs:
  out=ROOT/j['trial'];cfg=json.loads((out/'config.json').read_text());done=json.loads((out/'complete.json').read_text());hashes.append(cfg['feature_sha256']);report.append(j|{'result':done,'config':cfg})
 assert all(h==hashes[0] for h in hashes)
 save(ROOT/'complete.json',{'elapsed_seconds':time.time()-started,'test_accessed':False,'shared_new_features_verified':True,'trials':report});save(ROOT/'status.json',{'phase':'complete','elapsed_seconds':time.time()-started})
if __name__=='__main__':
 try:main()
 except Exception:
  if ROOT.exists():save(ROOT/'failure.json',{'traceback':traceback.format_exc()})
  raise
