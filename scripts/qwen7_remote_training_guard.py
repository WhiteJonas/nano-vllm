"""Start exactly once after independently verified model transfer, persist exit status."""
import hashlib,json,os,subprocess,time,traceback
from pathlib import Path
ROOT=Path('/vllm-workspace/nano-vllm-experiments/inferlength-qwen7-fullprompt-v1')
def save(data):
 p=ROOT/'guard-status.tmp';p.write_text(json.dumps(data,indent=2));p.replace(ROOT/'guard-status.json')
def main():
 save({'phase':'waiting_for_verified_transfer'})
 while not (ROOT/'transfer-verified.json').exists():time.sleep(15)
 hashes=json.loads((ROOT/'transfer-verified.json').read_text())
 for name,expected in hashes.items():
  h=hashlib.sha256()
  with (ROOT/'model'/name).open('rb') as f:
   while b:=f.read(8388608):h.update(b)
  assert h.hexdigest()==expected,name
 save({'phase':'tests'})
 python='/vllm-workspace/nano-vllm-experiments/inferlength-original-run-v1/env/bin/python'
 env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'src'),CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
 with (ROOT/'tests.log').open('w') as log:subprocess.run([python,'-m','pytest','-q'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 assert not (ROOT/'train.pid').exists(),'Existing training must be inspected before a restart'
 args=[python,'-m','inferlength.cli','train','--data-mode','forelen','--forelen-config','qwen2.5-7b-longseq','--cache-dir',str(ROOT/'hf-cache'),'--model-id',str(ROOT/'model'),'--artifact-dir',str(ROOT/'artifact')]
 with (ROOT/'train.log').open('w') as log:
  p=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  (ROOT/'train.pid').write_text(str(p.pid));(ROOT/'launch.json').write_text(json.dumps({'pid':p.pid,'args':args,'defaults_unchanged_except_fullprompt_extractor':True},indent=2))
  save({'phase':'training','pid':p.pid});code=p.wait()
 assert code==0,f'Training failed with exit {code}; see train.log'
 metrics=json.loads((ROOT/'artifact/metrics.json').read_text());save({'phase':'complete','metrics':metrics['metrics'],'best_epoch':metrics['history']['best_epoch'],'epochs_trained':metrics['history']['epochs_trained']})
except_marker=None
if __name__=='__main__':
 try:main()
 except Exception:save({'phase':'failed','traceback':traceback.format_exc()});raise
