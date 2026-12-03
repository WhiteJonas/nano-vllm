"""Persistent validation-only experiment queue; never accesses final test data."""
import argparse,fcntl,json,os,subprocess,sys,time,traceback
from pathlib import Path

def write(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)
def meets(m):return m['mae']<100 and m['acc50']>=.45 and m['acc100']>=.65

def main(a):
 root=Path(a.root);root.mkdir(parents=True,exist_ok=True)
 lock=(root/'controller.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 parent=Path(a.parent);source=parent/'gemma3-270m-it-length-20261117-143927/data'
 initial=parent/'gemma-regression-qwen3-v1'
 def status(phase,**kw):write(root/'status.json',dict(phase=phase,unix_time=time.time(),test_accessed=False,**kw))
 status('waiting_for_initial_run')
 while not (initial/'complete.json').exists():
  if (root/'STOP').exists():status('stopped_by_file');return
  progress=initial/'progress.json'
  if progress.exists() and time.time()-progress.stat().st_mtime>1800:raise RuntimeError('Initial run stalled; inspect logs before restarting')
  time.sleep(20)
 plan=[
  dict(name='l1_last_lr1e4',loss='l1',pooling='last',lr=1e-4,head_lr=.0003,rank=16,dropout=.05),
  dict(name='huber_lastmean_lr1e4',loss='huber',pooling='last_mean',lr=1e-4,head_lr=.0003,rank=16,dropout=.05),
  dict(name='l1_lastmean_lr3e5',loss='l1',pooling='last_mean',lr=3e-5,head_lr=.0003,rank=16,dropout=.05),
  dict(name='l1_rank32_lr1e4',loss='l1',pooling='last_mean',lr=1e-4,head_lr=.0003,rank=32,dropout=.1)]
 write(root/'plan.json',{'data':str(source),'selection':'minimum validation MAE; all three thresholds required for success','trials':plan,'test_policy':'Existing test previously inspected; fresh independent test required before any final success claim','epochs':8,'early_stop_patience':3})
 board=[dict(run=str(initial),**json.loads((initial/'best.json').read_text()))]
 for trial in plan:
  write(root/'leaderboard.json',sorted(board,key=lambda r:r['mae']))
  if any(meets(m) for m in board):status('validation_target_met_requires_fresh_test',best=min(board,key=lambda m:m['mae']));return
  if (root/'STOP').exists():status('stopped_by_file');return
  out=root/trial['name']
  if (out/'complete.json').exists():board.append(dict(run=str(out),**json.loads((out/'best.json').read_text())));continue
  if out.exists():raise RuntimeError('Incomplete prior run exists: '+str(out))
  # Do not take a GPU already occupied by another job.
  while True:
   used=int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
   if used<100:break
   status('waiting_for_free_gpu',used_mib=used)
   if (root/'STOP').exists():status('stopped_by_file');return
   time.sleep(20)
  cmd=[sys.executable,'-u',str(parent/'gemma_length_regression_v2.py'),'--data',str(source),'--output',str(out),'--epochs','8','--patience','3']
  for k,v in trial.items():
   if k!='name':cmd.extend(['--'+k.replace('_','-'),str(v)])
  status('training',trial=trial,command=cmd)
  with (root/(trial['name']+'.log')).open('w') as log:
   proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu)))
   write(root/'child.json',{'pid':proc.pid,'run':str(out),'command':cmd})
   while proc.poll() is None:
    if (root/'STOP').exists():proc.terminate();proc.wait();status('stopped_by_file');return
    time.sleep(20)
  if proc.returncode:raise RuntimeError(f'Trial failed ({proc.returncode}): {out}; no blind retry')
  board.append(dict(run=str(out),**json.loads((out/'best.json').read_text())))
 write(root/'leaderboard.json',sorted(board,key=lambda r:r['mae']))
 status('validation_target_met_requires_fresh_test' if any(meets(m) for m in board) else 'wave_complete_requires_data_diagnosis',best=min(board,key=lambda m:m['mae']))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--parent',required=True);p.add_argument('--gpu',type=int,default=0);a=p.parse_args()
 try:main(a)
 except Exception:
  root=Path(a.root);root.mkdir(parents=True,exist_ok=True);write(root/'failure.json',{'traceback':traceback.format_exc(),'unix_time':time.time()});raise
