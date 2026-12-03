"""Controlled B/C/D/E MLP comparisons on identical cached full-prompt features."""
import argparse,hashlib,json,shutil,time,traceback
from pathlib import Path
import torch
from torch import nn
from transformers import set_seed
from qwen_egtp_train import read_data,save,EXPECTED
from inferlength_upstream_head import EGTPHead

class TrialHead(EGTPHead):
 def __init__(self,dim,bins):
  super().__init__(dim,num_bins=bins,target_range=(0.,16384.))
  self.bin_centers.copy_(torch.linspace(0,16384,bins)[None])
 def soft_labels(self,y):
  nearest=(y[:,None]-self.bin_centers).abs().argmin(-1)
  distance=(torch.arange(self.num_bins,device=y.device)[None]-nearest[:,None]).abs().float()
  return (-distance).softmax(-1)

def train(a):
 root=Path(a.output);rows=read_data();x={};y={};ids={}
 for s,rr in rows.items():
  pieces=[torch.load(Path(a.features)/f'{s}-features-{i}.pt',weights_only=True,map_location='cpu') for i in range(a.world)]
  assert all(p['data_sha256']==EXPECTED[s] for p in pieces)
  index={rid:(p['features'][j],p['targets'][j]) for p in pieces for j,rid in enumerate(p['ids'])}
  assert len(index)==sum(len(p['ids']) for p in pieces)==len(rr)
  assert set(index)=={r['id'] for r in rr};assert all(index[r['id']][1]==r['target'] for r in rr)
  x[s]=torch.stack([index[r['id']][0] for r in rr]).float().cuda();y[s]=torch.tensor([r['target'] for r in rr],dtype=torch.float32,device='cuda');ids[s]=[r['id'] for r in rr]
 set_seed(42);head=TrialHead(x['train'].shape[1],a.bins).cuda();opt=torch.optim.AdamW(head.parameters(),lr=a.lr,weight_decay=.01);best_key=(1,float('inf'));stale=0;history=[];started=time.time()
 for epoch in range(200):
  head.train();order=torch.randperm(len(x['train']),device='cuda');loss_sum=0.;kl_sum=0.;mse_sum=0.
  for start in range(0,len(order),256):
   ix=order[start:start+256];logits,pred=head(x['train'][ix]);kl=nn.functional.kl_div(logits.log_softmax(-1),head.soft_labels(y['train'][ix]),reduction='batchmean');mse=nn.functional.mse_loss(pred/1000,y['train'][ix]/1000);loss=a.kl_weight*kl+(1-a.kl_weight)*mse
   if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step();loss_sum+=loss.item()*len(ix);kl_sum+=kl.item()*len(ix);mse_sum+=mse.item()*len(ix)
  head.eval()
  with torch.inference_mode():
   preds=torch.cat([head(x['eval'][j:j+256])[1] for j in range(0,len(x['eval']),256)]);err=(preds-y['eval']).abs()
   m={'epoch':epoch+1,'mae':float(err.double().mean()),'acc50':float((err<=50).double().mean()),'acc100':float((err<=100).double().mean()),'train_loss':loss_sum/len(order),'train_kl':kl_sum/len(order),'train_normalized_mse':mse_sum/len(order),'elapsed_seconds':time.time()-started}
  history.append(m);save(root/'metrics.json',history);save(root/'train-progress.json',m);print(json.dumps(m),flush=True)
  key=(0 if m['mae']<100 and m['acc50']>=.45 and m['acc100']>=.65 else 1,m['mae'])
  if key<best_key:
   best_key=key;stale=0;torch.save({'state_dict':head.state_dict(),'input_dim':x['train'].shape[1],'num_bins':a.bins,'target_range':[0,16384],'feature':'qwen3_full_prompt_entropy_weighted_final_hidden'},root/'best_head.pt');save(root/'best.json',m)
   (root/'best_validation.jsonl').write_text(''.join(json.dumps({'id':rid,'target':t,'prediction':p})+'\n' for rid,t,p in zip(ids['eval'],y['eval'].cpu().tolist(),preds.cpu().tolist())))
  else:stale+=1
  if stale>=15:break
 checkpoint=torch.load(root/'best_head.pt',weights_only=True);loaded=TrialHead(checkpoint['input_dim'],checkpoint['num_bins']).cuda();loaded.load_state_dict(checkpoint['state_dict']);loaded.eval()
 expected={r['id']:r['prediction'] for r in (json.loads(line) for line in (root/'best_validation.jsonl').open())}
 with torch.inference_mode():actual=loaded(x['eval'][:16])[1].cpu().tolist()
 delta=max(abs(p-expected[i]) for p,i in zip(actual,ids['eval'][:16]));assert delta<.02,delta
 save(root/'reload-check.json',{'n':16,'max_abs_delta':delta});save(root/'complete.json',{'best':json.loads((root/'best.json').read_text()),'test_accessed':False,'reload_max_abs_delta':delta})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--features',default='/vllm-workspace/nano-vllm-experiments/qwen3-egtp-fullprompt-v1');p.add_argument('--bins',type=int,required=True);p.add_argument('--kl-weight',type=float,required=True);p.add_argument('--lr',type=float,default=2e-5);p.add_argument('--world',type=int,default=2);a=p.parse_args()
 assert a.bins>1 and 0<=a.kl_weight<=1
 root=Path(a.output);root.mkdir(exist_ok=False,parents=True)
 try:
  read_data()
  for bins in [20,64,329]:
   head=TrialHead(8,bins);labels=head.soft_labels(torch.tensor([0.,16384.]));assert labels.argmax(-1).tolist()==[0,bins-1];assert torch.allclose(labels.sum(-1),torch.ones(2))
  source=Path(a.features);assert (source/'complete.json').exists()
  cfg=vars(a)|{'data_sha256':EXPECTED,'full_prompt':True,'backbone_frozen':True,'seed':42,'batch_size':256,'max_epochs':200,'patience':15,'weight_decay':.01,'dropout':.1,'gradient_clip':1.,'mse_scale':1000,'bin_centers':'linspace(0,16384,bins), endpoints included','soft_labels':'softmax negative distance from nearest bin index','test_accessed':False,'head_initialization':'fresh seed 42, not continued from prior head','feature_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(source.glob('*-features-*.pt'))},'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
  save(root/'config.json',cfg)
  for name in ['qwen_egtp_head_trials.py','qwen_egtp_train.py','inferlength_upstream_head.py']:shutil.copy2(Path(__file__).with_name(name),root/name)
  train(a)
 except Exception:
  save(root/'failure.json',{'traceback':traceback.format_exc()});raise
