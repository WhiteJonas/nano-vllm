"""Full-prompt Qwen3 EGTP: frozen target model, entropy pooling, trainable MLP.
Adapted from vastava/InferLength. Changes: full prompt/native template, FP32
chunked entropy, endpoint-inclusive bins, normalized MSE, validation-only fitting.
"""
import argparse,hashlib,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
import torch
from torch import nn
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
from inferlength_upstream_head import EGTPHead

BASE='/dc-hl/share_model_zoo/Qwen/Qwen3-8B'
DATA='/vllm-workspace/nano-vllm-experiments/controlled-expansion-20k-v1/followup/data'
EXPECTED={'train':'f27e6a9670002db54304e1d68647981cf15a58cfd91e52daa68eb0f985d9283b','eval':'1c760a434e74b7ccd266043efda17fd94ccce1815fce0343b09cfa06f1b0b845'}
def save(p,obj):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)
def read_data():
 rows={}
 for s,h in EXPECTED.items():
  p=Path(DATA)/f'{s}.jsonl';assert hashlib.sha256(p.read_bytes()).hexdigest()==h
  rows[s]=[json.loads(x) for x in p.open()]
  assert len({r['id'] for r in rows[s]})==len(rows[s])
  assert all(0<=r['target']<=16384 for r in rows[s])
 norm=lambda p:' '.join(p.lower().split())
 assert not ({norm(r['prompt']) for r in rows['train']}&{norm(r['prompt']) for r in rows['eval']})
 return rows

def pool_entropy(h,lm_head,chunk=64):
 # h contains valid prompt tokens only, including the native chat template.
 entropy=[]
 for start in range(0,len(h),chunk):
  logits=lm_head(h[start:start+chunk]).float()
  logp=logits.log_softmax(-1)
  entropy.append(-(logp.exp()*logp).sum(-1))
  del logits,logp
 ent=torch.cat(entropy);weights=ent.softmax(0)
 feature=(h.float()*weights[:,None]).sum(0)
 if not torch.isfinite(feature).all():raise ValueError('Nonfinite pooled feature')
 return feature,ent

class FullRangeHead(EGTPHead):
 def __init__(self,dim):
  super().__init__(dim,num_bins=329,target_range=(0.,16384.))
  self.bin_centers.copy_(torch.linspace(0,16384,329)[None])
 def soft_labels(self,y):
  nearest=(y[:,None]-self.bin_centers).abs().argmin(-1)
  distance=(torch.arange(self.num_bins,device=y.device)[None]-nearest[:,None]).abs().float()
  return (-distance).softmax(-1)

def selftest():
 torch.manual_seed(1);h=torch.randn(13,8);lm=nn.Linear(8,29,bias=False)
 actual,e=pool_entropy(h,lm,3);lp=lm(h).float().log_softmax(-1);expected=(-(lp.exp()*lp).sum(-1)).softmax(0)@h
 assert torch.allclose(actual,expected,atol=1e-6)
 for n in [1,13]:assert torch.isfinite(pool_entropy(h[:n],lm,3)[0]).all()
 head=FullRangeHead(8);labels=head.soft_labels(torch.tensor([0.,16384.]));assert labels.argmax(-1).tolist()==[0,328]
 assert torch.allclose(labels.sum(-1),torch.ones(2));logits,p=head(h[:2]);loss=nn.functional.kl_div(logits.log_softmax(-1),labels,reduction='batchmean')+((p/1000-torch.tensor([0.,16.384]))**2).mean();loss.backward()
 assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
 print('SELFTEST OK: chunked entropy equivalence, endpoints, finite gradients',flush=True)

def extract(a):
 set_seed(42);root=Path(a.output);rows=read_data();started=time.time()
 tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
 model=AutoModelForCausalLM.from_pretrained(BASE,local_files_only=True,dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa').eval()
 model.requires_grad_(False);model.config.use_cache=False
 metadata={'shard':a.shard,'world':a.world,'data_sha256':EXPECTED,'test_accessed':False,'max_prompt_tokens':0,'rows':{}}
 for split,rr in rows.items():
  selected=rr[a.shard::a.world];features=[];ids=[];targets=[];lengths=[]
  with torch.inference_mode():
   for i,r in enumerate(selected):
    text=tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True,enable_thinking=True)
    tokens=tok.encode(text,add_special_tokens=False)
    if len(tokens)>model.config.max_position_embeddings:raise ValueError('Prompt exceeds context; no truncation allowed')
    ii=torch.tensor([tokens],device='cuda')
    h=model.model(input_ids=ii,attention_mask=torch.ones_like(ii),use_cache=False).last_hidden_state[0]
    feature,ent=pool_entropy(h,model.lm_head,a.chunk)
    features.append(feature.cpu());ids.append(r['id']);targets.append(r['target']);lengths.append(len(tokens));metadata['max_prompt_tokens']=max(metadata['max_prompt_tokens'],len(tokens))
    if i==0:
     # Verify chunking changes neither entropy nor the pooled result on this real prompt.
     f2,_=pool_entropy(h,model.lm_head,max(1,a.chunk//2));delta=float((f2-feature).abs().max());assert delta<.02,delta
     torch.save({'feature':feature.cpu(),'prompt':r['prompt'],'target':r['target'],'id':r['id'],'prompt_tokens':len(tokens),'chunk_max_abs_delta':delta},root/f'smoke-{a.shard}-{split}.pt')
    if (i+1)%32==0 or i==0 or i+1==len(selected):
     p={'phase':'feature_extraction','shard':a.shard,'split':split,'rows':i+1,'total':len(selected),'last_prompt_tokens':len(tokens),'elapsed_seconds':time.time()-started}
     save(root/f'progress-{a.shard}.json',p);print(json.dumps(p),flush=True)
  torch.save({'features':torch.stack(features),'ids':ids,'targets':targets,'prompt_lengths':lengths,'data_sha256':EXPECTED[split]},root/f'{split}-features-{a.shard}.pt');metadata['rows'][split]=len(selected)
 save(root/f'extract-complete-{a.shard}.json',metadata)

def train(a):
 root=Path(a.output);rows=read_data();x={};y={};ids={}
 for s,rr in rows.items():
  pieces=[torch.load(root/f'{s}-features-{i}.pt',weights_only=True,map_location='cpu') for i in range(a.world)]
  assert all(p['data_sha256']==EXPECTED[s] for p in pieces)
  index={rid:(p['features'][j],p['targets'][j]) for p in pieces for j,rid in enumerate(p['ids'])}
  assert len(index)==sum(len(p['ids']) for p in pieces)==len(rr)
  assert set(index)=={r['id'] for r in rr};assert all(index[r['id']][1]==r['target'] for r in rr)
  x[s]=torch.stack([index[r['id']][0] for r in rr]).float().cuda();y[s]=torch.tensor([r['target'] for r in rr],dtype=torch.float32,device='cuda');ids[s]=[r['id'] for r in rr]
 set_seed(42);head=FullRangeHead(x['train'].shape[1]).cuda();opt=torch.optim.AdamW(head.parameters(),lr=2e-4,weight_decay=.01);best_key=(1,float('inf'));stale=0;history=[];started=time.time()
 for epoch in range(200):
  head.train();order=torch.randperm(len(x['train']),device='cuda');loss_sum=0.;kl_sum=0.;mse_sum=0.
  for start in range(0,len(order),256):
   ix=order[start:start+256];logits,pred=head(x['train'][ix]);kl=nn.functional.kl_div(logits.log_softmax(-1),head.soft_labels(y['train'][ix]),reduction='batchmean');mse=nn.functional.mse_loss(pred/1000,y['train'][ix]/1000);loss=.95*kl+.05*mse
   if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step();loss_sum+=loss.item()*len(ix);kl_sum+=kl.item()*len(ix);mse_sum+=mse.item()*len(ix)
  head.eval()
  with torch.inference_mode():
   preds=torch.cat([head(x['eval'][j:j+256])[1] for j in range(0,len(x['eval']),256)]);err=(preds-y['eval']).abs()
   m={'epoch':epoch+1,'mae':float(err.double().mean()),'acc50':float((err<=50).double().mean()),'acc100':float((err<=100).double().mean()),'train_loss':loss_sum/len(order),'train_kl':kl_sum/len(order),'train_normalized_mse':mse_sum/len(order),'elapsed_seconds':time.time()-started}
  history.append(m);save(root/'metrics.json',history);save(root/'train-progress.json',m);print(json.dumps(m),flush=True)
  key=(0 if m['mae']<100 and m['acc50']>=.45 and m['acc100']>=.65 else 1,m['mae'])
  if key<best_key:
   best_key=key;stale=0;torch.save({'state_dict':head.state_dict(),'input_dim':x['train'].shape[1],'num_bins':329,'target_range':[0,16384],'feature':'qwen3_full_prompt_entropy_weighted_final_hidden'},root/'best_head.pt');save(root/'best.json',m)
   (root/'best_validation.jsonl').write_text(''.join(json.dumps({'id':rid,'target':t,'prediction':p})+'\n' for rid,t,p in zip(ids['eval'],y['eval'].cpu().tolist(),preds.cpu().tolist())))
  else:stale+=1
  if stale>=15:break
 checkpoint=torch.load(root/'best_head.pt',weights_only=True);loaded=FullRangeHead(checkpoint['input_dim']).cuda();loaded.load_state_dict(checkpoint['state_dict']);loaded.eval()
 expected={r['id']:r['prediction'] for r in (json.loads(line) for line in (root/'best_validation.jsonl').open())}
 with torch.inference_mode():actual=loaded(x['eval'][:16])[1].cpu().tolist()
 delta=max(abs(p-expected[i]) for p,i in zip(actual,ids['eval'][:16]));assert delta<.02,delta
 save(root/'reload-check.json',{'n':16,'max_abs_delta':delta});save(root/'complete.json',{'best':json.loads((root/'best.json').read_text()),'test_accessed':False,'reload_max_abs_delta':delta})

def orchestrate(a):
 root=Path(a.output);root.mkdir(parents=True,exist_ok=False);selftest();read_data()
 for p in [Path(__file__),Path(__file__).with_name('inferlength_upstream_head.py')]:shutil.copy2(p,root/p.name)
 save(root/'config.json',{'model':BASE,'data':DATA,'data_sha256':EXPECTED,'full_prompt':True,'truncation':False,'thinking_template':True,'target':'Qwen3 generated completion tokens including thinking','backbone_frozen':True,'entropy_temperature':1.,'entropy_precision':'float32','logits_chunk_tokens':a.chunk,'head':'InferLength EGTPHead with endpoint-inclusive bins','bins':329,'length_range':[0,16384],'loss':'.95 KL + .05 MSE(prediction/1000,target/1000)','lr':.0002,'batch_size':256,'max_epochs':200,'patience':15,'test_accessed':False,'upstream_url':'https://github.com/vastava/InferLength/blob/main/src/inferlength/model.py','upstream_sha256':hashlib.sha256(Path(__file__).with_name('inferlength_upstream_head.py').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'selection':'all three thresholds first, then minimum validation MAE'})
 children=[]
 for i,gpu in enumerate(a.gpus.split(',')):
  env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=gpu
  with (root/f'extract-{i}.log').open('w') as log:
   p=subprocess.Popen([sys.executable,'-u',__file__,'--stage','extract','--output',str(root),'--shard',str(i),'--world',str(a.world),'--chunk',str(a.chunk)],env=env,stdout=log,stderr=subprocess.STDOUT)
  children.append(p)
 save(root/'workers.json',[{'pid':p.pid,'shard':i,'gpu':g} for i,(p,g) in enumerate(zip(children,a.gpus.split(',')))])
 while any(p.poll() is None for p in children):
  if any(p.poll() not in (None,0) for p in children):
   for p in children:
    if p.poll() is None:p.terminate()
   raise RuntimeError('Extraction worker failed; inspect extract logs')
  time.sleep(5)
 if any(p.returncode!=0 for p in children):raise RuntimeError('Extraction failed')
 for i in range(a.world):assert (root/f'extract-complete-{i}.json').exists()
 train(a)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['run','extract','train','selftest'],default='run');p.add_argument('--output',default='/vllm-workspace/nano-vllm-experiments/qwen3-egtp-fullprompt-v1');p.add_argument('--gpus',default='1,2');p.add_argument('--world',type=int,default=2);p.add_argument('--shard',type=int,default=0);p.add_argument('--chunk',type=int,default=64);a=p.parse_args()
 try:
  if a.stage=='run':
   assert len(a.gpus.split(','))==a.world
   orchestrate(a)
  elif a.stage=='extract':extract(a)
  elif a.stage=='train':train(a)
  else:selftest()
 except Exception:
  if Path(a.output).exists():save(Path(a.output)/f'failure-{a.stage}-{a.shard}.json',{'traceback':traceback.format_exc()})
  raise
