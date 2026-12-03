"""Matched frozen-layer probes on fixed controlled train/validation; no test access."""
import hashlib,json,time,shutil
from pathlib import Path
import torch
from torch import nn
from transformers import set_seed
from gemma_regression_predict import GemmaLengthPredictor

ROOT=Path('/vllm-workspace/nano-vllm-experiments')
def main():
 set_seed(42)
 out=ROOT/'gemma-layer-probe-v1';out.mkdir(exist_ok=False)
 shutil.copy2(__file__,out/'train_entrypoint.py')
 data=ROOT/'controlled-expansion-20k-v1/followup/data'
 source=ROOT/'gemma-distill-control-v1'
 predictor=GemmaLengthPredictor(source);model=predictor.model;tok=predictor.tokenizer
 depth=model.config.num_hidden_layers;layers=sorted(set([depth//4,depth//2,3*depth//4,depth]))
 rows={s:[json.loads(x) for x in (data/f'{s}.jsonl').open()] for s in ['train','eval']}
 norm=lambda x:' '.join(x.lower().split())
 assert len(rows['train'])==20000 and len(rows['eval'])==1000
 assert not ({norm(r['prompt']) for r in rows['train']}&{norm(r['prompt']) for r in rows['eval']})
 for rs in rows.values():assert len({r['id'] for r in rs})==len(rs)
 cfg={'source':str(source),'layers':layers,'data':str(data),'test_accessed':False,'diagnostic_only':True,'backbone_frozen':True,'features':'last nonpadding prompt token + masked mean, same dimensionality at every layer','head':'LayerNorm -> 128 -> GELU -> scalar; same seed and hyperparameters','data_sha256':{s:hashlib.sha256((data/f'{s}.jsonl').read_bytes()).hexdigest() for s in rows},'adapter_sha256':hashlib.sha256((source/'best_adapter/adapter_model.safetensors').read_bytes()).hexdigest()}
 (out/'config.json').write_text(json.dumps(cfg,indent=2));started=time.time();features={}
 for split,rs in rows.items():
  ff={k:[] for k in layers};encoded=[]
  for r in rs:
   text=tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True)
   ids=tok.encode(text,add_special_tokens=False)
   if len(ids)>8192:raise ValueError('No silent truncation')
   encoded.append(ids)
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
   for start in range(0,len(rs),4):
    group=encoded[start:start+4];n=max(map(len,group))
    ii=torch.tensor([x+[tok.pad_token_id]*(n-len(x)) for x in group],device='cuda');mask=torch.tensor([[1]*len(x)+[0]*(n-len(x)) for x in group],device='cuda')
    result=model(input_ids=ii,attention_mask=mask,use_cache=False,output_hidden_states=True)
    for k in layers:
     h=result.hidden_states[k].float();last=h[torch.arange(len(group),device='cuda'),mask.sum(1)-1];mean=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
     pooled=torch.cat([last,mean],1)
     if not torch.isfinite(pooled).all():raise ValueError('Nonfinite features')
     ff[k].append(pooled.cpu())
    if start%256==0:
     progress={'phase':'features','split':split,'rows':start,'total':len(rs),'elapsed_seconds':time.time()-started}
     (out/'progress.json').write_text(json.dumps(progress));print(json.dumps(progress),flush=True)
  features[split]={k:torch.cat(v) for k,v in ff.items()}
  torch.save({'features':features[split],'ids':[r['id'] for r in rs],'targets':[r['target'] for r in rs]},out/f'{split}_features.pt')
 del predictor,model,result,h;torch.cuda.empty_cache()
 y={s:torch.tensor([r['target'] for r in rs],dtype=torch.float32,device='cuda') for s,rs in rows.items()};leaderboard={}
 for layer in layers:
  set_seed(42);run=out/f'layer-{layer}';run.mkdir()
  x={s:fs[layer].cuda() for s,fs in features.items()};dim=x['train'].shape[1]
  head=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,128),nn.GELU(),nn.Linear(128,1)).cuda()
  nn.init.zeros_(head[-1].weight);nn.init.constant_(head[-1].bias,float(y['train'].median()/1000))
  opt=torch.optim.AdamW(head.parameters(),lr=.0003,weight_decay=.05);history=[];best=(1,float('inf'));stale=0
  for epoch in range(100):
   head.train();order=torch.randperm(len(x['train']),device='cuda')
   for start in range(0,len(order),128):
    ix=order[start:start+128];pred=head(x['train'][ix]).squeeze(-1);loss=nn.functional.l1_loss(pred,y['train'][ix]/1000)
    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step()
   head.eval()
   with torch.inference_mode():
    pred=(head(x['eval']).squeeze(-1)*1000).clamp(min=0);err=(pred-y['eval']).abs()
    m={'layer':layer,'epoch':epoch+1,'mae':float(err.mean()),'acc50':float((err<=50).float().mean()),'acc100':float((err<=100).float().mean())}
   history.append(m);(run/'metrics.json').write_text(json.dumps(history));(out/'progress.json').write_text(json.dumps({'phase':'head_training',**m}));print(json.dumps(m),flush=True)
   key=(0 if m['mae']<100 and m['acc50']>=.45 and m['acc100']>=.65 else 1,m['mae'])
   if key<best:
    best=key;stale=0;leaderboard[str(layer)]=m;torch.save(head.state_dict(),run/'best_head.pt');(run/'best.json').write_text(json.dumps(m))
    (run/'best_validation.jsonl').write_text(''.join(json.dumps({'id':r['id'],'target':r['target'],'prediction':p})+'\n' for r,p in zip(rows['eval'],pred.cpu().tolist())))
   else:stale+=1
   if stale>=10:break
  (out/'leaderboard.json').write_text(json.dumps(leaderboard,indent=2))
 (out/'complete.json').write_text(json.dumps({'elapsed_seconds':time.time()-started,'test_accessed':False,'diagnostic_only':True,'leaderboard':leaderboard},indent=2))
if __name__=='__main__':main()
