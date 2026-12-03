"""Diagnostic teacher-feature regression on development data, never a Gemma success claim."""
import json,time,hashlib,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoModel,AutoTokenizer,set_seed

def main():
 set_seed(42);root=Path('/vllm-workspace/nano-vllm-experiments/qwen-controlled-20k-feature-probe-v1');root.mkdir(exist_ok=False)
 data=Path('/vllm-workspace/nano-vllm-experiments/controlled-expansion-20k-v1/followup/data');path='/dc-hl/share_model_zoo/Qwen/Qwen3-8B'
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True);model=AutoModel.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,device_map='cuda');model.eval();started=time.time();features={};targets={};ids={}
 cfg={'model':path,'data':str(data),'thinking_template':True,'features':'last and mean final hidden state on prompt only','test_accessed':False,'diagnostic_only':True,'not_a_gemma_predictor':True,'data_sha256':{}}
 for split in ['train','eval']:
  file=data/f'{split}.jsonl';cfg['data_sha256'][split]=hashlib.sha256(file.read_bytes()).hexdigest();rows=[json.loads(x) for x in file.open()];encoded=[];ff=[]
  for r in rows:
   text=tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True,enable_thinking=True);encoded.append(tok.encode(text,add_special_tokens=False))
  with torch.inference_mode():
   for start in range(0,len(rows),4):
    group=encoded[start:start+4];n=max(map(len,group));ii=torch.tensor([x+[tok.pad_token_id]*(n-len(x)) for x in group],device='cuda');mask=torch.tensor([[1]*len(x)+[0]*(n-len(x)) for x in group],device='cuda');h=model(input_ids=ii,attention_mask=mask,use_cache=False).last_hidden_state.float();last=h[torch.arange(len(group),device='cuda'),mask.sum(1)-1];mean=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True);ff.append(torch.cat([last,mean],1).cpu().half())
    if start%256==0:print(json.dumps({'phase':'features','split':split,'rows':start,'total':len(rows),'elapsed':time.time()-started}),flush=True)
  features[split]=torch.cat(ff);targets[split]=torch.tensor([r['target'] for r in rows],dtype=torch.float32);ids[split]=[r['id'] for r in rows]
  torch.save({'features':features[split],'targets':targets[split],'ids':ids[split]},root/f'{split}_features.pt')
 (root/'config.json').write_text(json.dumps(cfg,indent=2));del model,h;torch.cuda.empty_cache()
 x={s:t.float().cuda() for s,t in features.items()};y={s:t.cuda()/1000 for s,t in targets.items()};head=nn.Sequential(nn.LayerNorm(x['train'].shape[1]),nn.Linear(x['train'].shape[1],256),nn.GELU(),nn.Dropout(.2),nn.Linear(256,1)).cuda();nn.init.zeros_(head[-1].weight);nn.init.constant_(head[-1].bias,float(y['train'].median()));opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.05);history=[];best=float('inf');stale=0
 for epoch in range(100):
  head.train();ix=torch.randperm(len(x['train']),device='cuda')
  for start in range(0,len(ix),128):
   j=ix[start:start+128];pred=head(x['train'][j]).squeeze(-1);loss=nn.functional.l1_loss(pred,y['train'][j]);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step()
  head.eval()
  with torch.inference_mode():pred=(head(x['eval']).squeeze(-1)*1000).clamp(min=0);err=(pred-targets['eval'].cuda()).abs();m={'epoch':epoch+1,'mae':float(err.mean()),'acc50':float((err<=50).float().mean()),'acc100':float((err<=100).float().mean())}
  history.append(m);(root/'metrics.json').write_text(json.dumps(history));print(json.dumps(m),flush=True)
  if m['mae']<best:
   best=m['mae'];stale=0;torch.save(head.state_dict(),root/'best_head.pt');(root/'best.json').write_text(json.dumps(m));(root/'best_validation.jsonl').write_text(''.join(json.dumps({'id':i,'prediction':p,'target':t})+'\n' for i,p,t in zip(ids['eval'],pred.cpu().tolist(),targets['eval'].tolist())))
  else:stale+=1
  if stale>=10:break
 (root/'complete.json').write_text(json.dumps({'best_mae':best,'elapsed_seconds':time.time()-started,'diagnostic_only':True,'test_accessed':False}))
if __name__=='__main__':main()
