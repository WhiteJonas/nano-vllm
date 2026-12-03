"""Load an exported Gemma regression run for prompt-only length prediction."""
import json
from pathlib import Path
import torch
from torch import nn
from transformers import AutoModel,AutoTokenizer
from peft import PeftModel

class GemmaLengthPredictor:
 def __init__(self,run_dir,device='cuda'):
  self.root=Path(run_dir);self.config=json.loads((self.root/'config.json').read_text());self.device=device
  self.pooling=self.config['pooling']
  if self.pooling not in ['last','last_mean','last_attention']:raise ValueError('Only v2 regression exports are supported')
  if not (self.root/'best.json').exists():raise ValueError('No selected checkpoint')
  self.tokenizer=AutoTokenizer.from_pretrained(self.root/'best_adapter',local_files_only=True)
  if self.config.get('tuning','lora')=='full':
   self.model=AutoModel.from_pretrained(self.root/'best_adapter',dtype=torch.float32,local_files_only=True)
  else:
   base=AutoModel.from_pretrained(self.config['base_model'],dtype=torch.bfloat16,local_files_only=True)
   self.model=PeftModel.from_pretrained(base,self.root/'best_adapter',is_trainable=False)
  self.model.to(device).eval();self.model.config.use_cache=False
  self.pool=None
  if self.pooling=='last_attention':
   self.pool=nn.Linear(self.model.config.hidden_size,1,bias=False).to(device)
   self.pool.load_state_dict(torch.load(self.root/'pooling_head.pt',map_location=device,weights_only=True));self.pool.eval()
  dim=self.model.config.hidden_size*(2 if self.pooling in ['last_mean','last_attention'] else 1)
  self.head=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,128),nn.GELU(),nn.Linear(128,1)).to(device)
  self.head.load_state_dict(torch.load(self.root/'regression_head.pt',map_location=device,weights_only=True));self.head.eval()
 @torch.inference_mode()
 def predict(self,prompts,batch_size=4):
  if batch_size<1:raise ValueError('batch_size must be positive')
  result=[]
  for start in range(0,len(prompts),batch_size):
   group=prompts[start:start+batch_size]
   if any(not isinstance(p,str) or not p.strip() for p in group):raise ValueError('Prompts must be nonempty strings')
   texts=[self.tokenizer.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True) for p in group]
   ids=[self.tokenizer.encode(t,add_special_tokens=False) for t in texts];n=max(map(len,ids))
   if n>8192:raise ValueError('Input exceeds audited training limit; no silent truncation')
   ii=torch.tensor([x+[self.tokenizer.pad_token_id]*(n-len(x)) for x in ids],device=self.device)
   mask=torch.tensor([[1]*len(x)+[0]*(n-len(x)) for x in ids],device=self.device)
   with torch.autocast('cuda',dtype=torch.bfloat16,enabled=str(self.device).startswith('cuda')):
    states=self.model(input_ids=ii,attention_mask=mask).last_hidden_state
   last=states[torch.arange(len(ids),device=self.device),mask.sum(1)-1].float()
   if self.pooling in ['last_mean','last_attention']:
    if self.pool is None:mean=(states.float()*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
    else:
     scores=self.pool(states.float()).squeeze(-1).masked_fill(mask==0,float('-inf'))
     mean=(states.float()*scores.softmax(1).unsqueeze(-1)).sum(1)
    last=torch.cat([last,mean],dim=-1)
   pred=(self.head(last).squeeze(-1)*1000).clamp(min=0)
   if not torch.isfinite(pred).all():raise RuntimeError('Nonfinite predictions')
   result.extend(pred.cpu().tolist())
  return result
