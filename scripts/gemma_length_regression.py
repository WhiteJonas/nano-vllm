"""LoRA last-prompt-token regression; validation-only selection, no test access."""
import argparse,json,math,random,time,statistics,hashlib
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel,AutoTokenizer,set_seed
from peft import LoraConfig,get_peft_model,TaskType

def main(a):
 set_seed(42); root=Path(a.output); root.mkdir(parents=True,exist_ok=False)
 source=Path(a.data); model_path='/dc-hl/share_model_zoo/google/gemma-3-270m-it'
 raw={s:[json.loads(x) for x in (source/f'{s}.jsonl').open()] for s in ['train','eval']}
 norm=lambda s:' '.join(s.split())
 assert not ({norm(x['prompt']) for x in raw['train']}&{norm(x['prompt']) for x in raw['eval']})
 tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
 data={}
 for s,rows in raw.items():
  data[s]=[]
  for r in rows:
   text=tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True)
   ids=tok.encode(text,add_special_tokens=False)
   if len(ids)>8192: raise ValueError('No silent prompt truncation')
   data[s].append((ids,float(r['target'])))
 def collate(rs):
  n=max(len(x[0]) for x in rs)
  return (torch.tensor([x+[tok.pad_token_id]*(n-len(x)) for x,y in rs]),torch.tensor([[1]*len(x)+[0]*(n-len(x)) for x,y in rs]),torch.tensor([y for x,y in rs]))
 loaders={s:DataLoader(v,batch_size=a.batch,shuffle=s=='train',collate_fn=collate) for s,v in data.items()}
 base=AutoModel.from_pretrained(model_path,dtype=torch.bfloat16,local_files_only=True)
 model=get_peft_model(base,LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,r=16,lora_alpha=32,lora_dropout=.05,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
 h=base.config.hidden_size
 head=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,128),nn.GELU(),nn.Linear(128,1)).cuda()
 nn.init.zeros_(head[-1].weight); nn.init.constant_(head[-1].bias,statistics.median(r['target'] for r in raw['train'])/1000)
 model.cuda(); model.config.use_cache=False
 opt=torch.optim.AdamW([{'params':[p for p in model.parameters() if p.requires_grad],'lr':a.lr},{'params':head.parameters(),'lr':.001}],weight_decay=.01)
 steps=a.epochs*math.ceil(len(loaders['train'])/a.accum); warm=max(1,int(.03*steps))
 sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s: (s+1)/warm if s<warm else .5*(1+math.cos(math.pi*(s-warm)/max(1,steps-warm))))
 config=vars(a)|{'base_model':model_path,'source_sha256':{s:hashlib.sha256((source/f'{s}.jsonl').read_bytes()).hexdigest() for s in raw},'pooling':'last nonpadding prompt token','loss':'SmoothL1 on length/1000 beta=.1','test_accessed':False,'trainable':sum(p.numel() for p in model.parameters() if p.requires_grad)+sum(p.numel() for p in head.parameters())}
 (root/'config.json').write_text(json.dumps(config,indent=2)); best=float('inf'); history=[]; started=time.time(); step=0
 def forward(ids,mask):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   states=model(input_ids=ids,attention_mask=mask).last_hidden_state
  last=states[torch.arange(len(ids),device='cuda'),mask.sum(1)-1].float()
  return head(last).squeeze(-1)
 for epoch in range(a.epochs):
  model.train();head.train();opt.zero_grad();total=0
  for i,(ids,mask,y) in enumerate(loaders['train']):
   pred=forward(ids.cuda(),mask.cuda()); loss=nn.functional.smooth_l1_loss(pred,y.cuda()/1000,beta=.1)
   if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
   group_start=(i//a.accum)*a.accum; divisor=min(a.accum,len(loaders['train'])-group_start)
   (loss/divisor).backward();total+=loss.item()
   if (i+1)%a.accum==0 or i+1==len(loaders['train']):
    nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters()),1.);opt.step();sched.step();opt.zero_grad();step+=1
    if step%10==0:
     progress={'epoch':epoch+1,'step':step,'total_steps':steps,'loss':loss.item(),'elapsed_seconds':time.time()-started}
     (root/'progress.json').write_text(json.dumps(progress)); print(json.dumps(progress),flush=True)
  model.eval();head.eval();preds=[]
  with torch.inference_mode():
   for ids,mask,y in loaders['eval']:preds.extend((forward(ids.cuda(),mask.cuda())*1000).clamp(min=0).cpu().tolist())
  errs=[abs(p-r['target']) for p,r in zip(preds,raw['eval'])]
  metrics={'epoch':epoch+1,'mae':statistics.mean(errs),'acc50':sum(e<=50 for e in errs)/len(errs),'acc100':sum(e<=100 for e in errs)/len(errs),'train_loss':total/len(loaders['train']),'elapsed_seconds':time.time()-started}
  history.append(metrics); (root/'metrics.json').write_text(json.dumps(history,indent=2)); print('VALIDATION '+json.dumps(metrics),flush=True)
  (root/f'validation-{epoch+1}.jsonl').write_text(''.join(json.dumps({'id':r['id'],'target':r['target'],'prediction':p})+'\n' for r,p in zip(raw['eval'],preds)))
  if metrics['mae']<best:
   best=metrics['mae'];model.save_pretrained(root/'best_adapter');torch.save(head.state_dict(),root/'regression_head.pt');tok.save_pretrained(root/'best_adapter');(root/'best.json').write_text(json.dumps(metrics))
 (root/'complete.json').write_text(json.dumps({'best_mae':best,'elapsed_seconds':time.time()-started,'test_accessed':False}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True);p.add_argument('--epochs',type=int,default=5);p.add_argument('--batch',type=int,default=4);p.add_argument('--accum',type=int,default=16);p.add_argument('--lr',type=float,default=1e-4);main(p.parse_args())
