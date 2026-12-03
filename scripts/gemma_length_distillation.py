"""Prompt-only Gemma LoRA with training-only target-model feature supervision."""
import argparse,json,math,random,time,statistics,hashlib,shutil
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel,AutoTokenizer,set_seed
from peft import LoraConfig,get_peft_model,TaskType,PeftModel

def selection_key(metrics):
 qualified=metrics['mae']<100 and metrics['acc50']>=.45 and metrics['acc100']>=.65
 return (0 if qualified else 1, metrics['mae'])

def main(a):
 set_seed(a.seed); root=Path(a.output); root.mkdir(parents=True,exist_ok=False)
 shutil.copy2(__file__,root/'train_entrypoint.py')
 source=Path(a.data); model_path='/dc-hl/share_model_zoo/google/gemma-3-270m-it'
 raw={s:[json.loads(x) for x in (source/f'{s}.jsonl').open()] for s in ['train','eval']}
 norm=lambda s:' '.join(s.split())
 assert not ({norm(x['prompt']) for x in raw['train']}&{norm(x['prompt']) for x in raw['eval']})
 teacher_path=Path(a.teacher_features); teacher_cfg=json.loads((teacher_path.parent/'config.json').read_text())
 assert teacher_path.name=='train_features.pt'
 assert teacher_cfg['data_sha256']['train']==hashlib.sha256((source/'train.jsonl').read_bytes()).hexdigest()
 teacher=torch.load(teacher_path,map_location='cpu',weights_only=True)
 assert len(teacher['ids'])==len(set(teacher['ids']))==len(raw['train'])
 teacher_idx={rid:i for i,rid in enumerate(teacher['ids'])}
 assert set(teacher_idx)=={r['id'] for r in raw['train']}
 for r in raw['train']:assert teacher['targets'][teacher_idx[r['id']]].item()==r['target']
 teacher_features=teacher['features'].float().cuda()
 assert torch.isfinite(teacher_features).all()
 tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
 data={}
 for s,rows in raw.items():
  data[s]=[]
  for r in rows:
   text=tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True)
   ids=tok.encode(text,add_special_tokens=False)
   if len(ids)>8192: raise ValueError('No silent prompt truncation')
   data[s].append((ids,float(r['target']),teacher_idx[r['id']] if s=='train' else -1))
 def collate(rs):
  n=max(len(x[0]) for x in rs)
  return (torch.tensor([x+[tok.pad_token_id]*(n-len(x)) for x,y,j in rs]),torch.tensor([[1]*len(x)+[0]*(n-len(x)) for x,y,j in rs]),torch.tensor([y for x,y,j in rs]),torch.tensor([j for x,y,j in rs]))
 loaders={s:DataLoader(v,batch_size=a.batch,shuffle=s=='train',collate_fn=collate) for s,v in data.items()}
 base=AutoModel.from_pretrained(model_path,dtype=torch.bfloat16,local_files_only=True)
 if a.init_run:
  previous=Path(a.init_run);old_config=json.loads((previous/'config.json').read_text())
  if a.tuning!='lora' or old_config.get('tuning','lora')!='lora' or not (old_config['pooling']==a.pooling or (old_config['pooling']=='last_mean' and a.pooling=='last_attention')) or old_config['base_model']!=model_path:
   raise ValueError('Warm start requires compatible LoRA base model and pooling')
  model=PeftModel.from_pretrained(base,previous/'best_adapter',is_trainable=True)
 else:
  model=base if a.tuning=='full' else get_peft_model(base,LoraConfig(task_type=TaskType.FEATURE_EXTRACTION,r=a.rank,lora_alpha=2*a.rank,lora_dropout=a.dropout,target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
 if a.tuning=='full': model.float()  # FP32 optimizer parameters; BF16 autocast computation.
 h=base.config.hidden_size * (2 if a.pooling in ['last_mean','last_attention'] else 1)
 pool=nn.Linear(base.config.hidden_size,1,bias=False).cuda() if a.pooling=='last_attention' else None
 if pool is not None:
  nn.init.zeros_(pool.weight)
  if a.init_run and old_config['pooling']=='last_attention':pool.load_state_dict(torch.load(previous/'pooling_head.pt',map_location='cuda',weights_only=True))
 head=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,128),nn.GELU(),nn.Linear(128,1)).cuda()
 nn.init.zeros_(head[-1].weight); nn.init.constant_(head[-1].bias,statistics.median(r['target'] for r in raw['train'])/1000)
 if a.init_run:head.load_state_dict(torch.load(previous/'regression_head.pt',map_location='cuda',weights_only=True))
 projection=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,256),nn.GELU(),nn.Linear(256,teacher_features.shape[1])).cuda()
 model.cuda(); model.config.use_cache=False
 opt=torch.optim.AdamW([{'params':[p for p in model.parameters() if p.requires_grad],'lr':a.lr},{'params':list(head.parameters())+list(projection.parameters())+(list(pool.parameters()) if pool is not None else []),'lr':a.head_lr}],weight_decay=.01)
 steps=a.epochs*math.ceil(len(loaders['train'])/a.accum); warm=max(1,int(.03*steps))
 sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s: (s+1)/warm if s<warm else .5*(1+math.cos(math.pi*(s-warm)/max(1,steps-warm))))
 config=vars(a)|{'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'base_model':model_path,'source_sha256':{s:hashlib.sha256((source/f'{s}.jsonl').read_bytes()).hexdigest() for s in raw},'pooling':a.pooling,'loss':a.loss,'test_accessed':False,'checkpoint_selection':'all-three-targets first, then minimum validation MAE','trainable':sum(p.numel() for p in model.parameters() if p.requires_grad)+sum(p.numel() for p in head.parameters())+(sum(p.numel() for p in pool.parameters()) if pool is not None else 0)}
 config['distillation']={'teacher_train_features_sha256':hashlib.sha256(teacher_path.read_bytes()).hexdigest(),'teacher_config':teacher_cfg,'loss':'cosine distance after learned projection','weight':a.distill_weight,'projection_trainable':sum(p.numel() for p in projection.parameters()),'deployment_requires_teacher':False}
 config['trainable']+=sum(p.numel() for p in projection.parameters())
 if a.init_run:
  config['initialization']={'run':str(previous),'best':json.loads((previous/'best.json').read_text()),'sha256':{name:hashlib.sha256((previous/name).read_bytes()).hexdigest() for name in ['regression_head.pt','best_adapter/adapter_model.safetensors']}}
 (root/'config.json').write_text(json.dumps(config,indent=2)); best=float('inf'); best_key=(1,float('inf')); history=[]; started=time.time(); step=0
 def forward(ids,mask):
  with torch.autocast('cuda',dtype=torch.bfloat16):
   states=model(input_ids=ids,attention_mask=mask).last_hidden_state
  last=states[torch.arange(len(ids),device='cuda'),mask.sum(1)-1].float()
  if a.pooling in ['last_mean','last_attention']:
   if pool is None:mean=(states.float()*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
   else:
    scores=pool(states.float()).squeeze(-1).masked_fill(mask==0,float('-inf'))
    mean=(states.float()*scores.softmax(1).unsqueeze(-1)).sum(1)
   last=torch.cat([last,mean],dim=-1)
  return head(last).squeeze(-1),last
 stale=0
 for epoch in range(a.epochs):
  model.train();head.train();opt.zero_grad();total=0
  for i,(ids,mask,y,teacher_rows) in enumerate(loaders['train']):
   pred,features=forward(ids.cuda(),mask.cuda()); target=y.cuda()/1000
   loss=(nn.functional.l1_loss(pred,target) if a.loss=='l1' else nn.functional.smooth_l1_loss(pred,target,beta=.1))
   regression_loss=loss
   distill_loss=(1-nn.functional.cosine_similarity(projection(features),teacher_features[teacher_rows.cuda()],dim=-1)).mean()
   loss=regression_loss+a.distill_weight*distill_loss
   if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
   group_start=(i//a.accum)*a.accum; divisor=min(a.accum,len(loaders['train'])-group_start)
   (loss/divisor).backward();total+=loss.item()
   if (i+1)%a.accum==0 or i+1==len(loaders['train']):
    nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters())+list(projection.parameters())+(list(pool.parameters()) if pool is not None else []),1.);opt.step();sched.step();opt.zero_grad();step+=1
    if step%10==0:
     progress={'epoch':epoch+1,'step':step,'total_steps':steps,'loss':loss.item(),'regression_loss':regression_loss.item(),'distill_loss':distill_loss.item(),'elapsed_seconds':time.time()-started}
     (root/'progress.json').write_text(json.dumps(progress)); print(json.dumps(progress),flush=True)
  model.eval();head.eval();preds=[]
  with torch.inference_mode():
   for ids,mask,y,teacher_rows in loaders['eval']:preds.extend((forward(ids.cuda(),mask.cuda())[0]*1000).clamp(min=0).cpu().tolist())
  errs=[abs(p-r['target']) for p,r in zip(preds,raw['eval'])]
  metrics={'epoch':epoch+1,'mae':statistics.mean(errs),'acc50':sum(e<=50 for e in errs)/len(errs),'acc100':sum(e<=100 for e in errs)/len(errs),'train_loss':total/len(loaders['train']),'elapsed_seconds':time.time()-started}
  history.append(metrics); (root/'metrics.json').write_text(json.dumps(history,indent=2)); print('VALIDATION '+json.dumps(metrics),flush=True)
  (root/f'validation-{epoch+1}.jsonl').write_text(''.join(json.dumps({'id':r['id'],'target':r['target'],'prediction':p})+'\n' for r,p in zip(raw['eval'],preds)))
  if selection_key(metrics)<best_key:
   stale=0;best_key=selection_key(metrics);best=metrics['mae'];model.save_pretrained(root/'best_adapter');torch.save(head.state_dict(),root/'regression_head.pt');tok.save_pretrained(root/'best_adapter');(root/'best.json').write_text(json.dumps(metrics))
   torch.save(projection.state_dict(),root/'training_projection.pt')
   if pool is not None:torch.save(pool.state_dict(),root/'pooling_head.pt')
  else: stale+=1
  if stale>=a.patience: break
 (root/'complete.json').write_text(json.dumps({'best_mae':best,'elapsed_seconds':time.time()-started,'test_accessed':False}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--teacher-features',required=True);p.add_argument('--distill-weight',type=float,default=.1);p.add_argument('--init-run',default=None);p.add_argument('--output',required=True);p.add_argument('--epochs',type=int,default=5);p.add_argument('--batch',type=int,default=4);p.add_argument('--accum',type=int,default=16);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--seed',type=int,default=42);p.add_argument('--rank',type=int,default=16);p.add_argument('--dropout',type=float,default=.05);p.add_argument('--head-lr',type=float,default=.001);p.add_argument('--loss',choices=['l1','huber'],default='huber');p.add_argument('--pooling',choices=['last','last_mean','last_attention'],default='last');p.add_argument('--patience',type=int,default=3);p.add_argument('--tuning',choices=['lora','full'],default='lora');main(p.parse_args())
