"""Soft distance-label distribution plus regression loss pilot; prompt-only inputs."""
import json,time,math,hashlib
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel,AutoTokenizer,set_seed
from peft import PeftModel

def main():
 set_seed(43);parent=Path('/vllm-workspace/nano-vllm-experiments');root=parent/'gemma-softlabel-pilot-v1';root.mkdir(exist_ok=False);data=parent/'qwen3-regenerated-data-v1';init=parent/'gemma-regenerated-regression-v1';basepath='/dc-hl/share_model_zoo/google/gemma-3-270m-it'
 raw={s:[json.loads(x) for x in (data/f'{s}.jsonl').open()] for s in ['train','eval']};raw['train']=raw['train'][:8000]
 tok=AutoTokenizer.from_pretrained(basepath,local_files_only=True);encoded={}
 for s,rows in raw.items():
  ee=[]
  for r in rows:
   text=tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True);ids=tok.encode(text,add_special_tokens=False)
   if len(ids)>8192:raise ValueError('No silent prompt truncation')
   ee.append((ids,r['target']))
  encoded[s]=ee
 def collate(rs):
  n=max(len(x) for x,y in rs);return (torch.tensor([x+[tok.pad_token_id]*(n-len(x)) for x,y in rs]),torch.tensor([[1]*len(x)+[0]*(n-len(x)) for x,y in rs]),torch.tensor([y for x,y in rs],dtype=torch.float32))
 loaders={s:DataLoader(v,batch_size=4,shuffle=s=='train',collate_fn=collate) for s,v in encoded.items()}
 cap=max(r['target'] for r in [json.loads(x) for x in (data/'train.jsonl').open()]);centers=torch.tensor(list(range(0,cap,50))+[cap],dtype=torch.float32,device='cuda')
 if any(r['target']>cap or r['target']<0 for r in raw['train']):raise ValueError('Label outside training bin range')
 model=PeftModel.from_pretrained(AutoModel.from_pretrained(basepath,dtype=torch.bfloat16,local_files_only=True),init/'best_adapter',is_trainable=True).cuda();model.config.use_cache=False
 dim=2*model.config.hidden_size;head=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,128),nn.GELU(),nn.Linear(128,len(centers))).cuda()
 # Reuse trained feature projection, replacing only the numeric output layer.
 old=torch.load(init/'regression_head.pt',map_location='cpu',weights_only=True);state=head.state_dict()
 for k in ['0.weight','0.bias','1.weight','1.bias']:state[k]=old[k]
 head.load_state_dict(state);opt=torch.optim.AdamW([{'params':[p for p in model.parameters() if p.requires_grad],'lr':3e-5},{'params':head.parameters(),'lr':.0003}],weight_decay=.01)
 config={'base_model':basepath,'init_adapter':str(init/'best_adapter'),'pilot_train_rows':8000,'validation_rows':len(raw['eval']),'init_was_trained_on_full_48000':True,'bin_centers':centers.cpu().tolist(),'loss':'0.5 soft-label CE plus 0.5 MSE of expected length/1000','method_reference':'https://arxiv.org/html/2602.11812v1#S3.SS2','adaptation':'Gemma LoRA last+mean features; not an EGTP reproduction','selection':'qualified all-three first then minimum MAE over validation decoding alternatives','test_accessed':False,'data_sha256':{s:hashlib.sha256((data/f'{s}.jsonl').read_bytes()).hexdigest() for s in raw}}
 (root/'config.json').write_text(json.dumps(config,indent=2));best_key=(1,float('inf'));history=[];started=time.time();step=0
 def logits(ids,mask):
  with torch.autocast('cuda',dtype=torch.bfloat16):h=model(input_ids=ids,attention_mask=mask).last_hidden_state
  last=h[torch.arange(len(ids),device='cuda'),mask.sum(1)-1].float();mean=(h.float()*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True);return head(torch.cat([last,mean],1))
 for epoch in range(3):
  model.train();head.train();opt.zero_grad()
  for i,(ids,mask,y) in enumerate(loaders['train']):
   z=logits(ids.cuda(),mask.cuda());y=y.cuda();nearest=(y[:,None]-centers).abs().argmin(1);soft=(-(torch.arange(len(centers),device='cuda')[None,:]-nearest[:,None]).abs().float()).softmax(1);prob=z.softmax(1);loss=.5*(-soft*z.log_softmax(1)).sum(1).mean()+.5*nn.functional.mse_loss((prob@centers)/1000,y/1000)
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
   divisor=min(16,len(loaders['train'])-(i//16)*16);(loss/divisor).backward()
   if (i+1)%16==0 or i+1==len(loaders['train']):
    nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters()),1);opt.step();opt.zero_grad();step+=1
    if step%10==0:
     progress={'epoch':epoch+1,'step':step,'total_steps':375,'loss':float(loss.detach()),'elapsed_seconds':time.time()-started};(root/'progress.json').write_text(json.dumps(progress));print(json.dumps(progress),flush=True)
  model.eval();head.eval();pp=[]
  with torch.inference_mode():
   for ids,mask,y in loaders['eval']:pp.append(logits(ids.cuda(),mask.cuda()).softmax(1).cpu())
  prob=torch.cat(pp);cc=centers.cpu();target=torch.tensor([r['target'] for r in raw['eval']]);decoders={'median':cc[(prob.cumsum(1)>=.5).int().argmax(1)],'mean':prob@cc,'mode':cc[prob.argmax(1)]}
  for width in [50,100]:decoders[f'window{width}']=cc[(prob@((cc[:,None]-cc[None,:]).abs()<=width).float()).argmax(1)]
  metrics=[]
  for name,pred in decoders.items():
   err=(pred-target).abs();m={'epoch':epoch+1,'decoder':name,'mae':float(err.mean()),'acc50':float((err<=50).float().mean()),'acc100':float((err<=100).float().mean())};metrics.append(m);key=(0 if m['mae']<100 and m['acc50']>=.45 and m['acc100']>=.65 else 1,m['mae'])
   if key<best_key:
    best_key=key;model.save_pretrained(root/'best_adapter');tok.save_pretrained(root/'best_adapter');torch.save(head.state_dict(),root/'ordinal_head.pt');(root/'best.json').write_text(json.dumps(m));(root/'best_validation.jsonl').write_text(''.join(json.dumps({'id':r['id'],'target':r['target'],'prediction':p})+'\n' for r,p in zip(raw['eval'],pred.tolist())))
  history.extend(metrics);(root/'metrics.json').write_text(json.dumps(history,indent=2));print('VALIDATION '+json.dumps(metrics),flush=True)
 (root/'complete.json').write_text(json.dumps({'best_mae':best_key[1],'test_accessed':False,'elapsed_seconds':time.time()-started}))
if __name__=='__main__':main()
