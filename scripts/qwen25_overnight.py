"""Resumable five-stage offline Qwen2.5 full-prompt length experiment.

Run on the GPU container. Only the small prediction head is trained.
Every subprocess is isolated; the supervisor never terminates other workloads.
"""
import argparse, collections, contextlib, fcntl, gzip, hashlib, json, os
from pathlib import Path
import random, subprocess, sys, time, traceback

MODEL = '/vllm-workspace/nano-vllm-experiments/inferlength-qwen7-fullprompt-v1/model'
REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'
SEED = 42
SHARDS = 8

def atomic(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)); tmp.replace(p)

def rows(p):
    if not Path(p).exists(): return []
    # JSONL records end with LF. str.splitlines() also splits literal Unicode
    # U+0085/U+2028/U+2029 inside valid JSON strings containing prompt text.
    with Path(p).open(encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare(root):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    cfg = dict(model=MODEL, revision=REVISION, temperature=0, top_p=1,
               seed=SEED, max_tokens=16384, max_input_tokens=16384,
               max_model_len=32768, chat_template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(),
               input_sha256=sha(root/'candidates.jsonl.gz'), full_prompt=True,
               split_sizes=dict(train=20000, validation=2000, test=2000), shards=SHARDS)
    atomic(root/'config.json', cfg)
    pools = collections.defaultdict(list); seen=set(); counts=collections.Counter()
    with gzip.open(root/'candidates.jsonl.gz', 'rt') as f:
        for line in f:
            r=json.loads(line); name=r['source']; counts[name+'.raw']+=1
            # One first-user prompt per source conversation. Normalized text is
            # a conservative group key, irrespective of dataset and source ID.
            key=hashlib.sha256(' '.join(r['messages'][0]['content'].lower().split()).encode()).hexdigest()
            if key in seen: counts[name+'.duplicate']+=1; continue
            seen.add(key)
            ids=tok.apply_chat_template(r['messages'], tokenize=True, add_generation_prompt=True, return_dict=False)
            if not 1 <= len(ids) <= cfg['max_input_tokens']:
                counts[name+'.outside_input_budget']+=1; continue
            r.update(id=key, prompt_token_ids=ids, prompt_tokens=len(ids))
            pools[name].append(r)
    rng=random.Random(SEED)
    for pool in pools.values(): rng.shuffle(pool)
    # Allocate each source across splits before applying a documented fallback.
    quotas=dict(wildchat=8000,ultrachat=6000,longalign=4000,longwriter=2000)
    split_rows={s:[] for s in cfg['split_sizes']}
    for name, base in quotas.items():
        available=pools[name]; want=int(base*1.2); take=min(want,len(available))
        nval=take//12; ntest=take//12; ntrain=take-nval-ntest
        for split,n in [('train',ntrain),('validation',nval),('test',ntest)]:
            split_rows[split].extend(available[:n]); del available[:n]
    leftovers=[r for p in pools.values() for r in p]; rng.shuffle(leftovers)
    for split,n in cfg['split_sizes'].items():
        missing=n-len(split_rows[split]); assert missing>=0
        assert len(leftovers)>=missing, 'Insufficient eligible unique prompts'
        split_rows[split].extend(leftovers[:missing]); del leftovers[:missing]
        rng.shuffle(split_rows[split])
        p=root/(split+'.jsonl'); tmp=p.with_suffix('.tmp')
        with tmp.open('w') as f:
            for r in split_rows[split]: f.write(json.dumps(r,ensure_ascii=False)+'\n')
        tmp.replace(p)
    sets=[set(r['id'] for r in v) for v in split_rows.values()]
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))
    atomic(root/'stage1.complete.json', dict(counts=counts,
        splits={s:dict(n=len(v),sources=dict(collections.Counter(r['source'] for r in v)),sha256=sha(root/(s+'.jsonl'))) for s,v in split_rows.items()},
        limitations=['Exact normalized deduplication; semantic duplicates may remain.',
        'WildChat and UltraChat sampled from fixed shards, not uniform over entire repositories.',
        'Input budget filters are reported; unavailable source quota is filled from other eligible sources.']))

def repair_jsonl(p):
    """Only remove a torn final write; corruption elsewhere is fatal."""
    if not p.exists(): return
    with p.open('rb+') as f:
        good=0
        while True:
            line=f.readline()
            if not line: break
            try: json.loads(line)
            except json.JSONDecodeError:
                assert not f.read(), 'Corruption before last line'
                f.truncate(good); break
            good=f.tell()

def generate(root, shard):
    os.environ['VLLM_USE_FLASHINFER_SAMPLER']='0'
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    selected=[]
    for split in ['train','validation','test']:
        selected += [dict(r,split=split) for r in rows(root/(split+'.jsonl'))[shard::SHARDS]]
    dest=root/f'labels-{shard}.jsonl'; repair_jsonl(dest)
    done={r['id'] for r in rows(dest)}
    pending=[r for r in selected if r['id'] not in done]
    if pending:
        llm=LLM(model=MODEL, tensor_parallel_size=1, dtype='bfloat16',
            gpu_memory_utilization=.32, max_model_len=32768,
            enforce_eager=True, max_num_seqs=16, max_num_batched_tokens=4096,
            enable_prefix_caching=True, seed=SEED)
        params=SamplingParams(temperature=0,top_p=1,max_tokens=16384,seed=SEED)
        with dest.open('a') as f:
            for start in range(0,len(pending),32):
                batch=pending[start:start+32]
                out=llm.generate([TokensPrompt(prompt_token_ids=r['prompt_token_ids']) for r in batch], params, use_tqdm=False)
                assert len(out)==len(batch)
                for r,o in zip(batch,out):
                    assert list(o.prompt_token_ids)==r['prompt_token_ids']
                    o=o.outputs[0]; assert o.finish_reason in ('stop','length')
                    record={k:v for k,v in r.items() if k not in ('messages','prompt_token_ids')}
                    record.update(target=len(o.token_ids),finish_reason=o.finish_reason,
                                  completion_token_ids=list(o.token_ids))
                    f.write(json.dumps(record,ensure_ascii=False)+'\n')
                f.flush(); os.fsync(f.fileno())
                atomic(root/f'generate-{shard}.progress.json',dict(done=len(done)+min(start+32,len(pending)),total=len(selected),time=time.time()))
    actual=rows(dest); assert len(actual)==len(selected) and len({r['id'] for r in actual})==len(selected)
    atomic(root/f'generate-{shard}.complete.json',dict(n=len(actual),sha256=sha(dest)))

def features(root, shard):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(4)
    selected=[]
    for split in ['train','validation','test']:
        selected += [dict(r,split=split) for r in rows(root/(split+'.jsonl'))[shard::SHARDS]]
    cache=root/f'features-{shard}'; cache.mkdir(exist_ok=True)
    model=None
    for start in range(0,len(selected),16):
        dest=cache/f'{start:06d}.pt'
        if dest.exists():
            saved=torch.load(dest,map_location='cpu',weights_only=True)
            assert saved['ids']==[r['id'] for r in selected[start:start+16]]
            continue
        if model is None:
            model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,
                local_files_only=True,attn_implementation='sdpa',device_map='cuda').eval()
        pooled=[]; ids=[]
        with torch.inference_mode():
            for r in selected[start:start+16]:
                inp=torch.tensor([r['prompt_token_ids']],device='cuda')
                hidden=model.model(input_ids=inp,use_cache=False,return_dict=True).last_hidden_state[0]
                ent=[]
                for pos in range(0,len(hidden),64):
                    lp=F.log_softmax(model.lm_head(hidden[pos:pos+64]).float(),dim=-1)
                    ent.append(-(lp.exp()*lp).sum(-1))
                    del lp
                weights=torch.softmax(torch.cat(ent),dim=0)
                feature=(hidden.float()*weights[:,None]).sum(0).cpu()
                assert torch.isfinite(feature).all()
                pooled.append(feature); ids.append(r['id'])
        tmp=dest.with_suffix('.tmp'); torch.save(dict(ids=ids,x=torch.stack(pooled)),tmp);tmp.replace(dest)
        atomic(root/f'features-{shard}.progress.json',dict(done=min(start+16,len(selected)),total=len(selected),time=time.time()))
    atomic(root/f'features-{shard}.complete.json',dict(n=len(selected),pooling='softmax(token entropy), temperature=1; final hidden state; full rendered prompt'))

def metrics(pred,y):
    e=(pred-y).abs()
    return dict(n=len(y),MAE=e.mean().item(),Acc50=(e<=50).float().mean().item(),Acc100=(e<=100).float().mean().item())

def train(root):
    import torch, numpy as np
    import torch.nn.functional as F
    from inferlength_upstream_head import EGTPHead
    torch.set_num_threads(4)
    byid={}
    for shard in range(SHARDS):
        for p in sorted((root/f'features-{shard}').glob('*.pt')):
            d=torch.load(p,map_location='cpu',weights_only=True)
            for rid,x in zip(d['ids'],d['x']):
                assert rid not in byid; byid[rid]=x
    labels={r['id']:r for shard in range(SHARDS) for r in rows(root/f'labels-{shard}.jsonl')}
    data={}
    for split in ['train','validation']:
        rs=rows(root/(split+'.jsonl'))
        data[split]=(torch.stack([byid[r['id']] for r in rs]).cuda(),torch.tensor([labels[r['id']]['target'] for r in rs],dtype=torch.float32,device='cuda'))
    tx,ty=data['train']; vx,vy=data['validation']
    lo,hi=np.quantile(ty.cpu().numpy(),[.01,.99]); hi=max(hi,lo+1)
    configs=[dict(name='inferlength_original',bins=20,loss='original',lr=2e-5),
             dict(name='mae20',bins=20,loss='mae',lr=2e-5),
             dict(name='mae64',bins=64,loss='mae',lr=2e-5)]
    results=[]
    for cfg in configs:
        out=root/cfg['name'];out.mkdir(exist_ok=True)
        if (out/'complete.json').exists():
            results.append(json.loads((out/'complete.json').read_text()));continue
        torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
        head=EGTPHead(tx.shape[1],cfg['bins'],(float(lo),float(hi))).cuda()
        opt=torch.optim.AdamW(head.parameters(),lr=cfg['lr'],weight_decay=0)
        best=float('inf'); bad=0; first=0; hist=[]; checkpoint=out/'resume.pt'
        if checkpoint.exists():
            d=torch.load(checkpoint,weights_only=False);head.load_state_dict(d['head']);opt.load_state_dict(d['optimizer'])
            best=d['best'];bad=d['bad'];first=d['epoch']+1;hist=d['history'];torch.set_rng_state(d['rng'].cpu());torch.cuda.set_rng_state(d['cuda_rng'].cpu())
        for epoch in range(first,200):
            head.train();perm=torch.randperm(len(tx),device='cuda');total=0
            for start in range(0,len(tx),256):
                idx=perm[start:start+256];logits,pred=head(tx[idx]);y=ty[idx]
                kl=F.kl_div(F.log_softmax(logits,dim=-1),head.soft_labels(y),reduction='batchmean')
                loss=.95*kl+.05*F.mse_loss(pred,y) if cfg['loss']=='original' else F.l1_loss(pred,y)+.1*kl
                assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step();total+=loss.item()*len(idx)
            head.eval()
            with torch.no_grad(): pred=torch.cat([head(vx[s:s+256])[1] for s in range(0,len(vx),256)])
            met=metrics(pred,vy);hist.append(dict(epoch=epoch+1,loss=total/len(tx),validation=met))
            if met['MAE']<best:
                best=met['MAE'];bad=0
                torch.save(dict(state_dict=head.state_dict(),config=cfg,input_dim=tx.shape[1],target_range=[float(lo),float(hi)],best_epoch=epoch+1,validation=met),out/'best.pt')
            else: bad+=1
            tmp=checkpoint.with_suffix('.tmp');torch.save(dict(head=head.state_dict(),optimizer=opt.state_dict(),best=best,bad=bad,epoch=epoch,history=hist,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),tmp);tmp.replace(checkpoint)
            atomic(out/'history.json',hist)
            print(json.dumps(dict(candidate=cfg['name'],epoch=epoch+1,validation=met)),flush=True)
            if bad>=10:break
        result=dict(name=cfg['name'],validation_MAE=best,epochs=len(hist));atomic(out/'complete.json',result);results.append(result)
    winner=min(results,key=lambda r:r['validation_MAE'])
    atomic(root/'stage4.complete.json',dict(candidates=results,selected=winner['name'],selection='minimum validation MAE; test not consulted'))

def evaluate(root):
    import torch
    from inferlength_upstream_head import EGTPHead
    chosen=json.loads((root/'stage4.complete.json').read_text())['selected']
    ck=torch.load(root/chosen/'best.pt',map_location='cpu',weights_only=False)
    head=EGTPHead(ck['input_dim'],ck['config']['bins'],tuple(ck['target_range']));head.load_state_dict(ck['state_dict']);head.eval()
    labels={r['id']:r for s in range(SHARDS) for r in rows(root/f'labels-{s}.jsonl')}
    byid={}
    for s in range(SHARDS):
        for p in sorted((root/f'features-{s}').glob('*.pt')):
            d=torch.load(p,map_location='cpu',weights_only=True);byid.update(zip(d['ids'],d['x']))
    report=dict(selected=chosen,model=MODEL,revision=REVISION,config=json.loads((root/'config.json').read_text()),validation=ck['validation'])
    train_y=torch.tensor([labels[r['id']]['target'] for r in rows(root/'train.jsonl')],dtype=torch.float32)
    rs=rows(root/'test.jsonl'); y=torch.tensor([labels[r['id']]['target'] for r in rs],dtype=torch.float32)
    with torch.no_grad():pred=torch.cat([head(torch.stack([byid[r['id']] for r in rs[s:s+256]]))[1] for s in range(0,len(rs),256)])
    report['test']=metrics(pred,y);report['constant_median_baseline']=metrics(torch.full_like(y,train_y.median()),y)
    report['test_by_source']={}
    for source in sorted({r['source'] for r in rs}):
        idx=torch.tensor([i for i,r in enumerate(rs) if r['source']==source]);report['test_by_source'][source]=metrics(pred[idx],y[idx])
    report['length_capped_by_split']={s:sum(labels[r['id']]['finish_reason']=='length' for r in rows(root/(s+'.jsonl'))) for s in ['train','validation','test']}
    m=report['test'];report['target_thresholds_met']=m['MAE']<100 and m['Acc50']>=.45 and m['Acc100']>=.65
    atomic(root/'report.json',report)
    with (root/'test_predictions.jsonl').open('w') as f:
        for r,p,t in zip(rs,pred.tolist(),y.tolist()):f.write(json.dumps(dict(id=r['id'],source=r['source'],pred=p,target=t))+'\n')
    torch.save(ck,root/'mlp_head.pt')
    (root/'RESULTS.md').write_text(f"# Qwen2.5-7B full-prompt length predictor\n\nSelected: {chosen}\n\nTest: {json.dumps(m)}\n\nTarget thresholds met: {report['target_thresholds_met']}\n\nSee report.json for baselines, source breakdown and capped labels.\n")
    atomic(root/'stage5.complete.json',dict(report_sha256=sha(root/'report.json'),head_sha256=sha(root/'mlp_head.pt'),finished=time.time()))

def supervise(root):
    lock=(root/'supervisor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',VLLM_USE_FLASHINFER_SAMPLER='0')
    def status(stage,**kw):atomic(root/'status.json',dict(stage=stage,time=time.time(),supervisor_pid=os.getpid(),**kw))
    def invoke(mode,shard=0):
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(shard)
        log=(root/f'{mode}-{shard}.log').open('a')
        return subprocess.Popen([sys.executable,'-u',__file__,'--root',str(root),'--mode',mode,'--shard',str(shard)],stdout=log,stderr=subprocess.STDOUT,env=env)
    for stage,mode,count,marker in [(1,'prepare',1,'stage1.complete.json'),(2,'generate',SHARDS,'stage2.complete.json'),(3,'features',SHARDS,'stage3.complete.json'),(4,'train',1,'stage4.complete.json'),(5,'evaluate',1,'stage5.complete.json')]:
        if (root/marker).exists():continue
        status(stage,mode=mode,state='running')
        for attempt in range(4):
            procs=[]
            for s in range(count):
                if mode in ('generate','features') and (root/f'{mode}-{s}.complete.json').exists():continue
                procs.append(invoke(mode,s))
                if count>1:time.sleep(25)
            codes=[p.wait() for p in procs]
            if all(c==0 for c in codes):break
            status(stage,mode=mode,state='retrying',attempt=attempt+1,exit_codes=codes)
            if attempt==3:raise RuntimeError(f'{mode} failed after four attempts: {codes}')
            time.sleep(30)
        if mode in ('generate','features'):
            assert all((root/f'{mode}-{s}.complete.json').exists() for s in range(SHARDS))
            atomic(root/marker,dict(finished=time.time()))
        assert (root/marker).exists()
    status(5,state='complete',report=str(root/'report.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--mode',choices=['supervise','prepare','generate','features','train','evaluate'],default='supervise');p.add_argument('--shard',type=int,default=0);a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
    try:
        if a.mode in ('generate','features'):globals()[a.mode](a.root,a.shard)
        else:globals()[a.mode](a.root)
    except Exception:
        atomic(a.root/f'{a.mode}-{a.shard}.failure.json',dict(time=time.time(),traceback=traceback.format_exc()))
        if a.mode=='supervise':atomic(a.root/'status.json',dict(state='failed',time=time.time(),traceback=traceback.format_exc()))
        raise
