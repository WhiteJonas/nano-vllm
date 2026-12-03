"""Known-configuration offline labels, sharded and resumable; no online service."""
import argparse,json,hashlib,time,os
from pathlib import Path

def parser():
 p=argparse.ArgumentParser()
 p.add_argument('--input',required=True);p.add_argument('--output',required=True)
 p.add_argument('--thinking',choices=['on','off'],required=True,help='Must match deployed Qwen3 generation mode; no implicit default')
 p.add_argument('--model',default='/dc-hl/share_model_zoo/Qwen/Qwen3-8B')
 p.add_argument('--limit',type=int,default=5000);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=4)
 return p

def main(a):
 thinking=a.thinking=='on'
 os.environ['VLLM_USE_FLASHINFER_SAMPLER']='0'
 from vllm import LLM,SamplingParams
 from transformers import AutoTokenizer
 source=Path(a.input)
 if source.stem not in ('train','eval'):raise ValueError('Only development splits are allowed here')
 rows=[json.loads(x) for x in source.open()][:a.limit];rows=rows[a.shard::a.shards]
 root=Path(a.output);root.mkdir(parents=True,exist_ok=True);dest=root/f'{source.stem}-{a.shard}.jsonl'
 cfg={'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'model':a.model,'thinking':thinking,'temperature':0,'max_tokens':16384,'seed':42,'shard':a.shard,'shards':a.shards,'limit':a.limit,'sampler':'native','test_accessed':False}
 manifest=root/f'{source.stem}-{a.shard}.config.json'
 if manifest.exists() and json.loads(manifest.read_text())!=cfg:raise RuntimeError('Resume config mismatch')
 manifest.write_text(json.dumps(cfg,indent=2));seen=set()
 if dest.exists():
  for line in dest.open():seen.add(json.loads(line)['id'])
 rows=[r for r in rows if r['id'] not in seen]
 if not rows:
  (root/f'{source.stem}-{a.shard}.complete.json').write_text(json.dumps({'total':len(seen),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}))
  return
 tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
 prompts=[tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True,enable_thinking=thinking) for r in rows]
 lengths=[len(tok.encode(p,add_special_tokens=False)) for p in prompts]
 maxlen=max(24576,max(lengths)+16384)
 if maxlen>40960:raise RuntimeError('Prompt too long; no silent truncation')
 llm=LLM(model=a.model,tensor_parallel_size=1,dtype='bfloat16',gpu_memory_utilization=.7,max_model_len=maxlen,enforce_eager=True,max_num_seqs=32,enable_prefix_caching=True)
 params=SamplingParams(temperature=0,max_tokens=16384,seed=42)
 with dest.open('a') as f:
  for start in range(0,len(rows),64):
   outputs=llm.generate(prompts[start:start+64],params)
   for r,request in zip(rows[start:start+64],outputs):
    o=request.outputs[0];record={**r,'public_target':r['target'],'target':len(o.token_ids),'source_prompt_tokens':len(request.prompt_token_ids),'finish_reason':o.finish_reason,'thinking_enabled':thinking,'label_source':f'local_qwen3_8b_greedy_thinking_{a.thinking}_cap16384'}
    f.write(json.dumps(record,ensure_ascii=False)+'\n')
   f.flush();print(json.dumps({'split':source.stem,'shard':a.shard,'new_completed':min(start+64,len(rows)),'new_total':len(rows),'unix_time':time.time()}),flush=True)
 (root/f'{source.stem}-{a.shard}.complete.json').write_text(json.dumps({'total':len(rows)+len(seen),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}))
if __name__=='__main__':
 main(parser().parse_args())
