"""Offline repeated-generation probe on TRAIN prompts only; no test access."""
import json,random,statistics,hashlib
from pathlib import Path

def main():
 from vllm import LLM,SamplingParams
 from transformers import AutoTokenizer
 root=Path('/vllm-workspace/nano-vllm-experiments/qwen3-length-noise-probe-v2');root.mkdir(exist_ok=False)
 source=Path('/vllm-workspace/nano-vllm-experiments/gemma3-270m-it-length-20261117-143927/data/train.jsonl')
 rows=[json.loads(x) for x in source.open()];rows.sort(key=lambda r:r['target'])
 rng=random.Random(42);chosen=[rng.choice(rows[i*len(rows)//32:(i+1)*len(rows)//32]) for i in range(32)]
 path='/dc-hl/share_model_zoo/Qwen/Qwen3-8B';tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
 prompts=[tok.apply_chat_template([{'role':'user','content':r['prompt']}],tokenize=False,add_generation_prompt=True,enable_thinking=True) for r in chosen]
 cfg={'target':path,'thinking':True,'max_new_tokens':8192,'max_model_len':12288,'seed':42,'prompt_selection':'32 length-stratified training prompts','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'sampler_backend':'native (VLLM_USE_FLASHINFER_SAMPLER=0)','purpose':'diagnostic, not final accuracy evaluation','test_accessed':False}
 (root/'config.json').write_text(json.dumps(cfg,indent=2))
 llm=LLM(model=path,tensor_parallel_size=1,dtype='bfloat16',gpu_memory_utilization=.7,max_model_len=12288,enforce_eager=True,max_num_seqs=32,enable_prefix_caching=True)
 records=[]
 for mode,params in [('greedy',SamplingParams(temperature=0,max_tokens=8192,seed=42)),('sampled',SamplingParams(n=4,temperature=.6,top_p=.95,top_k=20,max_tokens=8192,seed=42))]:
  results=llm.generate(prompts,params)
  for r,result in zip(chosen,results):
   records.append({'id':r['id'],'mode':mode,'old_target':r['target'],'lengths':[len(o.token_ids) for o in result.outputs],'finish_reasons':[o.finish_reason for o in result.outputs]})
  (root/'results.json').write_text(json.dumps(records,indent=2))
 sampled=[r for r in records if r['mode']=='sampled'];errors=[abs(y-statistics.median(r['lengths'])) for r in sampled for y in r['lengths']]
 report={'sampled_empirical_prompt_median_mae':statistics.mean(errors),'sampled_rows':len(errors),'capped':sum(f=='length' for r in records for f in r['finish_reasons']),'note':'In-sample empirical dispersion only, not a population impossibility proof; probe uses specified settings which may differ from original data.'}
 (root/'complete.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
