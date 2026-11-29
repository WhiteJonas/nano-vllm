"""Real dense Qwen3 prefix reuse: cold/warm passes, TTFT and completion throughput."""
import argparse
import gc
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.sampling_params import SamplingParams


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--out',required=True)
    args=p.parse_args();results=[]
    for length in (512,2048,4096):
        for share in (.5,1.):
            for trial,enabled in ((trial,enabled) for trial in range(3) for enabled in (False,True)):
                engine=LLMEngine(args.model,dtype=torch.bfloat16,max_num_seqs=8,
                    num_kvcache_blocks=256,block_size=256,max_model_len=8192,
                    max_num_batched_tokens=65536,enable_prefix_cache=enabled)
                try:
                    assert not engine.model_runner.is_qwen35,'Dense Qwen3 required'
                    text='A cache stores prior computations. Reusing a common prefix avoids repeated work. '
                    base=engine.tokenizer.encode(text,add_special_tokens=False)
                    prefix=(base*((length+len(base)-1)//len(base)))[:length]
                    rows=[]
                    for i in range(8):
                        stem=prefix if i<int(8*share) else engine.tokenizer.encode(f'Unique document {i}. '+text,add_special_tokens=False)
                        stem=(stem*((length+len(stem)-1)//len(stem)))[:length]
                        rows.append(stem+engine.tokenizer.encode(f'\nQuestion {i}: explain the document.',add_special_tokens=False))
                    engine.generate([[10,20]],SamplingParams(temperature=0,max_tokens=4,ignore_eos=True))
                    repeats=[]
                    for repeat in range(3):
                        # Pass zero is cold for the workload; later passes also reuse unique prefixes.
                        params=[SamplingParams(temperature=0,max_tokens=len(x)+32,ignore_eos=True) for x in rows]
                        prefill=[];cached=[0];old_run=engine.model_runner.run
                        def record(seqs,is_prefill):
                            if is_prefill:
                                cached[0]+=sum(s.num_cached_tokens for s in seqs)
                                torch.cuda.synchronize();t=time.perf_counter()
                            value=old_run(seqs,is_prefill)
                            if is_prefill:
                                torch.cuda.synchronize();prefill.append(time.perf_counter()-t)
                            return value
                        engine.model_runner.run=record
                        for x,sp in zip(rows,params):engine.add_request(x,sp)
                        stamps={};generated={};torch.cuda.synchronize();start=time.perf_counter()
                        while not engine.scheduler.is_finished():
                            finished=engine.step();torch.cuda.synchronize();now=time.perf_counter()-start
                            for s in list(engine.scheduler.running)+list(finished):
                                if s.num_completion_tokens and s.seq_id not in stamps:stamps[s.seq_id]=now
                            for s in finished:generated[s.seq_id]=s.token_ids[s.num_prompt_tokens:]
                        seconds=time.perf_counter()-start
                        # Remove the instance override rather than storing a bound
                        # method on its own runner (which creates a reference cycle).
                        del engine.model_runner.run
                        del old_run,record
                        outs=[generated[k] for k in sorted(generated)]
                        assert all(len(x)==32 for x in outs)
                        repeats.append(dict(pass_index=repeat,cache_state='cold' if repeat==0 else 'warm',
                            seconds=seconds,throughput=256/seconds,prefill_seconds=sum(prefill),
                            cached_tokens=cached[0],ttft_seconds=list(stamps.values()),generated=outs))
                    row=dict(prefix_tokens=length,shared_fraction=share,enabled=enabled,trial=trial,results=repeats)
                    results.append(row);print(json.dumps(row),flush=True)
                finally:
                    engine.exit()
                    del engine
                    gc.collect();torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(dict(model=args.model,gpu=torch.cuda.get_device_name(),
        scope='Dense Qwen3 real checkpoint; repeated natural-text length-controlled prefixes, fixed output budgets',
        limitations='Three fresh-engine trials, each with cold and two warm passes; warm passes reuse unique prefixes too',results=results),indent=2),encoding='utf-8')


if __name__=='__main__':main()
