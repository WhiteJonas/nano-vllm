"""Same natural-text workload: serial, draining static cohorts, continuous admission."""
import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from transformers import AutoTokenizer
from benchmarks.bench_harness import Request,ReqRecord,add_with_oracle,compute_metrics
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.sampling_params import SamplingParams

QUESTIONS=[
    'Explain the difference between a stack and a queue.',
    'Write a Python function to find duplicate items in a list.',
    '为什么数据库需要索引？请用一个具体例子说明。',
    'Describe how an operating system switches between processes.',
    'Summarize the benefits and risks of caching in a web service.',
    '给一个刚开始学习编程的学生解释递归。',
    'Compare TCP and UDP for an online multiplayer game.',
    'Design a retry strategy for a payment API.',
]


def workload(tok,seed,kind):
    rng=random.Random(seed); requests=[]
    for i in range(24):
        paragraphs=1+i%4
        context=' '.join(f'Record {i*10+j}: the service received {j+1} requests and cached {j%3} responses.'
                         for j in range(paragraphs))
        prompt=f'Case {i}. Context: {context}\nQuestion: {QUESTIONS[i%len(QUESTIONS)]}\nAnswer:'
        ids=tok.encode(prompt,add_special_tokens=False)
        # Different output budgets exercise replacement of completed requests.
        output=[8,16,32,64][(i+seed)%4]
        arrival=0.0 if kind=='burst' else (i//4)*0.75
        requests.append(Request(i,arrival,len(ids),output,ids))
    rng.shuffle(requests)
    return sorted(requests,key=lambda r:r.arrival_time)


def run(engine,trace,mode,capacity):
    records={r.req_id:ReqRecord(r.req_id,r.arrival_time) for r in trace}
    pending=list(trace); next_idx=0; active={}; outputs={}; steps=[]
    limit=1 if mode=='serial' else capacity
    torch.cuda.synchronize(); start=time.perf_counter()
    while next_idx<len(pending) or active:
        now=time.perf_counter()-start
        admit=mode!='static' or not active
        if admit:
            while next_idx<len(pending) and len(active)<limit and pending[next_idx].arrival_time<=now:
                req=pending[next_idx]; seq=add_with_oracle(engine,req)
                active[seq.seq_id]=(seq,req); next_idx+=1
        if not active:
            time.sleep(min(.002,max(0,pending[next_idx].arrival_time-now)))
            continue
        before={sid:s.num_completion_tokens for sid,(s,r) in active.items()}
        live=len(active); finished=engine.step(); torch.cuda.synchronize()
        now=time.perf_counter()-start
        produced=0
        for sid,(seq,req) in active.items():
            increment=seq.num_completion_tokens-before[sid]; produced+=increment
            if increment:
                rec=records[req.req_id]
                if rec.first_token_time is None: rec.first_token_time=now
                rec.token_timestamps.extend([now]*increment)
        steps.append(dict(time=now,active=live,produced=produced))
        for seq in finished:
            _,req=active.pop(seq.seq_id); rec=records[req.req_id]
            rec.finish_time=now; rec.output_len=seq.num_completion_tokens
            assert rec.output_len==req.output_len
            outputs[str(req.req_id)]=seq.token_ids[req.prompt_len:]
        if now>600: raise TimeoutError('Batching case exceeded 600 seconds')
    duration=time.perf_counter()-start
    assert engine.scheduler.is_finished()
    assert len(engine.block_manager.free_block_ids)==engine.config.num_kvcache_blocks
    assert not engine.model_runner.state_pool.seq_to_row
    values=list(records.values()); metrics=compute_metrics(values,1,.05,duration)
    for key in ('ttft','tpot'):
        a=[getattr(r,key) for r in values if getattr(r,key) is not None]
        metrics[key]['p95']=float(np.percentile(a,95))
    metrics['request_latency_p95']=float(np.percentile([r.finish_time-r.arrival_time for r in values],95))
    metrics['peak_allocated_mib']=torch.cuda.max_memory_allocated()/2**20
    return dict(metrics=metrics,records=[asdict(r) for r in values],outputs=outputs,steps=steps)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--capacity',type=int,default=4)
    p.add_argument('--trace',choices=['burst','staggered'],default='burst')
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--dtype',choices=['bf16','fp32'],default='bf16');args=p.parse_args()
    torch.manual_seed(args.seed);tok=AutoTokenizer.from_pretrained(args.model)
    trace=workload(tok,args.seed,args.trace)
    engine=LLMEngine(args.model,dtype=torch.float32 if args.dtype=='fp32' else torch.bfloat16,max_num_seqs=args.capacity,
        max_linear_state_seqs=args.capacity,num_kvcache_blocks=128,block_size=256,
        max_model_len=1024,enable_prefix_cache=False)
    results={m:[] for m in ('serial','static','continuous')}
    try:
        engine.generate([trace[0].prompt_token_ids],SamplingParams(temperature=0,
            max_tokens=trace[0].prompt_len+2,ignore_eos=True))
        # Rotate execution order to reduce systematic order bias.
        modes=list(results)
        for repeat in range(args.repeats):
            for mode in modes[repeat%3:]+modes[:repeat%3]:
                torch.cuda.reset_peak_memory_stats()
                value=run(engine,trace,mode,args.capacity);results[mode].append(value)
                print(mode,repeat,json.dumps(value['metrics']),flush=True)
    finally: engine.exit()
    comparisons={}
    for mode in ('static','continuous'):
        comparisons['serial_vs_'+mode]=[a['outputs']==b['outputs'] for a,b in zip(results['serial'],results[mode])]
    comparisons['static_vs_continuous']=[a['outputs']==b['outputs'] for a,b in zip(results['static'],results['continuous'])]
    root=Path(__file__).resolve().parents[1]
    hashes={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [Path(__file__),*sorted((root/'nanovllm').rglob('*.py'))]}
    result=dict(arguments=vars(args),scope='Natural varied text; fixed output budgets; raw text, no chat template',
        static_definition='Admit an available cohort only when previous cohort drained; remove completed sequences, no padding',
        trace=[asdict(r) for r in trace],results=results,output_equal=comparisons,source_sha256=hashes,
        torch=torch.__version__,gpu=torch.cuda.get_device_name())
    Path(args.out).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
