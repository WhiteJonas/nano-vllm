"""Complete evidence suite: natural generation, MTP, scheduling, prefix, TP, profiler.

All throughput counts completion tokens. Synthetic fixtures are explicitly labelled.
Run each CLI case in a fresh process; model loading is excluded from timing.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import time
import statistics
import hashlib
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.sampling_params import SamplingParams

PROMPTS = [
    "Explain how KV caching reduces the cost of autoregressive decoding.",
    "请比较连续批处理与静态批处理，分别说明它们适用的场景。",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n",
    "A server receives a short request while a long request is decoding. Explain how scheduling can affect latency.",
    "问：线性注意力的状态与全注意力 KV cache 有什么区别？答：",
    "Summarize: Prefill processes the prompt in parallel. Decode produces one token at a time. Memory traffic often limits decode speed.",
]

def sync():
    torch.cuda.synchronize()

def inputs(tok, args):
    if getattr(args,"prompts_file",""):
        entries=json.loads(Path(args.prompts_file).read_text(encoding="utf-8"))
        prompts=[entry["prompt"] for entry in entries if args.task=="mixed" or entry["task"]==args.task]
        assert prompts,"No matching prompts"
    else:
        prompts = PROMPTS if args.task == "mixed" else [dict(code=PROMPTS[2], qa=PROMPTS[4], summary=PROMPTS[5], open="写一个关于时间旅行的短故事，要求有出乎意料的结尾。")[args.task]]
    rows = [tok.encode(p, add_special_tokens=False) for p in prompts]
    if args.length:
        rows = [(p*((args.length+len(p)-1)//len(p)))[:args.length] for p in rows]
    return [rows[i % len(rows)] for i in range(args.batch)]

def make_engine(args, spec=False, **extra):
    if args.hf_conv:
        # Diagnostic ablation: preserve all other code, use HF's conv1d in decode.
        from nanovllm.layers.gated_deltanet import GatedDeltaNet
        old_conv=GatedDeltaNet._causal_conv
        def hf_conv(self,x,conv_state=None):
            if conv_state is None or len(x)!=1:
                return old_conv(self,x,conv_state)
            window=torch.cat([conv_state,x.T[None]],dim=-1)
            y=torch.nn.functional.conv1d(window,self.conv1d.weight,self.conv1d.bias,groups=self.conv_dim)
            return torch.nn.functional.silu(y)[0].T,window[:,:,1:]
        GatedDeltaNet._causal_conv=hf_conv
    kw = dict(dtype=torch.float32 if args.dtype == "fp32" else torch.bfloat16,
              max_num_seqs=args.capacity, max_linear_state_seqs=args.capacity,
              num_kvcache_blocks=args.blocks, block_size=args.block_size,
              max_model_len=max(args.length+args.new_tokens+32, 8192),
              enable_prefix_cache=args.prefix, tensor_parallel_size=args.tp)
    kw.update(extra)
    if spec:
        from nanovllm.spec.config import SpecDecodeConfig
        from nanovllm.spec.spec_engine import SpecLLMEngine
        cfg = SpecDecodeConfig(method="draft", draft_model=args.draft_model, gamma=args.gamma,
                               draft_num_kvcache_blocks=args.blocks) if args.draft_model else SpecDecodeConfig(
                                   method="mtp", gamma=args.gamma, snapshot_linear_state=not args.no_snapshot)
        return SpecLLMEngine(args.model, cfg, **kw)
    return LLMEngine(args.model, **kw)

def pool_usage(engine):
    pool = getattr(engine.model_runner, "state_pool", None)
    return dict(pool_attributes={k:len(v) for k,v in vars(pool).items() if isinstance(v,(dict,list,set))} if pool else {},
                free_kv_blocks=len(engine.block_manager.free_block_ids))

def measured(engine, rows, args):
    sp = [SamplingParams(temperature=args.temperature, max_tokens=len(p)+args.new_tokens, ignore_eos=True) for p in rows]
    sync(); start_unix=time.time(); t0=time.perf_counter()
    outs=engine.generate(rows,sp)
    sync(); dt=time.perf_counter()-t0
    generated=[o["token_ids"][len(p):] for p,o in zip(rows,outs)]
    assert len(generated)==len(rows)
    assert all(len(p)==args.new_tokens for p in generated), "Unexpected completion length"
    return dict(seconds=dt, start_unix=start_unix, end_unix=time.time(), completion_tokens=sum(map(len,generated)),
                throughput=sum(map(len,generated))/dt, generated=generated,
                pool_usage=pool_usage(engine), peak_allocated_bytes=torch.cuda.max_memory_allocated())

def generation(args):
    tok=AutoTokenizer.from_pretrained(args.model)
    rows=inputs(tok,args)
    if args.mode=="hf":
        dtype=torch.float32 if args.dtype=="fp32" else torch.bfloat16
        model=AutoModelForCausalLM.from_pretrained(args.model,dtype=dtype).to("cuda",dtype).eval()
        result=[]
        with torch.inference_mode():
            for p in rows:
                ids=torch.tensor([p],device="cuda")
                sync(); t0=time.perf_counter()
                out=model.generate(ids,max_new_tokens=args.new_tokens,do_sample=False,
                                   eos_token_id=None,pad_token_id=tok.pad_token_id or 0)
                sync()
                result.append(dict(seconds=time.perf_counter()-t0,generated=out[0,len(p):].tolist()))
        return dict(input_ids=rows, results=result, actual_dtypes=sorted({str(p.dtype) for p in model.parameters()}))
    engine=make_engine(args,args.mode=="mtp")
    try:
        engine.generate([rows[0]], SamplingParams(temperature=0,max_tokens=len(rows[0])+2,ignore_eos=True))
        result=[]
        for rep in range(args.repeats):
            torch.manual_seed(args.seed+rep)
            if args.mode=="mtp":
                engine.spec_runner.stats=type(engine.spec_runner.stats)()
            torch.cuda.reset_peak_memory_stats()
            value=measured(engine,rows,args)
            if args.mode=="mtp": value["spec_stats"]=engine.spec_stats()
            result.append(value)
            print("REPEAT",rep,"seconds",value["seconds"],"completion_tokens",value["completion_tokens"],flush=True)
        return dict(input_ids=rows,results=result,median_seconds=statistics.median(r["seconds"] for r in result),
                    effective_prefix=engine.config.enable_prefix_cache)
    finally:
        engine.exit()

def framework(args):
    import numpy as np
    from benchmarks.bench_harness import make_trace, run_trace, compute_metrics
    from nanovllm.engine.policy import build_policy
    engine=make_engine(args,scheduling_policy=build_policy(args.policy))
    count=[0]
    old=engine.scheduler.preempt
    def preempt(seq):
        count[0]+=1
        return old(seq)
    engine.scheduler.preempt=preempt
    try:
        trace=make_trace(args.trace,args.batch,args.rate,prompt_len_range=(32,128),
                         output_len_range=(16,96),seed=args.seed,output_dist="heavy")
        torch.cuda.reset_peak_memory_stats()
        t0=time.perf_counter()
        records=run_trace(engine,trace,args.policy)
        sync(); dt=time.perf_counter()-t0
        assert all(r.finish_time is not None for r in records), "Incomplete requests"
        metrics=compute_metrics(records,1.0,0.05,dt)
        for name in ("ttft","tpot"):
            values=[getattr(r,name) for r in records if getattr(r,name) is not None]
            if values: metrics[name]["p95"]=float(np.percentile(values,95))
        return dict(metrics=metrics,preemptions=count[0],pool_usage=pool_usage(engine),
                    records=[vars(r) for r in records],trace=[vars(r) for r in trace],
                    peak_allocated_bytes=torch.cuda.max_memory_allocated())
    finally:
        engine.exit()

def prefix(args):
    engine=make_engine(args)
    try:
        # Warm an exact full-block prefix, then reuse it in subsequent requests.
        rows=inputs(engine.tokenizer,args)
        values=[]
        for _ in range(3):
            values.append(measured(engine,rows,args))
        return dict(input_ids=rows,results=values,effective_prefix=engine.config.enable_prefix_cache,
                    cached_tokens=engine.block_manager.num_cached_tokens_total)
    finally:
        engine.exit()

def profile(args):
    engine=make_engine(args,args.profile_spec)
    try:
        rows=inputs(engine.tokenizer,args)
        engine.generate([rows[0]],SamplingParams(temperature=0,max_tokens=len(rows[0])+2,ignore_eos=True))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=True,profile_memory=True) as prof:
            value=measured(engine,rows,args)
        trace=Path(args.out).with_suffix(".trace.json")
        prof.export_chrome_trace(str(trace))
        Path(args.out).with_suffix(".operators.txt").write_text(prof.key_averages().table(sort_by="self_cuda_time_total",row_limit=40))
        return dict(result=value,trace=str(trace),spec_stats=engine.spec_stats() if args.profile_spec else {})
    finally:
        engine.exit()

def lifecycle(args):
    engine=make_engine(args,True)
    rows=inputs(engine.tokenizer,args)
    results=[]
    try:
        for length in (1,2,7,32,1,2,7,32):
            args.new_tokens=length
            value=measured(engine,rows,args)
            pool=engine.model_runner.state_pool
            assert not pool.seq_to_row, "State rows leaked after completion"
            assert not engine.spec_runner._last_hidden, "MTP hidden cache leaked after completion"
            assert len(pool.free_rows)==engine.config.max_num_seqs
            assert len(engine.block_manager.free_block_ids)==args.blocks
            if args.draft_model:
                assert not engine.draft_runner.mirror
                assert not engine.draft_runner.model_runner.state_pool.seq_to_row
                assert len(engine.draft_runner.block_manager.free_block_ids)==args.blocks
            results.append(value)
        # Choose a real predicted token as an artificial EOS to force an early exit.
        engine.scheduler.eos=results[-1]["generated"][0][0]
        sp=[SamplingParams(temperature=0,max_tokens=len(p)+32,ignore_eos=False) for p in rows]
        eos_out=engine.generate(rows,sp)
        eos_generated=[o["token_ids"][len(p):] for p,o in zip(rows,eos_out)]
        assert len(eos_generated[0])==1, "Forced first-token EOS did not stop"
        assert not engine.model_runner.state_pool.seq_to_row
        assert not engine.spec_runner._last_hidden
        assert len(engine.block_manager.free_block_ids)==args.blocks
        # Reuse after early EOS; ignore_eos must now permit all 32 tokens again.
        results.append(measured(engine,rows,args))
        return dict(results=results,eos_generated=eos_generated,
                    description="Engine reuse, 1/2/7/32-token truncation, forced first-token EOS, reuse after EOS; KV/state release asserted")
    finally:
        engine.exit()

def kernels(args):
    from nanovllm.layers.flash_attention import flash_attn_prefill
    results=[]
    for length in (128,512,1024,2048,4096):
        q=torch.randn(length,16,128,device="cuda",dtype=torch.bfloat16)
        k=torch.randn_like(q); v=torch.randn_like(q)
        cu=torch.tensor([0,length],device="cuda",dtype=torch.int32)
        def flash(): return flash_attn_prefill(q,k,v,cu,cu,scale=128**-.5,causal=True)
        def sdpa(): return torch.nn.functional.scaled_dot_product_attention(q.transpose(0,1)[None],k.transpose(0,1)[None],v.transpose(0,1)[None],is_causal=True)[0].transpose(0,1)
        a,b=flash(),sdpa()
        row=dict(length=length,max_abs_diff=(a.float()-b.float()).abs().max().item())
        for name,fn in (("flash",flash),("sdpa",sdpa)):
            for _ in range(3): fn()
            times=[]
            for _ in range(10):
                sync(); start=time.perf_counter(); fn(); sync(); times.append(time.perf_counter()-start)
            row[name+"_median_s"]=statistics.median(times)
        results.append(row)
    return results

def state_copy(args):
    from nanovllm.spec.state_snapshot import LinearStateSnapshot
    engine=make_engine(args)
    try:
        rows=inputs(engine.tokenizer,args)
        for p in rows:
            engine.add_request(p,SamplingParams(temperature=0,max_tokens=len(p)+64,ignore_eos=True))
        engine.step()
        seqs=list(engine.scheduler.running)
        assert len(seqs)==args.batch
        ids=engine.model_runner.state_pool.rows_of([s.seq_id for s in seqs])
        snap=LinearStateSnapshot(engine.model_runner.linear_state,ids)
        snap.save(); snap.restore(); sync()
        times=dict(save=[],restore=[])
        torch.cuda.reset_peak_memory_stats()
        for _ in range(10):
            for name,fn in (("save",snap.save),("restore",snap.restore)):
                sync(); start=time.perf_counter(); fn(); sync()
                times[name].append(time.perf_counter()-start)
        for bufs in engine.model_runner.linear_state.values():
            bufs["state"][ids]=0.123
            bufs["conv"][ids]=0.456
        snap.restore()
        assert all(torch.equal(bufs[name][ids],snap.saved[layer][name])
                   for layer,bufs in engine.model_runner.linear_state.items() for name in ("state","conv"))
        result=dict(batch_rows=args.batch,pool_rows=args.capacity,snapshot_bytes=snap.nbytes(),
                    save_median_s=statistics.median(times["save"]),restore_median_s=statistics.median(times["restore"]),
                    seconds=times,restore_exact=True,peak_allocated_bytes=torch.cuda.max_memory_allocated())
        for seq in seqs:
            engine.block_manager.deallocate(seq)
            engine.model_runner.state_pool.release(seq.seq_id)
        engine.scheduler.running.clear()
        return result
    finally:
        engine.exit()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",required=True,choices=["hf","nano","mtp","framework","prefix","profile","kernels","lifecycle","state_copy"])
    p.add_argument("--model",required=True); p.add_argument("--out",required=True)
    p.add_argument("--dtype",default="bf16",choices=["bf16","fp32"])
    for name,default in (("batch",6),("capacity",16),("blocks",128),("block-size",256),("new-tokens",64),("length",0),("gamma",3),("repeats",3),("seed",0),("tp",1)):
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--temperature",type=float,default=0); p.add_argument("--rate",type=float,default=5)
    p.add_argument("--task",default="mixed",choices=["mixed","code","qa","summary","open"])
    p.add_argument("--policy",default="fcfs",choices=["fcfs","oracle_sjf","predicted_sjf"])
    p.add_argument("--trace",default="burst",choices=["burst","poisson"])
    p.add_argument("--prefix",action="store_true"); p.add_argument("--no-snapshot",action="store_true")
    p.add_argument("--profile-spec",action="store_true")
    p.add_argument("--draft-model",default="")
    p.add_argument("--hf-conv",action="store_true")
    p.add_argument("--prompts-file",default="")
    args=p.parse_args()
    torch.manual_seed(args.seed)
    path=Path(args.out); path.parent.mkdir(parents=True,exist_ok=True)
    fn=dict(hf=generation,nano=generation,mtp=generation,framework=framework,prefix=prefix,profile=profile,kernels=kernels,lifecycle=lifecycle,state_copy=state_copy)[args.mode]
    arguments=vars(args).copy()
    source_root=Path(__file__).resolve().parents[1]
    source_hashes={str(f.relative_to(source_root)):hashlib.sha256(f.read_bytes()).hexdigest()
                   for f in [Path(__file__).resolve(),*sorted((source_root/"nanovllm").rglob("*.py"))]}
    result=fn(args)
    path.write_text(json.dumps(dict(arguments=arguments,source_sha256=source_hashes,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                         input_kind="repeated_text_length_controlled" if args.length else "raw_natural_prompts_no_chat_template",
                         result=result),ensure_ascii=False,indent=2))
    print("RESULT",str(path),flush=True)

if __name__=="__main__": main()
