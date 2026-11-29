"""RULER throughput and fixed-pool static concurrency; no continuous batching.

Fixed output work (EOS ignored on target, honored on draft). Report sum of output
tokens / sum of synchronized batch times, never the mean of per-request rates.
Both target and draft weights/pools are resident in every mode. Each GPU worker
is TP=1; shards are pooled by GPU-seconds, not claimed as one GPU's wall speed.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'scripts'),str(ROOT/'benchmarks')]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def append(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n')
        f.flush()


def load_engines(cfg):
    import torch
    from transformers import AutoConfig
    from nanovllm import LLM
    hf = AutoConfig.from_pretrained(cfg['target_model'])
    page_bytes = 2*hf.num_hidden_layers*cfg['block_size']*hf.num_key_value_heads*hf.head_dim*2
    pool_pages = int(cfg['target_pool_gib']*2**30)//page_bytes
    runtime = dict(device='cuda',dtype=torch.bfloat16,tensor_parallel_size=1,
                   block_size=cfg['block_size'],enable_prefix_cache=False,with_mtp=False,
                   max_model_len=cfg['max_model_len'],max_num_batched_tokens=cfg['max_num_batched_tokens'],
                   max_num_seqs=1)
    # Scheduler retains single-request configuration; the independent static
    # executor owns and batches requests directly, never submits to Scheduler.
    target = LLM(cfg['target_model'],num_kvcache_blocks=pool_pages,**runtime)
    draft = LLM(cfg['draft_model'],num_kvcache_blocks=cfg['draft_pool_pages'],**runtime)
    return target,draft,page_bytes


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',default='0')
    p.add_argument('--phase',choices=['smoke','throughput','capacity'],required=True)
    p.add_argument('--cases',type=Path)
    p.add_argument('--length',type=int,default=4096)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--mode',choices=['full','compressed','both'],default='both')
    p.add_argument('--batch-size',type=int)
    args = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
    os.environ['TOKENIZERS_PARALLELISM']='false'
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    from nanovllm.compression.importance import ImportanceConfig
    from nanovllm.compression.lookahead import DraftLookaheadGenerator
    from nanovllm.compression.paged_cache import StandaloneKVGenerator
    from nanovllm.compression.static_batch import StaticBatchKVGenerator, required_pages, PageAdmissionError
    from speckv_lookahead import synthetic_long_prompt
    from speckv_preflight import validate_tokenizers
    from bench_speckv import full_run, compressed_run
    cfg=json.loads(args.config.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'batches.jsonl').exists() or (args.output/'report.json').exists():
        raise ValueError('Use a new output directory')
    report=dict(status='running',phase=args.phase,config=cfg,args=vars(args).copy(),
                hostname=platform.node(),gpu=torch.cuda.get_device_name(0),
                pytorch_alloc_conf=os.environ.get('PYTORCH_ALLOC_CONF','default'),
                gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                python=sys.version,packages={p:importlib.metadata.version(p) for p in ['torch','transformers','xxhash']},
                methodology='Static batches; serial prefill then batched decode; no prefix/cache-sharing/preemption. Both models resident. Shared vectorized gather for both controls and draft. Live draft included. Fixed target output; target EOS ignored.',
                source_sha256={str(p.relative_to(ROOT)):sha(p) for d in ['nanovllm','benchmarks','configs']
                               for p in sorted((ROOT/d).rglob('*')) if p.is_file() and p.suffix in ('.py','.json')})
    report['args']={k:str(v) if isinstance(v,Path) else v for k,v in report['args'].items()}
    target=draft=None
    try:
        report['tokenizers'],tokenizer=validate_tokenizers(cfg['target_model'],cfg['draft_model'],['The magic number is 12345.'])
        print('Loading engines',flush=True)
        target,draft,page_bytes=load_engines(cfg)
        report.update(page_bytes=page_bytes,target_pool_pages=target.config.num_kvcache_blocks,
                      target_pool_bytes=target.model_runner.kv_cache.numel()*2,
                      draft_pool_bytes=draft.model_runner.kv_cache.numel()*2,
                      resident_allocated_bytes=torch.cuda.memory_allocated())
        importance=ImportanceConfig(**cfg['importance'])
        batcher=StaticBatchKVGenerator(target,importance)
        lookahead=DraftLookaheadGenerator(draft,target_max_model_len=target.config.max_model_len)
        modes=['full','compressed'] if args.mode=='both' else [args.mode]

        def execute(cases,mode,phase,output_tokens=None,**kwargs):
            torch.cuda.reset_peak_memory_stats()
            result=batcher.run([c['prompt_token_ids'] for c in cases],
                output_tokens=output_tokens or cfg['output_tokens'],compressed=mode=='compressed',
                draft_generator=lookahead,lookahead_tokens=cfg['lookahead_tokens'],**kwargs)
            result.update(mode=mode,phase=phase,case_ids=[c['id'] for c in cases],
                          bucket=args.length,shard=args.shard,gpu=args.gpu)
            result['output_tokens_per_second']=sum(len(r['token_ids']) for r in result['requests'])/result['total_seconds']
            print(f"{phase} {mode} batch={len(cases)} time={result['total_seconds']:.2f}s rate={result['output_tokens_per_second']:.2f} pages={result['peak_target_live_pages']}",flush=True)
            return result

        if args.phase=='smoke':
            prompts=[synthetic_long_prompt(tokenizer,n) for n in (4096,8192)]
            cases=[dict(id=f'smoke/{i}',prompt_token_ids=ids) for i,ids in enumerate(prompts)]
            drafts=[list(lookahead.generate(ids,64).draft_token_ids) for ids in prompts]
            standalone=StandaloneKVGenerator(target,importance)
            tests=[]
            for i,case in enumerate(cases):
                expected_full,_=full_run(target,prompts[i],66,True)
                actual_full=execute([case],'full','smoke',66)
                if expected_full['token_ids'] != actual_full['requests'][0]['token_ids']:
                    raise RuntimeError('B=1 full mismatch vs original engine')
                with standalone.prepare(prompts[i],drafts[i]) as session:
                    token=prompts[i][-1]
                    expected=[]
                    for _ in range(66):
                        token=session.advance(token)[0].argmax().item()
                        expected.append(token)
                actual=execute([case],'compressed','smoke',66,fixed_drafts=[drafts[i]])
                if expected != actual['requests'][0]['token_ids']:
                    raise RuntimeError('B=1 compressed mismatch vs original implementation')
                tests.append(dict(input_tokens=len(prompts[i]),full_exact_66=True,compressed_exact_66=True))
            for mode in modes:
                singles=[execute([c],mode,'smoke',8,**({'fixed_drafts':[d]} if mode=='compressed' else {}))['requests'][0]['token_ids']
                         for c,d in zip(cases,drafts)]
                mixed=execute(cases,mode,'smoke',8,**({'fixed_drafts':drafts} if mode=='compressed' else {}))
                if singles != [r['token_ids'] for r in mixed['requests']]:
                    raise RuntimeError(f'Mixed-length B=2 {mode} output differs; inspect before benchmarking')
                tests.append(dict(mode=mode,mixed_length_batch_exact_8=True))
            report['tests']=tests
            # A production-sized common batch pilot establishes runtime and memory.
            for mode in modes:
                pilot=execute([cases[1]]*8,mode,'pilot',32)
                append(args.output/'batches.jsonl',pilot)

        elif args.phase=='throughput':
            all_cases=[json.loads(line) for line in args.cases.read_text().splitlines()]
            if len(all_cases)!=650 or len({c['id'] for c in all_cases})!=650:
                raise ValueError('Expected 650 distinct input cases')
            report['cases_sha256']=sha(args.cases)
            cases=all_cases[args.shard::args.shards]
            bsize=args.batch_size or cfg['throughput_batch_size']
            for mode in modes:
                execute(cases[:bsize],mode,'warmup',8)
            for offset in range(0,len(cases),bsize):
                block=cases[offset:offset+bsize]
                order=modes if (offset//bsize+args.shard)%2==0 else list(reversed(modes))
                for mode in order:
                    result=execute(block,mode,'throughput')
                    append(args.output/'batches.jsonl',result)
                print(f'PROGRESS {min(offset+bsize,len(cases))}/{len(cases)} both modes',flush=True)
            report['completed_cases_per_mode']=len(cases)

        else:
            cases=[json.loads(line) for line in args.cases.read_text().splitlines()]
            if len(cases)!=650 or len({c['id'] for c in cases})!=650:
                raise ValueError('Capacity requires all 650 distinct RULER cases')
            report['cases_sha256']=sha(args.cases)
            report['capacity_results']={}
            for mode in modes:
                compressed=mode=='compressed'
                cap=cfg['importance']['max_capacity_prompt'] if compressed else None
                def chunks(n):return [cases[i:i+n] for i in range(0,len(cases),n)]
                def need(block):return required_pages([c['prompt_tokens'] for c in block],cfg['output_tokens'],cfg['block_size'],cap,cfg['lookahead_tokens'])
                feasible=[n for n in range(1,len(cases)+1)
                          if all(need(block)<=target.config.num_kvcache_blocks for block in chunks(n))]
                n=max(feasible)
                if n==len(cases):raise RuntimeError('Dataset too small to establish a concurrency boundary')
                rejected_block=next(block for block in chunks(n+1) if need(block)>target.config.num_kvcache_blocks)
                print(f'Capacity candidate {mode}: N={n}, violating N+1 batch needs {need(rejected_block)} pages',flush=True)
                # Validate rejection at the next integer, before any model execution.
                try:
                    execute(rejected_block,mode,'boundary_reject')
                except PageAdmissionError as error:
                    rejected=str(error)
                else:
                    raise RuntimeError('N+1 unexpectedly admitted')
                execute(cases[:2],mode,'warmup',8)
                completed=[]
                for block in chunks(n):
                    passed=execute(block,mode,'capacity')
                    append(args.output/'batches.jsonl',passed)
                    completed.append(passed)
                report['capacity_results'][mode]=dict(max_completed_static_batch=n,
                    next_batch=n+1,next_batch_rejected_reason=rejected,
                    boundary_case_ids=[c['id'] for c in rejected_block],
                    samples=sum(r['batch_size'] for r in completed),
                    preemptions=sum(r['preemptions'] for r in completed),
                    recomputations=sum(r['recomputations'] for r in completed),
                    peak_target_live_pages=max(r['peak_target_live_pages'] for r in completed),
                    peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in completed),
                    total_seconds=sum(r['total_seconds'] for r in completed),
                    output_tokens_per_second=len(cases)*cfg['output_tokens']/sum(r['total_seconds'] for r in completed))
        report['status']='completed'
    except Exception:
        report.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        for engine in (target,draft):
            if engine is not None:engine.exit()
        del target,draft
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    main()
