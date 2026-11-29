"""Stage 5: synthetic retrieval quality and current-implementation latency.

Three modes: full KV, compressed L=0, compressed with fresh draft lookahead.
Both models remain resident for every mode. Timings exclude weight loading,
prompt preparation and final text decoding; include the actual draft generator,
target scoring, page compaction, last-token replay and target generation.
Fixed-length speed runs ignore EOS in ALL target modes, only for comparability.
Quality runs honor EOS. No production optimization/check is silently disabled.
"""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))
from speckv_preflight import validate_tokenizers
from speckv_lookahead import synthetic_long_prompt
from speckv_cases import retrieval_case,grade_codes

MODES=('full','compressed_l0','compressed_l64')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def check_idle(engine):
    if (not engine.scheduler.is_finished() or engine.block_manager.used_block_ids
            or len(engine.block_manager.free_block_ids)!=engine.config.num_kvcache_blocks):
        raise RuntimeError('Engine request/page leak')


def tick():
    import torch
    torch.cuda.synchronize()
    return time.perf_counter()


def full_run(engine,ids,budget,fixed):
    from nanovllm import SamplingParams
    from nanovllm.utils.context import reset_context
    check_idle(engine)
    start=tick()
    engine.add_request(list(ids),SamplingParams(temperature=0,max_tokens=len(ids)+budget,ignore_eos=fixed))
    seq=engine.scheduler.waiting[-1]
    first=None
    peak_pages=0
    try:
        while not engine.scheduler.is_finished():
            engine.step()
            peak_pages=max(peak_pages,len(engine.block_manager.used_block_ids))
            if first is None:first=tick()
        end=tick()
        output=list(seq.token_ids[len(ids):])
    finally:
        reset_context()
    return {'token_ids':output,'ttft_seconds':first-start,'decode_seconds':end-first,
            'total_seconds':end-start,'draft_seconds':0.,'prepare_seconds':first-start,
            'replay_seconds':0.,'peak_target_live_pages':peak_pages,'draft_ids':[],
            'retained_history_tokens':len(ids)-1},None


def compressed_run(generator,draft_generator,ids,budget,fixed,lookahead):
    start=tick()
    draft=draft_generator.generate(ids,lookahead) if lookahead else None
    draft_ids=list(draft.draft_token_ids) if draft else []
    after_draft=tick()
    with generator.prepare(ids,draft_ids) as session:
        prepared=tick()
        keep=session.keep_indices
        token=ids[-1]
        output=[]
        first=None
        peak_pages=session.stats['prefill_pages']
        for _ in range(budget):
            logits=session.advance(token)
            token=logits[0].argmax().item()
            output.append(token)
            peak_pages=max(peak_pages,len(session.seq.block_table))
            if first is None:first=tick()
            if not fixed and token==generator.engine.config.eos:break
        decoded=tick()
        stats=dict(session.stats)
        final_pages=len(session.seq.block_table)
    end=tick()
    return {'token_ids':output,'ttft_seconds':first-start,'decode_seconds':decoded-first,
            'total_seconds':end-start,'draft_seconds':after_draft-start,'prepare_seconds':prepared-after_draft,
            'replay_seconds':first-prepared,'peak_target_live_pages':peak_pages,'draft_ids':draft_ids,
            'draft_stop_reason':draft.stop_reason if draft else 'disabled',
            'retained_history_tokens':stats['retained_tokens'],'cache_stats':stats,
            'final_target_live_pages':final_pages},keep


def summarize(records):
    result={'quality':{},'performance':[]}
    for mode in MODES:
        rows=[r for r in records if r['phase']=='quality' and r['mode']==mode]
        result['quality'][mode]={'correct':sum(r['grade']['exact_codes'] for r in rows),
                                 'total':len(rows),
                                 'mean_answer_coverage':statistics.mean(r['grade']['answer_coverage'] for r in rows) if rows else None}
    full_by_id={r['case_id']:r for r in records if r['phase']=='quality' and r['mode']=='full'}
    for mode in MODES[1:]:
        rows=[r for r in records if r['phase']=='quality' and r['mode']==mode]
        result['quality'][mode]['regressions_vs_full']=[r['case_id'] for r in rows
            if full_by_id[r['case_id']]['grade']['exact_codes'] and not r['grade']['exact_codes']]
        result['quality'][mode]['recoveries_vs_full']=[r['case_id'] for r in rows
            if not full_by_id[r['case_id']]['grade']['exact_codes'] and r['grade']['exact_codes']]
    lengths=sorted(set(r['prompt_tokens'] for r in records if r['phase']=='performance'))
    for length in lengths:
        by_mode={}
        for mode in MODES:
            rows=[r for r in records if r['phase']=='performance' and r['prompt_tokens']==length and r['mode']==mode]
            by_mode[mode]={'runs':len(rows),'all_output_counts':list({len(r['token_ids']) for r in rows})}
            for field in ('total_seconds','ttft_seconds','decode_tokens_per_second','draft_seconds','prepare_seconds','replay_seconds'):
                values=[r[field] for r in rows]
                by_mode[mode][field]={'median':statistics.median(values),'min':min(values),'max':max(values)}
            by_mode[mode]['end_to_end_speedup_vs_full']=None
        for mode in MODES:
            by_mode[mode]['end_to_end_speedup_vs_full']=by_mode['full']['total_seconds']['median']/by_mode[mode]['total_seconds']['median']
            by_mode[mode]['decode_speedup_vs_full']=by_mode[mode]['decode_tokens_per_second']['median']/by_mode['full']['decode_tokens_per_second']['median']
        result['performance'].append({'prompt_tokens':length,'modes':by_mode})
    return result


def run(config,report,directory):
    import torch
    from nanovllm import LLM
    from nanovllm.compression.lookahead import DraftLookaheadGenerator
    from nanovllm.compression.importance import ImportanceConfig
    from nanovllm.compression.paged_cache import StandaloneKVGenerator
    report['tokenizers'],tokenizer=validate_tokenizers(config['target_model'],config['draft_model'],['Record ABCDEF: access code 12345678.'])
    quality=[]
    for length in config['evaluation']['prompt_lengths']:
        for depth in config['evaluation']['depths']:
            for count in (1,2):
                quality.append(retrieval_case(tokenizer,length=length,depth=depth,count=count,seed=config['evaluation']['seed']+len(quality)))
    speed=[{'id':f'count_{length}','prompt_tokens':length,'prompt_token_ids':synthetic_long_prompt(tokenizer,length)}
           for length in config['evaluation']['prompt_lengths']]
    (directory/'cases.json').write_text(json.dumps({'quality':quality,'performance':speed},ensure_ascii=False,indent=2)+'\n')
    report['cases_sha256']=sha(directory/'cases.json')
    runtime=dict(config['runtime'])
    runtime.pop('cuda_visible_devices')
    runtime['dtype']=getattr(torch,runtime['dtype'])
    report['environment']={'hostname':platform.node(),'python':sys.version,'gpu':torch.cuda.get_device_name(0),
                           'packages':{p:importlib.metadata.version(p) for p in ('torch','transformers','safetensors')},
                           'torch_threads':torch.get_num_threads()}
    engines=[]
    records=[]
    try:
        for role in ('target','draft'):
            start=time.perf_counter()
            print(f'Loading {role}: {config[role+"_model"]}',flush=True)
            engines.append(LLM(config[role+'_model'],**runtime))
            tick()
            report[role+'_load_seconds']=time.perf_counter()-start
        target,draft=engines
        generator=StandaloneKVGenerator(target,ImportanceConfig(**config['importance']))
        lookahead=DraftLookaheadGenerator(draft,target_max_model_len=target.config.max_model_len)
        report['resident_bytes_both_models']=torch.cuda.memory_allocated()
        report['fixed_target_pool_bytes']=target.model_runner.kv_cache.numel()*target.model_runner.kv_cache.element_size()
        report['fixed_draft_pool_bytes']=draft.model_runner.kv_cache.numel()*draft.model_runner.kv_cache.element_size()
        longest=max(c['prompt_tokens'] for c in speed)
        if longest+max(config['evaluation']['performance_new_tokens'],config['evaluation']['lookahead_tokens'])>runtime['max_model_len']:
            raise ValueError('Evaluation exceeds model context')

        def execute(case,mode,phase,budget,fixed,repeat=0):
            for engine in engines:check_idle(engine)
            torch.cuda.reset_peak_memory_stats()
            if mode=='full':row,keep=full_run(target,case['prompt_token_ids'],budget,fixed)
            else:row,keep=compressed_run(generator,lookahead,case['prompt_token_ids'],budget,fixed,
                                         config['evaluation']['lookahead_tokens'] if mode=='compressed_l64' else 0)
            for engine in engines:check_idle(engine)
            count=len(row['token_ids'])
            if not 0<count<=budget or (fixed and count!=budget):raise RuntimeError('Incorrect output length')
            row.update(case_id=case['id'],mode=mode,phase=phase,repeat=repeat,prompt_tokens=case['prompt_tokens'],
                       fixed_length=fixed,actual_tokens=count,
                       stop_reason='fixed_budget' if fixed else ('eos' if row['token_ids'][-1]==target.config.eos else 'length'),
                       decode_tokens_per_second=(count-1)/row['decode_seconds'] if count>1 else None,
                       text=tokenizer.decode(row['token_ids'],skip_special_tokens=True),
                       draft_text=tokenizer.decode(row['draft_ids'],skip_special_tokens=True),
                       peak_allocated_bytes_both_models=torch.cuda.max_memory_allocated(),
                       eos_token_count=row['token_ids'].count(target.config.eos))
            if phase=='quality':
                row['grade']=grade_codes(row['text'],case['expected_codes'])
                row['draft_grade']=grade_codes(row['draft_text'],case['expected_codes']) if row['draft_ids'] else None
                row['needle_retention_mean']=[]
                if keep is not None:
                    for span in case['needle_spans']:
                        value=((keep>=span['start']) & (keep<span['end'])).sum(-1).float().mean().item()/(span['end']-span['start'])
                        row['needle_retention_mean'].append(value)
            if phase!='warmup':
                records.append(row)
                with (directory/'runs.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
            grade=f" correct={row['grade']['exact_codes']}" if phase=='quality' else ''
            print(f"{phase} {case['id']} {mode} rep={repeat}: out={count} draft={len(row['draft_ids'])} "
                  f"total={row['total_seconds']:.3f}s ttft={row['ttft_seconds']:.3f}s{grade}",flush=True)

        for case in speed:
            for mode in MODES:execute(case,mode,'warmup',16,True)
        for i,case in enumerate(quality):
            order=MODES[i%3:]+MODES[:i%3]
            for mode in order:execute(case,mode,'quality',config['evaluation']['quality_new_tokens'],False)
        for i,case in enumerate(speed):
            for rep in range(config['evaluation']['repeats']):
                shift=(i+rep)%3
                for mode in MODES[shift:]+MODES[:shift]:
                    execute(case,mode,'performance',config['evaluation']['performance_new_tokens'],True,rep)
        report['summary']=summarize(records)
        report['record_count']=len(records)
        report['runs_sha256']=sha(directory/'runs.jsonl')
        report['all_requests_pages_released']=True
        print(json.dumps(report['summary'],ensure_ascii=False),flush=True)
    finally:
        for engine in engines:engine.exit()
        engines.clear()
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())
    os.environ['CUDA_VISIBLE_DEVICES']=cfg['runtime']['cuda_visible_devices']
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TOKENIZERS_PARALLELISM']='false'
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if (args.output_dir/'runs.jsonl').exists():raise ValueError('Use a fresh output directory; do not mix benchmark runs')
    report={'status':'running','config':cfg,'methodology':{
        'quality':'12 synthetic code retrieval cases; extracted code list exact match, not LongBench/general quality',
        'timing':'synchronized wall time; live draft included; load/tokenization/final text decode excluded',
        'fixed_work':'target EOS ignored only in fixed-256-token performance and warmup runs; draft honors EOS',
        'decode_rate':'(generated_tokens - 1) / time_after_first_token',
        'memory':'both models and fixed pools resident for all modes; active pages are distinct from CUDA allocations',
        'implementation':'existing full-KV scheduler vs standalone compression; includes validation/copy overhead',
        'ordering':'rotated modes; warmup for every mode and input length; three performance repetitions'},
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for folder in ('nanovllm','scripts','tests','benchmarks','configs')
                         for p in sorted((ROOT/folder).rglob('*')) if p.is_file() and p.suffix in ('.py','.json')}}
    try:
        run(cfg,report,args.output_dir)
        report['status']='completed'  # Quality regressions remain results, not harness errors.
    except Exception:
        report['status']='failed'
        report['error']=traceback.format_exc()
        raise
    finally:
        (args.output_dir/'stage5_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
