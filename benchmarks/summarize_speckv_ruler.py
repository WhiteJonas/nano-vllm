"""Validate all 5200 measured generations and aggregate by single-GPU seconds."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    args=p.parse_args()
    root=args.root
    run=root/'run-final'
    reports=[json.loads((run/f'gpu-{g}/report.json').read_text()) for g in range(8)]
    parallel=root/'capacity-parallel'
    assert all(r['status']=='completed' for r in reports[:6]), 'Throughput incomplete/failed'
    if parallel.exists():
        assert (parallel/'interrupted_originals.json').exists()
        continued=[json.loads(p.read_text()) for p in sorted(parallel.glob('gpu-*/report.json'))]
        worker_count=len(json.loads((parallel/'workers.json').read_text()))
        assert len(continued)==worker_count and all(r['status']=='completed' for r in continued)
        core={k:v for k,v in reports[0]['source_sha256'].items() if k.startswith('nanovllm/')}
        assert all(r['core_sha256']==core for r in continued)
        assert all(r['config']==reports[0]['config'] for r in continued)
        assert all(r['pytorch_alloc_conf']==reports[0]['pytorch_alloc_conf'] for r in continued)
        bounds=json.loads((parallel/'boundaries.json').read_text())
        for length in [4096,8192]:
            for mode in ['full','compressed']:
                key=str((length,mode))
                original=reports[6 if length==4096 else 7].get('capacity_results',{}).get(mode,{})
                assert (any(key in r.get('boundary_rejections',{}) for r in continued)
                        or original.get('next_batch_rejected_reason')), f'Missing actual N+1 rejection: {key}'
                boundary=bounds[f'{length}/{mode}']
                assert boundary['next_concurrency']==boundary['concurrency']+1
                assert boundary['rejected_pages']>reports[0]['target_pool_pages']
        cap_rows=[]
        for gpu in [6,7]:
            p=run/f'gpu-{gpu}/batches.jsonl'
            if p.exists():cap_rows.extend(json.loads(s) for s in p.read_text().splitlines())
        for p in sorted(parallel.glob('gpu-*/batches.jsonl')):
            cap_rows.extend(json.loads(s) for s in p.read_text().splitlines())
    else:
        assert all(r['status']=='completed' for r in reports[6:]), 'Capacity incomplete/failed'
    assert len({json.dumps(r['config'],sort_keys=True) for r in reports})==1
    assert len({r['source_sha256']['nanovllm/compression/static_batch.py'] for r in reports})==1
    cfg=reports[0]['config']
    datasets={n:[json.loads(s) for s in (root/f'data/cases-{n}.jsonl').read_text().splitlines()] for n in [4096,8192]}
    buckets={}
    for length in [4096,8192]:
        cases=datasets[length]
        assert len(cases)==650 and len({c['id'] for c in cases})==650
        assert set(Counter(c['task'] for c in cases).values())=={50}
        by_id={c['id']:c for c in cases}
        batches=[]
        for gpu in range(6):
            if reports[gpu]['args']['length']!=length:continue
            assert reports[gpu]['cases_sha256']==hashlib.sha256((root/f'data/cases-{length}.jsonl').read_bytes()).hexdigest()
            batches.extend(json.loads(s) for s in (run/f'gpu-{gpu}/batches.jsonl').read_text().splitlines())
        modes={}
        for mode in ['full','compressed']:
            rows=[r for r in batches if r['mode']==mode]
            ids=[i for r in rows for i in r['case_ids']]
            assert len(ids)==650 and set(ids)==set(by_id) and len(set(ids))==650
            requests=[req for r in rows for req in r['requests']]
            for r in rows:
                assert len(r['requests'])==len(r['case_ids'])==r['batch_size']
                assert r['preemptions']==0 and r['recomputations']==0 and r['all_pages_released']
                assert r['peak_target_live_pages']<=reports[0]['target_pool_pages']
                for cid,req in zip(r['case_ids'],r['requests']):
                    assert req['input_tokens']==by_id[cid]['prompt_tokens']
                    assert len(req['token_ids'])==cfg['output_tokens']
                    assert req['next_position']==req['input_tokens']+cfg['output_tokens']-1
                    expected=req['input_tokens']+cfg['output_tokens']-1 if mode=='full' else cfg['importance']['max_capacity_prompt']+cfg['output_tokens']
                    assert req['final_cache_tokens']==expected
            seconds=sum(r['total_seconds'] for r in rows)
            modes[mode]=dict(samples=650,batches=len(rows),generated_tokens=650*cfg['output_tokens'],
                sum_single_gpu_seconds=seconds,output_tokens_per_second=650*cfg['output_tokens']/seconds,
                requests_per_second=650/seconds,
                draft_seconds=sum(r['draft_seconds'] for r in rows),
                target_prepare_seconds=sum(r['target_prepare_seconds'] for r in rows),
                decode_seconds=sum(r['decode_seconds'] for r in rows),
                peak_allocated_gib=max(r['peak_allocated_bytes'] for r in rows)/2**30,
                mean_history_pages=statistics.mean(r['cache_stats']['compacted_pages'] for r in requests),
                mean_history_tokens=statistics.mean(r['cache_stats']['retained_tokens'] for r in requests),
                mean_final_pages=statistics.mean(r['final_pages'] for r in requests),
                mean_actual_draft_tokens=statistics.mean(len(r['draft_ids']) for r in requests),
                per_gpu={gpu:dict(tokens_per_second=sum(len(r['requests'])*cfg['output_tokens'] for r in rows if r['gpu']==gpu)/sum(r['total_seconds'] for r in rows if r['gpu']==gpu)) for gpu in sorted({r['gpu'] for r in rows})})
            modes[mode]['mean_history_kv_mib']=modes[mode]['mean_history_pages']*reports[0]['page_bytes']/2**20
            modes[mode]['mean_final_kv_mib']=modes[mode]['mean_final_pages']*reports[0]['page_bytes']/2**20
        speedup=modes['compressed']['output_tokens_per_second']/modes['full']['output_tokens_per_second']
        if parallel.exists():
            capacity_batches=[r for r in cap_rows if r['bucket']==length]
            capacities={}
            for mode in ['full','compressed']:
                rows=[r for r in capacity_batches if r['mode']==mode]
                boundary=bounds[f'{length}/{mode}']
                assert max(r['batch_size'] for r in rows)==boundary['concurrency']
                capacities[mode]=dict(max_completed_static_batch=boundary['concurrency'],
                    next_batch=boundary['next_concurrency'],next_batch_required_pages=boundary['rejected_pages'],
                    samples=sum(r['batch_size'] for r in rows),preemptions=sum(r['preemptions'] for r in rows),
                    recomputations=sum(r['recomputations'] for r in rows),
                    peak_target_live_pages=max(r['peak_target_live_pages'] for r in rows),
                    peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in rows),
                    total_seconds=sum(r['total_seconds'] for r in rows),
                    output_tokens_per_second=sum(r['batch_size']*cfg['output_tokens'] for r in rows)/sum(r['total_seconds'] for r in rows))
        else:
            capacity_report=reports[6 if length==4096 else 7]
            capacities=capacity_report['capacity_results']
            capacity_gpu=6 if length==4096 else 7
            capacity_batches=[json.loads(s) for s in (run/f'gpu-{capacity_gpu}/batches.jsonl').read_text().splitlines()]
        for mode in ['full','compressed']:
            rr=[r for r in capacity_batches if r['mode']==mode]
            ids=[cid for r in rr for cid in r['case_ids']]
            assert len(ids)==650 and len(set(ids))==650 and set(ids)==set(by_id)
            assert capacities[mode]['samples']==650
            for r in rr:
                assert len(r['requests'])==len(r['case_ids'])==r['batch_size']
                assert r['preemptions']==0 and r['recomputations']==0 and r['all_pages_released']
                assert r['peak_target_live_pages']<=reports[0]['target_pool_pages']
                assert all(len(req['token_ids'])==cfg['output_tokens'] for req in r['requests'])
                for cid,req in zip(r['case_ids'],r['requests']):
                    assert req['input_tokens']==by_id[cid]['prompt_tokens']
                    assert req['next_position']==req['input_tokens']+cfg['output_tokens']-1
                    expected=req['input_tokens']+cfg['output_tokens']-1 if mode=='full' else cfg['importance']['max_capacity_prompt']+cfg['output_tokens']
                    assert req['final_cache_tokens']==expected
        ratio=capacities['compressed']['max_completed_static_batch']/capacities['full']['max_completed_static_batch']
        buckets[length]=dict(actual_input_tokens=dict(min=min(c['prompt_tokens'] for c in cases),max=max(c['prompt_tokens'] for c in cases),mean=statistics.mean(c['prompt_tokens'] for c in cases)),
            throughput=modes,throughput_speedup=speedup,throughput_improvement_pct=(speedup-1)*100,
            capacity=capacities,concurrency_ratio=ratio,concurrency_improvement_pct=(ratio-1)*100,
            capacity_run_throughput_speedup=capacities['compressed']['output_tokens_per_second']/capacities['full']['output_tokens_per_second'],
            mean_history_kv_saving_pct=(1-modes['compressed']['mean_history_pages']/modes['full']['mean_history_pages'])*100,
            mean_final_page_compression_ratio=modes['full']['mean_final_pages']/modes['compressed']['mean_final_pages'],
            mean_history_page_compression_ratio=modes['full']['mean_history_pages']/modes['compressed']['mean_history_pages'])
    summary=dict(status='completed',config=cfg,buckets=buckets,target_pool_pages=reports[0]['target_pool_pages'],
        target_pool_gib=reports[0]['target_pool_bytes']/2**30,page_bytes=reports[0]['page_bytes'],
        dataset_manifest=json.loads((root/'data/dataset_manifest.json').read_text()),
        limitations=['Independent static batches, not continuous batching or prefix cache integration.',
            'Both controls use the new vectorized KV gather; results not directly comparable to stage 5.',
            'Throughput: B=8, 650 naturally sized RULER cases per bucket; sum tokens/sum GPU-seconds across three paired shards.',
            'Capacity: all 650 RULER samples in fixed input order; largest static batch size whose every batch completes 256 tokens under this KV budget; at N+1 one batch rejected by page admission. Depends on dataset lengths/order.',
            'Both target/draft models remain resident in baseline; no isolated baseline memory-budget advantage.',
            'Target EOS ignored for fixed-work performance; these outputs are not a standard RULER quality evaluation.'])
    (run/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({n:{k:v for k,v in r.items() if k not in ['throughput','capacity']} for n,r in buckets.items()},indent=2))


if __name__=='__main__':
    main()
