"""Resume unfinished capacity batches on GPUs released by throughput workers.

The controller interrupts ONLY its own original capacity processes, preserves
completed rows, then schedules every missing batch exactly once. Workers retain
the same model code, allocator, KV budget and batch boundaries as the original
capacity experiment. This changes orchestration, not the model computation.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'benchmarks'),str(ROOT/'scripts')]


def read_rows(path):
    if not path.exists():return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def claim(folder):
    with (folder/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=folder/'queue.json'
        jobs=json.loads(path.read_text())
        if not jobs:return None
        job=jobs.pop(0)
        temp=folder/'queue.next.json'
        temp.write_text(json.dumps(jobs))
        temp.replace(path)
        return job


def worker(args):
    os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu)
    os.environ['PYTORCH_ALLOC_CONF']='expandable_segments:True'
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TOKENIZERS_PARALLELISM']='false'
    import torch
    from bench_speckv_ruler import load_engines,append
    from nanovllm.compression.importance import ImportanceConfig
    from nanovllm.compression.lookahead import DraftLookaheadGenerator
    from nanovllm.compression.static_batch import StaticBatchKVGenerator,PageAdmissionError
    folder=args.root/'capacity-parallel'
    output=folder/f'gpu-{args.gpu}'
    output.mkdir(exist_ok=False)
    cfg=json.loads((ROOT/'configs/speckv_stage6.json').read_text())
    report=dict(status='running',gpu=args.gpu,config=cfg,pytorch_alloc_conf=os.environ['PYTORCH_ALLOC_CONF'],
                core_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted((ROOT/'nanovllm').rglob('*.py'))},jobs=[])
    target=draft=None
    try:
        print('Loading capacity continuation engines',flush=True)
        target,draft,page_bytes=load_engines(cfg)
        report.update(page_bytes=page_bytes,target_pool_pages=target.config.num_kvcache_blocks,
                      gpu_name=torch.cuda.get_device_name(0),gpu_uuid=str(torch.cuda.get_device_properties(0).uuid))
        batcher=StaticBatchKVGenerator(target,ImportanceConfig(**cfg['importance']))
        lookahead=DraftLookaheadGenerator(draft,target_max_model_len=target.config.max_model_len)
        datasets={n:read_rows(args.root/f'data/cases-{n}.jsonl') for n in [4096,8192]}
        for n,cases in datasets.items():
            digest=hashlib.sha256((args.root/f'data/cases-{n}.jsonl').read_bytes()).hexdigest()
            assert digest==json.loads((args.root/'data/dataset_manifest.json').read_text())['buckets'][str(n)]['sha256']
        warmed=set()
        while (job:=claim(folder)) is not None:
            key=(job['length'],job['mode'])
            cases=datasets[job['length']]
            n=job['concurrency']
            block=cases[job['start']:job['stop']]
            compressed=job['mode']=='compressed'
            def execute(rows,budget):
                torch.cuda.reset_peak_memory_stats()
                return batcher.run([r['prompt_token_ids'] for r in rows],output_tokens=budget,
                    compressed=compressed,draft_generator=lookahead,lookahead_tokens=cfg['lookahead_tokens'])
            if key not in warmed:
                bad=cases[job['reject_start']:job['reject_stop']]
                try:execute(bad,cfg['output_tokens'])
                except PageAdmissionError as error:
                    report.setdefault('boundary_rejections',{})[str(key)]=str(error)
                else:raise RuntimeError('N+1 unexpectedly admitted')
                execute(cases[:2],8)
                warmed.add(key)
            print(f"START {job['length']} {job['mode']} chunk={job['index']} B={len(block)}",flush=True)
            result=execute(block,cfg['output_tokens'])
            result.update(mode=job['mode'],phase='capacity',bucket=job['length'],gpu=str(args.gpu),
                          case_ids=[c['id'] for c in block],job=job,
                          output_tokens_per_second=len(block)*cfg['output_tokens']/result['total_seconds'])
            append(output/'batches.jsonl',result)
            report['jobs'].append(job)
            print(f"DONE {job['length']} {job['mode']} chunk={job['index']} time={result['total_seconds']:.2f}s",flush=True)
        report['status']='completed'
    except BaseException:
        report.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        for engine in [target,draft]:
            if engine is not None:engine.exit()


def controller(args):
    from nanovllm.compression.static_batch import required_pages
    cfg=json.loads((ROOT/'configs/speckv_stage6.json').read_text())
    root=args.root
    run=root/'run-final'
    original=json.loads((run/'workers.json').read_text())
    folder=root/'capacity-parallel'
    folder.mkdir(exist_ok=False)
    def alive(w):
        path=Path(f'/proc/{w["pid"]}/cmdline')
        return path.exists() and b'bench_speckv_ruler.py' in path.read_bytes()
    def released_throughput():
        done=[]
        for w in original[:6]:
            report=run/f'gpu-{w["gpu"]}/report.json'
            if report.exists() and json.loads(report.read_text())['status']=='completed' and not alive(w):
                done.append(w['gpu'])
        return done
    print('Waiting for completed throughput GPU',flush=True)
    while not released_throughput():time.sleep(10)
    # Re-read finished rows only AFTER all original capacity processes have exited.
    for w in original[6:]:
        if alive(w):
            assert str(root).encode() in Path(f'/proc/{w["pid"]}/cmdline').read_bytes()
            os.kill(w['pid'],signal.SIGINT)
    while any(alive(w) for w in original[6:]):time.sleep(2)
    (folder/'interrupted_originals.json').write_text(json.dumps(dict(
        reason='Redistribute remaining capacity batches onto released GPUs; completed rows preserved.',workers=original[6:]),indent=2))
    jobs=[]
    boundaries={}
    pool_pages=5461  # Assert against original reports below; Qwen3-8B BF16, 48 GiB pool.
    for length,gpu in [(4096,6),(8192,7)]:
        prior_report=json.loads((run/f'gpu-{gpu}/report.json').read_text())
        assert prior_report['target_pool_pages']==pool_pages
        cases=read_rows(root/f'data/cases-{length}.jsonl')
        previous=read_rows(run/f'gpu-{gpu}/batches.jsonl')
        for mode in ['full','compressed']:
            cap=cfg['importance']['max_capacity_prompt'] if mode=='compressed' else None
            def need(block):return required_pages([c['prompt_tokens'] for c in block],cfg['output_tokens'],cfg['block_size'],cap,cfg['lookahead_tokens'])
            def chunks(n):return [(i,cases[i:i+n]) for i in range(0,len(cases),n)]
            n=max(n for n in range(1,651) if all(need(block)<=pool_pages for _,block in chunks(n)))
            bad_start,bad=next((i,b) for i,b in chunks(n+1) if need(b)>pool_pages)
            boundaries[f'{length}/{mode}']=dict(concurrency=n,next_concurrency=n+1,
                rejected_pages=need(bad),reject_start=bad_start,reject_stop=bad_start+len(bad))
            completed={tuple(r['case_ids']) for r in previous if r['mode']==mode}
            for index,(start,block) in enumerate(chunks(n)):
                ids=tuple(c['id'] for c in block)
                if ids in completed:continue
                jobs.append(dict(length=length,mode=mode,index=index,start=start,stop=start+len(block),
                    concurrency=n,reject_start=bad_start,reject_stop=bad_start+len(bad)))
    # Long jobs first; smaller remaining full-KV batches fill subsequent vacancies.
    jobs.sort(key=lambda j:(j['mode']=='compressed',j['length'],j['stop']-j['start']),reverse=True)
    (folder/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n')
    (folder/'queue.json').write_text(json.dumps(jobs))
    (folder/'boundaries.json').write_text(json.dumps(boundaries,indent=2)+'\n')
    print('Queued missing batches:',len(jobs),json.dumps(boundaries),flush=True)
    workers={}
    while True:
        for gpu in sorted(set(released_throughput()+[6,7])):
            if gpu in workers:continue
            if not json.loads((folder/'queue.json').read_text()):break
            env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1',
                PYTORCH_ALLOC_CONF='expandable_segments:True',HF_HOME=str(root/'cache/hf'),
                TRITON_CACHE_DIR=str(root/f'cache/triton-{gpu}'))
            cmd=[sys.executable,str(Path(__file__).resolve()),'--root',str(root),'--gpu',str(gpu),'--worker']
            with (folder/f'gpu-{gpu}.log').open('w') as log:
                process=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            workers[gpu]=dict(pid=process.pid,command=cmd)
            (folder/'workers.json').write_text(json.dumps(workers,indent=2)+'\n')
            print('Started capacity continuation on GPU',gpu,flush=True)
        reports=[folder/f'gpu-{g}/report.json' for g in workers]
        failed=[p for p in reports if p.exists() and json.loads(p.read_text())['status']=='failed']
        if failed:raise RuntimeError(f'Continuation worker failed: {failed}')
        if workers and not json.loads((folder/'queue.json').read_text()) and all(p.exists() for p in reports):
            break
        time.sleep(10)
    print('All capacity continuation workers completed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--gpu',type=int)
    p.add_argument('--worker',action='store_true')
    args=p.parse_args()
    worker(args) if args.worker else controller(args)
