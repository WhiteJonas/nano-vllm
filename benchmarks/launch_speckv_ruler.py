"""Launch TP=1 workers on the explicitly allocated eight-GPU benchmark host."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    args=p.parse_args()
    root=args.root
    src=Path(__file__).resolve().parents[1]
    smoke=json.loads((root/'smoke-v2/report.json').read_text())
    assert smoke['status']=='completed'
    dataset=json.loads((root/'data/dataset_manifest.json').read_text())
    assert all(b['count']==650 for b in dataset['buckets'].values())
    run=root/'run-final'
    run.mkdir(exist_ok=False)
    workers=[]
    for gpu in range(8):
        length=4096 if gpu<3 or gpu==6 else 8192
        phase='throughput' if gpu<6 else 'capacity'
        cmd=[sys.executable,str(src/'benchmarks/bench_speckv_ruler.py'),
             '--config',str(src/'configs/speckv_stage6.json'),
             '--output',str(run/f'gpu-{gpu}'),'--gpu',str(gpu),
             '--phase',phase,'--length',str(length),
             '--cases',str(root/f'data/cases-{length}.jsonl')]
        if phase=='throughput':
            cmd+=['--shard',str(gpu%3),'--shards','3']
        env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
                 PYTORCH_ALLOC_CONF='expandable_segments:True',
                 PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                 HF_HOME=str(root/'cache/hf'),TRITON_CACHE_DIR=str(root/f'cache/triton-{gpu}'))
        with (run/f'gpu-{gpu}.log').open('w') as log:
            process=subprocess.Popen(cmd,cwd=src,env=env,stdout=log,stderr=subprocess.STDOUT,
                                     start_new_session=True)
        workers.append(dict(gpu=gpu,length=length,phase=phase,pid=process.pid,command=cmd))
    (run/'workers.json').write_text(json.dumps(workers,indent=2)+'\n')
    print(json.dumps(workers,indent=2),flush=True)


if __name__=='__main__':
    main()
