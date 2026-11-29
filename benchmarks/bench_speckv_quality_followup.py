"""Repeat ALL quality cases with a larger output budget; preserve initial results.

The initial 32-token run truncated explanations on some cases, including the
full-KV baseline. This followup changes only target output budget to 256 and
omits the already-completed fixed-output performance sweep. No tuning of cases,
grading, seeds, lookahead, compression budget or model weights is performed.
"""

import argparse
import json
import os
from pathlib import Path
import traceback

from bench_speckv import ROOT,run,sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    if config['evaluation']['repeats']!=0 or config['evaluation']['quality_new_tokens']!=256:
        raise ValueError('Expected all-case quality followup, 256 output tokens, no performance sweep')
    os.environ['CUDA_VISIBLE_DEVICES']=config['runtime']['cuda_visible_devices']
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TOKENIZERS_PARALLELISM']='false'
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if (args.output_dir/'runs.jsonl').exists():raise ValueError('Use a fresh output directory')
    report={'status':'running','config':config,'purpose':__doc__,
            'source_sha256':{str(p.relative_to(ROOT)):sha(p) for folder in ('nanovllm','scripts','tests','benchmarks','configs')
                             for p in sorted((ROOT/folder).rglob('*')) if p.is_file() and p.suffix in ('.py','.json')}}
    try:
        run(config,report,args.output_dir)
        report['status']='completed'
    except Exception:
        report['status']='failed'
        report['error']=traceback.format_exc()
        raise
    finally:
        (args.output_dir/'stage5_quality256_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
