"""Generate 50 examples for each of the 13 upstream RULER tasks per length.

Uses unmodified upstream task generators, a Qwen3 non-thinking chat template,
and local tokenizer weights. Length labels are input ceilings: official RULER
generators use natural document boundaries and do not produce exact lengths.
Never truncate a generated question/answer-bearing context to fill a bucket.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

TASKS = ['niah_single_1','niah_single_2','niah_single_3','niah_multikey_1',
         'niah_multikey_2','niah_multikey_3','niah_multivalue','niah_multiquery',
         'vt','cwe','fwe','qa_1','qa_2']


def main():
    import yaml
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser()
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base = args.upstream / 'dataset/ruler/data'
    spec = importlib.util.spec_from_file_location('ruler_constants', base/'synthetic/constants.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    custom = yaml.safe_load((base.parent/'synthetic.yaml').read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    template = tokenizer.apply_chat_template([{'role':'user','content':'{task_template}'}],
                                             tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)

    def generate(item):
        length, task = item
        config = {**custom[task], **module.TASKS[custom[task]['task']]}
        # Upstream subtracts this task-specific output reservation internally.
        # Adding it here makes `length` the input ceiling, not total context.
        reserve = config['tokens_to_generate']
        target = args.output/str(length)/task/'validation.jsonl'
        if not target.exists():
            cmd = [sys.executable, str(base/'synthetic'/f"{config['task']}.py"),
                   '--save_dir', str(args.output/str(length)), '--save_name', task,
                   '--subset','validation','--tokenizer_path',args.model,'--tokenizer_type','hf',
                   '--max_seq_length',str(length+reserve),'--tokens_to_generate',str(reserve),
                   '--num_samples','50','--random_seed','42',
                   '--template',template.format(task_template=config['template'])+config.get('answer_prefix','')]
            for key, value in config.get('args',{}).items():
                # Pinned fork's YAML calls repeated boilerplate "repeat", but
                # its niah.py names that identical haystack implementation "noise".
                if key == 'type_haystack' and value == 'repeat':
                    value = 'noise'
                cmd += ['--'+key,str(value)]
            log = args.output/f'{length}-{task}.log'
            with log.open('w') as out:
                subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True)
        rows = [json.loads(line) for line in target.read_text().splitlines()]
        if len(rows) != 50:
            raise RuntimeError(f'{task}: expected 50, got {len(rows)}')
        for i, row in enumerate(rows):
            ids = tokenizer.encode(row['input'], add_special_tokens=False)
            if not ids or len(ids) > length:
                raise RuntimeError(f'{task}/{i}: input {len(ids)} exceeds bucket {length}')
            row.update(id=f'{length}/{task}/{i}',task=task,length_bucket=length,
                       prompt_token_ids=ids,prompt_tokens=len(ids))
        print(f'{length} {task}: 50 inputs, tokens {min(r["prompt_tokens"] for r in rows)}..{max(r["prompt_tokens"] for r in rows)}',flush=True)
        return length, task, rows

    jobs = [(length,task) for length in (4096,8192) for task in TASKS]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        generated = list(pool.map(generate,jobs))
    report = {'upstream_commit':'d70fabb6ea21acb5128998775cce4c7defb4b4dc',
              'seed':42,'samples_per_task':50,'tasks':TASKS,'model':args.model,
              'compatibility_adapter':'type_haystack repeat -> noise (repeated boilerplate in pinned niah.py)',
              'template':template,'input_ceiling_not_exact':True,'buckets':{}}
    for length in (4096,8192):
        by_task = {task:rows for n,task,rows in generated if n==length}
        # Round-robin tasks so every shard has a similar task mixture.
        rows = [by_task[t][i] for i in range(50) for t in TASKS]
        path = args.output/f'cases-{length}.jsonl'
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        lens = [r['prompt_tokens'] for r in rows]
        report['buckets'][length] = dict(count=len(rows),min=min(lens),max=max(lens),
            mean=statistics.mean(lens),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (args.output/'dataset_manifest.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
