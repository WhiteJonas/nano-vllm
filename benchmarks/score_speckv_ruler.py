"""Score archived paired B=8 runs with NVIDIA RULER's unmodified metrics.

Dependencies: transformers, pyyaml. No GPU or model weights are needed.
Performance generation ignored EOS: only the prefix BEFORE the first EOS is
scored. The generation budget remains 256; prompts/drafts never enter pred.
"""
import argparse
import ast
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import runpy
import statistics

import yaml
from transformers import AutoTokenizer


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--tokenizer-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    official = args.output / 'official/scripts'
    metric_path = official / 'eval/synthetic/constants.py'
    eval_path = official / 'eval/evaluate.py'
    config_path = official / 'synthetic.yaml'
    metrics = runpy.run_path(str(metric_path))
    configs = yaml.safe_load(config_path.read_text())
    # Execute the upstream postprocessor unchanged, without importing its CLI,
    # unrelated ASR I/O dependencies, or triggering a NLTK network download.
    tree = ast.parse(eval_path.read_text())
    names = {'postprocess_pred', 'get_pred_and_ref', 'run_evaluation_per_task'}
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(functions) == len(names)
    # Only replace the JSONL reader and progress bar, not scoring or processing.
    namespace = {'re': re, 'read_manifest': lambda path: read_rows(Path(path)), 'tqdm': lambda xs: xs}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(eval_path), 'exec'), namespace)
    postprocess = namespace['postprocess_pred']
    assert metrics['string_match_all'](['A'], [['a', 'b']]) == 50.0
    assert metrics['string_match_part'](['A'], [['b', 'a']]) == 100.0
    assert postprocess(' \x00A\tB ', {}) == 'A\nB'

    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), local_files_only=True)
    base_report = json.loads((args.evidence / 'run-final/gpu-0/report.json').read_text())
    validation = base_report['tokenizers']
    assert digest(tokenizer.get_vocab()) == validation['target_vocab_sha256'], 'Tokenizer vocab differs from measured target'
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    backend.pop('padding', None)
    backend.pop('truncation', None)
    assert digest(backend) == validation['target_backend_sha256'], 'Tokenizer pipeline differs from measured target'
    generation = json.loads((args.tokenizer_dir / 'generation_config.json').read_text())
    eos_ids = generation['eos_token_id']
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    assert validation['eos_token_id'] in eos_ids
    manifest = json.loads((args.evidence / 'data/dataset_manifest.json').read_text())
    tasks = manifest['tasks']
    records = []
    buckets = {}
    input_hashes = {}
    for length, gpus in [(4096, range(3)), (8192, range(3, 6))]:
        dataset = args.evidence / f'data/cases-{length}.jsonl'
        assert sha(dataset) == manifest['buckets'][str(length)]['sha256']
        input_hashes[str(dataset)] = sha(dataset)
        cases = read_rows(dataset)
        assert Counter(c['task'] for c in cases) == Counter({t: 50 for t in tasks})
        by_id = {c['id']: c for c in cases}
        assert len(by_id) == 650
        outputs = {'full': {}, 'compressed': {}}
        for gpu in gpus:
            path = args.evidence / f'run-final/gpu-{gpu}/batches.jsonl'
            report = json.loads((path.parent / 'report.json').read_text())
            assert report['status'] == 'completed'
            assert report['config'] == base_report['config']
            assert report['cases_sha256'] == sha(dataset)
            input_hashes[str(path)] = sha(path)
            for batch in read_rows(path):
                assert batch['phase'] == 'throughput' and batch['bucket'] == length
                assert len(batch['case_ids']) == len(batch['requests']) == batch['batch_size']
                for cid, request in zip(batch['case_ids'], batch['requests']):
                    mode = batch['mode']
                    assert cid not in outputs[mode]
                    case = by_id[cid]
                    ids = request['token_ids']
                    assert len(ids) == 256 and request['input_tokens'] == case['prompt_tokens']
                    stop = next((i for i, token in enumerate(ids) if token in eos_ids), len(ids))
                    raw = tokenizer.decode(ids[:stop], skip_special_tokens=True)
                    task = case['task']
                    cfg = configs[task]
                    pred = postprocess(raw, cfg)
                    refs = case['outputs']
                    assert refs and all(isinstance(r, str) and r for r in refs)
                    metric = metrics['TASKS'][cfg['task']]['metric_fn']
                    record = dict(id=cid, task=task, length_bucket=length, mode=mode,
                                  references=refs, pred=pred, score=metric([pred], [refs]),
                                  scored_output_tokens=stop, eos_found=stop < len(ids),
                                  eos_token_id=ids[stop] if stop < len(ids) else None,
                                  reached_256_limit=stop == len(ids), source=str(path))
                    outputs[mode][cid] = record
                    records.append(record)
        assert all(set(output) == set(by_id) for output in outputs.values())
        results = []
        for task in tasks:
            row = dict(task=task, samples=50, metric=metrics['TASKS'][configs[task]['task']]['metric_fn'].__name__)
            for mode in outputs:
                rr = [outputs[mode][c['id']] for c in cases if c['task'] == task]
                fn = metrics['TASKS'][configs[task]['task']]['metric_fn']
                row[mode] = fn([r['pred'] for r in rr], [r['references'] for r in rr])
                row[mode + '_nulls'] = sum(not r['pred'] for r in rr)
                row[mode + '_hit_output_limit'] = sum(r['reached_256_limit'] for r in rr)
                # Export the schema accepted by upstream evaluate.py, one task/file.
                dest = args.output / 'predictions' / str(length) / mode
                dest.mkdir(parents=True, exist_ok=True)
                with (dest / f'{task}.jsonl').open('w') as f:
                    for r in rr:
                        case = by_id[r['id']]
                        f.write(json.dumps(dict(index=case['index'], input=case['input'], outputs=r['references'], pred=r['pred'], others={'id': r['id']}), ensure_ascii=False) + '\n')
                official_config = dict(configs[task], **metrics['TASKS'][configs[task]['task']])
                score, nulls, preds, indices = namespace['run_evaluation_per_task'](
                    official_config, str(dest / f'{task}.jsonl'))
                assert score == row[mode] and nulls == f"{row[mode + '_nulls']}/50"
                assert preds == [r['pred'] for r in rr] and indices == [r['id'] for r in rr]
            row['drop_points'] = round(row['full'] - row['compressed'], 4)
            row['relative_drop_pct'] = round(100 * row['drop_points'] / row['full'], 4) if row['full'] else None
            results.append(row)
        averages = {mode: statistics.mean(r[mode] for r in results) for mode in outputs}
        averages['drop_points'] = averages['full'] - averages['compressed']
        averages['relative_drop_pct'] = 100 * averages['drop_points'] / averages['full'] if averages['full'] else None
        buckets[str(length)] = dict(tasks=results, macro_average=averages,
                                   diagnostics={mode: dict(samples=650,
                                       mean_scored_output_tokens=statistics.mean(r['scored_output_tokens'] for r in rr.values()),
                                       stopped_at_eos=sum(r['eos_found'] for r in rr.values()),
                                       reached_256_limit=sum(r['reached_256_limit'] for r in rr.values()),
                                       secondary_eos_count=sum(r['eos_token_id'] not in [None, validation['eos_token_id']] for r in rr.values()))
                                       for mode, rr in outputs.items()})
    summary = dict(status='completed', buckets=buckets, source_phase='paired static-batch throughput, B=8 with tail batches',
                   measured_config=base_report['config'], scorer_sha256=sha(Path(__file__)),
                   official_evaluation_entry_verified_task_files=52,
                   methodology='Official NVIDIA RULER task metrics and prediction postprocessing, unchanged; macro mean over 13 task scores. Positive drop = full minus compressed. Fixed 256 output cap; truncate at first EOS, exclude EOS/post-EOS tokens, never prepend prompt/draft/answer prefix.',
                   eos_token_ids=eos_ids, generation_config_source=str(args.tokenizer_dir / 'generation_config.json'),
                   tokenizer_vocab_and_pipeline_match_measured_target=True,
                   tokenizer_file_sha256=sha(args.tokenizer_dir / 'tokenizer.json'),
                   official_sources={str(path.relative_to(args.output)): dict(sha256=sha(path), url='https://github.com/NVIDIA/RULER/blob/main/' + str(path.relative_to(args.output / 'official')))
                                     for path in [metric_path, eval_path, config_path]},
                   input_sha256=input_hashes, packages={p: importlib.metadata.version(p) for p in ['transformers', 'tokenizers', 'pyyaml']},
                   limitations=['Reuses prior non-thinking prompts and 256-token generation cap; official scoring does not imply identical paper generation settings.',
                                'EOS prefix of deterministic causal generation is reused; tokens generated after EOS for timing are excluded.',
                                'Results describe this Qwen3-8B, C=1024, lookahead<=64 implementation and dataset, not all models/settings.'])
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    (args.output / 'per_sample.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
    for length, bucket in buckets.items():
        print(length)
        for r in bucket['tasks']:
            print(f"{r['task']:20} {r['full']:7.2f} {r['compressed']:7.2f} drop={r['drop_points']:+7.2f}")
        print('AVERAGE', json.dumps(bucket['macro_average']))
        print('DIAGNOSTICS', json.dumps(bucket['diagnostics']))


if __name__ == '__main__':
    main()
