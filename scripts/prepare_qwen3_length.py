"""Convert the pinned Qwen3-8B speculator corpus into leakage-free length data."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

REVISION = 'a8727632bf9a999ad488fa40cc29ec7fd1d53a10'
SOURCE = 'inference-optimization/final-ctest-Qwen3-8B-speculator-dataset'


def extract(row):
    turns = row.get('conversations')
    # Restrict to verified single-turn schema; never leak an answer into the input.
    if (not isinstance(turns, list) or len(turns) != 2
            or turns[0].get('from') != 'human' or turns[1].get('from') != 'gpt'):
        raise ValueError('unsupported_conversation')
    prompt, answer = turns[0].get('value'), turns[1].get('value')
    if not isinstance(prompt, str) or not prompt.strip() or not isinstance(answer, str) or not answer.strip():
        raise ValueError('empty_text')
    metadata = row.get('metadata', {})
    if metadata.get('finish_reason') not in ('stop', 'eos'):
        raise ValueError('unfinished_or_unknown_stop')
    usage = metadata.get('usage', {})
    values = [usage.get(k) for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')]
    if any(type(v) is not int or v <= 0 for v in values):
        raise ValueError('invalid_token_counts')
    if values[0] + values[1] != values[2]:
        raise ValueError('inconsistent_usage')
    if '<think>' in answer and '</think>' not in answer:
        raise ValueError('unclosed_thinking')
    return prompt, values[1], values[0], '<think>' in answer


def summary(rows):
    lengths = sorted(r['target'] for r in rows)
    if not lengths:
        return {'count': 0}
    return dict(count=len(rows), minimum=lengths[0], maximum=lengths[-1],
                mean=sum(lengths)/len(lengths),
                p50=lengths[int((len(lengths)-1)*.5)],
                p95=lengths[int((len(lengths)-1)*.95)],
                sources=dict(Counter(r['source_file'] for r in rows)))


def prepare(raw_dir, output, seed=42):
    output = Path(output)
    if output.exists():
        raise ValueError('output directory must not exist')
    groups, rejected, hashes, counts = {}, Counter(), {}, Counter()
    for name in ('magpie_Qwen3-8B.jsonl', 'ultrachat_Qwen3-8B.jsonl'):
        path = Path(raw_dir) / name
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for number, line in enumerate(stream, 1):
                digest.update(line)
                counts[name] += 1
                try:
                    row = json.loads(line)
                    prompt, target, input_tokens, thinking = extract(row)
                except (ValueError, TypeError, AttributeError) as exc:
                    reason = str(exc) if type(exc) is ValueError else 'invalid_schema'
                    if isinstance(exc, json.JSONDecodeError):
                        reason = 'invalid_json'
                    rejected[reason] += 1
                    continue
                # Normalize whitespace only for grouping, retain original model input.
                key = hashlib.sha256(' '.join(prompt.split()).encode()).hexdigest()
                groups.setdefault(key, []).append(dict(id=key, prompt=prompt, target=target,
                    source_file=name, source_id=row.get('id'), source_line=number,
                    source_prompt_tokens=input_tokens, has_thinking=thinking))
        hashes[name] = digest.hexdigest()
    rows, conflicting = [], []
    duplicates = 0
    for key, samples in groups.items():
        if len({r['target'] for r in samples}) != 1:
            conflicting.append(dict(prompt_hash=key, rows=len(samples),
                                    observed_lengths=sorted({r['target'] for r in samples})))
            rejected['conflicting_prompt_lengths'] += len(samples)
            continue
        duplicates += len(samples)-1
        rows.append(samples[0])
    if len(rows) < 20:
        raise ValueError('too few valid unique examples for four splits')
    # Shuffle independently within source and broad output-length bucket.
    strata = {}
    for row in sorted(rows, key=lambda r: r['id']):
        bucket = min(row['target'].bit_length(), 15)
        strata.setdefault((row['source_file'], bucket), []).append(row)
    rng = random.Random(seed)
    splits = {name: [] for name in ('train', 'eval', 'calibration', 'test')}
    for key in sorted(strata):
        group = strata[key]
        rng.shuffle(group)
        n = len(group)
        cuts = [0, int(n*.8), int(n*.9), int(n*.95), n]
        for i, name in enumerate(splits):
            splits[name].extend(group[cuts[i]:cuts[i+1]])
    if any(not part for part in splits.values()):
        raise ValueError('strata too sparse for nonempty splits')
    all_ids = [r['id'] for part in splits.values() for r in part]
    assert len(all_ids) == len(set(all_ids)) == len(rows)
    manifest = dict(dataset=SOURCE, revision=REVISION, seed=seed, sha256=hashes,
        input_rows=dict(counts), rejected=dict(rejected), duplicates_removed=duplicates,
        label='metadata.usage.completion_tokens (observed, not multi-temperature maximum)',
        unknown=['temperature', 'top_p', 'max_tokens', 'model/tokenizer revision', 'exact chat template'],
        split_method='whitespace-normalized prompt grouping; source/length-stratified 80/10/5/5',
        thinking_rows=sum(r['has_thinking'] for r in rows),
        splits={name: summary(part) for name, part in splits.items()})
    output.mkdir(parents=True)
    for name, part in splits.items():
        rng.shuffle(part)
        with (output / f'{name}.jsonl').open('w', encoding='utf-8') as stream:
            for row in part:
                stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    (output/'conflicts.json').write_text(json.dumps(conflicting, indent=2)+'\n', encoding='utf-8')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(prepare(args.raw_dir, args.output, args.seed), ensure_ascii=False, indent=2))
