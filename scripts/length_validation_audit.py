"""Audit a train/validation population and optional predictions without test access."""
import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def read_rows(path):
    return [json.loads(line) for line in path.open() if line.strip()]


def metrics(rows, predictions):
    if any(not math.isfinite(float(predictions[r['id']])) for r in rows):
        raise ValueError('Nonfinite prediction')
    errors = [abs(float(predictions[r['id']]) - r['target']) for r in rows]
    return {'n': len(errors), 'mae': statistics.mean(errors),
            'acc50': sum(e <= 50 for e in errors) / len(errors),
            'acc100': sum(e <= 100 for e in errors) / len(errors)}


def audit(data, prediction_path=None):
    paths = {s: data / f'{s}.jsonl' for s in ('train', 'eval')}
    rows = {s: read_rows(p) for s, p in paths.items()}
    normalize = lambda r: ' '.join(r['prompt'].lower().split())
    if {normalize(r) for r in rows['train']} & {normalize(r) for r in rows['eval']}:
        raise ValueError('Train/validation prompt overlap')
    for split, rr in rows.items():
        if not rr or any(not math.isfinite(float(r['target'])) or r['target'] < 0 for r in rr):
            raise ValueError(f'Empty population or invalid length in {split}')
        if len({r['id'] for r in rr}) != len(rr):
            raise ValueError(f'Duplicate IDs in {split}')
    median = statistics.median(r['target'] for r in rows['train'])
    report = {'test_accessed': False,
              'source_sha256': {s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in paths.items()},
              'train_median': median,
              'constant_baseline': metrics(rows['eval'], {r['id']: median for r in rows['eval']}),
              'population': {}}
    for split, rr in rows.items():
        report['population'][split] = {
            'n': len(rr), 'mean_length': statistics.mean(r['target'] for r in rr),
            'median_length': statistics.median(r['target'] for r in rr),
            'max_length': max(r['target'] for r in rr),
            'finish_reason': dict(Counter(r.get('finish_reason', 'unknown') for r in rr)),
            'sources': dict(Counter(r.get('source_file', 'unknown') for r in rr))}
    if prediction_path is not None:
        predicted_rows = read_rows(prediction_path)
        predictions = {r['id']: r['prediction'] for r in predicted_rows}
        if len(predictions) != len(predicted_rows) or set(predictions) != {r['id'] for r in rows['eval']}:
            raise ValueError('Predictions must match all validation IDs exactly')
        targets = {r['id']: r['target'] for r in rows['eval']}
        if any(r['target'] != targets[r['id']] for r in predicted_rows):
            raise ValueError('Prediction labels differ from validation labels')
        report['model'] = metrics(rows['eval'], predictions)
        report['groups'] = {}
        for field in ('source_file', 'finish_reason'):
            for value in sorted({str(r.get(field, 'unknown')) for r in rows['eval']}):
                group = [r for r in rows['eval'] if str(r.get(field, 'unknown')) == value]
                report['groups'][f'{field}={value}'] = metrics(group, predictions)
        for lower, upper in ((0, 1000), (1000, 4000), (4000, 8192), (8192, float('inf'))):
            group = [r for r in rows['eval'] if lower <= r['target'] < upper]
            if group:
                report['groups'][f'length=[{lower},{upper})'] = metrics(group, predictions)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--predictions', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.data, args.predictions)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
