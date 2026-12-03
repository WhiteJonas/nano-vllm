"""Evaluate an exported regression predictor on an explicitly selected validation file."""
import argparse
import hashlib
import json
from pathlib import Path

from gemma_regression_predict import GemmaLengthPredictor
from length_validation_audit import metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(line) for line in a.validation.open() if line.strip()]
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate validation IDs')
    predictor = GemmaLengthPredictor(a.run)
    predictions = predictor.predict([r['prompt'] for r in rows])
    result = metrics(rows, dict(zip((r['id'] for r in rows), predictions)))
    result.update(run=str(a.run), validation=str(a.validation),
                  validation_sha256=hashlib.sha256(a.validation.read_bytes()).hexdigest())
    (a.output / 'predictions.jsonl').write_text(''.join(
        json.dumps({'id': r['id'], 'target': r['target'], 'prediction': pred}) + '\n'
        for r, pred in zip(rows, predictions)))
    (a.output / 'complete.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
