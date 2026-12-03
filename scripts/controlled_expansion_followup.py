"""Validate added labels and run the fixed-validation 20k LoRA scaling experiment."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path('/vllm-workspace/nano-vllm-experiments')
WORK = ROOT / 'controlled-expansion-20k-v1'
OUT = WORK / 'followup'


def read(path):
    return [json.loads(x) for x in path.open() if x.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status(phase, **kw):
    tmp = OUT / 'status.tmp'
    tmp.write_text(json.dumps(dict(phase=phase, time=time.time(), test_accessed=False, **kw), indent=2))
    tmp.replace(OUT / 'status.json')


def main():
    OUT.mkdir(exist_ok=False)
    jobs = json.loads((WORK / 'jobs.json').read_text())
    while True:
        pending = [j for j in jobs if not (WORK / 'labels' / f'train-{j["shard"]}.complete.json').exists()]
        if not pending:
            break
        for j in pending:
            proc = Path('/proc') / str(j['pid'])
            if not proc.exists() or 'qwen_controlled_labels_expansion.py' not in (proc / 'cmdline').read_text():
                raise RuntimeError(f'Label process exited without completion: shard {j["shard"]}')
        status('waiting_for_labels', pending_shards=[j['shard'] for j in pending])
        time.sleep(30)
    added = []
    for j in jobs:
        prefix = WORK / 'labels' / f'train-{j["shard"]}'
        path = prefix.with_suffix('.jsonl')
        cfg = json.loads(prefix.with_suffix('.config.json').read_text())
        done = json.loads(prefix.with_suffix('.complete.json').read_text())
        assert cfg['thinking'] is True and cfg['temperature'] == 0 and cfg['max_tokens'] == 16384
        assert cfg['input_sha256'] == digest(WORK / 'input/train.jsonl')
        rr = read(path)
        assert len(rr) == done['total'] == 3750 and digest(path) == done['sha256']
        added.extend(rr)
    assert {r['id'] for r in added} == {r['id'] for r in read(WORK / 'input/train.jsonl')}
    previous = ROOT / 'controlled-followup-v2/data'
    train = read(previous / 'train.jsonl') + added
    evaluation = read(previous / 'eval.jsonl')
    normalize = lambda r: ' '.join(r['prompt'].lower().split())
    assert len(train) == len({r['id'] for r in train}) == len({normalize(r) for r in train}) == 20000
    assert not {normalize(r) for r in train} & {normalize(r) for r in evaluation}
    data = OUT / 'data'
    data.mkdir()
    (data / 'train.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in train))
    shutil.copy2(previous / 'eval.jsonl', data / 'eval.jsonl')
    assert digest(data / 'eval.jsonl') == '1c760a434e74b7ccd266043efda17fd94ccce1815fce0343b09cfa06f1b0b845'
    (data / 'manifest.json').write_text(json.dumps({s: {'n': len(rr), 'sha256': digest(data / f'{s}.jsonl')} for s, rr in [('train', train), ('eval', evaluation)]}, indent=2))
    subprocess.run([sys.executable, str(ROOT / 'length_validation_audit.py'), '--data', str(data), '--output', str(data / 'audit.json')], check=True)
    board = []
    for name, lr in [('warmstart_lr3e5', '3e-5'), ('warmstart_lr1e4', '1e-4')]:
        while int(subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip()) >= 100:
            status('waiting_for_gpu0')
            time.sleep(30)
        command = [sys.executable, '-u', str(ROOT / 'gemma_length_regression_warmstart.py'), '--data', str(data), '--output', str(OUT / name), '--init-run', str(ROOT / 'gemma-regenerated-regression-v1'), '--epochs', '6', '--patience', '2', '--pooling', 'last_mean', '--loss', 'huber', '--lr', lr, '--head-lr', '0.0003']
        status('training', trial=name, command=command)
        with (OUT / f'{name}.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES='0'))
        best = json.loads((OUT / name / 'best.json').read_text())
        board.append(dict(run=name, **best))
        (OUT / 'leaderboard.json').write_text(json.dumps(board, indent=2))
        if best['mae'] < 100 and best['acc50'] >= .45 and best['acc100'] >= .65:
            status('validation_pass_requires_sealed_test', best=best)
            return
    status('wave_complete_requires_diagnosis', best=min(board, key=lambda r: r['mae']))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if OUT.exists():
            status('failed', traceback=traceback.format_exc())
        raise
