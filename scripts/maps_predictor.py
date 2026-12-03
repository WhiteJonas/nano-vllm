"""Standalone MAPS data preparation, LoRA training and offline prediction."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

# Avoid importing the GPU engine through nanovllm.__init__ for CPU data tools.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'nanovllm' / 'prediction'))
from maps_predictor import (training_target, training_example, prediction_prompt,
                            MapsPredictor, HFNumericBackend)


def read_rows(path):
    with open(path, encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError('empty dataset')
    return rows


def write_rows(path, rows):
    with open(path, 'x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def prepare(args):
    rows = read_rows(args.input)
    prepared, prompts, ids, grid = [], set(), set(), None
    for row in rows:
        prompt = row['prompt']
        prediction_prompt(prompt)
        if row['id'] in ids or prompt in prompts:
            raise ValueError('duplicate id/prompt would contaminate the split')
        ids.add(row['id'])
        prompts.add(prompt)
        target = training_target(row['observations'])
        observed_grid = {(o['model'], o['temperature']) for o in row['observations']}
        if grid is None:
            grid = observed_grid
        if observed_grid != grid:
            raise ValueError('all prompts must use the same model/temperature grid')
        if args.paper_grid:
            if len({m for m, _ in grid}) != 2 or {t for _, t in grid} != {0, .3, .5, .7} or len(grid) != 8:
                raise ValueError('paper grid requires two models x four temperatures')
        prepared.append(dict(id=row['id'], prompt=prompt, target=target))
    if not 0 < args.train_count < len(prepared):
        raise ValueError('train-count must leave nonempty train and evaluation sets')
    random.Random(args.seed).shuffle(prepared)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / 'train.jsonl', prepared[:args.train_count])
    write_rows(out / 'eval.jsonl', prepared[args.train_count:])
    (out / 'data_manifest.json').write_text(json.dumps(dict(seed=args.seed,
        observation_grid=sorted(grid), train_count=args.train_count,
        eval_count=len(prepared) - args.train_count), indent=2), encoding='utf-8')


def train(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model
    train_rows, eval_rows = read_rows(args.train), read_rows(args.eval)
    if {r['prompt'] for r in train_rows} & {r['prompt'] for r in eval_rows}:
        raise ValueError('train/evaluation prompt leakage')
    if Path(args.output).exists():
        raise ValueError('use a new output directory')
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if world == 1 and torch.cuda.device_count() > 1:
        raise ValueError('use torchrun or expose one GPU; implicit DataParallel changes batch size')
    if 64 % (2 * world):
        raise ValueError('world size must divide 32 to preserve effective batch 64')
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError('EOS token required')
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    training = [training_example(tokenizer, r['prompt'], r['target'], args.max_length) for r in train_rows]
    evaluation = [training_example(tokenizer, r['prompt'], r['target'], args.max_length) for r in eval_rows]
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(args.base_model, local_files_only=True,
                                                torch_dtype=torch.bfloat16 if bf16 else torch.float32)
    context = getattr(model.config, 'max_position_embeddings', None)
    if context and args.max_length > context:
        raise ValueError('max-length exceeds model context')
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules='all-linear',
                                            lora_dropout=0.0, task_type='CAUSAL_LM'))

    def collate(examples):
        size = max(len(e['input_ids']) for e in examples)
        return {key: torch.tensor([e[key] + [pad] * (size - len(e[key])) for e in examples])
                for key, pad in [('input_ids', tokenizer.pad_token_id), ('attention_mask', 0), ('labels', -100)]}

    config = TrainingArguments(output_dir=args.output, num_train_epochs=3,
        per_device_train_batch_size=2, per_device_eval_batch_size=2,
        gradient_accumulation_steps=64 // (2 * world), learning_rate=2e-5,
        lr_scheduler_type='cosine', warmup_ratio=.03, optim='adamw_torch',
        bf16=bf16, tf32=bf16, report_to='none', eval_strategy='epoch',
        save_strategy='epoch', save_total_limit=1, seed=args.seed)
    trainer = Trainer(model=model, args=config, train_dataset=training,
                      eval_dataset=evaluation, data_collator=collate)
    trainer.train()
    trainer.save_model(args.output)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output)
        Path(args.output, 'maps_manifest.json').write_text(json.dumps(dict(
            base_model=args.base_model, seed=args.seed, max_length=args.max_length,
            effective_batch_size=64, world_size=world, bf16=bf16,
            template=prediction_prompt('{prompt}'),
            note='MAPS-inspired reproduction; no claim of author checkpoint equivalence'), indent=2), encoding='utf-8')


def predict(args):
    rows = read_rows(args.input)
    backend = HFNumericBackend(args.base_model, args.adapter, device=args.device)
    predictor = MapsPredictor(backend)
    results = []
    for row in rows:
        estimate = predictor.estimate(row['prompt'], output_cap=args.output_cap)
        result = dict(id=row['id'], predicted_output_len=estimate.predicted,
                      output_len_upper=estimate.upper, cold_start=estimate.cold_start,
                      calibration_samples=estimate.calibration_samples)
        # Optional COMPLETION-ORDER replay: observe only after recording prediction.
        # Training labels (multi-model maxima) must not substitute for runtime lengths.
        if args.completion_replay:
            actual = row['actual_output_tokens']
            if actual > args.output_cap:
                raise ValueError('actual output exceeds the declared enforced cap')
            predictor.observe_completion(estimate, actual)
            result.update(actual_output_tokens=actual, covered=actual <= estimate.upper,
                          absolute_error=abs(actual - estimate.predicted))
        results.append(result)
    write_rows(args.output, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--train-count', type=int, default=10000)
    p.add_argument('--paper-grid', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.set_defaults(run=prepare)
    p = commands.add_parser('train')
    for name in ('base-model', 'train', 'eval', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--max-length', type=int, default=4096)
    p.add_argument('--seed', type=int, default=42)
    p.set_defaults(run=train)
    p = commands.add_parser('predict')
    for name in ('base-model', 'adapter', 'input', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--output-cap', type=int, required=True)
    p.add_argument('--completion-replay', action='store_true')
    p.set_defaults(run=predict)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
