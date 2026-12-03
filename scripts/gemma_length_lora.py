"""Gemma length predictor setup. CLI validates on CPU; never starts training.

Shared builders below are the entry points for a subsequent smoke/full run.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def formatter(config):
    path = Path(config['tokenization']['module'])
    audit = read_json(Path(config['remote_experiment_dir']) / 'artifacts/step3_tokenizer_audit.json')
    if hashlib.sha256(path.read_bytes()).hexdigest() != audit['module_sha256']:
        raise ValueError('Preprocessing module changed after audit')
    spec = importlib.util.spec_from_file_location('gemma_length_format', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_datasets(config):
    root = Path(config['remote_experiment_dir'])
    audit = read_json(root / 'artifacts/step3_tokenizer_audit.json')
    datasets = {}
    seen = set()
    for name in ('train', 'eval'):
        path = Path(config['tokenization']['tokenized_data_dir']) / (name + '.jsonl')
        if hashlib.sha256(path.read_bytes()).hexdigest() != audit['tokenized_sha256'][name]:
            raise ValueError('Tokenized data changed: ' + name)
        rows = [json.loads(line) for line in path.open()]
        for row in rows:
            if row['id'] in seen:
                raise ValueError('Duplicate train/eval id')
            seen.add(row['id'])
            if len(row['input_ids']) > config['tokenization']['max_length']:
                raise ValueError('Oversize example')
        datasets[name] = [{k: row[k] for k in ('input_ids', 'attention_mask', 'labels')}
                          for row in rows]
    return datasets


def training_arguments(config, output_dir, num_train_examples):
    """Return explicit planned kwargs; not bound to a GPU by CPU validation."""
    t = config['training']
    effective = t['per_device_train_batch_size'] * t['gradient_accumulation_steps'] * t['data_parallel_world_size']
    if effective != t['effective_batch_size'] or effective != 64:
        raise ValueError('Effective batch mismatch')
    microbatches = math.ceil(num_train_examples / (t['per_device_train_batch_size'] * t['data_parallel_world_size']))
    updates_per_epoch = math.ceil(microbatches / t['gradient_accumulation_steps'])
    total_updates = math.ceil(updates_per_epoch * t['epochs'])
    return dict(output_dir=str(output_dir), num_train_epochs=t['epochs'],
        per_device_train_batch_size=t['per_device_train_batch_size'],
        per_device_eval_batch_size=2, gradient_accumulation_steps=t['gradient_accumulation_steps'],
        learning_rate=t['learning_rate'], lr_scheduler_type=t['lr_scheduler_type'],
        warmup_steps=math.ceil(total_updates*t['warmup_ratio']), optim=t['optimizer'], weight_decay=t['weight_decay'],
        adam_beta1=t['adam_beta1'], adam_beta2=t['adam_beta2'], adam_epsilon=t['adam_epsilon'],
        max_grad_norm=t['max_grad_norm'], bf16=t['bf16'], tf32=t['tf32'],
        seed=config['seed'], data_seed=config['seed'], report_to='none',
        eval_strategy='epoch', save_strategy='epoch', save_total_limit=3,
        logging_steps=1, remove_unused_columns=False, dataloader_num_workers=0)


def load_lora(config):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import LoraConfig, get_peft_model
    set_seed(config['seed'])
    tokenizer = AutoTokenizer.from_pretrained(config['base_model'], local_files_only=True)
    if hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != config['tokenization']['template_sha256']:
        raise ValueError('Tokenizer template changed')
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token_id != config['tokenization']['pad_token_id']:
        raise ValueError('Pad token changed')
    # CPU initialization leaves all GPU devices untouched, also for validation.
    model = AutoModelForCausalLM.from_pretrained(config['base_model'], local_files_only=True,
                                               dtype=torch.bfloat16, device_map='cpu')
    model.config.use_cache = False
    lora = config['lora']
    targets = set(lora['target_modules'])
    modules = {name: {'in_features': module.in_features, 'out_features': module.out_features}
               for name, module in model.named_modules()
               if isinstance(module, torch.nn.Linear) and name.rsplit('.', 1)[-1] in targets}
    counts = Counter(name.rsplit('.', 1)[-1] for name in modules)
    layers = model.config.num_hidden_layers
    if set(counts) != targets or any(counts[key] != layers for key in targets):
        raise ValueError('Missing or unexpected projection modules: ' + str(counts))
    if any('lm_head' in name or 'embed' in name for name in modules):
        raise ValueError('Unexpected output/embedding adapter')
    expected = sum(lora['r'] * (m['in_features'] + m['out_features']) for m in modules.values())
    model = get_peft_model(model, LoraConfig(**lora))
    trainable = {name: {'shape': list(p.shape), 'numel': p.numel(), 'dtype': str(p.dtype)}
                 for name, p in model.named_parameters() if p.requires_grad}
    if any('.lora_A.' not in name and '.lora_B.' not in name for name in trainable):
        raise ValueError('Base model parameters unexpectedly trainable')
    count = sum(p['numel'] for p in trainable.values())
    if count != expected or len(trainable) != 2 * len(modules):
        raise ValueError('Adapter parameter count mismatch')
    if any(p.device.type != 'cpu' for p in model.parameters()):
        raise ValueError('CPU initialization violated')
    model.generation_config.eos_token_id = config['tokenization']['stop_token_ids']
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer, dict(num_hidden_layers=layers, projection_counts=dict(counts),
        target_modules=modules, trainable_parameters=trainable, trainable_numel=count,
        total_numel=sum(p.numel() for p in model.parameters()), expected_trainable_numel=expected)


def build_collator(config, tokenizer):
    import torch
    module = formatter(config)
    def collate(examples):
        return {key: torch.tensor(value, dtype=torch.long)
                for key, value in module.collate_lists(examples, tokenizer.pad_token_id).items()}
    return collate


def validate(config_path):
    from transformers import TrainingArguments
    from datetime import datetime, timezone, timedelta
    config = read_json(config_path)
    root = Path(config['remote_experiment_dir'])
    # Validate model snapshot before using it.
    environment = read_json(root / 'environment.json')
    for name, info in environment['model_files'].items():
        path = Path(config['base_model']) / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != info['sha256']:
            raise ValueError('Base snapshot changed: ' + name)
    model, tokenizer, audit = load_lora(config)
    data = load_datasets(config)
    collate = build_collator(config, tokenizer)
    batch = collate([data['train'][0], max(data['train'], key=lambda r: len(r['input_ids']))])
    for i, row in enumerate([data['train'][0], max(data['train'], key=lambda r: len(r['input_ids']))]):
        n = len(row['input_ids'])
        assert batch['labels'][i, :n].tolist() == row['labels']
        assert (batch['labels'][i, n:] == -100).all()
        assert (batch['attention_mask'][i, n:] == 0).all()
    kwargs = training_arguments(config, root / 'checkpoints/formal', len(data['train']))
    unsupported = set(kwargs) - set(inspect.signature(TrainingArguments).parameters)
    if unsupported:
        raise ValueError('Unsupported TrainingArguments: ' + str(unsupported))
    # Exercise actual argument validation on CPU; GPU precision is validated in step5.
    cpu_kwargs = dict(kwargs, use_cpu=True, bf16=False, tf32=False)
    TrainingArguments(**cpu_kwargs)
    audit.update(step=4, status='complete', timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        trainable_percent=100*audit['trainable_numel']/audit['total_numel'],
        dataset_rows={k:len(v) for k,v in data.items()}, collator_batch_shape=list(batch['input_ids'].shape),
        planned_training_arguments=kwargs, cpu_argument_validation=True,
        warmup_note='ceil(0.03 * 339 estimated updates) = 11; verify trainer max_steps during smoke run',
        cuda_precision_validation='deferred to step5', model_device='cpu',
        forward_executed=False, backward_executed=False, optimizer_steps=0, training_started=False)
    (root/'artifacts/step4_lora_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    config['stage']='step4_lora_configured'
    config['pending']=['GPU smoke test','formal training','calibration and final evaluation']
    config['training_entrypoint']=str(root/'artifacts/gemma_length_lora.py')
    Path(config_path).write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    (root/'STATUS.txt').write_text('Step 4 complete: LoRA modules and trainable parameters verified on CPU.\nTraining NOT started; no forward/backward/optimizer step. Next: GPU smoke test.\n')
    print(json.dumps({k:v for k,v in audit.items() if k not in ('target_modules','trainable_parameters')},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    validate(args.config)
