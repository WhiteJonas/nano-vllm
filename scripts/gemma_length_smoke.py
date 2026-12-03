"""Bounded, single-GPU LoRA smoke run; never resumes into formal training."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import time

from gemma_length_lora import read_json, load_lora, load_datasets, build_collator, formatter, training_arguments


def run(config_path, steps):
    import torch
    from transformers import Trainer, TrainingArguments, TrainerCallback, AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    if not 3 <= steps <= 20:
        raise ValueError('Smoke run must be 3..20 optimizer steps')
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Expose exactly one BF16-capable GPU')
    config = read_json(config_path)
    root = Path(config['remote_experiment_dir'])
    work = root/'checkpoints'/('smoke-'+time.strftime('%Y%m%d-%H%M%S'))
    work.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = load_datasets(config)
    model, tokenizer, _ = load_lora(config)
    model.to('cuda')
    collate = build_collator(config, tokenizer)
    module = formatter(config)
    initial = {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    frozen_before = {n:hashlib.sha256(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                     for n,p in model.named_parameters() if not p.requires_grad}
    # Check worst observed padding/memory case, without an optimizer update.
    longest = sorted(data['train'],key=lambda r:len(r['input_ids']),reverse=True)[:2]
    batch = {k:v.to('cuda') for k,v in collate(longest).items()}
    torch.cuda.reset_peak_memory_stats()
    model.train()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        loss=model(**batch).loss
    if not torch.isfinite(loss): raise RuntimeError('Nonfinite long-input loss')
    loss.backward()
    stress_loss=float(loss.detach())
    stress_peak=torch.cuda.max_memory_allocated()
    model.zero_grad(set_to_none=True)
    del batch,loss
    torch.cuda.empty_cache()

    class Monitor(TrainerCallback):
        def __init__(self): self.times=[]; self.gradient_checks=[]
        def on_step_begin(self,args,state,control,**kwargs):
            torch.cuda.synchronize(); self.start=time.perf_counter()
        def on_pre_optimizer_step(self,args,state,control,model=None,**kwargs):
            grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            if not grads or not all(torch.isfinite(g).all().item() for g in grads):
                raise RuntimeError('Missing/nonfinite adapter gradients')
            norm=sum(float(g.float().square().sum()) for g in grads)**.5
            if norm<=0: raise RuntimeError('Zero adapter gradient norm')
            if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                raise RuntimeError('Frozen parameter received gradients')
            self.gradient_checks.append({'step':state.global_step,'norm_after_clipping':norm,'gradient_tensors':len(grads)})
        def on_step_end(self,args,state,control,**kwargs):
            torch.cuda.synchronize(); self.times.append(time.perf_counter()-self.start)

    kwargs=training_arguments(config,work/'trainer',len(data['train']))
    kwargs.update(max_steps=steps, warmup_steps=2, eval_strategy='no',save_strategy='no',disable_tqdm=True)
    monitor=Monitor()
    trainer=Trainer(model=model,args=TrainingArguments(**kwargs),train_dataset=data['train'],
                    data_collator=collate,callbacks=[monitor])
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    result=trainer.train()
    elapsed=time.perf_counter()-started
    if len(monitor.gradient_checks)!=steps: raise RuntimeError('Optimizer callback count mismatch')
    training_peak=torch.cuda.max_memory_allocated()
    loss_logs=trainer.state.log_history
    changed=[n for n,p in model.named_parameters() if p.requires_grad and not torch.equal(initial[n],p.detach().cpu())]
    if not changed: raise RuntimeError('No LoRA parameters changed')
    for n,p in model.named_parameters():
        if not p.requires_grad:
            digest=hashlib.sha256(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            if digest!=frozen_before[n]: raise RuntimeError('Frozen parameter changed: '+n)
    adapter=work/'adapter'
    model.save_pretrained(adapter); tokenizer.save_pretrained(adapter)
    prompts=[json.loads(line)['prompt'] for line in (root/'data/eval.jsonl').open()][:8]
    model.eval()
    def probe(active, tok):
        generated=[]; reference=None
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
            for i,prompt in enumerate(prompts):
                ids=torch.tensor([module.inference_ids(tok,prompt)],device='cuda')
                mask=torch.ones_like(ids)
                if i==0: reference=active(input_ids=ids,attention_mask=mask).logits[:,-1].float().cpu()
                output=active.generate(input_ids=ids,attention_mask=mask,do_sample=False,
                    max_new_tokens=16,eos_token_id=module.stop_ids(tok),pad_token_id=tok.pad_token_id,use_cache=True)
                generated.append(tok.decode(output[0,ids.shape[1]:],skip_special_tokens=True).strip())
        return reference,generated
    logits_before,outputs_before=probe(model,tokenizer)
    del trainer,model,initial
    gc.collect(); torch.cuda.empty_cache()
    base=AutoModelForCausalLM.from_pretrained(config['base_model'],local_files_only=True,dtype=torch.bfloat16)
    reloaded=PeftModel.from_pretrained(base,str(adapter),local_files_only=True).to('cuda').eval()
    reloaded.config.use_cache=False
    loaded_tok=AutoTokenizer.from_pretrained(adapter,local_files_only=True)
    logits_after,outputs_after=probe(reloaded,loaded_tok)
    difference=float((logits_before-logits_after).abs().max())
    if not torch.allclose(logits_before,logits_after,atol=1e-4,rtol=1e-4) or outputs_before!=outputs_after:
        raise RuntimeError('Adapter reload mismatch')
    durations=monitor.times[2:]
    report=dict(step=5,status='complete',work_dir=str(work),optimizer_steps=steps,
        smoke_warmup_steps=2,formal_warmup_steps=11,seed=config['seed'],
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu_name=torch.cuda.get_device_name(),
        bf16=True,tf32=True,stress_loss=stress_loss,stress_peak_gib=stress_peak/2**30,
        train_peak_gib=training_peak/2**30,train_elapsed_seconds=elapsed,train_metrics=result.metrics,
        step_seconds=monitor.times,post_warmup_mean_step_seconds=statistics.mean(durations),
        estimated_339_update_training_minutes=statistics.mean(durations)*339/60,
        loss_logs=loss_logs,gradient_checks=monitor.gradient_checks,changed_adapter_tensors=len(changed),
        frozen_weights_unchanged=True,reload_max_abs_logits_diff=difference,
        reload_generated_text_equal=True,probe_outputs=outputs_after,
        valid_integer_probe_count=sum(bool(re.fullmatch(r'[0-9]+',s)) for s in outputs_after),
        probe_count=len(prompts),probe_note='Format smoke check only, not a quality evaluation',
        formal_training_started=False,formal_must_start_from_base=True)
    (work/'smoke_report.json').write_text(json.dumps(report,indent=2)+'\n')
    (root/'artifacts/step5_smoke_report.json').write_text(json.dumps(report,indent=2)+'\n')
    config.update(stage='step5_smoke_complete',training_started=True,smoke_training_started=True,formal_training_started=False)
    config['pending']=['formal training','calibration and final evaluation']
    Path(config_path).write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    (root/'STATUS.txt').write_text('Step 5 complete: bounded GPU smoke run passed; formal training NOT started.\nFormal run must start fresh from base, not smoke adapter.\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--steps',type=int,default=20)
    args=parser.parse_args()
    run(args.config,args.steps)
