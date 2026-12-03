"""Fresh three-epoch Gemma length SFT with held-out validation generation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import time
from datetime import datetime, timezone, timedelta

from gemma_length_lora import read_json, load_lora, load_datasets, build_collator, formatter, training_arguments


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def run(config_path):
    import torch
    from transformers import Trainer, TrainingArguments, TrainerCallback
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Exactly one BF16 GPU required')
    config=read_json(config_path); root=Path(config['remote_experiment_dir'])
    work=root/'checkpoints/formal'
    work.mkdir(exist_ok=False)
    for name,info in read_json(root/'environment.json')['model_files'].items():
        if hashlib.sha256((Path(config['base_model'])/name).read_bytes()).hexdigest()!=info['sha256']:
            raise RuntimeError('Base snapshot changed')
    raw={}
    manifest=read_json(root/'data_manifest.json')
    for split in ('train','eval'):
        path=root/'data'/(split+'.jsonl')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['prepared_files'][split]['sha256']:
            raise RuntimeError('Raw data changed')
        raw[split]=[json.loads(line) for line in path.open()]
    data=load_datasets(config)
    module=formatter(config)
    model,tokenizer,audit=load_lora(config)  # Fresh seed-42 adapters, not smoke weights.
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    model.to('cuda')
    eval_ids=[module.inference_ids(tokenizer,r['prompt']) for r in raw['eval']]
    penalty=2**math.ceil(math.log2(max(r['target'] for r in raw['train'])))
    validations=[]
    status_path=root/'artifacts/formal_progress.json'

    def status(**values):
        obj=dict(timestamp=now(),formal_training_started=True,**values)
        tmp=status_path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)+'\n'); tmp.replace(status_path)

    class Progress(TrainerCallback):
        def on_train_begin(self,args,state,control,**kwargs):
            status(phase='training',step=state.global_step,max_steps=state.max_steps,epoch=0)
        def on_log(self,args,state,control,logs=None,**kwargs):
            if logs:
                for key in ('loss','grad_norm'):
                    if key in logs and not math.isfinite(float(logs[key])):
                        raise RuntimeError('Nonfinite '+key)
                status(phase='training',step=state.global_step,max_steps=state.max_steps,
                       epoch=state.epoch,logs=logs)

    class LengthTrainer(Trainer):
        def evaluate(self,*args,**kwargs):
            status(phase='validation_loss',step=self.state.global_step,epoch=self.state.epoch,max_steps=self.state.max_steps)
            metrics=super().evaluate(*args,**kwargs)
            status(phase='validation_generation',step=self.state.global_step,epoch=self.state.epoch,max_steps=self.state.max_steps)
            was_training=self.model.training
            self.model.eval()
            predictions=[]
            tick=time.perf_counter()
            try:
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    for start in range(0,len(eval_ids),8):
                        group=eval_ids[start:start+8]; size=max(map(len,group))
                        ids=torch.tensor([[tokenizer.pad_token_id]*(size-len(x))+x for x in group],device='cuda')
                        mask=torch.tensor([[0]*(size-len(x))+[1]*len(x) for x in group],device='cuda')
                        result=self.model.generate(input_ids=ids,attention_mask=mask,do_sample=False,
                            max_new_tokens=16,eos_token_id=module.stop_ids(tokenizer),pad_token_id=tokenizer.pad_token_id,use_cache=True)
                        for j,out in enumerate(result[:,size:]):
                            text=tokenizer.decode(out,skip_special_tokens=True).strip()
                            value=int(text) if re.fullmatch(r'[0-9]{1,9}',text) else None
                            row=raw['eval'][start+j]
                            predictions.append(dict(id=row['id'],target=row['target'],text=text,predicted=value))
            finally:
                self.model.train(was_training)
            valid=[r for r in predictions if r['predicted'] is not None]
            errors=[abs(r['predicted']-r['target']) for r in valid]
            under=[r['target']-r['predicted'] for r in valid if r['predicted']<r['target']]
            invalid=len(predictions)-len(valid)
            record=dict(step=self.state.global_step,epoch=self.state.epoch,
                eval_loss=float(metrics['eval_loss']),rows=len(predictions),valid=len(valid),invalid=invalid,
                integer_success_rate=len(valid)/len(predictions),
                mae_valid=statistics.mean(errors) if errors else None,
                rmse_valid=math.sqrt(statistics.mean([e*e for e in errors])) if errors else None,
                underestimation_rate_valid=len(under)/len(valid) if valid else None,
                mean_underestimation_when_under=statistics.mean(under) if under else 0,
                selection_mae=(sum(errors)+invalid*penalty)/len(predictions),
                invalid_output_penalty=penalty,validation_generation_seconds=time.perf_counter()-tick)
            validations.append(record)
            (work/f'validation-{self.state.global_step}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in predictions))
            (root/'artifacts/formal_validation_metrics.json').write_text(json.dumps(validations,indent=2)+'\n')
            print('LENGTH_VALIDATION '+json.dumps(record),flush=True)
            return metrics

    planned=training_arguments(config,work,len(data['train']))
    planned.update(disable_tqdm=True,prediction_loss_only=True,logging_nan_inf_filter=False)
    (work/'run_config.json').write_text(json.dumps(dict(experiment=config,training_arguments=planned,
        base_init='fresh',selection='minimum validation MAE with invalid outputs assigned penalty',
        invalid_output_penalty=penalty,started_at=now()),indent=2)+'\n')
    trainer=LengthTrainer(model=model,args=TrainingArguments(**planned),train_dataset=data['train'],
        eval_dataset=data['eval'],data_collator=build_collator(config,tokenizer),callbacks=[Progress()])
    config.update(stage='step6_formal_running',formal_training_started=True)
    Path(config_path).write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    torch.cuda.reset_peak_memory_stats(); started=time.perf_counter()
    result=trainer.train(resume_from_checkpoint=False)
    if len(validations)!=3 or trainer.state.epoch<2.99: raise RuntimeError('Incomplete three-epoch run')
    best=min(validations,key=lambda r:r['selection_mae'])
    checkpoint=work/f"checkpoint-{best['step']}"
    export=root/'artifacts/best_adapter'
    export.mkdir(exist_ok=False)
    for name in ('adapter_config.json','adapter_model.safetensors'):
        shutil.copy2(checkpoint/name,export/name)
    tokenizer.save_pretrained(export)
    shutil.copy2(config['tokenization']['module'],export/'gemma_length_data.py')
    targets=[r['target'] for r in raw['train']]; constant=statistics.median(targets)
    constant_mae=statistics.mean(abs(r['target']-constant) for r in raw['eval'])
    xs=[r['source_prompt_tokens'] for r in raw['train']]
    xm,ym=statistics.mean(xs),statistics.mean(targets)
    denominator=sum((x-xm)**2 for x in xs)
    slope=sum((x-xm)*(y-ym) for x,y in zip(xs,targets))/denominator if denominator else 0
    intercept=ym-slope*xm
    linear_mae=statistics.mean(abs(r['target']-max(0,slope*r['source_prompt_tokens']+intercept)) for r in raw['eval'])
    report=dict(step=6,status='complete',finished_at=now(),elapsed_seconds=time.perf_counter()-started,
        global_steps=trainer.state.global_step,epochs=trainer.state.epoch,train_metrics=result.metrics,
        validations=validations,best=best,best_checkpoint=str(checkpoint),export_dir=str(export),
        selection='minimum validation selection_mae; invalid output penalty fixed before training',
        baselines=dict(train_median=constant,constant_validation_mae=constant_mae,
            linear_slope=slope,linear_intercept=intercept,linear_validation_mae=linear_mae),
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        calibrated=False,test_evaluated=False,initialized_from_smoke=False)
    (export/'predictor_manifest.json').write_text(json.dumps(dict(base_model=config['base_model'],
        tokenization=config['tokenization'],best_validation=best,calibrated=False),indent=2)+'\n')
    (root/'artifacts/step6_formal_report.json').write_text(json.dumps(report,indent=2)+'\n')
    config.update(stage='step6_formal_complete',selected_adapter=str(export))
    config['pending']=['calibration and final test evaluation']
    Path(config_path).write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    (root/'STATUS.txt').write_text('Step 6 complete: three epochs trained; best validation adapter exported. Calibration and test NOT run.\n')
    status(phase='complete',step=trainer.state.global_step,epoch=trainer.state.epoch,best=best)
    print('FORMAL_COMPLETE '+json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    args=p.parse_args()
    try: run(args.config)
    except Exception:
        import traceback
        root=Path(read_json(args.config)['remote_experiment_dir'])
        (root/'artifacts/formal_failure.txt').write_text(traceback.format_exc())
        raise
