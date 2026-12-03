"""Calibrate on the held-out calibration set, freeze, then evaluate test once."""
import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

from gemma_length_lora import read_json, formatter


def summarize(rows):
    if not rows:
        return {'count': 0}
    valid=[r for r in rows if not r['fallback_used']]
    under=[r['target']-r['point'] for r in rows if r['point']<r['target']]
    misses=[r['target']-r['upper'] for r in rows if r['upper']<r['target']]
    return dict(count=len(rows),invalid_count=len(rows)-len(valid),
        integer_success_rate=len(valid)/len(rows),
        mae_all=statistics.mean(abs(r['point']-r['target']) for r in rows),
        mae_valid=statistics.mean(abs(r['point']-r['target']) for r in valid) if valid else None,
        point_underestimation_rate=len(under)/len(rows),upper_coverage=1-len(misses)/len(rows),
        upper_misses=len(misses),mean_upper_shortfall_on_misses=statistics.mean(misses) if misses else 0,
        mean_positive_overreservation=statistics.mean(max(0,r['upper']-r['target']) for r in rows),
        mean_upper=statistics.mean(r['upper'] for r in rows),mean_actual=statistics.mean(r['target'] for r in rows))


def run(config_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    config=read_json(config_path); root=Path(config['remote_experiment_dir'])
    sys.path.insert(0,str(root/'artifacts'))
    from gemma_calibration import resolve_point, fit_correction, apply_correction
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Expose one BF16 GPU')
    work=root/'artifacts/final_evaluation'; work.mkdir(exist_ok=False)
    manifest=read_json(root/'data_manifest.json')
    def load(split):
        path=root/'data'/(split+'.jsonl')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['prepared_files'][split]['sha256']:
            raise RuntimeError('Data checksum mismatch: '+split)
        return [json.loads(line) for line in path.open()]
    trained=read_json(root/'artifacts/step6_formal_report.json')
    fallback=int(trained['baselines']['train_median'])
    policy=dict(fallback=fallback,fallback_source='training median',invalid_rule='not a full match of [0-9]{1,9}',
        alpha=0.1,max_new_tokens=16,do_sample=False,batch_size=8,
        output_cap=None,clipping=False,test_used_for_tuning=False,
        base_model=config['base_model'],adapter=trained['export_dir'])
    # Commit policy before loading any test examples or labels.
    (work/'policy_before_test.json').write_text(json.dumps(policy,indent=2)+'\n')
    adapter=Path(trained['export_dir'])
    hashes={name:hashlib.sha256((adapter/name).read_bytes()).hexdigest()
            for name in ('adapter_config.json','adapter_model.safetensors')}
    module=formatter(config)
    tok=AutoTokenizer.from_pretrained(adapter,local_files_only=True)
    if hashlib.sha256(tok.chat_template.encode()).hexdigest()!=config['tokenization']['template_sha256']:
        raise RuntimeError('Template changed')
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    base=AutoModelForCausalLM.from_pretrained(config['base_model'],local_files_only=True,dtype=torch.bfloat16)
    model=PeftModel.from_pretrained(base,str(adapter),local_files_only=True).to('cuda').eval()
    if any(p.requires_grad for p in model.parameters()): raise RuntimeError('Model must be frozen')
    context=model.config.max_position_embeddings
    timing={}
    def infer(rows,split):
        results=[]; batches=[]; started=time.perf_counter()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for offset in range(0,len(rows),8):
                group=rows[offset:offset+8]
                ids=[module.inference_ids(tok,r['prompt']) for r in group]
                size=max(map(len,ids))
                if size+16>context: raise RuntimeError('Context overflow')
                tensor=torch.tensor([[tok.pad_token_id]*(size-len(x))+x for x in ids],device='cuda')
                mask=torch.tensor([[0]*(size-len(x))+[1]*len(x) for x in ids],device='cuda')
                torch.cuda.synchronize(); tick=time.perf_counter()
                output=model.generate(input_ids=tensor,attention_mask=mask,do_sample=False,
                    max_new_tokens=16,eos_token_id=module.stop_ids(tok),pad_token_id=tok.pad_token_id,use_cache=True)
                torch.cuda.synchronize(); batches.append(time.perf_counter()-tick)
                for r,tokens in zip(group,output[:,size:]):
                    text=tok.decode(tokens,skip_special_tokens=True).strip()
                    results.append(dict(id=r['id'],target=r['target'],source_file=r['source_file'],**resolve_point(text,fallback)))
        sorted_times=sorted(batches[1:] or batches)
        timing[split]=dict(total_seconds=time.perf_counter()-started,batch_size=8,
            batch_generation_p50_ms=statistics.median(sorted_times)*1000,
            batch_generation_p95_ms=sorted_times[math.ceil(.95*len(sorted_times))-1]*1000,
            note='Batch generation latency, first batch excluded; not per-request online latency')
        return results

    calibration_rows=infer(load('calibration'),'calibration')
    calibration=fit_correction([r['point'] for r in calibration_rows],[r['target'] for r in calibration_rows],policy['alpha'])
    baseline=fit_correction([fallback]*len(calibration_rows),[r['target'] for r in calibration_rows],policy['alpha'])
    frozen=dict(policy=policy,**calibration,baseline_correction=baseline,adapter_sha256=hashes,
        template_sha256=config['tokenization']['template_sha256'],
        calibration_data_sha256=manifest['prepared_files']['calibration']['sha256'])
    frozen_path=work/'frozen_calibration.json'
    frozen_path.write_text(json.dumps(frozen,indent=2)+'\n')
    frozen_hash=hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    print('CALIBRATION_FROZEN '+json.dumps(calibration),flush=True)
    # No subsequent fitting or parameter changes allowed after this point.
    test_rows=infer(load('test'),'test')
    for name,rows in [('calibration',calibration_rows),('test',test_rows)]:
        for r in rows: r['upper']=apply_correction(r['point'],calibration)
        (work/(name+'_predictions.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    baseline_rows=[dict(r,point=fallback,upper=fallback+baseline['correction'],fallback_used=False) for r in test_rows]
    bins={}
    for low,high in [(0,512),(513,1024),(1025,2048),(2049,4096),(4097,1000000000)]:
        bins[f'{low}-{high}']=summarize([r for r in test_rows if low<=r['target']<=high])
    report=dict(step=7,status='complete',finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        calibration=calibration,calibration_summary=summarize(calibration_rows),test=summarize(test_rows),
        test_valid_only=summarize([r for r in test_rows if not r['fallback_used']]),
        test_fallback_only=summarize([r for r in test_rows if r['fallback_used']]),
        by_actual_length=bins,by_source={s:summarize([r for r in test_rows if r['source_file']==s]) for s in sorted({r['source_file'] for r in test_rows})},
        constant_baseline=dict(calibration=baseline,test=summarize(baseline_rows)),
        invalid_outputs=dict(Counter(r['raw_text'] for r in test_rows if r['fallback_used'])),timing=timing,
        frozen_calibration_sha256=frozen_hash,weights_updated=False,clipped_to_assumed_cap=False,
        limitations=['Filtered nontruncated dataset only; no coverage claim for full production traffic',
                    'Marginal conformal guarantee requires exchangeability; per-length coverage can differ',
                    'Point fallback is not a hard capacity guarantee; scheduler still needs admission checks',
                    'No online latency, concurrency or PD scheduling benchmark performed'])
    assert hashlib.sha256(frozen_path.read_bytes()).hexdigest()==frozen_hash
    for name,digest in hashes.items(): assert hashlib.sha256((adapter/name).read_bytes()).hexdigest()==digest
    (work/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (root/'artifacts/step7_final_report.json').write_text(json.dumps(report,indent=2)+'\n')
    config.update(stage='step7_test_complete',calibration_file=str(frozen_path),test_evaluated=True)
    config['pending']=['package calibrated predictor for runtime; PD integration not performed']
    Path(config_path).write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    (root/'STATUS.txt').write_text('Step 7 complete: calibration frozen before one final test evaluation; model weights unchanged.\n')
    print('FINAL_TEST '+json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',required=True)
    run(p.parse_args().config)
