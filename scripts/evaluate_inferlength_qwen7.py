"""Evaluate saved full-prompt head without retraining or test-based selection."""
import json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from inferlength import EGTPDataset,TrainedPredictor
from inferlength.utils import set_seed
ROOT=Path('/vllm-workspace/nano-vllm-experiments/inferlength-qwen7-fullprompt-v1')
def main():
 set_seed(42);started=time.time();data=EGTPDataset.load_forelen(config_name='qwen2.5-7b-longseq',cache_dir=str(ROOT/'hf-cache'));predictor=TrainedPredictor.load(ROOT/'artifact');report={};median=float(data.get_split('train')['target_length'].median());original=json.loads((ROOT/'artifact/metrics.json').read_text())['metrics']
 for split in ['validation','test']:
  print('EVALUATING '+split,flush=True);frame=data.get_split(split);extractor=predictor._get_extractor();features=extractor.extract(frame['prompt_text'].tolist()).to(predictor.device)
  with torch.inference_mode():_,pred=predictor.head(features)
  values=pred.cpu().numpy();y=frame['target_length'].to_numpy();err=np.abs(values-y)
  lengths=extractor.tokenizer(frame['prompt_text'].tolist(),add_special_tokens=True,truncation=False,padding=False)['input_ids'];lengths=[len(x) for x in lengths]
  m={'n':len(y),'mae':float(err.mean()),'acc50':float(np.mean(err<=50)),'acc100':float(np.mean(err<=100)),'constant_train_median_mae':float(np.mean(np.abs(y-median))),'prompt_token_min':min(lengths),'prompt_token_max':max(lengths),'full_prompt':True,'original_mae':original[split]['mae']}
  assert abs(m['mae']-original[split]['mae'])<.02,(split,m)
  report[split]=m;print(json.dumps(m),flush=True)
  (ROOT/f'{split}-predictions.jsonl').write_text(''.join(json.dumps({'row':i,'target':int(t),'prediction':float(p),'prompt_tokens':l})+'\n' for i,(t,p,l) in enumerate(zip(y,values,lengths))))
  (ROOT/'extra-evaluation.json').write_text(json.dumps(report,indent=2))
 predictor.close();(ROOT/'evaluation-complete.json').write_text(json.dumps({'elapsed_seconds':time.time()-started,'reload_metrics_match':True,'no_retraining':True},indent=2))
if __name__=='__main__':main()
