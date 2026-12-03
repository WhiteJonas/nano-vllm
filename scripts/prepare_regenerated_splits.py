"""Freeze grouped splits before any fitting; reserve final labels from evaluation."""
import json,hashlib,random,collections
from pathlib import Path
root=Path(__file__).resolve().parents[1];base=root/'datasets/qwen3_regenerated';out=base/'prepared'
if out.exists():raise RuntimeError('Frozen splits already exist; do not overwrite')
files=[base/(n+'.reservoir.jsonl') for n in ['magpie_output.jsonl','ultrachat_output.jsonl']]
for f in files:
 if not f.exists():raise RuntimeError('Collection incomplete: '+str(f))
seen=set();rows=[];dups=0
for f in files:
 for line in f.open():
  row=json.loads(line);h=row['prompt_hash']
  if h in seen:dups+=1;continue
  seen.add(h);rows.append(row)
random.Random(20261118).shuffle(rows)
n=len(rows);a=int(.8*n);b=int(.9*n)
splits={'train':rows[:a],'eval':rows[a:b],'sealed_test':rows[b:]}
assert all(not ({r['prompt_hash'] for r in x}&{r['prompt_hash'] for r in y}) for i,x in enumerate(splits.values()) for y in list(splits.values())[i+1:])
out.mkdir();manifest={'seed':20261118,'split_policy':'normalized-prompt deduplicated, shuffled 80/10/10 before training; no label filtering','repo':'inference-optimization/Qwen3-8B-Regenerated-Collection','revision':'1adb0312430e1dc6b04ff5f8b9a8a34c0a1f294f','cross_source_duplicates':dups,'test_policy':'sealed_test is reserved; never used for model selection','files':{}}
for name,rr in splits.items():
 f=out/(name+'.jsonl');f.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rr))
 manifest['files'][name]={'rows':len(rr),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
 if name!='sealed_test':manifest['files'][name]['sources']=dict(collections.Counter(r['source_file'] for r in rr))
(out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
