"""Stream complete pinned files; uniform reservoir, never prefix sampling."""
import json,hashlib,random,urllib.request,time,re,collections
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/'datasets/qwen3_regenerated';out.mkdir(parents=True,exist_ok=True)
repo='inference-optimization/Qwen3-8B-Regenerated-Collection';rev='1adb0312430e1dc6b04ff5f8b9a8a34c0a1f294f'
def key(s):return hashlib.sha256(' '.join(s.lower().split()).encode()).hexdigest()
excluded=set()
for f in (root/'datasets/qwen3_length/prepared').glob('*.jsonl'):
 for line in f.open():
  r=json.loads(line)
  if 'prompt' in r:excluded.add(key(r['prompt']))
for name in ['magpie_output.jsonl','ultrachat_output.jsonl']:
 dest=out/(name+'.reservoir.jsonl')
 if dest.exists():continue
 rng=random.Random(20261117);seen=set();sample=[];counts=collections.Counter();raw_hash=hashlib.sha256();started=time.time()
 url=f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}?download=true'
 with urllib.request.urlopen(url,timeout=120) as stream:
  for i,line in enumerate(stream):
   raw_hash.update(line);r=json.loads(line);counts['raw']+=1
   cs=r.get('conversations',[]);meta=r.get('metadata',{});usage=meta.get('usage',{})
   if len(cs)!=2 or cs[0].get('from')!='human' or cs[1].get('from')!='gpt':counts['unsupported_conversation']+=1;continue
   prompt=cs[0].get('value','');target=usage.get('completion_tokens');finish=meta.get('finish_reason')
   if not prompt.strip() or type(target)!=int or target<0 or finish not in ['stop','length']:counts['invalid']+=1;continue
   k=key(prompt)
   if k in excluded:counts['existing_prompt_excluded']+=1;continue
   if k in seen:counts['duplicate']+=1;continue
   seen.add(k);counts['eligible']+=1
   text=cs[1].get('value','');think=re.search(r'<think>(.*?)</think>',text,re.S)
   row={'id':name+':'+str(r.get('id',i)),'prompt':prompt,'target':target,'source_prompt_tokens':usage.get('prompt_tokens'),'finish_reason':finish,'prompt_hash':k,'source_file':name,'source_line':i+1,'thinking_nonempty':bool(think and think.group(1).strip())}
   if len(sample)<30000:sample.append(row)
   else:
    j=rng.randrange(counts['eligible'])
    if j<len(sample):sample[j]=row
   if (i+1)%10000==0:print(json.dumps({'file':name,'counts':dict(counts),'elapsed':time.time()-started}),flush=True)
 tmp=dest.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in sample));tmp.replace(dest)
 info={'repo':repo,'revision':rev,'file':name,'raw_sha256':raw_hash.hexdigest(),'reservoir_size':len(sample),'counts':dict(counts),'sampling':'uniform reservoir over full file after exact normalized prompt exclusions','unknown':['temperature','top_p','cap','model_revision'],'elapsed_seconds':time.time()-started}
 (out/(name+'.manifest.json')).write_text(json.dumps(info,indent=2));print('COMPLETE '+json.dumps(info),flush=True)
