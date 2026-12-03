"""Strip source responses/metadata and sample fixed downloaded source files."""
import collections, gzip, hashlib, json, random, sys
from pathlib import Path
import pyarrow.parquet as pq

root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
audit={}; all_rows=[]
for name in ['wildchat','ultrachat','longalign','longwriter']:
    counts=collections.Counter();sample=[];seen=set();rng=random.Random(42)
    if name in ['wildchat','ultrachat']:
        table=pq.ParquetFile(root/(name+'.parquet'))
        iterator=(r for b in table.iter_batches(batch_size=256) for r in b.to_pylist())
    else:iterator=(json.loads(x) for x in (root/(name+'.jsonl')).open())
    cap=16000 if name in ['wildchat','ultrachat'] else 12000
    for i,r in enumerate(iterator):
        counts['raw']+=1
        msgs=r.get('conversation',r.get('messages',[]))
        if not msgs or msgs[0].get('role')!='user':counts['unsupported_first_role']+=1;continue
        text=msgs[0]['content']
        if not isinstance(text,str) or not text.strip():counts['empty']+=1;continue
        key=hashlib.sha256(' '.join(text.lower().split()).encode()).hexdigest()
        if key in seen:counts['duplicate_first_prompt']+=1;continue
        seen.add(key);counts['eligible']+=1
        row=dict(source=name,source_row=str(r.get('conversation_hash',r.get('prompt_id',r.get('id',i)))),messages=[dict(role='user',content=text)])
        if len(sample)<cap:sample.append(row)
        else:
            j=rng.randrange(counts['eligible'])
            if j<cap:sample[j]=row
    all_rows.extend(sample)
    audit[name]=dict(manifest=json.loads((root/(name+'.manifest.json')).read_text()),counts=dict(counts),sample_size=len(sample),sampling='seed42 reservoir of unique first-user prompts over complete downloaded file')
with gzip.open(out/'candidates.jsonl.gz','wt') as f:
    for r in all_rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
audit['candidate_sha256']=hashlib.sha256((out/'candidates.jsonl.gz').read_bytes()).hexdigest()
(out/'sources.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
