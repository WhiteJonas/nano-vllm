"""Assemble downloaded RULER sources offline; preserve download provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import warnings
import zipfile


def main():
    import html2text
    from bs4 import BeautifulSoup
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    args=p.parse_args()
    root=args.root
    dest=root/'upstream/dataset/ruler/data/synthetic/json'
    essays=root/'essays'
    manifest=json.loads((essays/'download_manifest.json').read_text())
    assert len(manifest)==218 and all(r['ok'] for r in manifest)
    h=html2text.HTML2Text()
    h.ignore_images=True
    h.ignore_tables=True
    h.escape_all=True
    h.reference_links=False
    h.mark_code=False
    converted={}
    for r in manifest:
        path=essays/r['file']
        raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r['sha256']
        if path.suffix=='.html':
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                content=raw.decode('unicode_escape',errors='replace')
            converted[path.name]=h.handle(str(BeautifulSoup(content,'html.parser').find('font')))
        else:
            converted[path.name]=raw.decode('utf-8')
    # Same concatenation order as upstream: repo txt first, HTML second, sorted.
    names=sorted(n for n in converted if n.endswith('.txt'))+sorted(n for n in converted if n.endswith('.html'))
    (dest/'PaulGrahamEssays.json').write_text(json.dumps({'text':''.join(converted[n] for n in names)}))
    shutil.copyfile(root/'speckv-stage6-squad.json',dest/'squad.json')
    shutil.copyfile(root/'speckv-stage6-hotpotqa.json',dest/'hotpotqa.json')
    hotpot=json.loads((dest/'hotpotqa.json').read_text())
    assert len(hotpot)==7405 and all('context' in r and 'answer' in r for r in hotpot)
    with zipfile.ZipFile(root/'speckv-punkt-tab-cdn.zip') as z:
        z.extractall(root/'nltk_data/tokenizers')
    result={'essay_sources':manifest,'files':{n:dict(bytes=(dest/n).stat().st_size,
            sha256=hashlib.sha256((dest/n).read_bytes()).hexdigest())
            for n in ['PaulGrahamEssays.json','squad.json','hotpotqa.json']},
            'hotpot_source':'https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json',
            'squad_source':'https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json'}
    (root/'asset_manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['files']),flush=True)


if __name__=='__main__':
    main()
