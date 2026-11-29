"""Deterministic synthetic retrieval cases, not an established quality benchmark."""

import random
import re
import string


def grade_codes(text, expected):
    found = re.findall(r"(?<!\d)\d{8}(?!\d)", text)
    return {"parsed_codes":found,"exact_codes":found==expected,
            "answer_coverage":sum(code in found for code in expected)/len(expected)}


def retrieval_case(tokenizer, *, length, depth, count, seed):
    rng = random.Random(seed)
    records, names, codes = [], set(), set()
    while len(records) < 130:
        name = "".join(rng.choices(string.ascii_uppercase,k=6))
        code = str(rng.randrange(10000000,100000000))
        if name in names or code in codes:
            continue
        records.append((name,code))
        names.add(name)
        codes.add(code)
    targets = records[:count]
    marker = "<<<INSERT_RECORDS>>>"
    question = ("\nReturn the access codes for these record IDs in this order: "
                +", ".join(n for n,_ in targets)+". Output only the eight-digit codes, separated by commas.")
    rendered = tokenizer.apply_chat_template(
        [{"role":"user","content":"Records map IDs to access codes. Use only these records.\n"+marker+question}],
        tokenize=False,add_generation_prompt=True,enable_thinking=False)
    prefix,suffix = rendered.split(marker)
    encode = lambda s:tokenizer.encode(s,add_special_tokens=False)
    begin,end = encode(prefix),encode(suffix)
    needles = [encode(f"\nRecord {name}: access code {code}.\n") for name,code in targets]
    filler = encode("".join(f"\nRecord {name}: access code {code}.\n" for name,code in records[count:]))
    filler_length = length-len(begin)-len(end)-sum(map(len,needles))
    if filler_length < 1:
        raise ValueError("Requested input length is too short")
    filler = (filler*((filler_length+len(filler)-1)//len(filler)))[:filler_length]
    depths = [depth] if count==1 else [depth,0.65 if depth==0.5 else 1-depth]
    insertions = sorted((int(d*filler_length),i) for i,d in enumerate(depths))
    ids,spans,cursor = list(begin),[],0
    for offset,index in insertions:
        ids.extend(filler[cursor:offset])
        start = len(ids)
        ids.extend(needles[index])
        spans.append({"answer_index":index,"start":start,"end":len(ids),"depth":start/length})
        cursor = offset
    ids.extend(filler[cursor:])
    ids.extend(end)
    assert len(ids)==length
    for span in spans:
        assert ids[span["start"]:span["end"]]==needles[span["answer_index"]]
    expected = [code for _,code in targets]
    assert all(code not in suffix for code in expected)
    return {"id":f"retrieve_{length}_{depth:g}_{count}","prompt_token_ids":ids,
            "prompt_tokens":length,"task":"single" if count==1 else "multi",
            "requested_depth":depth,"seed":seed,"targets":targets,
            "expected_codes":expected,"needle_spans":spans,
            "prompt_text":tokenizer.decode(ids,skip_special_tokens=False)}
