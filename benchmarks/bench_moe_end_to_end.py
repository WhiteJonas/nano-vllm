"""Full tiny MoE generation ablation, identical random checkpoint and token inputs."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.layers.moe import Qwen3MoeSparseMLP
from nanovllm.sampling_params import SamplingParams
from benchmarks.bench_moe_evidence import scan


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--out',required=True)
    args=p.parse_args();torch.manual_seed(0)
    engine=LLMEngine(args.model,dtype=torch.float32,max_num_seqs=8,max_linear_state_seqs=8,
        num_kvcache_blocks=32,block_size=256,max_model_len=512,enable_prefix_cache=False)
    old=Qwen3MoeSparseMLP.forward; results=[]
    try:
        for batch in (1,8):
            for length in (16,128):
                rows=[[(10+i*17+j)%500+1 for j in range(length)] for i in range(batch)]
                params=[SamplingParams(temperature=0,max_tokens=length+64,ignore_eos=True) for _ in rows]
                cases={m:[] for m in ('grouped','scan')}
                for mode in cases:
                    Qwen3MoeSparseMLP.forward=old if mode=='grouped' else scan
                    engine.generate([rows[0]],SamplingParams(temperature=0,max_tokens=length+2,ignore_eos=True))
                    for repeat in range(3):
                        torch.cuda.synchronize();start=time.perf_counter()
                        outputs=engine.generate(rows,params);torch.cuda.synchronize()
                        seconds=time.perf_counter()-start
                        generated=[o['token_ids'][length:] for o in outputs]
                        assert all(len(x)==64 for x in generated)
                        assert not engine.model_runner.state_pool.seq_to_row
                        assert len(engine.block_manager.free_block_ids)==32
                        cases[mode].append(dict(seconds=seconds,throughput=batch*64/seconds,generated=generated))
                result=dict(batch=batch,input_length=length,new_tokens=64,results=cases,
                    outputs_equal=[a['generated']==b['generated'] for a,b in zip(cases['grouped'],cases['scan'])],
                    speedup=statistics.median(r['seconds'] for r in cases['scan'])/statistics.median(r['seconds'] for r in cases['grouped']))
                results.append(result);print(json.dumps(result),flush=True)
    finally:
        Qwen3MoeSparseMLP.forward=old;engine.exit()
    Path(args.out).write_text(json.dumps(dict(scope='Random-weight 4-layer 8-expert tiny MoE, fp32; no pretrained model quality',
        model=args.model,gpu=torch.cuda.get_device_name(),results=results),indent=2),encoding='utf-8')


if __name__=='__main__':main()
