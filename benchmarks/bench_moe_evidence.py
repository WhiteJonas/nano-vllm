"""Official HF MoE block vs native grouped dispatch vs naive expert scanning.

Random weights only; this does not evaluate pretrained model quality.
"""
import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock
from nanovllm.layers.moe import Qwen3MoeSparseMLP


def scan(module,x):
    probs=F.softmax(module.gate(x).float(),dim=-1)
    weights,ids=probs.topk(module.top_k,dim=-1)
    weights=(weights/weights.sum(-1,keepdim=True)).to(x.dtype)
    out=torch.zeros_like(x)
    for expert_id,expert in enumerate(module.experts):
        mask=ids==expert_id
        if not mask.any():
            continue
        tokens,slots=torch.where(mask)
        out.index_add_(0,tokens,expert(x[tokens])*weights[tokens,slots,None])
    return out+module.shared_expert(x)*torch.sigmoid(module.shared_expert_gate(x))


def timing(fn):
    for _ in range(3): fn()
    samples=[]
    for _ in range(10):
        torch.cuda.synchronize(); start=time.perf_counter()
        fn(); torch.cuda.synchronize()
        samples.append((time.perf_counter()-start)*1000)
    return dict(median_ms=statistics.median(samples),samples_ms=samples)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True)
    p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--intermediate',type=int,default=64)
    args=p.parse_args()
    torch.manual_seed(0); torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    for dtype in (torch.float32,torch.bfloat16):
        for experts,topk in ((8,2),(256,8)):
            cfg=Qwen3_5MoeTextConfig(hidden_size=args.hidden,num_experts=experts,
                num_experts_per_tok=topk,moe_intermediate_size=args.intermediate,
                shared_expert_intermediate_size=args.intermediate)
            hf=Qwen3_5MoeSparseMoeBlock(cfg).to('cuda',dtype).eval()
            for param in hf.parameters(): param.normal_(0,.02)
            native=Qwen3MoeSparseMLP(cfg).to('cuda',dtype).eval()
            native.gate.weight.copy_(hf.gate.weight)
            native.shared_expert_gate.weight.copy_(hf.shared_expert_gate.weight)
            native.shared_expert.gate_up_proj.weight.copy_(torch.cat([
                hf.shared_expert.gate_proj.weight,hf.shared_expert.up_proj.weight]))
            native.shared_expert.down_proj.weight.copy_(hf.shared_expert.down_proj.weight)
            for i,e in enumerate(native.experts):
                e.gate_up_proj.weight.copy_(hf.experts.gate_up_proj[i])
                e.down_proj.weight.copy_(hf.experts.down_proj[i])
            for tokens in (1,16,128):
                x=torch.randn(tokens,args.hidden,device='cuda',dtype=dtype)
                logits,hw,hi=hf.gate(x)
                nw,ni=F.softmax(native.gate(x).float(),dim=-1).topk(topk,dim=-1)
                nw=nw/nw.sum(-1,keepdim=True)
                counts=torch.bincount(ni.flatten(),minlength=experts)
                y=hf(x[None]).reshape_as(x); z=native(x); b=scan(native,x)
                atol=1e-6 if dtype==torch.float32 else (0.02 if args.hidden>=2048 else 2e-4)
                rtol=1e-4 if dtype==torch.float32 else .03
                close=torch.allclose(y,z,atol=atol,rtol=rtol)
                ids_equal=torch.equal(hi,ni)
                assert ids_equal and close and int(counts.sum())==tokens*topk
                assert torch.allclose(z,b,atol=atol,rtol=rtol)
                row=dict(dtype=str(dtype),experts=experts,top_k=topk,tokens=tokens,
                    active_experts=int((counts>0).sum()),assignment_count=int(counts.sum()),
                    expert_counts=counts.tolist(),router_ids_equal=ids_equal,
                    router_weight_max_diff=(hw.float()-nw).abs().max().item(),
                    max_abs_diff=(y.float()-z.float()).abs().max().item(),
                    mean_abs_diff=(y.float()-z.float()).abs().mean().item(),
                    grouped_scan_max_diff=(z.float()-b.float()).abs().max().item(),
                    allclose=close,atol=atol,rtol=rtol,
                    grouped=timing(lambda:native(x)),naive_scan=timing(lambda:scan(native,x)),
                    hf=timing(lambda:hf(x[None])))
                row['scan_speedup']=row['naive_scan']['median_ms']/row['grouped']['median_ms']
                rows.append(row); print(json.dumps(row),flush=True)
            del hf,native; torch.cuda.empty_cache()
    source=Path(__file__).resolve().parents[1]/'nanovllm/layers/moe.py'
    result=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,seed=0,
        hidden_size=args.hidden,expert_intermediate_size=args.intermediate,warmup=3,iterations=10,
        scope='Random official MoE blocks; no pretrained MoE weights; dimensions recorded explicitly',
        timing='Synchronized wall clock includes Python dispatch and GPU-to-CPU synchronization',
        source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (Path(__file__),source)},
        results=rows)
    Path(args.out).write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__': main()
