"""Flash, dense attention with fresh/reused mask, and SDPA on identical inputs."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from nanovllm.layers.flash_attention import flash_attn_prefill
from benchmarks.bench_flash_naive import measure


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    torch.manual_seed(0);torch.backends.cuda.matmul.allow_tf32=False;results=[]
    for h,d in ((16,128),(24,256)):
        for n in (512,2048,8192,16384):
            q,k,v=[torch.randn(n,h,d,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
            cu=torch.tensor([0,n],device='cuda')
            def flash():return flash_attn_prefill(q,k,v,cu,cu,d**-.5)
            def dense(mask=None):
                scores=(q.transpose(0,1) @ k.transpose(0,1).transpose(-1,-2))*d**-.5
                if mask is None: mask=torch.triu(torch.ones(n,n,device='cuda',dtype=torch.bool),1)
                scores=scores.masked_fill(mask,float('-inf'))
                return (torch.softmax(scores,dim=-1) @ v.transpose(0,1)).transpose(0,1)
            def sdpa():return F.scaled_dot_product_attention(q.transpose(0,1)[None],k.transpose(0,1)[None],v.transpose(0,1)[None],is_causal=True)[0].transpose(0,1)
            row=dict(heads=h,head_dim=d,length=n,flash=measure(flash,10),naive_fresh_mask=measure(dense,10),sdpa_auto=measure(sdpa,10))
            mask=torch.triu(torch.ones(n,n,device='cuda',dtype=torch.bool),1)
            row['naive_reused_mask']=measure(lambda:dense(mask),10)
            del mask
            if n<=2048:
                from torch.nn.attention import SDPBackend,sdpa_kernel
                with sdpa_kernel(SDPBackend.MATH):
                    reference=F.scaled_dot_product_attention(q.transpose(0,1)[None].float(),k.transpose(0,1)[None].float(),v.transpose(0,1)[None].float(),is_causal=True)[0].transpose(0,1)
                row['fp32_reference_error']={}
                for name,fn in (('flash',flash),('naive',dense),('sdpa_auto',sdpa)):
                    delta=(fn().float()-reference).abs()
                    row['fp32_reference_error'][name]=dict(max_abs_diff=delta.max().item(),mean_abs_diff=delta.mean().item())
                del reference,delta
            for name in ('naive_fresh_mask','naive_reused_mask','sdpa_auto'):
                row[name+'_over_flash']=row[name]['median_ms']/row['flash']['median_ms'] if row[name]['status']=='ok' else None
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                sdpa();torch.cuda.synchronize()
            row['sdpa_operators']=[e.key for e in prof.key_averages() if 'scaled_dot' in e.key]
            results.append(row);print(json.dumps(row),flush=True)
            del q,k,v,cu;torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,warmup=3,iterations=10,
        scope='Standalone bf16 single sequence causal prefill; same inputs; SDPA backend automatic and not assumed',
        memory='Reused mask is resident and included in total peak; incremental peak excludes it and inputs',
        reference='FP32 MATH SDPA on same bf16 inputs cast to fp32, lengths 512/2048 only',results=results),indent=2),encoding='utf-8')


if __name__=='__main__':main()
