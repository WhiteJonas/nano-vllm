"""Standalone causal attention: identical inputs, Flash vs explicit dense baseline."""
import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from nanovllm.layers.flash_attention import flash_attn_prefill


def measure(fn, iterations):
    try:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(iterations):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize()
            times.append(a.elapsed_time(b))
        peak = torch.cuda.max_memory_allocated()
        return dict(status="ok", median_ms=statistics.median(times), samples_ms=times,
                    peak_allocated_mib=peak / 2**20,
                    incremental_peak_mib=(peak-baseline) / 2**20)
    except torch.OutOfMemoryError as error:
        message = str(error)
        torch.cuda.empty_cache()
        return dict(status="oom", error=message)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--iterations", type=int, default=10)
    args = p.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for h, d, lengths in ((16,128,[1024,2048,4096,8192,16384,32768]),
                          (24,256,[2048,4096,8192,16384,32768,65536])):
        for n in lengths:
            q, k, v = [torch.randn(n,h,d,device="cuda",dtype=torch.bfloat16) for _ in range(3)]
            cu = torch.tensor([0,n],device="cuda")
            def flash():
                return flash_attn_prefill(q,k,v,cu,cu,d**-.5,causal=True)
            def naive():
                qi,ki,vi = [x.transpose(0,1) for x in (q,k,v)]
                scores = (qi @ ki.transpose(-1,-2)) * d**-.5
                mask = torch.triu(torch.ones(n,n,device="cuda",dtype=torch.bool),1)
                scores = scores.masked_fill(mask,float("-inf"))
                return (torch.softmax(scores,dim=-1) @ vi).transpose(0,1)
            f, b = measure(flash,args.iterations), measure(naive,args.iterations)
            row = dict(heads=h,head_dim=d,length=n,flash=f,naive=b)
            if f["status"]==b["status"]=="ok":
                row["speedup"] = b["median_ms"]/f["median_ms"]
                row["peak_memory_ratio"] = b["peak_allocated_mib"]/f["peak_allocated_mib"]
                # Separate correctness pass so retained outputs do not bias peak measurement.
                x,y = flash(),naive()
                diff = (x.float()-y.float()).abs()
                row["max_abs_diff"] = diff.max().item()
                row["mean_abs_diff"] = diff.mean().item()
                del x,y,diff
            rows.append(row)
            print(json.dumps(row),flush=True)
            del q,k,v,cu
            torch.cuda.empty_cache()
    kernel = Path(__file__).resolve().parents[1]/"nanovllm/layers/flash_attention.py"
    result = dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,dtype="bf16",
                  seed=0,warmup=3,iterations=args.iterations,
                  timing="CUDA events, median; input creation and Triton compilation excluded",
                  memory="allocated peak includes inputs; incremental peak excludes resident inputs",
                  scope="single-sequence standalone prefill; no full model loaded",
                  source_sha256={str(f.name):hashlib.sha256(f.read_bytes()).hexdigest()
                                 for f in (Path(__file__),kernel)},results=rows)
    Path(args.out).write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
