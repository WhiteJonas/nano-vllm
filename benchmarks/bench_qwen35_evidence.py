"""Real-weight teacher-forcing alignment and isolated GDN prefill comparison.

Run HF and nano in separate processes; compare saved logits afterwards.
The length-controlled inputs repeat text and are not a natural traffic dataset.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import platform
import re
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def cases(tok, lengths):
    prompts = [
        "Explain KV cache and continuous batching in a language model inference engine. ",
        "\u8bf7\u89e3\u91ca\u7ebf\u6027\u6ce8\u610f\u529b\u4e0e\u5168\u6ce8\u610f\u529b\u7684\u72b6\u6001\u5b58\u50a8\u5dee\u5f02\u3002",
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n",
    ]
    continuation = tok.encode(" The answer is based on the previous context.", add_special_tokens=False)[:8]
    rows = []
    for i, prompt in enumerate(prompts):
        unit = tok.encode(prompt, add_special_tokens=False)
        for length in lengths:
            ids = (unit * ((length + len(unit) - 1) // len(unit)))[:length]
            rows.append(dict(case=f"topic{i}_T{length}", input_ids=ids, continuation=continuation))
    return rows


def metadata(args):
    return dict(arguments=vars(args).copy(), torch=torch.__version__, python=platform.python_version(),
                gpu=torch.cuda.get_device_name(), input_kind="repeated_text_length_controlled",
                timing="synchronized wall time; model load excluded")


def layer_capture(model, enabled):
    captures, hooks = {}, []
    if enabled:
        for name, module in model.named_modules():
            match = re.search(r"(?:^|\.)layers\.(\d+)$", name)
            if not match: continue
            index = match.group(1)
            def hook(module, inputs, output, index=index):
                value = output[0] if isinstance(output, tuple) else output
                value = value[0,-1] if value.ndim == 3 else value[-1]
                captures.setdefault(index, []).append(value.detach().float().cpu())
            hooks.append(module.register_forward_hook(hook))
        assert hooks, "No decoder layers found"
        print("CAPTURE_LAYER_COUNT",len(hooks),flush=True)
    return captures, hooks


@torch.inference_mode()
def reference(args, rows):
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=args.torch_dtype).to("cuda", args.torch_dtype).eval()
    print("HF_ACTUAL_PARAMETER_DTYPES", sorted({str(p.dtype) for p in model.parameters()}), flush=True)
    captures, hooks = layer_capture(model,args.capture_layers)
    saved = []
    for row in rows:
        captures.clear()
        ids = torch.tensor([row["input_ids"]], device="cuda")
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        print("HF_ACTUAL_LOGITS_DTYPE", str(out.logits.dtype), flush=True)
        logits = [out.logits[0, -1].float().cpu()]
        cache = out.past_key_values
        for token in row["continuation"]:
            out = model(input_ids=torch.tensor([[token]], device="cuda"),
                        past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            logits.append(out.logits[0, -1].float().cpu())
        saved.append({**row, "logits": torch.stack(logits),
                      "layers": {i:torch.stack(v) for i,v in captures.items()}})
        del out, cache
        print("HF_DONE", row["case"], flush=True)
    return saved


def make_runner(args, max_length):
    from nanovllm.config import Config
    from nanovllm.engine.model_runner import ModelRunner
    return ModelRunner(Config(args.model, dtype=args.torch_dtype, max_num_seqs=1,
                              max_linear_state_seqs=1, num_kvcache_blocks=32,
                              max_model_len=max_length + 64, enable_prefix_cache=False))


@torch.inference_mode()
def gdn_layer(args, rows):
    """Same real layer weights and inputs; vary q/k normalization and scan algorithm."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
    from nanovllm.utils.context import set_context, reset_context
    import nanovllm.layers.gated_deltanet as gdn
    runner = make_runner(args, max(args.lengths))
    layer = runner.model.model.layers[0]
    native_layer = layer.linear_attn
    hf_layer = Qwen3_5GatedDeltaNet(runner.config.hf_config, layer_idx=0).to("cuda", args.torch_dtype).eval()
    hf_layer.load_state_dict(native_layer.state_dict(), strict=True)
    captures = {}
    def capture(name):
        def hook(module, inputs):
            captures[name] = inputs[0].reshape(-1, native_layer.v_head_dim).float().clone()
        return hook
    hooks = [hf_layer.norm.register_forward_pre_hook(capture("hf_core")),
             native_layer.norm.register_forward_pre_hook(capture("native_core"))]
    old_normalize, old_chunk = gdn._qk_l2norm, gdn.GDN_USE_CHUNK
    def legacy_normalize(x, eps=1e-6):
        return torch.nn.functional.normalize(x, p=2, dim=-1, eps=eps)
    def errors(x, y):
        diff = (x.float()-y.float()).abs()
        return dict(max_abs_diff=diff.max().item(), mean_abs_diff=diff.mean().item(),
                    relative_l2=(torch.linalg.vector_norm(diff.double()) / torch.linalg.vector_norm(y.double()).clamp_min(1e-12)).item())
    results = []
    try:
        row_id = runner.state_pool.acquire(12345)
        for row in rows[:len(args.lengths)]:
            ids = torch.tensor(row["input_ids"],device="cuda")
            hidden = layer.input_layernorm(runner.model.model.embed_tokens(ids))
            reference = hf_layer(hidden[None])[0]
            for normalization in ("legacy_clamp", "hf_formula"):
                gdn._qk_l2norm = legacy_normalize if normalization == "legacy_clamp" else old_normalize
                for use_chunk in (True, False):
                    gdn.GDN_USE_CHUNK = use_chunk
                    set_context(is_prefill=True, cu_seqlens_q=torch.tensor([0,len(ids)],device="cuda"),
                                linear_state=runner.linear_state, seq_state_ids=torch.tensor([row_id],device="cuda"))
                    output = native_layer(torch.arange(len(ids),device="cuda"),hidden)
                    result = dict(case=row["case"], normalization=normalization, chunk=use_chunk,
                                  output=errors(output,reference), core=errors(captures["native_core"],captures["hf_core"]))
                    results.append(result)
                    print("GDN_LAYER_RESULT",json.dumps(result),flush=True)
    finally:
        gdn._qk_l2norm, gdn.GDN_USE_CHUNK = old_normalize, old_chunk
        for hook in hooks: hook.remove()
        reset_context()
        runner.exit()
    return results


@torch.inference_mode()
def native(args, rows):
    from nanovllm.engine.sequence import Sequence
    from nanovllm.engine.block_manager import BlockManager
    from nanovllm.sampling_params import SamplingParams
    import nanovllm.layers.gated_deltanet as gdn
    if args.disable_chunk:
        gdn.GDN_USE_CHUNK = False
    runner = make_runner(args, max(args.lengths))
    blocks = BlockManager(32, runner.block_size, False)
    captures, hooks = layer_capture(runner.model,args.capture_layers)
    saved = []
    try:
        for row in rows:
            captures.clear()
            seq = Sequence(row["input_ids"], SamplingParams(temperature=0.0))
            blocks.allocate(seq)
            logits, _ = runner.run_model([seq], True)
            positions = [logits[0].float().cpu()]
            for token in row["continuation"]:
                seq.append_token(token)
                assert blocks.can_append(seq)
                blocks.may_append(seq)
                logits, _ = runner.run_model([seq], False)
                positions.append(logits[0].float().cpu())
            saved.append({**row, "logits": torch.stack(positions),
                          "layers": {i:torch.stack(v) for i,v in captures.items()}})
            blocks.deallocate(seq)
            runner.state_pool.release(seq.seq_id)
            print("NANO_DONE", row["case"], flush=True)
    finally:
        runner.exit()
    return saved


@torch.inference_mode()
def chunk(args, rows):
    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams
    import nanovllm.layers.gated_deltanet as gdn
    runner = make_runner(args, max(args.lengths))
    results = []
    try:
        # One topic per length: algorithm comparison, not a quality benchmark.
        for row in rows[:len(args.lengths)]:
            seq = Sequence(row["input_ids"], SamplingParams(temperature=0.0))
            seq.block_table = list(range((len(seq) + runner.block_size - 1) // runner.block_size))
            row_id = runner.state_pool.acquire(seq.seq_id)
            timings, outputs, peaks = {}, {}, {}
            for enabled in (True, False):
                gdn.GDN_USE_CHUNK = enabled
                samples = []
                for rep in range(args.repeats + 1):
                    for buffers in runner.linear_state.values():
                        for buf in buffers.values(): buf[row_id].zero_()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    output, _ = runner.run_model([seq], True)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    if rep: samples.append(elapsed)
                key = "chunk" if enabled else "recurrent"
                timings[key] = samples
                peaks[key] = torch.cuda.max_memory_allocated()
                outputs[key] = output[0].float().cpu()
            from statistics import median
            diff = (outputs["chunk"] - outputs["recurrent"]).abs()
            result = dict(case=row["case"], seconds=timings, peak_allocated_bytes=peaks,
                          speedup=median(timings["recurrent"])/median(timings["chunk"]),
                          max_abs_diff=diff.max().item(), mean_abs_diff=diff.mean().item(),
                          top1_equal=outputs["chunk"].argmax().item()==outputs["recurrent"].argmax().item())
            results.append(result)
            runner.state_pool.release(seq.seq_id)
            print("CHUNK_RESULT", json.dumps(result), flush=True)
    finally:
        gdn.GDN_USE_CHUNK = True
        runner.exit()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["hf", "nano", "chunk", "compare", "gdn_layer"], required=True)
    parser.add_argument("--model", default="/path/to/workspace/models/Qwen3.5-4B")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--lengths", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--disable-chunk", action="store_true")
    parser.add_argument("--capture-layers", action="store_true")
    parser.add_argument("--strict-fp32", action="store_true", help="Disable TF32 in matmul and cuDNN for numerical diagnosis")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    if args.mode == "compare":
        ref = torch.load(outdir/f"hf_{args.dtype}.pt", weights_only=True)
        got = torch.load(outdir/f"nano_{args.dtype}.pt", weights_only=True)
        assert len(ref) == len(got)
        results = []
        for a, b in zip(ref, got):
            assert a["input_ids"] == b["input_ids"] and a["continuation"] == b["continuation"]
            x, y = a["logits"], b["logits"]
            diff = (x-y).abs()
            result = dict(case=a["case"], positions=x.shape[0], max_abs_diff=diff.max().item(),
                          mean_abs_diff=diff.mean().item(),
                          cosine_mean=torch.nn.functional.cosine_similarity(x.double(),y.double(),dim=-1).mean().item(),
                          top1_agreement=(x.argmax(-1)==y.argmax(-1)).float().mean().item(),
                          top1_reference=x.argmax(-1).tolist(), top1_native=y.argmax(-1).tolist(),
                          reference_top2_margin=(x.topk(2,dim=-1).values[:,0]-x.topk(2,dim=-1).values[:,1]).tolist(),
                          per_position_max=diff.amax(-1).tolist())
            results.append(result)
            if a.get("layers") and b.get("layers"):
                assert a["layers"].keys() == b["layers"].keys()
                result["layer_errors"] = {i:dict(max_abs_diff=(a["layers"][i]-b["layers"][i]).abs().max().item(),
                                                 prefill_max=(a["layers"][i][0]-b["layers"][i][0]).abs().max().item())
                                          for i in sorted(a["layers"],key=int)}
            print("ALIGN_RESULT", json.dumps(result), flush=True)
        (outdir/f"alignment_{args.dtype}.json").write_text(json.dumps(results,indent=2))
        return
    torch.manual_seed(0)
    if args.strict_fp32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    info = metadata(args)
    args.torch_dtype = dtype
    rows = cases(AutoTokenizer.from_pretrained(args.model), args.lengths)
    result = {"hf":reference, "nano":native, "chunk":chunk, "gdn_layer":gdn_layer}[args.mode](args, rows)
    if args.mode in ("chunk", "gdn_layer"):
        (outdir/f"{args.mode}_{args.dtype}.json").write_text(json.dumps(dict(metadata=info,results=result),indent=2))
    else:
        torch.save(result, outdir/f"{args.mode}_{args.dtype}.pt")
        (outdir/f"{args.mode}_{args.dtype}_metadata.json").write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
