"""Stage 3 GPU validation: target importance only, no KV compaction or decode.

Reuses exact IDs from stage 2. Saves all scores/indices in safetensors. Checks
unchanged target logits, page/hook cleanup, pinned upstream scores/top-k on two
real layers, and an L=0 ablation (not a model-quality or speed benchmark).
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from speckv_preflight import validate_tokenizers


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upstream_reference(q, k, prompt_tokens, cfg):
    """Execute only the inspected, pinned compress_kv function, with score capture.

    AST extraction avoids importing the old transformers/MInference integrations.
    The function body is unchanged apart from observing its pooled scores.
    """
    import torch
    import torch.nn.functional as F
    path = ROOT / "tests/fixtures/speckv_reference/util.py"
    source = ast.parse(path.read_text())
    fn = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "compress_kv")
    capture_at = next(i for i,n in enumerate(fn.body) if isinstance(n, ast.Assign)
                      and any(isinstance(t,ast.Name) and t.id == "indices" for t in n.targets))
    fn.body.insert(capture_at, ast.parse("capture(attention_scores)").body[0])
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    captured = []
    scope = {"torch":torch, "F":F, "math":math, "Tensor":torch.Tensor, "Literal":Literal,
             "repeat_kv":lambda x,n:x.repeat_interleave(n,dim=1),
             "capture":lambda scores:captured.append(scores.squeeze(0).cpu())}
    exec(compile(module,str(path),"exec"),scope)
    lookahead = q.shape[0] - prompt_tokens
    _keys, _values, indices = scope["compress_kv"](
        k.transpose(0,1).unsqueeze(0),q.transpose(0,1).unsqueeze(0),
        torch.zeros_like(k).transpose(0,1).unsqueeze(0),
        window_size=cfg.window_size+lookahead+1,
        max_capacity_prompt=cfg.max_capacity_prompt+lookahead+1,
        prefill_vertical_size=cfg.max_capacity_prompt-cfg.window_size,
        reduction_type=cfg.reduction_type,pool_type=cfg.pool_type,kernel_size=cfg.kernel_size,
    )
    return captured[0],indices.squeeze(0).cpu()


def save_result(result, name, directory):
    import torch
    from safetensors.torch import save_file
    tensors = {"last_input_logits":result.last_input_logits.contiguous()}
    summaries = []
    for index, layer in enumerate(result.layers):
        keep = layer.keep_prompt_indices
        if (keep >= result.prompt_tokens-1).any() or (keep < 0).any():
            raise RuntimeError("Kept index includes last prompt token/draft or is negative")
        if keep.shape[1] > 1 and not (keep[:,1:] > keep[:,:-1]).all():
            raise RuntimeError("Keep indices are not unique/chronological")
        for field in ("scores","selected_history_indices","keep_prompt_indices"):
            tensors[f"layer_{index:02d}.{field}"] = getattr(layer,field).contiguous()
        summaries.append({"layer":index,"scores_shape":list(layer.scores.shape),
                          "keep_shape":list(keep.shape),"query_start":layer.query_start,
                          "query_count":layer.query_count,"bypassed":layer.bypassed,
                          "score_min":layer.scores.min().item() if layer.scores.numel() else None,
                          "score_max":layer.scores.max().item() if layer.scores.numel() else None})
    path = directory / (name+".safetensors")
    save_file(tensors,str(path),metadata={"scope":"importance only; no compressed KV",
                                        "prompt_tokens":str(result.prompt_tokens),
                                        "lookahead_tokens":str(result.lookahead_tokens)})
    return {"file":path.name,"sha256":file_hash(path),"bytes":path.stat().st_size,
            "layers":summaries,"all_scores_finite":all(torch.isfinite(r.scores).all().item() for r in result.layers)}


def run(config, report, directory):
    import torch
    from nanovllm import LLM
    from nanovllm.compression.importance import ImportanceConfig
    from nanovllm.compression.target_scorer import TargetImportanceScorer

    source_path = ROOT / config["input_report"]
    source = json.loads(source_path.read_text())
    if source["status"] != "passed":
        raise ValueError("Stage 2 did not pass")
    for role in ("target_model","draft_model"):
        if source["config"][role] != config[role]:
            raise ValueError("Stage 2 model pair differs")
    report["input_report_sha256"] = file_hash(source_path)
    report["tokenizers"], _tokenizer = validate_tokenizers(config["target_model"],config["draft_model"],["2 + 3"])
    if report["tokenizers"]["target_backend_sha256"] != source["tokenizers"]["target_backend_sha256"]:
        raise ValueError("Stage 2 tokenizer changed")
    cases = {c["name"]:c for c in source["cases"]}
    for case in cases.values():
        if (case["target_input_ids"] != case["prompt_token_ids"]+case["draft_token_ids"]
                or case["actual_tokens"] != len(case["draft_token_ids"])
                or case["prompt_tokens"] != len(case["prompt_token_ids"])):
            raise ValueError("Invalid token handoff in stage 2 report")
    runtime = dict(config["runtime"])
    runtime.pop("cuda_visible_devices")
    runtime["dtype"] = getattr(torch,runtime["dtype"])
    cfg = ImportanceConfig(**config["importance"])
    report["environment"] = {"hostname":platform.node(),"python":sys.version,
                              "gpu":torch.cuda.get_device_name(0),
                              "packages":{p:importlib.metadata.version(p) for p in ("torch","transformers","safetensors")}}
    report["upstream_reference_sha256"] = file_hash(ROOT / "tests/fixtures/speckv_reference/util.py")
    print(f"Loading target: {config['target_model']}",flush=True)
    start = time.perf_counter()
    engine = LLM(config["target_model"],**runtime)
    torch.cuda.synchronize()
    report["target_load_seconds"] = time.perf_counter()-start
    scorer = TargetImportanceScorer(engine,cfg)
    attentions = [layer.self_attn.attn for layer in engine.model_runner.model.model.layers]
    initial_hooks = [len(a._forward_pre_hooks) for a in attentions]
    report["cases"] = {}
    try:
        torch.cuda.reset_peak_memory_stats()
        case = cases["long_4096"]
        p, d = case["prompt_token_ids"],case["draft_token_ids"]
        baseline = scorer.prefill_logits(p+d)
        references = {}
        handles = []
        for index in (0,len(attentions)-1):
            def observe(_module,args,index=index):
                references[index] = upstream_reference(args[0],args[1],len(p),cfg)
            handles.append(attentions[index].register_forward_pre_hook(observe))
        try:
            start = time.perf_counter()
            long_result = scorer.score(p,d)
            torch.cuda.synchronize()
            report["scoring_seconds_with_reference_checks"] = time.perf_counter()-start
        finally:
            for h in handles:
                h.remove()
        torch.testing.assert_close(long_result.last_input_logits,baseline,rtol=0,atol=0)
        report["unchanged_prefill_logits_exact"] = True
        report["upstream_checks"] = []
        for index,(scores,indices) in references.items():
            ours = long_result.layers[index]
            torch.testing.assert_close(ours.scores,scores,rtol=0,atol=0)
            # Ties can select different token positions, but selected score multisets must agree.
            our_values = scores.gather(1,ours.selected_history_indices).sort().values
            ref_values = scores.gather(1,indices).sort().values
            torch.testing.assert_close(our_values,ref_values,rtol=0,atol=0)
            report["upstream_checks"].append({"layer":index,"pooled_scores_exact":True,"selected_score_multiset_exact":True})
        report["cases"]["long_4096"] = save_result(long_result,"long_4096",directory)
        print(f"Long input: P={len(p)}, L={len(d)}, layers={len(long_result.layers)}, "
              f"scores={list(long_result.layers[0].scores.shape)}, keep={list(long_result.layers[0].keep_prompt_indices.shape)}",flush=True)
        no_draft = scorer.score(p,[])
        report["cases"]["long_no_lookahead"] = save_result(no_draft,"long_no_lookahead",directory)
        overlap = []
        for a,b in zip(long_result.layers,no_draft.layers):
            for x,y in zip(a.selected_history_indices,b.selected_history_indices):
                overlap.append(len(set(x.tolist()) & set(y.tolist()))/len(x))
        report["ablation"] = {"historical_selection_overlap_mean":sum(overlap)/len(overlap),
                               "heads_with_changed_selection":sum(v<1 for v in overlap),
                               "total_layer_heads":len(overlap),"quality_claim":False}
        short = cases["short_eos"]
        short_result = scorer.score(short["prompt_token_ids"],short["draft_token_ids"])
        if not all(r.bypassed for r in short_result.layers):
            raise RuntimeError("Small prompt must bypass selection")
        report["cases"]["short_eos"] = save_result(short_result,"short_eos",directory)
        if [len(a._forward_pre_hooks) for a in attentions] != initial_hooks:
            raise RuntimeError("Scoring hooks leaked")
        report["hooks_removed"] = True
        report["free_blocks_after"] = len(engine.block_manager.free_block_ids)
        report["used_blocks_after"] = len(engine.block_manager.used_block_ids)
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        print("PASS: exact baseline logits, exact upstream scores/top-k values, small-prompt bypass, page/hook cleanup",flush=True)
    finally:
        engine.exit()
        attentions.clear()
        del scorer,engine
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    os.environ["CUDA_VISIBLE_DEVICES"] = config["runtime"]["cuda_visible_devices"]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args.output_dir.mkdir(parents=True,exist_ok=True)
    report = {"status":"running","config":config,"compression_enabled":False,
              "source_sha256":{str(p.relative_to(ROOT)):file_hash(p)
                               for folder in ("nanovllm","scripts","tests","configs")
                               for p in sorted((ROOT/folder).rglob("*"))
                               if p.is_file() and p.suffix in (".py",".json")}}
    try:
        run(config,report,args.output_dir)
        report["status"] = "passed"
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        (args.output_dir/"stage3_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
        print(f"Stage 3: {report['status']}",flush=True)


if __name__ == "__main__":
    main()
