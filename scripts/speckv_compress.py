"""Stage 4: validate live paged KV compaction and independent greedy decoding.

Reuses the exact draft IDs from stage 2. This is a functional experiment, not a
quality evaluation or speed benchmark. Model weights/KV pool remain allocated;
only per-request page occupancy shrinks. Reference checks deliberately add cost.
"""

import argparse
from dataclasses import asdict
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"tests"))
from speckv_preflight import validate_tokenizers


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(config, report, output):
    import torch
    from safetensors.torch import load_file, save_file
    from nanovllm import LLM, SamplingParams
    from nanovllm.compression.importance import ImportanceConfig
    from nanovllm.compression.paged_cache import StandaloneKVGenerator
    from test_paged_compression import selected_contiguous_kv, ContiguousOracle

    source_path = ROOT/config["input_report"]
    source = json.loads(source_path.read_text())
    if source["status"] != "passed" or any(source["config"][role] != config[role] for role in ("target_model","draft_model")):
        raise ValueError("Invalid stage 2 handoff/model pair")
    report["input_report_sha256"] = sha(source_path)
    report["tokenizers"],tokenizer = validate_tokenizers(config["target_model"],config["draft_model"],["2 + 3"])
    if report["tokenizers"]["target_backend_sha256"] != source["tokenizers"]["target_backend_sha256"]:
        raise ValueError("Tokenizer changed since draft generation")
    cases = {c["name"]:c for c in source["cases"]}
    for c in cases.values():
        if c["target_input_ids"] != c["prompt_token_ids"]+c["draft_token_ids"] or c["actual_tokens"] != len(c["draft_token_ids"]):
            raise ValueError("Invalid draft token handoff")
    previous_path = ROOT/"results/speckv-stage3-20261106/long_4096.safetensors"
    previous = load_file(str(previous_path))
    report["stage3_indices_artifact_sha256"] = sha(previous_path)
    runtime = dict(config["runtime"])
    runtime.pop("cuda_visible_devices")
    runtime["dtype"] = getattr(torch,runtime["dtype"])
    report["environment"] = {"hostname":platform.node(),"python":sys.version,
                              "gpu":torch.cuda.get_device_name(0),
                              "packages":{p:importlib.metadata.version(p) for p in ("torch","transformers","safetensors")}}
    print(f"Loading target: {config['target_model']}",flush=True)
    start = time.perf_counter()
    engine = LLM(config["target_model"],**runtime)
    torch.cuda.synchronize()
    report["target_load_seconds"] = time.perf_counter()-start
    generator = StandaloneKVGenerator(engine,ImportanceConfig(**config["importance"]))
    try:
        short = cases["short_eos"]
        pshort = short["prompt_token_ids"]
        baseline = engine.generate([pshort],SamplingParams(temperature=0,max_tokens=len(pshort)+32))[0]["token_ids"][len(pshort):]
        short_result = generator.generate(pshort,short["draft_token_ids"],max_new_tokens=32)
        if list(short_result.token_ids) != baseline:
            raise RuntimeError("No-compression output differs from ordinary engine")
        report["short_bypass"] = {**asdict(short_result),"ordinary_engine_ids":baseline,
                                   "ordinary_engine_ids_equal":True,
                                   "text":tokenizer.decode(short_result.token_ids,skip_special_tokens=True)}
        # Force a wrapped/nontrivial page table before the long request.
        engine.block_manager.free_block_ids.rotate(17)
        long = cases["long_4096"]
        prompt,draft = long["prompt_token_ids"],long["draft_token_ids"]
        observed = {}
        def before_compaction(e,seq,keep):
            for index in range(keep.shape[0]):
                torch.testing.assert_close(keep[index],previous[f"layer_{index:02d}.keep_prompt_indices"],rtol=0,atol=0)
            observed["reference"] = selected_contiguous_kv(e,seq,keep)
            observed["original_block_table"] = list(seq.block_table)

        torch.cuda.reset_peak_memory_stats()
        max_new = config["generation"]["max_new_tokens"]
        reference_steps = config["generation"]["reference_decode_steps"]
        with generator.prepare(prompt,draft,before_compaction=before_compaction) as session:
            pool = engine.model_runner.kv_cache
            for layer in range(pool.shape[0]):
                for kind in range(2):
                    got = torch.cat([pool[layer,kind,b] for b in session.seq.block_table])[:session.cache_length]
                    torch.testing.assert_close(got,observed["reference"][layer][kind],rtol=0,atol=0)
            report["packing"] = {**session.stats,"all_layers_heads_kv_exact":True,
                                   "stage3_keep_indices_exact":True,
                                   "original_block_table":observed["original_block_table"],
                                   "compacted_block_table":list(session.seq.block_table)}
            bytes_per_token = pool.shape[0]*2*pool.shape[4]*pool.shape[5]*pool.element_size()
            report["memory_accounting"] = {
                "bytes_per_cached_token_all_layers":bytes_per_token,
                "original_prompt_kv_bytes":len(prompt)*bytes_per_token,
                "retained_history_kv_bytes":session.cache_length*bytes_per_token,
                "fixed_pool_bytes":pool.numel()*pool.element_size(),
                "pool_tensor_shrunk":False,
            }
            print(f"Packed: {session.stats['prefill_pages']} -> {session.stats['compacted_pages']} pages; "
                  f"released {session.stats['released_pages']}; retained={session.cache_length}",flush=True)
            oracle = ContiguousOracle(engine,observed.pop("reference"))
            generated,checks = [],[]
            token = prompt[-1]
            reason = "length"
            for step in range(max_new):
                if step < reference_steps:
                    expected = oracle.advance(token,len(prompt)-1+step)
                logits = session.advance(token)
                if step < reference_steps:
                    torch.testing.assert_close(logits,expected,rtol=0,atol=0)
                    checks.append({"step":step,"position":len(prompt)-1+step,
                                   "max_logit_absolute_error":(logits.float()-expected.float()).abs().max().item(),
                                   "greedy_id_equal":logits.argmax().item()==expected.argmax().item()})
                    if step == 0:
                        save_file({"paged_logits":logits.cpu().contiguous(),
                                   "contiguous_logits":expected.cpu().contiguous()},str(output/"first_decode_logits.safetensors"))
                if step == reference_steps-1:
                    oracle = None
                token = logits[0].argmax().item()
                generated.append(token)
                if token == engine.config.eos:
                    reason = "eos"
                    break
            if len(checks) != reference_steps:
                raise RuntimeError("Long case did not exercise all requested reference decode steps")
            for i,row in enumerate(session.trace):
                if row["position"] != len(prompt)-1+i or row["cache_write_index"] != session.stats["retained_tokens"]+i:
                    raise RuntimeError("Original positions and packed cache offsets diverged")
            report["long_generation"] = {
                "token_ids":generated,"text":tokenizer.decode(generated,skip_special_tokens=True),
                "actual_tokens":len(generated),"stop_reason":reason,"decode_trace":session.trace,
                "final_cached_tokens":session.cache_length,"final_live_pages":len(session.seq.block_table),
                "reference_checks":checks,"all_decode_logits_finite":True,
            }
            print(f"Decode: {len(generated)} tokens, stop={reason}, final pages={len(session.seq.block_table)}; "
                  f"{len(checks)} steps exactly match contiguous KV",flush=True)
        # Exercise the public generate entry again after the long session was released.
        repeated = generator.generate(prompt,draft,max_new_tokens=16)
        if list(repeated.token_ids) != generated[:16]:
            raise RuntimeError("Repeated compressed request changed its greedy prefix")
        report["repeated_compressed_prefix_equal"] = True
        after = generator.generate(pshort,short["draft_token_ids"],max_new_tokens=32)
        if after.token_ids != short_result.token_ids:
            raise RuntimeError("Short output changed after compressed sessions")
        report["short_after_long_equal"] = True
        report["free_pages_after"] = len(engine.block_manager.free_block_ids)
        report["used_pages_after"] = len(engine.block_manager.used_block_ids)
        if report["free_pages_after"] != runtime["num_kvcache_blocks"] or report["used_pages_after"]:
            raise RuntimeError("Leaked KV pages")
        report["hooks_removed"] = all(not layer.self_attn.attn._forward_pre_hooks for layer in engine.model_runner.model.model.layers)
        if not report["hooks_removed"]:
            raise RuntimeError("Leaked scoring hook")
        report["peak_allocated_bytes_with_reference"] = torch.cuda.max_memory_allocated()
        report["artifacts"] = {"first_decode_logits.safetensors":sha(output/"first_decode_logits.safetensors")}
        print("PASS: exact repacking, original positions, cross-page decode, EOS, repeat isolation and page cleanup",flush=True)
    finally:
        engine.exit()
        del generator,engine
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config["generation"]["temperature"] != 0 or config["generation"]["ignore_eos"]:
        raise ValueError("Stage 4 supports greedy decoding with EOS stopping")
    os.environ["CUDA_VISIBLE_DEVICES"] = config["runtime"]["cuda_visible_devices"]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args.output_dir.mkdir(parents=True,exist_ok=True)
    report = {"status":"running","config":config,"compression_enabled":True,
              "scope":"single request, saved draft IDs, one-time prompt compression; no quality/speed claim",
              "source_sha256":{str(p.relative_to(ROOT)):sha(p)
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
        (args.output_dir/"stage4_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
        print(f"Stage 4: {report['status']}",flush=True)


if __name__ == "__main__":
    main()
