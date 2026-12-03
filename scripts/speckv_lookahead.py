"""Stage 2: generate and save exact draft IDs, without target scoring/compression."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from speckv_preflight import validate_tokenizers


def synthetic_long_prompt(tokenizer, length):
    """Fill only the user context; retain the full target chat template and task.

    This is a synthetic length test, not a quality benchmark. Segment tokenization
    is intentional: these exact IDs are the input for both models in later steps.
    """
    marker = "<<<CONTEXT_INSERTION_POINT>>>"
    text = "Reference notes:\n" + marker + "\nList the integers from 1 to 200, one per line. Do not stop early."
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    prefix, suffix = rendered.split(marker)
    start = tokenizer.encode(prefix, add_special_tokens=False)
    end = tokenizer.encode(suffix, add_special_tokens=False)
    count = length - len(start) - len(end)
    if count <= 0:
        raise ValueError("Long prompt budget is too small for its chat template")
    unit = tokenizer.encode("The library opens at nine and closes at six.\n", add_special_tokens=False)
    context = (unit * ((count + len(unit) - 1) // len(unit)))[:count]
    return start + context + end


def run(config, report):
    import torch
    from nanovllm import LLM
    from nanovllm.compression import DraftLookaheadGenerator

    report["tokenizers"], tokenizer = validate_tokenizers(
        config["target_model"], config["draft_model"], [config["lookahead"]["short_prompt"]],
    )
    runtime = dict(config["runtime"])
    runtime.pop("cuda_visible_devices")
    runtime["dtype"] = getattr(torch, runtime["dtype"])
    target_config = json.loads((Path(config["target_model"]) / "config.json").read_text())
    target_limit = min(runtime["max_model_len"], target_config["max_position_embeddings"])
    short_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": config["lookahead"]["short_prompt"]}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
    )
    long_ids = synthetic_long_prompt(tokenizer, config["lookahead"]["long_prompt_tokens"])
    limit = config["lookahead"]["lookahead_tokens"]
    cases = [("short_eos", short_ids, limit), ("long_4096", long_ids, limit),
             ("short_repeat", short_ids, limit), ("one_token", short_ids, 1),
             ("disabled", short_ids, 0)]
    report.update(target_weights_loaded=False, compression_enabled=False, cases=[])
    print(f"Loading draft: {config['draft_model']}", flush=True)
    start = time.perf_counter()
    engine = LLM(config["draft_model"], **runtime)
    torch.cuda.synchronize()
    report["draft_load_seconds"] = time.perf_counter() - start
    generator = DraftLookaheadGenerator(engine, target_max_model_len=target_limit)

    def check_logits(_module, _args, output):
        if not torch.isfinite(output).all().item():
            raise RuntimeError("Non-finite draft logits")

    handle = engine.model_runner.model.lm_head.register_forward_hook(check_logits)
    try:
        torch.cuda.reset_peak_memory_stats()
        for name, ids, requested in cases:
            original = list(ids)
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = generator.generate(ids, requested)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if ids != original:
                raise RuntimeError("Caller prompt was mutated")
            item = {
                "name": name, **asdict(result), "prompt_tokens": len(ids),
                "actual_tokens": result.actual_tokens,
                "target_input_ids": result.target_input_ids,
                "prompt_text": tokenizer.decode(ids, skip_special_tokens=False),
                "draft_text": tokenizer.decode(result.draft_token_ids, skip_special_tokens=True),
                "elapsed_seconds_with_finite_checks": elapsed,
                "all_logits_finite": True if requested else None,
                "free_blocks_after": len(engine.block_manager.free_block_ids),
                "used_blocks_after": len(engine.block_manager.used_block_ids),
            }
            report["cases"].append(item)
            print(f"{name}: P={len(ids)}, L={result.actual_tokens}/{requested}, "
                  f"stop={result.stop_reason}, free_pages={item['free_blocks_after']}, "
                  f"text={item['draft_text']!r}", flush=True)
        first, long_case, repeat, one, disabled = report["cases"]
        if first["draft_token_ids"] != repeat["draft_token_ids"]:
            raise RuntimeError("Repeated greedy request differs after the long request")
        if first["stop_reason"] != "eos":
            raise RuntimeError("Short real-model case did not exercise EOS stopping")
        if long_case["actual_tokens"] != limit or long_case["stop_reason"] != "length":
            raise RuntimeError("Long real-model case did not exercise the lookahead length cap")
        if one["actual_tokens"] != 1 or disabled["actual_tokens"] != 0:
            raise RuntimeError("Real-model boundary checks failed")
        report["repeated_greedy_ids_equal"] = True
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    finally:
        handle.remove()
        engine.exit()
        del generator, engine
        gc.collect()
        torch.cuda.empty_cache()
    report["allocated_bytes_after_cleanup"] = torch.cuda.memory_allocated()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    for key, expected in (("temperature", 0.0), ("ignore_eos", False), ("enable_thinking", False)):
        if config["lookahead"][key] != expected:
            raise ValueError(f"Stage 2 requires {key}={expected!r}")
    os.environ["CUDA_VISIBLE_DEVICES"] = config["runtime"]["cuda_visible_devices"]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    report = {
        "status": "running", "config": config,
        "scope": "draft token handoff only; no target scoring, KV compression or speedup claim",
        "source_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for directory in ("nanovllm", "scripts", "tests", "configs")
            for p in sorted((ROOT / directory).rglob("*"))
            if p.is_file() and p.suffix in (".py", ".json")
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        run(config, report)
        report["status"] = "passed"
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"Report: {args.output} ({report['status']})", flush=True)


if __name__ == "__main__":
    main()
