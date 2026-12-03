"""Stage 1 only: inspect a Qwen3 pair and smoke-test uncompressed nano-vllm.

No KV compression or draft lookahead is executed here. The two engines stay
resident together during smoke tests to check the intended single-GPU budget.
This is a functional check, not a throughput benchmark or an HF alignment test.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def model_metadata(model_path):
    path = Path(model_path)
    cfg = json.loads((path / "config.json").read_text())
    if cfg.get("model_type") != "qwen3":
        raise ValueError(f"Stage 1 requires dense Qwen3: {path}")
    index = path / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        weights = [path / name for name in names]
    else:
        weights = sorted(path.glob("*.safetensors"))
    if not weights or any(not p.is_file() or p.stat().st_size == 0 for p in weights):
        raise ValueError(f"Missing/empty weight shards: {path}")
    return {
        "path": str(path),
        "config_sha256": hashlib.sha256((path / "config.json").read_bytes()).hexdigest(),
        "config": {k: cfg.get(k) for k in (
            "model_type", "hidden_size", "num_hidden_layers", "vocab_size",
            "num_attention_heads", "num_key_value_heads", "head_dim",
            "max_position_embeddings",
        )},
        "weight_files": [{"name": p.name, "bytes": p.stat().st_size} for p in weights],
        "weight_bytes": sum(p.stat().st_size for p in weights),
        "weight_validation": "required shards exist and are nonempty; no full weight hash",
    }


def validate_tokenizers(target_path, draft_path, prompts):
    from transformers import AutoTokenizer

    target = AutoTokenizer.from_pretrained(target_path, local_files_only=True)
    draft = AutoTokenizer.from_pretrained(draft_path, local_files_only=True)
    checks = {
        "full_vocab_equal": target.get_vocab() == draft.get_vocab(),
        "special_token_ids_equal": all(
            getattr(target, k) == getattr(draft, k)
            for k in ("bos_token_id", "eos_token_id", "pad_token_id", "all_special_ids")
        ),
        "sample_encodings_equal": all(target.encode(p) == draft.encode(p) for p in prompts),
    }
    # Compare the actual tokenizer pipeline, excluding mutable padding/truncation.
    backends = [json.loads(t.backend_tokenizer.to_str()) for t in (target, draft)]
    for backend in backends:
        backend.pop("padding", None)
        backend.pop("truncation", None)
    checks["backend_pipeline_equal"] = backends[0] == backends[1]
    details = {
        **checks,
        "target_vocab_sha256": digest(target.get_vocab()),
        "draft_vocab_sha256": digest(draft.get_vocab()),
        "target_backend_sha256": digest(backends[0]),
        "draft_backend_sha256": digest(backends[1]),
        "chat_template_equal": target.chat_template == draft.chat_template,
        "prompt_template": "target chat template, enable_thinking=False, shared token IDs",
        "vocab_entries": len(target),
        "eos_token_id": target.eos_token_id,
    }
    if not all(checks.values()):
        raise ValueError(f"Tokenizer compatibility failed: {details}")
    return details, target


def smoke(config, tokenizer, report):
    import torch
    from nanovllm import LLM, SamplingParams

    runtime = dict(config["runtime"])
    runtime.pop("cuda_visible_devices")
    runtime["dtype"] = getattr(torch, runtime["dtype"])
    smoke_cfg = config["smoke"]
    encoded = [tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True,
        add_generation_prompt=True, enable_thinking=smoke_cfg["enable_thinking"],
        return_dict=False,
    ) for text in smoke_cfg["prompts"]]
    longest = max(map(len, encoded)) + smoke_cfg["max_new_tokens"]
    if longest > min(runtime["max_model_len"], runtime["block_size"] * runtime["num_kvcache_blocks"]):
        raise ValueError("Smoke request exceeds reserved context capacity")

    torch.cuda.reset_peak_memory_stats()
    engines = []
    engine = None
    report["smoke"] = {"compression_enabled": False, "roles": {}}
    try:
        for role in ("target", "draft"):
            print(f"Loading {role}: {config[role + '_model']}", flush=True)
            start = time.perf_counter()
            engine = LLM(config[role + "_model"], **runtime)
            engines.append((role, engine))
            torch.cuda.synchronize()
            report["smoke"]["roles"][role] = {
                "load_seconds": time.perf_counter() - start,
                "kv_pool_bytes": engine.model_runner.kv_cache.numel() * engine.model_runner.kv_cache.element_size(),
                "outputs": [],
            }
        report["smoke"]["both_models_resident_bytes"] = torch.cuda.memory_allocated()
        for role, engine in engines:
            def check_logits(_module, _args, output):
                if not torch.isfinite(output).all().item():
                    raise ValueError(f"Non-finite logits in {role}")

            handle = engine.model_runner.model.lm_head.register_forward_hook(check_logits)
            try:
                for text, ids in zip(smoke_cfg["prompts"], encoded):
                    params = SamplingParams(
                        temperature=smoke_cfg["temperature"],
                        # This engine's max_tokens means prompt + completion.
                        max_tokens=len(ids) + smoke_cfg["max_new_tokens"],
                        ignore_eos=smoke_cfg["ignore_eos"],
                    )
                    out = engine.generate([ids], params)[0]
                    generated = out["token_ids"][len(ids):]
                    if not generated or len(generated) > smoke_cfg["max_new_tokens"]:
                        raise ValueError("Invalid generated token count")
                    free = len(engine.block_manager.free_block_ids)
                    if free != runtime["num_kvcache_blocks"] or engine.block_manager.used_block_ids:
                        raise ValueError("KV blocks leaked after request completion")
                    result = {
                        "prompt": text, "prompt_tokens": len(ids),
                        "generated_token_ids": generated,
                        "generated_text": tokenizer.decode(generated, skip_special_tokens=True),
                        "all_logits_finite": True, "free_blocks_after": free,
                    }
                    report["smoke"]["roles"][role]["outputs"].append(result)
                    print(f"{role}: {result['generated_text']!r}", flush=True)
            finally:
                handle.remove()
        report["smoke"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["smoke"]["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    finally:
        for _, engine in engines:
            engine.exit()
        engine = None
        engines.clear()
        gc.collect()
        torch.cuda.empty_cache()
    report["smoke"]["allocated_bytes_after_cleanup"] = torch.cuda.memory_allocated()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Load both models and generate short outputs")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    os.environ["CUDA_VISIBLE_DEVICES"] = config["runtime"]["cuda_visible_devices"]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    report = {"status": "running", "stage": config["stage"], "config": config}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        report["environment"] = {
            "hostname": platform.node(), "python": sys.version,
            "packages": {p: importlib.metadata.version(p) for p in (
                "torch", "transformers", "safetensors", "numpy", "xxhash",
            )},
            "cuda_runtime": torch.version.cuda,
            "torch_num_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
            "nvidia_smi": subprocess.check_output([
                "nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader",
            ], text=True).strip(),
        }
        report["source_sha256"] = {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "nanovllm").rglob("*.py"))
        }
        report["preflight_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        report["models"] = {role: model_metadata(config[role + "_model"]) for role in ("target", "draft")}
        report["tokenizers"], tokenizer = validate_tokenizers(
            config["target_model"], config["draft_model"], config["smoke"]["prompts"],
        )
        print("Model metadata and tokenizer compatibility: PASS", flush=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        if args.smoke:
            smoke(config, tokenizer, report)
        report["status"] = "passed"
        report["checks_run"] = "metadata_and_uncompressed_smoke" if args.smoke else "metadata_only"
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"Report: {args.output} ({report['status']})", flush=True)


if __name__ == "__main__":
    main()
