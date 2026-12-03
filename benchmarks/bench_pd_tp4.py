"""Same-host prefill/decode execution on eight GPUs, with bounded handoff.

Launch with torchrun --standalone --nproc_per_node=8. Each rank is externally
launched. TP=4 (legacy default) uses one P and one D; TP=1 uses four P and
four D instances. TP=1 defaults to a shared Decode pool and 16 possible
P-to-D transfer groups. Legacy TP=4 keeps paired shard transfer. A CPU
broker handles shared-pool metadata; it never loads a model or transfers KV.

Modes: pd (pipeline), replicas (eight TP=1 or two TP=4 replicas), verify (also decode
on P after handoff and compare complete greedy outputs). Initial implementation:
dense Qwen3, full BF16 KV, short wait-window / single-request long chunks, greedy generation, no prefix
sharing/preemption. This does NOT yet integrate SpecKV or online serving.
"""
import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(default_tp_size=4):
    description = ('Four TP=1 prefill + four TP=1 decode instances on eight GPUs.'
                   if default_tp_size == 1 else __doc__)
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--client-concurrency', type=int, default=0, help='Closed-loop outstanding requests; 0 replays arrivals')
    parser.add_argument('--decode-scheduling', choices=['fcfs', 'sjf-aging'])
    parser.add_argument('--decode-max-wait', type=float, default=1.0)
    parser.add_argument('--decode-placement', choices=['load', 'predicted-shortest-queue', 'predicted-best-fit', 'round-robin'], default='load')
    parser.add_argument('--verify-kv', action='store_true', help='Expensive transfer/import integrity checks for validation only')
    parser.add_argument('--maps-head', type=Path, help='Qwen2.5 EGTP model directory; enables completion-based UAC')
    parser.add_argument('--prediction-timeout', type=float, default=1.0, help='Seconds after P completes to await prediction')
    parser.add_argument('--uac-alpha', type=float, default=0.1)
    parser.add_argument('--uac-window', type=int, default=500)
    parser.add_argument('--model', required=True)
    parser.add_argument('--cases', type=Path, required=True, help='JSONL: id, prompt_token_ids')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['pd', 'replicas', 'verify'], default='pd')
    parser.add_argument('--tp-size', type=int, choices=[1, 4], default=default_tp_size,
                        help='1: four P + four D instances; 4: one P + one D instance')
    parser.add_argument('--prefill-routing', choices=['length-split', 'round-robin'],
                        help='Default: length-split for TP=1, round-robin for TP=4')
    parser.add_argument('--decode-routing', choices=['shared', 'paired'],
                        help='Default: shared pool for TP=1; paired for legacy TP=4')
    parser.add_argument('--decode-batch-size', type=int, default=8,
                        help='Maximum active requests per shared D, independent of P batches')
    parser.add_argument('--short-threshold', type=int, default=256,
                        help='Short prompts have strictly fewer tokens; equality is long')
    parser.add_argument('--short-wait-window-ms', type=float, default=5.0)
    parser.add_argument('--short-wait-max-batch', type=int, default=8,
                        help='Queue depth that triggers an immediate batch attempt')
    parser.add_argument('--short-slo-ms', type=float, default=400.0,
                        help='Dispatch when oldest short request reaches this age since arrival')
    parser.add_argument('--short-batch-size', type=int, default=8,
                        help='Maximum admitted requests per short batch')
    parser.add_argument('--short-token-budget', type=int, default=2048,
                        help='Maximum prompt tokens per short batch')
    parser.add_argument('--long-chunk-size', type=int, default=2048,
                        help='New prompt tokens per long-P model step; one request per step')
    parser.add_argument('--batch-size', type=int, default=4 if default_tp_size == 1 else 8,
                        help='Requests per microbatch per instance')
    parser.add_argument('--output-tokens', type=int, default=256)
    parser.add_argument('--max-model-len', type=int, default=16384)
    parser.add_argument('--pool-pages', type=int, default=1024 if default_tp_size == 1 else 2048,
                        help='Page count per GPU; TP=1 stores all KV heads on each GPU')
    parser.add_argument('--block-size', type=int, default=64)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=1, help='Unmeasured local prefill/decode warmups per TP group')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--timeout', type=int, default=1800, help='Communication timeout seconds')
    parser.add_argument('--ignore-eos', action='store_true', help='Fixed-work throughput measurement')
    args = parser.parse_args()
    if args.decode_placement == 'predicted-best-fit':
        args.decode_placement = 'predicted-shortest-queue'
    if args.prefill_routing is None:
        args.prefill_routing = 'length-split' if args.tp_size == 1 else 'round-robin'
    if args.decode_routing is None:
        args.decode_routing = 'shared' if args.tp_size == 1 else 'paired'
    if args.decode_routing == 'shared' and args.tp_size != 1:
        parser.error('Shared Decode pool requires TP=1')
    shared_decode = args.decode_routing == 'shared' and args.mode != 'replicas'
    if args.client_concurrency < 0 or (args.client_concurrency and (not shared_decode or args.mode != 'pd')):
        parser.error('Closed-loop requires shared TP=1 PD mode and positive concurrency')
    if args.decode_scheduling is None:
        args.decode_scheduling = 'sjf-aging' if args.decode_placement == 'predicted-shortest-queue' else 'fcfs'
    if args.decode_scheduling == 'sjf-aging' and args.decode_placement != 'predicted-shortest-queue':
        parser.error('SJF requires predicted-shortest-queue routing')
    if not math.isfinite(args.decode_max_wait) or args.decode_max_wait < 0:
        parser.error('Invalid Decode waiting threshold')
    if args.decode_placement == 'predicted-shortest-queue' and not args.maps_head:
        parser.error('predicted-shortest-queue requires --maps-head')
    if args.maps_head and (not shared_decode or args.mode != 'pd'):
        parser.error('--maps-head requires shared TP=1 PD')
    if not math.isfinite(args.prediction_timeout) or args.prediction_timeout < 0:
        parser.error('Invalid prediction timeout')
    if not 0 < args.uac_alpha < 1 or args.uac_window < 1:
        parser.error('Invalid UAC parameters')
    if args.decode_batch_size < 1:
        parser.error('--decode-batch-size must be positive')
    if shared_decode and args.decode_batch_size < (args.short_batch_size if args.prefill_routing == 'length-split' else args.batch_size):
        parser.error('Shared D capacity must fit a complete P handoff batch')
    if args.short_threshold < 1:
        parser.error('--short-threshold must be positive')
    if args.long_chunk_size < 1:
        parser.error('--long-chunk-size must be positive')
    if not math.isfinite(args.short_slo_ms) or args.short_slo_ms < 0:
        parser.error('--short-slo-ms must be finite and nonnegative')
    if (not math.isfinite(args.short_wait_window_ms) or args.short_wait_window_ms < 0
            or min(args.short_wait_max_batch, args.short_batch_size, args.short_token_budget) < 1):
        parser.error('Invalid short waiting-window or batch budget')
    if args.prefill_routing == 'length-split' and args.tp_size != 1:
        parser.error('Length-split routing requires four TP=1 prefill instances')
    length_split = args.prefill_routing == 'length-split'
    threshold = args.short_threshold if length_split else None
    import torch
    import torch.distributed as dist
    from transformers import AutoTokenizer
    from nanovllm.config import Config
    from nanovllm.engine.model_runner import ModelRunner
    from nanovllm.engine.block_manager import BlockManager
    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams
    from nanovllm.utils.context import reset_context
    from nanovllm.pd.cache import page_count, reserve, export_pages, import_pages
    from nanovllm.compression.static_batch import gather_static_batch_kv
    import nanovllm.layers.attention as attention

    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != 8 or int(os.environ.get('LOCAL_WORLD_SIZE', '8')) != 8:
        raise ValueError('This entry requires exactly eight processes on one host')
    if args.batch_size < 1 or args.output_tokens < 1 or args.pool_pages < 1 or args.warmup < 0:
        raise ValueError('Invalid batch/output/pool/warmup setting')
    if args.device == 'cuda':
        torch.cuda.set_device(local_rank)
    timeout = timedelta(seconds=args.timeout)
    dist.init_process_group('gloo', timeout=timeout)
    backend = 'nccl' if args.device == 'cuda' else 'gloo'
    from nanovllm.pd.topology import (PDTopology, partition_batches, collect_outputs,
                                     build_batches, partition_length_batches, prompt_class,
                                     partition_short_requests, partition_long_requests)
    from nanovllm.pd.waiting import (ShortPrefillScheduler, iter_short_batches,
                                    arrival_offset, wait_for_arrivals)
    topology = PDTopology(args.tp_size)
    # Singleton groups preserve each launcher's CUDA device without creating
    # model-parallel collectives. Every process still owns a full TP=1 model.
    groups = [dist.new_group(ranks, backend='gloo' if args.tp_size == 1 else backend,
                             timeout=timeout) for ranks in topology.groups]
    input_group = dist.new_group([0, 1, 2, 3], backend='gloo', timeout=timeout)
    pairs = ([] if shared_decode else
             [dist.new_group([r, r + 4], backend=backend, timeout=timeout) for r in range(4)])
    group = groups[rank // args.tp_size]
    leader = topology.leader(rank)
    tp_rank = rank % args.tp_size
    pair = pairs[rank % 4] if pairs else None
    shared_pairs = {}
    if shared_decode:
        for p_rank in range(4):
            for d_rank in range(4, 8):
                shared_pairs[p_rank, d_rank] = dist.new_group([p_rank, d_rank], backend=backend, timeout=timeout)
    peer = rank + 4 if rank < 4 else rank - 4
    stage_instance = (rank % 4) // args.tp_size
    prefill_category = ('short' if stage_instance < 2 else 'long') if length_split and args.mode != 'replicas' else 'mixed'
    pool_category = 'shared' if shared_decode and rank >= 4 else prefill_category
    broker_manager = broker = None
    decode_steps = []

    def assigned_batches(chunks, instance):
        if length_split:
            return partition_length_batches(chunks, instance, args.short_threshold)
        return partition_batches(chunks, instance, topology.prefill_instances)

    def sync():
        if args.device == 'cuda':
            torch.cuda.synchronize()

    def broadcast(value):
        box = [value]
        dist.broadcast_object_list(box, src=leader, group=group)
        return box[0]

    try:
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=False)
        dist.barrier()
        if shared_decode:
            from nanovllm.pd.shared_decode import start_broker, connect_broker
            endpoint = [None]
            if rank == 0:
                authkey = os.urandom(32)
                broker_manager, broker = start_broker(args.pool_pages, args.decode_batch_size, authkey)
                broker.configure_placement(args.decode_placement)
                broker.configure_local_scheduling(args.decode_scheduling, args.decode_max_wait)
                if args.maps_head:
                    broker.configure_calibration(args.uac_alpha, args.uac_window)
                endpoint[0] = (broker_manager.address, authkey)
            dist.broadcast_object_list(endpoint, src=0)
            if rank != 0:
                broker_manager, broker = connect_broker(*endpoint[0])
        # Only the P leader reads the input stream. D learns requests from
        # handoff messages, not a second copy of the benchmark's input loop.
        cases = None
        startup = [None]
        if rank == 0:
            raw_cases = args.cases.read_bytes()
            cases = [json.loads(s) for s in raw_cases.splitlines()]
            if args.limit:
                cases = cases[:args.limit]
            if not cases or len({c['id'] for c in cases}) != len(cases):
                raise ValueError('Cases must be nonempty with unique IDs')
            for case in cases:
                arrival_offset(case)
            input_chunks = build_batches(cases, args.batch_size, threshold)
            warmup_chunks = []
            for instance in range(topology.prefill_instances):
                if length_split and instance < 2 and args.mode != 'replicas':
                    first_batch = partition_short_requests(cases, instance, args.short_threshold)[:1]
                elif length_split and args.mode != 'replicas':
                    first_batch = next(partition_long_requests(cases, instance, args.short_threshold),
                                       (None, None))[1]
                else:
                    first_batch = next(assigned_batches(input_chunks, instance), (None, None))[1]
                warmup_chunks.append(first_batch if args.warmup else None)
            startup[0] = dict(cases_sha256=hashlib.sha256(raw_cases).hexdigest(),
                              warmup_chunks=warmup_chunks,
                              shared_decode_warmup=cases[:1] if args.warmup else None,
                              replica_warmup=input_chunks[0] if args.warmup else None,
                              replica_cases=cases if args.mode == 'replicas' else None)
        dist.broadcast_object_list(startup, src=0)
        startup = startup[0]
        if args.mode == 'replicas':
            cases = startup['replica_cases']
        elif rank < 4:
            # Bootstrap routing only; no cross-instance forward synchronization.
            box = [cases]
            dist.broadcast_object_list(box, src=0, group=input_group)
            cases = box[0]
        else:
            cases = []
        chunks = build_batches(cases, args.batch_size, threshold)
        warmup_chunk = (startup['replica_warmup'] if args.mode == 'replicas'
                        else startup['shared_decode_warmup'] if shared_decode and rank >= 4
                        else startup['warmup_chunks'][stage_instance])
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        cfg = Config(model=args.model, tensor_parallel_size=args.tp_size, device=args.device,
                     dtype=torch.float32 if args.device == 'cpu' else torch.bfloat16,
                     block_size=args.block_size, num_kvcache_blocks=args.pool_pages,
                     max_model_len=args.max_model_len,
                     max_num_batched_tokens=max(args.batch_size * args.max_model_len, args.short_token_budget),
                     max_num_seqs=max(args.batch_size, args.short_batch_size, args.decode_batch_size), enable_prefix_cache=False,
                     eos=tokenizer.eos_token_id)
        if cfg.hf_config.model_type not in ('qwen2', 'qwen3') or cfg.hf_config.num_key_value_heads % args.tp_size:
            raise ValueError('Only dense Qwen2/Qwen3 with KV heads divisible by TP size is supported')
        def validate_chunk(chunk, for_decode=False):
            is_short = length_split and chunk and all(
                len(c['prompt_token_ids']) < args.short_threshold for c in chunk)
            max_batch = ((args.short_batch_size if is_short else 1)
                         if length_split and args.mode != 'replicas' else args.batch_size)
            if for_decode and shared_decode:
                max_batch = args.decode_batch_size
            if not chunk or len(chunk) > max_batch:
                raise ValueError('Invalid microbatch size')
            lengths = [len(c['prompt_token_ids']) for c in chunk]
            if not for_decode and is_short and args.mode != 'replicas' and sum(lengths) > args.short_token_budget:
                raise ValueError('Short request batch exceeds prompt-token budget')
            if any(n < 1 or n + args.output_tokens > cfg.max_model_len for n in lengths):
                raise ValueError('Prompt plus output exceeds model positions')
            if any(any(not isinstance(t, int) or t < 0 or t >= cfg.hf_config.vocab_size for t in c['prompt_token_ids']) for c in chunk):
                raise ValueError('Invalid input token IDs')
            if sum(page_count(n + args.output_tokens - 1, args.block_size) for n in lengths) > args.pool_pages:
                raise ValueError('A microbatch cannot fit its full generation; reduce batch size')
        for chunk in chunks:
            if length_split and args.mode != 'replicas':
                # Short requests batch dynamically; long P admits one request.
                # Neither uses the replica-mode static batch capacity here.
                for case in chunk:
                    validate_chunk([case])
            else:
                validate_chunk(chunk)
        if warmup_chunk:
            validate_chunk(warmup_chunk, for_decode=shared_decode and rank >= 4)
        Sequence.block_size = args.block_size
        runner = ModelRunner(cfg, rank=tp_rank, process_group=group)
        manager = BlockManager(args.pool_pages, args.block_size, False)
        (args.output / f'ready-rank-{rank}.json').write_text(json.dumps(dict(
            global_rank=rank, pid=os.getpid(), tensor_parallel_size=runner.world_size,
            model_local_rank=runner.rank, cuda_device=torch.cuda.current_device() if args.device == 'cuda' else None,
            model_parameters=sum(p.numel() for p in runner.model.parameters()),
            kv_shape=list(runner.kv_cache.shape),
            allocated_bytes=torch.cuda.memory_allocated() if args.device == 'cuda' else None), indent=2))
        print(f'[PD] rank={rank} TP={runner.world_size} model loaded on {runner.device}', flush=True)
        records = []
        short_scheduler = None
        if rank < 2 and length_split and args.mode != 'replicas':
            short_scheduler = ShortPrefillScheduler(
                max_requests=args.short_batch_size, max_tokens=args.short_token_budget,
                block_size=args.block_size, output_tokens=args.output_tokens,
                threshold=args.short_threshold, wait_ms=args.short_wait_window_ms,
                target_depth=args.short_wait_max_batch, slo_ms=args.short_slo_ms)

        def make_sequences(chunk, decode=False):
            seqs = []
            try:
                for case in chunk:
                    seq = Sequence(case['prompt_token_ids'], SamplingParams(0, args.output_tokens, args.ignore_eos))
                    seqs.append(seq)
                    reserve(manager, seq, page_count(len(seq) + (args.output_tokens - 1 if decode else 0), args.block_size))
                return seqs
            except BaseException:
                for seq in seqs:
                    manager.deallocate(seq)
                raise

        pools, predicted_lengths = {}, {}
        if args.maps_head:
            if cfg.hf_config.model_type != 'qwen2' or cfg.hf_config.hidden_size != 3584:
                raise ValueError('Supplied head requires Qwen2.5-7B-Instruct; verify weights and template revision')
            if rank < 4:
                from nanovllm.prediction.entropy_pool import EntropyPool, TrainedEntropyPredictor
                predictor = TrainedEntropyPredictor(args.maps_head, 'cpu')
                from nanovllm.prediction.async_head import AsyncHead, await_prediction
                async_predictor = AsyncHead(predictor.predict)
                def collect_feature(seq, hidden, start, end, lm_head):
                    if start == 0:
                        pools[seq.seq_id] = EntropyPool()
                    pool = pools[seq.seq_id]
                    if pool.tokens != start:
                        raise ValueError('Missing or repeated prefill features')
                    pool.update(hidden, lm_head)
                    if end == seq.num_prompt_tokens:
                        predicted_lengths[seq.seq_id] = async_predictor.submit(pool.feature().cpu())
                        del pools[seq.seq_id]
                runner.prefill_feature_callback = collect_feature

        def forward(seqs, prefill):
            try:
                logits, _ = runner.run_model(seqs, prefill)
                finite = torch.isfinite(logits).all().to(torch.int32)
                if args.tp_size > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN, group=group)
                if not finite.item():
                    raise RuntimeError('Nonfinite logits')
                tokens = logits.argmax(-1)
                if args.tp_size > 1:
                    dist.broadcast(tokens, src=leader, group=group)
                return tokens.tolist()
            finally:
                reset_context()

        def forward_long(seq):
            steps = []
            logits = None
            while seq.num_cached_tokens < seq.num_prompt_tokens:
                begin = seq.num_cached_tokens
                end = min(begin + args.long_chunk_size, seq.num_prompt_tokens)
                sync()
                tick = time.perf_counter()
                logits = runner.run_prefill_chunk(seq, end)
                sync()
                steps.append(dict(start=begin, end=end, query_tokens=end - begin,
                                  context_tokens=end, seconds=time.perf_counter() - tick))
            if logits is None or not torch.isfinite(logits).all().item():
                raise RuntimeError('Missing or nonfinite final chunk logits')
            return logits.argmax(-1).tolist(), steps

        def decode(seqs, first, first_ready=None):
            outputs = [[t] for t in first]
            completed = [time.perf_counter() if first_ready is None else first_ready] * len(first)
            for seq, token in zip(seqs, first):
                seq.append_token(token)
            active = [i for i, token in enumerate(first) if args.ignore_eos or token != cfg.eos]
            step_seconds = []
            for _ in range(args.output_tokens - 1):
                if not active:
                    break
                # Decode capacity is fully reserved; no eviction or re-prefill.
                sync()
                tick = time.perf_counter()
                tokens = forward([seqs[i] for i in active], False)
                sync()
                step_seconds.append(time.perf_counter() - tick)
                emitted = time.perf_counter()
                remaining = []
                for i, token in zip(active, tokens):
                    seqs[i].append_token(token)
                    outputs[i].append(token)
                    completed[i] = emitted
                    if args.ignore_eos or token != cfg.eos:
                        remaining.append(i)
                active = remaining
            return outputs, step_seconds, completed

        def free(seqs):
            sync()
            for seq in seqs:
                manager.deallocate(seq)
            if manager.used_block_ids or len(manager.free_block_ids) != args.pool_pages:
                raise RuntimeError('Page leak after PD microbatch')

        def receive_control():
            box = [None]
            if tp_rank == 0:
                dist.recv_object_list(box, src=peer)
            return broadcast(box[0])

        def send_control(message):
            if tp_rank == 0:
                dist.send_object_list([message], dst=peer)

        handoff_count = 0

        def prefill_batch(index, routed):
            nonlocal handoff_count
            batch_id, chunk = routed
            wait_for_arrivals(chunk, began)
            validate_chunk(chunk)
            if length_split and any(prompt_class(len(c['prompt_token_ids']), args.short_threshold)
                                    != pool_category for c in chunk):
                raise RuntimeError('Request routed to the wrong prefill pool')
            start = time.perf_counter()
            seqs = make_sequences(chunk, decode=args.mode == 'verify')
            try:
                if pool_category == 'long':
                    first, prefill_steps = forward_long(seqs[0])
                else:
                    first, prefill_steps = forward(seqs, True), None
                sync()
                prefill_first_ready = time.perf_counter()
                calibration = None
                if args.maps_head:
                    deadline = time.perf_counter() + args.prediction_timeout
                    calibration, prediction_status = [], []
                    for case, seq in zip(chunk, seqs):
                        prediction, state = await_prediction(predicted_lengths.pop(seq.seq_id), deadline)
                        prediction_status.append(state)
                        if state == 'ready':
                            calibration.extend(broker.calibrate([case['id']], [prediction], args.output_tokens))
                        else:
                            broker.prediction_fallback(case['id'])
                            calibration.append(None)
                header = dict(kind='batch', index=index, batch_id=batch_id,
                              prompt_class=pool_category,
                              prefill_instance=leader // args.tp_size,
                              decode_instance=leader // args.tp_size,
                              case_ids=[c['id'] for c in chunk], first=first,
                              prompt_lengths=[len(c['prompt_token_ids']) for c in chunk],
                              start=start, first_ready=prefill_first_ready,
                              arrival_times=[began + arrival_offset(c) for c in chunk])
                if calibration is not None:
                    header['prediction_status'] = prediction_status
                    header['length_calibration'] = calibration
                    header['predicted_kv_pages'] = [None if e is None else page_count(len(c['prompt_token_ids']) + e['upper'] - 1, args.block_size) for c, e in zip(chunk, calibration)]
                if prefill_steps is not None:
                    header['prefill_chunks'] = prefill_steps
                    header['long_chunk_size'] = args.long_chunk_size
                if short_scheduler is not None:
                    header['short_dispatch'] = dict(short_scheduler.last_dispatch)
                packed = export_pages(runner.kv_cache, seqs)
                sync()
                header.update(shape=list(packed.shape), dtype=str(packed.dtype),
                              bytes_per_rank=packed.numel() * packed.element_size())
                if args.verify_kv:
                    header['kv_sha256'] = hashlib.sha256(packed.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                send_start = time.perf_counter()
                # Self-contained handoff: D never indexes the input dataset.
                message = dict(header, requests=[dict(id=c['id'], prompt_token_ids=c['prompt_token_ids'])
                                                  for c in chunk])
                if shared_decode:
                    if args.decode_placement in ('predicted-shortest-queue', 'round-robin'):
                        # Keep P batching; route each request independently after P.
                        transfers = []
                        for i, seq in enumerate(seqs):
                            tensor = export_pages(runner.kv_cache, [seq])
                            msg = dict(message)
                            for key in ('case_ids', 'first', 'prompt_lengths', 'arrival_times',
                                        'requests', 'length_calibration', 'predicted_kv_pages', 'prediction_status'):
                                if key in message:
                                    msg[key] = [message[key][i]]
                            msg.update(index=handoff_count + i, shape=list(tensor.shape),
                                       bytes_per_rank=tensor.numel() * tensor.element_size())
                            if args.verify_kv:
                                msg['kv_sha256'] = hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                            transfers.append((msg, tensor))
                    else:
                        transfers = [(message, packed)]
                    destinations, pending_transfers = [], {}
                    for msg, tensor in transfers:
                        required = sum(page_count(n + args.output_tokens - 1, args.block_size)
                                       for n in msg['prompt_lengths'])
                        ticket = broker.submit(rank, msg, required)
                        pending_transfers[ticket] = (msg, tensor)
                    # D may select a later short request before an earlier long
                    # one. Send whichever ticket has been admitted, avoiding a
                    # P-send/D-receive ordering deadlock under SJF.
                    while pending_transfers:
                        ticket, target = broker.wait_any_assignment(list(pending_transfers), args.timeout)
                        msg, tensor = pending_transfers.pop(ticket)
                        dist.send(tensor, dst=target, group=shared_pairs[rank, target])
                        broker.wait_imported(ticket, args.timeout)
                        handoff_count += 1
                        destinations.append(dict(case_ids=msg['case_ids'], decoder=target - 4, ticket=ticket))
                    header['handoffs'] = destinations
                    del transfers
                else:
                    send_control(message)
                    if receive_control() != ('ready', index):
                        raise RuntimeError('Decode did not admit the expected batch')
                    dist.send(packed, dst=peer, group=pair)
                    if receive_control() != ('imported', index):
                        raise RuntimeError('Missing all-rank import acknowledgment')
                sync()
                header['handoff_seconds_including_backpressure'] = time.perf_counter() - send_start
                del packed
                if args.mode == 'verify':
                    generated, steps, completion_times = decode(seqs, first)
                    header.update(token_ids=generated, decode_step_seconds=steps)
                if tp_rank == 0:
                    records.append(header)
                    if index % 10 == 0:
                        print(f"[PD progress] rank={rank} prefill_batch={index} elapsed={time.perf_counter()-began:.2f}s", flush=True)
            finally:
                free(seqs)

        def finish_prefill(message):
            if shared_decode:
                broker.producer_done(rank, handoff_count)
                return
            send_control(message)
            if receive_control() != dict(kind='drained', batches=message['batches']):
                raise RuntimeError('Decode did not drain all submitted batches')

        def decode_batch(header):
            # Requests, positions and initial tokens all come from the P message.
            chunk = header['requests']
            index = header['index']
            validate_chunk(chunk)
            if length_split and (header['prompt_class'] != pool_category or any(
                    prompt_class(len(c['prompt_token_ids']), args.short_threshold) != pool_category
                    for c in chunk)):
                raise RuntimeError('Handoff request does not match the paired prefill pool')
            if header['case_ids'] != [c['id'] for c in chunk]:
                raise RuntimeError('Request metadata mismatch')
            if header['prompt_lengths'] != [len(c['prompt_token_ids']) for c in chunk]:
                raise RuntimeError('Prompt metadata mismatch')
            first = header['first']
            if len(first) != len(chunk) or any(not isinstance(t, int) or t < 0 or
                                               t >= cfg.hf_config.vocab_size for t in first):
                raise ValueError('Invalid first tokens in PD handoff')
            expected = list(runner.kv_cache.shape)
            expected[2] = sum(page_count(n, args.block_size) for n in header['prompt_lengths'])
            if header['shape'] != expected or header['dtype'] != str(runner.dtype):
                raise RuntimeError('Incompatible P/D KV layout')
            seqs = make_sequences(chunk, decode=True)
            try:
                packed = torch.empty(expected, dtype=runner.dtype, device=runner.device)
                dist.barrier(group=group)
                send_control(('ready', index))
                transfer_start = time.perf_counter()
                dist.recv(packed, src=peer, group=pair)
                import_pages(runner.kv_cache, seqs, packed)
                sync()
                if args.verify_kv:
                    digest = hashlib.sha256(packed.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                    if digest != header['kv_sha256']:
                        raise RuntimeError('KV transport checksum mismatch')
                    exported = export_pages(runner.kv_cache, seqs)
                    if not torch.equal(exported.view(torch.uint8), packed.view(torch.uint8)):
                        raise RuntimeError('Imported KV differs from transmitted bytes')
                    header['kv_integrity_verified'] = True
                    del exported
                del packed
                dist.barrier(group=group)
                imported = time.perf_counter()
                send_control(('imported', index))
                generated, steps, completion_times = decode(seqs, first, first_ready=imported)
                sync()
                if tp_rank == 0:
                    report = {k: v for k, v in header.items() if k != 'requests'}
                    report.update(token_ids=generated, decode_step_seconds=steps,
                                  consumer_first_ready=imported, completion_times=completion_times,
                                  receive_and_import_seconds=imported - transfer_start,
                                  completion_seconds_from_prefill_start=time.perf_counter() - header['start'])
                    records.append(report)
                    if index % 10 == 0:
                        print(f"[PD progress] rank={rank} decode_batch={index} elapsed={time.perf_counter()-began:.2f}s", flush=True)
            finally:
                free(seqs)

        def receive_shared(item):
            header = item['header']
            chunk = header['requests']
            validate_chunk(chunk, for_decode=True)
            if header['case_ids'] != [c['id'] for c in chunk]:
                raise RuntimeError('Shared handoff request IDs mismatch')
            if header['prompt_lengths'] != [len(c['prompt_token_ids']) for c in chunk]:
                raise RuntimeError('Shared handoff prompt lengths mismatch')
            first = header['first']
            if len(first) != len(chunk) or any(not isinstance(t, int) or not 0 <= t < cfg.hf_config.vocab_size for t in first):
                raise ValueError('Invalid shared handoff first tokens')
            expected = list(runner.kv_cache.shape)
            expected[2] = sum(page_count(n, args.block_size) for n in header['prompt_lengths'])
            if header['shape'] != expected or header['dtype'] != str(runner.dtype):
                raise RuntimeError('Incompatible shared KV layout')
            required = sum(page_count(len(c['prompt_token_ids']) + args.output_tokens - 1,
                                      args.block_size) for c in chunk)
            if item['pages'] != required or item['decoder'] != rank:
                raise RuntimeError('Invalid shared admission reservation')
            seqs = make_sequences(chunk, decode=True)
            try:
                packed = torch.empty(expected, dtype=runner.dtype, device=runner.device)
                transfer_start = time.perf_counter()
                source = item['producer']
                dist.recv(packed, src=source, group=shared_pairs[source, rank])
                import_pages(runner.kv_cache, seqs, packed)
                sync()
                if args.verify_kv:
                    digest = hashlib.sha256(packed.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                    if digest != header['kv_sha256']:
                        raise RuntimeError('KV transport checksum mismatch')
                    exported = export_pages(runner.kv_cache, seqs)
                    if not torch.equal(exported.view(torch.uint8), packed.view(torch.uint8)):
                        raise RuntimeError('Imported KV differs from transmitted bytes')
                    header['kv_integrity_verified'] = True
                    del exported
                del packed
                imported = time.perf_counter()
                report = {k: v for k, v in header.items() if k != 'requests'}
                report.update(decode_instance=rank - 4, handoff_ticket=item['ticket'],
                              consumer_first_ready=imported,
                              receive_and_import_seconds=imported-transfer_start)
                return seqs, report
            except BaseException:
                for seq in seqs:
                    manager.deallocate(seq)
                raise

        def run_replica_loop():
            # Same eight GPUs: eight TP=1 or two TP=4 ordinary replicas.
            for index, chunk in partition_batches(chunks, rank // args.tp_size,
                                                  topology.total_instances):
                wait_for_arrivals(chunk, began)
                start = time.perf_counter()
                seqs = make_sequences(chunk, decode=True)
                try:
                    first = forward(seqs, True)
                    sync()
                    first_ready = time.perf_counter()
                    generated, steps, completion_times = decode(seqs, first, first_ready=first_ready)
                    if tp_rank == 0:
                        records.append(dict(index=index, case_ids=[c['id'] for c in chunk],
                                            first=first, start=start, first_ready=first_ready,
                                            consumer_first_ready=first_ready, completion_times=completion_times,
                                            arrival_times=[began + arrival_offset(c) for c in chunk],
                                            prompt_lengths=[len(c['prompt_token_ids']) for c in chunk],
                                            token_ids=generated, decode_step_seconds=steps))
                finally:
                    free(seqs)

        from nanovllm.pd.loops import run_prefill_loop, run_decode_loop
        with torch.inference_mode(), patch.object(attention, 'gather_kv_for_decode', gather_static_batch_kv):
            for _ in range(args.warmup if warmup_chunk else 0):
                seqs = make_sequences(warmup_chunk, decode=True)
                try:
                    first = forward_long(seqs[0])[0] if pool_category == 'long' else forward(seqs, True)
                    decode(seqs, first)
                finally:
                    free(seqs)
            dist.barrier()
            sync()
            pools.clear()
            predicted_lengths.clear()
            epoch_box = [time.perf_counter() if rank == 0 else None]
            dist.broadcast_object_list(epoch_box, src=0)
            began = epoch_box[0]
            if args.client_concurrency:
                if rank == 0:
                    broker.configure_client(cases, args.client_concurrency, args.prefill_routing, args.short_threshold, began)
                dist.barrier()
            if args.mode == 'replicas':
                run_replica_loop()
                loop_role = 'replica'
            elif rank < 4:
                if args.client_concurrency:
                    from nanovllm.pd.closed_loop import iter_client_batches
                    assigned = iter_client_batches(broker, rank, short_scheduler,
                        lambda: len(manager.free_block_ids), began,
                        1 if pool_category == 'long' else args.batch_size)
                elif short_scheduler is not None:
                    assigned = iter_short_batches(
                        partition_short_requests(cases, stage_instance, args.short_threshold),
                        short_scheduler, lambda: len(manager.free_block_ids),
                        epoch=began, instance=stage_instance, slo_origin='arrival')
                elif pool_category == 'long':
                    assigned = partition_long_requests(cases, stage_instance, args.short_threshold)
                else:
                    assigned = assigned_batches(chunks, leader // args.tp_size)
                run_prefill_loop(assigned, prefill_batch, finish_prefill)
                loop_role = 'prefill'
            elif shared_decode:
                from nanovllm.pd.shared_decode import run_shared_decode_loop
                records, decode_steps = run_shared_decode_loop(
                    broker=broker, rank=rank, manager=manager, max_requests=args.decode_batch_size,
                    receive=receive_shared, forward=forward, eos=cfg.eos, ignore_eos=args.ignore_eos,
                    output_tokens=args.output_tokens, sync=sync,
                    on_complete=broker.client_complete if args.client_concurrency else None,
                    on_length_complete=broker.calibration_complete if args.maps_head else None)
                if manager.used_block_ids or len(manager.free_block_ids) != args.pool_pages:
                    raise RuntimeError('Page leak after shared Decode loop')
                loop_role = 'decode'
            else:
                run_decode_loop(receive_control, decode_batch, send_control)
                loop_role = 'decode'
            sync()
            elapsed = time.perf_counter() - began
            if tp_rank == 0:
                (args.output / f'rank-{rank}.json').write_text(json.dumps(dict(
                    mode=args.mode, loop_role=loop_role, loop_completed=True,
                    global_rank=rank, instance_id=rank // args.tp_size,
                    stage_instance_id=(rank % 4) // args.tp_size,
                    prompt_pool=pool_category,
                    tensor_parallel_size=args.tp_size, model_local_rank=tp_rank,
                    kv_heads_per_gpu=runner.kv_cache.shape[-2],
                    cuda_device=torch.cuda.current_device() if args.device == 'cuda' else None,
                    elapsed_seconds=elapsed, batches=records, decode_steps=decode_steps,
                    all_pages_released=not manager.used_block_ids), indent=2) + '\n')
            dist.barrier()
            if rank == 0:
                reports = [json.loads((args.output / f'rank-{r}.json').read_text())
                           for r in topology.leaders]
                if not all(r['loop_completed'] and r['all_pages_released'] for r in reports):
                    raise RuntimeError('An instance did not drain or leaked pages')
                if args.mode == 'verify':
                    p_outputs = collect_outputs(reports[:topology.prefill_instances])
                    d_outputs = collect_outputs(reports[topology.prefill_instances:])
                    if p_outputs != d_outputs:
                        raise RuntimeError('Transferred KV changes greedy outputs')
                measured = reports if args.mode == 'replicas' else reports[topology.prefill_instances:]
                outputs = collect_outputs(measured)
                if set(outputs) != {c['id'] for c in cases}:
                    raise RuntimeError('Missing or unexpected requests in final results')
                count = sum(len(tokens) for tokens in outputs.values())
                seconds = max(r['elapsed_seconds'] for r in reports)
                description = (f'{topology.total_instances} ordinary TP={args.tp_size} replicas'
                               if args.mode == 'replicas' else
                               f'{topology.prefill_instances} TP={args.tp_size} P + '
                               f'{topology.prefill_instances} TP={args.tp_size} D instances')
                if shared_decode:
                    if args.maps_head:
                        calibration_state = broker.calibration_snapshot()
                        assert calibration_state['pending'] == 0
                        (args.output / 'calibration.json').write_text(json.dumps(calibration_state, indent=2))
                    routing_state = broker.snapshot()
                    if args.client_concurrency:
                        client_state = broker.client_snapshot()
                        assert client_state['completed'] == len(cases) and client_state['outstanding'] == 0
                        (args.output / 'client-events.json').write_text(json.dumps(client_state, indent=2))
                    if routing_state['pending'] or routing_state['outstanding'] or len(routing_state['finished']) != 4:
                        raise RuntimeError('Shared handoffs did not drain')
                    (args.output / 'decode-routing.json').write_text(json.dumps(routing_state, indent=2))
                result = dict(status='completed', topology=description,
                              mode=args.mode, requests=len(outputs), output_tokens=count,
                              routing=('round-robin microbatches across full replicas' if args.mode == 'replicas'
                                       else ('P0/P1 short request round-robin + wait-window batching; P2/P3 one long request at a time with fixed chunks; fixed P_i to D_i'
                                             if length_split else 'round-robin microbatches; fixed P_i to D_i pairs')),
                              length_boundary=f'short < {args.short_threshold}; long >= {args.short_threshold}' if length_split else None,
                              makespan_seconds=seconds, output_tokens_per_second=count / seconds,
                              device=args.device, worker_processes=8,
                              coordination_processes=1 if shared_decode else 0,
                              args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                              cases_sha256=startup['cases_sha256'],
                              independent_stage_loops=args.mode != 'replicas',
                              shared_decode_pool=shared_decode,
                              decode_continuous_batching=shared_decode,
                              short_wait_window_enabled=length_split and args.mode != 'replicas',
                              short_slo_origin='system_arrival',
                              short_slo_enabled=length_split and args.mode != 'replicas',
                              long_chunked_prefill_enabled=length_split and args.mode != 'replicas',
                              verification_exact=args.mode == 'verify',
                              note='Offline arrival replay; length-split P uses a fixed short wait window and single-request long chunks. First token produced by P. Excludes load/tokenization/warmup. Verify duplicates P decode and is NOT a performance result. Replica batching differs from the live short queue.')
                if shared_decode:
                    result['routing'] = ('length-split P pools' if length_split else 'round-robin P') + '; shared D0-D3, capacity/load admission, token-step continuous batching'
                    result['note'] = 'Offline arrival replay; identical shared D instances admit any P and mix active requests. First token readiness at D KV import; no HTTP streaming. Verify duplicates P decode, not a performance result.'
                from nanovllm.pd.metrics import request_metrics
                per_request, metrics = request_metrics(measured, began, args.short_threshold)
                result['arrival_based_metrics'] = metrics
                if shared_decode:
                    from nanovllm.pd.maps_metrics import collect_maps_metrics
                    detailed, maps_summary = collect_maps_metrics(measured, routing_state, began)
                    result['maps_metrics'] = maps_summary
                    (args.output / 'maps-requests.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in detailed))
                (args.output / 'requests.jsonl').write_text(
                    ''.join(json.dumps(row) + '\n' for row in per_request))
                if args.device == 'cuda':
                    result['eight_gpu_output_tokens_per_second'] = count / seconds
                (args.output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
                print(json.dumps(result), flush=True)
    finally:
        if shared_decode and rank == 0 and broker_manager is not None:
            broker_manager.shutdown()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
