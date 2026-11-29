"""Four independent TP=1 prefill + four TP=1 decode instances on eight GPUs.

Run: torchrun --standalone --nproc_per_node=8 benchmarks/bench_pd_4p4d.py ...
Prompts <256 tokens go round-robin to P0/P1, then enter a local 5ms/8-request
wait-window queue with a 400ms arrival-based waiting SLO. Prompts >=256 advance one request per P in fixed 2048-token chunks on P2/P3.
D0-D3 form one identical shared pool with capacity-based admission and
continuous batching. Any P can transfer KV to any D.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.bench_pd_tp4 import main


if __name__ == '__main__':
    main(default_tp_size=1)
