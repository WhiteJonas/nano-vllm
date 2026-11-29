"""CPU-only LAPS regression tests. Run: python tests/test_laps_scheduler.py"""
import runpy
from pathlib import Path
# Reuse existing dependency stubs and run the concurrency regressions first.
try:
    runpy.run_path(str(Path(__file__).with_name('test_scheduler_cap.py')), run_name='__main__')
except SystemExit as exc:
    if exc.code not in (0, None):
        raise
from types import SimpleNamespace
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence

class Blocks:
    def __init__(self): self.blocked = set()
    def can_allocate(self, seq): return seq.seq_id not in self.blocked
    def allocate(self, seq): seq.block_table = [0]
    def deallocate(self, seq): seq.block_table = []

def make(enabled=True, threshold=4, budget=100, cap=8):
    b = Blocks()
    c = SimpleNamespace(enable_laps_scheduler=enabled, laps_length_threshold=threshold,
                        max_num_batched_tokens=budget, max_num_seqs=cap, eos=-1)
    return Scheduler(c, b), b

def seq(n): return Sequence(list(range(n)))

s,b=make(); long,short,edge=seq(5),seq(2),seq(4)
for x in (long,short,edge): s.add(x)
assert s.schedule()==([short,edge],True)
assert list(s.waiting)==[long]
assert s.schedule()==([long],True)

# Disabled mode retains the existing mixed FCFS batch.
s,b=make(False); a,c=seq(6),seq(2);s.add(a);s.add(c)
assert s.schedule()==([a,c],True)

# Cached tokens and generated tokens never reclassify the original prompt.
s,b=make(); a,c=seq(4),seq(5);a.append_token(99);c.num_cached_tokens=5
s.add(c);s.add(a);assert s.schedule()==([a],True)
s.preempt(a);assert s.schedule()==([a],True)

# An unallocatable short request must not block an admissible long batch.
s,b=make(); a,c=seq(2),seq(6);s.add(a);s.add(c);b.blocked.add(a.seq_id)
assert s.schedule()==([c],True);assert list(s.waiting)==[a]

# Cancellation through legacy waiting is reflected when rebuilding subqueues.
s,b=make();a,c=seq(2),seq(6);s.add(a);s.add(c);s.waiting.remove(a)
assert s.schedule()==([c],True);assert not s.short_queue

# Token budget and live concurrency still apply; decode gets a turn when full.
s,b=make(budget=4,cap=1);a,c=seq(4),seq(3);s.add(a);s.add(c)
assert s.schedule()==([a],True);assert s.schedule()==([a],False)
assert list(s.waiting)==[c]
s,b=make(budget=3);a=seq(4);s.add(a);assert s.schedule() is None

for bad in (0,-1,1.5,True):
    try: make(threshold=bad)
    except ValueError: pass
    else: raise AssertionError(bad)
print('PASS: LAPS threshold, separation, disabled mode, cache/preemption, fallback, cancellation, budgets and decode')
