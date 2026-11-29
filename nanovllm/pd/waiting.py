"""Fixed wait-window batching for dedicated short-prefill instances.

The fixed W/D rule from laps-waiting-window has an optional per-request
waiting-SLO trigger; it is not adaptive AWD. Arrival timestamps and the
resettable batch window are kept separately.
The clock is injectable for deterministic tests; production uses perf_counter.
"""
from collections import deque
import math
import time

from .cache import page_count


def arrival_offset(case):
    value = case.get('arrival_offset_ms', 0)
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('arrival_offset_ms must be a finite nonnegative number')
    return value / 1000.0


class ShortPrefillScheduler:
    def __init__(self, *, max_requests=8, max_tokens=2048, block_size=64,
                 output_tokens=256, threshold=256, wait_ms=5.0, target_depth=8,
                 clock=None, slo_ms=None):
        if min(max_requests, max_tokens, block_size, output_tokens, threshold, target_depth) < 1:
            raise ValueError('Batching budgets must be positive')
        if not math.isfinite(wait_ms) or wait_ms < 0:
            raise ValueError('Waiting window must be finite and nonnegative')
        if slo_ms is not None and (not math.isfinite(slo_ms) or slo_ms < 0):
            raise ValueError('Queue SLO must be finite and nonnegative')
        self.max_requests, self.max_tokens = max_requests, max_tokens
        self.block_size, self.output_tokens = block_size, output_tokens
        self.threshold, self.wait_s, self.target_depth = threshold, wait_ms / 1000, target_depth
        self.clock = clock or time.perf_counter
        self.slo_s = None if slo_ms is None else slo_ms / 1000
        self.waiting_queue = deque()
        self.waiting_since = deque()
        self.wait_start = None
        self.last_dispatch = None

    def enqueue(self, case, *, waiting_since=None):
        if not 0 < len(case['prompt_token_ids']) < self.threshold:
            raise ValueError('Short-prefill queue only accepts short prompts')
        now = self.clock()
        since = now if waiting_since is None else waiting_since
        if not math.isfinite(since) or since > now:
            raise ValueError('Waiting timestamp must be finite and not in the future')
        if not self.waiting_queue:
            self.wait_start = now
        self.waiting_queue.append(case)
        self.waiting_since.append(since)

    def slo_deadline(self):
        if self.slo_s is None or not self.waiting_since:
            return None
        return min(self.waiting_since) + self.slo_s

    def dispatch_reason(self):
        if not self.waiting_queue:
            return None
        deadline = self.slo_deadline()
        if deadline is not None and self.clock() >= deadline:
            return 'slo'
        if len(self.waiting_queue) >= self.target_depth:
            return 'depth'
        if self.clock() - self.wait_start >= self.wait_s:
            return 'timeout'
        return None

    def get_new_batch_prefill(self, available_pages):
        """FCFS admission under request/token and full-generation KV budgets.

        The executor reserves pages after selection. A no-fit result leaves the
        queue and timer unchanged. Reserve D's eventual KV footprint, not only
        P's prompt footprint, to keep migration admissible.
        """
        reason = self.dispatch_reason()
        if reason is None:
            return []
        batch, tokens, pages = [], 0, 0
        for case in self.waiting_queue:
            length = len(case['prompt_token_ids'])
            needed = page_count(length + self.output_tokens - 1, self.block_size)
            if (len(batch) >= self.max_requests or tokens + length > self.max_tokens
                    or pages + needed > available_pages):
                break
            batch.append(case)
            tokens += length
            pages += needed
        if not batch:
            return []
        now = self.clock()
        depth = len(self.waiting_queue)
        elapsed = now - self.wait_start
        oldest_wait = now - min(self.waiting_since)
        for _ in batch:
            self.waiting_queue.popleft()
            self.waiting_since.popleft()
        self.wait_start = now if self.waiting_queue else None
        self.last_dispatch = dict(trigger=reason, queue_depth=depth, batch_size=len(batch),
                                  window_elapsed_ms=elapsed * 1000,
                                  oldest_wait_ms=oldest_wait * 1000,
                                  slo_ms=None if self.slo_s is None else self.slo_s * 1000,
                                  prompt_tokens=tokens, reserved_decode_pages=pages,
                                  remaining=len(self.waiting_queue))
        return batch


def iter_short_batches(cases, scheduler, available_pages, *, epoch, instance,
                       sleep=time.sleep, slo_origin='enqueue'):
    """Replay arrivals into a live queue; never pre-split short requests.

    No HTTP service is implied. Absent arrival offsets, all inputs are ready at
    the first poll. Waiting for future arrivals or the window never busy-spins.
    """
    if slo_origin not in ('enqueue', 'arrival'):
        raise ValueError('SLO origin must be enqueue or arrival')
    pending = deque(sorted(cases, key=arrival_offset))
    batch_id = 0
    while pending or scheduler.waiting_queue:
        now = scheduler.clock()
        while pending and epoch + arrival_offset(pending[0]) <= now:
            case = pending.popleft()
            scheduler.enqueue(case, waiting_since=(epoch + arrival_offset(case)
                                                   if slo_origin == 'arrival' else None))
        batch = scheduler.get_new_batch_prefill(available_pages())
        if batch:
            yield f'short-{instance}-{batch_id}', batch
            batch_id += 1
            continue
        wakeups = [scheduler.clock() + 0.001]
        if pending:
            wakeups.append(epoch + arrival_offset(pending[0]))
        if scheduler.wait_start is not None and scheduler.dispatch_reason() is None:
            wakeups.append(scheduler.wait_start + scheduler.wait_s)
            deadline = scheduler.slo_deadline()
            if deadline is not None:
                wakeups.append(deadline)
        sleep(max(0.000001, min(wakeups) - scheduler.clock()))


def wait_for_arrivals(batch, epoch, *, clock=time.perf_counter, sleep=time.sleep):
    """Static long/control batches cannot run before their latest arrival."""
    deadline = epoch + max(arrival_offset(case) for case in batch)
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            return
        sleep(min(remaining, 0.001))
