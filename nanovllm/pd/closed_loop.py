"""Poll actual closed-loop submissions; never wait for future requests to fill a batch."""
from collections import deque
import time


def iter_client_batches(broker, rank, scheduler, available_pages, epoch, max_batch):
    pending = deque()
    index = 0
    while True:
        arrivals, done = broker.client_poll(rank)
        if scheduler is not None:
            for case in arrivals:
                scheduler.enqueue(case, waiting_since=epoch + case['arrival_offset_ms'] / 1000)
            batch = scheduler.get_new_batch_prefill(available_pages())
        else:
            pending.extend(arrivals)
            batch = [pending.popleft() for _ in range(min(max_batch, len(pending)))]
        if batch:
            yield f'client-{rank}-{index}', batch
            index += 1
        elif done:
            return
        else:
            time.sleep(0.001)
