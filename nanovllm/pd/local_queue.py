"""Non-preemptive D admission: aged FIFO before ordinary shortest-job-first."""
import math


def scheduling_key(item, now, max_wait):
    waited = max(0.0, now - item['queued_at'])
    fifo = item['queue_order']
    if waited >= max_wait:
        return (0, fifo, fifo)
    estimates = item['header'].get('length_calibration', [None])
    estimate = estimates[0]
    # Unknown predictions are conservative, but still gain FIFO priority by age.
    length = math.inf if estimate is None else estimate['upper']
    return (1, length, fifo)
