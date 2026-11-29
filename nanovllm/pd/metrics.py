"""Arrival-based metrics for the same-host offline PD experiment.

First-token readiness is measured at D after KV import, not at an HTTP client.
All ranks use the same host monotonic clock and a broadcast experiment epoch.
"""
import math


def percentile(values, quantile):
    values = sorted(values)
    pos = (len(values) - 1) * quantile
    low, high = math.floor(pos), math.ceil(pos)
    return values[low] + (values[high] - values[low]) * (pos - low)


def request_metrics(reports, epoch, threshold=256):
    rows = []
    seen = set()
    for report in reports:
        for batch in report['batches']:
            count = len(batch['case_ids'])
            if any(len(batch[k]) != count for k in ('arrival_times', 'completion_times', 'prompt_lengths', 'token_ids')):
                raise ValueError('Per-request metric lengths do not match')
            for i, case_id in enumerate(batch['case_ids']):
                if case_id in seen:
                    raise ValueError('Duplicate metric request')
                seen.add(case_id)
                arrival = batch['arrival_times'][i]
                first = batch['consumer_first_ready']
                done = batch['completion_times'][i]
                start = batch['start']
                if not all(math.isfinite(x) for x in (epoch, arrival, start, first, done)):
                    raise ValueError('Nonfinite timestamp')
                if not epoch <= arrival <= start <= first <= done:
                    raise ValueError('Request timestamp order is invalid')
                rows.append(dict(id=case_id, prompt_tokens=batch['prompt_lengths'][i],
                                 prompt_class='short' if batch['prompt_lengths'][i] < threshold else 'long',
                                 output_tokens=len(batch['token_ids'][i]),
                                 arrival_offset_ms=(arrival-epoch)*1000,
                                 queue_ms=(start-arrival)*1000,
                                 ttft_ms=(first-arrival)*1000,
                                 latency_ms=(done-arrival)*1000,
                                 completion_offset_ms=(done-epoch)*1000))
    if not rows:
        raise ValueError('No completed requests')
    duration = max(r['completion_offset_ms'] for r in rows)/1000
    if duration <= 0:
        raise ValueError('Nonpositive experiment duration')
    def summarize(subset):
        if not subset:
            return dict(requests=0)
        result = dict(requests=len(subset))
        for field in ('ttft_ms', 'latency_ms', 'queue_ms'):
            values = [r[field] for r in subset]
            result[field] = dict(mean=sum(values)/len(values), p50=percentile(values, .5),
                                 p90=percentile(values, .9), p99=percentile(values, .99))
        return result
    summary = dict(duration_seconds=duration, completed_rps=len(rows)/duration,
                   output_tokens_per_second=sum(r['output_tokens'] for r in rows)/duration,
                   overall=summarize(rows),
                   short=summarize([r for r in rows if r['prompt_class']=='short']),
                   long=summarize([r for r in rows if r['prompt_class']=='long']),
                   ttft_boundary='D KV-import completion for PD; local prefill completion for replicas; no HTTP/network streaming',
                   latency_boundary='system arrival to last generated token; includes queueing and handoff')
    return rows, summary
