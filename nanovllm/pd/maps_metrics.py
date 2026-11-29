"""Token-timestamp metrics and time-integrated per-D waiting queues."""
from .metrics import percentile


def collect_maps_metrics(reports, routing, epoch):
    rows = []
    for report in reports:
        for batch in report['batches']:
            for i, rid in enumerate(batch['case_ids']):
                times = batch['token_times'][i]
                tokens = batch['token_ids'][i]
                arrival = batch['arrival_times'][i]
                if len(times) != len(tokens) or not times or times[0] < arrival or any(b<a for a,b in zip(times,times[1:])):
                    raise ValueError('Invalid token timing trace')
                gaps = [(b-a)*1000 for a,b in zip(times,times[1:])]
                rows.append(dict(id=rid, output_tokens=len(tokens),
                    ttft_ms=(times[0]-arrival)*1000,
                    e2e_ms=(times[-1]-arrival)*1000,
                    completion_time=times[-1],
                    tpot_ms=sum(gaps)/len(gaps) if gaps else None,
                    max_itl_ms=max(gaps) if gaps else None,
                    import_ready_ttft_ms=(batch['consumer_first_ready']-arrival)*1000))
    if not rows or len({r['id'] for r in rows})!=len(rows):raise ValueError('Missing/duplicate requests')
    end=max(r['completion_time'] for r in rows);duration=end-epoch
    if duration<=0:raise ValueError('Invalid duration')
    admissions={e['ticket']:e for e in routing['assignments']}
    area={d:0.0 for d in range(4,8)}
    for e in routing['routing_decisions']:
        a=admissions[e['ticket']]
        if a['decoder']!=e['decoder'] or not epoch<=e['queued_at']<=a['admitted_at']<=end:
            raise ValueError('Invalid queue trace')
        area[e['decoder']]+=(a['admitted_at']-e['queued_at'])*a['requests']
    def stats(field):
        values=[r[field] for r in rows if r[field] is not None]
        return None if not values else dict(mean=sum(values)/len(values),p99=percentile(values,.99),max=max(values))
    return rows,dict(requests=len(rows),duration_seconds=duration,completed_rps=len(rows)/duration,
        mean_e2e_ms=stats('e2e_ms')['mean'],p99_e2e_ms=stats('e2e_ms')['p99'],
        ttft_ms=stats('ttft_ms'),tpot_ms=stats('tpot_ms'),max_itl_ms=stats('max_itl_ms')['max'] if stats('max_itl_ms') else None,
        decoder_mean_waiting_queue={f'D{d-4}':v/duration for d,v in area.items()},
        ttft_boundary='P first token produced, before UAC and KV transfer; no HTTP delivery',
        queue_boundary='D route assignment to capacity admission; waiting metadata in broker, KV on P',
        tpot_definition='per-request (last_token-first_token)/(output_tokens-1), mean across requests with >=2 tokens',
        max_itl_definition='maximum adjacent generated-token gap across all requests, including P-to-D gap')
